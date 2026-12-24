"""EP8 MXFP4 prefill. Bind one graph bucket to a SAIL symmetric workspace."""

import ctypes

import torch
import torch.distributed as dist

from ..config import PREFILL_CAPACITY
from ..contract import validate_inputs
from .build import compile_stage


class PrefillExperts:
    """A collective callable with the same routed tensor contract as Decode.

    All ranks choose the same bucket, including idle ranks. Borrowed buffers
    must outlive every plan and captured graph referencing them. Never overlap
    two calls on the same workspace.
    """

    def __init__(self, config, schedule, group, device, workspace):
        import deep_gemm as dg
        from .publish import compile_input

        self.config, self.schedule = config, schedule
        self.backend, self.capacity = schedule.backend, config.capacity
        self.group = dist.group.WORLD if group is None else group
        self.device = torch.device("cuda" if device is None else device)
        if self.device.type != "cuda":
            raise ValueError("EP8 prefill requires a PPU exposed through torch.cuda")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Bind EP8 prefill on the current device before capture")
        if self.group.size() != config.ep_size or dg.get_num_sms() != 39:
            raise ValueError("EP8 prefill requires eight 39-SM PPUs")
        self._owned = workspace is None
        plans = [None] * config.ep_size
        dist.all_gather_object(plans, (config, schedule, self._owned), group=self.group)
        if len(set(plans)) != 1:
            raise ValueError("All ranks must agree on the bucket, schedule and workspace ownership")

        self._up, up_active, offsets = compile_stage(dg, schedule, False)
        self._down, down_active, down_offsets = compile_stage(dg, schedule, True)
        if down_offsets != offsets or (self.capacity >= 4096 and (up_active, down_active) != (1, 1)):
            raise RuntimeError("Invalid projection ABI or CTA residency")
        self._up_blocks = schedule.blocks * up_active
        self._down_blocks = schedule.blocks * down_active
        self._issue = ctypes.CDLL(str(compile_input(dg, self.capacity)))
        self._issue.launch.argtypes = [ctypes.c_void_p] * 5
        self._issue.launch.restype = ctypes.c_int

        if self._owned:
            workspace = dg.get_symm_buffer_for_mega_moe(
                self.group,
                config.num_experts,
                PREFILL_CAPACITY,
                config.top_k,
                config.hidden,
                config.intermediate,
                mma_type="fp4xfp4",
            )
        self.workspace = workspace
        try:
            self._bind(offsets)
        except Exception:
            self.close()
            raise

    def _bind(self, offsets):
        buf, cfg = self.workspace, self.config
        if (
            buf.group is not self.group
            or buf.buffer.device != self.device
            or buf.mma_type != "fp4xfp4"
            or buf.num_topk != cfg.top_k
            or buf.intermediate_hidden != cfg.intermediate
            or buf.staging_config != (cfg.num_experts, PREFILL_CAPACITY, cfg.hidden)
        ):
            raise ValueError("Incompatible EP8 prefill workspace, process group or device")
        base = buf.buffer.data_ptr()
        views = (buf.x, buf.topk_idx, buf.topk_weights, buf.l2_acts, buf.l2_acts_sf)
        if (buf.buffer.nbytes, *(v.data_ptr() - base for v in views)) != offsets:
            raise ValueError("EP8 prefill workspace offsets disagree with the compiled SAIL ABI")
        self._rank = self.group.rank()
        peers = tuple(buf.handle.buffer_ptrs)
        if len(peers) != cfg.ep_size or not all(peers) or peers[self._rank] != base:
            raise ValueError("Invalid EP8 symmetric buffer peer mapping")
        self._host = (ctypes.c_int64 * cfg.ep_size)(*peers)
        self._peers = torch.tensor([*peers, self._rank], dtype=torch.int64, device=self.device)

    def close(self):
        """After graph destruction and stream completion, collectively release owned storage."""
        if self.workspace is not None:
            if self._owned:
                self.workspace.destroy()
            self.workspace = None
            self._peers = None

    def forward(self, x, ids, weights, l1, l2, taken, out):
        if self.workspace is None:
            raise RuntimeError("The EP8 prefill workspace is closed")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("The current PPU differs from the plan device")
        n = validate_inputs(self.config, self.device, x, ids, weights, l1, l2, taken, out, aligned=True)
        if any(v.data_ptr() % 16 for v in (x, ids, weights, out)):
            raise ValueError("EP8 prefill requires 16-byte aligned tensors")
        rows = self.capacity
        result = out
        if n < rows:
            # All ranks, including zero-row ranks, still take part in both barriers.
            x = torch.nn.functional.pad(x, (0, 0, 0, rows - n))
            ids = torch.nn.functional.pad(ids, (0, 0, 0, rows - n), value=-1)
            weights = torch.nn.functional.pad(weights, (0, 0, 0, rows - n))
            result = torch.empty_like(x)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if self._issue.launch(x.data_ptr(), ids.data_ptr(), weights.data_ptr(), self._peers.data_ptr(), stream):
            raise RuntimeError("EP8 prefill input publication failed")
        counts = taken.data_ptr() if taken is not None else None
        for stage, fn, blocks, pair, stats in (
            ("FC1", self._up, self._up_blocks, l1, counts),
            ("FC2", self._down, self._down_blocks, l2, None),
        ):
            rc = fn.w4_run(
                stream,
                blocks,
                self._rank,
                rows,
                self.config.activation_clamp,
                self._host,
                pair[0].data_ptr(),
                pair[1].data_ptr(),
                result.data_ptr(),
                stats,
            )
            if rc:
                raise RuntimeError(f"EP8 prefill {stage} launch failed with {rc}")
        if self._down.w4_combine(stream, 156, self._rank, rows, self._host, result.data_ptr()):
            raise RuntimeError("EP8 prefill Combine launch failed")
        if result is not out:
            out.copy_(result[:n])
        return out

    __call__ = forward
