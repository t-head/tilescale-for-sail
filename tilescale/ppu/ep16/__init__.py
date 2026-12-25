"""Raw-weight, single-launch EP16 decode MegaMoE for 2 × 8 ZW-M890P."""

import torch
import torch.distributed as dist

from .native import extension, launch_description
from .window import FabricWindow, collectively


class MegaMoE:
    """A collective persistent workspace. Create and close on all 16 ranks.

    All calls use the setup stream and the same profile on every rank. The output
    buffer is reused by the next call. Router and shared-expert weights are
    replicated across the group. Expert weights and biases are rank-local.
    """

    def __init__(self, *, group=None, device=None, profile="general"):
        self.group = dist.group.WORLD if group is None else group
        self.device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("EP16 requires a PPU exposed through torch.cuda")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if dist.get_world_size(self.group) != 16:
            raise ValueError("MegaMoE requires a process group of 16 PPUs")
        profiles = [None] * 16
        dist.all_gather_object(profiles, profile, group=self.group)
        if len(set(profiles)) != 1 or profile not in ("general", "balanced"):
            raise ValueError("All ranks must choose the same general or balanced profile")
        if profile == "general":
            from .general import kernel as k
        else:
            from .balanced import kernel as k
        with torch.cuda.device(self.device):
            image, shared, order = collectively(
                self.group, lambda: launch_description(k.compile_megamoe_persistent(), k.PERSISTENT_BLOCKS, k.MIN_BLOCKS_PER_SM)
            )
            self.window = FabricWindow(k.SYM_BYTES, self.device, self.group)
            try:
                self._launch = collectively(self.group, lambda: self._setup(k, profile, image, shared, order))
            except Exception:
                self.window.close()
                raise

    def _setup(self, k, profile, image, shared, order):
        import tvm_ffi
        from tilelang import tvm

        rank = dist.get_rank(self.group)
        dev = tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), self.device.index)
        with tvm_ffi.use_raw_stream(dev, torch.cuda.current_stream(self.device).cuda_stream):
            k.compile_init_sym()(self.window.peers, rank)

        def empty(shape, dtype):
            return torch.empty(shape, device=self.device, dtype=dtype)

        def zero(shape, dtype):
            return torch.zeros(shape, device=self.device, dtype=dtype)

        general = profile == "general"
        desc_rows = k.MAX_TILES + ((16 * 10 * 4 + k.DESC_STRIDE - 1) // k.DESC_STRIDE if general else 0)
        packed = []
        for chunks, words in ((64, 128), (64, 32), (16, 128), (16, 32)):
            size = (k.MAX_TILES + (4 if general and chunks == 64 else 0)) * chunks * words
            if general and (chunks, words) == (64, 128):
                size += k.PERSISTENT_BLOCKS * 2048
            packed.append(zero(size, torch.uint32))
        self.out = empty((4, 4096), torch.bfloat16)
        workspace = (
            empty((k.MEGA_ROUTER_SPLITS, 4, k.LOGITS), torch.float32),
            empty((4, 10), torch.int64),
            empty((4, 10), torch.float32),
            empty((k.SHARED_UP_SPLITS, 4, 2048), torch.float32),
            empty((4, 1024), torch.bfloat16),
            empty((4, 4096), torch.float32),
            empty((4, 4096), torch.float32),
            self.out,
            self.window.peers,
            zero(k.PERSISTENT_BLOCKS * 32, torch.int32),
            zero(k.STATE_TOTAL_WORDS, torch.int32),
            empty((desc_rows, k.DESC_STRIDE), torch.int32),
            *packed,
            zero(11, torch.uint64),
        )
        torch.cuda.synchronize(self.device)
        return extension().RawLaunch(image, workspace, self.device.index, rank, k.PERSISTENT_BLOCKS, shared, order)

    def __call__(
        self,
        hidden_states,
        router_weight,
        w_gate_up,
        w_gate_up_scale,
        w_down,
        w_down_scale,
        w_gate_up_bias,
        w_down_bias,
        shared_gate_up_weight,
        shared_down_weight,
        shared_gate_weight,
    ):
        if self._launch is None:
            raise RuntimeError("EP16 workspace is closed")
        self._launch.run(
            hidden_states,
            shared_gate_weight,
            router_weight,
            shared_gate_up_weight,
            shared_down_weight,
            w_gate_up,
            w_gate_up_scale,
            w_down,
            w_down_scale,
            w_gate_up_bias,
            w_down_bias,
        )
        return self.out

    forward = __call__

    def close(self):
        with torch.cuda.device(self.device):
            self.window.close()
            self._launch = None
