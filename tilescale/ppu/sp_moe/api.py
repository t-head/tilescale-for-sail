"""Output-first SP-MoE interface. Packed weights belong to this backend."""

from dataclasses import dataclass
import os
from operator import index

import torch
import torch.distributed as dist

from .schedule import FP8_TILE_ROWS, Shape, partitioned_fp8, check_clamp, check_dimensions, select_schedule
from ..ep64.ep64_mnnvl_shmem import Mnnvl64SymmetricWindow
from .flash import prepare_matrix, repack_matrix, compact_matrix, vector
from .flash import dispatch as flash_layout
from . import kernels, packing
from .packing import _check


@dataclass(frozen=True)
class _Layout:
    shape: Shape
    x: int
    x_sf: int
    ids: int
    scores: int
    routes: int
    returns: int
    size: int

    @classmethod
    def make(cls, s, fp8=False, situ=False):
        pos = 256 * s.ep
        offsets = []
        for n in (
            s.capacity * s.hidden if fp8 else (512 if s.flash or situ else s.capacity) * s.hidden // 2,
            # The last Flash warp reads 256 bytes including its scale tail.
            # Keep this read clear of the following expert IDs.
            s.capacity * 4 if fp8 else s.capacity * s.hidden // 32 + (256 - s.hidden // 32 if s.flash or situ else 0),
            8 * s.slots,
            4 * s.slots,
            8 * s.ep * (s.slots + 2 * s.local_experts) if fp8 and s.flash else 4 * s.slots,
            2 * s.slots * s.hidden,
        ):
            offsets.append(pos)
            pos = (pos + n + 255) // 256 * 256
        return cls(s, *offsets, pos)

    @property
    def local_experts(self):
        return self.shape.local_experts

    @property
    def max_routes(self):
        return self.shape.ep * self.shape.slots

    @property
    def nbytes(self):
        return self.size

    @property
    def header_bytes(self):
        return self.x

    @property
    def ranks(self):
        return self.shape.ep

    @property
    def experts(self):
        return self.shape.experts

    @property
    def topk(self):
        return self.shape.topk

    @property
    def capacity(self):
        return self.shape.capacity

    @property
    def hidden(self):
        return self.shape.hidden


def _view(ipc, size):
    # Non-owning tensor. All operations are drained before the collective unmap.
    storage = torch._C._construct_storage_from_data_pointer(ipc.local_address, ipc.device, size)
    return torch.empty(0, dtype=torch.uint8, device=ipc.device).set_(storage, 0, (size,), (1,))


def _overlap(x, y):
    return x.numel() and y.numel() and x.data_ptr() < y.data_ptr() + y.nbytes and y.data_ptr() < x.data_ptr() + x.nbytes


class _Projection(tuple):
    """Retain the full scales when the Flash projections need a common format."""

    def __new__(cls, packed, full=None):
        w, s = packed
        scale = s.view(torch.int32) if s.size(1) == 1 else s.view(torch.uint8)
        result = super().__new__(cls, (w.view(torch.uint8), scale))
        result.full = full
        return result


def transform_weights_for_fp4_sp_moe(l1_weights, l2_weights, activation="swiglu"):
    """Pack experts already owned by this rank. Use buffer.pack_weights for redistribution."""
    if activation not in ("swiglu", "situ"):
        raise ValueError("Expected SwiGLU or SiTU")
    for pair in (l1_weights, l2_weights):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not all(isinstance(t, torch.Tensor) for t in pair):
            raise ValueError("Expected two (values, scales) pairs")
    if l1_weights[0].dtype == torch.float8_e4m3fn:
        return packing.transform_weights_for_sp_moe(l1_weights, l2_weights, activation)
    if l2_weights[0].ndim != 3:
        raise ValueError("Expected a routed expert batch")
    local, h, half = l2_weights[0].shape
    i = 2 * half
    check_dimensions(h, i)
    if activation == "situ" and (local, h, i) != (40, 2560, 2560):
        raise ValueError("SiTU requires 40 local experts with H=I=2560")
    if local < 1 or torch.cuda.is_current_stream_capturing():
        raise ValueError("Pack nonempty expert weights outside graph capture")
    device = torch.device("cuda", torch.cuda.current_device())
    full = []
    packed = []
    for pair, n, k, first in ((l1_weights, 2 * i, h, True), (l2_weights, h, i, False)):
        _check(pair[0], device, (local, n, k // 2), torch.uint8, 16)
        _check(pair[1], device, (local, n, k // 32), torch.uint8)
        matrix = repack_matrix(prepare_matrix(pair, local, n, k, first))
        full.append(matrix)
        if activation == "situ":
            from .flash.packets import pack_panel

            # Preserve all K32 exponents, even for wide scale distributions.
            w, sf = matrix
            sf = sf.view(local, k // 128, 2, n // 256, 256).permute(0, 3, 1, 2, 4).contiguous()
            packed.append((pack_panel(w), sf))
        else:
            packed.append(compact_matrix(*matrix))
    mixed = (local, h, i) == (24, 5120, 2304) and (packed[0][1].size(1) == 1) != (packed[1][1].size(1) == 1)
    return tuple(_Projection(p, f if mixed and p[1].size(1) == 1 else None) for p, f in zip(packed, full))


def _unpack(pair, local, n, k, device, situ=False):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not all(isinstance(t, torch.Tensor) for t in pair):
        raise ValueError("Expected two transformed weight tensors")
    values, sf = pair
    if situ:
        _check(values, device, (local, n, k // 2), torch.uint8, 128)
        _check(sf, device, (local, n // 256, k // 128, 2, 512), torch.uint8, 128)
        return values.view(torch.int8), sf.view(torch.uint16).view(local, k // 64, n)
    short = sf.dtype == torch.int32
    _check(values, device, (local, n, k // 2 + (k // 128 if short else 0)), torch.uint8, 128)
    _check(sf, device, (local, 1, n // 256) if short else (local, k // 64, n * 2), torch.int32 if short else torch.uint8, 16)
    return values.view(torch.int8), sf.view(torch.uint16)


class _Workspace:
    """One serialized collective workspace. Destroy collectively after graph use."""

    def __init__(
        self,
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        activation="swiglu",
        num_shared_experts=0,
        *,
        cache_dir=None,
        shared_fp8_fp8_ptpc=None,
        expert_layout="contiguous",
        shared_shape=None,
    ):
        self._block = None
        self.activation = activation
        if expert_layout not in ("contiguous", "interleaved") or (expert_layout == "interleaved" and activation != "situ"):
            raise ValueError("Expected contiguous experts, or interleaved SiTU experts")
        if num_shared_experts not in (0, 1):
            raise ValueError("Expected zero or one shared expert")
        if activation == "situ":
            if self._fp8 or shared_fp8_fp8_ptpc or bool(num_shared_experts) != (shared_shape is not None):
                raise ValueError("SiTU requires W4A4 and an explicit shape for an optional Block FP8 expert")
        elif shared_shape is not None:
            raise ValueError("Independent Block FP8 requires SiTU")
        elif shared_fp8_fp8_ptpc is None:
            shared_fp8_fp8_ptpc = bool(num_shared_experts)
        if activation != "situ" and bool(num_shared_experts) != shared_fp8_fp8_ptpc:
            raise ValueError("Expected zero or one FP8 PTPC shared expert")
        if activation not in ("swiglu", "situ"):
            raise ValueError("Expected SwiGLU or SiTU")
        if type(num_max_tokens_per_rank) is not int:
            raise ValueError("Invalid capacity")
        if not dist.is_initialized() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Allocate after process group setup and outside graph capture")
        self.group = dist.group.WORLD if group is None else group
        self.rank_idx = self.group.rank()
        self._device = torch.device("cuda", torch.cuda.current_device())
        s = self.shape = Shape(
            self.group.size(), index(num_experts), num_max_tokens_per_rank, index(num_topk), index(hidden), index(intermediate_hidden)
        )
        if activation == "situ":
            select_schedule(s, 0, activation=activation, activation_clamp=None)  # Validate before mapping any peer memory.
        self.expert_layout = expert_layout
        if self._fp8 and s.max_tiles * max(s.hidden // 64, s.intermediate // 32) >= 2**31:
            raise ValueError("W4A8 projection grid exceeds signed job limits")
        self.num_experts, self.num_topk, self.hidden, self.intermediate_hidden = s.experts, s.topk, s.hidden, s.intermediate
        self.num_max_tokens_per_rank = s.capacity
        self.shared_x = self.shared_x_sf = None
        self.num_shared_experts = int(num_shared_experts)
        self._shared_scratch = ()
        self._shared_pipeline = None
        self._ces = int(os.environ["SP_MOE_DISPATCH_CES"]) if "SP_MOE_DISPATCH_CES" in os.environ else None
        self.dispatch_ces = self._ces or (2 if self._fp8 else 1)
        self._hw8 = self._fp8 and partitioned_fp8(s, self.dispatch_ces, torch.cuda.get_device_name(self._device))
        if self._ces is not None and not 1 <= self._ces <= 9:
            raise ValueError("Expected 1..9 dispatch CEs")
        self.cache_dir = cache_dir
        configs = [None] * s.ep
        dist.all_gather_object(
            configs,
            (s, self._fp8, self.num_shared_experts, self.dispatch_ces, self._hw8, activation, expert_layout, shared_shape),
            group=self.group,
        )
        if not all(c == configs[0] for c in configs):
            raise ValueError("SP workspace shape or partition mismatch")
        self._trace = bool(int(os.getenv("SP_MOE_VERIFY_MASK", "0")))
        self._plan = None
        self._loaded = {}
        self.schedule = None
        self._flash = None
        situ = activation == "situ"
        layout = self.layout = _Layout.make(s, self._fp8, situ)
        flash = (s.flash or situ) and not self._fp8
        geometry = (
            flash_layout.Geometry(s.hidden, s.intermediate, s.local_experts, s.topk, expert_layout == "interleaved") if flash else None
        )
        self._offsets = (layout.x, layout.x_sf, layout.ids, layout.scores, layout.returns)
        # Append the generic/public region to the Flash window when both
        # schedules may be selected. A single peer lookup then covers both.
        self._start = flash_layout.window_layout(geometry)[-1] if flash else 0
        self._ipc = Mnnvl64SymmetricWindow(
            self._device, self._start + layout.size, ep_rank=self.rank_idx, ep_world=s.ep, ep_group=self.group
        )
        try:
            self.buffer = _view(self._ipc, self._start + layout.size)[self._start :]
            self._peers = self._ipc.peers + self._start

            def view(off, dtype, *dims):
                from math import prod

                return self.buffer[off : off + prod(dims) * dtype.itemsize].view(dtype).view(*dims)

            if self._fp8:
                self.x = view(layout.x, torch.float8_e4m3fn, s.capacity, s.hidden)
                self.x_sf = view(layout.x_sf, torch.float32, s.capacity, 1)
            else:
                self.x = view(layout.x, torch.uint8, s.capacity, s.hidden // 2)
                self.x_sf = view(layout.x_sf, torch.uint8, s.capacity, s.hidden // 32)
            if shared_shape is not None:
                from .block_fp8 import BlockFP8

                self._block = BlockFP8(s.capacity, shared_shape, self._device, self.dispatch_ces, self._trace)
                self._placement = self._block.placement if self._trace else None
            elif self.num_shared_experts:
                self.shared_x, self.shared_x_sf, *scratch = self._fp8_buffers(s.capacity, True)
                self._shared_scratch = tuple(scratch)
                if not self._hw8:
                    from .flash.hardware import distinct_streams

                    self._shared_pipeline = distinct_streams(2)
            self.topk_idx = view(layout.ids, torch.int64, s.capacity, s.topk)
            self.topk_weights = view(layout.scores, torch.float32, s.capacity, s.topk)
            self.returns = view(layout.returns, torch.bfloat16, s.capacity, s.topk, s.hidden)
            self.buffer[: s.ep * 256].zero_()
            self.topk_idx.fill_(-1)
            self.topk_weights.zero_()
            self._state = torch.zeros(68 + 2 * s.local_experts, dtype=torch.int32, device=self._device)
            torch.cuda.synchronize()
            dist.barrier(self.group)
            self._scratch = ()
            self._staged_input = None
            if flash:
                from .flash import FlashExperts

                self._staged_input = torch.empty((s.capacity, s.hidden), device=self._device, dtype=torch.bfloat16)
                ports = [t.data_ptr() for t in (self.x, self.x_sf, self._staged_input)]
                # The last word in the CE scratch area records the active return
                # layout on device. Graph replay bypasses Python schedule selection.
                ports.append(self._state[-1].data_ptr())
                self._flash = FlashExperts(geometry, self.rank_idx, self._ipc, ports, self._trace)
            if self._fp8:
                self._allocate()
            if self._hw8 or (s.flash and self.num_shared_experts and not self._fp8):
                from . import partition

                partition.prepare(self)
            self._plan = True
        except BaseException:
            self._ipc.close()
            raise

    def _fp8_buffers(self, rows, shared):
        h, i = self.hidden, self.intermediate_hidden

        def buf(cols, dtype):
            return torch.empty((rows, cols), device=self._device, dtype=dtype)

        return (
            buf(h, torch.float8_e4m3fn),
            buf(1, torch.float32),
            buf(2 * i, torch.bfloat16 if shared else torch.float32),
            buf(i, torch.float8_e4m3fn),
            buf(1, torch.float32),
            buf(h, torch.bfloat16),
        )

    def _allocate(self):
        s = self.shape

        def new(*dims, dtype=torch.int32):
            return torch.empty(dims, dtype=dtype, device=self._device)

        self._ordered = new(s.rows)
        if self._hw8:
            # Direct scatter uses the original route descriptors. W1 writes
            # BF16 activations which are requantized in place at double pitch.
            self._queue = new(s.rows // 64, 2)
            self._scratch = (
                new(s.rows, s.hidden, dtype=torch.uint8),
                new(s.rows, dtype=torch.float32),
                new(s.rows, s.intermediate, dtype=torch.bfloat16),
                new(s.rows, dtype=torch.float32),
            )
            return
        self._items = new(s.ep * s.slots, 2)
        self._queue = new(s.max_tiles, 4)
        self._weights = new(s.capacity, s.topk, dtype=torch.float32)
        if self._fp8:
            self._scratch = self._fp8_buffers(s.rows, False)
            return
        self._tags = new(s.rows, dtype=torch.uint64)
        self._scratch = tuple(
            new(s.rows, n // sub, dtype=dt) for n in [s.hidden, s.intermediate] for sub, dt in ((2, torch.uint8), (64, torch.uint16))
        )

    def _special(self, plan, y, x, ids, scores, fc1, fc2, taken, l1, l2, compact, shared_args):
        if compact[0] != compact[1]:
            # The dedicated kernel has a single format bit for both projections.
            if compact[0]:
                fc1 = getattr(l1, "full", None)
            else:
                fc2 = getattr(l2, "full", None)
            if fc1 is None or fc2 is None:
                raise ValueError("Keep the original transform result when only one Flash projection is compact")
        self._flash.call(plan, self._staged_input[: y.size(0)] if x is None else x, ids, scores, fc1, fc2, y, taken, shared_args)

    def _flash_mode(self):
        return int(self._state[-1].item()) if self._flash is not None else 0

    def routed_returns(self):
        """Diagnostic view of the active BF16 slots, outside capture only."""
        if self._plan is None or self.schedule is None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Read slots only after a completed forward")
        if self.schedule.backend == "fp8_hw":
            return self.returns.unflatten(-1, (-1, 4, 8, 2)).transpose(-3, -2).reshape_as(self.returns)
        if not self._flash_mode():
            return self.returns
        flash = self._flash
        slot = int(flash.state[0].item()) & 1
        *_, off, _, stride, size = flash_layout.window_layout(flash.geometry)
        byte = 4 * (flash_layout.SYM_HEADER + off + slot * stride)
        return _view(flash.ipc, size)[byte : byte + self.returns.nbytes].view(torch.bfloat16).view_as(self.returns)

    def _forward(self, y, l1, l2, taken, x, ids, scores, limit, shared_args=None):
        s = self.shape
        h, i = s.hidden, s.intermediate
        situ = self.activation == "situ"
        fc1 = _unpack(l1, s.local_experts, 2 * i, h, self._device, situ)
        fc2 = _unpack(l2, s.local_experts, h, i, self._device, situ)
        compact = fc1[1].size(1) == 1, fc2[1].size(1) == 1
        t = y.size(0)
        plan = select_schedule(
            s,
            t,
            compact=compact,
            activation_clamp=limit,
            comm_ces=self._ces,
            shared=shared_args is not None,
            activation=self.activation,
        )
        if plan.backend.startswith("flash"):
            self._special(plan, y, x, ids, scores, fc1, fc2, taken, l1, l2, compact, shared_args)
            self.schedule = plan
            return
        key = (plan, compact, limit)
        if key not in self._loaded:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up each schedule, clamp and packet format before capture")
            if not self._scratch:
                self._allocate()
            self._loaded[key] = (
                kernels.metadata(s, self.layout, plan),
                kernels.project(s, self.layout, plan, compact[0], True, limit),
                kernels.project(s, self.layout, plan, compact[1], False, None),
                kernels.finish(s, self.layout, plan),
            )
        route, up, down, join = self._loaded[key]
        p, r, st = self._peers, self.rank_idx, self._state
        a, sa, mid, sm = self._scratch
        route(
            p,
            st,
            r,
            t,
            0 if x is None else x.data_ptr(),
            ids.data_ptr(),
            scores.data_ptr(),
            self._weights.data_ptr(),
            self._items.data_ptr(),
            0 if taken is None else taken.data_ptr(),
            self._ordered.data_ptr(),
            self._queue.data_ptr(),
        )
        for kernel, (w, sf) in ((up, fc1), (down, fc2)):
            kernel(
                p,
                st,
                r,
                self._ordered.data_ptr(),
                self._queue.data_ptr(),
                a.data_ptr(),
                sa.data_ptr(),
                w.data_ptr(),
                sf.data_ptr(),
                mid.data_ptr(),
                sm.data_ptr(),
                self._tags.data_ptr(),
            )
        join(p, st, r)
        if t:
            vector[(t, h // 256)](
                self._ipc.local_address + self._start, st, self._weights, y, self.layout.returns // 2, 0, 256, h, s.topk, True, num_warps=2
            )
        self.schedule = plan

    def cu_placement(self):
        """SP-compatible placement masks for traced Flash calls."""
        if self._plan is None or not self._trace or not self.schedule:
            return None
        if self.schedule.backend == "fp8_hw":
            words = self._placement[:16].cpu().view(4, 4).tolist()
            return tuple(sum((v & 0xFFFFFFFF) << (j * 32) for j, v in enumerate(line)) for line in words)
        if self._flash_mode() != 1:
            return None
        a = self._flash
        words = a.state[8:20].cpu().view(3, 4).tolist()
        masks = [sum((word & 0xFFFFFFFF) << (32 * j) for j, word in enumerate(row)) for row in words]
        shared = 0
        if getattr(self, "_placement", None) is not None:
            shared = sum((v & 0xFFFFFFFF) << (j * 32) for j, v in enumerate(self._placement[12:16].tolist()))
        return masks[0], masks[1], 0, shared

    def destroy(self):
        if self._plan is None:
            return
        if self._flash is not None:
            self._flash = self._staged_input = None
        self._ipc.close()
        self._loaded.clear()
        self._scratch = ()
        for name in ("_items", "_ordered", "_queue", "_tags", "_weights", "_state"):
            setattr(self, name, None)
        self._shared_scratch = ()
        self._block = self._shared_pipeline = self.shared_x = self.shared_x_sf = None
        self._work_streams = self._credits = self._placement = self._lut = None
        self._plan = self.group = self.buffer = self._peers = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = self.returns = None


class FP4SPSymmBuffer(_Workspace):
    """W4A4 workspace with either a PTPC residual or an independent Block FP8 expert."""

    _fp8 = False

    def pack_weights(self, l1_weights, l2_weights):
        """Pack per-rank contiguous checkpoint shards. Interleaving is collective."""

        def pack():
            weights = transform_weights_for_fp4_sp_moe(l1_weights, l2_weights, self.activation)
            s = self.shape
            for pair, n, k in ((weights[0], 2 * s.intermediate, s.hidden), (weights[1], s.hidden, s.intermediate)):
                _unpack(pair, s.local_experts, n, k, self._device, self.activation == "situ")
            return weights

        if self.expert_layout == "contiguous":
            return pack()
        from ..runtime.group import collectively
        from .packing import interleave

        return interleave(collectively(self.group, pack), self.group)


class SPSymmBuffer(_Workspace):
    """Routed E4M3 activations with MXFP4 weights and optional dense PTPC expert."""

    _fp8 = True

    def _routed_fp8(self, y, l1, l2, taken, x, ids, scores, limit, fast):
        from . import fp8
        from .fp8_fabric import transport
        from .schedule import Schedule
        import triton

        s = self.shape
        h, i = s.hidden, s.intermediate
        t = y.size(0)
        pairs = (packing.validate(l1, 2 * i, h, self._device, s.local_experts), packing.validate(l2, h, i, self._device, s.local_experts))
        plan = Schedule("fp8_fabric", FP8_TILE_ROWS, 0, min(512, s.rows // 4))
        if plan not in self._loaded:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up W4A8 before capture")
            self._loaded[plan] = (
                kernels.metadata(s, self.layout, plan),
                transport(s, self.layout, plan, False),
                transport(s, self.layout, plan, True),
                kernels.finish(s, self.layout, plan),
            )
        route, gather, scatter, join = self._loaded[plan]
        p, r, st = self._peers, self.rank_idx, self._state
        a, sa, *scratch = self._scratch
        if x is not None and t:
            fp8.quantize[(t,)](x, self.x, self.x_sf, h, triton.next_power_of_2(h), num_warps=4)
        route(
            p,
            st,
            r,
            t,
            0,
            ids.data_ptr(),
            scores.data_ptr(),
            self._weights.data_ptr(),
            self._items.data_ptr(),
            0 if taken is None else taken.data_ptr(),
            self._ordered.data_ptr(),
            self._queue.data_ptr(),
        )
        args = (p, st, r, self._queue.data_ptr(), self._ordered.data_ptr())
        gather(*args, a.data_ptr(), sa.data_ptr())
        fp8.projections((a, sa), scratch, pairs, limit, fast, queue=self._queue, state=st)
        scatter(*args, scratch[-1].data_ptr(), 0)
        join(p, st, r)
        if t:
            vector[(t, h // 256)](
                self._ipc.local_address + self._start, st, self._weights, y, self.layout.returns // 2, 0, 256, h, s.topk, True, num_warps=2
            )
        self.schedule = plan


def get_symm_buffer_for_fp4_sp_moe(
    group,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    activation="swiglu",
    num_shared_experts=0,
    *,
    cache_dir=None,
    shared_fp8_fp8_ptpc=None,
    expert_layout="contiguous",
    shared_shape=None,
):
    """Create a W4A4 workspace outside graph capture.

    For EP16 SiTU (4/25), choose expert_layout="interleaved" to assign
    logical ID e to rank e % 16, local slot e // 16. Use a PPU process
    group and call buffer.pack_weights() collectively on contiguous shards.
    Set num_shared_experts=1 and shared_shape=(hidden, intermediate) to
    allocate a separate Block FP8 path with its own input and output.
    """
    return FP4SPSymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        activation,
        num_shared_experts,
        cache_dir=cache_dir,
        shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc,
        expert_layout=expert_layout,
        shared_shape=shared_shape,
    )


def get_symm_buffer_for_sp_moe(
    group,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    activation="swiglu",
    num_shared_experts=0,
    *,
    cache_dir=None,
    shared_fp8_fp8_ptpc=None,
):
    return SPSymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        activation,
        num_shared_experts,
        cache_dir=cache_dir,
        shared_fp8_fp8_ptpc=shared_fp8_fp8_ptpc,
    )


def fp4_fp4_sp_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    cumulative_local_expert_recv_stats=None,
    recipe=(1, 1, 32),
    activation="swiglu",
    activation_clamp=None,
    fast_math=True,
    shared_l1_weights=None,
    shared_l2_weights=None,
    shared_recipe=None,
    *,
    routed_inputs=None,
    shared_input=None,
    shared_output=None,
):
    """Write the routed result to y. SiTU requires activation_clamp=None.

    For an independent shared expert, supply BF16 shared_input and
    shared_output [T, shared_hidden]. Each shared weight pair consists of
    E4M3 [1,N,K] and FP32 scales [1,N/128,K/128]. Shared FC1 contains gate
    followed by up. The shared output is written separately, without a sum.
    Warm up each shape and call mode before graph capture.
    """
    return _decode(
        False,
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        cumulative_local_expert_recv_stats,
        recipe,
        activation,
        activation_clamp,
        fast_math,
        shared_l1_weights,
        shared_l2_weights,
        shared_recipe,
        routed_inputs,
        shared_input,
        shared_output,
    )


def fp8_fp4_sp_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    cumulative_local_expert_recv_stats=None,
    recipe=(1, 1, 32),
    activation="swiglu",
    activation_clamp=None,
    fast_math=True,
    shared_l1_weights=None,
    shared_l2_weights=None,
    shared_recipe=None,
    *,
    routed_inputs=None,
):
    return _decode(
        True,
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        cumulative_local_expert_recv_stats,
        recipe,
        activation,
        activation_clamp,
        fast_math,
        shared_l1_weights,
        shared_l2_weights,
        shared_recipe,
        routed_inputs,
    )


def _decode(
    fp8_mode,
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    cumulative_local_expert_recv_stats,
    recipe,
    activation,
    activation_clamp,
    fast_math,
    shared_l1_weights,
    shared_l2_weights,
    shared_recipe,
    routed_inputs,
    shared_input=None,
    shared_output=None,
):
    b = sym_buffer
    expected = SPSymmBuffer if fp8_mode else FP4SPSymmBuffer
    if not isinstance(b, expected):
        raise TypeError(f"Expected {expected.__name__}")
    if b._plan is None:
        raise ValueError("Expected a live SP workspace")
    if fp8_mode and type(fast_math) is not bool:
        raise TypeError("fast_math must be a Python bool")
    shared = shared_l1_weights is not None or shared_l2_weights is not None
    if shared_recipe is not None or (shared and not b.num_shared_experts):
        raise ValueError("Expected shared_recipe=None and a workspace with a shared expert")
    if not isinstance(recipe, (tuple, list)) or len(recipe) != 3 or not all(type(v) is int for v in recipe) or tuple(recipe) != (1, 1, 32):
        raise ValueError("Expected recipe (1, 1, 32)")
    if activation != b.activation:
        raise ValueError("Activation must match the workspace")
    if activation == "situ" and activation_clamp is not None:
        raise ValueError("SiTU does not use activation_clamp")
    if (shared_input is not None or shared_output is not None) and not (shared and b._block is not None):
        raise ValueError("Independent shared input/output require Block FP8 weights")
    clamp = check_clamp(activation_clamp)
    s, device = b.shape, b._device
    if torch.cuda.current_device() != device.index or not isinstance(y, torch.Tensor) or y.ndim != 2 or y.size(0) > s.capacity:
        raise ValueError("Invalid output shape, device or capacity")
    t = y.size(0)
    _check(y, device, (t, s.hidden), torch.bfloat16)
    stats = cumulative_local_expert_recv_stats
    if stats is not None:
        _check(stats, device, (s.local_experts,), torch.int32)
    if routed_inputs is not None:
        if not isinstance(routed_inputs, (tuple, list)) or len(routed_inputs) != 3:
            raise ValueError("Expected BF16 input, IDs and routing weights")
        x, ids, scores = routed_inputs
        _check(x, device, (t, s.hidden), torch.bfloat16, 16)
        if any(not isinstance(v, torch.Tensor) for v in (ids, scores)):
            raise ValueError("Invalid routing tensors")
        if any(_overlap(a, v) for a in (b.x[:t], b.x_sf[:t]) for v in (x, ids, scores)):
            raise ValueError("Input overlap with staging storage")
    else:
        x, ids, scores = None, b.topk_idx[:t], b.topk_weights[:t]
    if _overlap(y, ids) or _overlap(y, scores):
        raise ValueError("Output overlap with routing metadata")
    _check(ids, device, (t, s.topk), torch.int64)
    _check(scores, device, (t, s.topk), torch.float32)
    if b._trace:
        if b._flash is not None:
            b._flash.state[8:24].zero_()
        if getattr(b, "_placement", None) is not None:
            b._placement.zero_()
    branch = dense = refill = None
    if shared and b._block is not None:
        b._block.check(t, shared_input, shared_output, shared_l1_weights, shared_l2_weights)
        if any(
            _overlap(shared_output, v)
            for v in (y, x, ids, scores, stats, shared_input, b.buffer, *shared_l1_weights, *shared_l2_weights, *l1_weights, *l2_weights)
            if isinstance(v, torch.Tensor)
        ):
            raise ValueError("Shared output aliases live storage")
        if any(_overlap(shared_input, v) for v in (y, stats, b.buffer) if v is not None):
            raise ValueError("Shared input aliases writable storage")
        branch = b._block.launch(shared_input, shared_output, shared_l1_weights, shared_l2_weights)
        try:
            return b._forward(y, l1_weights, l2_weights, stats, x, ids, scores, clamp)
        finally:
            if branch is not None:
                torch.cuda.current_stream().wait_stream(branch)
    if shared:
        from . import fp8

        h, i = s.hidden, s.intermediate
        dense = (packing.validate(shared_l1_weights, 2 * i, h, device), packing.validate(shared_l2_weights, h, i, device))
        _check(b.shared_x, device, (s.capacity, h), torch.float8_e4m3fn)
        _check(b.shared_x_sf, device, (s.capacity, 1), torch.float32)
    if b._hw8:
        from . import partition

        pairs = (
            packing.validate(l1_weights, 2 * s.intermediate, s.hidden, device, s.local_experts),
            packing.validate(l2_weights, s.hidden, s.intermediate, device, s.local_experts),
        )
        return partition.partitioned(b, y, pairs, x, ids, scores, stats, clamp, fast_math, dense)
    if shared and t:
        parent = torch.cuda.current_stream()
        first, spare = b._shared_pipeline
        branch = spare if first.cuda_stream == parent.cuda_stream else first
        compact = all(
            isinstance(w, (tuple, list)) and len(w) == 2 and isinstance(w[1], torch.Tensor) and w[1].dtype == torch.int32
            for w in (l1_weights, l2_weights)
        )
        if b._flash is not None and t == 160 and clamp == 10.0 and b.dispatch_ces <= 4 and compact:
            from . import partition

            refill = partition.shared_args(b, dense)
        else:
            branch.wait_stream(parent)
            with torch.cuda.stream(branch):
                fp8.projections((b.shared_x, b.shared_x_sf), b._shared_scratch, dense, clamp, False, tokens=t)
    try:
        if fp8_mode:
            b._routed_fp8(y, l1_weights, l2_weights, stats, x, ids, scores, clamp, fast_math)
        else:
            b._forward(y, l1_weights, l2_weights, stats, x, ids, scores, clamp, refill)
    finally:
        if branch is not None and refill is None:
            parent.wait_stream(branch)
    if branch is not None and refill is None:
        y.add_(b._shared_scratch[-1][:t])
