"""Graph-replayable expert routing and tensor-parallel MoE on mapped PPUs."""

import torch

from ...jit import compile_once
from ...profiler.intervals import KernelIntervals
from ._runtime import PeerPlan, check, raw_device
from .grouped import compile_tiles
from .low_precision import _pack
from .peer import launch, library


def tile_capacity(slots, experts):
    """Upper bound on sum(ceil(count[e] / 64)) over all route distributions."""
    if slots < 1 or not 1 <= experts <= 1024:
        raise ValueError("Expected positive slots and 1..1024 local experts")
    return min(slots, (slots + 63) // 64 + experts - 1)


class DynamicMoE(PeerPlan):
    """BF16 SwiGLU experts. Routes, weights and scores may change at replay.

    EP owns a contiguous expert range. TP owns a shard of every intermediate
    dimension and requires identical x, ids and scores on all ranks. Use -1
    for padding. Out-of-domain IDs are masked by the device before addressing.
    The returned output is borrowed until the next call.
    """

    def __init__(self, ctx, tokens, top, experts, hidden, width, *, mode="ep", precision="bf16", profile=False):
        super().__init__(ctx, tokens, top, experts, hidden, width, mode, precision, profile)
        if mode not in ("ep", "ar", "rs") or precision not in ("bf16", "mxfp8", "prepacked"):
            raise ValueError("Expected ep/ar/rs and bf16/mxfp8/prepacked")
        if min(tokens, top, hidden, width) < 1 or hidden % 64 or width % 64 or (mode == "rs" and tokens % ctx.world_size):
            raise ValueError("Require positive shapes, H and I aligned to 64, and equal RS shards")
        self.ep = mode == "ep"
        self.rank = ctx.rank if self.ep else 0
        self.peers = ctx.world_size if self.ep else 1
        self.base = 0 if self.ep else ctx.rank
        self.tokens, self.top, self.experts, self.hidden, self.width = tokens, top, experts, hidden, width
        self.slots = slots = tokens * top
        size = slots * self.peers
        tiles = tile_capacity(size, experts)
        rows = tiles * 64
        if max(rows * max(hidden, width), experts * width * hidden, size * hidden) * 2 >= 2**31:
            raise ValueError("Workspace exceeds 32-bit indexing")
        compile_once(library, ctx.group)
        self.mx = ("bf16", "mxfp8", "prepacked").index(precision)
        self.tags = ctx.empty_symmetric((size,), torch.int32)
        self.data = ctx.empty_symmetric((size, hidden + hidden // 32 if self.mx else hidden * 2), torch.uint8)
        self.returned = ctx.empty_symmetric((slots, hidden))
        self.keys = torch.empty(tiles, dtype=torch.int32, device=ctx.device)
        self.codes = self.keys.new_empty((tiles, 64))
        self.x = self.returned.local.new_zeros((rows, hidden))
        self.z = self.x.new_empty((rows, width))
        self.y = torch.empty_like(self.x)
        count = tokens // ctx.world_size if mode == "rs" else tokens
        self.offset = count * ctx.rank if mode == "rs" else 0
        self.out = self.x.new_empty((count, hidden))
        self.trace = KernelIntervals(("dispatch", "route", "unpack", "return", "reduce"), rows, ctx.device) if profile else None
        self.device = raw_device(self.stream)
        self.first = compile_tiles(experts, width, hidden, tiles, 64, "fc1", ctx=ctx, skip_empty=bool(self.mx))
        self.second = compile_tiles(experts, hidden, width, tiles, 64, "fc2", ctx=ctx, skip_empty=bool(self.mx))

    def _dispatch(self, x, ids, *, packed=None):
        """Publish routes and payloads. The caller owns subsequent local reads."""
        trace = self.trace.buffer if self.trace else None
        rows = len(self.x)
        self.tags.local.fill_(-1)
        if packed is None:
            packed = _pack(x, True) if self.mx == 2 else (None, None)
        pre, scales = packed
        if self.ep:
            self.sync()
        launch(
            "dispatch_rows",
            x,
            ids,
            self.data.peer_ptrs[self.base :],
            self.tags.peer_ptrs[self.base :],
            pre,
            scales,
            trace,
            rows,
            self.slots,
            self.top,
            self.hidden,
            self.experts,
            self.rank,
            self.peers,
            self.mx,
        )
        if self.ep:
            self.sync()

    def __call__(self, x, ids, scores, w1, w2):
        import tvm_ffi

        self.validate()
        check(x, (self.tokens, self.hidden))
        check(ids, (self.tokens, self.top), torch.int64)
        check(scores, ids.shape, torch.float32)
        check(w1, (self.experts, 2 * self.width, self.hidden))
        check(w2, (self.experts, self.hidden, self.width))
        rows = len(self.x)
        trace = self.trace.buffer if self.trace else None
        self.keys.zero_()
        self.codes.fill_(-1)
        self.returned.local.zero_()
        self._dispatch(x, ids)
        launch(
            "prepare_tiles",
            self.tags.local,
            self.keys,
            self.codes,
            self.data.local,
            self.x,
            trace,
            rows,
            self.slots * self.peers,
            self.experts,
            rows,
            self.hidden,
            int(bool(self.mx)),
        )
        with tvm_ffi.use_raw_stream(self.device, self.stream.cuda_stream):
            self.first(self.x, w1, self.keys, self.codes, self.z)
            self.second(self.z, w2, self.keys, self.codes, self.y)
        launch("scatter_rows", self.y, self.codes, self.returned.peer_ptrs, trace, rows, self.slots, self.hidden, rows, self.base)
        self.sync()
        launch(
            "reduce_routes",
            self.returned.peer_ptrs,
            scores,
            self.out,
            trace,
            rows,
            self.top,
            self.hidden,
            self.rank,
            1 if self.ep else self.ctx.world_size,
            self.offset,
            len(self.out),
        )
        if not self.ep:
            self.sync()
        return self.out


class ReplicatedDecode(PeerPlan):
    """Single-token EP. All ranks supply identical input, IDs and scores."""

    def __init__(self, ctx, top, experts, hidden, width):
        super().__init__(ctx, top, experts, hidden, width)
        if min(top, experts, hidden, width) <= 0 or hidden % 8 or width % 8 or top > 65535:
            raise ValueError("Expected positive dimensions, H and I divisible by eight and TopK <= 65535")
        if max(2 * experts * width * hidden, top * width, top * hidden, experts * ctx.world_size) >= 2**31:
            raise ValueError("Decode indexing overflow")
        compile_once(library, ctx.group)
        self.top, self.experts, self.hidden, self.width = top, experts, hidden, width
        self.parts = ctx.empty_symmetric((top, hidden))
        self.z = self.parts.local.new_empty((top, width))
        self.out = self.z.new_empty((1, hidden))

    def __call__(self, x, ids, scores, w1, w2):
        self.validate()
        check(x, (1, self.hidden))
        check(ids, (1, self.top), torch.int64)
        check(scores, ids.shape, torch.float32)
        check(w1, (self.experts, 2 * self.width, self.hidden))
        check(w2, (self.experts, self.hidden, self.width))
        launch(
            "decode_local",
            x,
            ids,
            w1,
            w2,
            self.z,
            self.parts.local,
            self.ctx.rank * self.experts,
            self.experts,
            self.hidden,
            self.width,
            self.top,
        )
        self.sync()
        launch("decode_combine", self.parts.peer_ptrs, ids, scores, self.out, self.top, self.hidden, self.experts, self.ctx.world_size)
        self.sync()
        return self.out
