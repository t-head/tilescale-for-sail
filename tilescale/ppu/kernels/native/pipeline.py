"""EP8 with coalesced expert tiles and independent transfer and compute streams."""

from typing import NamedTuple

import torch
import torch.distributed as dist

from ...collectives import allgather
from ...runtime.group import agree, collectively
from ._runtime import PeerPlan, check, launch, library, raw_device
from .grouped import compile_tiles


def packed_schedule(table, rank, experts, capacity, bm):
    """Coalesce sources by expert. Encode the source using a fixed capacity stride, even in the last chunk."""
    world, tokens, top = table.shape
    if min(world, experts, capacity, top, bm) < 1 or rank not in range(world) or ((table < -1) | (table >= world * experts)).any():
        raise ValueError("Invalid routes")
    for start in range(0, tokens, capacity):
        chunk = table[:, start : start + capacity]
        values = chunk.flatten()
        rows = ((values >= rank * experts) & (values < (rank + 1) * experts)).nonzero().flatten()
        keys, order = values[rows].sort(stable=True)
        keys, count = keys.unique_consecutive(return_counts=True)
        flat = rows[order]
        stride = chunk.size(1) * top
        codes = flat // stride * (capacity * top) + flat % stride
        tiles = []
        for eid, slots in zip(keys.tolist(), codes.split(count.tolist()), strict=True):
            for block in slots.split(bm):
                tiles.append((eid % experts, [*block.tolist(), *([-1] * (bm - len(block)))]))
        yield tiles


class _Batch(NamedTuple):
    gather: tuple
    scatter: tuple | None
    x: torch.Tensor
    activation: torch.Tensor
    y: torch.Tensor
    experts: torch.Tensor
    indices: torch.Tensor
    joined: tuple | None


def split_tiles(size, splits, hidden, width):
    """Return the first FC1 tile count and whether to run one FC2 over both spans."""
    if splits == 1 or size < 2:
        return size, False
    if hidden < 2048:
        return (size + 1) // 2, False
    # Aim for about 120 CTAs in the leading projection, leaving enough
    # compute to cover the second gather while minimizing exposed traffic.
    columns = width // 64
    return min(size // 2, max(1, (120 + columns // 2) // columns)), True


class PipelinedExperts(PeerPlan):
    """Fixed EP8 routes. Uses one or two batches per capacity chunk and returns a borrowed tensor."""

    def __init__(self, ctx, ids, experts, hidden, width, *, capacity=1024, splits=None):

        super().__init__(ctx, experts, hidden, width, capacity, splits, flag_count=8)

        def validate():
            if (
                ctx.world_size != 8
                or ids.ndim != 2
                or ids.dtype not in (torch.int32, torch.int64)
                or ids.device != ctx.device
                or min(ids.size(1), experts, hidden, width, capacity) < 1
                or hidden % 64
                or width % 64
                or splits not in (None, 1, 2)
            ):
                raise ValueError("Expected EP8, integer routes and H,I aligned to 64 and one or two splits")

        collectively(ctx.group, validate, "EP configuration")
        self.tokens, top = ids.shape
        agree(top, ctx.group)
        total = int(allgather(ids.new_tensor([len(ids)]), ctx.group).max().item())
        if not total or max(capacity * top * hidden, total * top, total * hidden, experts * 2 * hidden * width) >= 2**31:
            raise ValueError("Expected nonempty routing and 32-bit indexing")
        capacity = min(capacity, total)
        padded = torch.full((total, top), -1, dtype=torch.int64, device=ids.device)
        padded[: len(ids)].copy_(ids)
        table = allgather(padded, ctx.group).cpu()
        bm = 64 if hidden >= 2048 else 32
        assignments = list(packed_schedule(table, ctx.rank, experts, capacity, bm))
        size = ids.new_tensor([max(1, max(map(len, assignments)))])
        dist.all_reduce(size, op=dist.ReduceOp.MAX, group=ctx.group)
        count = int(size.item())
        if splits is None:
            splits = 2 if count * bm >= 1536 else 1
        self.splits = splits
        rows = bm * count
        if max(hidden, width) * rows >= 2**31:
            raise ValueError("EP workspace exceeds 32-bit indexing")
        self.masked = bool((table == -1).any())
        self.top, self.capacity = top, capacity
        self.experts, self.hidden, self.width = experts, hidden, width
        self.x = ctx.empty_symmetric((capacity, hidden))
        self.returned = ctx.empty_symmetric((capacity * top, hidden))
        self.output = self.x.local.new_empty((self.tokens, hidden))
        self.io = torch.cuda.Stream()
        self.start = torch.cuda.Event()
        self.end = torch.cuda.Event()
        self.loaded = torch.cuda.Event()
        self.done = torch.cuda.Event()
        self.device = raw_device(self.stream)
        # A wider K tile amortizes the copy pipeline on long expert projections.
        bk = 64 if hidden >= 2048 else 32
        self.first = compile_tiles(experts, width, hidden, count, bm, "fc1", ctx=ctx, bk=bk)
        self.second = compile_tiles(experts, hidden, width, count, bm, "fc2", ctx=ctx, bk=bk)
        # The separate FC2 and transfer stay available as a serial reference.
        self.fused = None
        if hidden >= 2048:
            self.fused = compile_tiles(experts, hidden, width, count, bm, "fc2", ctx=ctx, bk=bk, slots=capacity * top)
        self.transfer = library().route8
        self.jobs = []
        a, z, y = [self.x.local.new_empty((rows, n)) for n in (hidden, width, hidden)]
        for tiles in assignments:
            jobs = []
            size = len(tiles)
            if tiles:
                keys, codes = zip(*tiles, strict=True)
                keys = torch.tensor(keys, device=ids.device, dtype=torch.int32)
                indices = torch.tensor(codes, device=ids.device, dtype=torch.int32)
                cut, join = split_tiles(size, splits, hidden, width)
                for start, stop in ((0, cut), (cut, size)):
                    if start == stop:
                        continue
                    span = slice(start * bm, stop * bm)
                    get_limit = (80 if join else 32) if start else 0
                    get = (
                        self.x.peer_ptrs.data_ptr(),
                        a[span].data_ptr(),
                        indices[start:].data_ptr(),
                        len(a[span]),
                        top,
                        capacity,
                        hidden,
                        get_limit,
                        0,
                    )
                    # A joined FC2 scatters the complete output after both gathers.
                    put = None
                    if not join or start == 0:
                        length = (size if join else stop - start) * bm
                        put_limit = 32 if not join and stop < size else 0
                        put = (
                            self.returned.peer_ptrs.data_ptr(),
                            y[span].data_ptr(),
                            indices[start:].data_ptr(),
                            length,
                            top,
                            capacity,
                            hidden,
                            put_limit,
                            1,
                        )
                    joined = (z[: size * bm], keys, indices, y[: size * bm]) if join and not start else None
                    jobs.append(_Batch(get, put, a[span], z[span], y[span], keys[start:stop], indices[start:stop], joined))
            self.jobs.append(jobs)

    def _copy(self, s, params):
        status = self.transfer(s.cuda_stream, *params)
        if status:
            raise RuntimeError(f"EP transfer failed with HGGC status {status}")

    def _run(self, jobs, w1, w2, overlap, fuse_return):
        s = self.stream
        io = self.io if overlap else s
        a = jobs[0]

        def project_back(activation, keys, indices, out):
            if fuse_return:
                self.fused(activation, w2, keys, indices, self.returned.peer_ptrs)
            else:
                self.second(activation, w2, keys, indices, out)
                self._copy(s, a.scatter)

        self._copy(s, a.gather)
        if len(jobs) == 1:
            self.first(a.x, w1, a.experts, a.indices, a.activation)
            project_back(a.activation, a.experts, a.indices, a.y)
            return

        b = jobs[1]
        if overlap:
            self.start.record(s)
            io.wait_event(self.start)
        self._copy(io, b.gather)
        if overlap:
            self.loaded.record(io)
        self.first(a.x, w1, a.experts, a.indices, a.activation)
        if b.scatter is None:
            # Both views share one workspace. Join the transfer stream before
            # consuming its span and launch a full grid for the down projection.
            if overlap:
                s.wait_event(self.loaded)
            self.first(b.x, w1, b.experts, b.indices, b.activation)
            project_back(*a.joined)
            return

        self.second(a.activation, w2, a.experts, a.indices, a.y)
        if overlap:
            self.done.record(s)
            io.wait_event(self.done)
        self._copy(io, a.scatter)
        if overlap:
            self.end.record(io)
            s.wait_event(self.loaded)
        self.first(b.x, w1, b.experts, b.indices, b.activation)
        self.second(b.activation, w2, b.experts, b.indices, b.y)
        if overlap:
            s.wait_event(self.end)
        self._copy(s, b.scatter)

    def __call__(self, x, w1, w2, scores, *, overlap=True, fuse_return=None):
        """Overlap gathers and, for wide experts, return FC2 tiles directly.

        overlap=False selects the separate serial reference by default.
        Set fuse_return=True to keep direct writes while serializing gathers.
        """
        import tvm_ffi

        self.validate()
        fuse_return = self.fused is not None and (overlap if fuse_return is None else fuse_return)
        check(x, (self.tokens, self.hidden))
        check(w1, (self.experts, 2 * self.width, self.hidden))
        check(w2, (self.experts, self.hidden, self.width))
        check(scores, (self.tokens, self.top), torch.float32)
        with tvm_ffi.use_raw_stream(self.device, self.stream.cuda_stream):
            for step, jobs in enumerate(self.jobs):
                start = step * self.capacity
                chunk = x[start : start + self.capacity]
                self.x.local[: len(chunk)].copy_(chunk)
                if self.masked:
                    self.returned.local.zero_()
                launch("sync8", self.flags.peer_ptrs, self.ctx.rank)
                if jobs:
                    self._run(jobs, w1, w2, overlap, fuse_return)
                launch("sync8", self.flags.peer_ptrs, self.ctx.rank)
                if len(chunk):
                    launch("combine", self.returned.local, scores[start:], self.output[start:], len(chunk), self.top, self.hidden)
        return self.output
