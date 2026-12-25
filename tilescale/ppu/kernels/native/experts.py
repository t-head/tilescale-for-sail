"""Bounded BF16 expert workspaces with static routing and direct peer I/O."""

import torch
import torch.distributed as dist

from ...collectives import allgather
from ...runtime.group import agree, collectively
from ._runtime import PeerPlan, check, launch
from .projection import compile_kernel


def schedule(ids, rank, experts, capacity):
    """[source, tokens, top_k] -> lists of (source, local expert, flat slots).

    Sort only at plan construction. Token duplicates are distinct slots.
    A negative one is padding. Each tile belongs to one source and expert.
    """
    world, tokens, top = ids.shape
    if (
        ids.device.type != "cpu"
        or ids.dtype not in (torch.int32, torch.int64)
        or min(world, experts, capacity, top) < 1
        or rank not in range(world)
        or ((ids < -1) | (ids >= world * experts)).any()
    ):
        raise ValueError("Invalid CPU routing table")
    for start in range(0, tokens, capacity):
        blocks = []
        for source, chunk in enumerate(ids[:, start : start + capacity]):
            values = chunk.flatten()
            rows = ((values >= rank * experts) & (values < (rank + 1) * experts)).nonzero().flatten()
            sorted_ids, order = values[rows].sort(stable=True)
            keys, counts = sorted_ids.unique_consecutive(return_counts=True)
            for expert, slots in zip(keys.tolist(), rows[order].split(counts.tolist()), strict=True):
                for tile in slots.split(64):
                    blocks.append([source, expert % experts, *tile.tolist(), *([-1] * (64 - len(tile)))])
        yield blocks


def _expert(world, capacity, top, experts, hidden, width, blocks, workers, stage):
    from ... import language as T

    # FC1 gathers directly from the token owner. FC2 writes distinct route
    # slots back to the owner, so duplicate expert choices need no atomics.
    first = stage == "fc1"
    second = stage == "fc2"
    bm, bn, bk = 64, 128, 32
    cols = hidden if second else width
    inner = width if second else hidden
    tasks = blocks * (cols // bn)
    grid = min(workers, tasks)
    wrows = 2 * cols if first else cols
    src_shape = (capacity, hidden)
    partial_shape = (capacity * top, cols)
    work_shape = (blocks * bm, width) if first or second else (capacity, width)

    @T.prim_func
    def expert(
        src: T.Tensor((world,), T.ptr),
        weight: T.Tensor((experts, wrows, inner), T.bfloat16),
        meta: T.Tensor((blocks, 66), T.int32),
        work: T.Tensor(work_shape, T.bfloat16),
        dst: T.Tensor((world,), T.ptr),
        valid: T.int32,
    ):
        with T.Kernel(grid, threads=128) as worker:
            a = T.alloc_shared((bm, bk), T.bfloat16)
            w = T.alloc_shared((bn, bk), T.bfloat16)
            u = T.alloc_shared((bn, bk), T.bfloat16)
            acc = T.alloc_fragment((bm, bn), T.float32)
            up = T.alloc_fragment((bm, bn), T.float32)
            for wave in T.serial(T.ceildiv(tasks, grid)):
                job = wave * grid + worker
                tile = job // (cols // bn)
                col = job % (cols // bn) * bn
                if tile < valid:
                    peer = meta[tile, 0]
                    eid = meta[tile, 1]
                    x = T.make_tensor(src[peer], src_shape, T.bfloat16)
                    T.clear(acc)
                    if first:
                        T.clear(up)
                    for part in T.serial(inner // bk):
                        if second:
                            T.copy(work[tile * bm, part * bk], a)
                        else:
                            for i, j in T.Parallel(bm, bk):
                                row = T.max(meta[tile, i + 2], 0) // top
                                a[i, j] = x[row, part * bk + j]
                        T.copy(weight[eid, col, part * bk], w)
                        T.gemm(a, w, acc, transpose_B=True)
                        if first:
                            T.copy(weight[eid, cols + col, part * bk], u)
                            T.gemm(a, u, up, transpose_B=True)
                    if first:
                        for i, j in T.Parallel(bm, bn):
                            acc[i, j] = acc[i, j] / (1.0 + T.exp(-acc[i, j])) * up[i, j]
                        T.copy(acc, work[tile * bm, col])
                    else:
                        out = T.make_tensor(dst[peer], partial_shape, T.bfloat16)
                        for i, j in T.Parallel(bm, bn):
                            if meta[tile, i + 2] >= 0:
                                out[meta[tile, i + 2], col + j] = T.cast(acc[i, j], T.bfloat16)

    return expert


class RoutedExperts(PeerPlan):
    """Rebuild on routing changes. Local weights are [E,2I,H] and [E,H,I]."""

    def __init__(self, ctx, ids, experts, hidden, width, *, capacity=256, workers=78):
        super().__init__(ctx, experts, hidden, width, capacity, workers)

        def validate():
            if (
                ids.ndim != 2
                or ids.dtype not in (torch.int32, torch.int64)
                or ids.device != ctx.device
                or min(ids.size(1), experts, hidden, width, capacity, workers) < 1
                or hidden % 128
                or width % 128
            ):
                raise ValueError("Expected integer routes and H,I aligned to 128")

        collectively(ctx.group, validate, "expert configuration")
        self.tokens, top = ids.shape
        agree(top, ctx.group)
        length = torch.tensor([len(ids)], device=ids.device)
        total = int(allgather(length, ctx.group).max().item())
        if not total:
            raise ValueError("At least one rank must own tokens")
        padded = torch.full((total, top), -1, device=ids.device, dtype=torch.int64)
        padded[: len(ids)].copy_(ids)
        table = allgather(padded, ctx.group).cpu()
        self.top, self.capacity = top, capacity
        self.experts, self.hidden, self.width = experts, hidden, width
        assignments = list(schedule(table, ctx.rank, experts, capacity))
        count = max(1, max(map(len, assignments)))
        size = torch.tensor([count], device=ids.device)
        dist.all_reduce(size, op=dist.ReduceOp.MAX, group=ctx.group)
        blocks = int(size.item())
        if max(blocks * 64 * width, capacity * top * hidden, experts * 2 * hidden * width) >= 2**31:
            raise ValueError("Expert plan exceeds 32-bit indexing")
        self.jobs = []
        for chunk in assignments:
            metadata = torch.zeros((blocks, 66), device=ids.device, dtype=torch.int32)
            if chunk:
                metadata[: len(chunk)] = torch.tensor(chunk, device=ids.device, dtype=torch.int32)
            self.jobs.append((metadata, len(chunk)))
        self.x = ctx.empty_symmetric((capacity, hidden))
        self.returned = ctx.empty_symmetric((capacity * top, hidden))
        self.work = torch.empty((blocks * 64, width), device=ids.device, dtype=torch.bfloat16)
        args = (ctx.world_size, capacity, top, experts, hidden, width, blocks, workers)
        self.first, self.second = [compile_kernel(_expert(*args, stage), ctx.group) for stage in ("fc1", "fc2")]

    def __call__(self, x, w1, w2, scores):
        self.validate()
        check(x, (self.tokens, self.hidden))
        check(w1, (self.experts, 2 * self.width, self.hidden))
        check(w2, (self.experts, self.hidden, self.width))
        check(scores, (self.tokens, self.top), torch.float32)
        out = torch.empty_like(x)
        for step, (meta, count) in enumerate(self.jobs):
            start = step * self.capacity
            chunk = x[start : start + self.capacity]
            length = len(chunk)
            self.x.local[:length].copy_(chunk)
            self.returned.local.zero_()
            self.sync()
            if count:
                args = (meta, self.work, self.returned.peer_ptrs, count)
                self.first(self.x.peer_ptrs, w1, *args)
                self.second(self.x.peer_ptrs, w2, *args)
            self.sync()
            if length:
                launch("combine", self.returned.local, scores[start:], out[start:], length, self.top, self.hidden)
        return out


class GroupedGemm:
    """Fixed routing, one local launch for all experts. Weights are [E,N,K]."""

    def __init__(self, ids, experts, n, k, *, workers=78):
        import tilelang

        if ids.ndim != 1 or min(len(ids), experts, n, k, workers) <= 0 or k % 32 or n % 128 or (ids < 0).any().item():
            raise ValueError("Need one expert per row and aligned N,K")
        blocks = next(schedule(ids.cpu().reshape(1, -1, 1), 0, experts, len(ids)))
        self.shape = (len(ids), k)
        self.weight_shape = (experts, n, k)
        self.meta = torch.tensor(blocks, dtype=torch.int32, device="cuda")
        self.x = torch.empty(self.shape, dtype=torch.bfloat16, device="cuda")
        self.y = self.x.new_empty((len(ids), n))
        self.src, self.dst = [torch.tensor([t.data_ptr()], device="cuda", dtype=torch.int64) for t in (self.x, self.y)]
        self.stream = torch.cuda.current_stream()
        kernel = _expert(1, len(ids), 1, experts, k, n, len(blocks), workers, "local")
        self.op = tilelang.compile(kernel, target="ppu", execution_backend="tvm_ffi")

    def __call__(self, x, w):
        check(x, self.shape)
        check(w, self.weight_shape)
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Grouped GEMM requires its owning stream")
        self.x.copy_(x)
        self.op(self.src, w, self.meta, self.y, self.dst, len(self.meta))
        return self.y
