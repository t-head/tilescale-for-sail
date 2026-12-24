"""BF16 GEMM publishing tiles directly into symmetric peer mailboxes."""

import torch
import tilelang
from ... import language as T
from .gemm_reduce_scatter import _compile_rmsnorm


def _compile(rows, width, hidden, world, *, max_spins=0):
    bm, bn, bk = 64, 128, 32
    if rows % bm or width % bn or hidden % bk or min(rows, width, hidden, world) < 1:
        raise ValueError("Peer GEMM requires whole 64x128x32 tiles")
    tiles = (rows // bm) * (width // bn)
    shape = (2, world, rows, width)
    control = (2, world, tiles)

    @T.prim_func
    def publish(
        x: T.Tensor((rows, hidden), T.bfloat16),
        w: T.Tensor((hidden, width), T.bfloat16),
        data: T.Tensor((world,), T.ptr),
        signals: T.Tensor((world,), T.ptr),
        epoch: T.Tensor((1,), T.int64),
        rank: T.int32,
    ):
        with T.Kernel(tiles, threads=128) as tile:
            a = T.alloc_shared((bm, bk), T.bfloat16)
            b = T.alloc_shared((bk, bn), T.bfloat16)
            acc = T.alloc_fragment((bm, bn), T.float32)
            row = tile // (width // bn) * bm
            col = tile % (width // bn) * bn
            generation = epoch[0]
            slot = T.cast(generation % 2, T.int32)
            T.clear(acc)
            for i in T.Pipelined(hidden // bk, num_stages=2):
                T.copy(x[row, i * bk], a)
                T.copy(w[i * bk, col], b)
                T.gemm(a, b, acc)
            for i in T.serial(world):
                peer = (rank + i + 1) % world
                mailbox = T.make_tensor(data[peer], shape, T.bfloat16)
                flags = T.make_tensor(signals[peer], control, T.int64)
                T.copy(acc, mailbox[slot, rank, row, col], prefer_instruction="sync")
                T.sync_threads()
                if T.get_thread_binding() == 0:
                    T.notify(flags[slot, rank, tile], generation)

    @T.prim_func
    def reduce(
        mailbox: T.Tensor(shape, T.bfloat16),
        flags: T.Tensor(control, T.int64),
        epoch: T.Tensor((1,), T.int64),
        rank: T.int32,
        out: T.Tensor((rows, width), T.bfloat16),
    ):
        with T.Kernel(tiles, threads=128) as tile:
            row = tile // (width // bn) * bm
            col = tile % (width // bn) * bn
            generation = epoch[0]
            slot = T.cast(generation % 2, T.int32)
            acc = T.alloc_fragment((bm, bn), T.float32)
            T.clear(acc)
            for peer in T.serial(world):
                token = T.wait(flags[slot, peer, tile], generation, backoff=64, max_spins=max_spins, rank=rank, slot=tile)
                src = T.consume_token(peer, token)
                for i, j in T.Parallel(bm, bn):
                    acc[i, j] += T.cast(mailbox[slot, src, row + i, col + j], T.float32)
            T.copy(acc, out[row, col])

    options = dict(target="ppu", execution_backend="tvm_ffi", compile_once=True)
    return publish, reduce, options


class PeerGemmAllReduce:
    """Single-stream plan. All ranks invoke it in order, including during replay.

    Two slots suffice because no rank can complete step n+1 until every rank
    has finished consuming n and published its n+1 contribution.
    """

    def __init__(self, ctx, rows, width, hidden, *, normalize=False, eps=1e-6, max_spins=0):
        from ...runtime.group import agree
        from ...jit import compile_once

        agree((rows, width, hidden, normalize, eps, max_spins), ctx.group)
        publish, reduce, options = _compile(rows, width, hidden, ctx.world_size, max_spins=max_spins)
        self.publish = tilelang.compile(publish, compile_group=ctx.group, **options)
        self.reduce = tilelang.compile(reduce, compile_group=ctx.group, **options)
        self.norm = compile_once(lambda: _compile_rmsnorm(rows, width, eps, add_residual=True, raw=False), ctx.group) if normalize else None
        self.data = ctx.empty_symmetric((2, ctx.world_size, rows, width))
        self.flags = ctx.zeros_symmetric((2, ctx.world_size, (rows // 64) * (width // 128)))
        self.epoch = torch.zeros(1, dtype=torch.int64, device=ctx.device)
        self.ctx = ctx
        self.owner = ctx._stack
        self.hidden = hidden
        self.output = torch.empty((rows, width), dtype=torch.bfloat16, device=ctx.device)

    def __call__(self, x, weight, *, residual=None, scale=None):
        if (residual is not None) != (self.norm is not None) or (scale is not None) != (self.norm is not None):
            raise ValueError("Residual and scale are required only for a normalized plan")
        if self.ctx._stack is not self.owner:
            raise RuntimeError("Symmetric workspace has expired")
        rows, width = self.output.shape
        tensors = [(x, (rows, self.hidden)), (weight, (self.hidden, width))]
        if self.norm is not None:
            tensors.extend([(residual, (rows, width)), (scale, (width,))])
        for tensor, shape in tensors:
            if tensor.shape != shape or tensor.dtype != torch.bfloat16 or tensor.device != self.ctx.device or not tensor.is_contiguous():
                raise ValueError(f"Expected contiguous BF16 {shape} on {self.ctx.device}")
        self.epoch.add_(1)
        self.publish(x, weight, self.data.peer_ptrs, self.flags.peer_ptrs, self.epoch, self.ctx.rank)
        self.reduce(self.data.local, self.flags.local, self.epoch, self.ctx.rank, self.output)
        if self.norm is None:
            return self.output
        result, updated = torch.empty_like(self.output), torch.empty_like(self.output)
        self.norm(self.output, residual, scale, updated, result)
        return result, updated
