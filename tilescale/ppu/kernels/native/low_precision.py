"""E4M3 input and weight tiles with either row or block-32 scaling."""

import torch

from ...jit import compile_once
from ...collectives import allgather
from ...runtime.group import agree, collectively
from ._runtime import check, launch, library
from .projection import compile_kernel


def _scaled(m, n, k, mx, workers):
    from ... import language as T

    bm, bn, bk = 64, 128, 32
    groups = k // bk if mx else 1
    scale_type = T.uint8 if mx else T.float32
    dtype = T.float8_e4m3fn
    tiles = m // bm * (n // bn)
    grid = min(tiles, workers)

    @T.prim_func
    def scaled(
        a: T.Tensor((m, k), dtype),
        b: T.Tensor((n, k), dtype),
        sa: T.Tensor((m, groups), scale_type),
        sb: T.Tensor((n, groups), scale_type),
        out: T.Tensor((m, n), T.bfloat16),
    ):
        with T.Kernel(grid, threads=128) as worker:
            x = T.alloc_shared((bm, bk), dtype)
            w = T.alloc_shared((bn, bk), dtype)
            acc = T.alloc_fragment((bm, bn), T.float32)
            dot = T.alloc_fragment((bm, bn), T.float32)
            for wave in T.serial(T.ceildiv(tiles, grid)):
                task = wave * grid + worker
                if task < tiles:
                    row = task // (n // bn) * bm
                    col = task % (n // bn) * bn
                    T.clear(acc)
                    for step in T.serial(k // bk):
                        T.copy(a[row, step * bk], x)
                        T.copy(b[col, step * bk], w)
                        if mx:
                            T.clear(dot)
                            T.gemm(x, w, dot, transpose_B=True)
                            for i, j in T.Parallel(bm, bn):
                                exponent = T.cast(sa[row + i, step], T.float32) + T.cast(sb[col + j, step], T.float32) - 254.0
                                acc[i, j] += dot[i, j] * T.exp2(exponent)
                        else:
                            T.gemm(x, w, acc, transpose_B=True)
                    if not mx:
                        for i, j in T.Parallel(bm, bn):
                            acc[i, j] *= sa[row + i, 0] * sb[col + j, 0]
                    T.copy(acc, out[row, col])

    return scaled


def _pack(x, mx):
    rows, k = x.shape
    payload = torch.empty_like(x, dtype=torch.uint8)
    metadata = torch.empty((rows, k // 32 if mx else 1), device=x.device, dtype=torch.uint8 if mx else torch.float32)
    launch("pack_e4m3", x, payload, metadata, rows, k, int(mx))
    return payload, metadata


class FP8AllGather:
    """Prepack static [N,K] BF16 weights. Communicate bytes and scales separately."""

    def __init__(self, ctx, rows, weight, *, mx=False, workers=78, chunks=1):
        agree((rows, tuple(weight.shape), mx, workers, chunks), ctx.group)
        n, k = weight.shape
        collectively(ctx.group, lambda: check(weight, (n, k)), "FP8 weights")
        m = ctx.world_size * rows
        if min(rows, n, k, workers, chunks) <= 0 or rows % chunks or m % (64 * chunks) or n % 128 or k % 32 or max(m * k, m * n) >= 2**31:
            raise ValueError("Expected whole 64x128x32 tiles with 32-bit indexing")
        self.group, self.mx, self.rows, self.k = ctx.group, mx, rows, k
        compile_once(library, ctx.group)
        self.chunks = chunks
        self.weight, self.scales = _pack(weight, mx)
        self.op = compile_kernel(_scaled(m // chunks, n, k, mx, workers), ctx.group)
        self.shape = (m, n)

    def __call__(self, x):
        check(x, (self.rows, self.k))
        m, n = self.shape

        def compute(data, metadata):
            a = data.wait().view(torch.float8_e4m3fn).reshape(-1, self.k)
            sa = metadata.wait().reshape(len(a), -1)
            out = x.new_empty((len(a), n))
            self.op(a, self.weight.view(torch.float8_e4m3fn), sa, self.scales, out)
            return out.view(m // self.rows, -1, n)

        # Issue the next pair of collectives before consuming this pair.
        pending, parts = None, []
        for chunk in x.chunk(self.chunks):
            current = tuple(allgather(t, self.group, async_op=True) for t in _pack(chunk, self.mx))
            if pending is not None:
                parts.append(compute(*pending))
            pending = current
        parts.append(compute(*pending))
        return (parts[0] if self.chunks == 1 else torch.cat(parts, dim=1)).view(m, n)
