"""One CTA per output tile, with optional indexed loading and scatter."""

import torch

from ._runtime import check, compile_gemm, raw_device


def _tiles(rows, experts, n, k, blocks, bm, bn, bk, stages, stage, slots=0, skip_empty=False):
    from ... import language as T

    local = stage == "local"
    gate = stage == "fc1"
    width = 2 * n if gate else n
    if not local:
        blocks = T.symbolic("active")
        rows = T.symbolic("packed_rows")

    # Peer returns use two threads per row. Each thread stores four
    # contiguous 16-byte vectors. A masked row must never form a bad pointer.
    if slots and (stage != "fc2" or bm != 64 or bn != 64):
        raise ValueError("Peer returns require 64 by 64 FC2 tiles")
    dst_shape = (8,) if slots else (rows, n)
    dst_dtype = T.ptr if slots else T.bfloat16

    @T.prim_func
    def grouped(
        x: T.Tensor((rows, k), T.bfloat16),
        w: T.Tensor((experts, width, k), T.bfloat16),
        ids: T.Tensor((blocks,), T.int32),
        indices: T.Tensor((blocks, bm), T.int32),
        out: T.Tensor(dst_shape, dst_dtype),
    ):
        with T.Kernel(n // bn, blocks, threads=128) as (bx, by):
            # Dynamic bins fill slots consecutively. A negative first slot
            # means that this entire tile is padding in the current replay.
            if not skip_empty or indices[by, 0] >= 0:
                expert = ids[by]
                a = T.alloc_shared((bm, bk), T.bfloat16)
                b = T.alloc_shared((bn, bk), T.bfloat16)
                acc = T.alloc_fragment((bm, bn), T.float32)
                u = T.alloc_shared((bn, bk), T.bfloat16)
                up = T.alloc_fragment((bm, bn), T.float32)
                T.clear(acc)
                if gate:
                    T.clear(up)
                for step in T.Pipelined(k // bk, num_stages=stages):
                    if local:
                        for i, j in T.Parallel(bm, bk):
                            a[i, j] = x[T.max(indices[by, i], 0), step * bk + j]
                    else:
                        T.copy(x[by * bm, step * bk], a)
                    T.copy(w[expert, bx * bn, step * bk], b)
                    T.gemm(a, b, acc, transpose_B=True)
                    if gate:
                        T.copy(w[expert, n + bx * bn, step * bk], u)
                        T.gemm(a, u, up, transpose_B=True)
                if local:
                    for i, j in T.Parallel(bm, bn):
                        if indices[by, i] >= 0:
                            out[indices[by, i], bx * bn + j] = T.cast(acc[i, j], T.bfloat16)
                else:
                    if gate:
                        for i, j in T.Parallel(bm, bn):
                            acc[i, j] = acc[i, j] / (1.0 + T.exp(-acc[i, j])) * up[i, j]
                    if slots:
                        # The packed code preserves the original rank and top-k
                        # slot even when several choices visit the same expert.
                        stage_out = T.alloc_shared((bm, bn), T.bfloat16)
                        T.copy(acc, stage_out)
                        tid = T.get_thread_binding()
                        i = tid // 2
                        code = indices[by, i]
                        dest = T.make_tensor(out[T.max(code, 0) // slots], (slots, n), T.bfloat16)
                        if code >= 0:
                            for part in T.unroll(4):
                                for lane in T.vectorized(8):
                                    j = (tid % 2) * 32 + part * 8 + lane
                                    dest[code % slots, bx * bn + j] = stage_out[i, j]
                    else:
                        T.copy(acc, out[by * bm, bx * bn])

    return grouped


def compile_tiles(experts, n, k, blocks, bm, stage, *, ctx=None, rows=None, bk=32, slots=0, skip_empty=False):
    fn = _tiles(rows or blocks * bm, experts, n, k, blocks, bm, 64, bk, 2, stage, slots, skip_empty)
    return compile_gemm(fn, ctx)


class IndexedGemm:
    """One fixed local expert per row. Reuses the output on each invocation."""

    def __init__(self, ids, experts, n, k):
        ids = ids.cpu()
        if (
            ids.ndim != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or min(len(ids), experts, n, k) <= 0
            or n % 64
            or k % 32
            or max(len(ids) * max(k, n), experts * n * k) >= 2**31
            or ids.min() < 0
            or ids.max() >= experts
        ):
            raise ValueError("Invalid indexed GEMM dimensions or routing")
        bm = 32 if len(ids) <= 32 * experts else 64
        keys, order = ids.sort(stable=True)
        groups, count = keys.unique_consecutive(return_counts=True)
        rows = []
        tile_ids = []
        for expert, indices in zip(groups.tolist(), order.split(count.tolist()), strict=True):
            for block in indices.split(bm):
                rows.append([*block.tolist(), *([-1] * (bm - len(block)))])
                tile_ids.append(expert)
        self.shape = len(ids), k
        self.weights = experts, n, k
        self.indices = torch.tensor(rows, device="cuda", dtype=torch.int32)
        self.ids = torch.tensor(tile_ids, device="cuda", dtype=torch.int32)
        self.out = torch.empty((len(ids), n), device="cuda", dtype=torch.bfloat16)
        self.stream = torch.cuda.current_stream()
        self.device = raw_device(self.stream)
        self.op = compile_tiles(experts, n, k, len(rows), bm, "local", rows=len(ids))

    def __call__(self, x, w):
        import tvm_ffi

        check(x, self.shape)
        check(w, self.weights)
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Expected the construction stream")
        with tvm_ffi.use_raw_stream(self.device, self.stream.cuda_stream):
            self.op(x, w, self.ids, self.indices, self.out)
        return self.out
