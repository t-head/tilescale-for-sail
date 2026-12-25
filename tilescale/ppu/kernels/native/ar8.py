"""Eight-rank GEMM with peer transfers or pipelined in-place collectives."""

import ctypes

import torch
import torch.distributed as dist

from ._runtime import PeerPlan, check, library, compile_gemm, raw_device


def _prefix_rows(m, n, k):
    # Leave a short final GEMM to overlap the first in-place collective.
    # Splitting evenly adds a much longer exposed second reduction.
    return m * 7 // 8 if (m, n, k) in ((2048, 4096, 1536), (1024, 5120, 3200)) else 0


def _pull_stripe(m, n, k):
    # Packet counts per owner stripe. Restrict the BLAS + peer-read path
    # to validated grids. Other shapes keep their direct TileLang projection.
    return {(128, 4096, 1536): 512, (128, 5120, 3200): 512, (512, 4096, 1536): 2048}.get((m, n, k))


def _peer_table(buffer, start=0, step=1):
    # Resolve IPC mappings once, outside capture. HGGC copies the table
    # into the launch arguments, avoiding device pointer indirection.
    peers = buffer.peer_ptrs.tolist()
    return (ctypes.c_void_p * 8)(*(peers[(start + step * i) % 8] for i in range(8)))


def _layout(m, n, k):
    # Use row ownership on the two measured grids. Keep the general column
    # path for the remaining aligned shapes.
    if m == 128 and k % 64 == 0:
        bm = 128 if 512 <= k <= 2048 and n >= 4096 else 64
        return bm, 64, 64, 2, True
    if m == 512:
        return 128, 128, 32, 2, True
    return 64, 64, 32, 3, False


def _make(m, n, k, config):
    from ... import language as T

    bm, bn, bk, stages, by_row = config
    gx = n // bn if by_row else 8
    gy = m // bm if by_row else m // bm * (n // 8 // bn)

    @T.prim_func
    def project(x: T.Tensor((m, k), T.bfloat16), w: T.Tensor((n, k), T.bfloat16), dst: T.Tensor((8,), T.ptr), rank: T.int32):
        with T.Kernel(gx, gy, threads=128) as (bx, index):
            # Stagger the first destination across ranks to spread peer writes.
            by = (index + rank + bx) % gy if by_row else index
            peer = (rank + bx) % 8
            row = by * bm if by_row else by // (n // 8 // bn) * bm
            col = bx * bn if by_row else peer * (n // 8) + by % (n // 8 // bn) * bn
            a = T.alloc_shared((bm, bk), T.bfloat16)
            b = T.alloc_shared((bn, bk), T.bfloat16)
            acc = T.alloc_fragment((bm, bn), T.float32)
            T.clear(acc)
            for part in T.Pipelined(k // bk, num_stages=stages):
                T.copy(x[row, part * bk], a)
                T.copy(w[col, part * bk], b)
                T.gemm(a, b, acc, transpose_B=True)
            stage = T.alloc_shared((bm, bn), T.bfloat16)
            T.copy(acc, stage)
            if by_row:
                # Every CTA spans an integral number of destination stripes.
                # The reducer sees one contiguous segment per source rank.
                for p in T.unroll(8 * bm // m):
                    owner = by * (8 * bm // m) + p
                    rows = T.make_tensor(dst[owner], (m, n), T.bfloat16)
                    T.copy(
                        stage[p * (m // 8) : (p + 1) * (m // 8), 0:bn],
                        rows[rank * (m // 8) : (rank + 1) * (m // 8), col : col + bn],
                        prefer_instruction="sync",
                    )
            else:
                cols = T.make_tensor(dst[peer], (8 * m, n // 8), T.bfloat16)
                T.copy(stage, cols[rank * m + row, col % (n // 8)], prefer_instruction="sync")

    return project


class GemmAllReduce8(PeerPlan):
    """BF16 inputs [M,K] and [N,K], or [K,N] with weight_kn. Returned [M,N] is borrowed."""

    @staticmethod
    def supports_kn(m, n, k):
        """Whether this shape accepts a contiguous prepacked [K,N] weight."""
        return _pull_stripe(m, n, k) is not None

    def __init__(self, ctx, m, n, k, *, weight_kn=False):
        super().__init__(ctx, m, n, k, weight_kn, flag_count=16)
        if ctx.world_size != 8 or min(m, n, k) <= 0 or m % 64 or n % 512 or k % 32 or max(m * n, n * k, m * k) >= 2**31:
            raise ValueError("Expected TP8 with M,N,K aligned to 64,512,32 and 32-bit indexing")
        self.m, self.n, self.k = m, n, k
        stripe = _pull_stripe(m, n, k)
        self.weight_kn = weight_kn
        if weight_kn and not stripe:
            raise ValueError("weight_kn=True requires a supported peer-read shape")
        self.prefix = _prefix_rows(m, n, k)
        if self.prefix:
            self.result = torch.empty((m, n), device=ctx.device, dtype=torch.bfloat16)
            self.head, self.tail = self.result[: self.prefix], self.result[self.prefix :]
            return
        if stripe:
            self.partial = ctx.empty_symmetric((m, n))
            self.output = ctx.empty_symmetric((m, n))
            self.project = None
            self.finish = library().pull_ar8
            rank = ctx.rank
            # Rotate both schedules to avoid targeting the same peer first.
            targets = _peer_table(self.output, rank + 4) if m == 512 else _peer_table(self.output, rank - 1, -1)
            # Eight ranks and four BF16 values per packet.
            self.params = (
                self.stream.cuda_stream,
                _peer_table(self.flags),
                _peer_table(self.partial, rank),
                targets,
                rank,
                m * n // 32,
                stripe,
            )
            return
        config = _layout(m, n, k)
        by_row = config[-1]
        self.partial = ctx.empty_symmetric((m, n) if by_row else (8 * m, n // 8))
        self.output = ctx.empty_symmetric((m, n))
        self.project = compile_gemm(_make(m, n, k, config), ctx)
        self.device = raw_device(self.stream)
        self.finish = library().finish_ar8
        self.params = (
            self.stream.cuda_stream,
            self.flags.peer_ptrs.data_ptr(),
            self.partial.local.data_ptr(),
            self.output.peer_ptrs.data_ptr(),
            ctx.rank,
            m,
            n,
            int(by_row),
        )

    def __call__(self, x, w):
        import tvm_ffi

        self.validate()
        check(x, (self.m, self.k))
        check(w, (self.k, self.n) if self.weight_kn else (self.n, self.k))
        if self.prefix:
            w_kn = w.t()
            # Disjoint views avoid a concatenation kernel. Keep both work handles
            # alive through submission and join both before returning the buffer.
            head, tail = self.head, self.tail
            torch.mm(x[: self.prefix], w_kn, out=head)
            pending = dist.all_reduce(head, group=self.ctx.group, async_op=True)
            torch.mm(x[self.prefix :], w_kn, out=tail)
            last = dist.all_reduce(tail, group=self.ctx.group, async_op=True)
            pending.wait()
            last.wait()
            return self.result
        if self.project is None:
            torch.mm(x, w if self.weight_kn else w.t(), out=self.partial.local)
        else:
            with tvm_ffi.use_raw_stream(self.device, self.stream.cuda_stream):
                self.project(x, w, self.partial.peer_ptrs, self.ctx.rank)
        status = self.finish(*self.params)
        if status:
            raise RuntimeError(f"TP8 reduction failed with HGGC status {status}")
        return self.output.local
