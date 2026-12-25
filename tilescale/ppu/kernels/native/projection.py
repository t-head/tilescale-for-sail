"""Persistent 64x128 BF16 tiles with direct mapped reads and writes."""

import torch

from ._runtime import PeerPlan, check
from .scheduler import make_scheduler


def _projection(mode, world, m, n, k, workers):
    from ... import language as T

    ag, ar, qkv, output = (mode == key for key in ("ag", "ar", "qkv", "o"))
    bm, bn, bk = 64, 128, 32
    inputs = (world * m, k // world) if output else (m, k)
    width = 3 * n if qkv else n
    mt, nt = m // bm, width // bn
    tiles = mt * nt * (world if ag else 1)
    grid = min(tiles, workers)
    publish, claim = make_scheduler(world, mt * nt)
    # QKV writes directly into [source, sequence, QKV, local channels].
    # AR assigns column stripes to owners instead of broadcasting partials.
    dest_shape = (world * m, n) if ag else (world * m, width // world) if qkv or ar else (m, n)

    @T.prim_func
    def project(
        src: T.Tensor((world,), T.ptr),
        w: T.Tensor((width, k), T.bfloat16),
        dst: T.Tensor((world,), T.ptr),
        flags: T.Tensor((world,), T.ptr),
        cursor: T.Tensor((world,), T.int32),
        rank: T.int32,
    ):
        with T.Kernel(grid, threads=128) as worker:
            job = T.alloc_shared((1,), T.int32)
            a = T.alloc_shared((bm, bk), T.bfloat16)
            b = T.alloc_shared((bn, bk), T.bfloat16)
            acc = T.alloc_fragment((bm, bn), T.float32)
            for wave in T.serial(T.ceildiv(tiles, grid)):
                if wave * grid + worker < tiles:
                    if ag:
                        claim(flags, cursor, job, worker, rank)
                    task = job[0] if ag else wave * grid + worker
                    row = task // nt % mt * bm
                    col = task % nt * bn
                    origin = task // (mt * nt) if ag else rank
                    T.clear(acc)
                    for step in T.serial(k // bk):
                        peer = step // (k // world // bk) if output else origin
                        shard = T.make_tensor(src[peer], inputs, T.bfloat16)
                        if output:
                            T.copy(shard[rank * m + row, step * bk % (k // world)], a, prefer_instruction="sync")
                        else:
                            T.copy(shard[row, step * bk], a, prefer_instruction="sync")
                        T.copy(w[col, step * bk], b)
                        T.gemm(a, b, acc, transpose_B=True)
                    target = col % n // (n // world) if qkv or ar else rank
                    result = T.make_tensor(dst[target], dest_shape, T.bfloat16)
                    if qkv or ar:
                        T.copy(acc, result[rank * m + row, col // n * (n // world) + col % (n // world)], prefer_instruction="sync")
                    elif ag:
                        T.copy(acc, result[origin * m + row, col], prefer_instruction="sync")
                    else:
                        T.copy(acc, result[row, col], prefer_instruction="sync")
                    T.sync_threads()

    return publish, project


def _distribute(world, m, n):
    from ... import language as T

    stripe = n // world

    @T.prim_func
    def distribute(part: T.Tensor((world * m, stripe), T.bfloat16), dst: T.Tensor((world,), T.ptr), rank: T.int32):
        with T.Kernel(m, stripe // 128, threads=128) as (i, block):
            j = block * 128 + T.get_thread_binding()
            total = T.alloc_var(T.float32, init=0)
            for p in T.serial(world):
                total += T.cast(part[p * m + i, j], T.float32)
            for peer in T.serial(world):
                out = T.make_tensor(dst[peer], (m, n), T.bfloat16)
                out[i, rank * stripe + j] = T.cast(total, T.bfloat16)

    return distribute


def compile_kernel(fn, group):
    import tilelang

    return tilelang.compile(fn, target="ppu", execution_backend="tvm_ffi", compile_once=True, compile_group=group)


class Projection(PeerPlan):
    """BF16 [M,K] and transposed weights [N,K]. Returns a borrowed result.

    QKV takes [3*N,K] weights and emits [3,P*M,N/P]. O takes [P*M,K/P].
    M is the number of local rows (one sequence per plan for QKV and O).
    """

    def __init__(self, ctx, mode, m, n, k, *, workers=78):
        super().__init__(ctx, mode, m, n, k, workers)
        p = ctx.world_size
        if mode not in ("ag", "ar", "qkv", "o") or min(m, n, k, workers) < 1 or m % 64 or k % 32 or n % 128:
            raise ValueError("Expected ag/ar/qkv/o and whole 64x128x32 tiles")
        if (mode in ("qkv", "ar") and n % (128 * p)) or (mode == "o" and k % (32 * p)):
            raise ValueError("Each destination must own whole tiles")
        if max(p * m * n, m * k, n * k) * 3 >= 2**31:
            raise ValueError("Projection index overflow")
        self.mode = mode
        self.cursor = torch.empty(p, device=ctx.device, dtype=torch.int32)
        self.x = ctx.empty_symmetric((p * m, k // p) if mode == "o" else (m, k))
        self.weight_shape = (3 * n if mode == "qkv" else n, k)
        self.out = ctx.empty_symmetric({"ag": (p * m, n), "ar": (m, n), "qkv": (p * m, 3 * n // p), "o": (m, n)}[mode])
        self.partial = ctx.empty_symmetric((p * m, n // p)) if mode == "ar" else self.out
        publish, project = _projection(mode, p, m, n, k, workers)
        self.project = compile_kernel(project, ctx.group)
        if mode == "ag":
            self.publish = compile_kernel(publish, ctx.group)
            self.ready = ctx.zeros_symmetric((1,))
        else:
            self.ready = self.flags
        if mode == "ar":
            self.distribute = compile_kernel(_distribute(p, m, n), ctx.group)

    def __call__(self, x, w):
        self.validate()
        check(x, self.x.local.shape)
        check(w, self.weight_shape)
        self.x.local.copy_(x)
        if self.mode == "ag":
            self.publish(self.ready.local, self.cursor)
        else:
            self.sync()
        self.project(self.x.peer_ptrs, w, self.partial.peer_ptrs, self.ready.peer_ptrs, self.cursor, self.ctx.rank)
        self.sync()
        if self.mode == "ar":
            self.distribute(self.partial.local, self.out.peer_ptrs, self.ctx.rank)
            self.sync()
        if self.mode == "qkv":
            return self.out.local.view(len(self.out.local), 3, -1).transpose(0, 1)
        return self.out.local
