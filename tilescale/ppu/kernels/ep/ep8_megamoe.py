"""PPU 1.5 EP8 decode layer built from TileScale kernels."""

from functools import lru_cache

import tilelang
from tilelang.ppu import language as T
from tilelang.transform import PassConfigKey

from .ep8_routed_experts import DslRoutedMoE, E, H, I, LOGITS, R, TOKENS, TOP, broadcast_payload, publish_routes

EXPERTS = E * R
SHARED_UP_SPLITS = 4


def build(func, *, fast=True):
    return (
        tilelang.compile(
            func,
            target="ppu",
            execution_backend="tvm_ffi",
            pass_configs={PassConfigKey.TL_ENABLE_FAST_MATH: fast},
        )
        .adapter.get_exportable_executable()
        .jit()
        .main
    )


@lru_cache(None)
def pack_experts(n, k):
    @T.prim_func
    def repack(
        raw: T.Tensor((E, n, k // 8), "uint32"),
        scale: T.Tensor((E, n, k // 64), "uint16"),
        wt: T.Tensor((E, n // 64, k // 64, 4, 32, 4), "uint32"),
        ws: T.Tensor((E, n // 64, k // 64, 32), "uint32"),
    ):
        with T.Kernel(k // 64, n // 64, E, threads=128) as (ki, ni, e):
            tx = T.get_thread_binding()
            atom, lane = tx // 32, tx % 32
            for j in T.vectorized(4):
                row = ni * 64 + atom * 16 + lane // 4 * 2 + j // 2
                wt[e, ni, ki, atom, lane, j] = raw[e, row, ki * 8 + j % 2 * 4 + lane % 4]
            if tx < 32:
                row = ni * 64 + tx % 4 * 16 + tx // 4 * 2
                ws[e, ni, ki, tx] = T.cast(scale[e, row, ki], "uint32") | (T.cast(scale[e, row + 1, ki], "uint32") << 16)

    return build(repack)


@lru_cache(None)
def pack_router_weight():
    @T.prim_func
    def pack(
        experts: T.Tensor((EXPERTS, H), "bfloat16"),
        gate: T.Tensor((1, H), "bfloat16"),
        packed: T.Tensor((LOGITS // 16, H // 16, 32, 8), "bfloat16"),
    ):
        with T.Kernel(H // 64, LOGITS // 16, threads=128) as (block_k, block_n):
            tx = T.get_thread_binding()
            warp, lane = tx // 32, tx % 32
            tile_k = block_k * 4 + warp
            # Each lane loads its complete m16n16k16 B fragment in one
            # vector read at inference time. The last tile holds the shared gate.
            for j in T.unroll(8):
                row = block_n * 16 + lane // 8 * 4 + lane // 4 % 2 + j // 4 * 2
                col = tile_k * 16 + lane % 4 * 4 + j % 4
                if row < EXPERTS:
                    packed[block_n, tile_k, lane, j] = experts[row, col]
                elif row == EXPERTS:
                    packed[block_n, tile_k, lane, j] = gate[0, col]
                else:
                    packed[block_n, tile_k, lane, j] = T.bfloat16(0)

    return build(pack)


@lru_cache(None)
def router_kernel():
    @T.prim_func
    def router(
        x: T.Tensor((TOKENS, H), "bfloat16"),
        w: T.Tensor((LOGITS // 16, H // 16, 32, 8), "bfloat16"),
        logits: T.Tensor((8, TOKENS, LOGITS), "float32"),
        peers: T.Tensor((R,), T.ptr),
        rank: T.int32,
    ):
        with T.Kernel(LOGITS // 16 + 4, 8, threads=128) as (n, z):
            if n >= LOGITS // 16:
                broadcast_payload(x, peers, rank, 128, z * 4 + n - LOGITS // 16)
            else:
                tx = T.get_thread_binding()
                warp, lane = tx // 32, tx % 32
                a = T.alloc_local((8,), "bfloat16")
                b = T.alloc_local((8,), "bfloat16")
                masked = T.alloc_local((8,), "bfloat16")
                acc = T.alloc_local((32,), "float32")
                reduced = T.alloc_shared((4, 8, 32), "float32")
                T.clear(acc)
                for k in T.serial(8):
                    start = z * 512 + (k * 4 + warp) * 16 + lane % 4 * 4
                    for j in T.unroll(8):
                        a[j] = x[T.min(TOKENS - 1, lane // 4 * 2 + j // 2 % 2), start + j // 4 * 2 + j % 2]
                    for j in T.vectorized(8):
                        b[j] = w[n, z * 32 + k * 4 + warp, lane, j]
                    for split in T.unroll(4):
                        for j in T.unroll(8):
                            masked[j] = T.if_then_else(lane % 4 == split, a[j], T.bfloat16(0))
                        T.ptx_mma(
                            "float32",
                            "m16n16k16",
                            "row",
                            "col",
                            "bf16",
                            "bf16",
                            "fp32",
                            masked.data,
                            0,
                            b.data,
                            0,
                            acc.data,
                            split * 8,
                            T.bool(False),
                        )
                for j in T.unroll(8):
                    reduced[warp, j, lane] = (acc[j] + acc[8 + j]) + (acc[16 + j] + acc[24 + j])
                T.sync_threads()
                if warp == 0:
                    for j in T.unroll(8):
                        row = lane // 4 * 2 + j // 2 % 2
                        col = lane % 4 * 4 + j % 2 + j // 4 * 2
                        if row < TOKENS:
                            logits[z, row, n * 16 + col] = (reduced[0, j, lane] + reduced[2, j, lane]) + (
                                reduced[1, j, lane] + reduced[3, j, lane]
                            )

    return build(router, fast=False)


@lru_cache(None)
def topk_kernel():
    @T.prim_func
    def topk(
        logits: T.Tensor((8, TOKENS, LOGITS), "float32"),
        ids: T.Tensor((TOKENS, TOP), "int64"),
        weights: T.Tensor((TOKENS, TOP), "float32"),
        peers: T.Tensor((R,), T.ptr),
        arrivals: T.Tensor((1,), "uint64"),
        rank: T.int32,
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            token = tx // 32
            lane = tx % 32
            vals = T.alloc_local((16,), "float32")
            selected = T.alloc_shared((TOKENS, TOP), "float32")
            peak = T.alloc_var("float32", init=-T.infinity("float32"))
            for j in T.unroll(16):
                total = T.alloc_var("float64", init=0)
                for z in T.unroll(8):
                    total += T.cast(logits[z, token, j * 32 + lane], "float64")
                vals[j] = T.cast(T.cast(T.cast(total, "float32"), "bfloat16"), "float32")
                peak = T.max(peak, vals[j])
            for s in T.unroll(5):
                peak = T.max(peak, T.shfl_xor(peak, 16 >> s))
            den = T.alloc_var("float32", init=0)
            for j in T.unroll(16):
                vals[j] = T.call_extern("float32", "__expf", vals[j] - peak)
                den += vals[j]
            for s in T.unroll(5):
                den += T.shfl_xor(den, 16 >> s)
            for j in T.unroll(16):
                vals[j] = T.call_extern("float32", "__fdiv_rn", vals[j], den)
            for k in T.serial(TOP):
                best = T.alloc_var("float32", init=-2)
                idx = T.alloc_var("int32", init=EXPERTS)
                for j in T.unroll(16):
                    best = T.max(best, vals[j])
                for s in T.unroll(5):
                    best = T.max(best, T.shfl_xor(best, 16 >> s))
                for j in T.unroll(16):
                    if vals[j] == best:
                        idx = T.min(idx, j * 32 + lane)
                for s in T.unroll(5):
                    idx = T.min(idx, T.shfl_xor(idx, 16 >> s))
                if lane == 0:
                    ids[token, k] = T.cast(idx, "int64")
                    selected[token, k] = best
                for j in T.unroll(16):
                    if idx == j * 32 + lane:
                        vals[j] = -1
            T.sync_threads()
            val = T.if_then_else(lane < TOP, selected[token, lane], T.float32(0))
            total = T.alloc_var("float32", init=val)
            for s in T.unroll(4):
                total += T.shfl_down(total, 8 >> s)
            norm = T.shfl_sync(total, 0)
            if lane < TOP:
                weights[token, lane] = T.call_extern("float32", "__fdiv_rn", val, norm)

            T.sync_threads()
            publish_routes(ids, peers, arrivals, rank)

    return build(topk, fast=False)


@lru_cache(None)
def quantizer(rows, weight):
    threads = 256
    values_per_thread = H // threads

    @T.prim_func
    def quant(x: T.Tensor((rows, H), "bfloat16"), q: T.Tensor((rows, H), "int8"), scale: T.Tensor((rows,), "float32")):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            lane = tx % 32
            values = T.alloc_local((values_per_thread,), "bfloat16")
            packed = T.alloc_local((values_per_thread,), "int8")
            warp_peaks = T.alloc_shared((threads // 32,), "float32")
            for j in T.vectorized(values_per_thread):
                values[j] = x[row, tx * values_per_thread + j]
            peak = T.alloc_var("float32", init=0)
            for j in T.unroll(values_per_thread):
                peak = T.max(peak, T.abs(T.cast(values[j], "float32")))
            for step in T.unroll(5):
                peak = T.max(peak, T.shfl_xor(peak, 1 << step))
            if lane == 0:
                warp_peaks[tx // 32] = peak
            T.sync_threads()
            peak = warp_peaks[lane % (threads // 32)]
            for step in T.unroll(3):
                peak = T.max(peak, T.shfl_xor(peak, 1 << step))
            scale_value = T.max(T.float32(1e-30), peak / T.float32(127)) if weight else T.max(peak, T.float32(1e-30)) * T.float32(1 / 127)
            inv = T.float32(1) / scale_value if weight else T.float32(127) / T.max(peak, T.float32(1e-30))
            if tx == 0:
                scale[row] = scale_value
            for j in T.unroll(values_per_thread):
                value = T.cast(values[j], "float32") * inv
                packed[j] = T.cast(T.max(-127, T.min(127, T.call_extern("int32", "__float2int_rn", value))), "int8")
            for j in T.vectorized(values_per_thread):
                q[row, tx * values_per_thread + j] = packed[j]

    return build(quant)


@lru_cache(None)
def pack_shared_projection(n, k, dtype):
    # Keep each GEMM K64 panel contiguous in device memory.
    @T.prim_func
    def pack(w: T.Tensor((n, k), dtype), packed: T.Tensor((n // 64, k // 64, 64, 64), dtype)):
        with T.Kernel(k // 64, n // 64, threads=128) as (ki, ni):
            for row, col in T.Parallel(64, 64):
                packed[ni, ki, row, col] = w[ni * 64 + row, ki * 64 + col]

    return build(pack)


@lru_cache(None)
def shared_projection(down):
    n, k = (H, I) if down else (2 * I, H)
    dtype, accum = ("bfloat16", "float32") if down else ("int8", "int32")
    bk = 64
    splits = 1 if down else SHARED_UP_SPLITS
    k_tiles_per_split = k // (bk * splits)

    @T.prim_func
    def dot(x: T.Tensor((TOKENS, k), dtype), w: T.Tensor((n // 64, k // bk, 64, bk), dtype), out: T.Tensor((TOKENS * splits, n), accum)):
        with T.Kernel(n // 64, splits, threads=128) as (bx, part):
            aa = T.alloc_shared((16, bk), dtype)
            bb = T.alloc_shared((64, bk), dtype)
            c = T.alloc_fragment((16, 64), accum)
            sm = T.alloc_shared((16, 64), accum)
            T.clear(c)
            for ko in T.Pipelined(k_tiles_per_split, num_stages=2):
                k_offset = (part * k_tiles_per_split + ko) * bk
                for r, j in T.Parallel(16, bk):
                    aa[r, j] = x[T.min(TOKENS - 1, r), k_offset + j]
                T.copy(w[bx, part * k_tiles_per_split + ko, 0, 0], bb)
                T.gemm(aa, bb, c, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
            T.copy(c, sm)
            for r, j in T.Parallel(TOKENS, 64):
                out[part * TOKENS + r, bx * 64 + j] = sm[r, j]

    return build(dot)


@lru_cache(None)
def shared_activation():
    @T.prim_func
    def activate(
        v: T.Tensor((SHARED_UP_SPLITS * TOKENS, 2 * I), "int32"),
        sx: T.Tensor((TOKENS,), "float32"),
        sw: T.Tensor((2 * I,), "float32"),
        out: T.Tensor((TOKENS, I), "bfloat16"),
    ):
        with T.Kernel(I // 128, TOKENS, threads=128) as (bx, t):
            n = bx * 128 + T.get_thread_binding()
            ga = T.alloc_var("int32", init=0)
            up = T.alloc_var("int32", init=0)
            for split in T.unroll(SHARED_UP_SPLITS):
                ga += v[split * TOKENS + t, n]
                up += v[split * TOKENS + t, I + n]
            g = T.cast(ga, "float32") * (sx[t] * sw[n])
            u = T.cast(up, "float32") * (sx[t] * sw[I + n])
            gate = T.call_extern("float32", "__fmaf_rn", T.float32(0.5), T.tanh(g * T.float32(0.5)), T.float32(0.5))
            out[t, n] = T.cast((g * gate) * u, "bfloat16")

    return build(activate)


class DslMegaMoE:
    """Fixed-shape EP8 forward with one symmetric workspace per rank.

    Construct collectively on eight local PPUs. Submit forwards in order on one
    stream per rank. Each run returns the plan's reusable output buffer.
    """

    def __init__(self, weights, session, stack):
        import torch
        import tvm_ffi
        from tilelang import tvm

        specs = {
            "router_weight": ((EXPERTS, H), torch.bfloat16),
            "shared_gate_weight": ((1, H), torch.bfloat16),
            "shared_gate_up_weight": ((2 * I, H), torch.bfloat16),
            "shared_down_weight": ((H, I), torch.bfloat16),
            "w_gate_up": ((E, 2 * I, H // 2), torch.uint8),
            "w_down": ((E, H, I // 2), torch.uint8),
            "w_gate_up_scale": ((E, 2 * I, H // 64), torch.uint16),
            "w_down_scale": ((E, H, I // 64), torch.uint16),
            "w_gate_up_bias": ((E, 2 * I), torch.float32),
            "w_down_bias": ((E, H), torch.float32),
        }
        for name, (shape, dtype) in specs.items():
            tensor = getattr(weights, name)
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != session.device or not tensor.is_contiguous():
                raise ValueError(f"{name} must be a contiguous {shape} {dtype} tensor on {session.device}")
        self.session = session
        self.device = tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), session.device.index)
        self.core = DslRoutedMoE(session, stack)
        self.shared_stream = torch.cuda.Stream(device=session.device)

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=session.device)

        self.router_weight = empty((LOGITS // 16, H // 16, 32, 8), torch.bfloat16)
        quantized_weight = empty((2 * I, H), torch.int8)
        self.shared_weight = empty((2 * I // 64, H // 64, 64, 64), torch.int8)
        self.sw = empty((2 * I,), torch.float32)
        self.dn = empty((H // 64, I // 64, 64, 64), torch.bfloat16)
        self.logits = empty((8, TOKENS, LOGITS), torch.float32)
        self.ids = empty((TOKENS, TOP), torch.int64)
        self.weights = empty((TOKENS, TOP), torch.float32)
        self.xq = empty((TOKENS, H), torch.int8)
        self.sx = empty((TOKENS,), torch.float32)
        self.gu = empty((SHARED_UP_SPLITS * TOKENS, 2 * I), torch.int32)
        self.act = empty((TOKENS, I), torch.bfloat16)
        self.shared = empty((TOKENS, H), torch.float32)
        self.routed = empty((TOKENS, H), torch.float32)
        self.out = empty((TOKENS, H), torch.bfloat16)
        self.router, self.topk, self.quant = router_kernel(), topk_kernel(), quantizer(TOKENS, False)
        self.up, self.activate, self.down = (
            shared_projection(False),
            shared_activation(),
            shared_projection(True),
        )
        packed = []
        with tvm_ffi.use_raw_stream(self.device, torch.cuda.current_stream(session.device).cuda_stream):
            pack_router_weight()(weights.router_weight, weights.shared_gate_weight, self.router_weight)
            quantizer(2 * I, True)(weights.shared_gate_up_weight, quantized_weight, self.sw)
            pack_shared_projection(2 * I, H, "int8")(quantized_weight, self.shared_weight)
            pack_shared_projection(H, I, "bfloat16")(weights.shared_down_weight, self.dn)
            for n, k, raw, scale in ((2 * I, H, weights.w_gate_up, weights.w_gate_up_scale), (H, I, weights.w_down, weights.w_down_scale)):
                w = empty((E, n // 64, k // 64, 4, 32, 4), torch.uint32)
                s = empty((E, n // 64, k // 64, 32), torch.uint32)
                pack_experts(n, k)(raw.view(torch.uint32), scale, w, s)
                packed.extend((w, s))
        self.experts = (*packed, weights.w_gate_up_bias, weights.w_down_bias)

    def run(self, x):
        import torch
        import tvm_ffi

        if x.shape != (TOKENS, H) or x.dtype != torch.bfloat16 or x.device != self.session.device or not x.is_contiguous():
            raise ValueError(f"Expected contiguous BF16 input of shape {(TOKENS, H)} on {self.session.device}")
        main = torch.cuda.current_stream(self.session.device)
        self.shared_stream.wait_stream(main)
        with torch.cuda.stream(self.shared_stream), tvm_ffi.use_raw_stream(self.device, self.shared_stream.cuda_stream):
            self.quant(x, self.xq, self.sx)
            self.up(self.xq, self.shared_weight, self.gu)
            self.activate(self.gu, self.sx, self.sw, self.act)
            self.down(self.act, self.dn, self.shared)
        with tvm_ffi.use_raw_stream(self.device, main.cuda_stream):
            self.router(x, self.router_weight, self.logits, self.core.peers, self.session.rank)
            self.topk(self.logits, self.ids, self.weights, self.core.peers, self.core.arrivals, self.session.rank)
        # The persistent kernel admits its worker team after both branches finish.
        main.wait_stream(self.shared_stream)
        self.core.run_prepared(self.ids, self.weights, *self.experts, self.routed, (self.shared, self.out, self.logits))
        return self.out

    __call__ = forward = run
