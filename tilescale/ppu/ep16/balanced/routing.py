"""Expert routing, symmetric layout and tile planning for the balanced profile."""

from functools import lru_cache

import tilelang

from tilelang.ppu import language as T

from ...megamoe.config import ATREX_EP16, EP16_BALANCED
from ...megamoe.primitives import clock64 as clock64, exponent, gpu_fence as gpu_fence, sys_fence as sys_fence

R, TOKENS, H, I, E, TOP = ATREX_EP16.kernel_dims
EXPERTS = E * R  # 512
MAX_TILES = 4 * E  # 128
TILE_QUAD_BASE = 2 + 16  # 18
DESC_STRIDE = 2 + 18  # 20
LOGITS = EXPERTS + 16  # 528
EXPERT_THREADS = 128
MIN_BLOCKS_PER_SM = EP16_BALANCED.min_blocks_per_sm
PERSISTENT_BLOCKS = EP16_BALANCED.blocks
COMBINE_VEC = 4
PACK_PARTS = 8
GATE_PARTS = I // 64 // (EXPERT_THREADS // 64)  # 8
DOWN_PARTS = 8
WAVE_EPOCH = 0
NUM_TILES = 1
FINISHED = 2
RESIDENT = 4
PACKED = 16
GATED = PACKED + MAX_TILES
STATE_WORDS = GATED + MAX_TILES
STATE_TOTAL_WORDS = 2 * STATE_WORDS
HEADER = 2 * R  # 32
OFF_IDS = 0
OFF_Q = OFF_IDS + R * E  # 512
OFF_SCALE = OFF_Q + R * TOKENS * (H // 8)  # 33,280
OFF_RESULT = OFF_SCALE + R * TOKENS * (H // 128)  # 35,328
SLOT_STRIDE = OFF_RESULT + R * TOP * TOKENS * (H // 2)  # 1,346,048
WORDS = HEADER + 2 * SLOT_STRIDE
SYM_BYTES = WORDS * 4
TOKEN_MASK = (1 << TOKENS) - 1  # 0xF
SLOT_BITS = 4
ALL_RANKS_MASK = (1 << R) - 1  # 0xFFFF
PPU_TARGET = {"kind": "ppu", "arch": "ppu_15"}


@T.macro
def prefetch_raw(wt, ws, expert, first, ng, stage, chunk, sm_wt, sm_ws, is_gate):
    tx = T.get_thread_binding()
    width = 8 // ng
    nrows = 2048 if is_gate else 4096
    kdim = 4096 if is_gate else 1024
    for it in T.unroll(8):
        idx = it * 128 + tx
        r = idx // (width * 2)
        u = idx % (width * 2)
        row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I if is_gate else first + r
        dst = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
        off = (expert * nrows + row) * (kdim // 8) + chunk * width * 8 + u * 4
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_wt.data, dst * 4, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), wt.data, off * 4, 16, 1),
            16,
        )
    for it in T.unroll((ng * 64 + 127) // 128):
        r = it * 128 + tx
        if r < ng * 64:
            row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I if is_gate else first + r
            dst = stage * 512 + r * width
            off = (expert * nrows + row) * (kdim // 64) + chunk * width
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, dst * 2, width * 2, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), ws.data, off * 2, width * 2, 1),
                width * 2,
            )
    T.ptx_commit_group()


@T.macro
def project_raw_fc1(ap, asp, wt, ws, acc, tile, expert, nt, group, ng, sm_wt, sm_ws):
    tx = T.get_thread_binding()
    lane = tx % 32
    first = nt * 64 + group * 32 if ng == 1 else nt // 2 * 128
    work = 0 if ng == 1 else tx // 32
    a = T.alloc_local((8 // ng, 4), "uint32")
    scales_a = T.alloc_local((8 // ng,), "uint32")
    b = T.alloc_local((2, 2, 4), "uint32")
    part = T.alloc_local((32,), "float32")
    T.clear(part)
    width = 8 // ng
    prefetch_raw(wt, ws, expert, first, ng, 0, 0, sm_wt, sm_ws, True)
    for chunk in T.serial(64 // width):
        stage = chunk % 2
        if chunk + 1 < 64 // width:
            prefetch_raw(wt, ws, expert, first, ng, 1 - stage, chunk + 1, sm_wt, sm_ws, True)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        kb = chunk * width
        for ki in T.unroll(width):
            for j in T.vectorized(4):
                a[ki, j] = ap[(tile * 64 + kb + ki) * 128 + lane * 4 + j]
            scales_a[ki] = asp[(tile * 64 + kb + ki) * 32 + lane]
        for kk in T.unroll(width):
            sa = scales_a[kk]
            for bank in T.unroll(2):
                sr = work * 64 + bank * 32 + lane % 2 * 16 + lane // 4 * 2
                sb = T.cast(sm_ws[stage * 512 + sr * width + kk], "uint32") | (
                    T.cast(sm_ws[stage * 512 + (sr + 1) * width + kk], "uint32") << 16
                )
                for atom in T.unroll(2):
                    r = work * 64 + bank * 32 + atom * 16 + (lane % 8) * 2 + lane // 16
                    u = kk * 2 + lane // 8 % 2
                    off = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
                    T.ptx_ldmatrix(False, 4, T.access_ptr(sm_wt[off], "r", extent=4), T.access_ptr(b[bank, atom, 0], "w", extent=4))
                    T.ptx_mma_scaled(
                        "float32",
                        "m16n16k64",
                        "row",
                        "col",
                        "e2m1",
                        "e2m1",
                        "fp32",
                        a.data,
                        kk * 8,
                        b.data,
                        (bank * 2 + atom) * 8,
                        part.data,
                        (bank * 2 + atom) * 8,
                        T.bool(False),
                        sa,
                        sb,
                        0,
                        atom,
                    )
        T.sync_threads()
        if (chunk + 1) % (8 // width) == 0:
            for j in T.unroll(32):
                acc[j] = acc[j] + part[j]
            T.clear(part)


@T.macro
def prefetch_quad_stage(ap, asp, packed, wt, ws, expert, first, stage, chunk, sm_wt, sm_ws):
    tx = T.get_thread_binding()
    width = 4
    nrows = 2048
    kdim = 4096
    for it in T.unroll(width):
        idx = it * 128 + tx
        r = idx // (width * 2)
        u = idx % (width * 2)
        row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I
        dst = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
        off = (expert * nrows + row) * (kdim // 8) + chunk * width * 8 + u * 4
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_wt.data, dst * 4, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), wt.data, off * 4, 16, 1),
            16,
        )
    for it in T.unroll(1):
        r = it * 128 + tx
        if r < 64:
            row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I
            dst = stage * 512 + r * width
            off = (expert * nrows + row) * (kdim // 64) + chunk * width
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, dst * 2, width * 2, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), ws.data, off * 2, width * 2, 1),
                width * 2,
            )
    for kk in T.unroll(width):
        srcv = ((packed * 64 + (chunk * width + kk)) * 32 + (tx % 32)) * 4
        dstv = stage * 4096 + 2048 + (kk * 128 + tx) * 4
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_wt.data, dstv * 4, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), ap.data, srcv * 4, 16, 1),
            16,
        )
        ss = (packed * 64 + chunk * width + kk) * 32 + tx % 32
        sd = 2048 + stage * 1024 + (kk * 128 + tx) * 2
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, sd * 2, 4, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), asp.data, ss * 4, 4, 1),
            4,
        )
    T.ptx_commit_group()


@T.macro
def project_quad_stage(ap, asp, wt, ws, acc, tile, expert, nt, group, sm_wt, sm_ws):
    tx = T.get_thread_binding()
    lane = tx % 32
    first = nt * 64 + group * 32
    work = 0
    a = T.alloc_local((4, 4), "uint32")
    scales_a = T.alloc_local((4,), "uint32")
    b = T.alloc_local((2, 2, 4), "uint32")
    part = T.alloc_local((32,), "float32")
    T.clear(part)
    width = 4
    prefetch_quad_stage(ap, asp, tile, wt, ws, expert, first, 0, 0, sm_wt, sm_ws)
    for chunk in T.serial(64 // width):
        stage = chunk % 2
        if chunk + 1 < 64 // width:
            prefetch_quad_stage(ap, asp, tile, wt, ws, expert, first, 1 - stage, chunk + 1, sm_wt, sm_ws)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        for ki in T.unroll(width):
            for j in T.vectorized(4):
                a[ki, j] = sm_wt[stage * 4096 + 2048 + (ki * 128 + tx) * 4 + j]
            scales_a[ki] = T.reinterpret(
                "uint32",
                T.cast(sm_ws[2048 + stage * 1024 + (ki * 128 + tx) * 2], "uint32")
                | (T.cast(sm_ws[2048 + stage * 1024 + (ki * 128 + tx) * 2 + 1], "uint32") << 16),
            )
        for kk in T.unroll(width):
            sa = scales_a[kk]
            for bank in T.unroll(2):
                sr = work * 64 + bank * 32 + lane % 2 * 16 + lane // 4 * 2
                sb = T.cast(sm_ws[stage * 512 + sr * width + kk], "uint32") | (
                    T.cast(sm_ws[stage * 512 + (sr + 1) * width + kk], "uint32") << 16
                )
                for atom in T.unroll(2):
                    r = work * 64 + bank * 32 + atom * 16 + (lane % 8) * 2 + lane // 16
                    u = kk * 2 + lane // 8 % 2
                    off = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
                    T.ptx_ldmatrix(False, 4, T.access_ptr(sm_wt[off], "r", extent=4), T.access_ptr(b[bank, atom, 0], "w", extent=4))
                    T.ptx_mma_scaled(
                        "float32",
                        "m16n16k64",
                        "row",
                        "col",
                        "e2m1",
                        "e2m1",
                        "fp32",
                        a.data,
                        kk * 8,
                        b.data,
                        (bank * 2 + atom) * 8,
                        part.data,
                        (bank * 2 + atom) * 8,
                        T.bool(False),
                        sa,
                        sb,
                        0,
                        atom,
                    )
        T.sync_threads()
        if (chunk + 1) % (8 // width) == 0:
            for j in T.unroll(32):
                acc[j] = acc[j] + part[j]
            T.clear(part)


@T.macro
def _gate_tile_impl(ap, asp, gu, gs, bias, dp, ds, my_tile, expert, nt, group, ng, sm_wt, sm_ws, packed_tile):
    """Branchless FC1 core: 3-stage SW-pipelined MXFP4 gate+up GEMM, HW SwiGLU, HW RTTE requant."""
    lane = T.get_thread_binding() % 32
    accum = T.alloc_local((32,), "float32")
    T.clear(accum)
    if ng == 1:
        project_quad_stage(ap, asp, gu, gs, accum, packed_tile, expert, nt, group, sm_wt, sm_ws)
    else:
        project_raw_fc1(ap, asp, gu, gs, accum, packed_tile, expert, nt, group, ng, sm_wt, sm_ws)
    for p in T.unroll(2):
        row = lane // 4 * 2 + p
        values = T.alloc_local((8,), "float32")
        peak = T.alloc_var("float32", init=0)
        for q in T.unroll(2):
            for j in T.unroll(4):
                col = nt * 64 + group * 32 + q * 16 + lane % 4 * 4 + j
                idx = q * 8 + (j % 2) * 4 + j // 2 + 2 * p
                g = T.cast(T.cast(accum[idx] + bias[expert, col], "bfloat16"), "float32")
                u = T.cast(
                    T.cast(accum[16 + idx] + bias[expert, I + col], "bfloat16"),
                    "float32",
                )
                sig = T.call_extern("float32", "__ppumath_native_sgmd_f32", g)
                v = T.cast(T.cast(g * sig, "bfloat16"), "float32") * u
                values[q * 4 + j] = v
                peak = T.max(peak, T.abs(v))
        peak = T.max(peak, T.shfl_xor(peak, 1))
        peak = T.max(peak, T.shfl_xor(peak, 2))
        ex = exponent(peak)
        inv_scale = T.reinterpret("float32", (T.uint32(254) - ex) << 23)
        if lane % 4 == 0:
            ds[((my_tile * (I // 64) + nt) * 32 + row // 2 * 4) * 4 + row % 2 * 2 + group] = T.cast(ex, "uint8")
        for q in T.unroll(2):
            s0 = values[q * 4 + 0] * inv_scale
            s1 = values[q * 4 + 1] * inv_scale
            s2 = values[q * 4 + 2] * inv_scale
            s3 = values[q * 4 + 3] * inv_scale
            p_hi = T.call_extern("int32", "__ppukernel_f322f4_rtte", s2, s3, T.int32(0), T.int32(0))
            p_lo = T.call_extern("int32", "__ppukernel_f322f4_rtte", s0, s1, p_hi, T.int32(0))
            half = T.reinterpret("uint32", p_lo) & T.uint32(0xFFFF)
            word = half | (T.shfl_down(half, 1) << 16)
            if lane % 2 == 0:
                swizzle = (row // 2 * 4 + 2 * q + lane % 4 // 2) * 4 + 2 * group + row % 2
                dp[(my_tile * (I // 64) + nt) * 128 + swizzle] = word


@T.macro
def prefetch_short_with_act(ap, asp, packed, wt, ws, expert, first, stage, chunk, sm_wt, sm_ws, sm_act):
    tx = T.get_thread_binding()
    width = 2
    nrows = 2048
    kdim = 4096
    for it in T.unroll(8):
        idx = it * 128 + tx
        r = idx // (width * 2)
        u = idx % (width * 2)
        row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I
        dst = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
        off = (expert * nrows + row) * (kdim // 8) + chunk * width * 8 + u * 4
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_wt.data, dst * 4, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), wt.data, off * 4, 16, 1),
            16,
        )
    if chunk % 4 == 0:
        sf_stage = chunk // 4 % 2
        for it in T.unroll(2):
            r = it * 128 + tx
            row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I
            dst = sf_stage * 2048 + r * 8
            off = (expert * 2 * I + row) * (H // 64) + chunk * 2
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, dst * 2, 16, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), ws.data, off * 2, 16, 1),
                16,
            )
    if tx < 32:
        for k in T.unroll(width):
            src = (packed * 64 + chunk * width + k) * 32 + tx
            dst = (stage * width + k) * 32 + tx
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), sm_act.data, dst * 16, 16, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), ap.data, src * 16, 16, 1),
                16,
            )
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), sm_act.data, (512 + dst) * 4, 4, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), asp.data, src * 4, 4, 1),
                4,
            )
    T.ptx_commit_group()


@T.macro
def project_staged_short(ap, asp, wt, ws, acc, tile, expert, nt, group, sm_wt, sm_ws, sm_act):
    tx = T.get_thread_binding()
    lane = tx % 32
    first = nt // 2 * 128
    work = tx // 32
    a = T.alloc_local((2, 4), "uint32")
    scales_a = T.alloc_local((2,), "uint32")
    b = T.alloc_local((2, 2, 4), "uint32")
    part = T.alloc_local((32,), "float32")
    T.clear(part)
    width = 2
    prefetch_short_with_act(ap, asp, tile, wt, ws, expert, first, 0, 0, sm_wt, sm_ws, sm_act)
    for chunk in T.serial(64 // width):
        stage = chunk % 2
        if chunk + 1 < 64 // width:
            prefetch_short_with_act(ap, asp, tile, wt, ws, expert, first, 1 - stage, chunk + 1, sm_wt, sm_ws, sm_act)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        for ki in T.unroll(width):
            for j in T.vectorized(4):
                a[ki, j] = sm_act[((stage * width + ki) * 32 + lane) * 4 + j]
            scales_a[ki] = sm_act[512 + (stage * width + ki) * 32 + lane]
        for kk in T.unroll(width):
            sa = scales_a[kk]
            for bank in T.unroll(2):
                sr = work * 64 + bank * 32 + lane % 2 * 16 + lane // 4 * 2
                base = (chunk // 4 % 2) * 2048 + sr * 8 + chunk % 4 * 2 + kk
                sb = T.cast(sm_ws[base], "uint32") | (T.cast(sm_ws[base + 8], "uint32") << 16)
                for atom in T.unroll(2):
                    r = work * 64 + bank * 32 + atom * 16 + (lane % 8) * 2 + lane // 16
                    u = kk * 2 + lane // 8 % 2
                    off = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
                    T.ptx_ldmatrix(False, 4, T.access_ptr(sm_wt[off], "r", extent=4), T.access_ptr(b[bank, atom, 0], "w", extent=4))
                    T.ptx_mma_scaled(
                        "float32",
                        "m16n16k64",
                        "row",
                        "col",
                        "e2m1",
                        "e2m1",
                        "fp32",
                        a.data,
                        kk * 8,
                        b.data,
                        (bank * 2 + atom) * 8,
                        part.data,
                        (bank * 2 + atom) * 8,
                        T.bool(False),
                        sa,
                        sb,
                        0,
                        atom,
                    )
        T.sync_threads()
        if (chunk + 1) % (8 // width) == 0:
            for j in T.unroll(32):
                acc[j] = acc[j] + part[j]
            T.clear(part)


@T.macro
def _staged_short_impl(ap, asp, gu, gs, bias, dp, ds, my_tile, expert, nt, group, sm_wt, sm_ws, packed_tile, sm_act):
    """Branchless FC1 core: 3-stage SW-pipelined MXFP4 gate+up GEMM, HW SwiGLU, HW RTTE requant."""
    lane = T.get_thread_binding() % 32
    accum = T.alloc_local((32,), "float32")
    T.clear(accum)
    project_staged_short(ap, asp, gu, gs, accum, packed_tile, expert, nt, group, sm_wt, sm_ws, sm_act)
    for p in T.unroll(2):
        row = lane // 4 * 2 + p
        values = T.alloc_local((8,), "float32")
        peak = T.alloc_var("float32", init=0)
        for q in T.unroll(2):
            for j in T.unroll(4):
                col = nt * 64 + group * 32 + q * 16 + lane % 4 * 4 + j
                idx = q * 8 + (j % 2) * 4 + j // 2 + 2 * p
                g = T.cast(T.cast(accum[idx] + bias[expert, col], "bfloat16"), "float32")
                u = T.cast(
                    T.cast(accum[16 + idx] + bias[expert, I + col], "bfloat16"),
                    "float32",
                )
                sig = T.call_extern("float32", "__ppumath_native_sgmd_f32", g)
                v = T.cast(T.cast(g * sig, "bfloat16"), "float32") * u
                values[q * 4 + j] = v
                peak = T.max(peak, T.abs(v))
        peak = T.max(peak, T.shfl_xor(peak, 1))
        peak = T.max(peak, T.shfl_xor(peak, 2))
        ex = exponent(peak)
        inv_scale = T.reinterpret("float32", (T.uint32(254) - ex) << 23)
        if lane % 4 == 0:
            ds[((my_tile * (I // 64) + nt) * 32 + row // 2 * 4) * 4 + row % 2 * 2 + group] = T.cast(ex, "uint8")
        for q in T.unroll(2):
            s0 = values[q * 4 + 0] * inv_scale
            s1 = values[q * 4 + 1] * inv_scale
            s2 = values[q * 4 + 2] * inv_scale
            s3 = values[q * 4 + 3] * inv_scale
            p_hi = T.call_extern("int32", "__ppukernel_f322f4_rtte", s2, s3, T.int32(0), T.int32(0))
            p_lo = T.call_extern("int32", "__ppukernel_f322f4_rtte", s0, s1, p_hi, T.int32(0))
            half = T.reinterpret("uint32", p_lo) & T.uint32(0xFFFF)
            word = half | (T.shfl_down(half, 1) << 16)
            if lane % 2 == 0:
                swizzle = (row // 2 * 4 + 2 * q + lane % 4 // 2) * 4 + 2 * group + row % 2
                dp[(my_tile * (I // 64) + nt) * 128 + swizzle] = word


@T.macro
def gate_tile_staged(ap, asp, gu, gs, bias, dp, ds, desc, tile, stripe, qbase, threads, sm_wt, sm_ws, sm_act):
    """FC1 entry split cleanly by qbase so neither nm=4 nor nm=1 executes inner branches."""
    warp = T.get_thread_binding() // 32
    if qbase >= 0:
        q_stripe = (tile - qbase) * GATE_PARTS + stripe
        my_tile = qbase + warp
        nt = q_stripe // 2
        group = q_stripe % 2
        expert = desc[my_tile, 0]
        _gate_tile_impl(ap, asp, gu, gs, bias, dp, ds, my_tile, expert, nt, group, 1, sm_wt, sm_ws, desc[my_tile, 19])
    else:
        nt = stripe * (threads // 64) + warp // 2
        group = warp % 2
        expert = desc[tile, 0]
        _staged_short_impl(ap, asp, gu, gs, bias, dp, ds, tile, expert, nt, group, sm_wt, sm_ws, desc[tile, 19], sm_act)


@T.macro
def broadcast_payload_slot16(x, peers, slot, rank, threads, job, words, exponents, packed_scales):
    """16-CTA HW-quantized (f322f4_rtte) 1024-elem payload quant + direct 16-peer uint4 push (no fence; caller fences once after OFF_IDS)."""
    tx = T.get_thread_binding()
    lane = tx % 32
    sub = lane % 8  # 0..7 within an 8-thread (32-element) MXFP4 block
    token = job // 4
    col_base = (job % 4) * 1024

    # 2 passes x 128 threads x 4 BF16 = 1024 elements (32 MXFP4 blocks = 32 uint4 + 2 uint4 scales)
    for n in T.unroll(2):
        elem0 = col_base + n * 512 + tx * 4
        v_bf = T.alloc_local((4,), "bfloat16")
        for c in T.vectorized(4):
            v_bf[c] = x[token, elem0 + c]
        f0 = T.cast(v_bf[0], "float32")
        f1 = T.cast(v_bf[1], "float32")
        f2 = T.cast(v_bf[2], "float32")
        f3 = T.cast(v_bf[3], "float32")
        peak = T.alloc_var(
            "float32",
            init=T.max(T.max(T.abs(f0), T.abs(f1)), T.max(T.abs(f2), T.abs(f3))),
        )
        peak = T.max(peak, T.shfl_xor(peak, 1))
        peak = T.max(peak, T.shfl_xor(peak, 2))
        peak = T.max(peak, T.shfl_xor(peak, 4))
        ex = exponent(peak)
        inv_scale = T.reinterpret("float32", (T.uint32(254) - ex) << 23)
        p_hi = T.call_extern("int32", "__ppukernel_f322f4_rtte", f2 * inv_scale, f3 * inv_scale, T.int32(0), T.int32(0))
        p_lo = T.call_extern("int32", "__ppukernel_f322f4_rtte", f0 * inv_scale, f1 * inv_scale, p_hi, T.int32(0))
        half = T.reinterpret("uint32", p_lo) & T.uint32(0xFFFF)
        word = half | (T.shfl_down(half, 1) << 16)
        if sub % 2 == 0:
            w_idx = n * 64 + tx // 2
            words[w_idx // 4, w_idx % 4] = word
        if sub == 0:
            exponents[n * 16 + tx // 8] = ex
    T.sync_threads()

    if tx < 8:
        b0 = exponents[tx * 4] & T.uint32(0xFF)
        b1 = exponents[tx * 4 + 1] & T.uint32(0xFF)
        b2 = exponents[tx * 4 + 2] & T.uint32(0xFF)
        b3 = exponents[tx * 4 + 3] & T.uint32(0xFF)
        packed_scales[tx // 4, tx % 4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    T.sync_threads()

    # Push to ALL 16 peers in parallel (8 threads/peer, remote node first!)
    slot_v = HEADER // 4 + slot * (SLOT_STRIDE // 4)
    local_node_base = (rank // 8) * 8
    remote_node_base = (1 - rank // 8) * 8
    peer_i = tx // 8  # 0..15
    lane8 = tx % 8  # 0..7
    receiver = T.if_then_else(
        peer_i < 8,
        remote_node_base + ((rank + peer_i) % 8),
        local_node_base + ((rank + (peer_i - 8)) % 8),
    )
    dest_v = T.make_tensor(peers[receiver], (WORDS // 4, 4), "uint32")
    q_base = slot_v + (OFF_Q // 4) + rank * (TOKENS * (H // 32)) + job * 32
    for step in T.unroll(4):
        u = step * 8 + lane8
        T.call_extern(
            "void",
            "tl::stg128_cg",
            T.address_of(dest_v[q_base + u, 0]),
            T.address_of(words[u, 0]),
        )
    if lane8 < 2:
        s_v = slot_v + (OFF_SCALE // 4) + rank * (TOKENS * (H // 512)) + job * 2 + lane8
        T.call_extern(
            "void",
            "tl::stg128_cg",
            T.address_of(dest_v[s_v, 0]),
            T.address_of(packed_scales[lane8, 0]),
        )
    T.sync_threads()


@T.macro
def _pack_kblock(local_v, slot_base, ap_v, asp, desc, tile, k_base, k_tiles, threads, sm_tok, sm_pq, sm_ps):
    """Shared 16B uint4 coalesced SMEM-transposed tile packer over k_tiles contiguous K-tiles."""
    tx = T.get_thread_binding()
    lane = tx % 32
    num_rows = desc[tile, 1]
    slot_v = slot_base // 4
    vecs_per_row = k_tiles * 2  # 2 uint4 (8 uint32) per K-tile
    rows_per_it = threads // vecs_per_row  # 8 for k_tiles=8, 2 for k_tiles=32
    iters = 16 // rows_per_it  # 2 for k_tiles=8, 8 for k_tiles=32
    for it in T.unroll(iters):
        idx = it * threads + tx
        r = idx // vecs_per_row
        u = idx % vecs_per_row
        if r < num_rows:
            token = desc[tile, 2 + r] & 0xFF
            q_v = slot_v + (OFF_Q // 4) + token * (H // 32) + k_base * 2 + u
            for j in T.vectorized(4):
                sm_pq[r, u * 4 + j] = local_v[q_v, j]
            if u == 0:
                s_v = slot_v + (OFF_SCALE // 4) + token * (H // 512) + k_base // 8
                for s in T.unroll(k_tiles // 8):
                    for j in T.vectorized(4):
                        sm_ps[r, s * 4 + j] = local_v[s_v + s, j]
        else:
            for j in T.vectorized(4):
                sm_pq[r, u * 4 + j] = T.uint32(0)
            if u == 0:
                for s in T.unroll(k_tiles // 8):
                    for j in T.vectorized(4):
                        sm_ps[r, s * 4 + j] = T.uint32(0)
    T.sync_threads()

    for step in T.unroll(k_tiles // 4):
        k_loc = step * 4 + tx // 32
        k = k_base + k_loc
        w_loc = T.alloc_local((4,), "uint32")
        for reg in T.unroll(4):
            row = lane // 4 * 2 + reg % 2
            w_loc[reg] = sm_pq[row, k_loc * 8 + reg // 2 * 4 + lane % 4]
        for reg in T.vectorized(4):
            ap_v[(tile * 64 + k) * 32 + lane, reg] = w_loc[reg]
        scale = T.alloc_var("uint32", init=0)
        for j in T.unroll(2):
            row = (lane % 4 * 8 + lane // 4) * 2 + j
            if row < num_rows:
                packed_pair = (sm_ps[row, k_loc // 2] >> ((k_loc % 2) * 16)) & T.uint32(0xFFFF)
                scale = scale | (packed_pair << (16 * j))
        asp[(tile * 64 + k) * 32 + lane] = scale


@T.macro
def pack_tile(local_v, slot_base, ap_v, asp, desc, tile, stripe, threads, sm_tok, sm_pq, sm_ps):
    """16B uint4 coalesced SMEM-transposed tile packer."""
    k_per_part = (H // 64) // PACK_PARTS
    _pack_kblock(
        local_v,
        slot_base,
        ap_v,
        asp,
        desc,
        tile,
        stripe * k_per_part,
        k_per_part,
        threads,
        sm_tok,
        sm_pq,
        sm_ps,
    )


@T.macro
def prefetch_fc2_128(wt, ws, expert, first, ng, stage, chunk, sm_wt, sm_ws, is_gate):
    tx = T.get_thread_binding()
    width = 4
    nrows = 2048 if is_gate else 4096
    kdim = 4096 if is_gate else 1024
    for it in T.unroll(8):
        idx = it * 128 + tx
        r = idx // (width * 2)
        u = idx % (width * 2)
        row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I if is_gate else first + r
        dst = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
        off = (expert * nrows + row) * (kdim // 8) + chunk * width * 8 + u * 4
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_wt.data, dst * 4, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), wt.data, off * 4, 16, 1),
            16,
        )
    for it in T.unroll(1):
        r = it * 128 + tx
        if r < 128:
            row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I if is_gate else first + r
            dst = stage * 512 + r * width
            off = (expert * nrows + row) * (kdim // 64) + chunk * width
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, dst * 2, width * 2, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), ws.data, off * 2, width * 2, 1),
                width * 2,
            )
    T.ptx_commit_group()


@T.macro
def project_fc2_128(dp, ds, wt, ws, acc, tile, expert, nt, ng, sm_wt, sm_ws):
    tx = T.get_thread_binding()
    lane = tx % 32
    first = nt * 64 if ng == 1 else nt // 4 * 256
    a = T.alloc_local((4,), "uint32")
    b = T.alloc_local((4, 4), "uint32")
    width = 4
    prefetch_fc2_128(wt, ws, expert, first, ng, 0, 0, sm_wt, sm_ws, False)
    for chunk in T.serial(16 // width):
        stage = chunk % 2
        if chunk + 1 < 16 // width:
            prefetch_fc2_128(wt, ws, expert, first, ng, 1 - stage, chunk + 1, sm_wt, sm_ws, False)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        kb = chunk * width
        for kk in T.unroll(width):
            k = kb + kk
            ak = (tile * 16 + k) * 32 + lane
            for j in T.vectorized(4):
                a[j] = dp[ak, j]
            sa = ds[ak // 4, ak % 4]
            for half in T.unroll(2):
                sr = half * 64 + lane % 4 * 16 + lane // 4 * 2
                sb = T.cast(sm_ws[stage * 512 + sr * width + kk], "uint32") | (
                    T.cast(sm_ws[stage * 512 + (sr + 1) * width + kk], "uint32") << 16
                )
                for atom in T.unroll(4):
                    r = half * 64 + atom * 16 + (lane % 8) * 2 + lane // 16
                    u = kk * 2 + lane // 8 % 2
                    off = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
                    T.ptx_ldmatrix(False, 4, T.access_ptr(sm_wt[off], "r", extent=4), T.access_ptr(b[atom, 0], "w", extent=4))
                    T.ptx_mma_scaled(
                        "float32",
                        "m16n16k64",
                        "row",
                        "col",
                        "e2m1",
                        "e2m1",
                        "fp32",
                        a.data,
                        0,
                        b.data,
                        atom * 8,
                        acc.data,
                        (half * 4 + atom) * 8,
                        T.bool(False),
                        sa,
                        sb,
                        0,
                        atom,
                    )
        T.sync_threads()


@T.macro
def prefetch_fc2_with_act(dp, ds, tile, act0, act1, wt, ws, expert, first, ng, stage, chunk, sm_wt, sm_ws, is_gate):
    tx = T.get_thread_binding()
    width = 8 // ng
    nrows = 2048 if is_gate else 4096
    kdim = 4096 if is_gate else 1024
    for it in T.unroll(8):
        idx = it * 128 + tx
        r = idx // (width * 2)
        u = idx % (width * 2)
        row = first + r // 64 * 32 + r % 32 + r % 64 // 32 * I if is_gate else first + r
        dst = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
        off = (expert * nrows + row) * (kdim // 8) + chunk * width * 8 + u * 4
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_wt.data, dst * 4, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), wt.data, off * 4, 16, 1),
            16,
        )
    if chunk % 4 == 0:
        for issue in T.unroll(2):
            i = issue * 128 + tx
            row = i // 1
            k = (i % 1) * 8
            dst = (chunk // 4 % 2) * 2048 + row * 8 + k
            src = (expert * H + first + row) * 16 + chunk * 2 + k
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, dst * 2, 16, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), ws.data, src * 2, 16, 1),
                16,
            )
    if tx < 32:
        for kk in T.unroll(2):
            src = (tile * 16 + chunk * 2 + kk) * 32 + tx
            dst = (stage * 2 + kk) * 32 + tx
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), act0.data, dst * 16, 16, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), dp.data, src * 16, 16, 1),
                16,
            )
            T.ptx_cp_async(
                T.tvm_access_ptr(T.type_annotation("uint8"), act0.data, (512 + dst) * 4, 4, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), ds.data, src * 4, 4, 1),
                4,
            )
    T.ptx_commit_group()


@T.macro
def project_fc2_with_act(dp, ds, wt, ws, acc, tile, expert, nt, ng, sm_wt, sm_ws, act0, act1):
    tx = T.get_thread_binding()
    lane = tx % 32
    first = nt * 64 if ng == 1 else nt // 4 * 256
    work = 0 if ng == 1 else tx // 32
    _ws32 = T.view(sm_ws, (2048,), "uint32")
    a = T.alloc_local((4,), "uint32")
    b = T.alloc_local((4, 4), "uint32")
    width = 8 // ng
    prefetch_fc2_with_act(dp, ds, tile, act0, act1, wt, ws, expert, first, ng, 0, 0, sm_wt, sm_ws, False)
    for chunk in T.serial(16 // width):
        stage = chunk % 2
        if chunk + 1 < 16 // width:
            prefetch_fc2_with_act(dp, ds, tile, act0, act1, wt, ws, expert, first, ng, 1 - stage, chunk + 1, sm_wt, sm_ws, False)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        for kk in T.unroll(width):
            for j in T.vectorized(4):
                a[j] = act0[((stage * width + kk) * 32 + lane) * 4 + j]
            sa = act0[512 + (stage * width + kk) * 32 + lane]
            sr = work * 64 + lane % 4 * 16 + lane // 4 * 2
            soff = (chunk // 4 % 2) * 2048 + sr * 8 + chunk % 4 * 2 + kk
            sb = T.cast(sm_ws[soff], "uint32") | (T.cast(sm_ws[soff + 8], "uint32") << 16)
            for atom in T.unroll(4):
                r = work * 64 + atom * 16 + (lane % 8) * 2 + lane // 16
                u = kk * 2 + lane // 8 % 2
                off = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
                T.ptx_ldmatrix(False, 4, T.access_ptr(sm_wt[off], "r", extent=4), T.access_ptr(b[atom, 0], "w", extent=4))
                T.ptx_mma_scaled(
                    "float32",
                    "m16n16k64",
                    "row",
                    "col",
                    "e2m1",
                    "e2m1",
                    "fp32",
                    a.data,
                    0,
                    b.data,
                    atom * 8,
                    acc.data,
                    atom * 8,
                    T.bool(False),
                    sa,
                    sb,
                    0,
                    atom,
                )
        T.sync_threads()


@T.macro
def down_tile_local(
    dp_v,
    ds_v,
    wt,
    ws,
    bias,
    local_bf16,
    slot_base,
    desc,
    tile,
    stripe,
    qbase,
    threads,
    temp,
    sm_dp4,
    sm_ds4,
    sm_rrow_q,
    sm_nrows_q,
):
    """SMEM-cached FC2 with branchless compute loops for both nm=4 warp-broadcast and nm=1."""
    tx = T.get_thread_binding()
    lane, warp = tx % 32, tx // 32
    halves = (H // 64 // (threads // 32)) // DOWN_PARTS  # 2 when DOWN_PARTS=8
    result_bf16_base = (slot_base + OFF_RESULT) * 2

    sm_wt = T.view(sm_dp4, (8192,), "uint32")
    sm_ws = T.view(sm_ds4, (4096,), "uint16")
    if qbase >= 0:
        q_stripe = (tile - qbase) * DOWN_PARTS + stripe
        my_tile = qbase + warp
        expert = desc[my_tile, 0]
        if tx < 4:
            sm_nrows_q[tx] = desc[qbase + tx, 1]
        if tx < 64:
            sm_rrow_q[tx // 16, tx % 16] = desc[qbase + (tx // 16), 2 + (tx % 16)] >> 8
        T.sync_threads()
        my_nrows = sm_nrows_q[warp]
        nt_base = q_stripe * halves
        paired_out = T.alloc_local((64,), "float32")
        T.clear(paired_out)
        project_fc2_128(dp_v, ds_v, wt, ws, paired_out, my_tile, expert, nt_base, 1, sm_wt, sm_ws)
        for half in T.unroll(2):
            nt_q = nt_base + half
            for p in T.unroll(2):
                row = lane // 4 * 2 + p
                if row < my_nrows:
                    for q in T.unroll(4):
                        for j in T.unroll(4):
                            col = q * 16 + lane % 4 * 4 + j
                            temp[row, warp * 64 + col] = T.cast(
                                paired_out[half * 32 + q * 8 + j % 2 * 4 + j // 2 + 2 * p] + bias[expert, nt_q * 64 + col],
                                "bfloat16",
                            )
            T.sync_threads()
            r_out = tx // 8  # 0..15
            col_out = (tx % 8) * 8  # 0, 8, ..., 56
            for m in T.unroll(4):
                if r_out < sm_nrows_q[m]:
                    rrow = sm_rrow_q[m, r_out]
                    for j in T.vectorized(8):
                        local_bf16[result_bf16_base + rrow * H + nt_q * 64 + col_out + j] = temp[r_out, m * 64 + col_out + j]
            T.sync_threads()
    else:
        expert = desc[tile, 0]
        if tx == 0:
            sm_nrows_q[0] = desc[tile, 1]
        if tx < 16:
            sm_rrow_q[0, tx] = desc[tile, 2 + tx] >> 8
        T.sync_threads()
        nr0 = sm_nrows_q[0]
        for half in T.serial(halves):
            sub_stripe = stripe * halves + half
            nt_s = sub_stripe * (threads // 32) + warp
            accum = T.alloc_local((32,), "float32")
            T.clear(accum)
            act0 = T.view(temp, (2048,), "uint32")
            project_fc2_with_act(dp_v, ds_v, wt, ws, accum, tile, expert, nt_s, 4, sm_wt, sm_ws, act0, act0)
            for p in T.unroll(2):
                row = lane // 4 * 2 + p
                if row < nr0:
                    for q in T.unroll(4):
                        for j in T.unroll(4):
                            col = q * 16 + lane % 4 * 4 + j
                            temp[row, warp * 64 + col] = T.cast(
                                accum[q * 8 + j % 2 * 4 + j // 2 + 2 * p] + bias[expert, nt_s * 64 + col],
                                "bfloat16",
                            )
            T.sync_threads()
            for chunk in T.serial(T.ceildiv(nr0, 4)):
                row = chunk * 4 + tx // (threads // 4)
                if row < nr0:
                    result_row = sm_rrow_q[0, row]
                    start = tx % (threads // 4) * 8
                    for j in T.vectorized(8):
                        local_bf16[result_bf16_base + result_row * H + sub_stripe * (threads * 2) + start + j] = temp[row, start + j]
            T.sync_threads()


@T.macro
def _fill_tile_rows(desc, sm_mlo, sm_mhi, sm_ids_tbl, tile, expert, lane):
    """Populate packed (token | (result_row << 8)) entries for one tile across 32 lanes."""
    m_lo = sm_mlo[tile]
    m_hi = sm_mhi[tile]
    n_lo_t = T.call_extern("int32", "__popc", m_lo)
    bit = T.uint32(1) << lane
    if (m_lo & bit) != T.uint32(0):
        row = T.call_extern("int32", "__popc", m_lo & (bit - T.uint32(1)))
        origin = lane // TOKENS
        origin_tok = lane % TOKENS
        route = sm_ids_tbl[origin, expert]
        slot_k = T.cast(
            (route >> (TOKENS + SLOT_BITS * origin_tok)) & T.uint32(0xF),
            "int32",
        )
        rrow = (origin * TOP + slot_k) * TOKENS + origin_tok
        desc[tile, 2 + row] = lane | (rrow << 8)
    if (m_hi & bit) != T.uint32(0):
        row = n_lo_t + T.call_extern("int32", "__popc", m_hi & (bit - T.uint32(1)))
        tok_hi = 32 + lane
        origin = tok_hi // TOKENS
        origin_tok = tok_hi % TOKENS
        route = sm_ids_tbl[origin, expert]
        slot_k = T.cast(
            (route >> (TOKENS + SLOT_BITS * origin_tok)) & T.uint32(0xF),
            "int32",
        )
        rrow = (origin * TOP + slot_k) * TOKENS + origin_tok
        desc[tile, 2 + row] = tok_hi | (rrow << 8)


@T.macro
def make_all_tiles_16(local_v, slot_base, desc, counts, sm_mlo, sm_mhi, sm_ids_tbl, sm_meta, worker):
    """16-CTA x 4-warp (64-way) parallel tile builder: 0 global state clears inside loop."""
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    slot_v = slot_base // 4
    ids_r = tx // 8
    ids_c = (tx % 8) * 4
    for j in T.vectorized(4):
        sm_ids_tbl[ids_r, ids_c + j] = local_v[slot_v + (OFF_IDS // 4) + tx, j]
    T.sync_threads()

    if tx < E:
        lo = T.alloc_var("uint32", init=0)
        hi = T.alloc_var("uint32", init=0)
        for src in T.unroll(8):
            lo = lo | ((sm_ids_tbl[src, tx] & T.uint32(TOKEN_MASK)) << (TOKENS * src))
        for src in T.unroll(8):
            hi = hi | ((sm_ids_tbl[8 + src, tx] & T.uint32(TOKEN_MASK)) << (TOKENS * src))
        n_lo = T.call_extern("int32", "__popc", lo)
        n_hi = T.call_extern("int32", "__popc", hi)
        rows = n_lo + n_hi
        m0 = T.alloc_var("uint32", init=0)
        m1 = T.alloc_var("uint32", init=0)
        m2 = T.alloc_var("uint32", init=0)
        m3 = T.alloc_var("uint32", init=0)
        tiles = T.alloc_var("int32", init=0)
        if rows > 0:
            if rows <= 16:
                tiles = 1
            else:
                m0 = T.if_then_else(n_lo <= 16, lo, lo & T.uint32(0xFFFF))
                m1 = T.if_then_else(n_lo <= 16, T.uint32(0), lo & T.uint32(0xFFFF0000))
                m2 = T.if_then_else(n_hi <= 16, hi, hi & T.uint32(0xFFFF))
                m3 = T.if_then_else(n_hi <= 16, T.uint32(0), hi & T.uint32(0xFFFF0000))
                tiles = (
                    T.cast(m0 != T.uint32(0), "int32")
                    + T.cast(m1 != T.uint32(0), "int32")
                    + T.cast(m2 != T.uint32(0), "int32")
                    + T.cast(m3 != T.uint32(0), "int32")
                )
        prefix = T.alloc_var("int32", init=tiles)
        for d in T.unroll(5):
            prev = T.shfl_up(prefix, 1 << d)
            if tx >= (1 << d):
                prefix += prev
        first = prefix - tiles
        if tx == E - 1:
            counts[0] = prefix
        if rows > 0:
            if rows <= 16:
                sm_meta[0, first] = tx
                sm_meta[1, first] = rows
                sm_meta[2, first] = -1
                sm_mlo[first] = lo
                sm_mhi[first] = hi
            else:
                q_tag = T.if_then_else(tiles == 4 and DOWN_PARTS == 8, first, -1)
                off = T.alloc_var("int32", init=0)
                if m0 != T.uint32(0):
                    t = first + off
                    sm_meta[0, t] = tx
                    sm_meta[1, t] = T.call_extern("int32", "__popc", m0)
                    sm_meta[2, t] = q_tag
                    sm_mlo[t] = m0
                    sm_mhi[t] = T.uint32(0)
                    off += 1
                if m1 != T.uint32(0):
                    t = first + off
                    sm_meta[0, t] = tx
                    sm_meta[1, t] = T.call_extern("int32", "__popc", m1)
                    sm_meta[2, t] = q_tag
                    sm_mlo[t] = m1
                    sm_mhi[t] = T.uint32(0)
                    off += 1
                if m2 != T.uint32(0):
                    t = first + off
                    sm_meta[0, t] = tx
                    sm_meta[1, t] = T.call_extern("int32", "__popc", m2)
                    sm_meta[2, t] = q_tag
                    sm_mlo[t] = T.uint32(0)
                    sm_mhi[t] = m2
                    off += 1
                if m3 != T.uint32(0):
                    t = first + off
                    sm_meta[0, t] = tx
                    sm_meta[1, t] = T.call_extern("int32", "__popc", m3)
                    sm_meta[2, t] = q_tag
                    sm_mlo[t] = T.uint32(0)
                    sm_mhi[t] = m3
    T.sync_threads()

    total_tiles = counts[0]
    tile = T.alloc_var("int32", init=worker * (EXPERT_THREADS // 32) + warp)
    while tile < total_tiles:
        expert = sm_meta[0, tile]
        if lane == 0:
            desc[tile, 0] = expert
            desc[tile, 1] = sm_meta[1, tile]
            packed_tile = T.alloc_var("int32", init=tile)
            for rep in T.unroll(8):
                if rep < tile:  # noqa: SIM102 - preserve nested DSL predicates
                    if sm_mlo[tile] == sm_mlo[rep] and sm_mhi[tile] == sm_mhi[rep]:
                        packed_tile = T.min(packed_tile, rep)
            desc[tile, 19] = packed_tile
            desc[tile, TILE_QUAD_BASE] = sm_meta[2, tile]
        _fill_tile_rows(desc, sm_mlo, sm_mhi, sm_ids_tbl, tile, expert, lane)
        tile += R * (EXPERT_THREADS // 32)
    T.sync_threads()


@lru_cache(None)
def compile_init_sym():
    @T.prim_func
    def atrex_ppu_ep16_init_sym(peers: T.Tensor((R,), T.ptr), rank: T.int32):
        with T.Kernel(1, threads=32):
            lane = T.get_thread_binding()
            local = T.make_tensor(peers[rank], (WORDS,), "uint32")
            if lane < HEADER:
                local[lane] = 0

    return (
        tilelang.compile(
            atrex_ppu_ep16_init_sym,
            target=PPU_TARGET,
            execution_backend="tvm_ffi",
        )
        .adapter.get_exportable_executable()
        .jit()
        .main
    )
