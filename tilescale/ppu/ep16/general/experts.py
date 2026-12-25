"""MXFP4 expert projections and packing for the general profile."""

from tilelang.ppu import language as T

from ...megamoe.config import ATREX_EP16
from ...megamoe.primitives import exponent, stage_mx_scale_panel, scale_panel_word

R, TOKENS, H, I, E, TOP = ATREX_EP16.kernel_dims
MAX_TILES = 4 * E  # 128
EXPERT_THREADS = 128
PACK_PARTS = 8
GATE_PARTS = I // 64 // (EXPERT_THREADS // 64)  # 8
DOWN_PARTS = 8
OFF_IDS = 0
OFF_WEIGHTS = OFF_IDS + R * E  # 512 (size: 640 uint32)
OFF_Q = OFF_WEIGHTS + R * TOKENS * TOP  # 1,152 (divisible by 128)
OFF_SCALE = OFF_Q + R * TOKENS * (H // 8)  # 33,920
OFF_RESULT = OFF_SCALE + R * TOKENS * (H // 128)  # 35,968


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
            T.call_extern(
                "void",
                "tl::ldg128_cg",
                T.tvm_access_ptr(T.type_annotation("uint32"), ap.data, (tile * 64 + kb + ki) * 128 + lane * 4, 4, 1),
                T.access_ptr(a[ki, 0], "w", extent=4),
            )
            scales_a[ki] = T.call_extern(
                "uint32",
                "tl::ldg32_cg",
                T.tvm_access_ptr(T.type_annotation("uint32"), asp.data, (tile * 64 + kb + ki) * 32 + lane, 1, 1),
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
def prefetch_quad_stage(ap, asp, packed, wt, ws, expert, first, stage, chunk, sm_wt, sm_ws):
    tx = T.get_thread_binding()
    width = 4
    nrows = 2048
    kdim = 4096
    kk_s = (tx % 32) // 8
    j_s = tx % 8
    ss16 = (packed * 64 + chunk * width + kk_s) * 32 + j_s * 4
    sd16 = 2048 + stage * 1024 + (kk_s * 128 + (tx // 32) * 32 + j_s * 4) * 2
    T.ptx_cp_async(
        T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, sd16 * 2, 16, 2),
        T.tvm_access_ptr(T.type_annotation("uint8"), asp.data, ss16 * 4, 16, 1),
        16,
    )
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
    for kk in T.unroll(width):
        srcv = ((packed * 64 + (chunk * width + kk)) * 32 + (tx % 32)) * 4
        dstv = stage * 4096 + 2048 + (kk * 128 + tx) * 4
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_wt.data, dstv * 4, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), ap.data, srcv * 4, 16, 1),
            16,
        )
    T.ptx_commit_group()


@T.macro
def project_quad_stage(ap, asp, wt, ws, acc, tile, expert, nt, group, sm_wt, sm_ws, worker):
    tx = T.get_thread_binding()
    lane = tx % 32
    first = nt * 64 + group * 32
    work = 0
    a = T.alloc_local((4, 4), "uint32")
    scales_a = T.alloc_local((4,), "uint32")
    b = T.alloc_local((2, 2, 4), "uint32")
    sm_scale_words = T.view(sm_ws, (2048,), "uint32")
    scale_pairs = T.alloc_local((2, 2, 2), "uint32")
    part = T.alloc_local((32,), "float32")
    T.clear(acc)
    T.clear(part)
    width = 4
    stage_mx_scale_panel(ws, sm_wt, 32768, expert, first, 2 * I, 64, 32, I, 64, 128)
    prefetch_quad_stage(ap, asp, tile, wt, ws, expert, first, 0, 0, sm_wt, sm_ws)
    for chunk in T.serial(16):
        stage = chunk % 2
        if chunk + 1 < 16:
            prefetch_quad_stage(ap, asp, tile, wt, ws, expert, first, 1 - stage, chunk + 1, sm_wt, sm_ws)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        for ki in T.unroll(width):
            for j in T.vectorized(4):
                a[ki, j] = sm_wt[stage * 4096 + 2048 + (ki * 128 + tx) * 4 + j]
            scales_a[ki] = sm_scale_words[1024 + stage * 512 + ki * 128 + tx]
        for sid in T.unroll(2):
            sf_row = sid * 32 + lane % 2 * 16 + lane // 4 * 2
            for r in T.unroll(2):
                for kpair in T.vectorized(2):
                    row_s = sf_row + r
                    scale_pairs[sid, r, kpair] = sm_wt[8192 + scale_panel_word(row_s, chunk * 2 + kpair, 64)]
        for kk in T.unroll(width):
            sa = scales_a[kk]
            for bank in T.unroll(2):
                low = scale_pairs[bank, 0, kk // 2]
                high = scale_pairs[bank, 1, kk // 2]
                sb = T.if_then_else(
                    kk % 2 == 0,
                    (low & T.uint32(65535)) | (high << 16),
                    (low >> 16) | (high & T.uint32(0xFFFF0000)),
                )
                for atom in T.unroll(2):
                    r = work * 64 + bank * 32 + atom * 16 + (lane % 8) * 2 + lane // 16
                    u = kk * 2 + lane // 8 % 2
                    off = stage * 4096 + (r * (width * 2) + (u ^ (r % (width * 2)))) * 4
                    T.ptx_ldmatrix(
                        False,
                        4,
                        T.access_ptr(sm_wt[off], "r", extent=4),
                        T.access_ptr(b[bank, atom, 0], "w", extent=4),
                    )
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
        if (chunk + 1) % 2 == 0:
            for j in T.unroll(32):
                acc[j] = acc[j] + part[j]
            T.clear(part)


@T.macro
def _gate_tile_impl(ap, asp, gu, gs, bias, dp, ds, my_tile, expert, nt, group, ng, sm_wt, sm_ws, packed_tile, worker):
    """Branchless FC1 core: 3-stage SW-pipelined MXFP4 gate+up GEMM, HW SwiGLU, HW RTTE requant."""
    lane = T.get_thread_binding() % 32
    accum = T.alloc_local((32,), "float32")
    T.clear(accum)
    if ng == 1:
        project_quad_stage(ap, asp, gu, gs, accum, packed_tile, expert, nt, group, sm_wt, sm_ws, worker)
    else:
        project_raw_fc1(ap, asp, gu, gs, accum, packed_tile, expert, nt, group, ng, sm_wt, sm_ws)
    bias_g = T.alloc_local((2, 4), "float32")
    bias_u = T.alloc_local((2, 4), "float32")
    for q in T.unroll(2):
        first_col = nt * 64 + group * 32 + q * 16 + lane % 4 * 4
        for j in T.vectorized(4):
            bias_g[q, j] = bias[expert, first_col + j]
            bias_u[q, j] = bias[expert, I + first_col + j]
    packed_words = T.alloc_local((2, 2), "uint32")
    for p in T.unroll(2):
        row = lane // 4 * 2 + p
        values = T.alloc_local((8,), "float32")
        peak = T.alloc_var("float32", init=0)
        for q in T.unroll(2):
            for j in T.unroll(4):
                idx = q * 8 + (j % 2) * 4 + j // 2 + 2 * p
                g = T.cast(T.cast(accum[idx] + bias_g[q, j], "bfloat16"), "float32")
                u = T.cast(
                    T.cast(accum[16 + idx] + bias_u[q, j], "bfloat16"),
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
            ds_idx1 = (
                (((my_tile - T.get_thread_binding() // 32) * (I // 64) + nt * 4 + T.get_thread_binding() // 32) * 32 + row // 2 * 4) * 4
                + row % 2 * 2
                + group
            )
            T.call_extern(
                "void",
                "tl::stg8_cg",
                T.tvm_access_ptr(T.type_annotation("uint8"), ds.data, ds_idx1, 1, 2),
                T.cast(ex, "uint32"),
            )
        for q in T.unroll(2):
            s0 = values[q * 4 + 0] * inv_scale
            s1 = values[q * 4 + 1] * inv_scale
            s2 = values[q * 4 + 2] * inv_scale
            s3 = values[q * 4 + 3] * inv_scale
            p_hi = T.call_extern("int32", "__ppukernel_f322f4_rtte", s2, s3, T.int32(0), T.int32(0))
            p_lo = T.call_extern("int32", "__ppukernel_f322f4_rtte", s0, s1, p_hi, T.int32(0))
            half = T.reinterpret("uint32", p_lo) & T.uint32(0xFFFF)
            word = half | (T.shfl_down(half, 1) << 16)
            packed_words[q, p] = word
    if lane % 2 == 0:
        for q in T.unroll(2):
            swizzle = (lane // 4 * 4 + 2 * q + lane % 4 // 2) * 4 + 2 * group
            dp_idx1 = ((my_tile - T.get_thread_binding() // 32) * (I // 64) + nt * 4 + T.get_thread_binding() // 32) * 128 + swizzle
            T.call_extern(
                "void",
                "tl::stg64_cg",
                T.tvm_access_ptr(T.type_annotation("uint32"), dp.data, dp_idx1, 2, 2),
                packed_words[q, 0],
                packed_words[q, 1],
            )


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
                T.tvm_access_ptr(T.type_annotation("uint8"), sm_act.data, 32768 + dst * 16, 16, 2),
                T.tvm_access_ptr(T.type_annotation("uint8"), ap.data, src * 16, 16, 1),
                16,
            )
            if tx < 8:
                src16 = (packed * 64 + chunk * width + k) * 32 + tx * 4
                dst16 = (stage * width + k) * 32 + tx * 4
                T.ptx_cp_async(
                    T.tvm_access_ptr(T.type_annotation("uint8"), sm_act.data, 32768 + (512 + dst16) * 4, 16, 2),
                    T.tvm_access_ptr(T.type_annotation("uint8"), asp.data, src16 * 4, 16, 1),
                    16,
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
                a[ki, j] = sm_act[8192 + ((stage * width + ki) * 32 + lane) * 4 + j]
            scales_a[ki] = sm_act[8192 + 512 + (stage * width + ki) * 32 + lane]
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
    bias_g = T.alloc_local((2, 4), "float32")
    bias_u = T.alloc_local((2, 4), "float32")
    for q in T.unroll(2):
        first_col = nt * 64 + group * 32 + q * 16 + lane % 4 * 4
        for j in T.vectorized(4):
            bias_g[q, j] = bias[expert, first_col + j]
            bias_u[q, j] = bias[expert, I + first_col + j]
    packed_words = T.alloc_local((2, 2), "uint32")
    for p in T.unroll(2):
        row = lane // 4 * 2 + p
        values = T.alloc_local((8,), "float32")
        peak = T.alloc_var("float32", init=0)
        for q in T.unroll(2):
            for j in T.unroll(4):
                idx = q * 8 + (j % 2) * 4 + j // 2 + 2 * p
                g = T.cast(T.cast(accum[idx] + bias_g[q, j], "bfloat16"), "float32")
                u = T.cast(
                    T.cast(accum[16 + idx] + bias_u[q, j], "bfloat16"),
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
            ds_idx2 = ((my_tile * (I // 64) + nt) * 32 + row // 2 * 4) * 4 + row % 2 * 2 + group
            T.call_extern(
                "void",
                "tl::stg8_cg",
                T.tvm_access_ptr(T.type_annotation("uint8"), ds.data, ds_idx2, 1, 2),
                T.cast(ex, "uint32"),
            )
        for q in T.unroll(2):
            s0 = values[q * 4 + 0] * inv_scale
            s1 = values[q * 4 + 1] * inv_scale
            s2 = values[q * 4 + 2] * inv_scale
            s3 = values[q * 4 + 3] * inv_scale
            p_hi = T.call_extern("int32", "__ppukernel_f322f4_rtte", s2, s3, T.int32(0), T.int32(0))
            p_lo = T.call_extern("int32", "__ppukernel_f322f4_rtte", s0, s1, p_hi, T.int32(0))
            half = T.reinterpret("uint32", p_lo) & T.uint32(0xFFFF)
            word = half | (T.shfl_down(half, 1) << 16)
            packed_words[q, p] = word
    if lane % 2 == 0:
        for q in T.unroll(2):
            swizzle = (lane // 4 * 4 + 2 * q + lane % 4 // 2) * 4 + 2 * group
            dp_idx2 = (my_tile * (I // 64) + nt) * 128 + swizzle
            T.call_extern(
                "void",
                "tl::stg64_cg",
                T.tvm_access_ptr(T.type_annotation("uint32"), dp.data, dp_idx2, 2, 2),
                packed_words[q, 0],
                packed_words[q, 1],
            )


@T.macro
def gate_tile_staged(ap, asp, gu, gs, bias, dp, ds, desc, tile, stripe, qbase, threads, sm_wt, sm_ws, sm_act, worker):
    """FC1 entry split cleanly by qbase so neither nm=4 nor nm=1 executes inner branches."""
    warp = T.get_thread_binding() // 32
    if qbase >= 0:
        q_stripe = (tile - qbase) * GATE_PARTS + stripe
        my_tile = qbase + warp
        nt = q_stripe // 2
        group = q_stripe % 2
        expert = desc[my_tile, 0]
        _gate_tile_impl(ap, asp, gu, gs, bias, dp, ds, my_tile, expert, nt, group, 1, sm_wt, sm_ws, desc[my_tile, 19], worker)
    else:
        nt = stripe * (threads // 64) + warp // 2
        group = warp % 2
        expert = desc[tile, 0]
        _staged_short_impl(ap, asp, gu, gs, bias, dp, ds, tile, expert, nt, group, sm_wt, sm_ws, desc[tile, 19], sm_act)


@T.macro
def _pack_kblock(local_v, slot_base, ap_v, asp, desc, tile, k_base, k_tiles, threads, sm_tok, sm_pq, sm_ps):
    """Shared 16B uint4 coalesced SMEM-transposed tile packer over k_tiles contiguous K-tiles."""
    tx = T.get_thread_binding()
    lane = tx % 32
    num_rows = desc[tile, 1]
    if tx < 16:
        sm_tok[tx] = desc[tile, 2 + tx] & 0xFF
    T.sync_threads()

    slot_v = slot_base // 4
    vecs_per_row = k_tiles * 2  # 2 uint4 (8 uint32) per K-tile
    rows_per_it = threads // vecs_per_row  # 8 for k_tiles=8, 2 for k_tiles=32
    iters = 16 // rows_per_it  # 2 for k_tiles=8, 8 for k_tiles=32
    for it in T.unroll(iters):
        idx = it * threads + tx
        r = idx // vecs_per_row
        u = idx % vecs_per_row
        if r < num_rows:
            token = sm_tok[r]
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
        T.call_extern(
            "void",
            "tl::stg128_cg",
            T.tvm_access_ptr(T.type_annotation("uint32"), ap_v.data, ((tile * 64 + k) * 32 + lane) * 4, 4, 2),
            w_loc[0],
            w_loc[1],
            w_loc[2],
            w_loc[3],
        )
        scale = T.alloc_var("uint32", init=0)
        for j in T.unroll(2):
            row = (lane % 4 * 8 + lane // 4) * 2 + j
            if row < num_rows:
                packed_pair = (sm_ps[row, k_loc // 2] >> ((k_loc % 2) * 16)) & T.uint32(0xFFFF)
                scale = scale | (packed_pair << (16 * j))
        T.call_extern(
            "void",
            "tl::stg32_cg",
            T.tvm_access_ptr(T.type_annotation("uint32"), asp.data, (tile * 64 + k) * 32 + lane, 1, 2),
            scale,
        )
    T.sync_threads()


@T.macro
def pack_canonical_stripe(local_v, slot_base, ap_v, asp, group, stripe, threads, sm_pq, sm_ps):
    """Pack one stripe of 16 consecutive tokens in the ordinary FC1 layout."""
    tx = T.get_thread_binding()
    lane = tx % 32
    tile = MAX_TILES + group
    k_tiles = (H // 64) // PACK_PARTS
    k_base = stripe * k_tiles
    slot_v = slot_base // 4
    vecs_per_row = k_tiles * 2  # 2 uint4 (8 uint32) per K-tile
    rows_per_it = threads // vecs_per_row  # 8 for k_tiles=8, 2 for k_tiles=32
    iters = 16 // rows_per_it  # 2 for k_tiles=8, 8 for k_tiles=32
    for it in T.unroll(iters):
        idx = it * threads + tx
        r = idx // vecs_per_row
        u = idx % vecs_per_row
        token = group * 16 + r
        q_v = slot_v + (OFF_Q // 4) + token * (H // 32) + k_base * 2 + u
        for j in T.vectorized(4):
            sm_pq[r, u * 4 + j] = local_v[q_v, j]
        if u == 0:
            s_v = slot_v + (OFF_SCALE // 4) + token * (H // 512) + k_base // 8
            for s in T.unroll(k_tiles // 8):
                for j in T.vectorized(4):
                    sm_ps[r, s * 4 + j] = local_v[s_v + s, j]
    T.sync_threads()

    for step in T.unroll(k_tiles // 4):
        k_loc = step * 4 + tx // 32
        k = k_base + k_loc
        w_loc = T.alloc_local((4,), "uint32")
        for reg in T.unroll(4):
            row = lane // 4 * 2 + reg % 2
            w_loc[reg] = sm_pq[row, k_loc * 8 + reg // 2 * 4 + lane % 4]
        T.call_extern(
            "void",
            "tl::stg128_cg",
            T.tvm_access_ptr(T.type_annotation("uint32"), ap_v.data, ((tile * 64 + k) * 32 + lane) * 4, 4, 2),
            w_loc[0],
            w_loc[1],
            w_loc[2],
            w_loc[3],
        )
        scale = T.alloc_var("uint32", init=0)
        for j in T.unroll(2):
            row = (lane % 4 * 8 + lane // 4) * 2 + j
            if row < 16:
                packed_pair = (sm_ps[row, k_loc // 2] >> ((k_loc % 2) * 16)) & T.uint32(0xFFFF)
                scale = scale | (packed_pair << (16 * j))
        T.call_extern(
            "void",
            "tl::stg32_cg",
            T.tvm_access_ptr(T.type_annotation("uint32"), asp.data, (tile * 64 + k) * 32 + lane, 1, 2),
            scale,
        )
    T.sync_threads()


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
def project_raw_fc2(dp, ds, wt, ws, acc, tile, expert, nt, ng, sm_wt, sm_ws):
    tx = T.get_thread_binding()
    lane = tx % 32
    first = nt * 64 if ng == 1 else nt // 4 * 256
    work = 0 if ng == 1 else tx // 32
    a = T.alloc_local((4,), "uint32")
    b = T.alloc_local((4, 4), "uint32")
    width = 8 // ng
    prefetch_raw(wt, ws, expert, first, ng, 0, 0, sm_wt, sm_ws, False)
    for chunk in T.serial(16 // width):
        stage = chunk % 2
        if chunk + 1 < 16 // width:
            prefetch_raw(wt, ws, expert, first, ng, 1 - stage, chunk + 1, sm_wt, sm_ws, False)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        kb = chunk * width
        for kk in T.unroll(width):
            k = kb + kk
            ak = (tile * 16 + k) * 32 + lane
            T.call_extern(
                "void",
                "tl::ldg128_cg",
                T.tvm_access_ptr(T.type_annotation("uint32"), dp.data, ak * 4, 4, 1),
                T.access_ptr(a[0], "w", extent=4),
            )
            sa = T.call_extern(
                "uint32",
                "tl::ldg32_cg",
                T.tvm_access_ptr(T.type_annotation("uint32"), ds.data, ak, 1, 1),
            )
            sr = work * 64 + lane % 4 * 16 + lane // 4 * 2
            sb = T.cast(sm_ws[stage * 512 + sr * width + kk], "uint32") | (
                T.cast(sm_ws[stage * 512 + (sr + 1) * width + kk], "uint32") << 16
            )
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
def _acquire_fc2_gate(state, gated_base, group, required):
    if T.get_thread_binding() == 0:
        while T.atomic_load(state[gated_base + group], memory_order="relaxed") != required:
            T.evaluate(0)


@T.macro
def prefetch_fc2_128_3stage(dp, ds, tile, wt, ws, expert, first, stage, chunk, sm_pool, sm_ws):
    """3-stage unified W(8KB) + A(4KB) + scales(1.5KB) cp.async for M=64 x N=128 FC2 (zero bubble!)."""
    tx = T.get_thread_binding()
    for it in T.unroll(8):
        idx = it * 128 + tx
        r = idx // 8
        u = idx % 8
        row = first + r
        dst = stage * 4096 + (r * 8 + (u ^ (r % 8))) * 4
        off = (expert * H + row) * (I // 8) + chunk * 32 + u * 4
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_pool.data, dst * 4, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), wt.data, off * 4, 16, 1),
            16,
        )
    dst_s = stage * 512 + tx * 4
    off_s = (expert * H + first + tx) * (I // 64) + chunk * 4
    T.ptx_cp_async(
        T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, dst_s * 2, 8, 2),
        T.tvm_access_ptr(T.type_annotation("uint8"), ws.data, off_s * 2, 8, 1),
        8,
    )
    # The four warps cover one contiguous 8 KiB FP4 activation panel.
    # Warp zero also loads the matching 2 KiB of packed scales.
    warp_a = tx // 32
    slab = (tile * 16 * 32 + chunk * 512) * 16
    a_dst = 32768 + stage * 8192 + warp_a * 2048
    T.ppu_aiu_load(
        T.tvm_access_ptr(T.type_annotation("uint8"), sm_pool.data, a_dst, 2048, 2),
        T.tvm_access_ptr(T.type_annotation("uint8"), dp.data, slab + warp_a * 2048, 2048, 1),
        128,
        16,
        128,
        16,
        128,
        0,
        0,
        0,
        0,
        prefetch_bytes=128,
    )
    if warp_a == 0:
        scale_src = (tile * 16 * 32 + chunk * 512) * 4
        scale_dst = 4096 + stage * 2048
        T.ppu_aiu_load(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm_ws.data, scale_dst, 2048, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), ds.data, scale_src, 2048, 1),
            128,
            16,
            128,
            16,
            128,
            0,
            0,
            0,
            0,
            prefetch_bytes=128,
        )
    T.ptx_commit_group()


@T.macro
def project_fc2_128_3stage(dp, ds, wt, ws, acc, tile, expert, nt, sm_pool, sm_ws):
    """3-stage 2x2-warp M=64 x N=128 FC2: 0 wait bubble, 24 fewer regs, uint32 scale loads."""
    tx = T.get_thread_binding()
    lane = tx % 32
    pair = (tx // 64) * 2
    half = (tx // 32) % 2
    first = nt * 64
    a = T.alloc_local((2, 4), "uint32")
    sa = T.alloc_local((2,), "uint32")
    b = T.alloc_local((4,), "uint32")
    sm_ws32 = T.view(sm_ws, (2048,), "uint32")

    prefetch_fc2_128_3stage(dp, ds, tile, wt, ws, expert, first, 0, 0, sm_pool, sm_ws)
    for chunk in T.serial(4):
        stage = chunk % 2
        T.ptx_wait_group(0)
        T.sync_threads()
        if chunk < 3:
            prefetch_fc2_128_3stage(dp, ds, tile, wt, ws, expert, first, 1 - stage, chunk + 1, sm_pool, sm_ws)

        sr = half * 64 + (lane % 4) * 16 + (lane // 4) * 2
        for kk in T.unroll(4):
            sc_lo = sm_ws32[stage * 256 + sr * 2 + kk // 2]
            sc_hi = sm_ws32[stage * 256 + (sr + 1) * 2 + kk // 2]
            for m in T.unroll(2):
                a_off = 8192 + (stage * 4 + kk) * 512 + ((pair + m) * 32 + lane) * 4
                for j in T.vectorized(4):
                    a[m, j] = sm_pool[a_off + j]
                sa[m] = sm_ws32[1024 + (stage * 4 + kk) * 128 + (pair + m) * 32 + lane]
            sb = T.if_then_else(
                kk % 2 == 0,
                (sc_lo & T.uint32(0xFFFF)) | (sc_hi << 16),
                (sc_lo >> 16) | (sc_hi & T.uint32(0xFFFF0000)),
            )
            for atom in T.unroll(4):
                row = half * 64 + atom * 16 + (lane % 8) * 2 + (lane // 16)
                u = kk * 2 + (lane // 8) % 2
                off = stage * 4096 + (row * 8 + (u ^ (row % 8))) * 4
                T.ptx_ldmatrix(
                    False,
                    4,
                    T.access_ptr(sm_pool[off], "r", extent=4),
                    T.access_ptr(b[0], "w", extent=4),
                )
                for m in T.unroll(2):
                    T.ptx_mma_scaled(
                        "float32",
                        "m16n16k64",
                        "row",
                        "col",
                        "e2m1",
                        "e2m1",
                        "fp32",
                        a.data,
                        m * 8,
                        b.data,
                        0,
                        acc.data,
                        (m * 4 + atom) * 8,
                        T.bool(False),
                        sa[m],
                        sb,
                        0,
                        atom,
                    )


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
    sm_pool,
    sm_ds4,
    sm_rrow_q,
    sm_nrows_q,
    state,
    gated_base,
    wait_for_fc1,
):
    """3-stage SMEM-cached FC2 with direct register-to-global epilogue (0 SMEM epilogue, 0 extra sync!)."""
    tx = T.get_thread_binding()
    lane, warp = tx % 32, tx // 32
    tl, th = lane % 4, lane // 4
    halves = (H // 64 // (threads // 32)) // DOWN_PARTS  # 2 when DOWN_PARTS=8
    result_bf16_base = (slot_base + OFF_RESULT) * 2

    sm_ws = T.view(sm_ds4, (4096,), "uint16")
    if qbase >= 0:
        q_stripe = (tile - qbase) * DOWN_PARTS + stripe
        my_tile = qbase + warp
        expert = desc[my_tile, 0]
        if wait_for_fc1:
            _acquire_fc2_gate(state, gated_base, qbase, 4 * GATE_PARTS)
        T.sync_threads()
        pair = warp // 2 * 2
        nt_base = q_stripe * halves
        paired_out = T.alloc_local((64,), "float32")
        T.clear(paired_out)
        project_fc2_128_3stage(dp_v, ds_v, wt, ws, paired_out, qbase, expert, nt_base, sm_pool, sm_ws)
        nt_q = nt_base + (warp % 2)
        for ab in T.unroll(2):
            biases = T.alloc_local((2, 4), "float32")
            for atom in T.unroll(2):
                for j in T.vectorized(4):
                    biases[atom, j] = bias[expert, nt_q * 64 + ab * 32 + atom * 16 + tl * 4 + j]
            for m in T.unroll(2):
                for p in T.unroll(2):
                    row = th * 2 + p
                    bf = T.alloc_local((8,), "bfloat16")
                    for atom in T.unroll(2):
                        for j in T.unroll(4):
                            i = m * 32 + (ab * 2 + atom) * 8 + (j % 2) * 4 + j // 2 + 2 * p
                            bf[atom * 4 + j] = T.cast(paired_out[i] + biases[atom, j], "bfloat16")
                    words = T.view(bf, (4,), "uint32")
                    odd = tl % 2
                    x = T.shfl_xor(T.if_then_else(odd == 1, words[0], words[2]), 1)
                    y = T.shfl_xor(T.if_then_else(odd == 1, words[1], words[3]), 1)
                    rrow = (qbase + pair + m) * 16 + row
                    col = nt_q * 64 + ab * 32 + odd * 16 + (tl // 2) * 8
                    T.call_extern(
                        "void",
                        "tl::stg128_cg",
                        T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, result_bf16_base + rrow * H + col, 8, 2),
                        T.if_then_else(odd == 1, x, words[0]),
                        T.if_then_else(odd == 1, y, words[1]),
                        T.if_then_else(odd == 1, words[2], x),
                        T.if_then_else(odd == 1, words[3], y),
                    )
        T.sync_threads()
    else:
        expert = desc[tile, 0]
        if tx == 0:
            sm_nrows_q[0] = desc[tile, 1]
        if wait_for_fc1:
            _acquire_fc2_gate(state, gated_base, tile, GATE_PARTS)
        T.sync_threads()
        nr0 = sm_nrows_q[0]
        sm_wt_raw = T.make_tensor(T.address_of(sm_pool[0]), (10240,), "uint32")
        for half in T.serial(halves):
            sub_stripe = stripe * halves + half
            nt_s = sub_stripe * (threads // 32) + warp
            accum = T.alloc_local((32,), "float32")
            T.clear(accum)
            project_raw_fc2(dp_v, ds_v, wt, ws, accum, tile, expert, nt_s, 4, sm_wt_raw, sm_ws)
            b_vec = T.alloc_local((4, 4), "float32")
            for q in T.unroll(4):
                for j in T.vectorized(4):
                    b_vec[q, j] = bias[expert, nt_s * 64 + q * 16 + tl * 4 + j]
            for p in T.unroll(2):
                row = th * 2 + p
                if row < nr0:
                    rrow = tile * 16 + row
                    for q in T.unroll(4):
                        out_bf = T.alloc_local((4,), "bfloat16")
                        for j in T.unroll(4):
                            out_bf[j] = T.cast(
                                accum[q * 8 + (j % 2) * 4 + j // 2 + 2 * p] + b_vec[q, j],
                                "bfloat16",
                            )
                        T.call_extern(
                            "void",
                            "tl::stg_bf16x4_cg",
                            T.tvm_access_ptr(
                                T.type_annotation("bfloat16"),
                                local_bf16.data,
                                result_bf16_base + rrow * H + nt_s * 64 + q * 16 + tl * 4,
                                4,
                                2,
                            ),
                            T.access_ptr(out_bf[0], "r", extent=4),
                        )
        T.sync_threads()
