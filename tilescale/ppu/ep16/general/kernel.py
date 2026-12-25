"""Fused EP16 MegaMoE schedule for the general profile."""

from functools import lru_cache

import tilelang

from tilelang.ppu import language as T

from tilelang.transform import PassConfigKey

from .routing import (
    ALL_RANKS_MASK,
    DESC_STRIDE,
    DOWN_PARTS,
    E,
    EXPERTS,
    EXPERT_THREADS,
    FINISHED,
    GATE_PARTS,
    GATED,
    H,
    HEADER,
    I,
    LOGITS,
    MAX_TILES,
    MASKED_ROWS,
    ACTIVE_EXPERTS,
    MIN_BLOCKS_PER_SM,
    NUM_TILES,
    OFF_IDS,
    OFF_PARTIAL,
    OFF_RESULT,
    OFF_PREADY,
    OFF_BATCH_ACT,
    OFF_BATCH_OUT,
    OFF_BATCH_HDR,
    OFF_WEIGHTS,
    PACK_PARTS,
    PACKED,
    PERSISTENT_BLOCKS,
    PPU_TARGET,
    R,
    RESIDENT,
    RETURN_EPOCH,
    SLOT_BITS,
    SLOT_STRIDE,
    STATE_TOTAL_WORDS,
    STATE_WORDS,
    SYM_BYTES as SYM_BYTES,
    TILE_QUAD_BASE,
    TOKENS,
    TOP,
    WAVE_EPOCH,
    WORDS,
    broadcast_payload_slot16,
    clock64,
    compile_init_sym as compile_init_sym,
    gpu_fence,
    make_all_tiles_16,
    sys_fence,
)

from .experts import down_tile_local, gate_tile_staged, pack_canonical_stripe, pack_tile

from ..native import header_flags

ROUTER_READY = 5
DESC_DONE = 6
ROUTES_ARRIVED = 7
ROUTER_DONE = 8
TOPK_DONE = 9
FC2_NEXT = 10
TOPK_READY = 11
SACT_DONE = 12
CANONICAL_READY = 13
SDN_DONE = 14
QUANT_DONE = 15
SMALL_BF16 = 3
MEGA_ROUTER_SPLITS = 4
SHARED_UP_SPLITS = 2
SHARED_UP_NTILES = I // 16  # 64 (each tile computes 16 gate + 16 up cols + fused SwiGLU!)
SHARED_ACT_JOBS = SHARED_UP_NTILES  # 64
SHARED_DOWN_JOBS = H // 32  # 128 (1 single wave, 32 cols/CTA = 2x16 tiles!)
STREAM_ROUTER_SYMBOL = "tl::warp_router_tile<4096,1024,0>"


@T.macro
def router_tile_mma(x, w, logits, n_out, z, k_per_split, reduced, sm_big):
    """Compute a split-K router tile with the FP32 warp reduction primitive."""
    T.call_extern(
        "void",
        STREAM_ROUTER_SYMBOL,
        T.tvm_access_ptr(T.type_annotation("bfloat16"), x.data, 0, TOKENS * H, 1),
        T.tvm_access_ptr(T.type_annotation("bfloat16"), w.data, 0, EXPERTS * H, 1),
        n_out,
        z,
        T.access_ptr(reduced[0, 0, 0], "rw", extent=256),
        T.tvm_access_ptr(T.type_annotation("float32"), logits.data, 0, 1, 2),
        LOGITS,
    )


@T.macro
def shared_gate_1row_128t(x, gate_w, logits, r_splits, reduced):
    """Fast 1-CTA shared_gate dot product (off ROUTER_READY critical path)."""
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    acc = T.alloc_local((4,), "float32")
    T.clear(acc)
    wv = T.alloc_local((8,), "bfloat16")
    xv = T.alloc_local((8,), "bfloat16")
    for p in T.unroll(4):
        k0 = (p * 128 + tx) * 8
        for j in T.vectorized(8):
            wv[j] = gate_w[0, k0 + j]
        for tk in T.unroll(4):
            for j in T.vectorized(8):
                xv[j] = x[tk, k0 + j]
            for j in T.unroll(8):
                acc[tk] = acc[tk] + T.cast(xv[j], "float32") * T.cast(wv[j], "float32")
    for tk in T.unroll(4):
        v = T.alloc_var("float32", init=acc[tk])
        for d in (16, 8, 4, 2, 1):
            v = v + T.shfl_xor(v, d)
        if lane == 0:
            reduced[warp, 0, tk] = v
    T.sync_threads()
    if tx < TOKENS:
        gsum = (reduced[0, 0, tx] + reduced[1, 0, tx]) + (reduced[2, 0, tx] + reduced[3, 0, tx])
        T.call_extern(
            "void",
            "tl::stg_f32_cg",
            T.tvm_access_ptr(T.type_annotation("float32"), logits.data, tx * (EXPERTS + 16) + EXPERTS, 1, 2),
            gsum,
        )
        for z in T.unroll(1, r_splits):
            T.call_extern(
                "void",
                "tl::stg_f32_cg",
                T.tvm_access_ptr(T.type_annotation("float32"), logits.data, (z * TOKENS + tx) * (EXPERTS + 16) + EXPERTS, 1, 2),
                T.float32(0),
            )
    T.sync_threads()


@T.macro
def fetch_shared_bf(w, n0, n1, kb, stage, kdim, sm):
    tx = T.get_thread_binding()
    for it in T.unroll(8):
        idx = it * 128 + tx
        r, u = idx // 32, idx % 32
        row = T.if_then_else(r < 16, n0 * 16 + r, n1 * 16 + r - 16)
        dst = stage * 8192 + (r * 32 + (u ^ ((r // 2) % 8))) * 8
        off = row * kdim + kb * 256 + u * 8
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm.data, dst * 2, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), w.data, off * 2, 16, 1),
            16,
        )
    T.ptx_commit_group()


@T.macro
def shared_bf_projection(xv, w, n0, n1, kdim, sm, out0, out1, use_cg=False, rows=TOKENS, base=0):
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    a = T.alloc_local((8,), "bfloat16")
    b = T.alloc_local((2, 8), "bfloat16")
    r0 = T.min(rows - 1, lane // 4 * 2)
    r1 = T.min(rows - 1, lane // 4 * 2 + 1)
    fetch_shared_bf(w, n0, n1, 0, 0, kdim, sm)
    for chunk in T.serial(kdim // 256):
        stage = chunk % 2
        if chunk + 1 < kdim // 256:
            fetch_shared_bf(w, n0, n1, chunk + 1, 1 - stage, kdim, sm)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        for kk in T.unroll(4):
            col = warp * 64 + kk * 16 + lane % 4 * 4
            start = chunk * 256 + col
            if use_cg:
                T.call_extern(
                    "void",
                    "tl::ldg_bf16_frag_cg",
                    T.tvm_access_ptr(T.type_annotation("bfloat16"), xv.data, base + r0 * kdim + start, 4, 1),
                    T.tvm_access_ptr(T.type_annotation("bfloat16"), xv.data, base + r1 * kdim + start, 4, 1),
                    T.access_ptr(a[0], "w", extent=8),
                )
            else:
                for c in T.vectorized(2):
                    a[c] = xv[r0, (start + c) // 8, (start + c) % 8]
                for c in T.vectorized(2):
                    a[2 + c] = xv[r1, (start + c) // 8, (start + c) % 8]
                for c in T.vectorized(2):
                    a[4 + c] = xv[r0, (start + 2 + c) // 8, (start + 2 + c) % 8]
                for c in T.vectorized(2):
                    a[6 + c] = xv[r1, (start + 2 + c) // 8, (start + 2 + c) % 8]
            for bank in T.unroll(2):
                for half in T.unroll(2):
                    r = bank * 16 + lane // 8 * 4 + lane // 4 % 2 + half * 2
                    off = stage * 8192 + (r * 32 + (col // 8 ^ ((r // 2) % 8))) * 8 + col % 8
                    for j in T.vectorized(4):
                        b[bank, half * 4 + j] = sm[off + j]
            T.ptx_mma("float32", "m16n16k16", "row", "col", "bf16", "bf16", "fp32", a.data, 0, b.data, 0, out0.data, 0, T.bool(False))
            T.ptx_mma("float32", "m16n16k16", "row", "col", "bf16", "bf16", "fp32", a.data, 0, b.data, 8, out1.data, 0, T.bool(False))
        T.sync_threads()


@T.macro
def shared_gate_up_act_fused_tile(x_v, shared_gu, shared_act, n_blk, sm_x4_v, sm_x4, red_gu):
    """Fused 64-CTA SMEM-cached BF16 shared gate+up+SwiGLU (zero split-K barrier, zero shared_gu_part)."""
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    acc_g = T.alloc_local((8,), "float32")
    T.clear(acc_g)
    acc_u = T.alloc_local((8,), "float32")
    T.clear(acc_u)
    sm_w = T.view(sm_x4, (20480,), "bfloat16")
    if SMALL_BF16 & 1:
        T.call_extern(
            "void",
            "tl::small_bf16_projection<4096,4>",
            T.tvm_access_ptr(T.type_annotation("bfloat16"), x_v.data, 0, 4 * 4096, 1),
            T.tvm_access_ptr(T.type_annotation("bfloat16"), shared_gu.data, 0, 1, 1),
            n_blk,
            SHARED_UP_NTILES + n_blk,
            T.access_ptr(sm_w[0], "rw", extent=20480),
            T.access_ptr(red_gu[0, 0, 0, 0], "w", extent=2048),
        )
    else:
        shared_bf_projection(x_v, shared_gu, n_blk, SHARED_UP_NTILES + n_blk, H, sm_w, acc_g, acc_u)
        for j in T.unroll(8):
            red_gu[warp, 0, j, lane] = acc_g[j]
            red_gu[warp, 1, j, lane] = acc_u[j]
    T.sync_threads()
    if warp == 0:
        for j in T.unroll(8):
            row = lane // 4 * 2 + j // 2 % 2
            col = lane % 4 * 4 + j % 2 + j // 4 * 2
            if row < TOKENS:
                g = (red_gu[0, 0, j, lane] + red_gu[2, 0, j, lane]) + (red_gu[1, 0, j, lane] + red_gu[3, 0, j, lane])
                u = (red_gu[0, 1, j, lane] + red_gu[2, 1, j, lane]) + (red_gu[1, 1, j, lane] + red_gu[3, 1, j, lane])
                silu = g * T.call_extern("float32", "__ppumath_native_sgmd_f32", g)
                T.call_extern(
                    "void",
                    "tl::stg16_cg",
                    T.tvm_access_ptr(T.type_annotation("bfloat16"), shared_act.data, row * I + n_blk * 16 + col, 1, 2),
                    T.cast(silu * u, "bfloat16"),
                )
    T.sync_threads()


@T.macro
def shared_down_tile(act_v, shared_dn, shared_result, job, sm_x_v, sm_x, red_gu, sm_big):
    """1-wave SMEM-cached shared_down: 128 jobs x 32 cols (2x16 tiles, tsm.ld.b32)."""
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    n0 = job * 2
    n1 = n0 + 1
    acc0 = T.alloc_local((8,), "float32")
    T.clear(acc0)
    acc1 = T.alloc_local((8,), "float32")
    T.clear(acc1)
    sm_w = T.view(sm_big, (20480,), "bfloat16")
    if SMALL_BF16 & 2:
        T.call_extern(
            "void",
            "tl::small_bf16_projection<1024,4>",
            T.tvm_access_ptr(T.type_annotation("bfloat16"), act_v.data, 0, 4 * 1024, 1),
            T.tvm_access_ptr(T.type_annotation("bfloat16"), shared_dn.data, 0, 1, 1),
            n0,
            n1,
            T.access_ptr(sm_w[0], "rw", extent=20480),
            T.access_ptr(red_gu[0, 0, 0, 0], "w", extent=2048),
        )
    else:
        shared_bf_projection(act_v, shared_dn, n0, n1, I, sm_w, acc0, acc1, True)
        for j in T.unroll(8):
            red_gu[warp, 0, j, lane] = acc0[j]
            red_gu[warp, 1, j, lane] = acc1[j]
    T.sync_threads()
    if warp == 0:
        for j in T.unroll(8):
            row = lane // 4 * 2 + j // 2 % 2
            col = lane % 4 * 4 + j % 2 + j // 4 * 2
            if row < TOKENS:
                T.call_extern(
                    "void",
                    "tl::stg_f32_cg",
                    T.tvm_access_ptr(T.type_annotation("float32"), shared_result.data, row * H + n0 * 16 + col, 1, 2),
                    (red_gu[0, 0, j, lane] + red_gu[2, 0, j, lane]) + (red_gu[1, 0, j, lane] + red_gu[3, 0, j, lane]),
                )
                T.call_extern(
                    "void",
                    "tl::stg_f32_cg",
                    T.tvm_access_ptr(T.type_annotation("float32"), shared_result.data, row * H + n1 * 16 + col, 1, 2),
                    (red_gu[0, 1, j, lane] + red_gu[2, 1, j, lane]) + (red_gu[1, 1, j, lane] + red_gu[3, 1, j, lane]),
                )
    T.sync_threads()


@T.macro
def batch_down(act_v, shared_dn, shared_result, job, sm_x_v, sm_x, red_gu, sm_big, peers, rank, slot_base):
    """1-wave SMEM-cached shared_down: 128 jobs x 32 cols (2x16 tiles, tsm.ld.b32)."""
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    n0 = job * 2
    n1 = n0 + 1
    acc0 = T.alloc_local((8,), "float32")
    T.clear(acc0)
    acc1 = T.alloc_local((8,), "float32")
    T.clear(acc1)
    sm_w = T.view(sm_big, (20480,), "bfloat16")
    if SMALL_BF16 & 2:
        T.call_extern(
            "void",
            "tl::small_bf16_projection<1024,8>",
            T.tvm_access_ptr(T.type_annotation("bfloat16"), act_v.data, (slot_base + OFF_BATCH_ACT) * 2, 8 * 1024, 1),
            T.tvm_access_ptr(T.type_annotation("bfloat16"), shared_dn.data, 0, 1, 1),
            n0,
            n1,
            T.access_ptr(sm_w[0], "rw", extent=20480),
            T.access_ptr(red_gu[0, 0, 0, 0], "w", extent=2048),
        )
    else:
        shared_bf_projection(act_v, shared_dn, n0, n1, I, sm_w, acc0, acc1, True, TOKENS * 2, (slot_base + OFF_BATCH_ACT) * 2)
        for j in T.unroll(8):
            red_gu[warp, 0, j, lane] = acc0[j]
            red_gu[warp, 1, j, lane] = acc1[j]
    T.sync_threads()
    if warp == 0:
        for j in T.unroll(8):
            row = lane // 4 * 2 + j // 2 % 2
            col = lane % 4 * 4 + j % 2 + j // 4 * 2
            if row < TOKENS * 2:
                target = T.make_tensor(peers[rank ^ (row // TOKENS)], (WORDS,), "float32")
                T.call_extern(
                    "void",
                    "tl::stg_f32_cg",
                    T.tvm_access_ptr(
                        T.type_annotation("float32"), target.data, slot_base + OFF_BATCH_OUT + (row % TOKENS) * H + n0 * 16 + col, 1, 2
                    ),
                    (red_gu[0, 0, j, lane] + red_gu[2, 0, j, lane]) + (red_gu[1, 0, j, lane] + red_gu[3, 0, j, lane]),
                )
                T.call_extern(
                    "void",
                    "tl::stg_f32_cg",
                    T.tvm_access_ptr(
                        T.type_annotation("float32"), target.data, slot_base + OFF_BATCH_OUT + (row % TOKENS) * H + n1 * 16 + col, 1, 2
                    ),
                    (red_gu[0, 1, j, lane] + red_gu[2, 1, j, lane]) + (red_gu[1, 1, j, lane] + red_gu[3, 1, j, lane]),
                )
    T.sync_threads()


ROUTER_REDUX = 2


@T.macro
def topk_1tok_128t(logits, ids, weights, token, sm_cand):
    """4-warp parallel vectorized Top-10 over 512 logits -> 40-candidate 1-warp merge."""
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    acc_log = T.alloc_local((4,), "float32")
    T.clear(acc_log)
    for z in T.unroll(MEGA_ROUTER_SPLITS):
        v = T.alloc_local((4,), "float32")
        T.call_extern(
            "void",
            "tl::ldg_f32x4_cg",
            T.tvm_access_ptr(T.type_annotation("float32"), logits.data, (z * TOKENS + token) * (EXPERTS + 16) + tx * 4, 4, 1),
            T.access_ptr(v[0], "w", extent=4),
        )
        for j in T.unroll(4):
            acc_log[j] += v[j]

    keys = T.alloc_local((4,), "int32")
    for j in T.unroll(4):
        e = tx * 4 + j
        bf = T.cast(acc_log[j], "bfloat16")
        u16 = (T.reinterpret("int32", T.cast(bf, "float32")) >> 16) & 0xFFFF
        u16 = T.if_then_else(u16 == 0x8000, 0, u16)
        ordered = T.if_then_else((u16 & 0x8000) != 0, u16 ^ 0xFFFF, u16 ^ 0x8000)
        keys[j] = ((ordered - 32768) << 16) | (EXPERTS - 1 - e)

    for k in range(TOP):
        best = T.alloc_var("int32", init=T.max(T.max(keys[0], keys[1]), T.max(keys[2], keys[3])))
        if ROUTER_REDUX:
            best = T.warp_reduce_max(best)
        else:
            for s in (16, 8, 4, 2, 1):
                best = T.max(best, T.shfl_xor(best, s))
        if lane == 0:
            sm_cand[warp * TOP + k] = best
        for j in T.unroll(4):
            if keys[j] == best:
                keys[j] = -2147483648
    T.sync_threads()

    if warp == 0:
        c0 = T.alloc_var("int32", init=sm_cand[lane])
        c1 = T.alloc_var(
            "int32",
            init=T.if_then_else(lane < 8, sm_cand[32 + lane], -2147483648),
        )
        my_sel = T.alloc_var("float32", init=0)
        my_id = T.alloc_var("int32", init=0)
        g_peak = T.alloc_var("float32", init=0)
        for k in range(TOP):
            best = T.alloc_var("int32", init=T.max(c0, c1))
            if ROUTER_REDUX:
                best = T.warp_reduce_max(best)
            else:
                for s in (16, 8, 4, 2, 1):
                    best = T.max(best, T.shfl_xor(best, s))
            if lane == k:
                ord_hi = ((best >> 16) + 32768) & 0xFFFF
                bf_b = T.if_then_else((ord_hi & 0x8000) != 0, ord_hi ^ 0x8000, ord_hi ^ 0xFFFF)
                my_sel = T.reinterpret("float32", bf_b << 16)
                if ROUTER_REDUX == 2:
                    my_id = EXPERTS - 1 - (best & 0xFFFF)
                else:
                    T.call_extern(
                        "void",
                        "tl::stg_i64_cg",
                        T.tvm_access_ptr(T.type_annotation("int64"), ids.data, token * TOP + k, 1, 2),
                        T.cast(EXPERTS - 1 - (best & 0xFFFF), "int64"),
                    )
            if k == 0:
                ord_hi0 = ((best >> 16) + 32768) & 0xFFFF
                bf_b0 = T.if_then_else((ord_hi0 & 0x8000) != 0, ord_hi0 ^ 0x8000, ord_hi0 ^ 0xFFFF)
                g_peak = T.reinterpret("float32", bf_b0 << 16)
            if c0 == best:
                c0 = -2147483648
            if c1 == best:
                c1 = -2147483648
        val = T.if_then_else(
            lane < TOP,
            T.call_extern("float32", "__expf", my_sel - g_peak),
            T.float32(0),
        )
        total_w = T.alloc_var("float32", init=val)
        for s in (8, 4, 2, 1):
            total_w += T.shfl_down(total_w, s)
        norm = T.shfl_sync(total_w, 0)
        if lane < TOP:
            if ROUTER_REDUX == 2:
                T.call_extern(
                    "void",
                    "tl::stg_i64_cg",
                    T.tvm_access_ptr(T.type_annotation("int64"), ids.data, token * TOP + lane, 1, 2),
                    T.cast(my_id, "int64"),
                )
            T.call_extern(
                "void",
                "tl::stg_f32_cg",
                T.tvm_access_ptr(T.type_annotation("float32"), weights.data, token * TOP + lane, 1, 2),
                val * T.call_extern("float32", "__frcp_rn", norm),
            )
    T.sync_threads()


@T.macro
def _run_fc2_job(
    dp_v,
    ds_v,
    dn,
    ds,
    db,
    local_bf16,
    slot_base,
    desc,
    state,
    st,
    j_job,
    threads,
    sm_down,
    sm_dp4,
    sm_ds4,
    sm_rrow_q,
    sm_nrows_q,
):
    """Wait on FC1 gate completion and execute one FC2 stripe job."""
    tile_f2 = j_job // DOWN_PARTS
    stripe_f2 = j_job % DOWN_PARTS
    qbase_f2 = desc[tile_f2, TILE_QUAD_BASE]
    down_tile_local(
        dp_v,
        ds_v,
        dn,
        ds,
        db,
        local_bf16,
        slot_base,
        desc,
        tile_f2,
        stripe_f2,
        qbase_f2,
        threads,
        sm_down,
        sm_dp4,
        sm_ds4,
        sm_rrow_q,
        sm_nrows_q,
        state,
        st + GATED,
        True,
    )


@lru_cache(None)
def compile_megamoe_persistent():
    """Compile the single-kernel persistent EP16 MegaMoE."""
    threads, blocks = EXPERT_THREADS, PERSISTENT_BLOCKS
    canonical_pack = PACK_PARTS == 8 and blocks - 4 * PACK_PARTS >= R + TOKENS + SHARED_UP_NTILES
    blks_per_tok = 2
    combine_blocks = TOKENS * blks_per_tok
    r_splits = MEGA_ROUTER_SPLITS
    k_per_split = H // r_splits
    router_n_tiles = EXPERTS // 16  # 32 (gate_w runs on 1 dedicated CTA!)
    router_jobs = router_n_tiles * r_splits  # 64 when r_splits=2

    @T.prim_func
    def atrex_ppu_ep16_megamoe_persistent(
        x: T.Tensor((TOKENS, H), "bfloat16"),
        gate_w: T.Tensor((1, H), "bfloat16"),
        router_w: T.Tensor((EXPERTS, H), "bfloat16"),
        shared_gu: T.Tensor((2 * I, H), "bfloat16"),
        shared_dn: T.Tensor((H, I), "bfloat16"),
        gu_raw: T.Tensor((E, 2 * I, H // 2), "uint8"),
        gs: T.Tensor((E, 2 * I, H // 64), "uint16"),
        dn_raw: T.Tensor((E, H, I // 2), "uint8"),
        ds: T.Tensor((E, H, I // 64), "uint16"),
        gb: T.Tensor((E, 2 * I), "float32"),
        db: T.Tensor((E, H), "float32"),
        logits: T.Tensor((r_splits, TOKENS, LOGITS), "float32"),
        ids: T.Tensor((TOKENS, TOP), "int64"),
        weights: T.Tensor((TOKENS, TOP), "float32"),
        shared_gu_part: T.Tensor((SHARED_UP_SPLITS, TOKENS, 2 * I), "float32"),
        shared_act: T.Tensor((TOKENS, I), "bfloat16"),
        shared_result: T.Tensor((TOKENS, H), "float32"),
        routed_out: T.Tensor((TOKENS, H), "float32"),
        layer_out: T.Tensor((TOKENS, H), "bfloat16"),
        peers: T.Tensor((R,), T.ptr),
        epochs: T.Tensor((blocks * 32,), "int32"),
        state: T.Tensor((STATE_TOTAL_WORDS,), "int32"),
        desc: T.Tensor((MAX_TILES + (R * TOP * TOKENS + DESC_STRIDE - 1) // DESC_STRIDE, DESC_STRIDE), "int32"),
        ap: T.Tensor(((MAX_TILES + 4) * 64 * 128 + PERSISTENT_BLOCKS * 2048,), "uint32"),
        asp: T.Tensor(((MAX_TILES + 4) * 64 * 32,), "uint32"),
        dp: T.Tensor((MAX_TILES * 16 * 128,), "uint32"),
        dscale: T.Tensor((MAX_TILES * 16 * 32,), "uint32"),
        clocks: T.Tensor((11,), "uint64"),
        rank: T.int32,
    ):
        with T.Kernel(blocks, threads=threads) as worker:
            T.attr(None, "tl.min_blocks_per_sm", MIN_BLOCKS_PER_SM)
            tx = T.get_thread_binding()
            gu = T.view(gu_raw, (E, 2 * I, H // 8), "uint32")
            dn = T.view(dn_raw, (E, H, I // 8), "uint32")
            local = T.make_tensor(peers[rank], (WORDS,), "uint32")
            local_v = T.make_tensor(peers[rank], (WORDS // 4, 4), "uint32")
            local_bf16 = T.make_tensor(peers[rank], (WORDS * 2,), "bfloat16")
            ap_v = T.view(ap, (((MAX_TILES + 4) * 64 * 128 + PERSISTENT_BLOCKS * 2048) // 4, 4), "uint32")
            dp_v = T.view(dp, (MAX_TILES * 16 * 32, 4), "uint32")
            ds_v = T.view(dscale, (MAX_TILES * 16 * 8, 4), "uint32")
            dbytes = T.view(dscale, (MAX_TILES * 16 * 128,), "uint8")
            x_v = T.view(x, (TOKENS, H // 8, 8), "bfloat16")
            act_v = T.view(shared_act, (TOKENS, I // 8, 8), "bfloat16")

            # Unified 40KB sm_pool + 8KB sm_ds4 reused across non-overlapping phases (<= 50896 B -> 4 CTAs/SM).
            fc2_arena = T.alloc_shared((12288,), "uint32")
            sm_pool = T.make_tensor(T.address_of(fc2_arena[0]), (10240,), "uint32")  # 40 KB (3-stage 24KB W + 12KB A for FC2!)
            sm_ds4 = T.alloc_shared((4, 16 * 32), "uint32")  # 8 KB
            sm_raw = sm_pool
            sm_down = T.view(sm_pool, (80, threads * 2), "bfloat16")
            sm_x = T.view(sm_pool, (20, I), "bfloat16")
            sm_x_v = T.view(sm_pool, (20, I // 8, 8), "bfloat16")
            sm_red_gu = T.view(sm_ds4, (4, 2, 8, 32), "float32")
            sm_red_rt = T.view(sm_ds4, (8, 8, 32), "float32")
            sm_keys = T.view(sm_ds4, (2048,), "int32")
            sm_meta = T.view(sm_pool, (80, MAX_TILES), "int32")
            sm_dp4 = sm_pool
            sm_masks = T.view(sm_pool, (2560, 4), "uint32")
            sm_pq = T.view(sm_pool, (80, 128), "uint32")
            sm_ps = T.view(sm_ds4, (64, 32), "uint32")
            sm_ids_tbl = T.view(sm_ds4, (64, 32), "uint32")
            _sm_x2 = T.view(sm_pool, (10, H // 2), "bfloat16")
            _sm_x2_v = T.view(sm_pool, (10, H // 16, 8), "bfloat16")
            sm_x4 = T.view(sm_pool, (5, H), "bfloat16")
            sm_x4_v = T.view(sm_pool, (5, H // 8, 8), "bfloat16")
            sm_mlo = T.alloc_shared((MAX_TILES,), "uint32")
            sm_mhi = T.alloc_shared((MAX_TILES,), "uint32")
            sm_bcast_w = T.alloc_shared((32, 4), "uint32")
            sm_bcast_e = T.alloc_shared((32,), "uint32")
            sm_bcast_p = T.alloc_shared((2, 4), "uint32")
            _sm_peer_m = T.alloc_shared((E,), "uint32")

            # Tiny persistent control SMEM (< 640 bytes).
            ep_s = T.alloc_shared((1,), "int32")
            done_s = T.alloc_shared((1,), "int32")
            nxt_s = T.alloc_shared((1,), "int32")
            count = T.alloc_shared((1,), "int32")
            sm_tok = T.alloc_shared((16,), "int32")
            sm_fc1_wt = sm_pool
            sm_fc1_ws = T.view(sm_ds4, (4096,), "uint16")
            sm_nrows_q = T.alloc_shared((4,), "int32")
            sm_rrow_q = T.alloc_shared((4, 16), "int32")
            sm_ids = T.alloc_shared((TOP,), "int64")
            _sm_w = T.alloc_shared((TOP,), "float32")
            sm_gate = T.alloc_shared((1,), "float32")

            # ZERO global atomic at t=0: per-block 128B-padded monotonic epoch counter!
            if tx == 0:
                ep_new = epochs[worker * 32] + 1
                epochs[worker * 32] = ep_new
                ep_s[0] = ep_new
                if worker == 0:
                    clocks[0] = clock64()
            T.sync_threads()
            epoch = ep_s[0]
            slot = epoch & 1
            slot_base = HEADER + slot * SLOT_STRIDE
            slot_v = slot_base // 4
            st = slot * STATE_WORDS
            nxt = (slot ^ 1) * STATE_WORDS

            # -----------------------------------------------------------------
            # Quantization, routing and shared-expert preparation.
            # -----------------------------------------------------------------
            if worker < R:
                # Zero-barrier direct SMEM quant + immediate 16-peer async payload push,
                # fenced IMMEDIATELY so 140 KB payload drains behind TOPK_READY!
                broadcast_payload_slot16(x, peers, slot, rank, threads, worker, sm_bcast_w, sm_bcast_e, sm_bcast_p)
                sys_fence()
                T.sync_threads()

                # All source stripes have fenced their payload before the last RMW.
                if tx == 0:
                    T.atomic_add(state[st + QUANT_DONE], 1, memory_order="acq_rel")
                    if worker == 0:
                        clocks[1] = clock64()
                    while T.atomic_load(state[st + TOPK_READY], memory_order="acquire") != epoch:
                        T.evaluate(0)
                    if worker == 0:
                        clocks[2] = clock64()
                if tx < E:
                    sm_masks[tx // 4, tx % 4] = T.uint32(0)
                T.sync_threads()
                dst = worker ^ 8
                if tx < TOKENS * TOP:
                    token, route_slot = tx // TOP, tx % TOP
                    route = T.call_extern(
                        "int64",
                        "tl::ldg_i64_cg",
                        T.tvm_access_ptr(T.type_annotation("int64"), ids.data, tx, 1, 1),
                    )
                    expert = T.cast(route, "int32")
                    if expert // E == dst:
                        first_slot = route_slot - T.cast(route >> 32, "int32")
                        entry = (T.uint32(1) << token) | (T.cast(first_slot, "uint32") << (TOKENS + SLOT_BITS * token))
                        T.atomic_or(sm_masks[(expert % E) // 4, expert % 4], entry)
                T.sync_threads()
                if tx < E // 4:
                    dest = T.make_tensor(peers[dst], (WORDS // 4, 4), "uint32")
                    index = slot_v + OFF_IDS // 4 + rank * (E // 4) + tx
                    for j in T.vectorized(4):
                        dest[index, j] = sm_masks[tx, j]
                if tx < (TOKENS * TOP) // 4:
                    wf = T.alloc_local((4,), "float32")
                    T.call_extern(
                        "void",
                        "tl::ldg_f32x4_cg",
                        T.tvm_access_ptr(T.type_annotation("float32"), weights.data, tx * 4, 4, 1),
                        T.access_ptr(wf[0], "w", extent=4),
                    )
                    w_dst_r = worker ^ 8
                    w_dest = T.make_tensor(peers[w_dst_r], (WORDS,), "uint32")
                    T.call_extern(
                        "void",
                        "tl::stg_f32x4_cg",
                        T.tvm_access_ptr(
                            T.type_annotation("uint32"),
                            w_dest.data,
                            slot_base + OFF_WEIGHTS + rank * (TOKENS * TOP) + tx * 4,
                            4,
                            2,
                        ),
                        T.access_ptr(wf[0], "r", extent=4),
                    )
                sys_fence()
                T.sync_threads()
                if tx == 0:
                    while T.atomic_load(state[st + QUANT_DONE], memory_order="acquire") != R:
                        T.evaluate(0)
                    signal = T.make_tensor(peers[dst], (WORDS,), "uint32")
                    T.atomic_store(signal[rank], T.cast(epoch, "uint32"), memory_order="release", scope="system")
                    if worker == 0:
                        clocks[3] = clock64()
                if worker == 0:
                    if tx < 32:
                        done_wait = T.alloc_var("int32", init=0)
                        while done_wait == 0:
                            ready = T.alloc_var("bool", init=False)
                            if tx < R:
                                ready = T.atomic_load(local[tx], memory_order="acquire", scope="system") == T.cast(epoch, "uint32")
                            if T.cast(T.ballot_sync(ready), "int32") == ALL_RANKS_MASK:
                                done_wait = 1
                    T.sync_threads()
                    if tx == 0:
                        count[0] = 0
                        T.atomic_store(state[st + ROUTES_ARRIVED], epoch, memory_order="release")
                else:
                    if tx == 0:
                        while T.atomic_load(state[st + ROUTES_ARRIVED], memory_order="acquire") != epoch:
                            T.evaluate(0)
                T.sync_threads()
                if worker == 0 and tx == 0:
                    clocks[4] = clock64()

                # All 16 CTAs (64 warps) build tile descriptors in parallel!
                make_all_tiles_16(
                    local_v,
                    slot_base,
                    desc,
                    count,
                    sm_mlo,
                    sm_mhi,
                    sm_ids_tbl,
                    sm_meta,
                    worker,
                    canonical_pack,
                    state,
                    st + CANONICAL_READY,
                    st + ACTIVE_EXPERTS,
                )
                if worker == 0 and tx == 0:
                    state[st + RESIDENT] = blocks
                    state[st + NUM_TILES] = count[0]
                    state[RESIDENT] = blocks
                    state[NUM_TILES] = count[0]
                T.sync_threads()
                if MASKED_ROWS == 2 and canonical_pack and DOWN_PARTS == 8 and sm_meta[5, 0] != 0:
                    if worker == 0:
                        gpu_fence()
                        T.sync_threads()
                        if tx == 0:
                            T.atomic_store(state[st + WAVE_EPOCH], epoch, memory_order="release")
                else:
                    if tx == 0:
                        prev_d = T.atomic_add(state[st + DESC_DONE], 1, memory_order="release", return_prev=True)
                        if prev_d + 1 == R:
                            T.atomic_store(state[st + WAVE_EPOCH], epoch, memory_order="relaxed")
                if tx == 0:
                    while T.atomic_load(state[st + WAVE_EPOCH], memory_order="relaxed") != epoch:
                        T.evaluate(0)
                    T.atomic_load(state[st + WAVE_EPOCH], memory_order="acquire")
                T.sync_threads()
                if worker == 0 and tx == 0:
                    clocks[5] = clock64()
            else:
                if worker == R + router_jobs:
                    shared_gate_1row_128t(x, gate_w, logits, r_splits, sm_red_rt)
                    gpu_fence()
                if worker < R + router_jobs:
                    rj = worker - R
                    z_r = rj // router_n_tiles
                    n_r = rj % router_n_tiles
                    router_tile_mma(
                        x,
                        router_w,
                        logits,
                        n_r,
                        z_r,
                        k_per_split,
                        sm_red_rt,
                        sm_dp4,
                    )
                    gpu_fence()
                    T.sync_threads()
                    if tx == 0:
                        prev_r = T.atomic_add(state[st + ROUTER_DONE], 1, memory_order="relaxed", return_prev=True)
                        if prev_r + 1 == router_jobs:
                            T.atomic_store(state[st + ROUTER_READY], epoch, memory_order="relaxed")

                    if rj < TOKENS:
                        if tx == 0:
                            while T.atomic_load(state[st + ROUTER_READY], memory_order="relaxed") != epoch:
                                T.evaluate(0)
                            T.evaluate(0)
                        T.sync_threads()

                        topk_1tok_128t(logits, ids, weights, rj, sm_keys)
                        gpu_fence()
                        T.sync_threads()
                        if tx == 0:
                            prev_tk = T.atomic_add(state[st + TOPK_DONE], 1, memory_order="acq_rel", return_prev=True)
                            if prev_tk + 1 == TOKENS:
                                T.atomic_store(state[st + TOPK_READY], epoch, memory_order="release")

                if worker == R + TOKENS + SHARED_UP_NTILES:
                    buddy = T.make_tensor(peers[rank ^ 1], (WORDS,), "uint32")
                    if tx == 0:
                        while T.atomic_load(state[st + TOPK_READY], memory_order="acquire") != epoch:
                            T.evaluate(0)
                        topid = T.call_extern("int64", "tl::ldg_i64_cg", T.tvm_access_ptr(T.type_annotation("int64"), ids.data, 0, 1, 1))
                        hint = T.cast(topid, "int32") // E
                        my_vote = T.cast(epoch, "uint32") * T.uint32(32) + T.cast(hint, "uint32")
                        T.atomic_store(buddy[slot_base + OFF_BATCH_HDR], my_vote, memory_order="release", scope="system")
                        peer_vote = T.alloc_var("uint32", init=T.uint32(0))
                        while peer_vote // T.uint32(32) != T.cast(epoch, "uint32"):
                            peer_vote = T.atomic_load(local[slot_base + OFF_BATCH_HDR], memory_order="acquire", scope="system")
                        matching = T.cast(peer_vote % T.uint32(32), "int32") == hint
                        done_s[0] = T.if_then_else(matching and hint == rank, 1, T.if_then_else(matching and hint == (rank ^ 1), 2, 0))
                    T.sync_threads()
                    batch_role = done_s[0]
                    if batch_role != 0:
                        if tx == 0:
                            while T.atomic_load(state[st + SACT_DONE], memory_order="acquire") != SHARED_ACT_JOBS:
                                T.evaluate(0)
                        T.sync_threads()
                        dst_rank = T.if_then_else(batch_role == 1, rank ^ 1, rank)
                        hdr_x = T.make_tensor(peers[dst_rank], (WORDS * 2,), "bfloat16")
                        offset = (slot_base + OFF_BATCH_ACT) * 2 + T.if_then_else(batch_role == 1, TOKENS * I, 0)
                        packet_bits = T.alloc_local((4,), "uint32")
                        for packet in T.unroll(TOKENS * I // (128 * 8)):
                            at = (packet * 128 + tx) * 8
                            T.call_extern(
                                "void",
                                "tl::ldg_f32x4_cg",
                                T.tvm_access_ptr(T.type_annotation("bfloat16"), shared_act.data, at, 8, 1),
                                T.access_ptr(packet_bits[0], "w", extent=4),
                            )
                            T.call_extern(
                                "void",
                                "tl::stg128_cg",
                                T.tvm_access_ptr(T.type_annotation("bfloat16"), hdr_x.data, offset + at, 8, 2),
                                packet_bits[0],
                                packet_bits[1],
                                packet_bits[2],
                                packet_bits[3],
                            )
                        sys_fence()
                        T.sync_threads()
                        if tx == 0:
                            if batch_role == 1:
                                T.atomic_store(
                                    buddy[slot_base + OFF_BATCH_HDR + 2], T.cast(epoch, "uint32"), memory_order="release", scope="system"
                                )
                            else:
                                while T.atomic_load(local[slot_base + OFF_BATCH_HDR + 2], memory_order="acquire", scope="system") != T.cast(
                                    epoch, "uint32"
                                ):
                                    T.evaluate(0)
                    if tx == 0:
                        T.atomic_store(
                            local[slot_base + OFF_BATCH_HDR + 1],
                            T.cast(epoch, "uint32") * T.uint32(4) + T.cast(batch_role, "uint32"),
                            memory_order="release",
                        )
                if worker >= R + TOKENS and worker < R + TOKENS + SHARED_UP_NTILES:
                    shared_gate_up_act_fused_tile(x_v, shared_gu, shared_act, worker - (R + TOKENS), sm_x4_v, sm_x4, sm_red_gu)
                    gpu_fence()
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_add(state[st + SACT_DONE], 1, memory_order="acq_rel")

                if canonical_pack and worker >= blocks - 4 * PACK_PARTS:
                    job = worker - (blocks - 4 * PACK_PARTS)
                    group = job // PACK_PARTS
                    if tx == 0:
                        while T.atomic_load(state[st + CANONICAL_READY], memory_order="relaxed") == 0:
                            T.evaluate(0)
                        need = T.atomic_load(state[st + CANONICAL_READY], memory_order="acquire")
                        count[0] = (need >> group) & 1
                    T.sync_threads()
                    if count[0] != 0:
                        pack_canonical_stripe(local_v, slot_base, ap_v, asp, group, job % PACK_PARTS, threads, sm_pq, sm_ps)
                        gpu_fence()
                        T.sync_threads()
                        if tx == 0:
                            T.atomic_add(state[st + PACKED + MAX_TILES + group], 1, memory_order="relaxed")

                if tx == 0:
                    while T.atomic_load(state[st + WAVE_EPOCH], memory_order="relaxed") != epoch:
                        T.evaluate(0)
                    T.atomic_load(state[st + WAVE_EPOCH], memory_order="acquire")
                T.sync_threads()

            # -----------------------------------------------------------------
            # Phase 2: PACK -> Branchless FC1 -> Balanced FC2
            # -----------------------------------------------------------------
            resident = blocks
            num_tiles = state[st + NUM_TILES]
            total_pack = num_tiles * PACK_PARTS
            total_fc1 = num_tiles * GATE_PARTS
            total_fc2 = num_tiles * DOWN_PARTS
            # The trailing CTAs never run the owner push. On a loaded rank
            # they can use their own shared arena while other CTAs push.
            push_ctas = R * TOKENS * 2
            overlap_shared = num_tiles >= 32 and resident > push_ctas

            j_p = T.alloc_var("int32", init=worker)
            while j_p < total_pack:
                tile_p = j_p // PACK_PARTS
                stripe_p = j_p % PACK_PARTS
                if desc[tile_p, 19] == tile_p:
                    pack_tile(
                        local_v,
                        slot_base,
                        ap_v,
                        asp,
                        desc,
                        tile_p,
                        stripe_p,
                        threads,
                        sm_tok,
                        sm_pq,
                        sm_ps,
                    )
                    gpu_fence()
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_add(state[st + PACKED + tile_p], 1, memory_order="relaxed")
                j_p += resident
            if worker == 0 and tx == 0:
                clocks[6] = clock64()

            last_pack = T.alloc_var("int32", init=-1)
            j_f1 = T.alloc_var("int32", init=(worker + 52) % resident)
            while j_f1 < total_fc1:
                tile_f1 = j_f1 // GATE_PARTS
                stripe_f1 = j_f1 % GATE_PARTS
                qbase_f1 = desc[tile_f1, TILE_QUAD_BASE]
                if tx < T.if_then_else(qbase_f1 >= 0, 4, 1):
                    slot_tile = T.if_then_else(qbase_f1 >= 0, qbase_f1, tile_f1) + tx
                    packed_id = desc[slot_tile, 19]
                    if last_pack != packed_id:
                        while T.atomic_load(state[st + PACKED + packed_id], memory_order="relaxed") != PACK_PARTS:
                            T.evaluate(0)
                        last_pack = packed_id
                T.sync_threads()
                gate_tile_staged(
                    ap, asp, gu, gs, gb, dp, dbytes, desc, tile_f1, stripe_f1, qbase_f1, threads, sm_fc1_wt, sm_fc1_ws, sm_raw, worker
                )
                gpu_fence()
                T.sync_threads()
                if tx == 0:
                    g_dst = T.if_then_else(qbase_f1 >= 0, qbase_f1, tile_f1)
                    T.atomic_add(state[st + GATED + g_dst], 1, memory_order="relaxed")
                j_f1 += resident
            if worker == 0 and tx == 0:
                clocks[7] = clock64()

            j_f2 = T.alloc_var("int32", init=worker)
            while j_f2 < total_fc2:
                _run_fc2_job(
                    dp_v,
                    ds_v,
                    dn,
                    ds,
                    db,
                    local_bf16,
                    slot_base,
                    desc,
                    state,
                    st,
                    j_f2,
                    threads,
                    sm_down,
                    fc2_arena,
                    sm_ds4,
                    sm_rrow_q,
                    sm_nrows_q,
                )
                if total_fc2 > resident:
                    if tx == 0:
                        nxt_s[0] = resident + T.atomic_add(state[st + FC2_NEXT], 1, memory_order="relaxed", return_prev=True)
                    T.sync_threads()
                    j_f2 = nxt_s[0]
                else:
                    j_f2 = total_fc2

            T.sync_threads()
            if worker == 0 and tx == 0:
                clocks[8] = clock64()

            result_bf16_base = (slot_base + OFF_RESULT) * 2
            partial_bf16_base = (slot_base + OFF_PARTIAL) * 2
            if total_fc2 > 0:
                # Local device-only barrier after L2-coherent (.cg) FC2 writes (0 sys_fence!)
                if tx == 0:
                    done_s[0] = T.atomic_add(state[st + FINISHED], 1, memory_order="relaxed", return_prev=True)
                    if done_s[0] + 1 == resident:
                        T.atomic_store(state[st + RETURN_EPOCH], epoch, memory_order="relaxed")
                    elif not overlap_shared:
                        while T.atomic_load(state[st + RETURN_EPOCH], memory_order="relaxed") != epoch:
                            T.evaluate(0)
                T.sync_threads()

                # Phase 2.5: 128-CTA 1-Wave 3-Stage cp.async16 Coalesced Remote-First Owner Reduction + PUSH!
                # workers 0..63  -> ALL 8 REMOTE PEERS (cross-node first!)
                # workers 64..71 -> SELF (rank) first among local
                # workers 72..127 -> other 7 local peers
                # Uses sm_pool[0..3097] (12.4 KB, 0 extra SMEM!)
                if worker < R * TOKENS * 2:
                    p_g = worker // 2
                    p_half = worker % 2
                    p_pidx = p_g // TOKENS
                    p_tok = p_g % TOKENS
                    is_loc = p_pidx // 8
                    p_origin = ((rank & 8) ^ ((1 - is_loc) * 8)) + ((rank + (p_pidx & 7)) & 7)
                    if tx < E:
                        p_route = T.call_extern(
                            "uint32",
                            "tl::ldg32_cg",
                            T.tvm_access_ptr(
                                T.type_annotation("uint32"),
                                local.data,
                                slot_base + OFF_IDS + p_origin * E + tx,
                                1,
                                1,
                            ),
                        )
                        p_hit = T.cast((p_route >> p_tok) & T.uint32(1), "int32")
                        p_ballot = T.call_extern("uint32", "tl::warp_ballot", p_hit)
                        if p_hit != 0:
                            p_pos = T.call_extern(
                                "int32",
                                "__popc",
                                p_ballot & ((T.uint32(1) << tx) - T.uint32(1)),
                            )
                            p_slotk = T.cast(
                                (p_route >> (TOKENS + SLOT_BITS * p_tok)) & T.uint32(0xF),
                                "uint32",
                            )
                            if (
                                MASKED_ROWS == 2
                                and canonical_pack
                                and DOWN_PARTS == 8
                                and (T.atomic_load(state[st + CANONICAL_READY], memory_order="acquire") & 32) != 0
                            ):
                                active_mask = T.cast(state[st + ACTIVE_EXPERTS], "uint32")
                                ordinal = T.call_extern("int32", "__popc", active_mask & ((T.uint32(1) << tx) - T.uint32(1)))
                                sm_pool[3072 + p_pos] = T.cast(ordinal * (R * TOKENS) + p_origin * TOKENS + p_tok, "uint32")
                            else:
                                logical = (p_origin * TOP + T.cast(p_slotk, "int32")) * TOKENS + p_tok
                                sm_pool[3072 + p_pos] = T.cast(desc[MAX_TILES + logical // DESC_STRIDE, logical % DESC_STRIDE], "uint32")
                            sm_pool[3088 + p_pos] = T.call_extern(
                                "uint32",
                                "tl::ldg32_cg",
                                T.tvm_access_ptr(
                                    T.type_annotation("uint32"),
                                    local.data,
                                    slot_base + OFF_WEIGHTS + (p_origin * TOKENS + p_tok) * TOP + T.cast(p_slotk, "int32"),
                                    1,
                                    1,
                                ),
                            )
                        if tx == 0:
                            done_s[0] = T.call_extern("int32", "__popc", p_ballot)
                    T.sync_threads()
                    p_cnt = done_s[0]
                    if p_cnt > 0:
                        if overlap_shared:
                            if tx == 0:
                                while T.atomic_load(state[st + RETURN_EPOCH], memory_order="relaxed") != epoch:
                                    T.evaluate(0)
                            T.sync_threads()
                        p_acc = T.alloc_local((16,), "float32")
                        T.clear(p_acc)
                        p_col0 = p_half * (H // 2) + tx * 8
                        # Stage 0 prefetch (k=0)
                        p_rrow0 = T.cast(sm_pool[3072], "int32")
                        p_src0 = result_bf16_base + p_rrow0 * H + p_col0
                        T.call_extern(
                            "void",
                            "tl::p25_cp16_cg",
                            T.tvm_access_ptr(T.type_annotation("uint32"), sm_pool.data, tx * 4, 4, 2),
                            T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, p_src0, 8, 1),
                        )
                        T.call_extern(
                            "void",
                            "tl::p25_cp16_cg",
                            T.tvm_access_ptr(T.type_annotation("uint32"), sm_pool.data, 512 + tx * 4, 4, 2),
                            T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, p_src0 + 1024, 8, 1),
                        )
                        T.call_extern("void", "tl::p25_cp_commit")
                        if p_cnt > 1:
                            p_rrow1 = T.cast(sm_pool[3073], "int32")
                            p_src1 = result_bf16_base + p_rrow1 * H + p_col0
                            T.call_extern(
                                "void",
                                "tl::p25_cp16_cg",
                                T.tvm_access_ptr(T.type_annotation("uint32"), sm_pool.data, 1024 + tx * 4, 4, 2),
                                T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, p_src1, 8, 1),
                            )
                            T.call_extern(
                                "void",
                                "tl::p25_cp16_cg",
                                T.tvm_access_ptr(T.type_annotation("uint32"), sm_pool.data, 1536 + tx * 4, 4, 2),
                                T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, p_src1 + 1024, 8, 1),
                            )
                            T.call_extern("void", "tl::p25_cp_commit")
                        st_i = T.alloc_var("int32", init=0)
                        for idx in T.serial(p_cnt):
                            if idx + 2 < p_cnt:
                                T.call_extern("void", "tl::p25_cp_wait1")
                            else:
                                T.call_extern("void", "tl::p25_cp_wait0")
                            T.sync_threads()
                            if idx + 2 < p_cnt:
                                nxt_st = T.if_then_else(st_i == 0, 2, st_i - 1)
                                p_rrown = T.cast(sm_pool[3072 + idx + 2], "int32")
                                p_srcn = result_bf16_base + p_rrown * H + p_col0
                                T.call_extern(
                                    "void",
                                    "tl::p25_cp16_cg",
                                    T.tvm_access_ptr(T.type_annotation("uint32"), sm_pool.data, nxt_st * 1024 + tx * 4, 4, 2),
                                    T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, p_srcn, 8, 1),
                                )
                                T.call_extern(
                                    "void",
                                    "tl::p25_cp16_cg",
                                    T.tvm_access_ptr(T.type_annotation("uint32"), sm_pool.data, nxt_st * 1024 + 512 + tx * 4, 4, 2),
                                    T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, p_srcn + 1024, 8, 1),
                                )
                                T.call_extern("void", "tl::p25_cp_commit")
                            p_wt = T.reinterpret("float32", sm_pool[3088 + idx])
                            T.call_extern(
                                "void",
                                "tl::fma_bf16x8_smem",
                                T.access_ptr(p_acc[0], "rw", extent=8),
                                T.tvm_access_ptr(T.type_annotation("uint32"), sm_pool.data, st_i * 1024 + tx * 4, 4, 1),
                                p_wt,
                            )
                            T.call_extern(
                                "void",
                                "tl::fma_bf16x8_smem",
                                T.access_ptr(p_acc[8], "rw", extent=8),
                                T.tvm_access_ptr(T.type_annotation("uint32"), sm_pool.data, st_i * 1024 + 512 + tx * 4, 4, 1),
                                p_wt,
                            )
                            st_i = T.if_then_else(st_i == 2, 0, st_i + 1)
                        dst_p_bf16 = T.make_tensor(peers[p_origin], (WORDS * 2,), "bfloat16")
                        p_dst = partial_bf16_base + (rank * TOKENS + p_tok) * H + p_col0
                        T.call_extern(
                            "void",
                            "tl::stg_f32x8_as_bf16_cg",
                            T.tvm_access_ptr(T.type_annotation("bfloat16"), dst_p_bf16.data, p_dst, 8, 2),
                            T.access_ptr(p_acc[0], "r", extent=8),
                        )
                        T.call_extern(
                            "void",
                            "tl::stg_f32x8_as_bf16_cg",
                            T.tvm_access_ptr(T.type_annotation("bfloat16"), dst_p_bf16.data, p_dst + 1024, 8, 2),
                            T.access_ptr(p_acc[8], "r", extent=8),
                        )
                        if p_origin != rank:
                            sys_fence()
                        else:
                            gpu_fence()
                        T.sync_threads()
                        if tx == 0:
                            dst_m = T.make_tensor(peers[p_origin], (WORDS,), "uint32")
                            T.atomic_store(
                                dst_m[slot_base + OFF_PREADY + rank * (TOKENS * 2) + p_tok * 2 + p_half],
                                T.cast(epoch, "uint32"),
                                memory_order="relaxed",
                                scope="system",
                            )
                        T.sync_threads()

            # -----------------------------------------------------------------
            # Phase 3: 8-CTA Local-Only Coalesced Combine (workers 0..7)
            #          || 1-Wave 32-col shared_down (workers 8..155 -> 148 >= 128!)
            # -----------------------------------------------------------------
            if tx == 0:
                value = T.alloc_var("uint32", init=T.uint32(0))
                while value // T.uint32(4) != T.cast(epoch, "uint32"):
                    value = T.atomic_load(local[slot_base + OFF_BATCH_HDR + 1], memory_order="acquire")
                done_s[0] = T.cast(value % T.uint32(4), "int32")
            T.sync_threads()
            expert_role = done_s[0]
            if worker >= combine_blocks:
                if worker == resident - 1:
                    # Clear next ping-pong state slot in parallel with Phase 3 (0us critical path).
                    state[nxt + PACKED + tx] = 0
                    if tx < 4:
                        state[nxt + PACKED + MAX_TILES + tx] = 0
                    state[nxt + GATED + tx] = 0
                    if tx == 0:
                        state[nxt + FINISHED] = 0
                        state[nxt + ROUTER_DONE] = 0
                        state[nxt + TOPK_DONE] = 0
                        state[nxt + DESC_DONE] = 0
                        state[nxt + FC2_NEXT] = 0
                        state[nxt + CANONICAL_READY] = 0
                        state[nxt + SACT_DONE] = 0
                        state[nxt + SDN_DONE] = 0
                        state[nxt + QUANT_DONE] = 0
                if tx == 0:
                    while T.atomic_load(state[st + SACT_DONE], memory_order="acquire") != SHARED_ACT_JOBS:
                        T.evaluate(0)
                    T.evaluate(0)
                T.sync_threads()
                sdn_stride = T.alloc_var("int32", init=T.max(1, resident - combine_blocks))
                j_sd = T.alloc_var("int32", init=worker - combine_blocks)
                sdn_end = T.alloc_var("int32", init=SHARED_DOWN_JOBS)
                if overlap_shared:
                    early_ctas = resident - push_ctas
                    early_jobs = T.min(early_ctas * 1, SHARED_DOWN_JOBS)
                    if worker >= push_ctas:
                        j_sd = worker - push_ctas
                        sdn_stride = early_ctas
                        sdn_end = early_jobs
                    else:
                        j_sd = early_jobs + worker - combine_blocks
                        sdn_stride = push_ctas - combine_blocks
                if expert_role == 1:
                    j_sd = sdn_end
                while j_sd < sdn_end:
                    if expert_role == 2:
                        batch_down(local_bf16, shared_dn, shared_result, j_sd, sm_x_v, sm_x, sm_red_gu, sm_dp4, peers, rank, slot_base)
                        sys_fence()
                        T.sync_threads()
                        if tx == 0:
                            prior = T.atomic_add(state[st + SDN_DONE], 1, memory_order="acq_rel", return_prev=True)
                            if prior == SHARED_DOWN_JOBS - 1:
                                buddy = T.make_tensor(peers[rank ^ 1], (WORDS,), "uint32")
                                T.atomic_store(
                                    buddy[slot_base + OFF_BATCH_HDR + 3], T.cast(epoch, "uint32"), memory_order="release", scope="system"
                                )
                    else:
                        shared_down_tile(act_v, shared_dn, shared_result, j_sd, sm_x_v, sm_x, sm_red_gu, sm_dp4)
                        gpu_fence()
                        T.sync_threads()
                        if tx == 0:
                            T.atomic_add(state[st + SDN_DONE], 1, memory_order="relaxed")
                    j_sd += sdn_stride
            else:
                c_blk = T.alloc_var("int32", init=worker)
                while c_blk < combine_blocks:
                    token = c_blk // 2
                    c_half = c_blk % 2
                    h_c0 = c_half * (H // 2) + tx * 8
                    if tx < TOP:
                        sm_ids[tx] = T.call_extern(
                            "int64",
                            "tl::ldg_i64_cg",
                            T.tvm_access_ptr(T.type_annotation("int64"), ids.data, token * TOP + tx, 1, 1),
                        )
                    if tx == 0:
                        gate = T.alloc_var("float32", init=0)
                        for z in T.unroll(r_splits):
                            gate += T.call_extern(
                                "float32",
                                "tl::ldg_f32_cg",
                                T.tvm_access_ptr(
                                    T.type_annotation("float32"), logits.data, (z * TOKENS + token) * (EXPERTS + 16) + EXPERTS, 1, 1
                                ),
                            )
                        sm_gate[0] = T.call_extern("float32", "__ppumath_native_sgmd_f32", gate)
                    T.sync_threads()

                    if tx == 0:
                        nm = T.alloc_var("uint32", init=T.uint32(0))
                        for k in T.unroll(TOP):
                            ow_k = T.cast(sm_ids[k], "int32") // E
                            nm = nm | (T.uint32(1) << ow_k)
                        done_s[0] = T.cast(nm, "int32")
                        w_rem = T.alloc_var("uint32", init=nm)
                        while w_rem != T.uint32(0):
                            ow_w = T.call_extern("int32", "__ffs", w_rem) - 1
                            w_rem = w_rem & (w_rem - T.uint32(1))
                            while T.atomic_load(
                                local[slot_base + OFF_PREADY + ow_w * (TOKENS * 2) + token * 2 + c_half],
                                memory_order="relaxed",
                                scope="system",
                            ) != T.cast(epoch, "uint32"):
                                T.evaluate(0)
                        T.atomic_load(
                            local[slot_base + OFF_PREADY],
                            memory_order="acquire",
                            scope="system",
                        )
                    T.sync_threads()
                    if worker == 0 and tx == 0:
                        clocks[9] = clock64()

                    out_vec = T.alloc_local((16,), "float32")
                    T.clear(out_vec)
                    m_rem = T.alloc_var("uint32", init=T.cast(done_s[0], "uint32"))
                    while m_rem != T.uint32(0):
                        ow = T.call_extern("int32", "__ffs", m_rem) - 1
                        m_rem = m_rem & (m_rem - T.uint32(1))
                        p_base = partial_bf16_base + (ow * TOKENS + token) * H + h_c0
                        T.call_extern(
                            "void",
                            "tl::add_bf16x8_cg",
                            T.access_ptr(out_vec[0], "rw", extent=8),
                            T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, p_base, 8, 1),
                        )
                        T.call_extern(
                            "void",
                            "tl::add_bf16x8_cg",
                            T.access_ptr(out_vec[8], "rw", extent=8),
                            T.tvm_access_ptr(T.type_annotation("bfloat16"), local_bf16.data, p_base + 1024, 8, 1),
                        )

                    if tx == 0:
                        if expert_role == 1:
                            while T.atomic_load(local[slot_base + OFF_BATCH_HDR + 3], memory_order="acquire", scope="system") != T.cast(
                                epoch, "uint32"
                            ):
                                T.evaluate(0)
                        else:
                            while T.atomic_load(state[st + SDN_DONE], memory_order="relaxed") != SHARED_DOWN_JOBS:
                                T.evaluate(0)
                            T.evaluate(0)
                    T.sync_threads()

                    sh_vec = T.alloc_local((8,), "float32")
                    layer_vec = T.alloc_local((8,), "bfloat16")
                    gate_scale = sm_gate[0]
                    for seg in T.unroll(2):
                        h_seg = h_c0 + seg * 1024
                        for g in T.unroll(2):
                            if expert_role != 0:
                                T.call_extern(
                                    "void",
                                    "tl::ldg_f32x4_cg",
                                    T.tvm_access_ptr(
                                        T.type_annotation("float32"),
                                        local.data,
                                        slot_base + OFF_BATCH_OUT + token * H + h_seg + g * 4,
                                        4,
                                        1,
                                    ),
                                    T.access_ptr(sh_vec[g * 4], "w", extent=4),
                                )
                            else:
                                T.call_extern(
                                    "void",
                                    "tl::ldg_f32x4_cg",
                                    T.tvm_access_ptr(T.type_annotation("float32"), shared_result.data, token * H + h_seg + g * 4, 4, 1),
                                    T.access_ptr(sh_vec[g * 4], "w", extent=4),
                                )
                        for c in T.unroll(8):
                            layer_vec[c] = T.cast(
                                out_vec[seg * 8 + c] + T.cast(T.cast(sh_vec[c], "bfloat16"), "float32") * gate_scale,
                                "bfloat16",
                            )
                        for g in T.unroll(2):
                            for c in T.vectorized(4):
                                routed_out[token, h_seg + g * 4 + c] = out_vec[seg * 8 + g * 4 + c]
                        for c in T.vectorized(8):
                            layer_out[token, h_seg + c] = layer_vec[c]
                    T.sync_threads()
                    c_blk += combine_blocks

                if worker == 0 and tx == 0:
                    clocks[10] = clock64()

    return tilelang.compile(
        atrex_ppu_ep16_megamoe_persistent,
        target=PPU_TARGET,
        execution_backend="tvm_ffi",
        compile_flags=["-DTL_ENABLE_L2_PREFETCH=1"],
        pass_configs={
            PassConfigKey.TL_ENABLE_FAST_MATH: True,
            PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
            PassConfigKey.TL_DEVICE_COMPILE_FLAGS: header_flags(),
        },
    )
