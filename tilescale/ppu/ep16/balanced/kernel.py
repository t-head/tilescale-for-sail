"""Fused EP16 MegaMoE schedule for the balanced profile."""

from functools import lru_cache

import tilelang

from tilelang.ppu import language as T

from tilelang.transform import PassConfigKey

from ..native import include_flags
from .routing import (
    ALL_RANKS_MASK,
    COMBINE_VEC,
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
    MIN_BLOCKS_PER_SM,
    NUM_TILES,
    OFF_IDS,
    OFF_RESULT,
    PACK_PARTS,
    PACKED,
    PERSISTENT_BLOCKS,
    PPU_TARGET,
    R,
    RESIDENT,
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
    down_tile_local,
    gate_tile_staged,
    gpu_fence,
    make_all_tiles_16,
    pack_tile,
    sys_fence,
)

ROUTER_READY = 5
DESC_DONE = 6
ROUTES_ARRIVED = 7
ROUTER_DONE = 8
TOPK_DONE = 9
FC2_NEXT = 10
TOPK_READY = 11
SACT_DONE = 12
SDN_DONE = 14
QUANT_DONE = 15
MEGA_ROUTER_SPLITS = 2

SHARED_UP_SPLITS = 2
SHARED_UP_NTILES = I // 16  # 64 (each tile computes 16 gate + 16 up cols + fused SwiGLU!)
SHARED_ACT_JOBS = SHARED_UP_NTILES  # 64
SHARED_DOWN_JOBS = H // 32  # 128 (1 single wave, 32 cols/CTA = 2x16 tiles!)


@T.macro
def fetch_router_bf(w, n0, gate, kb, stage, sm):
    tx = T.get_thread_binding()
    for it in T.unroll(4):
        idx = it * 128 + tx
        r, u = idx // 32, idx % 32
        row = 0 if gate else n0 * 16 + r
        dst = stage * 8192 + (r * 32 + (u ^ ((r // 2) % 8))) * 8
        off = row * H + kb * 256 + u * 8
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), sm.data, dst * 2, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), w.data, off * 2, 16, 1),
            16,
        )
    T.ptx_commit_group()


@T.macro
def router_bf_projection(xv, w, n0, gate, z, kdim, sm, out0):
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    a = T.alloc_local((8,), "bfloat16")
    b = T.alloc_local((2, 8), "bfloat16")
    r0 = T.min(TOKENS - 1, lane // 4 * 2)
    r1 = T.min(TOKENS - 1, lane // 4 * 2 + 1)
    fetch_router_bf(w, n0, gate, z * (kdim // 256), 0, sm)
    for chunk in T.serial(kdim // 256):
        stage = chunk % 2
        if chunk + 1 < kdim // 256:
            fetch_router_bf(w, n0, gate, z * (kdim // 256) + chunk + 1, 1 - stage, sm)
            T.ptx_wait_group(1)
        else:
            T.ptx_wait_group(0)
        T.sync_threads()
        for kk in T.unroll(4):
            col = warp * 64 + kk * 16 + lane % 4 * 4
            start = z * kdim + chunk * 256 + col
            for c in T.vectorized(2):
                a[c] = xv[r0, (start + c) // 8, (start + c) % 8]
            for c in T.vectorized(2):
                a[2 + c] = xv[r1, (start + c) // 8, (start + c) % 8]
            for c in T.vectorized(2):
                a[4 + c] = xv[r0, (start + 2 + c) // 8, (start + 2 + c) % 8]
            for c in T.vectorized(2):
                a[6 + c] = xv[r1, (start + 2 + c) // 8, (start + 2 + c) % 8]
            for bank in T.unroll(1):
                for half in T.unroll(2):
                    r = bank * 16 + lane // 8 * 4 + lane // 4 % 2 + half * 2
                    off = stage * 8192 + (r * 32 + (col // 8 ^ ((r // 2) % 8))) * 8 + col % 8
                    for j in T.vectorized(4):
                        b[bank, half * 4 + j] = sm[off + j]
            T.ptx_mma("float32", "m16n16k16", "row", "col", "bf16", "bf16", "fp32", a.data, 0, b.data, 0, out0.data, 0, T.bool(False))
        T.sync_threads()


@T.macro
def router_tile_mma(x_v, w, gate_w, logits, n_out, z, k_per_split, k_iters, sm_x_v, sm_x, reduced, sm_big):
    """SMEM-cached 2-stage prefetched split-K BF16 m16n16k16 router tile (supports splits=2, 4, or 8)."""
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    acc = T.alloc_local((8,), "float32")
    T.clear(acc)
    sm_w = T.view(sm_big, (16384,), "bfloat16")
    if n_out < EXPERTS // 16:
        router_bf_projection(x_v, w, n_out, False, z, k_per_split, sm_w, acc)
    else:
        router_bf_projection(x_v, gate_w, 0, True, z, k_per_split, sm_w, acc)
    for j in T.unroll(8):
        reduced[warp, j, lane] = acc[j]
    T.sync_threads()
    if warp == 0:
        for j in T.unroll(8):
            row = lane // 4 * 2 + j // 2 % 2
            col = lane % 4 * 4 + j % 2 + j // 4 * 2
            if row < TOKENS:
                logits[z, row, n_out * 16 + col] = (reduced[0, j, lane] + reduced[2, j, lane]) + (reduced[1, j, lane] + reduced[3, j, lane])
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
def shared_bf_projection(xv, w, n0, n1, kdim, sm, out0, out1):
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    a = T.alloc_local((8,), "bfloat16")
    b = T.alloc_local((2, 8), "bfloat16")
    r0 = T.min(TOKENS - 1, lane // 4 * 2)
    r1 = T.min(TOKENS - 1, lane // 4 * 2 + 1)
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
    sm_w = T.view(sm_x4, (16384,), "bfloat16")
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
                shared_act[row, n_blk * 16 + col] = T.cast(silu * u, "bfloat16")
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
    sm_w = T.view(sm_big, (16384,), "bfloat16")
    shared_bf_projection(act_v, shared_dn, n0, n1, I, sm_w, acc0, acc1)
    for j in T.unroll(8):
        red_gu[warp, 0, j, lane] = acc0[j]
        red_gu[warp, 1, j, lane] = acc1[j]
    T.sync_threads()
    if warp == 0:
        for j in T.unroll(8):
            row = lane // 4 * 2 + j // 2 % 2
            col = lane % 4 * 4 + j % 2 + j // 4 * 2
            if row < TOKENS:
                shared_result[row, n0 * 16 + col] = (red_gu[0, 0, j, lane] + red_gu[2, 0, j, lane]) + (
                    red_gu[1, 0, j, lane] + red_gu[3, 0, j, lane]
                )
                shared_result[row, n1 * 16 + col] = (red_gu[0, 1, j, lane] + red_gu[2, 1, j, lane]) + (
                    red_gu[1, 1, j, lane] + red_gu[3, 1, j, lane]
                )
    T.sync_threads()


@T.macro
def topk_1tok_128t(logits, ids, weights, token, sm_cand):
    """4-warp parallel vectorized Top-10 over 512 logits -> 40-candidate 1-warp merge."""
    tx = T.get_thread_binding()
    warp, lane = tx // 32, tx % 32
    acc_log = T.alloc_local((4,), "float32")
    T.clear(acc_log)
    for z in T.unroll(MEGA_ROUTER_SPLITS):
        v = T.alloc_local((4,), "float32")
        for j in T.vectorized(4):
            v[j] = logits[z, token, tx * 4 + j]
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
        g_peak = T.alloc_var("float32", init=0)
        for k in range(TOP):
            best = T.alloc_var("int32", init=T.max(c0, c1))
            for s in (16, 8, 4, 2, 1):
                best = T.max(best, T.shfl_xor(best, s))
            if lane == k:
                ord_hi = ((best >> 16) + 32768) & 0xFFFF
                bf_b = T.if_then_else((ord_hi & 0x8000) != 0, ord_hi ^ 0x8000, ord_hi ^ 0xFFFF)
                my_sel = T.reinterpret("float32", bf_b << 16)
                ids[token, k] = T.cast(EXPERTS - 1 - (best & 0xFFFF), "int64")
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
            weights[token, lane] = val * T.call_extern("float32", "__frcp_rn", norm)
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
    tx = T.get_thread_binding()
    tile_f2 = j_job // DOWN_PARTS
    stripe_f2 = j_job % DOWN_PARTS
    qbase_f2 = desc[tile_f2, TILE_QUAD_BASE]
    if tx == 0:
        g_src = T.if_then_else(qbase_f2 >= 0, qbase_f2, tile_f2)
        g_need = T.if_then_else(qbase_f2 >= 0, 4 * GATE_PARTS, GATE_PARTS)
        while T.atomic_load(state[st + GATED + g_src], memory_order="relaxed") != g_need:
            T.evaluate(0)
        T.atomic_load(state[st + GATED + g_src], memory_order="acquire")
    T.sync_threads()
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
    )


@lru_cache(None)
def compile_megamoe_persistent():
    """Compile the single-kernel persistent EP16 MegaMoE."""
    threads, blocks = EXPERT_THREADS, PERSISTENT_BLOCKS
    cvec = COMBINE_VEC
    blks_per_tok = H // (threads * cvec)
    combine_blocks = TOKENS * blks_per_tok
    r_splits = MEGA_ROUTER_SPLITS
    k_per_split = H // r_splits
    k_iters = k_per_split // 64
    router_n_tiles = LOGITS // 16  # 33
    router_jobs = router_n_tiles * r_splits  # 132 when r_splits=4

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
        desc: T.Tensor((MAX_TILES, DESC_STRIDE), "int32"),
        ap: T.Tensor((MAX_TILES * 64 * 128,), "uint32"),
        asp: T.Tensor((MAX_TILES * 64 * 32,), "uint32"),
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
            ap_v = T.view(ap, (MAX_TILES * 64 * 32, 4), "uint32")
            dp_v = T.view(dp, (MAX_TILES * 16 * 32, 4), "uint32")
            ds_v = T.view(dscale, (MAX_TILES * 16 * 8, 4), "uint32")
            dbytes = T.view(dscale, (MAX_TILES * 16 * 128,), "uint8")
            x_v = T.view(x, (TOKENS, H // 8, 8), "bfloat16")
            act_v = T.view(shared_act, (TOKENS, I // 8, 8), "bfloat16")

            # Unified SMEM workspace reused across non-overlapping phases (48 KB <= 64 KB/CTA).
            sm_raw = T.alloc_shared((2048,), "uint32")
            sm_down = T.view(sm_raw, (16, threads * 2), "bfloat16")
            sm_x = T.view(sm_raw, (TOKENS, I), "bfloat16")
            sm_x_v = T.view(sm_raw, (TOKENS, I // 8, 8), "bfloat16")
            sm_red_gu = T.view(sm_raw, (4, 2, 8, 32), "float32")
            sm_red_rt = T.view(sm_raw, (8, 8, 32), "float32")
            sm_keys = T.view(sm_raw, (2048,), "int32")
            sm_meta = T.view(sm_raw, (16, MAX_TILES), "int32")
            sm_dp4 = T.alloc_shared((4, 16 * 128), "uint32")  # 32 KB (4-tile FC2 + 16 KB sm_x2)
            sm_ds4 = T.alloc_shared((4, 16 * 32), "uint32")  # 8 KB (4-tile FC2 scale + 2 KB sm_ids_tbl)
            sm_masks = T.view(sm_dp4, (2048, 4), "uint32")
            sm_pq = T.view(sm_dp4, (64, 128), "uint32")
            sm_ps = T.view(sm_ds4, (64, 32), "uint32")
            sm_ids_tbl = T.view(sm_ds4, (64, 32), "uint32")
            sm_x2 = T.view(sm_dp4, (2 * TOKENS, H // 2), "bfloat16")
            sm_x2_v = T.view(sm_dp4, (2 * TOKENS, H // 16, 8), "bfloat16")
            sm_x4 = T.view(sm_dp4, (TOKENS, H), "bfloat16")
            sm_x4_v = T.view(sm_dp4, (TOKENS, H // 8, 8), "bfloat16")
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
            sm_fc1_wt = T.view(sm_dp4, (8192,), "uint32")
            sm_fc1_ws = T.view(sm_ds4, (4096,), "uint16")
            sm_nrows_q = T.alloc_shared((4,), "int32")
            sm_rrow_q = T.alloc_shared((4, 16), "int32")
            sm_ids = T.alloc_shared((TOP,), "int64")
            sm_w = T.alloc_shared((TOP,), "float32")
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

                if worker == 0:
                    for j in T.vectorized(4):
                        sm_masks[tx, j] = T.uint32(0)
                    if tx == 0:
                        clocks[1] = clock64()
                        while T.atomic_load(state[st + TOPK_READY], memory_order="relaxed") != epoch:
                            T.evaluate(0)
                        T.atomic_load(state[st + TOPK_READY], memory_order="acquire")
                        clocks[2] = clock64()
                    T.sync_threads()

                    # Build ALL 16 peers' 128B route masks in 1 CTA and push with ONE sys_fence!
                    if tx < TOKENS * TOP:
                        t_tok, t_slot = tx // TOP, tx % TOP
                        route_id = ids[t_tok, t_slot]
                        expert_id = T.cast(route_id, "int32")
                        first_slot = t_slot - T.cast(route_id >> 32, "int32")
                        mask_b = (T.uint32(1) << t_tok) | (T.cast(first_slot, "uint32") << (TOKENS + SLOT_BITS * t_tok))
                        T.atomic_or(sm_masks[expert_id // 4, expert_id % 4], mask_b)
                    T.sync_threads()

                    peer_idx = tx // 8
                    peer_vec = tx % 8
                    dst_rank = peer_idx ^ 8
                    dest_v = T.make_tensor(peers[dst_rank], (WORDS // 4, 4), "uint32")
                    id_v = slot_v + (OFF_IDS // 4) + rank * (E // 4) + peer_vec
                    for j in T.vectorized(4):
                        dest_v[id_v, j] = sm_masks[dst_rank * (E // 4) + peer_vec, j]
                    sys_fence()
                    T.sync_threads()

                    if tx == 0:
                        clocks[3] = clock64()
                        while T.atomic_load(state[st + QUANT_DONE], memory_order="relaxed") != R - 1:
                            T.evaluate(0)
                        T.atomic_load(state[st + QUANT_DONE], memory_order="acquire")
                    T.sync_threads()

                    # All 16 CTAs completed sys_fence() for OFF_Q + OFF_IDS:
                    # signal all 16 peers in parallel (remote node first, rotated by rank).
                    if tx < R:
                        sig_peer = ((rank + tx) % R) ^ 8
                        dest_u32 = T.make_tensor(peers[sig_peer], (WORDS,), "uint32")
                        T.atomic_store(
                            dest_u32[rank],
                            T.cast(epoch, "uint32"),
                            memory_order="relaxed",
                            scope="system",
                        )
                    if tx < 32:
                        done_wait = T.alloc_var("int32", init=0)
                        while done_wait == 0:
                            ready = T.alloc_var("bool", init=False)
                            if tx < R:
                                ready = T.atomic_load(local[tx], memory_order="relaxed", scope="system") == T.cast(epoch, "uint32")
                            if T.cast(T.ballot_sync(ready), "int32") == ALL_RANKS_MASK:
                                done_wait = 1
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_load(local[0], memory_order="acquire", scope="system")
                        count[0] = 0
                        T.atomic_store(state[st + ROUTES_ARRIVED], epoch, memory_order="release")
                else:
                    if tx == 0:
                        T.atomic_add(state[st + QUANT_DONE], 1, memory_order="release")
                        while T.atomic_load(state[st + ROUTES_ARRIVED], memory_order="relaxed") != epoch:
                            T.evaluate(0)
                        T.atomic_load(state[st + ROUTES_ARRIVED], memory_order="acquire")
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
                )
                if worker == 0 and tx == 0:
                    state[st + RESIDENT] = blocks
                    state[st + NUM_TILES] = count[0]
                    state[RESIDENT] = blocks
                    state[NUM_TILES] = count[0]
                T.sync_threads()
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
                if worker < R + router_jobs:
                    rj = worker - R
                    z_r = rj // router_n_tiles
                    n_r = rj % router_n_tiles
                    if r_splits == 2:
                        router_tile_mma(
                            x_v,
                            router_w,
                            gate_w,
                            logits,
                            n_r,
                            z_r,
                            k_per_split,
                            k_iters,
                            sm_x2_v,
                            sm_x2,
                            sm_red_rt,
                            sm_dp4,
                        )
                    else:
                        router_tile_mma(
                            x_v,
                            router_w,
                            gate_w,
                            logits,
                            n_r,
                            z_r,
                            k_per_split,
                            k_iters,
                            sm_x_v,
                            sm_x,
                            sm_red_rt,
                            sm_dp4,
                        )
                    gpu_fence()
                    T.sync_threads()
                    if tx == 0:
                        prev_r = T.atomic_add(state[st + ROUTER_DONE], 1, memory_order="release", return_prev=True)
                        if prev_r + 1 == router_jobs:
                            T.atomic_store(state[st + ROUTER_READY], epoch, memory_order="relaxed")

                    if rj < TOKENS:
                        if tx == 0:
                            while T.atomic_load(state[st + ROUTER_READY], memory_order="relaxed") != epoch:
                                T.evaluate(0)
                            T.atomic_load(state[st + ROUTER_READY], memory_order="acquire")
                        T.sync_threads()

                        topk_1tok_128t(logits, ids, weights, rj, sm_keys)
                        gpu_fence()
                        T.sync_threads()
                        if tx == 0:
                            prev_tk = T.atomic_add(state[st + TOPK_DONE], 1, memory_order="release", return_prev=True)
                            if prev_tk + 1 == TOKENS:
                                T.atomic_store(state[st + TOPK_READY], epoch, memory_order="relaxed")

                if worker >= R + TOKENS and worker < R + TOKENS + SHARED_UP_NTILES:
                    # The shared gate/up projection consumes only local hidden states and weights.
                    shared_gate_up_act_fused_tile(x_v, shared_gu, shared_act, worker - (R + TOKENS), sm_x4_v, sm_x4, sm_red_gu)
                    gpu_fence()
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_add(state[st + SACT_DONE], 1, memory_order="release")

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
                        T.atomic_add(state[st + PACKED + tile_p], 1, memory_order="release")
                j_p += resident
            if worker == 0 and tx == 0:
                clocks[6] = clock64()

            j_f1 = T.alloc_var("int32", init=(worker + 52) % resident)
            while j_f1 < total_fc1:
                tile_f1 = j_f1 // GATE_PARTS
                stripe_f1 = j_f1 % GATE_PARTS
                qbase_f1 = desc[tile_f1, TILE_QUAD_BASE]
                if tx == 0:
                    if qbase_f1 >= 0:
                        for m_w in T.unroll(4):
                            while T.atomic_load(state[st + PACKED + desc[qbase_f1 + m_w, 19]], memory_order="relaxed") != PACK_PARTS:
                                T.evaluate(0)
                        T.atomic_load(state[st + PACKED + desc[qbase_f1, 19]], memory_order="acquire")
                    else:
                        while T.atomic_load(state[st + PACKED + desc[tile_f1, 19]], memory_order="relaxed") != PACK_PARTS:
                            T.evaluate(0)
                        T.atomic_load(state[st + PACKED + desc[tile_f1, 19]], memory_order="acquire")
                T.sync_threads()
                gate_tile_staged(ap, asp, gu, gs, gb, dp, dbytes, desc, tile_f1, stripe_f1, qbase_f1, threads, sm_fc1_wt, sm_fc1_ws, sm_raw)
                gpu_fence()
                T.sync_threads()
                if tx == 0:
                    g_dst = T.if_then_else(qbase_f1 >= 0, qbase_f1, tile_f1)
                    T.atomic_add(state[st + GATED + g_dst], 1, memory_order="release")
                j_f1 += resident
            if worker == 0 and tx == 0:
                clocks[7] = clock64()

            did_fc2 = T.alloc_var("int32", init=0)
            j_f2 = T.alloc_var("int32", init=(worker + 104) % resident)
            if total_fc2 > resident:
                if tx == 0:
                    nxt_s[0] = T.atomic_add(state[st + FC2_NEXT], 1, memory_order="relaxed", return_prev=True)
                T.sync_threads()
                j_f2 = nxt_s[0]
            while j_f2 < total_fc2:
                did_fc2 = 1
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
                    sm_dp4,
                    sm_ds4,
                    sm_rrow_q,
                    sm_nrows_q,
                )
                if total_fc2 > resident:
                    if tx == 0:
                        nxt_s[0] = T.atomic_add(state[st + FC2_NEXT], 1, memory_order="relaxed", return_prev=True)
                    T.sync_threads()
                    j_f2 = nxt_s[0]
                else:
                    j_f2 = total_fc2

            if did_fc2 != 0:
                sys_fence()
            T.sync_threads()
            if worker == 0 and tx == 0:
                clocks[8] = clock64()
            if tx == 0:
                done_s[0] = T.atomic_add(state[st + FINISHED], 1, memory_order="relaxed", return_prev=True)
            T.sync_threads()
            if done_s[0] + 1 == resident and tx < R:
                sig_peer = ((rank + tx) % R) ^ 8
                receiver = T.make_tensor(peers[sig_peer], (WORDS,), "uint32")
                T.atomic_store(
                    receiver[R + rank],
                    T.cast(epoch, "uint32"),
                    memory_order="relaxed",
                    scope="system",
                )
            T.sync_threads()

            # -----------------------------------------------------------------
            # Phase 3: Barrier-Free Per-Peer Async Combine (workers 0..15)
            #          || 1-Wave 32-col shared_down (workers 16..143, 0 act bar!)
            # -----------------------------------------------------------------
            result_bf16_base = (slot_base + OFF_RESULT) * 2
            if worker >= combine_blocks:
                if worker == resident - 1:
                    # Clear next ping-pong state slot in parallel with Phase 3 (0us critical path).
                    state[nxt + PACKED + tx] = 0
                    state[nxt + GATED + tx] = 0
                    if tx == 0:
                        state[nxt + FINISHED] = 0
                        state[nxt + ROUTER_DONE] = 0
                        state[nxt + TOPK_DONE] = 0
                        state[nxt + DESC_DONE] = 0
                        state[nxt + FC2_NEXT] = 0
                        state[nxt + SACT_DONE] = 0
                        state[nxt + SDN_DONE] = 0
                        state[nxt + QUANT_DONE] = 0
                if tx == 0:
                    while T.atomic_load(state[st + SACT_DONE], memory_order="relaxed") != SHARED_ACT_JOBS:
                        T.evaluate(0)
                    T.atomic_load(state[st + SACT_DONE], memory_order="acquire")
                T.sync_threads()
                sdn_stride = T.max(1, resident - combine_blocks)
                j_sd = T.alloc_var("int32", init=worker - combine_blocks)
                while j_sd < SHARED_DOWN_JOBS:
                    shared_down_tile(act_v, shared_dn, shared_result, j_sd, sm_x_v, sm_x, sm_red_gu, sm_dp4)
                    gpu_fence()
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_add(state[st + SDN_DONE], 1, memory_order="release")
                    j_sd += sdn_stride
            else:
                c_blk = T.alloc_var("int32", init=worker)
                while c_blk < combine_blocks:
                    token = c_blk // blks_per_tok
                    blk_in_tok = c_blk % blks_per_tok
                    h0 = blk_in_tok * (threads * cvec) + tx * cvec
                    if tx < TOP:
                        sm_ids[tx] = ids[token, tx]
                        sm_w[tx] = weights[token, tx]
                    if tx == 0:
                        gate = T.alloc_var("float32", init=0)
                        for z in T.unroll(r_splits):
                            gate += logits[z, token, EXPERTS]
                        sm_gate[0] = T.call_extern("float32", "__ppumath_native_sgmd_f32", gate)
                    T.sync_threads()

                    if tx < TOP:
                        owner_w = T.cast(sm_ids[tx], "int32") // E
                        while T.atomic_load(
                            local[R + owner_w],
                            memory_order="relaxed",
                            scope="system",
                        ) != T.cast(epoch, "uint32"):
                            T.evaluate(0)
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_load(local[R], memory_order="acquire", scope="system")
                    T.sync_threads()
                    if worker == 0 and tx == 0:
                        clocks[9] = clock64()

                    vals = T.alloc_local((TOP, cvec), "bfloat16")
                    for k in T.unroll(TOP):
                        route_id = sm_ids[k]
                        owner = T.cast(route_id, "int32") // E
                        slot_k = k - T.cast(route_id >> 32, "int32")
                        peer_res = T.make_tensor(peers[owner], (WORDS * 2,), "bfloat16")
                        result_row = (rank * TOP + slot_k) * TOKENS + token
                        base = result_bf16_base + result_row * H + h0
                        for c in T.vectorized(cvec):
                            vals[k, c] = peer_res[base + c]

                    out_vec = T.alloc_local((cvec,), "float32")
                    for c in T.unroll(cvec):
                        total = T.alloc_var("float32", init=0)
                        for k in T.unroll(TOP):
                            total = T.call_extern(
                                "float32",
                                "__fmaf_rn",
                                T.cast(vals[k, c], "float32"),
                                sm_w[k],
                                total,
                            )
                        out_vec[c] = total

                    if tx == 0:
                        while T.atomic_load(state[st + SDN_DONE], memory_order="relaxed") != SHARED_DOWN_JOBS:
                            T.evaluate(0)
                        T.atomic_load(state[st + SDN_DONE], memory_order="acquire")
                    T.sync_threads()

                    sh_vec = T.alloc_local((cvec,), "float32")
                    if cvec >= 4:
                        for g in T.unroll(cvec // 4):
                            for c in T.vectorized(4):
                                sh_vec[g * 4 + c] = shared_result[token, h0 + g * 4 + c]
                    else:
                        for c in T.vectorized(cvec):
                            sh_vec[c] = shared_result[token, h0 + c]

                    layer_vec = T.alloc_local((cvec,), "bfloat16")
                    gate_scale = sm_gate[0]
                    for c in T.unroll(cvec):
                        layer_vec[c] = T.cast(
                            out_vec[c] + T.cast(T.cast(sh_vec[c], "bfloat16"), "float32") * gate_scale,
                            "bfloat16",
                        )
                    if cvec >= 4:
                        for g in T.unroll(cvec // 4):
                            for c in T.vectorized(4):
                                routed_out[token, h0 + g * 4 + c] = out_vec[g * 4 + c]
                    else:
                        for c in T.vectorized(cvec):
                            routed_out[token, h0 + c] = out_vec[c]
                    for c in T.vectorized(cvec):
                        layer_out[token, h0 + c] = layer_vec[c]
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
            PassConfigKey.TL_DEVICE_COMPILE_FLAGS: include_flags("ppu_cg_helpers.h"),
            PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        },
    )
