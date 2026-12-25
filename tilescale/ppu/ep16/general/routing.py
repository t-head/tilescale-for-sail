"""Expert routing, symmetric layout and tile planning for the general profile."""

from functools import lru_cache

import tilelang

from tilelang.ppu import language as T

from ...megamoe.config import ATREX_EP16, EP16_GENERAL
from ...megamoe.primitives import clock64 as clock64, exponent, gpu_fence as gpu_fence, sys_fence as sys_fence

R, TOKENS, H, I, E, TOP = ATREX_EP16.kernel_dims
EXPERTS = E * R  # 512
MAX_TILES = 4 * E  # 128
TILE_QUAD_BASE = 2 + 16  # 18
DESC_STRIDE = 2 + 18  # 20
LOGITS = EXPERTS + 16  # 528
EXPERT_THREADS = 128
MIN_BLOCKS_PER_SM = EP16_GENERAL.min_blocks_per_sm
PERSISTENT_BLOCKS = EP16_GENERAL.blocks
PACK_PARTS = 8
GATE_PARTS = I // 64 // (EXPERT_THREADS // 64)  # 8
DOWN_PARTS = 8
WAVE_EPOCH = 0
NUM_TILES = 1
FINISHED = 2
RETURN_EPOCH = 3
RESIDENT = 4
PACKED = 16
GATED = PACKED + MAX_TILES + 4
MASKED_ROWS = 1
ACTIVE_EXPERTS = GATED + MAX_TILES
STATE_WORDS = ACTIVE_EXPERTS + (4 if MASKED_ROWS == 2 else 0)
STATE_TOTAL_WORDS = 2 * STATE_WORDS
HEADER = 2 * R  # 32
OFF_IDS = 0
OFF_WEIGHTS = OFF_IDS + R * E  # 512 (size: 640 uint32)
OFF_Q = OFF_WEIGHTS + R * TOKENS * TOP  # 1,152 (divisible by 128)
OFF_SCALE = OFF_Q + R * TOKENS * (H // 8)  # 33,920
OFF_RESULT = OFF_SCALE + R * TOKENS * (H // 128)  # 35,968
OFF_PARTIAL = OFF_RESULT + MAX_TILES * 16 * (H // 2)  # 1,346,688 (size: 131,072 uint32 = 524 KB)
OFF_PREADY = OFF_PARTIAL + R * TOKENS * (H // 2)  # 1,477,760 (size: 128 uint32 = R*TOKENS*2, epoch-stamped!)
OFF_BATCH_X = OFF_PREADY + R * TOKENS * 2
OFF_BATCH_ACT = OFF_BATCH_X + TOKENS * H
OFF_BATCH_OUT = OFF_BATCH_ACT + TOKENS * I
OFF_BATCH_HDR = OFF_BATCH_OUT + TOKENS * H
SLOT_STRIDE = OFF_BATCH_HDR + 8
WORDS = HEADER + 2 * SLOT_STRIDE
SYM_BYTES = WORDS * 4
TOKEN_MASK = (1 << TOKENS) - 1  # 0xF
SLOT_BITS = 4
ALL_RANKS_MASK = (1 << R) - 1  # 0xFFFF
PPU_TARGET = {"kind": "ppu", "arch": "ppu_15"}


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
        for j in T.vectorized(4):
            dest_v[q_base + u, j] = words[u, j]
    if lane8 < 2:
        s_v = slot_v + (OFF_SCALE // 4) + rank * (TOKENS * (H // 512)) + job * 2 + lane8
        for j in T.vectorized(4):
            dest_v[s_v, j] = packed_scales[lane8, j]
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
        desc[MAX_TILES + rrow // DESC_STRIDE, rrow % DESC_STRIDE] = tile * 16 + row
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
        desc[MAX_TILES + rrow // DESC_STRIDE, rrow % DESC_STRIDE] = tile * 16 + row


@T.macro
def make_all_tiles_16(
    local_v, slot_base, desc, counts, sm_mlo, sm_mhi, sm_ids_tbl, sm_meta, worker, canonical_pack, state, ready_slot, active_slot
):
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
        if MASKED_ROWS and canonical_pack and DOWN_PARTS == 8:
            low = T.alloc_var("uint32", init=0)
            high = T.alloc_var("uint32", init=0)
            for src in T.unroll(8):
                low = low | ((sm_ids_tbl[src, tx] & T.uint32(TOKEN_MASK)) << (src * TOKENS))
                high = high | ((sm_ids_tbl[8 + src, tx] & T.uint32(TOKEN_MASK)) << (src * TOKENS))
            live = T.call_extern("int32", "__popc", low) + T.call_extern("int32", "__popc", high)
            eligible = live > R * TOKENS - 16
            candidates = T.ballot_sync(eligible)
            exceptions = T.ballot_sync(live != 0 and not eligible)
            if tx == 0:
                sm_meta[5, 0] = T.cast(exceptions == 0, "int32")
                sm_meta[5, 1] = T.call_extern("int32", "__popc", candidates) * 4
                if MASKED_ROWS == 2 and worker == 0 and exceptions == 0:
                    state[active_slot] = T.cast(candidates, "int32")
            if eligible:
                ordinal = T.call_extern("int32", "__popc", candidates & ((T.uint32(1) << tx) - T.uint32(1)))
                sm_meta[4, ordinal] = tx
        else:
            union = T.alloc_var("uint32", init=0)
            intersection = T.alloc_var("uint32", init=T.uint32(TOKEN_MASK))
            for src in T.unroll(R):
                bits = sm_ids_tbl[src, tx] & T.uint32(TOKEN_MASK)
                union = union | bits
                intersection = intersection & bits
            full = T.ballot_sync(intersection == T.uint32(TOKEN_MASK))
            mixed = T.ballot_sync(union != 0 and intersection != T.uint32(TOKEN_MASK))
            if tx == 0:
                sm_meta[5, 0] = T.cast(mixed == 0, "int32")
                sm_meta[5, 1] = T.call_extern("int32", "__popc", full) * 4
            if intersection == T.uint32(TOKEN_MASK):
                ordinal = T.call_extern("int32", "__popc", full & ((T.uint32(1) << tx) - T.uint32(1)))
                sm_meta[4, ordinal] = tx
    T.sync_threads()
    if canonical_pack and sm_meta[5, 0] != 0:
        tile_count = sm_meta[5, 1]
        if tx == 0:
            counts[0] = tile_count
            if worker == 0:
                needed = T.if_then_else(tile_count == 0, 16, 31) | (32 if MASKED_ROWS == 2 and DOWN_PARTS == 8 else 0)
                T.atomic_store(state[ready_slot], needed, memory_order="release")
        if MASKED_ROWS == 2 and DOWN_PARTS == 8:
            if worker == 0 and tx < tile_count:
                desc[tx, 0] = sm_meta[4, tx // 4]
                desc[tx, 1] = 16
                desc[tx, TILE_QUAD_BASE] = tx - tx % 4
                desc[tx, 19] = MAX_TILES + tx % 4
        else:
            tile = T.alloc_var("int32", init=worker * (EXPERT_THREADS // 32) + warp)
            while tile < tile_count:
                group = tile % 4
                expert = sm_meta[4, tile // 4]
                if lane == 0:
                    desc[tile, 0] = expert
                    desc[tile, 1] = 16
                    desc[tile, TILE_QUAD_BASE] = T.if_then_else(DOWN_PARTS == 8, tile - group, -1)
                    desc[tile, 19] = MAX_TILES + group
                if lane < 16:
                    token = group * 16 + lane
                    origin, local_token = token // TOKENS, token % TOKENS
                    route_word = sm_ids_tbl[origin, expert]
                    position = T.cast((route_word >> (TOKENS + SLOT_BITS * local_token)) & T.uint32(15), "int32")
                    row_out = (origin * TOP + position) * TOKENS + local_token
                    desc[tile, 2 + lane] = token | (row_out << 8)
                    if not MASKED_ROWS or ((route_word >> local_token) & T.uint32(1)) != 0:
                        desc[MAX_TILES + row_out // DESC_STRIDE, row_out % DESC_STRIDE] = tile * 16 + lane
                tile += R * (EXPERT_THREADS // 32)
        T.sync_threads()
    else:
        if tx < E:
            lo = T.alloc_var("uint32", init=0)
            hi = T.alloc_var("uint32", init=0)
            for src in T.unroll(8):
                lo = lo | ((sm_ids_tbl[src, tx] & T.uint32(TOKEN_MASK)) << (TOKENS * src))
            for src in T.unroll(8):
                hi = hi | ((sm_ids_tbl[8 + src, tx] & T.uint32(TOKEN_MASK)) << (TOKENS * src))
            if canonical_pack and worker == 0:
                first = T.ballot_sync((lo & T.uint32(0xFFFF)) == T.uint32(0xFFFF))
                second = T.ballot_sync((lo >> 16) == T.uint32(0xFFFF))
                third = T.ballot_sync((hi & T.uint32(0xFFFF)) == T.uint32(0xFFFF))
                fourth = T.ballot_sync((hi >> 16) == T.uint32(0xFFFF))
                if tx == 0:
                    needed = (
                        T.cast(first != 0, "int32")
                        | (T.cast(second != 0, "int32") << 1)
                        | (T.cast(third != 0, "int32") << 2)
                        | (T.cast(fourth != 0, "int32") << 3)
                    )
                    T.atomic_store(state[ready_slot], 16 | needed, memory_order="release")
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
                if canonical_pack:
                    if sm_mhi[tile] == T.uint32(0):
                        if sm_mlo[tile] == T.uint32(0x0000FFFF):
                            packed_tile = MAX_TILES
                        elif sm_mlo[tile] == T.uint32(0xFFFF0000):
                            packed_tile = MAX_TILES + 1
                    elif sm_mlo[tile] == T.uint32(0):
                        if sm_mhi[tile] == T.uint32(0x0000FFFF):
                            packed_tile = MAX_TILES + 2
                        elif sm_mhi[tile] == T.uint32(0xFFFF0000):
                            packed_tile = MAX_TILES + 3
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
            if lane < 4:
                local[HEADER + OFF_BATCH_HDR + lane] = 0
                local[HEADER + SLOT_STRIDE + OFF_BATCH_HDR + lane] = 0
            for _i in range(R * TOKENS * 2 // 32):
                local[HEADER + OFF_PREADY + _i * 32 + lane] = 0
                local[HEADER + SLOT_STRIDE + OFF_PREADY + _i * 32 + lane] = 0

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
