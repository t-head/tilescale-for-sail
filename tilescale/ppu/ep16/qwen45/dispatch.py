# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build the peer dispatch, quantization and expert tile planner for EP16."""

# TileLang resolves local tensor shape annotations at decoration time.
from functools import lru_cache

import tilelang
from tilelang.ppu import language as T

from .device import INTRINSICS, PACK_INPUT

R = 16
H = 2560
MAX_E_LOCAL = 40
FLAG_STRIDE_U32 = 32
SYM_DISP_FLAG_OFF = 0
SYM_RET_FLAG_OFF = R * FLAG_STRIDE_U32
SYM_HEADER = 2 * R * FLAG_STRIDE_U32


def window_layout():
    """Offsets in uint32 words within one epoch slot, followed by total bytes."""
    t_max, topk, e_slots, x_ranks = 512, 10, 40, 1
    BLK128_SCALES = H // 128
    off_recv_cnt = 0  # [R, MAX_E_LOCAL] u32
    off_src_topk = ((off_recv_cnt + R * MAX_E_LOCAL) + 31) & ~31  # [e_slots, R, t_max] u32
    off_x_s = ((off_src_topk + e_slots * R * t_max) + 31) & ~31
    off_x_q = ((off_x_s + x_ranks * t_max) + 31) & ~31
    off_out = ((off_x_q + x_ranks * t_max * (H // 4)) + 31) & ~31
    out_words = t_max * topk * (H // 2)
    off_out_s = ((off_out + out_words) + 31) & ~31
    out_s_words = t_max * topk * BLK128_SCALES
    slot_stride = ((off_out_s + out_s_words) + 31) & ~31
    total_bytes = (SYM_HEADER + 2 * slot_stride) * 4
    return (
        off_recv_cnt,
        off_src_topk,
        off_x_s,
        off_x_q,
        off_out,
        off_out_s,
        slot_stride,
        total_bytes,
    )


# Local GPU state counters (128B cache-line padded per counter):
CS = 32
ST_EPOCH = 0
ST_SLOT0 = 32
ST_NUM_C = 14
ST_SLOT1 = ST_SLOT0 + ST_NUM_C * CS
ST_TOTAL = ST_SLOT1 + ST_NUM_C * CS

C_DISP_DONE = 0 * CS
C_N_BIG = 2 * CS
C_N_TAIL = 3 * CS
C_FC2_DONE = 5 * CS
C_PROJECT_ROW = 10 * CS


@lru_cache(maxsize=1)
def build_dispatch():
    """20 CTAs pack local inputs, one CTA per peer publishes route counts."""
    topk, t_max, tok_ctas, min_blocks, nw, seg = 10, 512, 20, 4, 8, 1
    off_recv_cnt, off_src_topk, off_x_s, off_x_q, _, _, slot_stride, _ = window_layout()
    source = INTRINSICS + PACK_INPUT
    e_local = 40
    max_tiles = 1340
    source = (
        source
        + r"""
static __device__ __forceinline__ int ts_order(int a, int b, int who, int current) {
    int lane = threadIdx.x & 31;
    auto part = [&](int i, int n) {
        int group = (n + 15) >> 4;
        int limit = (current + 15) >> 4;
        return ((group < limit || (group == limit && i < who)) && i < 40)
                   ? (n + 63) >> 6
                   : 0;
    };
    int sum = part(lane * 2, a) + part(lane * 2 + 1, b);
    return __shfl_sync(0xffffffffu, ppu_warp_scan_inc_i32(sum), 31);
}
"""
    )
    assert 40 % nw == 0
    off_ec = 0
    off_cnt = MAX_E_LOCAL * 2
    tot_sm = off_cnt + e_local * R + 8

    packer = f"ts_pack_input<{seg}>"
    n_warps = nw
    threads = n_warps * 32
    grid_x = tok_ctas + R
    assert grid_x <= 39 * min_blocks, f"grid_x={grid_x} exceeds resident capacity {39 * min_blocks}"
    off_peers = MAX_E_LOCAL
    off_tmp = off_peers + R * 2
    sm_u32 = off_tmp + 8

    @tilelang.jit(
        target={"kind": "ppu", "arch": "ppu_15"},
        pass_configs={
            "tl.enable_fast_math": True,
            "tl.disable_thread_storage_sync": True,
            "tl.disable_warp_specialized": True,
            "tl.disable_tma_lower": True,
            "tl.disable_safe_memory_legalize": True,
            "tl.device_compile_flags": ["-use_fast_math"],
        },
    )
    def build():
        T_dyn = T.symbolic("T_dyn")
        T_rt = T.symbolic("T_rt")

        @T.prim_func
        def dispatch_tokens(
            x_u32: T.Tensor((T_dyn, H // 2), "uint32"),
            phys_idx: T.Tensor((T_dyn, topk), "int64"),
            phys_idx_flat: T.Tensor((T_rt,), "int64"),
            in_weights: T.Tensor((T_dyn, topk), "float32"),
            local_weights: T.Tensor((t_max, topk), "float32"),
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            num_tokens: T.int32,
            e_phys_total: T.int32,
            rank: T.int32,
            exp_cnt: T.Tensor((e_local,), "int32"),
            exp_base: T.Tensor((e_local + 1,), "int32"),
            exp_rank_prefix: T.Tensor((e_local, R), "int32"),
            tmap_big: T.Tensor((max_tiles, 3), "int32"),
            tmap_big2: T.Tensor((max_tiles, 3), "int32"),
            taken: T.Tensor((e_local,), "int32"),
            has_taken: T.int32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(source)
                T.attr(None, "tl.min_blocks_per_sm", min_blocks)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32

                ep = (
                    T.call_extern(
                        "int32",
                        "ppu_gpu_ld_acq_i32",
                        T.access_ptr(state_i32[ST_EPOCH], "r"),
                    )
                    + 1
                )
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                nxt_base = T.if_then_else(slot == 0, ST_SLOT1, ST_SLOT0)
                sym_slot_b = (T.cast(SYM_HEADER, "uint64") + T.cast(slot, "uint64") * T.cast(slot_stride, "uint64")) * T.uint64(4)

                plan_sm = T.alloc_shared((tot_sm,), "int32")
                sm = T.alloc_shared((sm_u32,), "uint32")
                sm_i32 = T.view(sm, (sm_u32,), "int32")
                if tx < R:
                    T.call_extern(
                        "void",
                        "ppu_store_peer_split",
                        T.access_ptr(sm[off_peers], "w"),
                        T.access_ptr(sm[off_peers + R], "w"),
                        tx,
                        T.call_extern(
                            "uint64",
                            "ppu_load_peer_addr",
                            T.access_ptr(peers[0], "r"),
                            tx,
                        ),
                    )
                if bx == 0 and tx < ST_NUM_C:
                    T.call_extern(
                        "void",
                        "ppu_stbl_i32_ptr",
                        T.access_ptr(state_i32[nxt_base + tx * CS], "w"),
                        0,
                    )
                if bx >= tok_ctas and tx < MAX_E_LOCAL:
                    sm_i32[tx] = 0
                T.sync_threads()

                my_peer = T.call_extern(
                    "uint64",
                    "ppu_load_peer_split",
                    T.access_ptr(sm[off_peers], "r"),
                    T.access_ptr(sm[off_peers + R], "r"),
                    rank,
                )
                did_any = T.alloc_var("int32", init=0)

                if bx >= tok_ctas:
                    did_any = 1
                    peer = (rank + (bx - tok_ctas)) & 15
                    pe_cnt = 40

                    tot_rt = num_tokens * topk
                    pi = T.alloc_var("int32", init=tx)
                    while pi < tot_rt:
                        pe = T.cast(phys_idx_flat[pi], "int32")
                        # Logical ID 16*i+r resides at slot i on rank r.
                        el = pe >> 4
                        if pe >= 0 and (pe & 15) == peer and el < pe_cnt:
                            loc = T.call_extern(
                                "int32",
                                "ppu_smem_add_i32",
                                T.access_ptr(sm_i32[el], "w"),
                                1,
                            )
                            dest = T.call_extern(
                                "uint64",
                                "ppu_load_peer_addr",
                                T.access_ptr(peers[0], "r"),
                                peer,
                            )
                            out_addr = sym_slot_b + T.cast(off_src_topk + (el * R + rank) * t_max + loc, "uint64") * T.uint64(4)
                            T.call_extern(
                                "void",
                                "ppu_stbl_u32",
                                dest + out_addr,
                                T.cast(((pi // 10) << 4) | (pi % 10), "uint32"),
                            )
                        pi = pi + threads
                    T.sync_threads()

                    if tx < pe_cnt:
                        p_base = T.call_extern(
                            "uint64",
                            "ppu_load_peer_split",
                            T.access_ptr(sm[off_peers], "r"),
                            T.access_ptr(sm[off_peers + R], "r"),
                            peer,
                        )
                        cnt_off = sym_slot_b + T.cast(off_recv_cnt + rank * MAX_E_LOCAL + tx, "uint64") * T.uint64(4)
                        T.call_extern(
                            "void",
                            "ppu_stbl_u32",
                            p_base + cnt_off,
                            T.cast(sm_i32[tx], "uint32"),
                        )
                else:
                    idx = T.alloc_var("int32", init=bx * n_warps + warp)
                    while idx < num_tokens * seg:
                        did_any = 1
                        qt = idx // seg
                        if idx % seg == 0 and lane < 10:
                            pe = T.cast(phys_idx[qt, lane], "int32")
                            local_weights[qt, lane] = T.if_then_else(
                                pe >= 0 and pe < e_phys_total,
                                in_weights[qt, lane],
                                T.float32(0),
                            )
                        q_addr = my_peer + sym_slot_b + T.cast(off_x_q + qt * (H // 4), "uint64") * T.uint64(4)
                        T.call_extern(
                            "void",
                            packer,
                            T.access_ptr(x_u32[qt, 0], "r"),
                            q_addr,
                            idx % seg,
                        )
                        idx = idx + tok_ctas * n_warps
                if did_any != 0:
                    T.call_extern("void", "ppu_wait_remote_stores")
                    T.call_extern("void", "ppu_warp_fence_sys_uncache")
                T.sync_threads()
                if tx == 0:
                    sm_i32[off_tmp] = T.call_extern(
                        "int32",
                        "ppu_gpu_add_acqrel_i32",
                        T.access_ptr(state_i32[st_base + C_DISP_DONE], "w"),
                        1,
                    )
                T.sync_threads()
                if sm_i32[off_tmp] == grid_x - 1:
                    if tx < R:
                        peer_r = (rank + tx) & 15
                        p_base = T.call_extern(
                            "uint64",
                            "ppu_load_peer_split",
                            T.access_ptr(sm[off_peers], "r"),
                            T.access_ptr(sm[off_peers + R], "r"),
                            peer_r,
                        )
                        T.call_extern(
                            "void",
                            "ppu_stbl_u32",
                            p_base
                            + T.cast(
                                (SYM_DISP_FLAG_OFF + rank * FLAG_STRIDE_U32) * 4,
                                "uint64",
                            ),
                            T.cast(ep, "uint32"),
                        )
                    if tx < R:
                        f_addr = my_peer + T.cast((SYM_DISP_FLAG_OFF + tx * FLAG_STRIDE_U32) * 4, "uint64")
                        while (
                            T.call_extern(
                                "int32",
                                "ppu_u32_lt",
                                T.call_extern("uint32", "ppu_ldbl_u32", f_addr),
                                T.cast(ep, "uint32"),
                            )
                            != 0
                        ):
                            pass
                    T.sync_threads()

                    for hidx in T.unroll((640 + threads - 1) // threads):
                        tid = tx + hidx * threads
                        if tid < 640:
                            e_l = tid // R
                            k_r = tid % R
                            sr = (k_r + rank) & 15
                            c_addr = my_peer + sym_slot_b + T.cast(off_recv_cnt + sr * MAX_E_LOCAL + e_l, "uint64") * T.uint64(4)
                            plan_sm[off_cnt + tid] = T.cast(T.call_extern("uint32", "ppu_ldbl_u32", c_addr), "int32")
                    T.sync_threads()

                    # All 40 local slots are visited exactly once across the warps.
                    for count_iter in T.unroll(40 // nw):
                        ew = warp + count_iter * nw
                        v0 = plan_sm[off_cnt + ew * R + lane % R]
                        p1 = T.call_extern("int32", "ppu_warp_scan_inc_i32", v0)
                        if lane < R:
                            exp_rank_prefix[ew, lane] = p1
                        if lane == R - 1:
                            exp_cnt[ew] = p1
                            plan_sm[off_ec + ew] = p1
                            if has_taken != 0 and p1 > 0:
                                T.call_extern(
                                    "int32",
                                    "ppu_gpu_add_rlx_i32",
                                    T.access_ptr(taken[ew], "w"),
                                    p1,
                                )

                    T.sync_threads()

                    # Balanced EP16 uses only 64-row tiles. Maximum rows including
                    # per-expert padding: 16*512*10+40*63 <= 85760.
                    first = (lane % 20) * 2
                    c0 = plan_sm[off_ec + first]
                    c1 = plan_sm[off_ec + first + 1]
                    n0 = (c0 + 63) // 64
                    n1 = (c1 + 63) // 64
                    prefix = T.call_extern("int32", "ppu_warp_scan_inc_i32", n0 + n1)
                    both = T.call_extern("int32", "ppu_shfl_i32", prefix, 19)
                    small = both & 65535
                    width = 64
                    if tx == 0:
                        # Immutable until the next dispatch on this stream. The
                        # return leader can advance ST_EPOCH before idle CTAs arrive.
                        state_i32[1] = ep
                        # Per-call tile counts share the epoch cache line.
                        state_i32[2] = small
                        state_i32[3] = 0
                        state_i32[st_base + C_N_BIG] = small
                        state_i32[st_base + C_N_TAIL] = 0
                    for order_iter in T.unroll(40 // nw):
                        worker = warp + order_iter * nw
                        ce = plan_sm[off_ec + worker]
                        packed = T.call_extern(
                            "int32",
                            "ppu_shfl_i32",
                            prefix - n1 - T.if_then_else((worker & 1) == 0, n0, 0),
                            worker // 2,
                        )
                        before = packed & 65535
                        position = T.alloc_var("int32", init=before)
                        position = T.call_extern("int32", "ts_order", c0, c1, worker, ce)
                        if lane == 0:
                            exp_base[worker] = before * width
                        j = T.alloc_var("int32", init=lane)
                        while j * width < ce:
                            tmap_big2[position + j, 0] = 0
                            tmap_big2[position + j, 1] = 0
                            tmap_big[position + j, 0] = worker
                            # Rebalance the final two tiles at an aligned row boundary.
                            # Preserve capacity and the MMA fragment count.
                            last = (ce - 1) // 64
                            rem = ce - last * 64
                            span = T.if_then_else(rem <= 32, 48, 64)
                            delta = T.if_then_else(last > 0 and j == last, 64 - span, 0)
                            height = T.if_then_else(j + 1 == last, span, T.min(64, ce - j * 64 + delta))
                            tmap_big[position + j, 1] = (before + j) * 64 - delta
                            tmap_big[position + j, 2] = height
                            j = j + 32

        return dispatch_tokens

    return build()
