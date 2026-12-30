# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build the peer dispatch, quantization and expert tile planner for EP16."""

# TileLang resolves local tensor shape annotations at decoration time.
from functools import lru_cache
from typing import NamedTuple

import tilelang
from tilelang.ppu import language as T

from .device import INTRINSICS, PACK_INPUT

R = 16
MAX_TOKENS = 512


class Geometry(NamedTuple):
    hidden: int
    intermediate: int
    local: int
    topk: int
    striped: bool = False

    @property
    def situ(self):
        return self.hidden == 2560

    @property
    def max_rows(self):
        # All routes may target one rank. Each expert can add one partial tile.
        return R * MAX_TOKENS * self.topk + 64 * self.local

    @property
    def input_offset(self):
        return SP_FC1 + 32 * (self.max_rows // 64)

    @property
    def state_words(self):
        return self.input_offset + 16 * (self.max_rows // 64)


DSV41 = Geometry(5120, 2304, 24, 6)

FLAG_STRIDE_U32 = 32
SYM_DISP_FLAG_OFF = 0
SYM_RET_FLAG_OFF = R * FLAG_STRIDE_U32
SYM_HEADER = 2 * R * FLAG_STRIDE_U32


def route_pitch(geometry):
    # All K slots may target one expert. Offset adjacent peer stripes
    # by one cache line to avoid identical low address bits.
    return MAX_TOKENS * geometry.topk + 32


def window_layout(geometry=DSV41):
    """Offsets in uint32 words within one epoch slot, followed by total bytes."""
    t_max, topk, e_slots, x_ranks = MAX_TOKENS, geometry.topk, geometry.local, 1
    H = geometry.hidden
    BLK128_SCALES = H // 128
    off_recv_cnt = 0  # [R, e_local] u32
    off_src_topk = ((off_recv_cnt + R * e_slots) + 31) & ~31  # [e_slots, R, route_pitch] u32
    off_x_s = ((off_src_topk + e_slots * R * route_pitch(geometry)) + 31) & ~31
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

# Additional SP workspace. One slot per FC1 column and four-row
# activation packet. Epoch tags let us reuse it without clearing each step.
SP_CONTROL = 96
SP_FC1 = ST_TOTAL + SP_CONTROL
SP_INPUT = DSV41.input_offset

C_DISP_DONE = 0 * CS
C_PACK_DONE = CS
C_PLAN_READY = 4 * CS
C_N_BIG = 2 * CS
C_N_TAIL = 3 * CS
C_FC2_DONE = 5 * CS
C_PROJECT_ROW = 10 * CS


@lru_cache(maxsize=4)
def build_dispatch(hw=0, public_input=True, geometry=DSV41):
    """Pack local inputs and have one CTA per peer publish route counts."""
    striped = geometry.striped
    experts = R * geometry.local
    pack = f"ts_public_input<{geometry.hidden}>"
    mode = 1 if hw else 2
    H, e_local, topk = geometry.hidden, geometry.local, geometry.topk
    pitch = route_pitch(geometry)
    t_max, min_blocks, nw, seg = MAX_TOKENS, 4, 8, 1 if geometry.situ else 5
    tok_ctas = ((20 if geometry.situ else 48) if public_input else 0) if hw else 112
    off_recv_cnt, off_src_topk, _, _, _, _, slot_stride, _ = window_layout(geometry)
    source = INTRINSICS + PACK_INPUT + f"\n// mask {hw}\n"
    max_tiles = geometry.max_rows // 64
    assert e_local % nw == 0
    off_ec = 0
    off_cnt = e_local * 2
    tot_sm = off_cnt + e_local * R + 8

    n_warps = nw
    threads = n_warps * 32
    grid_x = tok_ctas + R
    assert grid_x <= 39 * min_blocks, f"grid_x={grid_x} exceeds resident capacity {39 * min_blocks}"
    off_peers = e_local
    off_tmp = off_peers + R * 2
    sm_u32 = off_tmp + 8
    length = geometry.state_words

    @tilelang.jit(
        target={"kind": "ppu", "arch": "ppu_15"},
        execution_backend="hgrtc" if hw else "tvm_ffi",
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
            phys_idx_flat: T.Tensor((T_rt,), "int64"),
            in_weights: T.Tensor((T_dyn, topk), "float32"),
            local_weights: T.Tensor((t_max, topk), "float32"),
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((length,), "int32"),
            num_tokens: T.int32,
            mode_addr: T.int64,
            rank: T.int32,
            exp_cnt: T.Tensor((e_local,), "int32"),
            exp_base: T.Tensor((e_local + 1,), "int32"),
            exp_rank_prefix: T.Tensor((e_local, R), "int32"),
            tmap_big: T.Tensor((max_tiles, 3), "int32"),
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
                if bx == 0 and tx < SP_CONTROL:
                    state_i32[ST_TOTAL + tx] = 0
                if bx == 0 and tx == 0:
                    T.call_extern("void", "ppu_stbl_u32", T.cast(mode_addr, "uint64"), T.cast(mode, "uint32"))
                if bx == 0 and tx < ST_NUM_C:
                    T.call_extern(
                        "void",
                        "ppu_stbl_i32_ptr",
                        T.access_ptr(state_i32[nxt_base + tx * CS], "w"),
                        0,
                    )
                if bx >= tok_ctas and tx < e_local:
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

                if hw and not public_input:
                    wpos = bx * threads + tx
                    if wpos < num_tokens * topk:
                        wid = phys_idx_flat[wpos]
                        local_weights[wpos // topk, wpos % topk] = T.if_then_else(
                            wid >= 0 and wid < experts, in_weights[wpos // topk, wpos % topk], T.float32(0)
                        )
                if bx >= tok_ctas:
                    did_any = 1
                    peer = (rank + (bx - tok_ctas)) & 15
                    pe_cnt = e_local

                    tot_rt = num_tokens * topk
                    pi = T.alloc_var("int32", init=tx)
                    while pi < tot_rt:
                        raw = phys_idx_flat[pi]
                        pe = T.cast(T.if_then_else(raw >= 0 and raw < experts, raw, T.int64(-1)), "int32")
                        el = T.if_then_else(striped, pe // R, pe % e_local)
                        owner = T.if_then_else(striped, pe % R, pe // e_local)
                        if pe >= 0 and owner == peer:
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
                            out_addr = sym_slot_b + T.cast(off_src_topk + (el * R + rank) * pitch + loc, "uint64") * T.uint64(4)
                            T.call_extern(
                                "void",
                                "ppu_stbl_u32",
                                dest + out_addr,
                                T.cast(((pi // topk) << 4) | (pi % topk), "uint32"),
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
                        cnt_off = sym_slot_b + T.cast(off_recv_cnt + rank * e_local + tx, "uint64") * T.uint64(4)
                        T.call_extern(
                            "void",
                            "ppu_stbl_u32",
                            p_base + cnt_off,
                            T.cast(sm_i32[tx], "uint32"),
                        )
                elif not hw or public_input:
                    idx = T.alloc_var("int32", init=bx * n_warps + warp)
                    while idx < num_tokens * seg:
                        did_any = 1
                        qt = idx // seg
                        if idx % seg == 0 and lane < topk:
                            pe = phys_idx_flat[qt * topk + lane]
                            local_weights[qt, lane] = T.if_then_else(
                                pe >= 0 and pe < experts,
                                in_weights[qt, lane],
                                T.float32(0),
                            )
                        T.call_extern(
                            "void",
                            pack,
                            T.access_ptr(x_u32[qt, 0], "r"),
                            idx % seg,
                            qt,
                            T.access_ptr(state_i32[24], "r"),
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
                    if hw and not public_input:
                        if tx == 0:
                            while (
                                T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[st_base + C_PACK_DONE], "r"))
                                < num_tokens * 5
                            ):
                                pass
                        T.sync_threads()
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

                    for hidx in T.unroll(((e_local * R) + threads - 1) // threads):
                        tid = tx + hidx * threads
                        if tid < (e_local * R):
                            e_l = tid // R
                            k_r = tid % R
                            sr = (k_r + rank) & 15
                            c_addr = my_peer + sym_slot_b + T.cast(off_recv_cnt + sr * e_local + e_l, "uint64") * T.uint64(4)
                            plan_sm[off_cnt + tid] = T.cast(T.call_extern("uint32", "ppu_ldbl_u32", c_addr), "int32")
                    T.sync_threads()

                    # All local slots are visited exactly once across the warps.
                    for count_iter in T.unroll(e_local // nw):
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

                    # Prefix sum over pairs of local experts gives the 64-row ticket ranges.
                    first = (lane % (e_local // 2)) * 2
                    c0 = plan_sm[off_ec + first]
                    c1 = plan_sm[off_ec + first + 1]
                    n0 = (c0 + 63) // 64
                    n1 = (c1 + 63) // 64
                    prefix = T.call_extern("int32", "ppu_warp_scan_inc_i32", n0 + n1)
                    both = T.call_extern("int32", "ppu_shfl_i32", prefix, e_local // 2 - 1)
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
                    for order_iter in T.unroll(e_local // nw):
                        worker = warp + order_iter * nw
                        ce = plan_sm[off_ec + worker]
                        packed = T.call_extern(
                            "int32",
                            "ppu_shfl_i32",
                            prefix - n1 - T.if_then_else((worker & 1) == 0, n0, 0),
                            worker // 2,
                        )
                        before = packed & 65535
                        position = before
                        if lane == 0:
                            exp_base[worker] = before * width
                        j = T.alloc_var("int32", init=lane)
                        while j * width < ce:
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
                    if hw:
                        T.call_extern("void", "ppu_wait_remote_stores")
                        T.sync_threads()
                        if tx == 0:
                            T.call_extern("void", "ppu_gpu_st_rel_i32", T.access_ptr(state_i32[st_base + C_PLAN_READY], "w"), small + 1)

        return dispatch_tokens

    return build()
