"""TileScale (``tilelang.ppu``) EP64 Cross-Node MNNVL-64 W4A8 Decode MoE Engine (V10).

Verified 64-GPU (8 nodes x 8 ``ZW-M890P``) architecture:
  1. Zero-Spin Tiny-Grid SMEM-Histogram Pull Dispatch (``Disp LowT``, 1/5/9 CTAs for ``T<=4/16/32``)
     and Zero-Bottleneck Parallel Dispatch (``Disp V4``, 64 Token + 64 Peer-Count CTAs for ``T>32``).
  2. 1-CTA Parallel Warp-Scan Rank-Rotated Planner (``Bar1``): loads all ``e_local * 64`` counts in
     parallel, prefix-scans 1 warp/expert, and rotates source rank order ``sr = (k + rank) & 63`` to
     eliminate 64-to-1 MNNVL-64 pull/scatter incast.
  3. 236 GB/s Pipelined 512B Bulk Pull Gather (``Gath``) with scaled grids for ``T<=8``.
  4. Zero-Bloat Single-Loop ``FC1``+SwiGLU & ``FC2`` (main + optional early-exit tail): FP4-MMA
     dequant for ``BM <= 64`` (``T <= 64``) and 0-TC-cycle PRMT dequant for ``BM = 128`` (``T > 64``).
  5. Zero-Spill 2-Pass ``uint4`` Valid-Row ``MidQ V2`` (1955 GB/s HBM3e peak).
  6. K-Loop-Interleaved Persistent MNNVL-64 Scatter ``FC2`` (``fc2_pipelined``): hides 100% of
     deferred 512B posted remote stores behind the next tile's 18-step K-loop.
  7. High-Occupancy ``Combine V4`` with fused overlapped Shared Expert addition (``after_disp`` /
     ``before_disp`` range-optimal overlap) and arbitrary EPLB LUT (``E=384``, ``E=416`` mixed 7/6,
     ``E=448``, up to ``E=512``).
"""

# NOTE: Do NOT add `from __future__ import annotations` here — TileLang `@T.prim_func`
# evaluates closure tensor-shape annotations (`max_rows`, `t_max`, `topk`, `T_dyn`, etc.)
# at decoration time; PEP 563 stringified annotations resolve only module globals and fail.

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import tilelang
from tilelang.ppu import language as T
import torch

from .ep64_intrinsics import (
    DSV41_EP64_INTRINSICS,
    PASS_CFGS_GEMM_FAST,
    PASS_CFGS_LOW_REG,
    PPU_TARGET,
    jit_pass_configs,
    jit_target,
)
from .ep64_mnnvl_shmem import Mnnvl64SymmetricWindow
from .ep64_policy import Ep64RegimePolicy, select_ep64_regime
from .weights import MAX_E_PHYS, build_eplb_rank_eloc_lut
from .w4a4_intrinsics import MXFP4_SOURCE
from ..megamoe.config import ep64_mxfp4_max_rows

R = 64
H = 5120
I = 2304
TWO_I = 4608
TOPK = 6
HIGH_T_MAX = 512
MAIN_VERIFY_T_MAX = 1280
MTP_T_MAX = 1536
MAX_E_LOCAL = 16

NB_N_FC1_256 = TWO_I // 256  # 18
NB_K_FC1 = H // 128  # 40
NB_N_FC2_256 = H // 256  # 20
NB_K_FC2 = I // 128  # 18
BLK128_SCALES = H // 128  # 40

MAX_ROWS = 32768
MAX_TILES = 4096

# Compact double-buffered EP64 symmetric window (~208 MB/slot -> ~416 MB total = 0.28% of 144 GB HBM3e):
FLAG_STRIDE_U32 = 32  # 128B per rank (eliminates 64-way cache-line ping-pong)
SYM_DISP_FLAG_OFF = 0
SYM_RET_FLAG_OFF = R * FLAG_STRIDE_U32  # 2,048 u32
SYM_HEADER = 2 * R * FLAG_STRIDE_U32  # 4,096 u32 (16 KB)


def _ep64_sym_layout(
    t_max: int = HIGH_T_MAX,
    topk: int = TOPK,
    e_slots: int = MAX_E_LOCAL,
    pull_only: bool = False,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Compute per-slot u32 offsets and total symmetric-window bytes for ``(t_max, topk, e_slots)``.

    Returns ``(off_recv_cnt, off_src_topk, off_x_s, off_x_q, off_out, off_out_s, slot_stride, total_bytes)``.
    When ``pull_only=True``, each rank only stores its own quantized activations (``t_max`` rows
    instead of ``R * t_max``), shrinking Main ``1280`` from ~1.01 GB to ~178 MB and MTP ``1536``
    from ~1.14 GB to ~146 MB.
    """
    x_ranks = 1 if pull_only else R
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
    return off_recv_cnt, off_src_topk, off_x_s, off_x_q, off_out, off_out_s, slot_stride, total_bytes


def _ep64_max_rows(t_max: int = HIGH_T_MAX, topk: int = TOPK) -> int:
    if t_max <= HIGH_T_MAX and topk <= TOPK:
        return MAX_ROWS
    return 65536


def _ep64_max_tiles(max_rows: int = MAX_ROWS) -> int:
    if max_rows <= MAX_ROWS:
        return MAX_TILES
    return 8192


# Per-slot layout constants for default 40L main (t_max=512, topk=6, e_slots=16):
(
    EP64_OFF_RECV_CNT,
    EP64_OFF_SRC_TOPK,
    EP64_OFF_X_S,
    EP64_OFF_X_Q,
    EP64_OFF_OUT,
    EP64_OFF_OUT_S,
    EP64_SLOT_STRIDE,
    EP64_TOTAL_BYTES,
) = _ep64_sym_layout(HIGH_T_MAX, TOPK, MAX_E_LOCAL)
EP64_OUT_WORDS = HIGH_T_MAX * TOPK * (H // 2)  # 31.46 MB BF16 (or 15.7 MB FP8)
EP64_OUT_S_WORDS = HIGH_T_MAX * TOPK * BLK128_SCALES
EP64_TOTAL_WORDS = SYM_HEADER + 2 * EP64_SLOT_STRIDE

# Local GPU state counters (128B cache-line padded per counter):
CS = 32
ST_EPOCH = 0
ST_SLOT0 = 32
ST_NUM_C = 14
ST_SLOT1 = ST_SLOT0 + ST_NUM_C * CS
ST_TOTAL = ST_SLOT1 + ST_NUM_C * CS

C_DISP_DONE = 0 * CS
C_GATH_READY = 1 * CS
C_N_BIG = 2 * CS
C_N_TAIL = 3 * CS
C_M_PADDED = 4 * CS
C_FC2_DONE = 5 * CS
C_RET_READY = 6 * CS
C_COMB_DONE = 7 * CS
C_N_BIG2 = 8 * CS
C_N_TAIL2 = 9 * CS
C_FC1_Q = 10 * CS
C_SPLIT_ROW = 11 * CS
C_SPLIT_TILE = 12 * CS


@lru_cache(maxsize=32)
def compile_ep64_disp_lowt(
    q_ctas: int = 4,
    topk: int = TOPK,
    t_max: int = HIGH_T_MAX,
    e_slots: int = MAX_E_LOCAL,
    pull_only: bool = True,
):
    """V11 Zero-Spin Tiny-Grid (1 + q_ctas CTAs, q_ctas=0 -> 1 CTA) SMEM-Histogram Pull Dispatch for T <= 32."""
    assert 1 <= topk <= TOPK
    off_recv_cnt, off_src_topk, off_x_s, off_x_q, _, _, slot_stride, _ = _ep64_sym_layout(
        t_max,
        topk,
        e_slots,
        pull_only=pull_only,
    )
    n_warps = 4
    threads = n_warps * 32
    grid_x = 1 + q_ctas
    off_qsm = MAX_E_PHYS + 16
    sm_u32 = off_qsm + n_warps * (H // 2) + 16
    off_tmp = sm_u32 - 8

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(PASS_CFGS_LOW_REG))
    def build():
        T_dyn = T.symbolic("T_dyn")

        @T.prim_func
        def dsv41_ep64_disp_lowt(
            x_u32: T.Tensor((T_dyn, H // 2), "uint32"),
            phys_idx: T.Tensor((T_dyn, topk), "int64"),
            in_weights: T.Tensor((T_dyn, topk), "float32"),
            local_weights: T.Tensor((t_max, topk), "float32"),
            phys_lut: T.Tensor((MAX_E_PHYS,), "uint32"),
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            num_tokens: T.int32,
            e_phys_total: T.int32,
            rank: T.int32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(DSV41_EP64_INTRINSICS)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32

                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                nxt_base = T.if_then_else(slot == 0, ST_SLOT1, ST_SLOT0)
                sym_slot_b = (T.cast(SYM_HEADER, "uint64") + T.cast(slot, "uint64") * T.cast(slot_stride, "uint64")) * T.uint64(4)
                my_peer = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), rank)

                sm = T.alloc_shared((sm_u32,), "uint32")
                sm_i32 = T.view(sm, (sm_u32,), "int32")

                if bx == 0:
                    if tx < ST_NUM_C:
                        T.call_extern("void", "ppu_stbl_i32_ptr", T.access_ptr(state_i32[nxt_base + tx * CS], "w"), 0)
                    zi = T.alloc_var("int32", init=tx)
                    while zi < e_phys_total:
                        sm_i32[zi] = 0
                        zi = zi + threads
                    T.sync_threads()

                    tot_rt = num_tokens * topk
                    pi = T.alloc_var("int32", init=tx)
                    while pi < tot_rt:
                        t_i = pi // topk
                        k_i = pi % topk
                        pe = T.cast(phys_idx[t_i, k_i], "int32")
                        is_ok = pe >= 0 and pe < e_phys_total
                        local_weights[t_i, k_i] = T.if_then_else(is_ok, in_weights[t_i, k_i], T.float32(0))
                        if is_ok:
                            sl = T.call_extern("int32", "ppu_smem_add_i32", T.access_ptr(sm_i32[pe], "w"), 1)
                            lv = T.call_extern("uint32", "ppu_ld_nc_u32_ptr", T.access_ptr(phys_lut[pe], "r"))
                            dr = T.cast((lv >> T.uint32(8)) & T.uint32(63), "int32")
                            e_loc = T.cast(lv & T.uint32(255), "int32")
                            p_base_rt = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), dr)
                            dst_rt = sym_slot_b + T.cast(off_src_topk + (e_loc * R + rank) * t_max + sl, "uint64") * T.uint64(4)
                            T.call_extern("void", "ppu_stbl_u32", p_base_rt + dst_rt, T.cast((t_i << 4) | k_i, "uint32"))
                        pi = pi + threads
                    T.sync_threads()

                    rot_stride = T.if_then_else(e_phys_total >= R, e_phys_total // R, 1)
                    rot_e = (rank * rot_stride) % e_phys_total
                    ci = T.alloc_var("int32", init=tx)
                    while ci < e_phys_total:
                        pe_raw = ci + rot_e
                        pe_c = T.if_then_else(pe_raw >= e_phys_total, pe_raw - e_phys_total, pe_raw)
                        lv_c = T.call_extern("uint32", "ppu_ld_nc_u32_ptr", T.access_ptr(phys_lut[pe_c], "r"))
                        dr_c = T.cast((lv_c >> T.uint32(8)) & T.uint32(63), "int32")
                        el_c = T.cast(lv_c & T.uint32(255), "int32")
                        p_base_c = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), dr_c)
                        cnt_off = sym_slot_b + T.cast(off_recv_cnt + rank * MAX_E_LOCAL + el_c, "uint64") * T.uint64(4)
                        T.call_extern("void", "ppu_stbl_u32", p_base_c + cnt_off, T.cast(sm_i32[pe_c], "uint32"))
                        ci = ci + threads

                    if q_ctas == 0:
                        p4 = T.alloc_local((4,), "uint32")
                        q4 = T.alloc_local((4,), "uint32")
                        tok = T.alloc_var("int32", init=warp)
                        while tok < num_tokens:
                            amax = T.alloc_var("float32", init=T.float32(0))
                            sm_wb = off_qsm + warp * (H // 2)
                            for ch in T.serial(20):
                                u_off = ch * 128 + lane * 4
                                T.call_extern("void", "ppu_ld_nc_v4_ptr", T.access_ptr(x_u32[tok, u_off], "r"), T.access_ptr(p4[0], "w"))
                                for j in T.unroll(4):
                                    wv_j = p4[j]
                                    sm[sm_wb + u_off + j] = wv_j
                                    f0 = T.call_extern("float32", "ppu_bf16_lo_to_f32", wv_j)
                                    f1 = T.call_extern("float32", "ppu_bf16_hi_to_f32", wv_j)
                                    amax = T.max(amax, T.max(T.abs(f0), T.abs(f1)))
                            tok_amax = T.call_extern("float32", "ppu_warp_max_abs_f32", amax)
                            tok_s = T.max(tok_amax, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                            inv_s = T.float32(1.0) / tok_s
                            row_q_b = (
                                my_peer
                                + sym_slot_b
                                + T.cast(off_x_q + ((0 if pull_only else rank * t_max) + tok) * (H // 4), "uint64") * T.uint64(4)
                            )
                            row_s_b = (
                                my_peer + sym_slot_b + T.cast(off_x_s + (0 if pull_only else rank * t_max) + tok, "uint64") * T.uint64(4)
                            )
                            if lane == 0:
                                T.call_extern("void", "ppu_stbl_f32", row_s_b, tok_s)
                            for wv in T.unroll(10):
                                for j4 in T.unroll(4):
                                    u_off = (wv * 4 + j4) * 64 + lane * 2
                                    w0 = sm[sm_wb + u_off]
                                    w1 = sm[sm_wb + u_off + 1]
                                    q4[j4] = T.call_extern(
                                        "uint32",
                                        "ppu_pack_e4m3x4_s",
                                        T.call_extern("float32", "ppu_bf16_lo_to_f32", w0),
                                        T.call_extern("float32", "ppu_bf16_hi_to_f32", w0),
                                        T.call_extern("float32", "ppu_bf16_lo_to_f32", w1),
                                        T.call_extern("float32", "ppu_bf16_hi_to_f32", w1),
                                        inv_s,
                                    )
                                T.call_extern(
                                    "void", "ppu_st_bulk_soa_peer_512b", row_q_b + T.cast(wv * 512, "uint64"), 1, q4[0], q4[1], q4[2], q4[3]
                                )
                            tok = tok + n_warps

                    T.call_extern("void", "ppu_wait_remote_stores")
                    T.call_extern("void", "ppu_warp_fence_sys_uncache")
                else:
                    p4 = T.alloc_local((4,), "uint32")
                    q4 = T.alloc_local((4,), "uint32")
                    tok = T.alloc_var("int32", init=(bx - 1) * n_warps + warp)
                    did_q = T.alloc_var("int32", init=0)
                    while tok < num_tokens:
                        did_q = 1
                        amax = T.alloc_var("float32", init=T.float32(0))
                        sm_wb = off_qsm + warp * (H // 2)
                        for ch in T.serial(20):
                            u_off = ch * 128 + lane * 4
                            T.call_extern("void", "ppu_ld_nc_v4_ptr", T.access_ptr(x_u32[tok, u_off], "r"), T.access_ptr(p4[0], "w"))
                            for j in T.unroll(4):
                                wv_j = p4[j]
                                sm[sm_wb + u_off + j] = wv_j
                                f0 = T.call_extern("float32", "ppu_bf16_lo_to_f32", wv_j)
                                f1 = T.call_extern("float32", "ppu_bf16_hi_to_f32", wv_j)
                                amax = T.max(amax, T.max(T.abs(f0), T.abs(f1)))
                        tok_amax = T.call_extern("float32", "ppu_warp_max_abs_f32", amax)
                        tok_s = T.max(tok_amax, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                        inv_s = T.float32(1.0) / tok_s
                        row_q_b = (
                            my_peer
                            + sym_slot_b
                            + T.cast(off_x_q + ((0 if pull_only else rank * t_max) + tok) * (H // 4), "uint64") * T.uint64(4)
                        )
                        row_s_b = my_peer + sym_slot_b + T.cast(off_x_s + (0 if pull_only else rank * t_max) + tok, "uint64") * T.uint64(4)
                        if lane == 0:
                            T.call_extern("void", "ppu_stbl_f32", row_s_b, tok_s)
                        for wv in T.unroll(10):
                            for j4 in T.unroll(4):
                                u_off = (wv * 4 + j4) * 64 + lane * 2
                                w0 = sm[sm_wb + u_off]
                                w1 = sm[sm_wb + u_off + 1]
                                q4[j4] = T.call_extern(
                                    "uint32",
                                    "ppu_pack_e4m3x4_s",
                                    T.call_extern("float32", "ppu_bf16_lo_to_f32", w0),
                                    T.call_extern("float32", "ppu_bf16_hi_to_f32", w0),
                                    T.call_extern("float32", "ppu_bf16_lo_to_f32", w1),
                                    T.call_extern("float32", "ppu_bf16_hi_to_f32", w1),
                                    inv_s,
                                )
                            T.call_extern(
                                "void", "ppu_st_bulk_soa_peer_512b", row_q_b + T.cast(wv * 512, "uint64"), 1, q4[0], q4[1], q4[2], q4[3]
                            )
                        tok = tok + q_ctas * n_warps
                    if did_q != 0:
                        T.call_extern("void", "ppu_wait_local_stores")
                        T.call_extern("void", "ppu_warp_fence_sys_uncache")

                T.sync_threads()
                if q_ctas == 0:
                    if tx < R:
                        peer_r = (rank + tx) & 63
                        p_base = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), peer_r)
                        T.call_extern(
                            "void",
                            "ppu_stbl_u32",
                            p_base + T.cast((SYM_DISP_FLAG_OFF + rank * FLAG_STRIDE_U32) * 4, "uint64"),
                            T.cast(ep, "uint32"),
                        )
                else:
                    if tx == 0:
                        sm_i32[off_tmp] = T.call_extern(
                            "int32", "ppu_gpu_add_acqrel_i32", T.access_ptr(state_i32[st_base + C_DISP_DONE], "w"), 1
                        )
                    T.sync_threads()
                    if sm_i32[off_tmp] == grid_x - 1:  # noqa: SIM102 - preserve nested DSL predicates
                        if tx < R:
                            peer_r = (rank + tx) & 63
                            p_base = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), peer_r)
                            T.call_extern(
                                "void",
                                "ppu_stbl_u32",
                                p_base + T.cast((SYM_DISP_FLAG_OFF + rank * FLAG_STRIDE_U32) * 4, "uint64"),
                                T.cast(ep, "uint32"),
                            )

        return dsv41_ep64_disp_lowt

    return build()


@lru_cache(maxsize=64)
def compile_ep64_disp_v4(
    pull_mode: bool = True,
    tok_ctas: int = 64,
    min_blocks: int = 4,
    topk: int = TOPK,
    t_max: int = HIGH_T_MAX,
    e_slots: int = MAX_E_LOCAL,
    pull_only: bool = True,
    route_amax: bool = False,
    mxfp4: bool = False,
    split_mxfp4: bool = False,
):
    """V11 Zero-Bottleneck Parallel EP64 Dispatch (tok_ctas Token CTAs + 64 Peer-Count CTAs, SMEM peer cache, flat 1D peer scan)."""
    assert 1 <= topk <= TOPK
    source = DSV41_EP64_INTRINSICS + (MXFP4_SOURCE if mxfp4 else "")
    assert not mxfp4 or (pull_only and pull_mode)
    assert not split_mxfp4 or mxfp4
    assert not route_amax or (not mxfp4 and pull_mode and t_max <= 4096)
    if not pull_mode:
        assert not pull_only, "push dispatch requires pull_only=False symmetric window"
    off_recv_cnt, off_src_topk, off_x_s, off_x_q, _, _, slot_stride, _ = _ep64_sym_layout(
        t_max,
        topk,
        e_slots,
        pull_only=pull_only,
    )
    n_warps = 4
    threads = n_warps * 32
    grid_x = tok_ctas + R
    assert grid_x <= 39 * min_blocks, f"grid_x={grid_x} exceeds resident capacity {39 * min_blocks}"
    off_peers = MAX_E_LOCAL if mxfp4 else (max(n_warps * (H // 2), MAX_E_LOCAL) + 1) & ~1
    off_tmp = off_peers + R * 2
    sm_u32 = off_tmp + 8

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(PASS_CFGS_LOW_REG))
    def build():
        T_dyn = T.symbolic("T_dyn")
        T_rt = T.symbolic("T_rt")

        @T.prim_func
        def dsv41_ep64_disp_v4(
            x_u32: T.Tensor((T_dyn, H // 2), "uint32"),
            phys_idx: T.Tensor((T_dyn, topk), "int64"),
            phys_idx_flat: T.Tensor((T_rt,), "int64"),
            in_weights: T.Tensor((T_dyn, topk), "float32"),
            local_weights: T.Tensor((t_max, topk), "float32"),
            phys_lut: T.Tensor((MAX_E_PHYS,), "uint32"),
            rank_phys_range: T.Tensor((R, 2), "int32"),
            local_exp_cnt: T.Tensor((MAX_E_PHYS,), "int32"),
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            num_tokens: T.int32,
            e_phys_total: T.int32,
            rank: T.int32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(source)
                T.attr(None, "tl.min_blocks_per_sm", min_blocks)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32

                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                nxt_base = T.if_then_else(slot == 0, ST_SLOT1, ST_SLOT0)
                sym_slot_b = (T.cast(SYM_HEADER, "uint64") + T.cast(slot, "uint64") * T.cast(slot_stride, "uint64")) * T.uint64(4)

                sm = T.alloc_shared((sm_u32,), "uint32")
                sm_i32 = T.view(sm, (sm_u32,), "int32")
                if tx < R:
                    T.call_extern(
                        "void",
                        "ppu_store_peer_split",
                        T.access_ptr(sm[off_peers], "w"),
                        T.access_ptr(sm[off_peers + R], "w"),
                        tx,
                        T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), tx),
                    )
                if bx == 0 and tx < ST_NUM_C:
                    T.call_extern("void", "ppu_stbl_i32_ptr", T.access_ptr(state_i32[nxt_base + tx * CS], "w"), 0)
                if bx >= tok_ctas and tx < MAX_E_LOCAL:
                    sm_i32[tx] = 0
                T.sync_threads()

                my_peer = T.call_extern(
                    "uint64", "ppu_load_peer_split", T.access_ptr(sm[off_peers], "r"), T.access_ptr(sm[off_peers + R], "r"), rank
                )
                did_any = T.alloc_var("int32", init=0)

                if bx >= tok_ctas:
                    did_any = 1
                    peer = (rank + (bx - tok_ctas)) & 63
                    pe_start = rank_phys_range[peer, 0]
                    pe_cnt = rank_phys_range[peer, 1]

                    tot_rt = num_tokens * topk
                    pi = T.alloc_var("int32", init=tx)
                    while pi < tot_rt:
                        pe = T.cast(phys_idx_flat[pi], "int32")
                        el = pe - pe_start
                        if el >= 0 and el < pe_cnt:
                            T.call_extern("int32", "ppu_smem_add_i32", T.access_ptr(sm_i32[el], "w"), 1)
                        pi = pi + threads
                    T.sync_threads()

                    if tx < pe_cnt:
                        p_base = T.call_extern(
                            "uint64", "ppu_load_peer_split", T.access_ptr(sm[off_peers], "r"), T.access_ptr(sm[off_peers + R], "r"), peer
                        )
                        cnt_off = sym_slot_b + T.cast(off_recv_cnt + rank * MAX_E_LOCAL + tx, "uint64") * T.uint64(4)
                        T.call_extern("void", "ppu_stbl_u32", p_base + cnt_off, T.cast(sm_i32[tx], "uint32"))
                else:
                    p4 = T.alloc_local((4,), "uint32")
                    q4 = T.alloc_local((4,), "uint32")
                    tok = T.alloc_var("int32", init=bx * n_warps + warp)
                    while tok < num_tokens:
                        did_any = 1
                        route_dst = T.alloc_var("uint64", init=T.uint64(0))
                        lo_bit = T.alloc_var("uint32", init=T.uint32(0))
                        hi_bit = T.alloc_var("uint32", init=T.uint32(0))
                        if lane < topk:
                            pe = T.cast(phys_idx[tok, lane], "int32")
                            is_ok = pe >= 0 and pe < e_phys_total
                            local_weights[tok, lane] = T.if_then_else(is_ok, in_weights[tok, lane], T.float32(0))
                            if is_ok:
                                sl = T.call_extern("int32", "ppu_gpu_add_rlx_i32", T.access_ptr(local_exp_cnt[pe], "w"), 1)
                                lv = T.call_extern("uint32", "ppu_ld_nc_u32_ptr", T.access_ptr(phys_lut[pe], "r"))
                                dr = T.cast((lv >> T.uint32(8)) & T.uint32(63), "int32")
                                e_loc = T.cast(lv & T.uint32(255), "int32")
                                p_base_rt = T.call_extern(
                                    "uint64",
                                    "ppu_load_peer_split",
                                    T.access_ptr(sm[off_peers], "r"),
                                    T.access_ptr(sm[off_peers + R], "r"),
                                    dr,
                                )
                                dst_rt = sym_slot_b + T.cast(off_src_topk + (e_loc * R + rank) * t_max + sl, "uint64") * T.uint64(4)
                                if route_amax:
                                    route_dst = p_base_rt + dst_rt
                                else:
                                    T.call_extern("void", "ppu_stbl_u32", p_base_rt + dst_rt, T.cast((tok << 4) | lane, "uint32"))
                                if not pull_mode:
                                    rel = (dr - rank) & 63
                                    if rel < 32:
                                        lo_bit = T.uint32(1) << T.cast(rel, "uint32")
                                    else:
                                        hi_bit = T.uint32(1) << T.cast(rel - 32, "uint32")

                        if mxfp4:
                            if not split_mxfp4:
                                row_q_b = my_peer + sym_slot_b + T.cast(off_x_q + tok * (H // 4), "uint64") * T.uint64(4)
                                T.call_extern("void", "ts_pack_input<1>", T.access_ptr(x_u32[tok, 0], "r"), row_q_b, 0)
                        elif pull_mode:
                            amax = T.alloc_var("float32", init=T.float32(0))
                            sm_wb = warp * (H // 2)
                            for ch in T.serial(20):
                                u_off = ch * 128 + lane * 4
                                T.call_extern("void", "ppu_ld_nc_v4_ptr", T.access_ptr(x_u32[tok, u_off], "r"), T.access_ptr(p4[0], "w"))
                                for j in T.unroll(4):
                                    wv_j = p4[j]
                                    sm[sm_wb + u_off + j] = wv_j
                                    f0 = T.call_extern("float32", "ppu_bf16_lo_to_f32", wv_j)
                                    f1 = T.call_extern("float32", "ppu_bf16_hi_to_f32", wv_j)
                                    amax = T.max(amax, T.max(T.abs(f0), T.abs(f1)))
                            tok_amax = T.call_extern("float32", "ppu_warp_max_abs_f32", amax)
                            tok_s = T.max(tok_amax, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                            inv_s = T.float32(1.0) / tok_s
                            row_q_b = (
                                my_peer
                                + sym_slot_b
                                + T.cast(off_x_q + ((0 if pull_only else rank * t_max) + tok) * (H // 4), "uint64") * T.uint64(4)
                            )
                            row_s_b = (
                                my_peer + sym_slot_b + T.cast(off_x_s + (0 if pull_only else rank * t_max) + tok, "uint64") * T.uint64(4)
                            )
                            if route_amax:
                                # Before the floor and reciprocal, amax is exactly a BF16 input magnitude.
                                # Low 16 bits hold up to 4096 token IDs and 16 route slots.
                                if route_dst != T.uint64(0):
                                    route = T.cast((tok << 4) | lane, "uint32")
                                    hi = T.reinterpret("uint32", tok_amax) & T.uint32(0xFFFF0000)
                                    T.call_extern("void", "ppu_stbl_u32", route_dst, hi | route)
                            elif lane == 0:
                                T.call_extern("void", "ppu_stbl_f32", row_s_b, tok_s)
                            for wv in T.unroll(10):
                                for j4 in T.unroll(4):
                                    u_off = (wv * 4 + j4) * 64 + lane * 2
                                    w0 = sm[sm_wb + u_off]
                                    w1 = sm[sm_wb + u_off + 1]
                                    q4[j4] = T.call_extern(
                                        "uint32",
                                        "ppu_pack_e4m3x4_s",
                                        T.call_extern("float32", "ppu_bf16_lo_to_f32", w0),
                                        T.call_extern("float32", "ppu_bf16_hi_to_f32", w0),
                                        T.call_extern("float32", "ppu_bf16_lo_to_f32", w1),
                                        T.call_extern("float32", "ppu_bf16_hi_to_f32", w1),
                                        inv_s,
                                    )
                                T.call_extern(
                                    "void", "ppu_st_bulk_soa_peer_512b", row_q_b + T.cast(wv * 512, "uint64"), 1, q4[0], q4[1], q4[2], q4[3]
                                )
                        else:
                            lo_m = T.alloc_var("uint32", init=lo_bit)
                            hi_m = T.alloc_var("uint32", init=hi_bit)
                            for sh_m in T.unroll(3):
                                lo_m = lo_m | T.call_extern("uint32", "ppu_shfl_xor_u32", lo_m, 4 >> sh_m)
                                hi_m = hi_m | T.call_extern("uint32", "ppu_shfl_xor_u32", hi_m, 4 >> sh_m)
                            lo_m = T.call_extern("uint32", "ppu_shfl_u32", lo_m, 0)
                            hi_m = T.call_extern("uint32", "ppu_shfl_u32", hi_m, 0)
                            if (lo_m | hi_m) != T.uint32(0):
                                amax = T.alloc_var("float32", init=T.float32(0))
                                sm_wb = warp * (H // 2)
                                for ch in T.serial(20):
                                    u_off = ch * 128 + lane * 4
                                    T.call_extern(
                                        "void", "ppu_ld_nc_v4_ptr", T.access_ptr(x_u32[tok, u_off], "r"), T.access_ptr(p4[0], "w")
                                    )
                                    for j in T.unroll(4):
                                        wv_j = p4[j]
                                        sm[sm_wb + u_off + j] = wv_j
                                        f0 = T.call_extern("float32", "ppu_bf16_lo_to_f32", wv_j)
                                        f1 = T.call_extern("float32", "ppu_bf16_hi_to_f32", wv_j)
                                        amax = T.max(amax, T.max(T.abs(f0), T.abs(f1)))
                                tok_amax = T.call_extern("float32", "ppu_warp_max_abs_f32", amax)
                                tok_s = T.max(tok_amax, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                                inv_s = T.float32(1.0) / tok_s
                                row_q_b = sym_slot_b + T.cast(off_x_q + (rank * t_max + tok) * (H // 4), "uint64") * T.uint64(4)
                                row_s_b = sym_slot_b + T.cast(off_x_s + rank * t_max + tok, "uint64") * T.uint64(4)
                                if lane == 0:
                                    m_lo = T.alloc_var("uint32", init=lo_m)
                                    while m_lo != T.uint32(0):
                                        pr_s = (rank + T.call_extern("int32", "ppu_ctz_u32", m_lo)) & 63
                                        m_lo = m_lo & (m_lo - T.uint32(1))
                                        p_base_s = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), pr_s)
                                        T.call_extern("void", "ppu_stbl_f32", p_base_s + row_s_b, tok_s)
                                    m_hi = T.alloc_var("uint32", init=hi_m)
                                    while m_hi != T.uint32(0):
                                        pr_s = (rank + 32 + T.call_extern("int32", "ppu_ctz_u32", m_hi)) & 63
                                        m_hi = m_hi & (m_hi - T.uint32(1))
                                        p_base_s = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), pr_s)
                                        T.call_extern("void", "ppu_stbl_f32", p_base_s + row_s_b, tok_s)
                                for wv in T.unroll(10):
                                    for j4 in T.unroll(4):
                                        u_off = (wv * 4 + j4) * 64 + lane * 2
                                        w0 = sm[sm_wb + u_off]
                                        w1 = sm[sm_wb + u_off + 1]
                                        q4[j4] = T.call_extern(
                                            "uint32",
                                            "ppu_pack_e4m3x4_s",
                                            T.call_extern("float32", "ppu_bf16_lo_to_f32", w0),
                                            T.call_extern("float32", "ppu_bf16_hi_to_f32", w0),
                                            T.call_extern("float32", "ppu_bf16_lo_to_f32", w1),
                                            T.call_extern("float32", "ppu_bf16_hi_to_f32", w1),
                                            inv_s,
                                        )
                                    m0 = T.alloc_var("uint32", init=lo_m)
                                    while m0 != T.uint32(0):
                                        pr = (rank + T.call_extern("int32", "ppu_ctz_u32", m0)) & 63
                                        m0 = m0 & (m0 - T.uint32(1))
                                        p_base = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), pr)
                                        is_loc = T.if_then_else(pr == rank, 1, 0)
                                        T.call_extern(
                                            "void",
                                            "ppu_st_bulk_soa_peer_512b",
                                            p_base + row_q_b + T.cast(wv * 512, "uint64"),
                                            is_loc,
                                            q4[0],
                                            q4[1],
                                            q4[2],
                                            q4[3],
                                        )
                                    m1 = T.alloc_var("uint32", init=hi_m)
                                    while m1 != T.uint32(0):
                                        pr = (rank + 32 + T.call_extern("int32", "ppu_ctz_u32", m1)) & 63
                                        m1 = m1 & (m1 - T.uint32(1))
                                        p_base = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), pr)
                                        is_loc = T.if_then_else(pr == rank, 1, 0)
                                        T.call_extern(
                                            "void",
                                            "ppu_st_bulk_soa_peer_512b",
                                            p_base + row_q_b + T.cast(wv * 512, "uint64"),
                                            is_loc,
                                            q4[0],
                                            q4[1],
                                            q4[2],
                                            q4[3],
                                        )
                        tok = tok + tok_ctas * n_warps

                    if split_mxfp4:
                        # Only token CTAs participate. Each warp owns two of the ten
                        # chunks, and joins the existing dispatch publication fence.
                        idx = T.alloc_var("int32", init=bx * n_warps + warp)
                        while idx < num_tokens * 5:
                            did_any = 1
                            qt = idx // 5
                            q_addr = my_peer + sym_slot_b + T.cast(off_x_q + qt * (H // 4), "uint64") * T.uint64(4)
                            T.call_extern("void", "ts_pack_input<5>", T.access_ptr(x_u32[qt, 0], "r"), q_addr, idx % 5)
                            idx = idx + tok_ctas * n_warps

                if did_any != 0:
                    T.call_extern("void", "ppu_wait_remote_stores")
                    T.call_extern("void", "ppu_warp_fence_sys_uncache")
                T.sync_threads()
                if tx == 0:
                    sm_i32[off_tmp] = T.call_extern(
                        "int32", "ppu_gpu_add_acqrel_i32", T.access_ptr(state_i32[st_base + C_DISP_DONE], "w"), 1
                    )
                T.sync_threads()
                if sm_i32[off_tmp] == grid_x - 1:
                    ci = T.alloc_var("int32", init=tx)
                    while ci < e_phys_total:
                        local_exp_cnt[ci] = 0
                        ci = ci + threads
                    if tx < R:
                        peer_r = (rank + tx) & 63
                        p_base = T.call_extern(
                            "uint64", "ppu_load_peer_split", T.access_ptr(sm[off_peers], "r"), T.access_ptr(sm[off_peers + R], "r"), peer_r
                        )
                        T.call_extern(
                            "void",
                            "ppu_stbl_u32",
                            p_base + T.cast((SYM_DISP_FLAG_OFF + rank * FLAG_STRIDE_U32) * 4, "uint64"),
                            T.cast(ep, "uint32"),
                        )

        return dsv41_ep64_disp_v4

    return build()


@lru_cache(maxsize=64)
def compile_ep64_disp_barrier_plan(
    big_bm: int = 128,
    tail_bm: int = 64,
    fc2_big_bm: int = 128,
    fc2_tail_bm: int = 64,
    e_local: int = 6,
    topk: int = TOPK,
    t_max: int = HIGH_T_MAX,
    e_slots: int = MAX_E_LOCAL,
    max_tiles: int = MAX_TILES,
    pull_only: bool = True,
    fc1_tile_limit: int = 0,
    gather_head: int = 0,
    order_fc2: bool = False,
    parallel_uniform: bool = False,
):
    """Dedicated 1-CTA (<<<1, 256>>>) 64-Rank Arrival Barrier + Parallel Warp-Scan Rank-Rotated Planner."""
    assert 1 <= e_local <= MAX_E_LOCAL
    if parallel_uniform:
        assert big_bm == tail_bm == fc2_big_bm == fc2_tail_bm and e_local <= 8
        assert not (fc1_tile_limit or order_fc2)
    assert not gather_head or (0 < gather_head < max_tiles and (fc1_tile_limit > 0 or tail_bm == big_bm))
    assert not fc1_tile_limit or (fc1_tile_limit > 0 and tail_bm < big_bm)
    assert big_bm % 16 == 0 and 16 <= big_bm <= 176
    assert tail_bm % 16 == 0 and 16 <= tail_bm <= big_bm
    assert fc2_big_bm % 16 == 0 and 16 <= fc2_big_bm <= 176
    assert fc2_tail_bm % 16 == 0 and 16 <= fc2_tail_bm <= fc2_big_bm
    off_recv_cnt, _, _, _, _, _, slot_stride, _ = _ep64_sym_layout(t_max, topk, e_slots, pull_only=pull_only)
    off_ec = 0
    off_ord = MAX_E_LOCAL
    off_cnt = MAX_E_LOCAL * 2
    tot_sm = off_cnt + e_local * R + 8

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(PASS_CFGS_LOW_REG))
    def build():
        @T.prim_func
        def dsv41_ep64_disp_barrier_plan(
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            exp_cnt: T.Tensor((e_local,), "int32"),
            exp_base: T.Tensor((e_local + 1,), "int32"),
            exp_rank_prefix: T.Tensor((e_local, R), "int32"),
            tmap_big: T.Tensor((max_tiles, 3), "int32"),
            tmap_tail: T.Tensor((max_tiles, 3), "int32"),
            tmap_big2: T.Tensor((max_tiles, 3), "int32"),
            tmap_tail2: T.Tensor((max_tiles, 3), "int32"),
            taken: T.Tensor((e_local,), "int32"),
            rank: T.int32,
            has_taken: T.int32,
        ):
            with T.Kernel(1, threads=256) as _bx:
                T.import_source(DSV41_EP64_INTRINSICS)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32

                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                sym_slot_b = (T.cast(SYM_HEADER, "uint64") + T.cast(slot, "uint64") * T.cast(slot_stride, "uint64")) * T.uint64(4)
                my_peer = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), rank)

                sm_i32 = T.alloc_shared((tot_sm,), "int32")

                if tx < R:
                    f_addr = my_peer + T.cast((SYM_DISP_FLAG_OFF + tx * FLAG_STRIDE_U32) * 4, "uint64")
                    while T.call_extern("int32", "ppu_u32_lt", T.call_extern("uint32", "ppu_ldbl_u32", f_addr), T.cast(ep, "uint32")) != 0:
                        pass
                T.sync_threads()

                tot_pairs = e_local * R
                tid = T.alloc_var("int32", init=tx)
                while tid < tot_pairs:
                    e_l = tid // R
                    k_r = tid % R
                    sr = (k_r + rank) & 63
                    c_addr = my_peer + sym_slot_b + T.cast(off_recv_cnt + sr * MAX_E_LOCAL + e_l, "uint64") * T.uint64(4)
                    sm_i32[off_cnt + tid] = T.cast(T.call_extern("uint32", "ppu_ldbl_u32", c_addr), "int32")
                    tid = tid + 256
                T.sync_threads()

                ew = T.alloc_var("int32", init=warp)
                while ew < e_local:
                    v0 = sm_i32[off_cnt + ew * R + lane]
                    p0 = T.call_extern("int32", "ppu_warp_scan_inc_i32", v0)
                    exp_rank_prefix[ew, lane] = p0
                    carry = T.call_extern("int32", "ppu_shfl_i32", p0, 31)
                    v1 = sm_i32[off_cnt + ew * R + 32 + lane]
                    p1 = T.call_extern("int32", "ppu_warp_scan_inc_i32", v1) + carry
                    exp_rank_prefix[ew, 32 + lane] = p1
                    if lane == 31:
                        exp_cnt[ew] = p1
                        sm_i32[off_ec + ew] = p1
                        sm_i32[off_ord + ew] = ew
                        if has_taken != 0 and p1 > 0:
                            T.call_extern("int32", "ppu_gpu_add_rlx_i32", T.access_ptr(taken[ew], "w"), p1)
                    ew = ew + 8
                T.sync_threads()

                if parallel_uniform:
                    # Uniform M tiles. One warp per expert emits both queues.
                    # BM is shared by FC1 and FC2, including partially filled tails.
                    if warp < e_local:
                        ce = sm_i32[off_ec + warp]
                        before = T.alloc_var("int32", init=0)
                        larger = T.alloc_var("int32", init=0)
                        total = T.alloc_var("int32", init=0)
                        for other in T.unroll(e_local):
                            rows = sm_i32[off_ec + other]
                            nt = (rows + big_bm - 1) // big_bm
                            total = total + nt
                            if other < warp:
                                before = before + nt
                            if rows > ce or (rows == ce and other < warp):
                                larger = larger + nt
                        if lane == 0:
                            exp_base[warp] = before * big_bm
                            if warp == 0:
                                exp_base[e_local] = total * big_bm
                                state_i32[st_base + C_N_BIG] = total
                                state_i32[st_base + C_N_BIG2] = total
                                state_i32[st_base + C_N_TAIL] = 0
                                state_i32[st_base + C_N_TAIL2] = 0
                                state_i32[st_base + C_M_PADDED] = total * big_bm
                                if gather_head > 0:
                                    state_i32[st_base + C_SPLIT_TILE] = T.min(total, gather_head)
                                    state_i32[st_base + C_SPLIT_ROW] = T.min(total, gather_head) * big_bm
                        bi = T.alloc_var("int32", init=lane)
                        while bi * big_bm < ce:
                            tile = (before if gather_head else larger) + bi
                            row = (before + bi) * big_bm
                            valid = T.min(ce - bi * big_bm, big_bm)
                            tmap_big[tile, 0] = warp
                            tmap_big[tile, 1] = row
                            tmap_big[tile, 2] = valid
                            tmap_big2[larger + bi, 0] = warp
                            tmap_big2[larger + bi, 1] = row
                            tmap_big2[larger + bi, 2] = valid
                            bi = bi + 32
                elif tx == 0:
                    for i_s in T.serial(e_local):
                        for j_s in T.serial(i_s + 1, e_local):
                            ei = sm_i32[off_ord + i_s]
                            ej = sm_i32[off_ord + j_s]
                            if sm_i32[off_ec + ej] > sm_i32[off_ec + ei]:
                                sm_i32[off_ord + i_s] = ej
                                sm_i32[off_ord + j_s] = ei

                    # Choose one FC1 grid for this rank. This reuses the arrival scan
                    # and the existing two queues, with no host read or extra barrier.
                    wide_tiles = T.alloc_var("int32", init=0)
                    if fc1_tile_limit > 0:
                        for wi in T.serial(e_local):
                            wide_tiles = wide_tiles + (sm_i32[off_ec + wi] + big_bm - 1) // big_bm
                    cur_row = T.alloc_var("int32", init=0)
                    for e_i in T.serial(e_local):
                        ce = sm_i32[off_ec + e_i]
                        exp_base[e_i] = cur_row
                        if ce > 0:
                            pad1 = T.alloc_var("int32", init=0)
                            if fc1_tile_limit > 0:
                                pad1 = T.if_then_else(
                                    wide_tiles <= fc1_tile_limit,
                                    ((ce + big_bm - 1) // big_bm) * big_bm,
                                    ((ce + tail_bm - 1) // tail_bm) * tail_bm,
                                )
                            elif tail_bm < big_bm:
                                if ce <= tail_bm:
                                    pad1 = tail_bm
                                elif big_bm < 2 * tail_bm and ce > big_bm and ce <= 2 * tail_bm:
                                    pad1 = 2 * tail_bm
                                else:
                                    nb1 = T.alloc_var("int32", init=ce // big_bm)
                                    rm1 = T.alloc_var("int32", init=ce - nb1 * big_bm)
                                    if rm1 > tail_bm:
                                        nb1 = nb1 + 1
                                        rm1 = 0
                                    pad1 = nb1 * big_bm + T.if_then_else(rm1 > 0, tail_bm, 0)
                            else:
                                pad1 = ((ce + big_bm - 1) // big_bm) * big_bm

                            pad2 = T.alloc_var("int32", init=0)
                            if fc2_tail_bm < fc2_big_bm:
                                if ce <= fc2_tail_bm:
                                    pad2 = fc2_tail_bm
                                else:
                                    nb2 = T.alloc_var("int32", init=ce // fc2_big_bm)
                                    rm2 = T.alloc_var("int32", init=ce - nb2 * fc2_big_bm)
                                    if rm2 > fc2_tail_bm:
                                        nb2 = nb2 + 1
                                        rm2 = 0
                                    pad2 = nb2 * fc2_big_bm + T.if_then_else(rm2 > 0, fc2_tail_bm, 0)
                            else:
                                pad2 = ((ce + fc2_big_bm - 1) // fc2_big_bm) * fc2_big_bm
                            cur_row = cur_row + T.max(pad1, pad2)
                    exp_base[e_local] = cur_row

                    cur_big = T.alloc_var("int32", init=0)
                    cur_tail = T.alloc_var("int32", init=0)
                    for ord_i in T.serial(e_local):
                        e_i = ord_i if gather_head else sm_i32[off_ord + ord_i]
                        ce = sm_i32[off_ec + e_i]
                        erow = exp_base[e_i]
                        if ce > 0:
                            if fc1_tile_limit > 0:
                                if wide_tiles <= fc1_tile_limit:
                                    for bi in T.serial((ce + big_bm - 1) // big_bm):
                                        tmap_big[cur_big, 0] = e_i
                                        tmap_big[cur_big, 1] = erow + bi * big_bm
                                        tmap_big[cur_big, 2] = T.min(ce - bi * big_bm, big_bm)
                                        cur_big = cur_big + 1
                                else:
                                    for bi in T.serial((ce + tail_bm - 1) // tail_bm):
                                        tmap_tail[cur_tail, 0] = e_i
                                        tmap_tail[cur_tail, 1] = erow + bi * tail_bm
                                        tmap_tail[cur_tail, 2] = T.min(ce - bi * tail_bm, tail_bm)
                                        cur_tail = cur_tail + 1
                            elif tail_bm < big_bm:
                                if ce <= tail_bm:
                                    tmap_tail[cur_tail, 0] = e_i
                                    tmap_tail[cur_tail, 1] = erow
                                    tmap_tail[cur_tail, 2] = ce
                                    cur_tail = cur_tail + 1
                                elif big_bm < 2 * tail_bm and ce > big_bm and ce <= 2 * tail_bm:
                                    tmap_tail[cur_tail, 0] = e_i
                                    tmap_tail[cur_tail, 1] = erow
                                    tmap_tail[cur_tail, 2] = tail_bm
                                    tmap_tail[cur_tail + 1, 0] = e_i
                                    tmap_tail[cur_tail + 1, 1] = erow + tail_bm
                                    tmap_tail[cur_tail + 1, 2] = ce - tail_bm
                                    cur_tail = cur_tail + 2
                                else:
                                    nb = T.alloc_var("int32", init=ce // big_bm)
                                    rem = T.alloc_var("int32", init=ce - nb * big_bm)
                                    if rem > tail_bm:
                                        nb = nb + 1
                                        rem = 0
                                    for bi in T.serial(nb):
                                        left = ce - bi * big_bm
                                        vr_b = T.if_then_else(left < big_bm, left, big_bm)
                                        tmap_big[cur_big, 0] = e_i
                                        tmap_big[cur_big, 1] = erow + bi * big_bm
                                        tmap_big[cur_big, 2] = vr_b
                                        cur_big = cur_big + 1
                                    if rem > 0:
                                        tmap_tail[cur_tail, 0] = e_i
                                        tmap_tail[cur_tail, 1] = erow + nb * big_bm
                                        tmap_tail[cur_tail, 2] = rem
                                        cur_tail = cur_tail + 1
                            else:
                                nb = (ce + big_bm - 1) // big_bm
                                for bi in T.serial(nb):
                                    left = ce - bi * big_bm
                                    vr_b = T.if_then_else(left < big_bm, left, big_bm)
                                    tmap_big[cur_big, 0] = e_i
                                    tmap_big[cur_big, 1] = erow + bi * big_bm
                                    tmap_big[cur_big, 2] = vr_b
                                    cur_big = cur_big + 1

                    # The first CTAs also take the extra jobs when the last wave is short.
                    # Put the two shortest row blocks at opposite ends of the queue.
                    second_id = T.alloc_var("int32", init=0)
                    second_vr = T.alloc_var("int32", init=fc2_big_bm + 1)
                    small_id = T.alloc_var("int32", init=0)
                    small_vr = T.alloc_var("int32", init=fc2_big_bm + 1)
                    cur_big2 = T.alloc_var("int32", init=0)
                    cur_tail2 = T.alloc_var("int32", init=0)
                    for ord_i in T.serial(e_local):
                        e_i = sm_i32[off_ord + ord_i]
                        ce = sm_i32[off_ec + e_i]
                        erow = exp_base[e_i]
                        if ce > 0:
                            if fc2_tail_bm < fc2_big_bm:
                                if ce <= fc2_tail_bm:
                                    tmap_tail2[cur_tail2, 0] = e_i
                                    tmap_tail2[cur_tail2, 1] = erow
                                    tmap_tail2[cur_tail2, 2] = ce
                                    cur_tail2 = cur_tail2 + 1
                                else:
                                    nb = T.alloc_var("int32", init=ce // fc2_big_bm)
                                    rem = T.alloc_var("int32", init=ce - nb * fc2_big_bm)
                                    if rem > fc2_tail_bm:
                                        nb = nb + 1
                                        rem = 0
                                    for bi in T.serial(nb):
                                        left = ce - bi * fc2_big_bm
                                        vr_b = T.if_then_else(left < fc2_big_bm, left, fc2_big_bm)
                                        tmap_big2[cur_big2, 0] = e_i
                                        tmap_big2[cur_big2, 1] = erow + bi * fc2_big_bm
                                        tmap_big2[cur_big2, 2] = vr_b
                                        cur_big2 = cur_big2 + 1
                                    if rem > 0:
                                        tmap_tail2[cur_tail2, 0] = e_i
                                        tmap_tail2[cur_tail2, 1] = erow + nb * fc2_big_bm
                                        tmap_tail2[cur_tail2, 2] = rem
                                        cur_tail2 = cur_tail2 + 1
                            else:
                                nb = (ce + fc2_big_bm - 1) // fc2_big_bm
                                for bi in T.serial(nb):
                                    left = ce - bi * fc2_big_bm
                                    vr_b = T.if_then_else(left < fc2_big_bm, left, fc2_big_bm)
                                    tmap_big2[cur_big2, 0] = e_i
                                    tmap_big2[cur_big2, 1] = erow + bi * fc2_big_bm
                                    tmap_big2[cur_big2, 2] = vr_b
                                    if order_fc2:
                                        if vr_b < small_vr:
                                            second_vr = small_vr
                                            second_id = small_id
                                            small_vr = vr_b
                                            small_id = cur_big2
                                        elif vr_b < second_vr:
                                            second_vr = vr_b
                                            second_id = cur_big2
                                    cur_big2 = cur_big2 + 1

                    if order_fc2:
                        if cur_big2 > 0 and small_id != cur_big2 - 1:
                            for f in T.unroll(3):
                                tmp_tile = T.alloc_var("int32", init=0)
                                tmp_tile = tmap_big2[small_id, f]
                                tmap_big2[small_id, f] = tmap_big2[cur_big2 - 1, f]
                                tmap_big2[cur_big2 - 1, f] = tmp_tile
                        # After the first swap, the former last block may have moved.
                        if cur_big2 > 1:
                            if second_id == cur_big2 - 1:
                                second_id = small_id
                            if second_id != 0:
                                for f in T.unroll(3):
                                    tmp_row = T.alloc_var("int32", init=0)
                                    tmp_row = tmap_big2[0, f]
                                    tmap_big2[0, f] = tmap_big2[second_id, f]
                                    tmap_big2[second_id, f] = tmp_row
                    if gather_head > 0:
                        # FC1 is in row order. Split at a complete tile, including expert padding.
                        state_i32[st_base + C_SPLIT_TILE] = T.min(cur_big, gather_head)
                        if cur_big > gather_head:
                            state_i32[st_base + C_SPLIT_ROW] = tmap_big[gather_head, 1]
                        else:
                            state_i32[st_base + C_SPLIT_ROW] = cur_row
                    state_i32[st_base + C_N_BIG] = cur_big
                    state_i32[st_base + C_N_TAIL] = cur_tail
                    state_i32[st_base + C_N_BIG2] = cur_big2
                    state_i32[st_base + C_N_TAIL2] = cur_tail2
                    state_i32[st_base + C_M_PADDED] = cur_row

        return dsv41_ep64_disp_barrier_plan

    return build()


GATHER_TEN = r"""
static __device__ __forceinline__ void ppu_pull_whole_row(
    uint64_t src, int local, void* dst
) {
    if (local) {
        ppu_copy_row5120_pull_pipe5(src, 1, dst);
        return;
    }
    int lane = threadIdx.x & 31;
    const int4* sp = reinterpret_cast<const int4*>(src) + lane;
    int4* dp = reinterpret_cast<int4*>(dst) + lane;
    uint4 chunk[10];
    #pragma unroll
    for (int i = 0; i < 10; ++i) chunk[i] = __ppu_remote_load_bulk_b32x4(sp + 32 * i);
    #pragma unroll
    for (int i = 0; i < 10; ++i) __ppu_global_stbl_bulk_b32x4(dp + 32 * i, chunk[i]);
}
"""


@lru_cache(maxsize=64)
def compile_ep64_gath_worker(
    e_local: int = 6,
    min_blocks: int = 4,
    pull_mode: bool = True,
    gath_cus: int = 39,
    topk: int = TOPK,
    t_max: int = HIGH_T_MAX,
    e_slots: int = MAX_E_LOCAL,
    max_rows: int = MAX_ROWS,
    pull_only: bool = True,
    part: int = 0,
    whole_row: bool = False,
    route_amax: bool = False,
    mxfp4: bool = False,
):
    """Pure 0-spin Bulk Gather Worker (236 GB/s Pull512B_pipe5 or Local 512B Bulk, SMEM peer cache, 1-lane ldbl)."""
    assert 1 <= e_local <= MAX_E_LOCAL and 1 <= topk <= TOPK
    assert not route_amax or (not mxfp4 and pull_mode and t_max <= 4096)
    _, off_src_topk, off_x_s, off_x_q, _, _, slot_stride, _ = _ep64_sym_layout(
        t_max,
        topk,
        e_slots,
        pull_only=pull_only,
    )
    assert not mxfp4 or (pull_only and pull_mode)
    source = DSV41_EP64_INTRINSICS + (MXFP4_SOURCE if mxfp4 else "")
    a_cols = H // 2 if mxfp4 else H
    scale_shape = (H // 64, max_rows) if mxfp4 else (max_rows,)
    scale_type = "uint16" if mxfp4 else "float32"
    grid_x = gath_cus * min_blocks
    n_warps = 4
    threads = n_warps * 32
    row_fn = "ppu_pull_whole_row" if whole_row else "ppu_copy_row5120_pull_pipe5"
    source += GATHER_TEN if whole_row else ""
    sm_eb_sz = MAX_E_LOCAL + 1
    sm_ec_sz = MAX_E_LOCAL
    sm_rp_sz = e_local * R
    off_ec = sm_eb_sz
    off_rp = off_ec + sm_ec_sz
    off_peers = (off_rp + sm_rp_sz + 1) & ~1
    tot_sm = off_peers + R * 2 + 8

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(PASS_CFGS_LOW_REG))
    def build():
        @T.prim_func
        def dsv41_ep64_gath_worker(
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            exp_cnt: T.Tensor((e_local,), "int32"),
            exp_base: T.Tensor((e_local + 1,), "int32"),
            exp_rank_prefix: T.Tensor((e_local, R), "int32"),
            hit_meta: T.Tensor((max_rows,), "uint32"),
            grouped_a: T.Tensor((max_rows, a_cols), "uint8"),
            grouped_s: T.Tensor(scale_shape, scale_type),
            rank: T.int32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(source)
                T.attr(None, "tl.min_blocks_per_sm", min_blocks)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32

                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                m_padded = state_i32[st_base + C_M_PADDED]
                row_begin = state_i32[st_base + C_SPLIT_ROW] if part == 2 else 0
                row_end = state_i32[st_base + C_SPLIT_ROW] if part == 1 else m_padded
                if row_begin + bx * n_warps < row_end:
                    sym_slot_b = (T.cast(SYM_HEADER, "uint64") + T.cast(slot, "uint64") * T.cast(slot_stride, "uint64")) * T.uint64(4)
                    sm_i32 = T.alloc_shared((tot_sm,), "int32")
                    sm_u32 = T.view(sm_i32, (tot_sm,), "uint32")

                    if tx < R:
                        T.call_extern(
                            "void",
                            "ppu_store_peer_split",
                            T.access_ptr(sm_u32[off_peers], "w"),
                            T.access_ptr(sm_u32[off_peers + R], "w"),
                            tx,
                            T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), tx),
                        )
                    if tx <= MAX_E_LOCAL:
                        sm_i32[tx] = T.if_then_else(tx <= e_local, exp_base[T.if_then_else(tx <= e_local, tx, e_local)], m_padded)
                    if tx < e_local:
                        sm_i32[off_ec + tx] = exp_cnt[tx]
                    ri = T.alloc_var("int32", init=tx)
                    while ri < e_local * R:
                        sm_i32[off_rp + ri] = exp_rank_prefix[ri // R, ri % R]
                        ri = ri + threads
                    T.sync_threads()
                    my_peer = T.call_extern(
                        "uint64",
                        "ppu_load_peer_split",
                        T.access_ptr(sm_u32[off_peers], "r"),
                        T.access_ptr(sm_u32[off_peers + R], "r"),
                        rank,
                    )

                    row = T.alloc_var("int32", init=row_begin + bx * n_warps + warp)
                    while row < row_end:
                        e_id = T.alloc_var("int32", init=0)
                        if row >= sm_i32[8]:
                            e_id = e_id + 8
                        if row >= sm_i32[e_id + 4]:
                            e_id = e_id + 4
                        if row >= sm_i32[e_id + 2]:
                            e_id = e_id + 2
                        if row >= sm_i32[e_id + 1]:
                            e_id = e_id + 1

                        r_exp = row - sm_i32[e_id]
                        if r_exp < sm_i32[off_ec + e_id]:
                            rp_b = off_rp + e_id * R
                            kr = T.alloc_var("int32", init=0)
                            if r_exp >= sm_i32[rp_b + 31]:
                                kr = kr + 32
                            if r_exp >= sm_i32[rp_b + kr + 15]:
                                kr = kr + 16
                            if r_exp >= sm_i32[rp_b + kr + 7]:
                                kr = kr + 8
                            if r_exp >= sm_i32[rp_b + kr + 3]:
                                kr = kr + 4
                            if r_exp >= sm_i32[rp_b + kr + 1]:
                                kr = kr + 2
                            if r_exp >= sm_i32[rp_b + kr]:
                                kr = kr + 1
                            sr_begin = T.if_then_else(kr > 0, sm_i32[rp_b + kr - 1], 0)
                            sr_slot = r_exp - sr_begin
                            sr = (kr + rank) & 63
                            tk_addr = (
                                my_peer + sym_slot_b + T.cast(off_src_topk + (e_id * R + sr) * t_max + sr_slot, "uint64") * T.uint64(4)
                            )
                            tk_l0 = T.alloc_var("int32", init=0)
                            if lane == 0:
                                tk_l0 = T.cast(T.call_extern("uint32", "ppu_ldbl_u32", tk_addr), "int32")
                            tk_pk = T.call_extern("int32", "ppu_shfl_i32", tk_l0, 0)
                            src_tok = ((tk_pk & 65535) if route_amax else tk_pk) >> 4
                            src_k = tk_pk & 15
                            if pull_mode:
                                src_peer = T.call_extern(
                                    "uint64",
                                    "ppu_load_peer_split",
                                    T.access_ptr(sm_u32[off_peers], "r"),
                                    T.access_ptr(sm_u32[off_peers + R], "r"),
                                    sr,
                                )
                                src_row_b = (
                                    src_peer
                                    + sym_slot_b
                                    + T.cast(off_x_q + ((0 if pull_only else sr * t_max) + src_tok) * (H // 4), "uint64") * T.uint64(4)
                                )
                                is_loc = T.if_then_else(sr == rank, 1, 0)
                                if mxfp4:
                                    T.call_extern(
                                        "void",
                                        "ts_pull_input",
                                        src_row_b,
                                        is_loc,
                                        T.access_ptr(grouped_a[row, 0], "w"),
                                        T.access_ptr(grouped_s[0, row], "w"),
                                        max_rows,
                                    )
                                else:
                                    T.call_extern("void", row_fn, src_row_b, is_loc, T.access_ptr(grouped_a[row, 0], "w"))
                                    if lane == 0:
                                        if route_amax:
                                            amax = T.call_extern("float32", "ppu_bf16_hi_to_f32", T.cast(tk_pk, "uint32"))
                                            grouped_s[row] = T.max(amax, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                                        else:
                                            s_addr = (
                                                src_peer
                                                + sym_slot_b
                                                + T.cast(off_x_s + (0 if pull_only else sr * t_max) + src_tok, "uint64") * T.uint64(4)
                                            )
                                            grouped_s[row] = T.call_extern("float32", "ppu_ld_cs_f32_u64", s_addr)
                                if lane == 0:
                                    hit_meta[row] = (
                                        (T.cast(sr, "uint32") << T.uint32(20))
                                        | (T.cast(src_tok, "uint32") << T.uint32(4))
                                        | T.cast(src_k, "uint32")
                                    )
                            else:
                                src_row_b = (
                                    my_peer + sym_slot_b + T.cast(off_x_q + (sr * t_max + src_tok) * (H // 4), "uint64") * T.uint64(4)
                                )
                                T.call_extern("void", "ppu_copy_row5120_local_bulk", src_row_b, T.access_ptr(grouped_a[row, 0], "w"))
                                if lane == 0:
                                    s_addr = my_peer + sym_slot_b + T.cast(off_x_s + sr * t_max + src_tok, "uint64") * T.uint64(4)
                                    grouped_s[row] = T.call_extern("float32", "ppu_ld_cs_f32_u64", s_addr)
                                    hit_meta[row] = (
                                        (T.cast(sr, "uint32") << T.uint32(20))
                                        | (T.cast(src_tok, "uint32") << T.uint32(4))
                                        | T.cast(src_k, "uint32")
                                    )
                        else:
                            if lane == 0:
                                hit_meta[row] = T.uint32(0xFFFFFFFF)
                                if not mxfp4:
                                    grouped_s[row] = T.float32(0)
                        row = row + grid_x * n_warps
                    T.call_extern("void", "ppu_wait_local_stores")

        return dsv41_ep64_gath_worker

    return build()


@lru_cache(maxsize=4)
def compile_ep64_ret_barrier():
    """Dedicated 1-CTA (<<<1, 128>>>) 64-Rank Return Barrier."""

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(PASS_CFGS_LOW_REG))
    def build():
        @T.prim_func
        def dsv41_ep64_ret_barrier(
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            rank: T.int32,
        ):
            with T.Kernel(1, threads=128) as _bx:
                T.import_source(DSV41_EP64_INTRINSICS)
                tx = T.get_thread_binding()
                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                my_peer = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), rank)
                if tx < R:
                    r_addr = my_peer + T.cast((SYM_RET_FLAG_OFF + tx * FLAG_STRIDE_U32) * 4, "uint64")
                    while T.call_extern("int32", "ppu_u32_lt", T.call_extern("uint32", "ppu_ldbl_u32", r_addr), T.cast(ep, "uint32")) != 0:
                        pass
                T.sync_threads()
                if tx == 0:
                    T.call_extern("void", "ppu_gpu_st_rel_i32", T.access_ptr(state_i32[ST_EPOCH], "w"), ep)

        return dsv41_ep64_ret_barrier

    return build()


@lru_cache(maxsize=32)
def compile_ep64_mid_quant_reg(min_blocks: int = 8, midq_cus: int = 39, max_rows: int = MAX_ROWS):
    """Fast 2-Pass Zero-Spill uint4 Valid-Row MidQ V2 (1955 GB/s HBM3e peak)."""
    grid_x = midq_cus * min_blocks
    n_warps = 4
    threads = n_warps * 32

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(PASS_CFGS_LOW_REG))
    def build():
        @T.prim_func
        def dsv41_ep64_mid_quant_reg(
            mid_bf16_u32: T.Tensor((max_rows, I // 2), "uint32"),
            hit_meta: T.Tensor((max_rows,), "uint32"),
            mid_q_u32: T.Tensor((max_rows, I // 4), "uint32"),
            mid_s: T.Tensor((max_rows,), "float32"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(DSV41_EP64_INTRINSICS)
                T.attr(None, "tl.min_blocks_per_sm", min_blocks)
                tx = T.get_thread_binding()
                warp = tx // 32
                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                m_padded = state_i32[st_base + C_M_PADDED]
                row = T.alloc_var("int32", init=bx * n_warps + warp)
                while row < m_padded:
                    if hit_meta[row] != T.uint32(0xFFFFFFFF):
                        T.call_extern(
                            "void",
                            "ppu_quant_row2304_2pass_v4",
                            T.access_ptr(mid_bf16_u32[row, 0], "r"),
                            T.access_ptr(mid_q_u32[row, 0], "w"),
                            T.access_ptr(mid_s[row], "w"),
                        )
                    else:
                        if (tx & 31) == 0:
                            mid_s[row] = T.float32(0)
                    row = row + grid_x * n_warps

        return dsv41_ep64_mid_quant_reg

    return build()


@lru_cache(maxsize=32)
def compile_ep64_combine(
    combine_fp8: bool = False,
    min_blocks: int = 8,
    comb_cus: int = 39,
    topk: int = TOPK,
    t_max: int = HIGH_T_MAX,
    e_slots: int = MAX_E_LOCAL,
    pull_only: bool = True,
):
    """High-Occupancy Combine V4 (4 warps x mb=8, scalable grid for low-T, specialized 6x/4x/3x)."""
    assert 1 <= topk <= TOPK
    _, _, _, _, off_out, off_out_s, slot_stride, _ = _ep64_sym_layout(
        t_max,
        topk,
        e_slots,
        pull_only=pull_only,
    )
    grid_x = comb_cus * min_blocks
    n_warps = 4
    threads = n_warps * 32

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(PASS_CFGS_LOW_REG))
    def build():
        T_dyn = T.symbolic("T_dyn")
        T_sh = T.symbolic("T_sh")

        @T.prim_func
        def dsv41_ep64_combine(
            local_weights: T.Tensor((t_max, topk), "float32"),
            sh_out: T.Tensor((T_sh, H // 2), "uint32"),
            out_u32: T.Tensor((T_dyn, H // 2), "uint32"),
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            num_tokens: T.int32,
            rank: T.int32,
            add_shared: T.int32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(DSV41_EP64_INTRINSICS)
                T.attr(None, "tl.min_blocks_per_sm", min_blocks)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32

                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r"))
                slot = ep & 1
                sym_slot_b = (T.cast(SYM_HEADER, "uint64") + T.cast(slot, "uint64") * T.cast(slot_stride, "uint64")) * T.uint64(4)
                my_peer = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), rank)

                if num_tokens > 0:
                    sym_out_base = my_peer + sym_slot_b + T.cast(off_out, "uint64") * T.uint64(4)
                    sym_out_s_base = my_peer + sym_slot_b + T.cast(off_out_s, "uint64") * T.uint64(4)
                    comb_jobs = num_tokens * 20
                    wj = T.alloc_var("int32", init=bx * n_warps + warp)
                    while wj < comb_jobs:
                        tok = wj // 20
                        c20 = wj % 20
                        col_u32 = c20 * 128 + lane * 4
                        col_e8 = c20 * 32 + lane
                        if combine_fp8:
                            if topk == 6:
                                T.call_extern(
                                    "void",
                                    "ppu_combine_8fp8_blk128_6x_cs",
                                    sym_out_base,
                                    sym_out_s_base,
                                    tok,
                                    col_e8,
                                    T.access_ptr(local_weights[tok, 0], "r"),
                                    T.access_ptr(sh_out[T.if_then_else(add_shared != 0, tok, 0), col_u32], "r"),
                                    add_shared,
                                    T.access_ptr(out_u32[tok, col_u32], "w"),
                                )
                            else:
                                T.call_extern(
                                    "void",
                                    "ppu_combine_8fp8_blk128_kx_cs",
                                    sym_out_base,
                                    sym_out_s_base,
                                    tok,
                                    col_e8,
                                    T.access_ptr(local_weights[tok, 0], "r"),
                                    T.access_ptr(sh_out[T.if_then_else(add_shared != 0, tok, 0), col_u32], "r"),
                                    add_shared,
                                    T.access_ptr(out_u32[tok, col_u32], "w"),
                                    topk,
                                )
                        else:
                            if topk == 6:
                                T.call_extern(
                                    "void",
                                    "ppu_combine_8bf16_6x_cs",
                                    sym_out_base,
                                    tok,
                                    col_u32,
                                    T.access_ptr(local_weights[tok, 0], "r"),
                                    T.access_ptr(sh_out[T.if_then_else(add_shared != 0, tok, 0), col_u32], "r"),
                                    add_shared,
                                    T.access_ptr(out_u32[tok, col_u32], "w"),
                                )
                            elif topk == 4:
                                T.call_extern(
                                    "void",
                                    "ppu_combine_8bf16_4x_cs",
                                    sym_out_base,
                                    tok,
                                    col_u32,
                                    T.access_ptr(local_weights[tok, 0], "r"),
                                    T.access_ptr(sh_out[T.if_then_else(add_shared != 0, tok, 0), col_u32], "r"),
                                    add_shared,
                                    T.access_ptr(out_u32[tok, col_u32], "w"),
                                )
                            elif topk == 3:
                                T.call_extern(
                                    "void",
                                    "ppu_combine_8bf16_3x_cs",
                                    sym_out_base,
                                    tok,
                                    col_u32,
                                    T.access_ptr(local_weights[tok, 0], "r"),
                                    T.access_ptr(sh_out[T.if_then_else(add_shared != 0, tok, 0), col_u32], "r"),
                                    add_shared,
                                    T.access_ptr(out_u32[tok, col_u32], "w"),
                                )
                            else:
                                T.call_extern(
                                    "void",
                                    "ppu_combine_8bf16_kx_cs",
                                    sym_out_base,
                                    tok,
                                    col_u32,
                                    T.access_ptr(local_weights[tok, 0], "r"),
                                    T.access_ptr(sh_out[T.if_then_else(add_shared != 0, tok, 0), col_u32], "r"),
                                    add_shared,
                                    T.access_ptr(out_u32[tok, col_u32], "w"),
                                    topk,
                                )
                        wj = wj + grid_x * n_warps

        return dsv41_ep64_combine

    return build()


FC1_PAIR = r"""
static __device__ __forceinline__ unsigned ppu_fc1_mid_pair(float a, float b) {
    // Each lane owns columns c and c+4. Exchange both rounded halves in one shuffle.
    // Even lanes emit the low pair, odd lanes the high pair. Store words 0,2,1,3.
    const unsigned v=ppu_pack_bf16x2(a,b);
    const unsigned dual=ppu_shfl_xor_u32(v,1);
    return __byte_perm(v,dual,(threadIdx.x & 1) ? 0x3276u : 0x5410u);
}
static __device__ __forceinline__ float ppu_fc1_swiglu_pos(float g, float u, float limit) {
    // The launcher has already checked that the runtime clip limit is positive.
    if (g > limit) g=limit;
    if (u > limit) u=limit;
    if (u < -limit) u=-limit;
    return __fdividef(g, 1.0f+__expf(-g))*u;
}
"""


@lru_cache(maxsize=128)
def compile_ep64_fc1_single(
    bm: int = 128,
    fc1_bn: int = 256,
    engine: str = "prmt",
    stages: int = 3,
    min_blocks: int = 2,
    e_local: int = 6,
    l2_weights: bool = False,
    is_tail: bool = False,
    fast_flags: bool = False,
    max_rows: int = MAX_ROWS,
    max_tiles: int = MAX_TILES,
    part: int = 0,
    prefetch_next: bool = False,
    pack_mid: bool = False,
    compact_fc1: bool = False,
    short_m: int = 0,
):
    """Zero-Bloat Single-Loop EP64 W4A8 FC1 + Clamped SwiGLU."""
    # Use a shorter M loop in the same persistent CTA. A, B and accumulator
    # strides always use the full tile. Keep the first two DMA panels full so
    # cross-job prefetch never needs to predict the next job's valid row count.
    assert not compact_fc1 or (prefetch_next and pack_mid and bm in (128, 160, 176) and engine == "prmt")
    assert not short_m or (compact_fc1 and 48 <= short_m < bm and short_m % 16 == 0)
    short = (short_m or (112 if bm == 176 else 96)) if compact_fc1 else 0
    ahead = 3 if compact_fc1 and bm == 176 else 1
    assert not prefetch_next or (not l2_weights and fc1_bn == 256 and stages == 3)
    assert engine in ("fp4", "prmt")
    assert bm % 16 == 0 and 16 <= bm <= 176
    assert stages in (2, 3) and fc1_bn in (128, 256)
    assert 1 <= e_local <= MAX_E_LOCAL

    tot_b_rows_fc1 = e_local * NB_N_FC1_256 * NB_K_FC1 * 128
    n_warps = 8 if fc1_bn == 256 else 4
    threads = n_warps * 32
    nb_n = TWO_I // fc1_bn
    wm = bm // 16

    smB_stage_u32 = 4096 if fc1_bn == 256 else 2048
    smA_stage_u32 = bm * 32
    off_smA = stages * smB_stage_u32
    off_as = off_smA + stages * smA_stage_u32
    assert not pack_mid or (prefetch_next and bm in (128, 176)) or (is_tail and bm == 160)
    imports = DSV41_EP64_INTRINSICS + (FC1_PAIR if pack_mid else "")
    swiglu = "ppu_fc1_swiglu_pos" if pack_mid else "ppu_clamped_swiglu"
    tot_sm_u32 = off_as + bm + 8
    assert tot_sm_u32 * 4 * min_blocks <= 256 * 1024
    grid_x = 39 * min_blocks
    use_fp4 = engine == "fp4"
    use_pair = use_fp4 and (min_blocks <= 2)
    batch_a = (not use_fp4) and (bm <= 144) and (min_blocks <= 2 or bm <= 64)
    a_slots = wm if batch_a else (ahead + 1)
    dma_b_16k = "ppu_aiu_dma_16k_l2" if l2_weights or prefetch_next else "ppu_aiu_dma_16k_rt"
    dma_b_4k = "ppu_aiu_dma_4k_l2" if l2_weights else "ppu_aiu_dma_4k_rt"
    ld_s_v4 = "ppu_ld_ca_v4" if l2_weights else "ppu_ld_cs_v4"
    cnt_off = C_N_TAIL if is_tail else C_N_BIG
    pass_cfgs = PASS_CFGS_GEMM_FAST if fast_flags else PASS_CFGS_LOW_REG

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(pass_cfgs))
    def build():
        @T.prim_func
        def dsv41_ep64_fc1_single(
            A_u8: T.Tensor((max_rows, H), "uint8"),
            As_f32: T.Tensor((max_rows,), "float32"),
            B1_u8: T.Tensor((tot_b_rows_fc1, 128), "uint8"),
            S1_u32: T.Tensor((e_local, NB_N_FC1_256, NB_K_FC1, 8, 8, 4), "uint32"),
            mid_bf16_u32: T.Tensor((max_rows, I // 2), "uint32"),
            tmap: T.Tensor((max_tiles, 3), "int32"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            inv_scale13: T.float32,
            swiglu_limit: T.float32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(imports)
                T.attr(None, "tl.min_blocks_per_sm", min_blocks)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32
                g = lane // 4
                c4 = lane % 4

                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                tile_begin = state_i32[st_base + C_SPLIT_TILE] if part == 2 else 0
                tile_end = state_i32[st_base + C_SPLIT_TILE] if part == 1 else state_i32[st_base + cnt_off]
                n_tiles = tile_end - tile_begin
                if n_tiles > 0:
                    m_padded = state_i32[st_base + C_M_PADDED]
                    sm = T.alloc_shared((tot_sm_u32,), "uint32")
                    sm_f32 = T.view(sm, (tot_sm_u32,), "float32")
                    id4 = T.alloc_local((4,), "uint32")
                    if use_fp4:
                        T.call_extern("void", "ppu_init_id4_v5", lane, T.access_ptr(id4[0], "w"))
                    a_reg = T.alloc_local((a_slots, 4), "uint32")
                    b_raw = T.alloc_local((2, 4), "uint32")
                    b_e5_0 = T.alloc_local((4,), "uint32")
                    b_e5_1 = T.alloc_local((4,), "uint32")
                    s_cur = T.alloc_local((4,), "uint32")
                    s_nxt = T.alloc_local((4,), "uint32")
                    acc = T.alloc_local((wm, 2, 8), "float32")

                    n_full = NB_K_FC1 // stages
                    n_rem = NB_K_FC1 % stages
                    tot_jobs = n_tiles * nb_n

                    jb = T.alloc_var("int32", init=bx)
                    while jb < tot_jobs:
                        if l2_weights:
                            bn_i = jb // n_tiles
                            m_tid = tile_begin + jb % n_tiles
                        else:
                            m_tid = tile_begin + jb // nb_n
                            bn_i = jb % nb_n
                        e_id = tmap[m_tid, 0]
                        m0 = tmap[m_tid, 1]
                        vr = tmap[m_tid, 2]
                        if tx < bm:
                            sm_f32[off_as + tx] = T.if_then_else(tx < vr, As_f32[m0 + tx] * inv_scale13, T.float32(0))
                        bn256 = bn_i if fc1_bn == 256 else (bn_i // 2)
                        half_n = 0 if fc1_bn == 256 else (bn_i & 1)
                        s_warp = warp if fc1_bn == 256 else (half_n * 4 + warp)
                        rb_b = (e_id * NB_N_FC1_256 + bn256) * NB_K_FC1 * 128

                        if not prefetch_next or jb < grid_x:
                            if warp == 0:
                                for p in T.unroll(stages - 1):
                                    if fc1_bn == 256:
                                        T.call_extern(
                                            "void",
                                            dma_b_16k,
                                            T.access_ptr(sm[p * smB_stage_u32], "w"),
                                            T.access_ptr(B1_u8[0, 0], "r"),
                                            tot_b_rows_fc1,
                                            rb_b + p * 128,
                                        )
                                    else:
                                        T.call_extern(
                                            "void",
                                            dma_b_4k,
                                            T.access_ptr(sm[p * smB_stage_u32], "w"),
                                            T.access_ptr(B1_u8[0, 0], "r"),
                                            tot_b_rows_fc1,
                                            rb_b + p * 128 + half_n * 32,
                                        )
                                        T.call_extern(
                                            "void",
                                            dma_b_4k,
                                            T.access_ptr(sm[p * smB_stage_u32 + 1024], "w"),
                                            T.access_ptr(B1_u8[0, 0], "r"),
                                            tot_b_rows_fc1,
                                            rb_b + p * 128 + 64 + half_n * 32,
                                        )
                                    T.call_extern("void", "ppu_cp_commit")
                            elif warp == 1:
                                for p in T.unroll(stages - 1):
                                    T.call_extern(
                                        "void",
                                        "ppu_aiu_dma_a_swzl",
                                        T.access_ptr(sm[off_smA + p * smA_stage_u32], "w"),
                                        T.access_ptr(A_u8[0, 0], "r"),
                                        H,
                                        m_padded,
                                        bm,
                                        p * 128,
                                        m0,
                                    )
                                    T.call_extern("void", "ppu_cp_commit")
                        if warp < 2:
                            if stages == 2:
                                T.call_extern("void", "ppu_cp_wait_0")
                            else:
                                T.call_extern("void", "ppu_cp_wait_1")
                        T.call_extern("void", ld_s_v4, T.access_ptr(S1_u32[e_id, bn256, 0, s_warp, g, 0], "r"), T.access_ptr(s_cur[0], "w"))
                        T.sync_threads()

                        T.clear(acc)
                        if compact_fc1 and vr <= short:
                            for ko in T.serial(n_full):
                                for st in T.unroll(stages):
                                    bk_i = ko * stages + st
                                    nxt_k = bk_i + (stages - 1)
                                    nxt_st = (st + stages - 1) % stages
                                    if nxt_k < NB_K_FC1:
                                        if warp == 0:
                                            if fc1_bn == 256:
                                                T.call_extern(
                                                    "void",
                                                    dma_b_16k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32], "w"),
                                                    T.access_ptr(B1_u8[0, 0], "r"),
                                                    tot_b_rows_fc1,
                                                    rb_b + nxt_k * 128,
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    dma_b_4k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32], "w"),
                                                    T.access_ptr(B1_u8[0, 0], "r"),
                                                    tot_b_rows_fc1,
                                                    rb_b + nxt_k * 128 + half_n * 32,
                                                )
                                                T.call_extern(
                                                    "void",
                                                    dma_b_4k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32 + 1024], "w"),
                                                    T.access_ptr(B1_u8[0, 0], "r"),
                                                    tot_b_rows_fc1,
                                                    rb_b + nxt_k * 128 + 64 + half_n * 32,
                                                )
                                            T.call_extern("void", "ppu_cp_commit")
                                        elif warp == 1:
                                            T.call_extern(
                                                "void",
                                                "ppu_aiu_dma_a_swzl",
                                                T.access_ptr(sm[off_smA + nxt_st * smA_stage_u32], "w"),
                                                T.access_ptr(A_u8[0, 0], "r"),
                                                H,
                                                m_padded,
                                                short,
                                                nxt_k * 128,
                                                m0,
                                            )
                                            T.call_extern("void", "ppu_cp_commit")
                                    if bk_i + 1 < NB_K_FC1:
                                        T.call_extern(
                                            "void",
                                            ld_s_v4,
                                            T.access_ptr(S1_u32[e_id, bn256, bk_i + 1, s_warp, g, 0], "r"),
                                            T.access_ptr(s_nxt[0], "w"),
                                        )
                                    b_st_off = st * smB_stage_u32
                                    a_st_off = off_smA + st * smA_stage_u32
                                    for kh in T.unroll(2):
                                        for sn in T.unroll(2):
                                            b_off = b_st_off + ((((kh * 16 if fc1_bn == 256 else kh * 8) + warp * 2 + sn) * 32) + lane) * 4
                                            T.call_extern(
                                                "void", "ppu_ld_s_v4", T.access_ptr(sm[b_off], "r"), T.access_ptr(b_raw[sn, 0], "w")
                                            )
                                        for first in T.unroll(ahead):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                first * 16,
                                                kh * 64,
                                                T.access_ptr(a_reg[first, 0], "w"),
                                            )
                                        T.call_extern(
                                            "void",
                                            "ppu_dequant_k32_b",
                                            b_raw[0, 0],
                                            b_raw[0, 1],
                                            s_cur[kh * 2 + 0],
                                            0,
                                            T.access_ptr(b_e5_0[0], "w"),
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_dequant_k32_b",
                                            b_raw[1, 0],
                                            b_raw[1, 1],
                                            s_cur[kh * 2 + 1],
                                            0,
                                            T.access_ptr(b_e5_1[0], "w"),
                                        )
                                        for bm_i in T.unroll(short // 16):
                                            if bm_i + ahead < short // 16:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    (bm_i + ahead) * 16,
                                                    kh * 64,
                                                    T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                )
                                            ai = bm_i % a_slots
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_0.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 0) * 8,
                                                T.bool(False),
                                            )
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_1.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 1) * 8,
                                                T.bool(False),
                                            )
                                        for first in T.unroll(ahead):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                first * 16,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[first, 0], "w"),
                                            )
                                        T.call_extern(
                                            "void",
                                            "ppu_dequant_k32_b",
                                            b_raw[0, 2],
                                            b_raw[0, 3],
                                            s_cur[kh * 2 + 0],
                                            1,
                                            T.access_ptr(b_e5_0[0], "w"),
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_dequant_k32_b",
                                            b_raw[1, 2],
                                            b_raw[1, 3],
                                            s_cur[kh * 2 + 1],
                                            1,
                                            T.access_ptr(b_e5_1[0], "w"),
                                        )
                                        for bm_i in T.unroll(short // 16):
                                            if bm_i + ahead < short // 16:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    (bm_i + ahead) * 16,
                                                    kh * 64 + 32,
                                                    T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                )
                                            ai = bm_i % a_slots
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_0.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 0) * 8,
                                                T.bool(False),
                                            )
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_1.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 1) * 8,
                                                T.bool(False),
                                            )
                                    if bk_i + 1 < NB_K_FC1:
                                        if warp < 2:
                                            if stages == 2 or bk_i + 2 >= NB_K_FC1:
                                                T.call_extern("void", "ppu_cp_wait_0")
                                            else:
                                                T.call_extern("void", "ppu_cp_wait_1")
                                        for j4 in T.unroll(4):
                                            s_cur[j4] = s_nxt[j4]
                                        T.sync_threads()

                            for st in T.unroll(n_rem):
                                b_st_off = st * smB_stage_u32
                                a_st_off = off_smA + st * smA_stage_u32
                                for kh in T.unroll(2):
                                    for sn in T.unroll(2):
                                        b_off = b_st_off + ((((kh * 16 if fc1_bn == 256 else kh * 8) + warp * 2 + sn) * 32) + lane) * 4
                                        T.call_extern("void", "ppu_ld_s_v4", T.access_ptr(sm[b_off], "r"), T.access_ptr(b_raw[sn, 0], "w"))
                                    for first in T.unroll(ahead):
                                        T.call_extern(
                                            "void",
                                            "ppu_ldmat_a_swzl",
                                            T.access_ptr(sm[a_st_off], "r"),
                                            first * 16,
                                            kh * 64,
                                            T.access_ptr(a_reg[first, 0], "w"),
                                        )
                                    T.call_extern(
                                        "void",
                                        "ppu_dequant_k32_b",
                                        b_raw[0, 0],
                                        b_raw[0, 1],
                                        s_cur[kh * 2 + 0],
                                        0,
                                        T.access_ptr(b_e5_0[0], "w"),
                                    )
                                    T.call_extern(
                                        "void",
                                        "ppu_dequant_k32_b",
                                        b_raw[1, 0],
                                        b_raw[1, 1],
                                        s_cur[kh * 2 + 1],
                                        0,
                                        T.access_ptr(b_e5_1[0], "w"),
                                    )
                                    for bm_i in T.unroll(short // 16):
                                        if bm_i + ahead < short // 16:
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                (bm_i + ahead) * 16,
                                                kh * 64,
                                                T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                            )
                                        ai = bm_i % a_slots
                                        T.ptx_mma(
                                            "float32",
                                            "m16n16k32",
                                            "row",
                                            "col",
                                            "e4m3",
                                            "e5m2",
                                            "fp32",
                                            a_reg.data,
                                            ai * 4,
                                            b_e5_0.data,
                                            0,
                                            acc.data,
                                            (bm_i * 2 + 0) * 8,
                                            T.bool(False),
                                        )
                                        T.ptx_mma(
                                            "float32",
                                            "m16n16k32",
                                            "row",
                                            "col",
                                            "e4m3",
                                            "e5m2",
                                            "fp32",
                                            a_reg.data,
                                            ai * 4,
                                            b_e5_1.data,
                                            0,
                                            acc.data,
                                            (bm_i * 2 + 1) * 8,
                                            T.bool(False),
                                        )
                                    for first in T.unroll(ahead):
                                        T.call_extern(
                                            "void",
                                            "ppu_ldmat_a_swzl",
                                            T.access_ptr(sm[a_st_off], "r"),
                                            first * 16,
                                            kh * 64 + 32,
                                            T.access_ptr(a_reg[first, 0], "w"),
                                        )
                                    T.call_extern(
                                        "void",
                                        "ppu_dequant_k32_b",
                                        b_raw[0, 2],
                                        b_raw[0, 3],
                                        s_cur[kh * 2 + 0],
                                        1,
                                        T.access_ptr(b_e5_0[0], "w"),
                                    )
                                    T.call_extern(
                                        "void",
                                        "ppu_dequant_k32_b",
                                        b_raw[1, 2],
                                        b_raw[1, 3],
                                        s_cur[kh * 2 + 1],
                                        1,
                                        T.access_ptr(b_e5_1[0], "w"),
                                    )
                                    for bm_i in T.unroll(short // 16):
                                        if bm_i + ahead < short // 16:
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                (bm_i + ahead) * 16,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                            )
                                        ai = bm_i % a_slots
                                        T.ptx_mma(
                                            "float32",
                                            "m16n16k32",
                                            "row",
                                            "col",
                                            "e4m3",
                                            "e5m2",
                                            "fp32",
                                            a_reg.data,
                                            ai * 4,
                                            b_e5_0.data,
                                            0,
                                            acc.data,
                                            (bm_i * 2 + 0) * 8,
                                            T.bool(False),
                                        )
                                        T.ptx_mma(
                                            "float32",
                                            "m16n16k32",
                                            "row",
                                            "col",
                                            "e4m3",
                                            "e5m2",
                                            "fp32",
                                            a_reg.data,
                                            ai * 4,
                                            b_e5_1.data,
                                            0,
                                            acc.data,
                                            (bm_i * 2 + 1) * 8,
                                            T.bool(False),
                                        )

                        else:
                            for ko in T.serial(n_full):
                                for st in T.unroll(stages):
                                    bk_i = ko * stages + st
                                    nxt_k = bk_i + (stages - 1)
                                    nxt_st = (st + stages - 1) % stages
                                    if nxt_k < NB_K_FC1:
                                        if warp == 0:
                                            if fc1_bn == 256:
                                                T.call_extern(
                                                    "void",
                                                    dma_b_16k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32], "w"),
                                                    T.access_ptr(B1_u8[0, 0], "r"),
                                                    tot_b_rows_fc1,
                                                    rb_b + nxt_k * 128,
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    dma_b_4k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32], "w"),
                                                    T.access_ptr(B1_u8[0, 0], "r"),
                                                    tot_b_rows_fc1,
                                                    rb_b + nxt_k * 128 + half_n * 32,
                                                )
                                                T.call_extern(
                                                    "void",
                                                    dma_b_4k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32 + 1024], "w"),
                                                    T.access_ptr(B1_u8[0, 0], "r"),
                                                    tot_b_rows_fc1,
                                                    rb_b + nxt_k * 128 + 64 + half_n * 32,
                                                )
                                            T.call_extern("void", "ppu_cp_commit")
                                        elif warp == 1:
                                            T.call_extern(
                                                "void",
                                                "ppu_aiu_dma_a_swzl",
                                                T.access_ptr(sm[off_smA + nxt_st * smA_stage_u32], "w"),
                                                T.access_ptr(A_u8[0, 0], "r"),
                                                H,
                                                m_padded,
                                                bm,
                                                nxt_k * 128,
                                                m0,
                                            )
                                            T.call_extern("void", "ppu_cp_commit")
                                    if bk_i + 1 < NB_K_FC1:
                                        T.call_extern(
                                            "void",
                                            ld_s_v4,
                                            T.access_ptr(S1_u32[e_id, bn256, bk_i + 1, s_warp, g, 0], "r"),
                                            T.access_ptr(s_nxt[0], "w"),
                                        )
                                    b_st_off = st * smB_stage_u32
                                    a_st_off = off_smA + st * smA_stage_u32
                                    for kh in T.unroll(2):
                                        for sn in T.unroll(2):
                                            b_off = b_st_off + ((((kh * 16 if fc1_bn == 256 else kh * 8) + warp * 2 + sn) * 32) + lane) * 4
                                            T.call_extern(
                                                "void", "ppu_ld_s_v4", T.access_ptr(sm[b_off], "r"), T.access_ptr(b_raw[sn, 0], "w")
                                            )
                                        if use_fp4:
                                            s0_mx = T.call_extern("uint32", "ppu_v5_scale_to_ue8m0", s_cur[kh * 2 + 0])
                                            s1_mx = T.call_extern("uint32", "ppu_v5_scale_to_ue8m0", s_cur[kh * 2 + 1])
                                            for first in T.unroll(ahead):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    first * 16,
                                                    kh * 64,
                                                    T.access_ptr(a_reg[first, 0], "w"),
                                                )
                                            if use_pair:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_pair_v5",
                                                    T.access_ptr(b_raw[0, 0], "r"),
                                                    T.access_ptr(b_raw[1, 0], "r"),
                                                    s0_mx,
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[0, 0],
                                                    b_raw[0, 1],
                                                    b_raw[0, 2],
                                                    b_raw[0, 3],
                                                    s0_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[1, 0],
                                                    b_raw[1, 1],
                                                    b_raw[1, 2],
                                                    b_raw[1, 3],
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + ahead < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + ahead) * 16,
                                                        kh * 64,
                                                        T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                    )
                                                ai = bm_i % a_slots
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                            for first in T.unroll(ahead):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    first * 16,
                                                    kh * 64 + 32,
                                                    T.access_ptr(a_reg[first, 0], "w"),
                                                )
                                            if use_pair:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_pair_v5",
                                                    T.access_ptr(b_raw[0, 0], "r"),
                                                    T.access_ptr(b_raw[1, 0], "r"),
                                                    s0_mx,
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[0, 0],
                                                    b_raw[0, 1],
                                                    b_raw[0, 2],
                                                    b_raw[0, 3],
                                                    s0_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[1, 0],
                                                    b_raw[1, 1],
                                                    b_raw[1, 2],
                                                    b_raw[1, 3],
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + ahead < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + ahead) * 16,
                                                        kh * 64 + 32,
                                                        T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                    )
                                                ai = bm_i % a_slots
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                        elif batch_a:
                                            for bm_i in T.unroll(wm):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    bm_i * 16,
                                                    kh * 64,
                                                    T.access_ptr(a_reg[bm_i, 0], "w"),
                                                )
                                            for sn in T.unroll(2):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_dequant_k32_b",
                                                    b_raw[sn, 0],
                                                    b_raw[sn, 1],
                                                    s_cur[kh * 2 + sn],
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                for bm_i in T.unroll(wm):
                                                    T.ptx_mma(
                                                        "float32",
                                                        "m16n16k32",
                                                        "row",
                                                        "col",
                                                        "e4m3",
                                                        "e5m2",
                                                        "fp32",
                                                        a_reg.data,
                                                        bm_i * 4,
                                                        b_e5_0.data,
                                                        0,
                                                        acc.data,
                                                        (bm_i * 2 + sn) * 8,
                                                        T.bool(False),
                                                    )
                                            for bm_i in T.unroll(wm):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    bm_i * 16,
                                                    kh * 64 + 32,
                                                    T.access_ptr(a_reg[bm_i, 0], "w"),
                                                )
                                            for sn in T.unroll(2):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_dequant_k32_b",
                                                    b_raw[sn, 2],
                                                    b_raw[sn, 3],
                                                    s_cur[kh * 2 + sn],
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                for bm_i in T.unroll(wm):
                                                    T.ptx_mma(
                                                        "float32",
                                                        "m16n16k32",
                                                        "row",
                                                        "col",
                                                        "e4m3",
                                                        "e5m2",
                                                        "fp32",
                                                        a_reg.data,
                                                        bm_i * 4,
                                                        b_e5_0.data,
                                                        0,
                                                        acc.data,
                                                        (bm_i * 2 + sn) * 8,
                                                        T.bool(False),
                                                    )
                                        else:
                                            for first in T.unroll(ahead):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    first * 16,
                                                    kh * 64,
                                                    T.access_ptr(a_reg[first, 0], "w"),
                                                )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[0, 0],
                                                b_raw[0, 1],
                                                s_cur[kh * 2 + 0],
                                                0,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[1, 0],
                                                b_raw[1, 1],
                                                s_cur[kh * 2 + 1],
                                                0,
                                                T.access_ptr(b_e5_1[0], "w"),
                                            )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + ahead < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + ahead) * 16,
                                                        kh * 64,
                                                        T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                    )
                                                ai = bm_i % a_slots
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                            for first in T.unroll(ahead):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    first * 16,
                                                    kh * 64 + 32,
                                                    T.access_ptr(a_reg[first, 0], "w"),
                                                )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[0, 2],
                                                b_raw[0, 3],
                                                s_cur[kh * 2 + 0],
                                                1,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[1, 2],
                                                b_raw[1, 3],
                                                s_cur[kh * 2 + 1],
                                                1,
                                                T.access_ptr(b_e5_1[0], "w"),
                                            )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + ahead < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + ahead) * 16,
                                                        kh * 64 + 32,
                                                        T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                    )
                                                ai = bm_i % a_slots
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                    if bk_i + 1 < NB_K_FC1:
                                        if warp < 2:
                                            if stages == 2 or bk_i + 2 >= NB_K_FC1:
                                                T.call_extern("void", "ppu_cp_wait_0")
                                            else:
                                                T.call_extern("void", "ppu_cp_wait_1")
                                        for j4 in T.unroll(4):
                                            s_cur[j4] = s_nxt[j4]
                                        T.sync_threads()

                            for st in T.unroll(n_rem):
                                b_st_off = st * smB_stage_u32
                                a_st_off = off_smA + st * smA_stage_u32
                                for kh in T.unroll(2):
                                    for sn in T.unroll(2):
                                        b_off = b_st_off + ((((kh * 16 if fc1_bn == 256 else kh * 8) + warp * 2 + sn) * 32) + lane) * 4
                                        T.call_extern("void", "ppu_ld_s_v4", T.access_ptr(sm[b_off], "r"), T.access_ptr(b_raw[sn, 0], "w"))
                                    if use_fp4:
                                        s0_mx = T.call_extern("uint32", "ppu_v5_scale_to_ue8m0", s_cur[kh * 2 + 0])
                                        s1_mx = T.call_extern("uint32", "ppu_v5_scale_to_ue8m0", s_cur[kh * 2 + 1])
                                        for first in T.unroll(ahead):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                first * 16,
                                                kh * 64,
                                                T.access_ptr(a_reg[first, 0], "w"),
                                            )
                                        T.call_extern(
                                            "void",
                                            "ppu_fp4_dequant_k32_v5",
                                            b_raw[0, 0],
                                            b_raw[0, 1],
                                            b_raw[0, 2],
                                            b_raw[0, 3],
                                            s0_mx,
                                            T.access_ptr(id4[0], "r"),
                                            0,
                                            T.access_ptr(b_e5_0[0], "w"),
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_fp4_dequant_k32_v5",
                                            b_raw[1, 0],
                                            b_raw[1, 1],
                                            b_raw[1, 2],
                                            b_raw[1, 3],
                                            s1_mx,
                                            T.access_ptr(id4[0], "r"),
                                            0,
                                            T.access_ptr(b_e5_1[0], "w"),
                                        )
                                        for bm_i in T.unroll(wm):
                                            if bm_i + ahead < wm:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    (bm_i + ahead) * 16,
                                                    kh * 64,
                                                    T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                )
                                            ai = bm_i % a_slots
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_0.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 0) * 8,
                                                T.bool(False),
                                            )
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_1.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 1) * 8,
                                                T.bool(False),
                                            )
                                        for first in T.unroll(ahead):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                first * 16,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[first, 0], "w"),
                                            )
                                        T.call_extern(
                                            "void",
                                            "ppu_fp4_dequant_k32_v5",
                                            b_raw[0, 0],
                                            b_raw[0, 1],
                                            b_raw[0, 2],
                                            b_raw[0, 3],
                                            s0_mx,
                                            T.access_ptr(id4[0], "r"),
                                            1,
                                            T.access_ptr(b_e5_0[0], "w"),
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_fp4_dequant_k32_v5",
                                            b_raw[1, 0],
                                            b_raw[1, 1],
                                            b_raw[1, 2],
                                            b_raw[1, 3],
                                            s1_mx,
                                            T.access_ptr(id4[0], "r"),
                                            1,
                                            T.access_ptr(b_e5_1[0], "w"),
                                        )
                                        for bm_i in T.unroll(wm):
                                            if bm_i + ahead < wm:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    (bm_i + ahead) * 16,
                                                    kh * 64 + 32,
                                                    T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                )
                                            ai = bm_i % a_slots
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_0.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 0) * 8,
                                                T.bool(False),
                                            )
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_1.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 1) * 8,
                                                T.bool(False),
                                            )
                                    elif batch_a:
                                        for bm_i in T.unroll(wm):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                bm_i * 16,
                                                kh * 64,
                                                T.access_ptr(a_reg[bm_i, 0], "w"),
                                            )
                                        for sn in T.unroll(2):
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[sn, 0],
                                                b_raw[sn, 1],
                                                s_cur[kh * 2 + sn],
                                                0,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            for bm_i in T.unroll(wm):
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    bm_i * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + sn) * 8,
                                                    T.bool(False),
                                                )
                                        for bm_i in T.unroll(wm):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                bm_i * 16,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[bm_i, 0], "w"),
                                            )
                                        for sn in T.unroll(2):
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[sn, 2],
                                                b_raw[sn, 3],
                                                s_cur[kh * 2 + sn],
                                                1,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            for bm_i in T.unroll(wm):
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    bm_i * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + sn) * 8,
                                                    T.bool(False),
                                                )
                                    else:
                                        for first in T.unroll(ahead):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                first * 16,
                                                kh * 64,
                                                T.access_ptr(a_reg[first, 0], "w"),
                                            )
                                        T.call_extern(
                                            "void",
                                            "ppu_dequant_k32_b",
                                            b_raw[0, 0],
                                            b_raw[0, 1],
                                            s_cur[kh * 2 + 0],
                                            0,
                                            T.access_ptr(b_e5_0[0], "w"),
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_dequant_k32_b",
                                            b_raw[1, 0],
                                            b_raw[1, 1],
                                            s_cur[kh * 2 + 1],
                                            0,
                                            T.access_ptr(b_e5_1[0], "w"),
                                        )
                                        for bm_i in T.unroll(wm):
                                            if bm_i + ahead < wm:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    (bm_i + ahead) * 16,
                                                    kh * 64,
                                                    T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                )
                                            ai = bm_i % a_slots
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_0.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 0) * 8,
                                                T.bool(False),
                                            )
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_1.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 1) * 8,
                                                T.bool(False),
                                            )
                                        for first in T.unroll(ahead):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                first * 16,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[first, 0], "w"),
                                            )
                                        T.call_extern(
                                            "void",
                                            "ppu_dequant_k32_b",
                                            b_raw[0, 2],
                                            b_raw[0, 3],
                                            s_cur[kh * 2 + 0],
                                            1,
                                            T.access_ptr(b_e5_0[0], "w"),
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_dequant_k32_b",
                                            b_raw[1, 2],
                                            b_raw[1, 3],
                                            s_cur[kh * 2 + 1],
                                            1,
                                            T.access_ptr(b_e5_1[0], "w"),
                                        )
                                        for bm_i in T.unroll(wm):
                                            if bm_i + ahead < wm:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    (bm_i + ahead) * 16,
                                                    kh * 64 + 32,
                                                    T.access_ptr(a_reg[(bm_i + ahead) % a_slots, 0], "w"),
                                                )
                                            ai = bm_i % a_slots
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_0.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 0) * 8,
                                                T.bool(False),
                                            )
                                            T.ptx_mma(
                                                "float32",
                                                "m16n16k32",
                                                "row",
                                                "col",
                                                "e4m3",
                                                "e5m2",
                                                "fp32",
                                                a_reg.data,
                                                ai * 4,
                                                b_e5_1.data,
                                                0,
                                                acc.data,
                                                (bm_i * 2 + 1) * 8,
                                                T.bool(False),
                                            )

                        if prefetch_next:  # noqa: SIM102 - preserve nested DSL predicates
                            if jb + grid_x < tot_jobs:
                                # No warp may overwrite the final K stage until all MMA operands are read.
                                T.sync_threads()
                                nxt_job = jb + grid_x
                                nxt_m = tile_begin + nxt_job // nb_n
                                nxt_rb = (tmap[nxt_m, 0] * NB_N_FC1_256 + nxt_job % nb_n) * NB_K_FC1 * 128
                                if warp == 0:
                                    for p in T.unroll(stages - 1):
                                        T.call_extern(
                                            "void",
                                            dma_b_16k,
                                            T.access_ptr(sm[p * smB_stage_u32], "w"),
                                            T.access_ptr(B1_u8[0, 0], "r"),
                                            tot_b_rows_fc1,
                                            nxt_rb + p * 128,
                                        )
                                        T.call_extern("void", "ppu_cp_commit")
                                elif warp == 1:
                                    for p in T.unroll(stages - 1):
                                        T.call_extern(
                                            "void",
                                            "ppu_aiu_dma_a_swzl",
                                            T.access_ptr(sm[off_smA + p * smA_stage_u32], "w"),
                                            T.access_ptr(A_u8[0, 0], "r"),
                                            H,
                                            m_padded,
                                            bm,
                                            p * 128,
                                            tmap[nxt_m, 1],
                                        )
                                        T.call_extern("void", "ppu_cp_commit")

                        out_col_base = bn_i * (fc1_bn // 4)
                        for bm_i in T.unroll(wm):
                            r0_l = bm_i * 16 + g
                            r1_l = r0_l + 8
                            s0 = sm_f32[off_as + r0_l]
                            s1 = sm_f32[off_as + r1_l]
                            for sn in T.unroll(2):
                                sc0_r0 = T.call_extern("float32", swiglu, acc[bm_i, sn, 0] * s0, acc[bm_i, sn, 1] * s0, swiglu_limit)
                                sc1_r0 = T.call_extern("float32", swiglu, acc[bm_i, sn, 4] * s0, acc[bm_i, sn, 5] * s0, swiglu_limit)
                                sc0_r1 = T.call_extern("float32", swiglu, acc[bm_i, sn, 2] * s1, acc[bm_i, sn, 3] * s1, swiglu_limit)
                                sc1_r1 = T.call_extern("float32", swiglu, acc[bm_i, sn, 6] * s1, acc[bm_i, sn, 7] * s1, swiglu_limit)
                                if pack_mid:
                                    u_col = out_col_base + (warp * 2 + sn) * 4 + (c4 >> 1) + 2 * (c4 & 1)
                                    word0 = T.call_extern("uint32", "ppu_fc1_mid_pair", sc0_r0, sc1_r0)
                                    word1 = T.call_extern("uint32", "ppu_fc1_mid_pair", sc0_r1, sc1_r1)
                                    if r0_l < vr:
                                        mid_bf16_u32[m0 + r0_l, u_col] = word0
                                    if r1_l < vr:
                                        mid_bf16_u32[m0 + r1_l, u_col] = word1
                                else:
                                    p0_r0 = T.call_extern("float32", "ppu_shfl_xor_f32", sc0_r0, 1)
                                    p1_r0 = T.call_extern("float32", "ppu_shfl_xor_f32", sc1_r0, 1)
                                    p0_r1 = T.call_extern("float32", "ppu_shfl_xor_f32", sc0_r1, 1)
                                    p1_r1 = T.call_extern("float32", "ppu_shfl_xor_f32", sc1_r1, 1)
                                    w_lo_r0 = T.call_extern("uint32", "ppu_pack_bf16x2", sc0_r0, p0_r0)
                                    w_hi_r0 = T.call_extern("uint32", "ppu_pack_bf16x2", sc1_r0, p1_r0)
                                    w_lo_r1 = T.call_extern("uint32", "ppu_pack_bf16x2", sc0_r1, p0_r1)
                                    w_hi_r1 = T.call_extern("uint32", "ppu_pack_bf16x2", sc1_r1, p1_r1)
                                    swp_r0 = T.call_extern("uint32", "ppu_shfl_xor_u32", T.if_then_else(c4 == 0, w_hi_r0, w_lo_r0), 2)
                                    swp_r1 = T.call_extern("uint32", "ppu_shfl_xor_u32", T.if_then_else(c4 == 0, w_hi_r1, w_lo_r1), 2)
                                    if (c4 & 1) == 0:
                                        u_col = out_col_base + (warp * 2 + sn) * 4 + c4
                                        v0_r0 = T.if_then_else(c4 == 0, w_lo_r0, swp_r0)
                                        v1_r0 = T.if_then_else(c4 == 0, swp_r0, w_hi_r0)
                                        v0_r1 = T.if_then_else(c4 == 0, w_lo_r1, swp_r1)
                                        v1_r1 = T.if_then_else(c4 == 0, swp_r1, w_hi_r1)
                                        if r0_l < vr:
                                            T.call_extern(
                                                "void", "ppu_st_wb_v2_ptr", T.access_ptr(mid_bf16_u32[m0 + r0_l, u_col], "w"), v0_r0, v1_r0
                                            )
                                        if r1_l < vr:
                                            T.call_extern(
                                                "void", "ppu_st_wb_v2_ptr", T.access_ptr(mid_bf16_u32[m0 + r1_l, u_col], "w"), v0_r1, v1_r1
                                            )
                        T.sync_threads()
                        jb = jb + grid_x

        return dsv41_ep64_fc1_single

    return build()


@lru_cache(maxsize=128)
def compile_ep64_fc2_single(
    bm: int = 128,
    fc2_bn: int = 256,
    engine: str = "prmt",
    stages: int = 3,
    min_blocks: int = 2,
    e_local: int = 6,
    l2_weights: bool = False,
    combine_fp8: bool = False,
    is_tail: bool = False,
    has_tail_kernel: bool = False,
    fast_flags: bool = False,
    topk: int = TOPK,
    t_max: int = HIGH_T_MAX,
    e_slots: int = MAX_E_LOCAL,
    max_rows: int = MAX_ROWS,
    max_tiles: int = MAX_TILES,
    pull_only: bool = True,
):
    """Zero-Bloat Single-Loop EP64 W4A8 FC2 + Anti-Incast Rotated MNNVL-64 Scatter + SMEM Peer Cache."""
    assert engine in ("fp4", "prmt")
    assert bm % 16 == 0 and 16 <= bm <= 176
    assert stages in (2, 3) and fc2_bn in (128, 256) and 1 <= e_local <= MAX_E_LOCAL and 1 <= topk <= TOPK
    if fc2_bn == 128:
        assert not combine_fp8, "fc2_bn=128 supports BF16 256B bulk scatter"
    _, _, _, _, off_out, off_out_s, slot_stride, _ = _ep64_sym_layout(
        t_max,
        topk,
        e_slots,
        pull_only=pull_only,
    )

    tot_b_rows_fc2 = e_local * NB_N_FC2_256 * NB_K_FC2 * 128
    n_warps = 8 if fc2_bn == 256 else 4
    threads = n_warps * 32
    nb_n2 = H // fc2_bn
    wm = bm // 16

    smB_stage_u32 = 4096 if fc2_bn == 256 else 2048
    smA_stage_u32 = bm * 32
    off_smA = stages * smB_stage_u32
    mainloop_u32 = off_smA + stages * smA_stage_u32
    epi_stride = 68 if (combine_fp8 or fc2_bn == 128) else 132
    epi_u32 = bm * (78 if combine_fp8 else epi_stride)
    off_as = max(mainloop_u32, epi_u32)
    off_hm = off_as + bm
    off_peers = (off_hm + bm + 1) & ~1
    off_meta = off_peers + R * 2
    tot_sm_u32 = off_meta + 8
    off_bmax = bm * 68
    off_bsc = off_bmax + bm * 8
    assert tot_sm_u32 * 4 * min_blocks <= 256 * 1024, f"EP64 FC2 SMEM overflow: {tot_sm_u32 * 4} B x mb={min_blocks} > 256 KiB"
    grid_x = 39 * min_blocks
    use_fp4 = engine == "fp4"
    use_pair = use_fp4 and (min_blocks <= 2)
    batch_a = (not use_fp4) and (bm <= 144) and (min_blocks <= 2 or bm <= 64)
    a_slots = wm if batch_a else 2
    dma_b_16k = "ppu_aiu_dma_16k_l2" if l2_weights else "ppu_aiu_dma_16k_rt"
    dma_b_4k = "ppu_aiu_dma_4k_l2" if l2_weights else "ppu_aiu_dma_4k_rt"
    ld_s_v4 = "ppu_ld_ca_v4" if l2_weights else "ppu_ld_cs_v4"
    cnt_off = C_N_TAIL2 if is_tail else C_N_BIG2
    pass_cfgs = PASS_CFGS_GEMM_FAST if fast_flags else PASS_CFGS_LOW_REG

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(pass_cfgs))
    def build():
        @T.prim_func
        def dsv41_ep64_fc2_single(
            A_u8: T.Tensor((max_rows, I), "uint8"),
            As_f32: T.Tensor((max_rows,), "float32"),
            B2_u8: T.Tensor((tot_b_rows_fc2, 128), "uint8"),
            S2_u32: T.Tensor((e_local, NB_N_FC2_256, NB_K_FC2, 8, 8, 4), "uint32"),
            hit_meta: T.Tensor((max_rows,), "uint32"),
            tmap: T.Tensor((max_tiles, 3), "int32"),
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            inv_scale2: T.float32,
            rank: T.int32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(DSV41_EP64_INTRINSICS)
                T.attr(None, "tl.min_blocks_per_sm", min_blocks)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32
                g = lane // 4
                c4 = lane % 4

                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                n_tiles = state_i32[st_base + cnt_off]
                n_tail2 = state_i32[st_base + C_N_TAIL2]

                should_run = (n_tiles > 0) if is_tail else True
                if should_run:
                    sym_slot_b = (T.cast(SYM_HEADER, "uint64") + T.cast(slot, "uint64") * T.cast(slot_stride, "uint64")) * T.uint64(4)
                    sm = T.alloc_shared((tot_sm_u32,), "uint32")
                    sm_f32 = T.view(sm, (tot_sm_u32,), "float32")
                    sm_i32 = T.view(sm, (tot_sm_u32,), "int32")
                    if tx < R:
                        T.call_extern(
                            "void",
                            "ppu_store_peer_split",
                            T.access_ptr(sm[off_peers], "w"),
                            T.access_ptr(sm[off_peers + R], "w"),
                            tx,
                            T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), tx),
                        )
                    T.sync_threads()

                    did_any = T.alloc_var("int32", init=0)
                    if n_tiles > 0:
                        m_padded = state_i32[st_base + C_M_PADDED]
                        id4 = T.alloc_local((4,), "uint32")
                        if use_fp4:
                            T.call_extern("void", "ppu_init_id4_v5", lane, T.access_ptr(id4[0], "w"))
                        a_reg = T.alloc_local((a_slots, 4), "uint32")
                        b_raw = T.alloc_local((2, 4), "uint32")
                        b_e5_0 = T.alloc_local((4,), "uint32")
                        b_e5_1 = T.alloc_local((4,), "uint32")
                        s_cur = T.alloc_local((4,), "uint32")
                        s_nxt = T.alloc_local((4,), "uint32")
                        acc = T.alloc_local((wm, 2, 8), "float32")

                        n_full2 = NB_K_FC2 // stages
                        tot_jobs = n_tiles * nb_n2

                        jb = T.alloc_var("int32", init=bx)
                        while jb < tot_jobs:
                            did_any = 1
                            if l2_weights:
                                bn2 = jb // n_tiles
                                m_tid = jb % n_tiles
                            else:
                                m_tid = jb // nb_n2
                                bn2 = jb % nb_n2
                            e_id = tmap[m_tid, 0]
                            m0 = tmap[m_tid, 1]
                            vr = tmap[m_tid, 2]
                            if tx < bm:
                                sm_f32[off_as + tx] = T.if_then_else(tx < vr, As_f32[m0 + tx] * inv_scale2, T.float32(0))
                                sm[off_hm + tx] = T.if_then_else(tx < vr, hit_meta[m0 + tx], T.uint32(0xFFFFFFFF))
                            bn256 = bn2 if fc2_bn == 256 else (bn2 // 2)
                            half_n = 0 if fc2_bn == 256 else (bn2 & 1)
                            s_warp = warp if fc2_bn == 256 else (half_n * 4 + warp)
                            rb_b2 = (e_id * NB_N_FC2_256 + bn256) * NB_K_FC2 * 128

                            if warp == 0:
                                for p in T.unroll(stages - 1):
                                    if fc2_bn == 256:
                                        T.call_extern(
                                            "void",
                                            dma_b_16k,
                                            T.access_ptr(sm[p * smB_stage_u32], "w"),
                                            T.access_ptr(B2_u8[0, 0], "r"),
                                            tot_b_rows_fc2,
                                            rb_b2 + p * 128,
                                        )
                                    else:
                                        T.call_extern(
                                            "void",
                                            dma_b_4k,
                                            T.access_ptr(sm[p * smB_stage_u32], "w"),
                                            T.access_ptr(B2_u8[0, 0], "r"),
                                            tot_b_rows_fc2,
                                            rb_b2 + p * 128 + half_n * 32,
                                        )
                                        T.call_extern(
                                            "void",
                                            dma_b_4k,
                                            T.access_ptr(sm[p * smB_stage_u32 + 1024], "w"),
                                            T.access_ptr(B2_u8[0, 0], "r"),
                                            tot_b_rows_fc2,
                                            rb_b2 + p * 128 + 64 + half_n * 32,
                                        )
                                    T.call_extern("void", "ppu_cp_commit")
                            elif warp == 1:
                                for p in T.unroll(stages - 1):
                                    T.call_extern(
                                        "void",
                                        "ppu_aiu_dma_a_swzl",
                                        T.access_ptr(sm[off_smA + p * smA_stage_u32], "w"),
                                        T.access_ptr(A_u8[0, 0], "r"),
                                        I,
                                        m_padded,
                                        bm,
                                        p * 128,
                                        m0,
                                    )
                                    T.call_extern("void", "ppu_cp_commit")
                            if warp < 2:
                                if stages == 2:
                                    T.call_extern("void", "ppu_cp_wait_0")
                                else:
                                    T.call_extern("void", "ppu_cp_wait_1")
                            T.call_extern(
                                "void", ld_s_v4, T.access_ptr(S2_u32[e_id, bn256, 0, s_warp, g, 0], "r"), T.access_ptr(s_cur[0], "w")
                            )
                            T.sync_threads()

                            T.clear(acc)
                            for ko in T.serial(n_full2):
                                for st in T.unroll(stages):
                                    bk_i = ko * stages + st
                                    nxt_k = bk_i + (stages - 1)
                                    nxt_st = (st + stages - 1) % stages
                                    if nxt_k < NB_K_FC2:
                                        if warp == 0:
                                            if fc2_bn == 256:
                                                T.call_extern(
                                                    "void",
                                                    dma_b_16k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32], "w"),
                                                    T.access_ptr(B2_u8[0, 0], "r"),
                                                    tot_b_rows_fc2,
                                                    rb_b2 + nxt_k * 128,
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    dma_b_4k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32], "w"),
                                                    T.access_ptr(B2_u8[0, 0], "r"),
                                                    tot_b_rows_fc2,
                                                    rb_b2 + nxt_k * 128 + half_n * 32,
                                                )
                                                T.call_extern(
                                                    "void",
                                                    dma_b_4k,
                                                    T.access_ptr(sm[nxt_st * smB_stage_u32 + 1024], "w"),
                                                    T.access_ptr(B2_u8[0, 0], "r"),
                                                    tot_b_rows_fc2,
                                                    rb_b2 + nxt_k * 128 + 64 + half_n * 32,
                                                )
                                            T.call_extern("void", "ppu_cp_commit")
                                        elif warp == 1:
                                            T.call_extern(
                                                "void",
                                                "ppu_aiu_dma_a_swzl",
                                                T.access_ptr(sm[off_smA + nxt_st * smA_stage_u32], "w"),
                                                T.access_ptr(A_u8[0, 0], "r"),
                                                I,
                                                m_padded,
                                                bm,
                                                nxt_k * 128,
                                                m0,
                                            )
                                            T.call_extern("void", "ppu_cp_commit")
                                    if bk_i + 1 < NB_K_FC2:
                                        T.call_extern(
                                            "void",
                                            ld_s_v4,
                                            T.access_ptr(S2_u32[e_id, bn256, bk_i + 1, s_warp, g, 0], "r"),
                                            T.access_ptr(s_nxt[0], "w"),
                                        )
                                    b_st_off = st * smB_stage_u32
                                    a_st_off = off_smA + st * smA_stage_u32
                                    for kh in T.unroll(2):
                                        for sn in T.unroll(2):
                                            b_off = b_st_off + ((((kh * 16 if fc2_bn == 256 else kh * 8) + warp * 2 + sn) * 32) + lane) * 4
                                            T.call_extern(
                                                "void", "ppu_ld_s_v4", T.access_ptr(sm[b_off], "r"), T.access_ptr(b_raw[sn, 0], "w")
                                            )
                                        if use_fp4:
                                            s0_mx = T.call_extern("uint32", "ppu_v5_scale_to_ue8m0", s_cur[kh * 2 + 0])
                                            s1_mx = T.call_extern("uint32", "ppu_v5_scale_to_ue8m0", s_cur[kh * 2 + 1])
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                0,
                                                kh * 64,
                                                T.access_ptr(a_reg[0, 0], "w"),
                                            )
                                            if use_pair:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_pair_v5",
                                                    T.access_ptr(b_raw[0, 0], "r"),
                                                    T.access_ptr(b_raw[1, 0], "r"),
                                                    s0_mx,
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[0, 0],
                                                    b_raw[0, 1],
                                                    b_raw[0, 2],
                                                    b_raw[0, 3],
                                                    s0_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[1, 0],
                                                    b_raw[1, 1],
                                                    b_raw[1, 2],
                                                    b_raw[1, 3],
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + 1 < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + 1) * 16,
                                                        kh * 64,
                                                        T.access_ptr(a_reg[(bm_i + 1) & 1, 0], "w"),
                                                    )
                                                ai = bm_i & 1
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                0,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[0, 0], "w"),
                                            )
                                            if use_pair:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_pair_v5",
                                                    T.access_ptr(b_raw[0, 0], "r"),
                                                    T.access_ptr(b_raw[1, 0], "r"),
                                                    s0_mx,
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[0, 0],
                                                    b_raw[0, 1],
                                                    b_raw[0, 2],
                                                    b_raw[0, 3],
                                                    s0_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[1, 0],
                                                    b_raw[1, 1],
                                                    b_raw[1, 2],
                                                    b_raw[1, 3],
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + 1 < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + 1) * 16,
                                                        kh * 64 + 32,
                                                        T.access_ptr(a_reg[(bm_i + 1) & 1, 0], "w"),
                                                    )
                                                ai = bm_i & 1
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                        elif batch_a:
                                            for bm_i in T.unroll(wm):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    bm_i * 16,
                                                    kh * 64,
                                                    T.access_ptr(a_reg[bm_i, 0], "w"),
                                                )
                                            for sn in T.unroll(2):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_dequant_k32_b",
                                                    b_raw[sn, 0],
                                                    b_raw[sn, 1],
                                                    s_cur[kh * 2 + sn],
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                for bm_i in T.unroll(wm):
                                                    T.ptx_mma(
                                                        "float32",
                                                        "m16n16k32",
                                                        "row",
                                                        "col",
                                                        "e4m3",
                                                        "e5m2",
                                                        "fp32",
                                                        a_reg.data,
                                                        bm_i * 4,
                                                        b_e5_0.data,
                                                        0,
                                                        acc.data,
                                                        (bm_i * 2 + sn) * 8,
                                                        T.bool(False),
                                                    )
                                            for bm_i in T.unroll(wm):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    bm_i * 16,
                                                    kh * 64 + 32,
                                                    T.access_ptr(a_reg[bm_i, 0], "w"),
                                                )
                                            for sn in T.unroll(2):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_dequant_k32_b",
                                                    b_raw[sn, 2],
                                                    b_raw[sn, 3],
                                                    s_cur[kh * 2 + sn],
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                for bm_i in T.unroll(wm):
                                                    T.ptx_mma(
                                                        "float32",
                                                        "m16n16k32",
                                                        "row",
                                                        "col",
                                                        "e4m3",
                                                        "e5m2",
                                                        "fp32",
                                                        a_reg.data,
                                                        bm_i * 4,
                                                        b_e5_0.data,
                                                        0,
                                                        acc.data,
                                                        (bm_i * 2 + sn) * 8,
                                                        T.bool(False),
                                                    )
                                        else:
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                0,
                                                kh * 64,
                                                T.access_ptr(a_reg[0, 0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[0, 0],
                                                b_raw[0, 1],
                                                s_cur[kh * 2 + 0],
                                                0,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[1, 0],
                                                b_raw[1, 1],
                                                s_cur[kh * 2 + 1],
                                                0,
                                                T.access_ptr(b_e5_1[0], "w"),
                                            )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + 1 < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + 1) * 16,
                                                        kh * 64,
                                                        T.access_ptr(a_reg[(bm_i + 1) & 1, 0], "w"),
                                                    )
                                                ai = bm_i & 1
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                0,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[0, 0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[0, 2],
                                                b_raw[0, 3],
                                                s_cur[kh * 2 + 0],
                                                1,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[1, 2],
                                                b_raw[1, 3],
                                                s_cur[kh * 2 + 1],
                                                1,
                                                T.access_ptr(b_e5_1[0], "w"),
                                            )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + 1 < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + 1) * 16,
                                                        kh * 64 + 32,
                                                        T.access_ptr(a_reg[(bm_i + 1) & 1, 0], "w"),
                                                    )
                                                ai = bm_i & 1
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                    if bk_i + 1 < NB_K_FC2:
                                        if warp < 2:
                                            if stages == 2 or bk_i + 2 >= NB_K_FC2:
                                                T.call_extern("void", "ppu_cp_wait_0")
                                            else:
                                                T.call_extern("void", "ppu_cp_wait_1")
                                        for j4 in T.unroll(4):
                                            s_cur[j4] = s_nxt[j4]
                                        T.sync_threads()

                            T.sync_threads()
                            rot = T.if_then_else(vr > 0, (rank * 17 + bn2 * 7 + m_tid * 13) % T.max(vr, 1), 0)
                            if combine_fp8:
                                for bm_i in T.unroll(wm):
                                    r0_l = bm_i * 16 + g
                                    r1_l = r0_l + 8
                                    s0 = sm_f32[off_as + r0_l]
                                    s1 = sm_f32[off_as + r1_l]
                                    mx0 = T.alloc_var("float32", init=T.float32(0))
                                    mx1 = T.alloc_var("float32", init=T.float32(0))
                                    for sn in T.unroll(2):
                                        mx0 = T.max(
                                            mx0,
                                            T.max(
                                                T.max(T.abs(acc[bm_i, sn, 0]), T.abs(acc[bm_i, sn, 1])),
                                                T.max(T.abs(acc[bm_i, sn, 4]), T.abs(acc[bm_i, sn, 5])),
                                            ),
                                        )
                                        mx1 = T.max(
                                            mx1,
                                            T.max(
                                                T.max(T.abs(acc[bm_i, sn, 2]), T.abs(acc[bm_i, sn, 3])),
                                                T.max(T.abs(acc[bm_i, sn, 6]), T.abs(acc[bm_i, sn, 7])),
                                            ),
                                        )
                                    mx0 = mx0 * T.abs(s0)
                                    mx1 = mx1 * T.abs(s1)
                                    mx0 = T.max(mx0, T.call_extern("float32", "ppu_shfl_xor_f32", mx0, 1))
                                    mx0 = T.max(mx0, T.call_extern("float32", "ppu_shfl_xor_f32", mx0, 2))
                                    mx1 = T.max(mx1, T.call_extern("float32", "ppu_shfl_xor_f32", mx1, 1))
                                    mx1 = T.max(mx1, T.call_extern("float32", "ppu_shfl_xor_f32", mx1, 2))
                                    if c4 == 0:
                                        sm_f32[off_bmax + r0_l * 8 + warp] = mx0
                                        sm_f32[off_bmax + r1_l * 8 + warp] = mx1
                                T.sync_threads()
                                wgrp = (warp // 4) * 4
                                blk_id = warp // 4
                                for bm_i in T.unroll(wm):
                                    r0_l = bm_i * 16 + g
                                    r1_l = r0_l + 8
                                    s0 = sm_f32[off_as + r0_l]
                                    s1 = sm_f32[off_as + r1_l]
                                    b0 = T.max(
                                        T.max(sm_f32[off_bmax + r0_l * 8 + wgrp + 0], sm_f32[off_bmax + r0_l * 8 + wgrp + 1]),
                                        T.max(sm_f32[off_bmax + r0_l * 8 + wgrp + 2], sm_f32[off_bmax + r0_l * 8 + wgrp + 3]),
                                    )
                                    b1 = T.max(
                                        T.max(sm_f32[off_bmax + r1_l * 8 + wgrp + 0], sm_f32[off_bmax + r1_l * 8 + wgrp + 1]),
                                        T.max(sm_f32[off_bmax + r1_l * 8 + wgrp + 2], sm_f32[off_bmax + r1_l * 8 + wgrp + 3]),
                                    )
                                    sc0 = T.max(b0, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                                    sc1 = T.max(b1, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                                    inv0 = s0 / sc0
                                    inv1 = s1 / sc1
                                    if (warp & 3) == 0 and c4 == 0:
                                        sm_f32[off_bsc + r0_l * 2 + blk_id] = sc0
                                        sm_f32[off_bsc + r1_l * 2 + blk_id] = sc1
                                    for sn in T.unroll(2):
                                        v0_a = acc[bm_i, sn, 0]
                                        v0_b = acc[bm_i, sn, 1]
                                        v0_c = T.call_extern("float32", "ppu_shfl_xor_f32", v0_a, 1)
                                        v0_d = T.call_extern("float32", "ppu_shfl_xor_f32", v0_b, 1)
                                        v0_e = acc[bm_i, sn, 4]
                                        v0_f = acc[bm_i, sn, 5]
                                        v0_g = T.call_extern("float32", "ppu_shfl_xor_f32", v0_e, 1)
                                        v0_h = T.call_extern("float32", "ppu_shfl_xor_f32", v0_f, 1)
                                        v1_a = acc[bm_i, sn, 2]
                                        v1_b = acc[bm_i, sn, 3]
                                        v1_c = T.call_extern("float32", "ppu_shfl_xor_f32", v1_a, 1)
                                        v1_d = T.call_extern("float32", "ppu_shfl_xor_f32", v1_b, 1)
                                        v1_e = acc[bm_i, sn, 6]
                                        v1_f = acc[bm_i, sn, 7]
                                        v1_g = T.call_extern("float32", "ppu_shfl_xor_f32", v1_e, 1)
                                        v1_h = T.call_extern("float32", "ppu_shfl_xor_f32", v1_f, 1)
                                        if (c4 & 1) == 0:
                                            qc = (warp * 2 + sn) * 4 + (c4 // 2)
                                            sm[r0_l * 68 + qc] = T.call_extern("uint32", "ppu_pack_e4m3x4_s", v0_a, v0_b, v0_c, v0_d, inv0)
                                            sm[r0_l * 68 + qc + 2] = T.call_extern(
                                                "uint32", "ppu_pack_e4m3x4_s", v0_e, v0_f, v0_g, v0_h, inv0
                                            )
                                            sm[r1_l * 68 + qc] = T.call_extern("uint32", "ppu_pack_e4m3x4_s", v1_a, v1_b, v1_c, v1_d, inv1)
                                            sm[r1_l * 68 + qc + 2] = T.call_extern(
                                                "uint32", "ppu_pack_e4m3x4_s", v1_e, v1_f, v1_g, v1_h, inv1
                                            )
                                T.sync_threads()
                                rr_raw = T.alloc_var("int32", init=warp)
                                while rr_raw < vr:
                                    rr = T.if_then_else(rr_raw + rot < vr, rr_raw + rot, rr_raw + rot - vr)
                                    hm = sm[off_hm + rr]
                                    if hm != T.uint32(0xFFFFFFFF):
                                        dst_r = T.cast((hm >> T.uint32(20)) & T.uint32(63), "int32")
                                        dst_t = T.cast((hm >> T.uint32(4)) & T.uint32(0xFFFF), "int32")
                                        dst_k = T.cast(hm & T.uint32(0xF), "int32")
                                        p_base = T.call_extern(
                                            "uint64",
                                            "ppu_load_peer_split",
                                            T.access_ptr(sm[off_peers], "r"),
                                            T.access_ptr(sm[off_peers + R], "r"),
                                            dst_r,
                                        )
                                        is_loc = T.if_then_else(dst_r == rank, 1, 0)
                                        dst_q_b = (
                                            sym_slot_b
                                            + T.cast(off_out, "uint64") * T.uint64(4)
                                            + T.cast((dst_t * topk + dst_k) * H + bn2 * 256, "uint64")
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_st_bulk_smem_to_peer_256b",
                                            p_base + dst_q_b,
                                            is_loc,
                                            T.access_ptr(sm[rr * 68], "r"),
                                        )
                                        if lane == 0:
                                            dst_s_b = sym_slot_b + T.cast(
                                                off_out_s + (dst_t * topk + dst_k) * BLK128_SCALES + bn2 * 2, "uint64"
                                            ) * T.uint64(4)
                                            T.call_extern(
                                                "void",
                                                "ppu_stbl_v2_f32",
                                                p_base + dst_s_b,
                                                sm_f32[off_bsc + rr * 2 + 0],
                                                sm_f32[off_bsc + rr * 2 + 1],
                                            )
                                    rr_raw = rr_raw + 8
                            else:
                                for bm_i in T.unroll(wm):
                                    r0_l = bm_i * 16 + g
                                    r1_l = r0_l + 8
                                    s0 = sm_f32[off_as + r0_l]
                                    s1 = sm_f32[off_as + r1_l]
                                    for sn in T.unroll(2):
                                        oc0 = (warp * 2 + sn) * 8 + c4
                                        sm[r0_l * epi_stride + oc0] = T.call_extern(
                                            "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 0] * s0, acc[bm_i, sn, 1] * s0
                                        )
                                        sm[r0_l * epi_stride + oc0 + 4] = T.call_extern(
                                            "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 4] * s0, acc[bm_i, sn, 5] * s0
                                        )
                                        sm[r1_l * epi_stride + oc0] = T.call_extern(
                                            "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 2] * s1, acc[bm_i, sn, 3] * s1
                                        )
                                        sm[r1_l * epi_stride + oc0 + 4] = T.call_extern(
                                            "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 6] * s1, acc[bm_i, sn, 7] * s1
                                        )
                                T.sync_threads()
                                rr_raw = T.alloc_var("int32", init=warp)
                                while rr_raw < vr:
                                    rr = T.if_then_else(rr_raw + rot < vr, rr_raw + rot, rr_raw + rot - vr)
                                    hm = sm[off_hm + rr]
                                    if hm != T.uint32(0xFFFFFFFF):
                                        dst_r = T.cast((hm >> T.uint32(20)) & T.uint32(63), "int32")
                                        dst_t = T.cast((hm >> T.uint32(4)) & T.uint32(0xFFFF), "int32")
                                        dst_k = T.cast(hm & T.uint32(0xF), "int32")
                                        p_base = T.call_extern(
                                            "uint64",
                                            "ppu_load_peer_split",
                                            T.access_ptr(sm[off_peers], "r"),
                                            T.access_ptr(sm[off_peers + R], "r"),
                                            dst_r,
                                        )
                                        is_loc = T.if_then_else(dst_r == rank, 1, 0)
                                        if fc2_bn == 256:
                                            dst_off_b = sym_slot_b + T.cast(
                                                off_out + (dst_t * topk + dst_k) * (H // 2) + bn2 * 128, "uint64"
                                            ) * T.uint64(4)
                                            T.call_extern(
                                                "void",
                                                "ppu_st_bulk_smem_to_peer_512b",
                                                p_base + dst_off_b,
                                                is_loc,
                                                T.access_ptr(sm[rr * epi_stride], "r"),
                                            )
                                        else:
                                            dst_off_b = sym_slot_b + T.cast(
                                                off_out + (dst_t * topk + dst_k) * (H // 2) + bn2 * 64, "uint64"
                                            ) * T.uint64(4)
                                            T.call_extern(
                                                "void",
                                                "ppu_st_bulk_smem_to_peer_256b",
                                                p_base + dst_off_b,
                                                is_loc,
                                                T.access_ptr(sm[rr * epi_stride], "r"),
                                            )
                                    rr_raw = rr_raw + n_warps
                            T.sync_threads()
                            jb = jb + grid_x

                    if did_any != 0:
                        T.call_extern("void", "ppu_wait_remote_stores")
                        T.call_extern("void", "ppu_warp_fence_sys_uncache")
                    T.sync_threads()

                    do_signal = True if (is_tail or not has_tail_kernel) else (n_tail2 == 0)
                    if do_signal:
                        if tx == 0:
                            sm_i32[off_meta] = T.call_extern(
                                "int32", "ppu_gpu_add_acqrel_i32", T.access_ptr(state_i32[st_base + C_FC2_DONE], "w"), 1
                            )
                        T.sync_threads()
                        if sm_i32[off_meta] == grid_x - 1:  # noqa: SIM102 - preserve nested DSL predicates
                            if tx < R:
                                peer_r = (rank + tx) & 63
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
                                    p_base + T.cast((SYM_RET_FLAG_OFF + rank * FLAG_STRIDE_U32) * 4, "uint64"),
                                    T.cast(ep, "uint32"),
                                )

        return dsv41_ep64_fc2_single

    return build()


@lru_cache(maxsize=64)
def compile_ep64_fc2_pipelined(
    bm: int = 128,
    engine: str = "prmt",
    min_blocks: int = 2,
    e_local: int = 6,
    l2_weights: bool = False,
    combine_fp8: bool = False,
    has_tail_kernel: bool = False,
    fast_flags: bool = False,
    topk: int = TOPK,
    t_max: int = HIGH_T_MAX,
    e_slots: int = MAX_E_LOCAL,
    max_rows: int = MAX_ROWS,
    max_tiles: int = MAX_TILES,
    pull_only: bool = True,
    stream_jobs: bool = False,
    short_rows: int = 32,
):
    """K-Loop-Interleaved Persistent Scatter FC2 (BF16 BM=64/128/144/160 and optional blk128 FP8 BM=64/128/176)."""
    assert engine in ("fp4", "prmt")
    assert bm in (64, 128, 144, 160, 176) and 1 <= e_local <= MAX_E_LOCAL and 1 <= topk <= TOPK
    if stream_jobs:
        # The compact path keeps all A fragments live and reuses the full-tile
        # accumulator stride. Each iteration handles exactly sixteen rows.
        assert 16 <= short_rows < bm and short_rows % 16 == 0 and min_blocks <= 2
        assert bm in (128, 144, 160) and not combine_fp8 and not l2_weights and engine == "prmt"
        # BM160 holds only two A fragments at a time in the full loop.
        assert bm <= 144 or short_rows <= 32
    if bm == 176:
        assert combine_fp8, "BM=176 pipelined FC2 requires combine_fp8=True to fit 256 KiB at mb=2"
    _, _, _, _, off_out, off_out_s, slot_stride, _ = _ep64_sym_layout(
        t_max,
        topk,
        e_slots,
        pull_only=pull_only,
    )
    stages = 2
    tot_b_rows_fc2 = e_local * NB_N_FC2_256 * NB_K_FC2 * 128
    threads = 256
    wm = bm // 16
    imm_rows = 64 if (bm == 160 and not combine_fp8) else (32 if bm in (144, 176) else 16)
    imm_wm = imm_rows // 16
    defer_rows = bm - imm_rows
    defer_wm = wm - imm_wm
    k_defer_steps = defer_rows // 8  # 6 (bm=64), 14 (bm=128/144), 12 (bm=160), 18 (bm=176) <= NB_K_FC2=18
    epi_stride = 68 if combine_fp8 else 132
    epi_rows = max(defer_rows, imm_rows)

    smB_stage_u32 = 4096
    smA_stage_u32 = bm * 32
    off_smA = stages * smB_stage_u32
    off_epi = off_smA + stages * smA_stage_u32
    off_bsc = off_epi + epi_rows * epi_stride
    off_as = off_bsc + (epi_rows * 2 if combine_fp8 else 0)
    off_peers = (off_as + bm + 1) & ~1
    off_meta = off_peers + R * 2
    tot_sm_u32 = off_meta + 8
    assert tot_sm_u32 * 4 * min_blocks <= 256 * 1024, f"EP64 Pipelined FC2 SMEM overflow: {tot_sm_u32 * 4} B x mb={min_blocks} > 256 KiB"
    grid_x = 39 * min_blocks
    use_fp4 = engine == "fp4"
    use_pair = use_fp4 and (min_blocks <= 2)
    batch_a = (not use_fp4) and (bm <= 144) and (min_blocks <= 2 or bm <= 64)
    a_slots = wm if batch_a else 2
    dma_b_16k = "ppu_aiu_dma_16k_l2" if l2_weights else "ppu_aiu_dma_16k_rt"
    ld_s_v4 = "ppu_ld_ca_v4" if l2_weights else "ppu_ld_cs_v4"
    pass_cfgs = PASS_CFGS_GEMM_FAST if fast_flags else PASS_CFGS_LOW_REG

    @tilelang.jit(target=jit_target(PPU_TARGET), pass_configs=jit_pass_configs(pass_cfgs))
    def build():
        @T.prim_func
        def dsv41_ep64_fc2_pipelined(
            A_u8: T.Tensor((max_rows, I), "uint8"),
            As_f32: T.Tensor((max_rows,), "float32"),
            B2_u8: T.Tensor((tot_b_rows_fc2, 128), "uint8"),
            S2_u32: T.Tensor((e_local, NB_N_FC2_256, NB_K_FC2, 8, 8, 4), "uint32"),
            hit_meta: T.Tensor((max_rows,), "uint32"),
            tmap: T.Tensor((max_tiles, 3), "int32"),
            peers: T.Tensor((R,), "int64"),
            state_i32: T.Tensor((ST_TOTAL,), "int32"),
            inv_scale2: T.float32,
            rank: T.int32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.import_source(DSV41_EP64_INTRINSICS)
                T.attr(None, "tl.min_blocks_per_sm", min_blocks)
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32
                g = lane // 4
                c4 = lane % 4

                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state_i32[ST_EPOCH], "r")) + 1
                slot = ep & 1
                st_base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                n_tiles = state_i32[st_base + C_N_BIG2]
                n_tail2 = state_i32[st_base + C_N_TAIL2]
                sym_slot_b = (T.cast(SYM_HEADER, "uint64") + T.cast(slot, "uint64") * T.cast(slot_stride, "uint64")) * T.uint64(4)

                sm = T.alloc_shared((tot_sm_u32,), "uint32")
                sm_f32 = T.view(sm, (tot_sm_u32,), "float32")
                sm_i32 = T.view(sm, (tot_sm_u32,), "int32")
                if tx < R:
                    T.call_extern(
                        "void",
                        "ppu_store_peer_split",
                        T.access_ptr(sm[off_peers], "w"),
                        T.access_ptr(sm[off_peers + R], "w"),
                        tx,
                        T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), tx),
                    )
                T.sync_threads()

                did_any = T.alloc_var("int32", init=0)
                if n_tiles > 0:
                    m_padded = state_i32[st_base + C_M_PADDED]
                    id4 = T.alloc_local((4,), "uint32")
                    if use_fp4:
                        T.call_extern("void", "ppu_init_id4_v5", lane, T.access_ptr(id4[0], "w"))
                    a_reg = T.alloc_local((a_slots, 4), "uint32")
                    b_raw = T.alloc_local((2, 4), "uint32")
                    b_e5_0 = T.alloc_local((4,), "uint32")
                    b_e5_1 = T.alloc_local((4,), "uint32")
                    s_cur = T.alloc_local((4,), "uint32")
                    s_nxt = T.alloc_local((4,), "uint32")
                    acc = T.alloc_local((wm, 2, 8), "float32")

                    has_prev = T.alloc_var("int32", init=0)
                    prev_m0 = T.alloc_var("int32", init=0)
                    prev_vr = T.alloc_var("int32", init=0)
                    prev_bn2 = T.alloc_var("int32", init=0)

                    n_full2 = NB_K_FC2 // stages
                    tot_jobs = n_tiles * NB_N_FC2_256

                    jb = T.alloc_var("int32", init=bx)
                    while jb < tot_jobs:
                        did_any = 1
                        if l2_weights:
                            bn2 = jb // n_tiles
                            m_tid = jb % n_tiles
                        else:
                            m_tid = jb // NB_N_FC2_256
                            bn2 = jb % NB_N_FC2_256
                        e_id = tmap[m_tid, 0]
                        m0 = tmap[m_tid, 1]
                        vr = tmap[m_tid, 2]
                        if tx < bm:
                            sm_f32[off_as + tx] = T.if_then_else(tx < vr, As_f32[m0 + tx] * inv_scale2, T.float32(0))
                        rb_b2 = (e_id * NB_N_FC2_256 + bn2) * NB_K_FC2 * 128

                        # The preceding job on this CTA already queued K=0 for its successor.
                        if not stream_jobs or jb < grid_x:
                            if warp == 0:
                                T.call_extern(
                                    "void", dma_b_16k, T.access_ptr(sm[0], "w"), T.access_ptr(B2_u8[0, 0], "r"), tot_b_rows_fc2, rb_b2
                                )
                                T.call_extern("void", "ppu_cp_commit")
                            elif warp == 1:
                                T.call_extern(
                                    "void",
                                    "ppu_aiu_dma_a_swzl",
                                    T.access_ptr(sm[off_smA], "w"),
                                    T.access_ptr(A_u8[0, 0], "r"),
                                    I,
                                    m_padded,
                                    bm,
                                    0,
                                    m0,
                                )
                                T.call_extern("void", "ppu_cp_commit")
                        if warp < 2:
                            T.call_extern("void", "ppu_cp_wait_0")
                        T.call_extern("void", ld_s_v4, T.access_ptr(S2_u32[e_id, bn2, 0, warp, g, 0], "r"), T.access_ptr(s_cur[0], "w"))
                        T.sync_threads()

                        T.clear(acc)
                        # Choose once per job. A short tile still covers all output columns
                        # and all K stages. The ordinary path has no per-K row predicate.
                        if stream_jobs and vr <= short_rows:
                            for ko in T.serial(n_full2):
                                for st in T.unroll(stages):
                                    bk_i = ko * stages + st
                                    nxt_k = bk_i + 1
                                    nxt_st = 1 - st
                                    if nxt_k < NB_K_FC2:
                                        if warp == 0:
                                            T.call_extern(
                                                "void",
                                                dma_b_16k,
                                                T.access_ptr(sm[nxt_st * smB_stage_u32], "w"),
                                                T.access_ptr(B2_u8[0, 0], "r"),
                                                tot_b_rows_fc2,
                                                rb_b2 + nxt_k * 128,
                                            )
                                            T.call_extern("void", "ppu_cp_commit")
                                        elif warp == 1:
                                            T.call_extern(
                                                "void",
                                                "ppu_aiu_dma_a_swzl",
                                                T.access_ptr(sm[off_smA + nxt_st * smA_stage_u32], "w"),
                                                T.access_ptr(A_u8[0, 0], "r"),
                                                I,
                                                m_padded,
                                                short_rows,
                                                nxt_k * 128,
                                                m0,
                                            )
                                            T.call_extern("void", "ppu_cp_commit")
                                        T.call_extern(
                                            "void",
                                            ld_s_v4,
                                            T.access_ptr(S2_u32[e_id, bn2, nxt_k, warp, g, 0], "r"),
                                            T.access_ptr(s_nxt[0], "w"),
                                        )
                                    # Post the previous tile's rows while the next DMA and this MMA can overlap.
                                    if stream_jobs:  # noqa: SIM102 - preserve nested DSL predicates
                                        if has_prev != 0 and bk_i < k_defer_steps:
                                            s_i = bk_i * 8 + warp
                                            prr = imm_rows + s_i
                                            if prr < prev_vr:
                                                hm_p = hit_meta[prev_m0 + prr]
                                                if hm_p != T.uint32(0xFFFFFFFF):
                                                    dst_r = T.cast((hm_p >> T.uint32(20)) & T.uint32(63), "int32")
                                                    dst_t = T.cast((hm_p >> T.uint32(4)) & T.uint32(0xFFFF), "int32")
                                                    dst_k = T.cast(hm_p & T.uint32(0xF), "int32")
                                                    p_base = T.call_extern(
                                                        "uint64",
                                                        "ppu_load_peer_split",
                                                        T.access_ptr(sm[off_peers], "r"),
                                                        T.access_ptr(sm[off_peers + R], "r"),
                                                        dst_r,
                                                    )
                                                    is_loc = T.if_then_else(dst_r == rank, 1, 0)
                                                    dst_off_b = sym_slot_b + T.cast(
                                                        off_out + (dst_t * topk + dst_k) * (H // 2) + prev_bn2 * 128, "uint64"
                                                    ) * T.uint64(4)
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_st_bulk_smem_to_peer_512b",
                                                        p_base + dst_off_b,
                                                        is_loc,
                                                        T.access_ptr(sm[off_epi + s_i * 132], "r"),
                                                    )

                                    b_st_off = st * smB_stage_u32
                                    a_st_off = off_smA + st * smA_stage_u32
                                    for kh in T.unroll(2):
                                        for sn in T.unroll(2):
                                            b_off = b_st_off + (((kh * 16 + warp * 2 + sn) * 32) + lane) * 4
                                            T.call_extern(
                                                "void", "ppu_ld_s_v4", T.access_ptr(sm[b_off], "r"), T.access_ptr(b_raw[sn, 0], "w")
                                            )
                                        for bm_i in T.unroll(short_rows // 16):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                bm_i * 16,
                                                kh * 64,
                                                T.access_ptr(a_reg[bm_i, 0], "w"),
                                            )
                                        for sn in T.unroll(2):
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[sn, 0],
                                                b_raw[sn, 1],
                                                s_cur[kh * 2 + sn],
                                                0,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            for bm_i in T.unroll(short_rows // 16):
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    bm_i * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + sn) * 8,
                                                    T.bool(False),
                                                )
                                        for bm_i in T.unroll(short_rows // 16):
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                bm_i * 16,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[bm_i, 0], "w"),
                                            )
                                        for sn in T.unroll(2):
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[sn, 2],
                                                b_raw[sn, 3],
                                                s_cur[kh * 2 + sn],
                                                1,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            for bm_i in T.unroll(short_rows // 16):
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    bm_i * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + sn) * 8,
                                                    T.bool(False),
                                                )
                                    if nxt_k < NB_K_FC2:
                                        if warp < 2:
                                            T.call_extern("void", "ppu_cp_wait_0")
                                        for j4 in T.unroll(4):
                                            s_cur[j4] = s_nxt[j4]
                                        T.sync_threads()

                        else:
                            for ko in T.serial(n_full2):
                                for st in T.unroll(stages):
                                    bk_i = ko * stages + st
                                    nxt_k = bk_i + 1
                                    nxt_st = 1 - st
                                    if nxt_k < NB_K_FC2:
                                        if warp == 0:
                                            T.call_extern(
                                                "void",
                                                dma_b_16k,
                                                T.access_ptr(sm[nxt_st * smB_stage_u32], "w"),
                                                T.access_ptr(B2_u8[0, 0], "r"),
                                                tot_b_rows_fc2,
                                                rb_b2 + nxt_k * 128,
                                            )
                                            T.call_extern("void", "ppu_cp_commit")
                                        elif warp == 1:
                                            T.call_extern(
                                                "void",
                                                "ppu_aiu_dma_a_swzl",
                                                T.access_ptr(sm[off_smA + nxt_st * smA_stage_u32], "w"),
                                                T.access_ptr(A_u8[0, 0], "r"),
                                                I,
                                                m_padded,
                                                bm,
                                                nxt_k * 128,
                                                m0,
                                            )
                                            T.call_extern("void", "ppu_cp_commit")
                                        T.call_extern(
                                            "void",
                                            ld_s_v4,
                                            T.access_ptr(S2_u32[e_id, bn2, nxt_k, warp, g, 0], "r"),
                                            T.access_ptr(s_nxt[0], "w"),
                                        )
                                    # Post the previous tile's rows while the next DMA and this MMA can overlap.
                                    if stream_jobs:  # noqa: SIM102 - preserve nested DSL predicates
                                        if has_prev != 0 and bk_i < k_defer_steps:
                                            s_i = bk_i * 8 + warp
                                            prr = imm_rows + s_i
                                            if prr < prev_vr:
                                                hm_p = hit_meta[prev_m0 + prr]
                                                if hm_p != T.uint32(0xFFFFFFFF):
                                                    dst_r = T.cast((hm_p >> T.uint32(20)) & T.uint32(63), "int32")
                                                    dst_t = T.cast((hm_p >> T.uint32(4)) & T.uint32(0xFFFF), "int32")
                                                    dst_k = T.cast(hm_p & T.uint32(0xF), "int32")
                                                    p_base = T.call_extern(
                                                        "uint64",
                                                        "ppu_load_peer_split",
                                                        T.access_ptr(sm[off_peers], "r"),
                                                        T.access_ptr(sm[off_peers + R], "r"),
                                                        dst_r,
                                                    )
                                                    is_loc = T.if_then_else(dst_r == rank, 1, 0)
                                                    dst_off_b = sym_slot_b + T.cast(
                                                        off_out + (dst_t * topk + dst_k) * (H // 2) + prev_bn2 * 128, "uint64"
                                                    ) * T.uint64(4)
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_st_bulk_smem_to_peer_512b",
                                                        p_base + dst_off_b,
                                                        is_loc,
                                                        T.access_ptr(sm[off_epi + s_i * 132], "r"),
                                                    )

                                    b_st_off = st * smB_stage_u32
                                    a_st_off = off_smA + st * smA_stage_u32
                                    for kh in T.unroll(2):
                                        for sn in T.unroll(2):
                                            b_off = b_st_off + (((kh * 16 + warp * 2 + sn) * 32) + lane) * 4
                                            T.call_extern(
                                                "void", "ppu_ld_s_v4", T.access_ptr(sm[b_off], "r"), T.access_ptr(b_raw[sn, 0], "w")
                                            )
                                        if use_fp4:
                                            s0_mx = T.call_extern("uint32", "ppu_v5_scale_to_ue8m0", s_cur[kh * 2 + 0])
                                            s1_mx = T.call_extern("uint32", "ppu_v5_scale_to_ue8m0", s_cur[kh * 2 + 1])
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                0,
                                                kh * 64,
                                                T.access_ptr(a_reg[0, 0], "w"),
                                            )
                                            if use_pair:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_pair_v5",
                                                    T.access_ptr(b_raw[0, 0], "r"),
                                                    T.access_ptr(b_raw[1, 0], "r"),
                                                    s0_mx,
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[0, 0],
                                                    b_raw[0, 1],
                                                    b_raw[0, 2],
                                                    b_raw[0, 3],
                                                    s0_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[1, 0],
                                                    b_raw[1, 1],
                                                    b_raw[1, 2],
                                                    b_raw[1, 3],
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    0,
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + 1 < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + 1) * 16,
                                                        kh * 64,
                                                        T.access_ptr(a_reg[(bm_i + 1) & 1, 0], "w"),
                                                    )
                                                ai = bm_i & 1
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                0,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[0, 0], "w"),
                                            )
                                            if use_pair:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_pair_v5",
                                                    T.access_ptr(b_raw[0, 0], "r"),
                                                    T.access_ptr(b_raw[1, 0], "r"),
                                                    s0_mx,
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            else:
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[0, 0],
                                                    b_raw[0, 1],
                                                    b_raw[0, 2],
                                                    b_raw[0, 3],
                                                    s0_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                T.call_extern(
                                                    "void",
                                                    "ppu_fp4_dequant_k32_v5",
                                                    b_raw[1, 0],
                                                    b_raw[1, 1],
                                                    b_raw[1, 2],
                                                    b_raw[1, 3],
                                                    s1_mx,
                                                    T.access_ptr(id4[0], "r"),
                                                    1,
                                                    T.access_ptr(b_e5_1[0], "w"),
                                                )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + 1 < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + 1) * 16,
                                                        kh * 64 + 32,
                                                        T.access_ptr(a_reg[(bm_i + 1) & 1, 0], "w"),
                                                    )
                                                ai = bm_i & 1
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                        elif batch_a:
                                            for bm_i in T.unroll(wm):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    bm_i * 16,
                                                    kh * 64,
                                                    T.access_ptr(a_reg[bm_i, 0], "w"),
                                                )
                                            for sn in T.unroll(2):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_dequant_k32_b",
                                                    b_raw[sn, 0],
                                                    b_raw[sn, 1],
                                                    s_cur[kh * 2 + sn],
                                                    0,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                for bm_i in T.unroll(wm):
                                                    T.ptx_mma(
                                                        "float32",
                                                        "m16n16k32",
                                                        "row",
                                                        "col",
                                                        "e4m3",
                                                        "e5m2",
                                                        "fp32",
                                                        a_reg.data,
                                                        bm_i * 4,
                                                        b_e5_0.data,
                                                        0,
                                                        acc.data,
                                                        (bm_i * 2 + sn) * 8,
                                                        T.bool(False),
                                                    )
                                            for bm_i in T.unroll(wm):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_ldmat_a_swzl",
                                                    T.access_ptr(sm[a_st_off], "r"),
                                                    bm_i * 16,
                                                    kh * 64 + 32,
                                                    T.access_ptr(a_reg[bm_i, 0], "w"),
                                                )
                                            for sn in T.unroll(2):
                                                T.call_extern(
                                                    "void",
                                                    "ppu_dequant_k32_b",
                                                    b_raw[sn, 2],
                                                    b_raw[sn, 3],
                                                    s_cur[kh * 2 + sn],
                                                    1,
                                                    T.access_ptr(b_e5_0[0], "w"),
                                                )
                                                for bm_i in T.unroll(wm):
                                                    T.ptx_mma(
                                                        "float32",
                                                        "m16n16k32",
                                                        "row",
                                                        "col",
                                                        "e4m3",
                                                        "e5m2",
                                                        "fp32",
                                                        a_reg.data,
                                                        bm_i * 4,
                                                        b_e5_0.data,
                                                        0,
                                                        acc.data,
                                                        (bm_i * 2 + sn) * 8,
                                                        T.bool(False),
                                                    )
                                        else:
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                0,
                                                kh * 64,
                                                T.access_ptr(a_reg[0, 0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[0, 0],
                                                b_raw[0, 1],
                                                s_cur[kh * 2 + 0],
                                                0,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[1, 0],
                                                b_raw[1, 1],
                                                s_cur[kh * 2 + 1],
                                                0,
                                                T.access_ptr(b_e5_1[0], "w"),
                                            )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + 1 < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + 1) * 16,
                                                        kh * 64,
                                                        T.access_ptr(a_reg[(bm_i + 1) & 1, 0], "w"),
                                                    )
                                                ai = bm_i & 1
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )
                                            T.call_extern(
                                                "void",
                                                "ppu_ldmat_a_swzl",
                                                T.access_ptr(sm[a_st_off], "r"),
                                                0,
                                                kh * 64 + 32,
                                                T.access_ptr(a_reg[0, 0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[0, 2],
                                                b_raw[0, 3],
                                                s_cur[kh * 2 + 0],
                                                1,
                                                T.access_ptr(b_e5_0[0], "w"),
                                            )
                                            T.call_extern(
                                                "void",
                                                "ppu_dequant_k32_b",
                                                b_raw[1, 2],
                                                b_raw[1, 3],
                                                s_cur[kh * 2 + 1],
                                                1,
                                                T.access_ptr(b_e5_1[0], "w"),
                                            )
                                            for bm_i in T.unroll(wm):
                                                if bm_i + 1 < wm:
                                                    T.call_extern(
                                                        "void",
                                                        "ppu_ldmat_a_swzl",
                                                        T.access_ptr(sm[a_st_off], "r"),
                                                        (bm_i + 1) * 16,
                                                        kh * 64 + 32,
                                                        T.access_ptr(a_reg[(bm_i + 1) & 1, 0], "w"),
                                                    )
                                                ai = bm_i & 1
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_0.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 0) * 8,
                                                    T.bool(False),
                                                )
                                                T.ptx_mma(
                                                    "float32",
                                                    "m16n16k32",
                                                    "row",
                                                    "col",
                                                    "e4m3",
                                                    "e5m2",
                                                    "fp32",
                                                    a_reg.data,
                                                    ai * 4,
                                                    b_e5_1.data,
                                                    0,
                                                    acc.data,
                                                    (bm_i * 2 + 1) * 8,
                                                    T.bool(False),
                                                )

                                    if not stream_jobs:  # noqa: SIM102 - preserve nested DSL predicates
                                        if has_prev != 0 and bk_i < k_defer_steps:
                                            s_i = bk_i * 8 + warp
                                            prr = imm_rows + s_i
                                            if prr < prev_vr:
                                                hm_p = hit_meta[prev_m0 + prr]
                                                if hm_p != T.uint32(0xFFFFFFFF):
                                                    dst_r = T.cast((hm_p >> T.uint32(20)) & T.uint32(63), "int32")
                                                    dst_t = T.cast((hm_p >> T.uint32(4)) & T.uint32(0xFFFF), "int32")
                                                    dst_k = T.cast(hm_p & T.uint32(0xF), "int32")
                                                    p_base = T.call_extern(
                                                        "uint64",
                                                        "ppu_load_peer_split",
                                                        T.access_ptr(sm[off_peers], "r"),
                                                        T.access_ptr(sm[off_peers + R], "r"),
                                                        dst_r,
                                                    )
                                                    is_loc = T.if_then_else(dst_r == rank, 1, 0)
                                                    if combine_fp8:
                                                        dst_q_b = (
                                                            sym_slot_b
                                                            + T.cast(off_out, "uint64") * T.uint64(4)
                                                            + T.cast((dst_t * topk + dst_k) * H + prev_bn2 * 256, "uint64")
                                                        )
                                                        T.call_extern(
                                                            "void",
                                                            "ppu_st_bulk_smem_to_peer_256b",
                                                            p_base + dst_q_b,
                                                            is_loc,
                                                            T.access_ptr(sm[off_epi + s_i * 68], "r"),
                                                        )
                                                        if lane == 0:
                                                            dst_s_b = sym_slot_b + T.cast(
                                                                off_out_s + (dst_t * topk + dst_k) * BLK128_SCALES + prev_bn2 * 2, "uint64"
                                                            ) * T.uint64(4)
                                                            T.call_extern(
                                                                "void",
                                                                "ppu_stbl_v2_f32",
                                                                p_base + dst_s_b,
                                                                sm_f32[off_bsc + s_i * 2 + 0],
                                                                sm_f32[off_bsc + s_i * 2 + 1],
                                                            )
                                                    else:
                                                        dst_off_b = sym_slot_b + T.cast(
                                                            off_out + (dst_t * topk + dst_k) * (H // 2) + prev_bn2 * 128, "uint64"
                                                        ) * T.uint64(4)
                                                        T.call_extern(
                                                            "void",
                                                            "ppu_st_bulk_smem_to_peer_512b",
                                                            p_base + dst_off_b,
                                                            is_loc,
                                                            T.access_ptr(sm[off_epi + s_i * 132], "r"),
                                                        )

                                    if nxt_k < NB_K_FC2:
                                        if warp < 2:
                                            T.call_extern("void", "ppu_cp_wait_0")
                                        for j4 in T.unroll(4):
                                            s_cur[j4] = s_nxt[j4]
                                        T.sync_threads()

                        T.sync_threads()

                        # All warps have finished the last MMA. The stage-0 buffers are
                        # disjoint from the BF16 epilogue. Keep the original wait at job entry.
                        if stream_jobs:  # noqa: SIM102 - preserve nested DSL predicates
                            if jb + grid_x < tot_jobs:
                                next_job = jb + grid_x
                                next_tile = next_job // NB_N_FC2_256
                                next_rb = (tmap[next_tile, 0] * NB_N_FC2_256 + next_job % NB_N_FC2_256) * NB_K_FC2 * 128
                                if warp == 0:
                                    T.call_extern(
                                        "void", dma_b_16k, T.access_ptr(sm[0], "w"), T.access_ptr(B2_u8[0, 0], "r"), tot_b_rows_fc2, next_rb
                                    )
                                    T.call_extern("void", "ppu_cp_commit")
                                elif warp == 1:
                                    T.call_extern(
                                        "void",
                                        "ppu_aiu_dma_a_swzl",
                                        T.access_ptr(sm[off_smA], "w"),
                                        T.access_ptr(A_u8[0, 0], "r"),
                                        I,
                                        m_padded,
                                        bm,
                                        0,
                                        tmap[next_tile, 1],
                                    )
                                    T.call_extern("void", "ppu_cp_commit")
                        if combine_fp8:
                            for bm_i in T.unroll(imm_wm):
                                r0_l = bm_i * 16 + g
                                r1_l = r0_l + 8
                                s0 = sm_f32[off_as + r0_l]
                                s1 = sm_f32[off_as + r1_l]
                                mx0 = T.alloc_var("float32", init=T.float32(0))
                                mx1 = T.alloc_var("float32", init=T.float32(0))
                                for sn in T.unroll(2):
                                    mx0 = T.max(
                                        mx0,
                                        T.max(
                                            T.max(T.abs(acc[bm_i, sn, 0]), T.abs(acc[bm_i, sn, 1])),
                                            T.max(T.abs(acc[bm_i, sn, 4]), T.abs(acc[bm_i, sn, 5])),
                                        ),
                                    )
                                    mx1 = T.max(
                                        mx1,
                                        T.max(
                                            T.max(T.abs(acc[bm_i, sn, 2]), T.abs(acc[bm_i, sn, 3])),
                                            T.max(T.abs(acc[bm_i, sn, 6]), T.abs(acc[bm_i, sn, 7])),
                                        ),
                                    )
                                mx0 = mx0 * T.abs(s0)
                                mx1 = mx1 * T.abs(s1)
                                mx0 = T.max(mx0, T.call_extern("float32", "ppu_shfl_xor_f32", mx0, 1))
                                mx0 = T.max(mx0, T.call_extern("float32", "ppu_shfl_xor_f32", mx0, 2))
                                mx1 = T.max(mx1, T.call_extern("float32", "ppu_shfl_xor_f32", mx1, 1))
                                mx1 = T.max(mx1, T.call_extern("float32", "ppu_shfl_xor_f32", mx1, 2))
                                if c4 == 0:
                                    sm_f32[r0_l * 8 + warp] = mx0
                                    sm_f32[r1_l * 8 + warp] = mx1
                            T.sync_threads()
                            wgrp = (warp // 4) * 4
                            blk_id = warp // 4
                            for bm_i in T.unroll(imm_wm):
                                r0_l = bm_i * 16 + g
                                r1_l = r0_l + 8
                                s0 = sm_f32[off_as + r0_l]
                                s1 = sm_f32[off_as + r1_l]
                                b0 = T.max(
                                    T.max(sm_f32[r0_l * 8 + wgrp + 0], sm_f32[r0_l * 8 + wgrp + 1]),
                                    T.max(sm_f32[r0_l * 8 + wgrp + 2], sm_f32[r0_l * 8 + wgrp + 3]),
                                )
                                b1 = T.max(
                                    T.max(sm_f32[r1_l * 8 + wgrp + 0], sm_f32[r1_l * 8 + wgrp + 1]),
                                    T.max(sm_f32[r1_l * 8 + wgrp + 2], sm_f32[r1_l * 8 + wgrp + 3]),
                                )
                                sc0 = T.max(b0, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                                sc1 = T.max(b1, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                                inv0 = s0 / sc0
                                inv1 = s1 / sc1
                                if (warp & 3) == 0 and c4 == 0:
                                    sm_f32[off_bsc + r0_l * 2 + blk_id] = sc0
                                    sm_f32[off_bsc + r1_l * 2 + blk_id] = sc1
                                for sn in T.unroll(2):
                                    v0_a = acc[bm_i, sn, 0]
                                    v0_b = acc[bm_i, sn, 1]
                                    v0_c = T.call_extern("float32", "ppu_shfl_xor_f32", v0_a, 1)
                                    v0_d = T.call_extern("float32", "ppu_shfl_xor_f32", v0_b, 1)
                                    v0_e = acc[bm_i, sn, 4]
                                    v0_f = acc[bm_i, sn, 5]
                                    v0_g = T.call_extern("float32", "ppu_shfl_xor_f32", v0_e, 1)
                                    v0_h = T.call_extern("float32", "ppu_shfl_xor_f32", v0_f, 1)
                                    v1_a = acc[bm_i, sn, 2]
                                    v1_b = acc[bm_i, sn, 3]
                                    v1_c = T.call_extern("float32", "ppu_shfl_xor_f32", v1_a, 1)
                                    v1_d = T.call_extern("float32", "ppu_shfl_xor_f32", v1_b, 1)
                                    v1_e = acc[bm_i, sn, 6]
                                    v1_f = acc[bm_i, sn, 7]
                                    v1_g = T.call_extern("float32", "ppu_shfl_xor_f32", v1_e, 1)
                                    v1_h = T.call_extern("float32", "ppu_shfl_xor_f32", v1_f, 1)
                                    if (c4 & 1) == 0:
                                        qc = (warp * 2 + sn) * 4 + (c4 // 2)
                                        sm[off_epi + r0_l * 68 + qc] = T.call_extern(
                                            "uint32", "ppu_pack_e4m3x4_s", v0_a, v0_b, v0_c, v0_d, inv0
                                        )
                                        sm[off_epi + r0_l * 68 + qc + 2] = T.call_extern(
                                            "uint32", "ppu_pack_e4m3x4_s", v0_e, v0_f, v0_g, v0_h, inv0
                                        )
                                        sm[off_epi + r1_l * 68 + qc] = T.call_extern(
                                            "uint32", "ppu_pack_e4m3x4_s", v1_a, v1_b, v1_c, v1_d, inv1
                                        )
                                        sm[off_epi + r1_l * 68 + qc + 2] = T.call_extern(
                                            "uint32", "ppu_pack_e4m3x4_s", v1_e, v1_f, v1_g, v1_h, inv1
                                        )
                            T.sync_threads()
                            for r_st in T.unroll(imm_rows // 8):
                                rr0 = r_st * 8 + warp
                                if rr0 < vr:
                                    hm0 = hit_meta[m0 + rr0]
                                    if hm0 != T.uint32(0xFFFFFFFF):
                                        dst_r = T.cast((hm0 >> T.uint32(20)) & T.uint32(63), "int32")
                                        dst_t = T.cast((hm0 >> T.uint32(4)) & T.uint32(0xFFFF), "int32")
                                        dst_k = T.cast(hm0 & T.uint32(0xF), "int32")
                                        p_base = T.call_extern(
                                            "uint64",
                                            "ppu_load_peer_split",
                                            T.access_ptr(sm[off_peers], "r"),
                                            T.access_ptr(sm[off_peers + R], "r"),
                                            dst_r,
                                        )
                                        is_loc = T.if_then_else(dst_r == rank, 1, 0)
                                        dst_q_b = (
                                            sym_slot_b
                                            + T.cast(off_out, "uint64") * T.uint64(4)
                                            + T.cast((dst_t * topk + dst_k) * H + bn2 * 256, "uint64")
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_st_bulk_smem_to_peer_256b",
                                            p_base + dst_q_b,
                                            is_loc,
                                            T.access_ptr(sm[off_epi + rr0 * 68], "r"),
                                        )
                                        if lane == 0:
                                            dst_s_b = sym_slot_b + T.cast(
                                                off_out_s + (dst_t * topk + dst_k) * BLK128_SCALES + bn2 * 2, "uint64"
                                            ) * T.uint64(4)
                                            T.call_extern(
                                                "void",
                                                "ppu_stbl_v2_f32",
                                                p_base + dst_s_b,
                                                sm_f32[off_bsc + rr0 * 2 + 0],
                                                sm_f32[off_bsc + rr0 * 2 + 1],
                                            )
                            T.sync_threads()

                            for bm_d in T.unroll(defer_wm):
                                bm_i = bm_d + imm_wm
                                r0_l = bm_i * 16 + g
                                r1_l = r0_l + 8
                                r0_e = bm_d * 16 + g
                                r1_e = r0_e + 8
                                s0 = sm_f32[off_as + r0_l]
                                s1 = sm_f32[off_as + r1_l]
                                mx0 = T.alloc_var("float32", init=T.float32(0))
                                mx1 = T.alloc_var("float32", init=T.float32(0))
                                for sn in T.unroll(2):
                                    mx0 = T.max(
                                        mx0,
                                        T.max(
                                            T.max(T.abs(acc[bm_i, sn, 0]), T.abs(acc[bm_i, sn, 1])),
                                            T.max(T.abs(acc[bm_i, sn, 4]), T.abs(acc[bm_i, sn, 5])),
                                        ),
                                    )
                                    mx1 = T.max(
                                        mx1,
                                        T.max(
                                            T.max(T.abs(acc[bm_i, sn, 2]), T.abs(acc[bm_i, sn, 3])),
                                            T.max(T.abs(acc[bm_i, sn, 6]), T.abs(acc[bm_i, sn, 7])),
                                        ),
                                    )
                                mx0 = mx0 * T.abs(s0)
                                mx1 = mx1 * T.abs(s1)
                                mx0 = T.max(mx0, T.call_extern("float32", "ppu_shfl_xor_f32", mx0, 1))
                                mx0 = T.max(mx0, T.call_extern("float32", "ppu_shfl_xor_f32", mx0, 2))
                                mx1 = T.max(mx1, T.call_extern("float32", "ppu_shfl_xor_f32", mx1, 1))
                                mx1 = T.max(mx1, T.call_extern("float32", "ppu_shfl_xor_f32", mx1, 2))
                                if c4 == 0:
                                    sm_f32[r0_e * 8 + warp] = mx0
                                    sm_f32[r1_e * 8 + warp] = mx1
                            T.sync_threads()
                            for bm_d in T.unroll(defer_wm):
                                bm_i = bm_d + imm_wm
                                r0_l = bm_i * 16 + g
                                r1_l = r0_l + 8
                                r0_e = bm_d * 16 + g
                                r1_e = r0_e + 8
                                s0 = sm_f32[off_as + r0_l]
                                s1 = sm_f32[off_as + r1_l]
                                b0 = T.max(
                                    T.max(sm_f32[r0_e * 8 + wgrp + 0], sm_f32[r0_e * 8 + wgrp + 1]),
                                    T.max(sm_f32[r0_e * 8 + wgrp + 2], sm_f32[r0_e * 8 + wgrp + 3]),
                                )
                                b1 = T.max(
                                    T.max(sm_f32[r1_e * 8 + wgrp + 0], sm_f32[r1_e * 8 + wgrp + 1]),
                                    T.max(sm_f32[r1_e * 8 + wgrp + 2], sm_f32[r1_e * 8 + wgrp + 3]),
                                )
                                sc0 = T.max(b0, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                                sc1 = T.max(b1, T.float32(1e-10)) * T.float32(1.0 / 448.0)
                                inv0 = s0 / sc0
                                inv1 = s1 / sc1
                                if (warp & 3) == 0 and c4 == 0:
                                    sm_f32[off_bsc + r0_e * 2 + blk_id] = sc0
                                    sm_f32[off_bsc + r1_e * 2 + blk_id] = sc1
                                for sn in T.unroll(2):
                                    v0_a = acc[bm_i, sn, 0]
                                    v0_b = acc[bm_i, sn, 1]
                                    v0_c = T.call_extern("float32", "ppu_shfl_xor_f32", v0_a, 1)
                                    v0_d = T.call_extern("float32", "ppu_shfl_xor_f32", v0_b, 1)
                                    v0_e = acc[bm_i, sn, 4]
                                    v0_f = acc[bm_i, sn, 5]
                                    v0_g = T.call_extern("float32", "ppu_shfl_xor_f32", v0_e, 1)
                                    v0_h = T.call_extern("float32", "ppu_shfl_xor_f32", v0_f, 1)
                                    v1_a = acc[bm_i, sn, 2]
                                    v1_b = acc[bm_i, sn, 3]
                                    v1_c = T.call_extern("float32", "ppu_shfl_xor_f32", v1_a, 1)
                                    v1_d = T.call_extern("float32", "ppu_shfl_xor_f32", v1_b, 1)
                                    v1_e = acc[bm_i, sn, 6]
                                    v1_f = acc[bm_i, sn, 7]
                                    v1_g = T.call_extern("float32", "ppu_shfl_xor_f32", v1_e, 1)
                                    v1_h = T.call_extern("float32", "ppu_shfl_xor_f32", v1_f, 1)
                                    if (c4 & 1) == 0:
                                        qc = (warp * 2 + sn) * 4 + (c4 // 2)
                                        sm[off_epi + r0_e * 68 + qc] = T.call_extern(
                                            "uint32", "ppu_pack_e4m3x4_s", v0_a, v0_b, v0_c, v0_d, inv0
                                        )
                                        sm[off_epi + r0_e * 68 + qc + 2] = T.call_extern(
                                            "uint32", "ppu_pack_e4m3x4_s", v0_e, v0_f, v0_g, v0_h, inv0
                                        )
                                        sm[off_epi + r1_e * 68 + qc] = T.call_extern(
                                            "uint32", "ppu_pack_e4m3x4_s", v1_a, v1_b, v1_c, v1_d, inv1
                                        )
                                        sm[off_epi + r1_e * 68 + qc + 2] = T.call_extern(
                                            "uint32", "ppu_pack_e4m3x4_s", v1_e, v1_f, v1_g, v1_h, inv1
                                        )
                            T.sync_threads()
                        else:
                            for bm_i in T.unroll(imm_wm):
                                r0_l = bm_i * 16 + g
                                r1_l = r0_l + 8
                                s0_0 = sm_f32[off_as + r0_l]
                                s1_0 = sm_f32[off_as + r1_l]
                                for sn in T.unroll(2):
                                    oc0 = (warp * 2 + sn) * 8 + c4
                                    sm[off_epi + r0_l * 132 + oc0] = T.call_extern(
                                        "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 0] * s0_0, acc[bm_i, sn, 1] * s0_0
                                    )
                                    sm[off_epi + r0_l * 132 + oc0 + 4] = T.call_extern(
                                        "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 4] * s0_0, acc[bm_i, sn, 5] * s0_0
                                    )
                                    sm[off_epi + r1_l * 132 + oc0] = T.call_extern(
                                        "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 2] * s1_0, acc[bm_i, sn, 3] * s1_0
                                    )
                                    sm[off_epi + r1_l * 132 + oc0 + 4] = T.call_extern(
                                        "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 6] * s1_0, acc[bm_i, sn, 7] * s1_0
                                    )
                            T.sync_threads()
                            for r_st in T.unroll(imm_rows // 8):
                                rr0 = r_st * 8 + warp
                                if rr0 < vr:
                                    hm0 = hit_meta[m0 + rr0]
                                    if hm0 != T.uint32(0xFFFFFFFF):
                                        dst_r = T.cast((hm0 >> T.uint32(20)) & T.uint32(63), "int32")
                                        dst_t = T.cast((hm0 >> T.uint32(4)) & T.uint32(0xFFFF), "int32")
                                        dst_k = T.cast(hm0 & T.uint32(0xF), "int32")
                                        p_base = T.call_extern(
                                            "uint64",
                                            "ppu_load_peer_split",
                                            T.access_ptr(sm[off_peers], "r"),
                                            T.access_ptr(sm[off_peers + R], "r"),
                                            dst_r,
                                        )
                                        is_loc = T.if_then_else(dst_r == rank, 1, 0)
                                        dst_off_b = sym_slot_b + T.cast(
                                            off_out + (dst_t * topk + dst_k) * (H // 2) + bn2 * 128, "uint64"
                                        ) * T.uint64(4)
                                        T.call_extern(
                                            "void",
                                            "ppu_st_bulk_smem_to_peer_512b",
                                            p_base + dst_off_b,
                                            is_loc,
                                            T.access_ptr(sm[off_epi + rr0 * 132], "r"),
                                        )
                            T.sync_threads()

                            for bm_d in T.unroll(defer_wm):
                                bm_i = bm_d + imm_wm
                                r0_l = bm_i * 16 + g
                                r1_l = r0_l + 8
                                r0_e = bm_d * 16 + g
                                r1_e = r0_e + 8
                                s0 = sm_f32[off_as + r0_l]
                                s1 = sm_f32[off_as + r1_l]
                                for sn in T.unroll(2):
                                    oc0 = (warp * 2 + sn) * 8 + c4
                                    sm[off_epi + r0_e * 132 + oc0] = T.call_extern(
                                        "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 0] * s0, acc[bm_i, sn, 1] * s0
                                    )
                                    sm[off_epi + r0_e * 132 + oc0 + 4] = T.call_extern(
                                        "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 4] * s0, acc[bm_i, sn, 5] * s0
                                    )
                                    sm[off_epi + r1_e * 132 + oc0] = T.call_extern(
                                        "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 2] * s1, acc[bm_i, sn, 3] * s1
                                    )
                                    sm[off_epi + r1_e * 132 + oc0 + 4] = T.call_extern(
                                        "uint32", "ppu_pack_bf16x2", acc[bm_i, sn, 6] * s1, acc[bm_i, sn, 7] * s1
                                    )
                            T.sync_threads()
                        prev_m0 = m0
                        prev_vr = vr
                        prev_bn2 = bn2
                        has_prev = 1
                        jb = jb + grid_x

                    if has_prev != 0:
                        s_i = T.alloc_var("int32", init=warp)
                        while s_i < defer_rows:
                            prr = imm_rows + s_i
                            if prr < prev_vr:
                                hm_p = hit_meta[prev_m0 + prr]
                                if hm_p != T.uint32(0xFFFFFFFF):
                                    dst_r = T.cast((hm_p >> T.uint32(20)) & T.uint32(63), "int32")
                                    dst_t = T.cast((hm_p >> T.uint32(4)) & T.uint32(0xFFFF), "int32")
                                    dst_k = T.cast(hm_p & T.uint32(0xF), "int32")
                                    p_base = T.call_extern(
                                        "uint64",
                                        "ppu_load_peer_split",
                                        T.access_ptr(sm[off_peers], "r"),
                                        T.access_ptr(sm[off_peers + R], "r"),
                                        dst_r,
                                    )
                                    is_loc = T.if_then_else(dst_r == rank, 1, 0)
                                    if combine_fp8:
                                        dst_q_b = (
                                            sym_slot_b
                                            + T.cast(off_out, "uint64") * T.uint64(4)
                                            + T.cast((dst_t * topk + dst_k) * H + prev_bn2 * 256, "uint64")
                                        )
                                        T.call_extern(
                                            "void",
                                            "ppu_st_bulk_smem_to_peer_256b",
                                            p_base + dst_q_b,
                                            is_loc,
                                            T.access_ptr(sm[off_epi + s_i * 68], "r"),
                                        )
                                        if lane == 0:
                                            dst_s_b = sym_slot_b + T.cast(
                                                off_out_s + (dst_t * topk + dst_k) * BLK128_SCALES + prev_bn2 * 2, "uint64"
                                            ) * T.uint64(4)
                                            T.call_extern(
                                                "void",
                                                "ppu_stbl_v2_f32",
                                                p_base + dst_s_b,
                                                sm_f32[off_bsc + s_i * 2 + 0],
                                                sm_f32[off_bsc + s_i * 2 + 1],
                                            )
                                    else:
                                        dst_off_b = sym_slot_b + T.cast(
                                            off_out + (dst_t * topk + dst_k) * (H // 2) + prev_bn2 * 128, "uint64"
                                        ) * T.uint64(4)
                                        T.call_extern(
                                            "void",
                                            "ppu_st_bulk_smem_to_peer_512b",
                                            p_base + dst_off_b,
                                            is_loc,
                                            T.access_ptr(sm[off_epi + s_i * 132], "r"),
                                        )
                            s_i = s_i + 8

                if did_any != 0:
                    T.call_extern("void", "ppu_wait_remote_stores")
                    T.call_extern("void", "ppu_warp_fence_sys_uncache")
                T.sync_threads()
                do_signal = True if (not has_tail_kernel) else (n_tail2 == 0)
                if do_signal:
                    if tx == 0:
                        sm_i32[off_meta] = T.call_extern(
                            "int32", "ppu_gpu_add_acqrel_i32", T.access_ptr(state_i32[st_base + C_FC2_DONE], "w"), 1
                        )
                    T.sync_threads()
                    if sm_i32[off_meta] == grid_x - 1:  # noqa: SIM102 - preserve nested DSL predicates
                        if tx < R:
                            peer_r = (rank + tx) & 63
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
                                p_base + T.cast((SYM_RET_FLAG_OFF + rank * FLAG_STRIDE_U32) * 4, "uint64"),
                                T.cast(ep, "uint32"),
                            )

        return dsv41_ep64_fc2_pipelined

    return build()


class _DecodeEp64Workspace:
    """Shared EP64 dispatch, return slots, queues, and precision-specific activation storage."""

    def __init__(
        self,
        device: torch.device,
        ep_rank: int,
        ep_group: Any = None,
        experts_per_rank: Sequence[int] | int = 6,
        *,
        topk: int = TOPK,
        max_tokens: int = HIGH_T_MAX,
        pull_only: bool = True,
        mxfp4: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.rank = int(ep_rank)
        self.group = ep_group
        self.topk = int(topk)
        self.pull_only = bool(pull_only)
        if not (1 <= self.topk <= TOPK):
            raise ValueError(f"EP64 topk must be in [1, {TOPK}], got {self.topk}")
        max_cap = MTP_T_MAX if mxfp4 or self.topk <= 4 else MAIN_VERIFY_T_MAX
        self.max_tokens = int(max_tokens)
        if not (16 <= self.max_tokens <= max_cap):
            raise ValueError(f"EP64 max_tokens must be in [16, {max_cap}] for topk={self.topk}, got {self.max_tokens}")
        if isinstance(experts_per_rank, int):
            counts = [int(experts_per_rank)] * R
        else:
            counts = [int(c) for c in experts_per_rank]
            if len(counts) != R:
                raise ValueError(f"Expected {R} per-rank expert counts, got {len(counts)}")
        self.experts_per_rank = tuple(counts)
        self.e_local = counts[self.rank]
        if not (1 <= self.e_local <= MAX_E_LOCAL):
            raise ValueError(f"EP64 e_local must be in [1, {MAX_E_LOCAL}], got {self.e_local}")
        max_c = max(counts)
        self.e_slots = 4 if max_c <= 4 else (8 if max_c <= 8 else MAX_E_LOCAL)
        self.max_rows = _ep64_max_rows(self.max_tokens, self.topk)
        self.max_tiles = _ep64_max_tiles(self.max_rows)
        if mxfp4:
            # All assignments can land on a single rank. Include per-expert padding.
            if self.topk != 6 or counts != [7] * R or not self.pull_only:
                raise ValueError("MXFP4 requires E448, TopK6, and pull dispatch")
            self.max_rows = ep64_mxfp4_max_rows(self.max_tokens)
            self.max_tiles = self.max_rows // 32
        _, _, _, _, _, _, _, sym_total_bytes = _ep64_sym_layout(
            self.max_tokens,
            self.topk,
            self.e_slots,
            pull_only=self.pull_only,
        )
        self.phys_lut, self.e_phys_total = build_eplb_rank_eloc_lut(counts, ep_world=R, device=self.device)
        ranges = []
        cur = 0
        for c in counts:
            ranges.append([cur, c])
            cur += c
        self.rank_phys_range = torch.tensor(ranges, dtype=torch.int32, device=self.device)

        self.state_i32 = torch.zeros(ST_TOTAL, dtype=torch.int32, device=self.device)
        self.local_exp_cnt = torch.zeros(MAX_E_PHYS, dtype=torch.int32, device=self.device)

        self.local_weights = torch.empty((self.max_tokens, self.topk), dtype=torch.float32, device=self.device)
        self.exp_cnt = torch.zeros(self.e_local, dtype=torch.int32, device=self.device)
        self.exp_base = torch.zeros(self.e_local + 1, dtype=torch.int32, device=self.device)
        self.exp_rank_prefix = torch.zeros((self.e_local, R), dtype=torch.int32, device=self.device)
        self.tmap_big = torch.zeros((self.max_tiles, 3), dtype=torch.int32, device=self.device)
        self.tmap_tail = torch.zeros((self.max_tiles, 3), dtype=torch.int32, device=self.device)
        self.tmap_big2 = torch.zeros((self.max_tiles, 3), dtype=torch.int32, device=self.device)
        self.tmap_tail2 = torch.zeros((self.max_tiles, 3), dtype=torch.int32, device=self.device)
        self.hit_meta = torch.empty(self.max_rows, dtype=torch.uint32, device=self.device)
        if mxfp4:
            self.grouped_a = torch.empty((self.max_rows, H // 2), dtype=torch.uint8, device=self.device)
            self.grouped_s = torch.empty((H // 64, self.max_rows), dtype=torch.uint16, device=self.device)
            self.mid_q = torch.empty((self.max_rows, I // 2), dtype=torch.uint8, device=self.device)
            self.mid_s = torch.empty((I // 64, self.max_rows), dtype=torch.uint16, device=self.device)
        else:
            self.grouped_a = torch.empty((self.max_rows, H), dtype=torch.uint8, device=self.device)
            self.grouped_s = torch.empty(self.max_rows, dtype=torch.float32, device=self.device)
            self.mid_bf16 = torch.empty((self.max_rows, I), dtype=torch.bfloat16, device=self.device)
            self.mid_q = torch.empty((self.max_rows, I), dtype=torch.uint8, device=self.device)
            self.mid_s = torch.empty(self.max_rows, dtype=torch.float32, device=self.device)

        self.dummy_taken = torch.zeros(self.e_local, dtype=torch.int32, device=self.device)
        self.dummy_io = torch.zeros((1, H // 2), dtype=torch.uint32, device=self.device)
        self.dummy_idx = torch.full((1, self.topk), -1, dtype=torch.int64, device=self.device)
        self.dummy_w = torch.zeros((1, self.topk), dtype=torch.float32, device=self.device)

        self.side_stream = torch.cuda.Stream(device=self.device, priority=-1)
        self.gather_stream = None
        if self.topk == TOPK and self.e_local == 7:
            self.gather_stream = torch.cuda.Stream(device=self.device)
            self.gather_start = torch.cuda.Event()
            self.gather_done = torch.cuda.Event()
        self.ev_sh_fork = torch.cuda.Event()
        self.ev_sh_join = torch.cuda.Event()
        self.ipc: Mnnvl64SymmetricWindow | None = Mnnvl64SymmetricWindow(
            self.device,
            sym_total_bytes,
            ep_rank=self.rank,
            ep_world=R,
            ep_group=self.group,
        )

    def close(self) -> None:
        if self.ipc is not None:
            self.ipc.close()
            self.ipc = None


class DecodeEp64W4A8Workspace(_DecodeEp64Workspace):
    """V11 W4A8 workspace for main and MTP decode."""

    def __init__(self, device, ep_rank, ep_group=None, experts_per_rank=6, *, topk=TOPK, max_tokens=HIGH_T_MAX, pull_only=True):
        super().__init__(device, ep_rank, ep_group, experts_per_rank, topk=topk, max_tokens=max_tokens, pull_only=pull_only)

    def forward_routed(
        self,
        x: torch.Tensor,
        phys_idx: torch.Tensor,
        weights: torch.Tensor,
        b1_u8: torch.Tensor,
        ws1_u32: torch.Tensor,
        inv_scale13: float,
        b2_u8: torch.Tensor,
        ws2_u32: torch.Tensor,
        inv_scale2: float,
        *,
        shared_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        overlap_shared: bool = True,
        swiglu_limit: float = 10.0,
        taken: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        policy: Ep64RegimePolicy | None = None,
        stage_events: list[torch.cuda.Event] | None = None,
    ) -> torch.Tensor:
        if self.ipc is None or self.ipc.peers is None:
            raise RuntimeError("DecodeEp64W4A8Workspace has been closed")
        t = int(x.shape[0])
        if not (0 <= t <= self.max_tokens):
            raise ValueError(f"DecodeEp64W4A8Workspace requires 0 <= T <= {self.max_tokens}, got T={t}")
        if out is None:
            out = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
        if policy is not None:
            pol = policy
        else:
            pol = select_ep64_regime(t, e_local=self.e_local, topk=self.topk)
        el = self.e_local
        tk = self.topk
        t_max = self.max_tokens
        e_slots = self.e_slots
        max_rows = self.max_rows
        max_tiles = self.max_tiles
        pull_only = self.pull_only
        is_pull = pol.dispatch_mode == "pull"
        if not is_pull and pull_only:
            raise ValueError("dispatch_mode='push' requires DecodeEp64W4A8Workspace(pull_only=False)")
        if pol.gather_head and self.gather_stream is None:
            raise ValueError("Split gather requires the E448 main model")
        main_stream = torch.cuda.current_stream(self.device)
        capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        peers = self.ipc.peers

        if t > 0:
            x_c = x.contiguous()
            x_u32 = x_c.view(torch.uint32).reshape(t, H // 2)
            idx_i64 = (phys_idx if phys_idx.dtype == torch.int64 else phys_idx.to(torch.int64)).contiguous()
            w_f32 = (weights if weights.dtype == torch.float32 else weights.to(torch.float32)).contiguous()
            out_c = out if out.is_contiguous() else out.contiguous()
            out_u32 = out_c.view(torch.uint32).reshape(t, H // 2)
        else:
            x_c = x
            out_c = out
            x_u32, idx_i64, w_f32, out_u32 = self.dummy_io, self.dummy_idx, self.dummy_w, self.dummy_io

        sh_out: torch.Tensor | None = None
        sh_u32 = self.dummy_io
        add_sh = 0
        sh_timing = pol.shared_timing if overlap_shared else "seq"
        defer_shared_after_disp = False
        defer_shared_after_bar1 = False
        shared_on_side_stream = False
        if shared_fn is not None and t > 0:
            add_sh = 1
            if sh_timing == "before_disp":
                shared_on_side_stream = True
                self.ev_sh_fork.record(main_stream)
                with torch.cuda.stream(self.side_stream):
                    self.side_stream.wait_event(self.ev_sh_fork)
                    if not capturing:
                        x_c.record_stream(self.side_stream)
                    sh_out = shared_fn(x_c).contiguous()
                    sh_u32 = sh_out.view(torch.uint32).reshape(t, H // 2)
                    self.ev_sh_join.record(self.side_stream)
                if not capturing:
                    sh_out.record_stream(main_stream)
            elif sh_timing == "after_disp":
                defer_shared_after_disp = True
            elif sh_timing == "after_bar1":
                defer_shared_after_bar1 = True

        has_tail1 = pol.tail_bm < pol.big_bm
        has_tail2 = pol.fc2_tail_bm < pol.fc2_big_bm
        k_midq = compile_ep64_mid_quant_reg(midq_cus=pol.midq_cus, max_rows=max_rows)
        if (
            pol.fc2_pipelined
            and pol.fc2_bn == 256
            and (pol.fc2_big_bm in (64, 128, 144, 160) or (pol.fc2_big_bm == 176 and pol.combine_fp8))
        ):
            k_fc2_main = compile_ep64_fc2_pipelined(
                stream_jobs=pol.fc2_stream,
                short_rows=pol.fc2_short_rows,
                bm=pol.fc2_big_bm,
                engine=pol.engine,
                min_blocks=pol.mb_l2,
                e_local=el,
                l2_weights=pol.l2_weights,
                combine_fp8=pol.combine_fp8,
                has_tail_kernel=has_tail2,
                fast_flags=pol.fast_flags,
                topk=tk,
                t_max=t_max,
                e_slots=e_slots,
                max_rows=max_rows,
                max_tiles=max_tiles,
                pull_only=pull_only,
            )
        else:
            k_fc2_main = compile_ep64_fc2_single(
                bm=pol.fc2_big_bm,
                fc2_bn=pol.fc2_bn,
                engine=pol.engine,
                stages=pol.stages_l2,
                min_blocks=pol.mb_l2,
                e_local=el,
                l2_weights=pol.l2_weights,
                combine_fp8=pol.combine_fp8,
                is_tail=False,
                has_tail_kernel=has_tail2,
                fast_flags=pol.fast_flags,
                topk=tk,
                t_max=t_max,
                e_slots=e_slots,
                max_rows=max_rows,
                max_tiles=max_tiles,
                pull_only=pull_only,
            )
        k_fc2_tail = (
            compile_ep64_fc2_single(
                bm=pol.fc2_tail_bm,
                fc2_bn=pol.fc2_bn,
                engine="fp4" if pol.fc2_tail_bm <= 64 else pol.engine,
                stages=3 if pol.fc2_tail_bm <= 64 else pol.stages_l2,
                min_blocks=2,
                e_local=el,
                l2_weights=pol.l2_weights if pol.fc2_tail_bm > 64 else False,
                combine_fp8=pol.combine_fp8,
                is_tail=True,
                has_tail_kernel=True,
                fast_flags=pol.fast_flags,
                topk=tk,
                t_max=t_max,
                e_slots=e_slots,
                max_rows=max_rows,
                max_tiles=max_tiles,
                pull_only=pull_only,
            )
            if has_tail2
            else None
        )

        tk_buf = taken if taken is not None else self.dummy_taken
        has_tk = 1 if taken is not None else 0
        mid_bf16_u32 = self.mid_bf16.view(torch.uint32).reshape(max_rows, I // 2)

        if stage_events is not None:
            stage_events[0].record(main_stream)
        if pol.route_amax and (not is_pull or pol.disp_lowt or t_max > 4096):
            raise ValueError("Packed maxima require the V4 pull descriptor on every rank")
        if pol.disp_lowt and is_pull and t <= 32:
            q_ctas = 0 if t <= 4 else (4 if t <= 16 else 8)
            k_disp_lt = compile_ep64_disp_lowt(
                q_ctas=q_ctas,
                topk=tk,
                t_max=t_max,
                e_slots=e_slots,
                pull_only=pull_only,
            )
            k_disp_lt(
                x_u32,
                idx_i64,
                w_f32,
                self.local_weights,
                self.phys_lut,
                peers,
                self.state_i32,
                t,
                self.e_phys_total,
                self.rank,
            )
        else:
            if pol.disp_tok_ctas > 0:
                tok_ctas = pol.disp_tok_ctas
            elif is_pull and t <= 64:
                tok_ctas = 16
            elif is_pull and t > 384:
                tok_ctas = 128
            elif is_pull and t > 256:
                tok_ctas = 92
            else:
                tok_ctas = 64
            disp_mb = 5 if tok_ctas > 92 else 4
            k_disp = compile_ep64_disp_v4(
                route_amax=pol.route_amax,
                pull_mode=is_pull,
                tok_ctas=tok_ctas,
                min_blocks=disp_mb,
                topk=tk,
                t_max=t_max,
                e_slots=e_slots,
                pull_only=pull_only,
            )
            k_disp(
                x_u32,
                idx_i64,
                idx_i64.reshape(-1),
                w_f32,
                self.local_weights,
                self.phys_lut,
                self.rank_phys_range,
                self.local_exp_cnt,
                peers,
                self.state_i32,
                t,
                self.e_phys_total,
                self.rank,
            )
        if stage_events is not None:
            stage_events[1].record(main_stream)

        if defer_shared_after_disp and shared_fn is not None:
            shared_on_side_stream = True
            self.ev_sh_fork.record(main_stream)
            with torch.cuda.stream(self.side_stream):
                self.side_stream.wait_event(self.ev_sh_fork)
                if not capturing:
                    x_c.record_stream(self.side_stream)
                sh_out = shared_fn(x_c).contiguous()
                sh_u32 = sh_out.view(torch.uint32).reshape(t, H // 2)
                self.ev_sh_join.record(self.side_stream)
            if not capturing:
                sh_out.record_stream(main_stream)

        k_bar1 = compile_ep64_disp_barrier_plan(
            big_bm=pol.big_bm,
            tail_bm=pol.tail_bm,
            fc2_big_bm=pol.fc2_big_bm,
            fc2_tail_bm=pol.fc2_tail_bm,
            e_local=el,
            topk=tk,
            t_max=t_max,
            e_slots=e_slots,
            max_tiles=max_tiles,
            pull_only=pull_only,
            fc1_tile_limit=pol.fc1_tile_limit,
            gather_head=pol.gather_head,
            order_fc2=pol.fc2_stream,
        )
        k_bar1(
            peers,
            self.state_i32,
            self.exp_cnt,
            self.exp_base,
            self.exp_rank_prefix,
            self.tmap_big,
            self.tmap_tail,
            self.tmap_big2,
            self.tmap_tail2,
            tk_buf,
            self.rank,
            has_tk,
        )
        if stage_events is not None:
            stage_events[2].record(main_stream)

        if defer_shared_after_bar1 and shared_fn is not None:
            shared_on_side_stream = True
            self.ev_sh_fork.record(main_stream)
            with torch.cuda.stream(self.side_stream):
                self.side_stream.wait_event(self.ev_sh_fork)
                if not capturing:
                    x_c.record_stream(self.side_stream)
                sh_out = shared_fn(x_c).contiguous()
                sh_u32 = sh_out.view(torch.uint32).reshape(t, H // 2)
                self.ev_sh_join.record(self.side_stream)
            if not capturing:
                sh_out.record_stream(main_stream)

        gath_mb = pol.gath_mb if pol.gath_mb > 0 else (4 if is_pull else 8)

        def gather(part: int) -> None:
            worker = compile_ep64_gath_worker(
                whole_row=pol.route_amax and part == 1,
                route_amax=pol.route_amax,
                e_local=el,
                min_blocks=pol.head_mb if part == 1 and pol.head_mb else gath_mb,
                pull_mode=is_pull,
                gath_cus=pol.gath_cus,
                topk=tk,
                t_max=t_max,
                e_slots=e_slots,
                max_rows=max_rows,
                pull_only=pull_only,
                part=part,
            )
            worker(
                peers,
                self.state_i32,
                self.exp_cnt,
                self.exp_base,
                self.exp_rank_prefix,
                self.hit_meta,
                self.grouped_a,
                self.grouped_s,
                self.rank,
            )

        prefetch, pack, compact = pol.fc1_flags(tail=False, swiglu_limit=swiglu_limit)

        def project(part: int) -> None:
            worker = compile_ep64_fc1_single(
                bm=pol.big_bm,
                fc1_bn=pol.fc1_bn,
                engine=pol.engine,
                stages=pol.stages_l1,
                min_blocks=pol.mb_l1,
                e_local=el,
                l2_weights=pol.l2_weights,
                is_tail=False,
                fast_flags=pol.fast_flags,
                max_rows=max_rows,
                max_tiles=max_tiles,
                part=part,
                prefetch_next=prefetch,
                pack_mid=pack,
                compact_fc1=compact,
                short_m=pol.short_m if compact else 0,
            )
            worker(
                self.grouped_a,
                self.grouped_s,
                b1_u8,
                ws1_u32,
                mid_bf16_u32,
                self.tmap_big,
                self.state_i32,
                float(inv_scale13),
                float(swiglu_limit),
            )

        gather(1 if pol.gather_head else 0)
        if stage_events is not None:
            stage_events[3].record(main_stream)
        if pol.gather_head:
            self.gather_start.record(main_stream)
            assert self.gather_stream is not None
            with torch.cuda.stream(self.gather_stream):
                self.gather_stream.wait_event(self.gather_start)
                if stage_events is not None and len(stage_events) >= 13:
                    stage_events[9].record(self.gather_stream)
                gather(2)
                if stage_events is not None and len(stage_events) >= 13:
                    stage_events[10].record(self.gather_stream)
                self.gather_done.record(self.gather_stream)
            project(1)
            if stage_events is not None and len(stage_events) >= 13:
                stage_events[11].record(main_stream)
            main_stream.wait_event(self.gather_done)
            if stage_events is not None and len(stage_events) >= 13:
                stage_events[12].record(main_stream)
            project(2)
        else:
            project(0)
        if has_tail1:
            tail1_stages = 3 if pol.tail_bm <= 32 else (2 if pol.tail_bm <= 64 else pol.stages_l1)
            tail1_mb = 4 if pol.tail_bm <= 32 else (3 if pol.tail_bm <= 64 else pol.mb_l1)
            tail_prefetch, tail_pack, tail_compact = pol.fc1_flags(tail=True, swiglu_limit=swiglu_limit)
            k_fc1_tail = compile_ep64_fc1_single(
                bm=pol.tail_bm,
                fc1_bn=pol.fc1_bn,
                engine="fp4" if pol.tail_bm <= 64 else pol.engine,
                stages=tail1_stages,
                min_blocks=tail1_mb,
                e_local=el,
                l2_weights=pol.l2_weights if pol.tail_bm > 64 else False,
                is_tail=True,
                fast_flags=pol.fast_flags,
                max_rows=max_rows,
                max_tiles=max_tiles,
                prefetch_next=tail_prefetch,
                pack_mid=tail_pack,
                compact_fc1=tail_compact,
            )
            k_fc1_tail(
                self.grouped_a,
                self.grouped_s,
                b1_u8,
                ws1_u32,
                mid_bf16_u32,
                self.tmap_tail,
                self.state_i32,
                float(inv_scale13),
                float(swiglu_limit),
            )
        if stage_events is not None:
            stage_events[4].record(main_stream)

        k_midq(
            mid_bf16_u32,
            self.hit_meta,
            self.mid_q.view(torch.uint32).reshape(max_rows, I // 4),
            self.mid_s,
            self.state_i32,
        )
        if stage_events is not None:
            stage_events[5].record(main_stream)

        k_fc2_main(
            self.mid_q,
            self.mid_s,
            b2_u8,
            ws2_u32,
            self.hit_meta,
            self.tmap_big2,
            peers,
            self.state_i32,
            float(inv_scale2),
            self.rank,
        )
        if has_tail2 and k_fc2_tail is not None:
            k_fc2_tail(
                self.mid_q,
                self.mid_s,
                b2_u8,
                ws2_u32,
                self.hit_meta,
                self.tmap_tail2,
                peers,
                self.state_i32,
                float(inv_scale2),
                self.rank,
            )
        if stage_events is not None:
            stage_events[6].record(main_stream)

        if add_sh != 0 and shared_fn is not None and t > 0 and sh_timing == "before_bar2":
            sh_out = shared_fn(x_c).contiguous()
            sh_u32 = sh_out.view(torch.uint32).reshape(t, H // 2)

        k_bar2 = compile_ep64_ret_barrier()
        k_bar2(peers, self.state_i32, self.rank)
        if stage_events is not None:
            stage_events[7].record(main_stream)

        if add_sh != 0 and t > 0:
            if shared_on_side_stream:
                main_stream.wait_event(self.ev_sh_join)
            elif sh_timing == "seq" and shared_fn is not None:
                sh_out = shared_fn(x_c).contiguous()
                sh_u32 = sh_out.view(torch.uint32).reshape(t, H // 2)

        k_comb = compile_ep64_combine(
            combine_fp8=pol.combine_fp8,
            min_blocks=8,
            comb_cus=pol.comb_cus,
            topk=tk,
            t_max=t_max,
            e_slots=e_slots,
            pull_only=pull_only,
        )
        k_comb(self.local_weights, sh_u32, out_u32, peers, self.state_i32, t, self.rank, add_sh)
        if out_c is not out:
            out.copy_(out_c)
        if stage_events is not None:
            stage_events[8].record(main_stream)
        return out
