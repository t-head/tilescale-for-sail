# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build the peer dispatch, quantization and expert tile planner for EP32."""

# TileLang resolves local tensor shape annotations at decoration time.
from functools import lru_cache

import tilelang

try:
    from tilelang.ppu import language as T
except ImportError:
    import tilelang.language as T

from ..ep16.qwen45.device import INTRINSICS, PACK_INPUT

H = 2560
FLAG_STRIDE_U32 = 32
SYM_DISP_FLAG_OFF = 0


def window_layout(R=32):
    """Offsets in uint32 words within one epoch slot, followed by total bytes."""
    t_max, topk, e_slots, x_ranks = 512, 10, 24, 1
    BLK128_SCALES = H // 128
    off_recv_cnt = 0  # [R, MAX_E_LOCAL] u32
    off_src_topk = ((off_recv_cnt + R * e_slots) + 31) & ~31  # [e_slots, R, t_max] u32
    off_x_s = ((off_src_topk + e_slots * R * t_max) + 31) & ~31
    off_x_q = ((off_x_s + x_ranks * t_max) + 31) & ~31
    off_out = ((off_x_q + x_ranks * t_max * (H // 4)) + 31) & ~31
    out_words = t_max * topk * (2624 // 2)
    off_out_s = ((off_out + out_words) + 31) & ~31
    out_s_words = t_max * topk * BLK128_SCALES
    slot_stride = ((off_out_s + out_s_words) + 31) & ~31
    total_bytes = (2 * R * FLAG_STRIDE_U32 + 2 * slot_stride) * 4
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


@lru_cache(maxsize=2)
def build_dispatch(R=32, *, row12s=False):
    """Pack local inputs with one warp per token and publish counts per peer."""
    topk, t_max, min_blocks, seg = 10, 512, 4, 1
    off_recv_cnt, off_src_topk, off_x_s, off_x_q, _, _, slot_stride, _ = window_layout(R)
    source = (
        INTRINSICS
        + PACK_INPUT
        + """
static __device__ __forceinline__ int map_e(int i, const int* lut, unsigned char pad){
    return (!pad && (unsigned)i<640u)?lut[i]:-1;
}
static __device__ __forceinline__ void send_routes(
 const int* ids,const int* lut,const unsigned char* pad,int* counts,
 int rank,int owner,uint64_t dest){
 int t=threadIdx.x;
 int raw[5],phy[5];
#pragma unroll
 for(int j=0;j<5;j++) raw[j]=ids[(t/2)*10+(t&1)*5+j];
#pragma unroll
 for(int j=0;j<5;j++){
  int i=raw[j];
  phy[j]=map_e(i,lut,pad[t/2]);
 }

 int code0=(t/2)*16+5*(t&1);

#pragma unroll
 for(int j=0;j<5;j++){
  int e=phy[j];
  unsigned el=unsigned(e)>>5;
  if((e&31)==owner && el<24){
   int loc=ppu_smem_add_i32(counts+el,1);
    ppu_stbl_u32(dest+((el*32+rank)*512+loc)*4,code0+j);
  }
 }

}
static __device__ __forceinline__ float round_e(float x){
    unsigned b=__float_as_uint(x);
    return __uint_as_float((b&0x7fffffff)>0x7f800000?0x7fff0000:
        ((b+0x7fff+((b>>16)&1))&0xffff0000));
}
"""
    )
    e_local = MAX_E_LOCAL = 24
    SYM_HEADER = 2 * R * FLAG_STRIDE_U32
    max_tiles = 2584
    cutoff = 32 if R == 32 else 0
    assert R == 32
    peers_per_cta = 1
    shift = 5
    if row12s:
        from .ep32_row12s import COMPACT

        source += COMPACT
    # In the fixed-row path packing is complete before this launch. Senders
    # take blocks 0..31 and block 32 can start polling immediately.
    tok_ctas, nw = (1, 12) if row12s else (16, 10)
    first_sender = 0 if row12s else tok_ctas
    readers, pairs = (384, 1) if row12s else (192, 2)
    peer_slots = peers_per_cta * e_local
    off_ec = 0
    off_cnt = MAX_E_LOCAL * 2
    tot_sm = off_cnt + e_local * R + 8

    packer = f"ts_pack_input<{seg}>"
    n_warps = nw
    threads = n_warps * 32
    grid_x = tok_ctas + R // peers_per_cta
    assert grid_x <= 39 * min_blocks, f"grid_x={grid_x} exceeds resident capacity {39 * min_blocks}"
    off_peers = peer_slots
    off_tmp = off_peers + R * 2
    sm_u32 = off_tmp + 8

    # Each reader warp scans either two or four experts across 32 sources.
    # Each expert receives at most 32*512 rows, so the packed prefix
    # sum has no carry between its two 16-bit fields.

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
            phys_idx: T.Tensor((T_dyn, topk), "int32"),
            phys_idx_flat: T.Tensor((T_rt,), "int32"),
            lut: T.Tensor((640,), "int32"),
            pad: T.Tensor((T_dyn,), "uint8"),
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
                if bx >= first_sender and bx < first_sender + R:
                    begin = T.alloc_var("int32", init=tx)
                    while begin < peer_slots:
                        sm_i32[begin] = 0
                        begin = begin + threads
                T.sync_threads()

                my_peer = T.call_extern(
                    "uint64",
                    "ppu_load_peer_split",
                    T.access_ptr(sm[off_peers], "r"),
                    T.access_ptr(sm[off_peers + R], "r"),
                    rank,
                )
                did_any = T.alloc_var("int32", init=0)

                if bx >= first_sender and bx < first_sender + R:
                    did_any = 1
                    first_peer = (bx - first_sender) * peers_per_cta
                    tot_rt = num_tokens * topk
                    if row12s:
                        target = (rank + first_peer) & 31
                        remote = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), target)
                        T.call_extern(
                            "void",
                            "publish_routes",
                            T.access_ptr(phys_idx_flat[0], "r"),
                            T.access_ptr(sm_i32[0], "rw"),
                            rank,
                            target,
                            remote + sym_slot_b + T.uint64(4 * off_src_topk),
                            remote + T.cast(rank * FLAG_STRIDE_U32 * 4, "uint64"),
                            ep,
                        )
                        if tx < 50:
                            index = bx * 50 + tx
                            tid = index // 10
                            j = index % 10
                            local_weights[tid, j] = T.if_then_else(
                                phys_idx_flat[index] >= 0,
                                T.call_extern("float32", "round_e", in_weights[tid, j]),
                                T.float32(0),
                            )
                    elif num_tokens == 160:
                        target_rank = (rank + first_peer) & 31
                        target_base = T.call_extern(
                            "uint64",
                            "ppu_load_peer_split",
                            T.access_ptr(sm[off_peers], "r"),
                            T.access_ptr(sm[off_peers + R], "r"),
                            target_rank,
                        )
                        T.call_extern(
                            "void",
                            "send_routes",
                            T.access_ptr(phys_idx_flat[0], "r"),
                            T.access_ptr(lut[0], "r"),
                            T.access_ptr(pad[0], "r"),
                            T.access_ptr(sm_i32[0], "rw"),
                            rank,
                            target_rank,
                            target_base + sym_slot_b + T.uint64(4 * off_src_topk),
                        )
                    else:
                        pi = T.alloc_var("int32", init=tx)
                        while pi < tot_rt:
                            pe = T.cast(
                                T.call_extern(
                                    "int32",
                                    "map_e",
                                    phys_idx_flat[pi],
                                    T.access_ptr(lut[0], "r"),
                                    pad[pi // 10],
                                ),
                                "int32",
                            )
                            el = pe >> shift
                            owner = pe & (R - 1)
                            cohort = ((owner - rank) & (R - 1)) - first_peer
                            if pe >= 0 and pe < e_phys_total and cohort >= 0 and cohort < peers_per_cta and el < e_local:
                                loc = T.call_extern(
                                    "int32",
                                    "ppu_smem_add_i32",
                                    T.access_ptr(sm_i32[cohort * e_local + el], "w"),
                                    1,
                                )
                                dest = T.call_extern(
                                    "uint64",
                                    "ppu_load_peer_split",
                                    T.access_ptr(sm[off_peers], "r"),
                                    T.access_ptr(sm[off_peers + R], "r"),
                                    owner,
                                )
                                out_addr = sym_slot_b + T.cast(
                                    off_src_topk + (el * R + rank) * t_max + loc,
                                    "uint64",
                                ) * T.uint64(4)
                                T.call_extern(
                                    "void",
                                    "ppu_stbl_u32",
                                    dest + out_addr,
                                    T.cast(((pi // 10) << 4) | (pi % 10), "uint32"),
                                )
                            pi = pi + threads
                    if not row12s:
                        T.sync_threads()

                        count_slot = T.alloc_var("int32", init=tx * 2)
                        while count_slot < peer_slots:
                            peer = (rank + first_peer + count_slot // e_local) & (R - 1)
                            p_base = T.call_extern(
                                "uint64",
                                "ppu_load_peer_split",
                                T.access_ptr(sm[off_peers], "r"),
                                T.access_ptr(sm[off_peers + R], "r"),
                                peer,
                            )
                            cnt_off = sym_slot_b + T.cast(
                                off_recv_cnt + rank * 16 + (count_slot % e_local) // 2,
                                "uint64",
                            ) * T.uint64(4)
                            T.call_extern(
                                "void",
                                "ppu_stbl_u32",
                                p_base + cnt_off,
                                T.cast(
                                    sm_i32[count_slot] + 65536 * sm_i32[count_slot + 1],
                                    "uint32",
                                ),
                            )
                            count_slot = count_slot + threads * 2
                elif not row12s:
                    idx = T.alloc_var("int32", init=bx * n_warps + warp)
                    while idx < num_tokens * seg:
                        did_any = 1
                        qt = idx // seg
                        if idx % seg == 0 and lane < 10:
                            pe = T.if_then_else(pad[qt] == 0, phys_idx[qt, lane], -1)
                            local_weights[qt, lane] = T.if_then_else(
                                pe >= 0 and pe < 640,
                                T.call_extern("float32", "round_e", in_weights[qt, lane]),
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
                if row12s:
                    if tx == 0:
                        sm_i32[off_tmp] = bx
                elif tx == 0:
                    sm_i32[off_tmp] = T.call_extern(
                        "int32",
                        "ppu_gpu_add_acqrel_i32",
                        T.access_ptr(state_i32[st_base + C_DISP_DONE], "w"),
                        1,
                    )
                T.sync_threads()
                if sm_i32[off_tmp] == grid_x - 1:
                    if not row12s and warp < 1 and lane < 32:
                        peer_r = (rank + warp * 32 + lane) & (R - 1)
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
                    if not row12s and tx < 192:
                        f_addr = my_peer + T.cast(
                            (SYM_DISP_FLAG_OFF + ((lane + rank) & (R - 1)) * FLAG_STRIDE_U32) * 4,
                            "uint64",
                        )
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
                    if tx < readers:
                        sender = (lane + rank) & (R - 1)
                        rows_here = T.alloc_local((2 * pairs,), "int32")
                        packed = T.alloc_local((pairs,), "int32")
                        if row12s:
                            header = my_peer + T.cast(sender * FLAG_STRIDE_U32 * 4, "uint64")
                            packed[0] = T.call_extern("int32", "read_pair", header, ep, warp)
                        else:
                            addr_cnt = my_peer + sym_slot_b + T.cast(off_recv_cnt + sender * 16 + warp * 2, "uint64") * T.uint64(4)
                            for ii in T.unroll(2):
                                packed[ii] = T.cast(
                                    T.call_extern("uint32", "ppu_ldbl_u32", addr_cnt + T.uint64(4) * T.cast(ii, "uint64")),
                                    "int32",
                                )
                        for ii in T.unroll(pairs):
                            packed_cnt = T.call_extern("int32", "ppu_warp_scan_inc_i32", packed[ii])
                            rows_here[2 * ii] = packed_cnt & 65535
                            rows_here[2 * ii + 1] = (packed_cnt >> 16) & 65535
                        for ii in T.unroll(2 * pairs):
                            ew = warp * (2 * pairs) + ii
                            p1 = rows_here[ii]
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

                    # Balanced EP16/32 uses only 64-row tiles. Maximum rows including
                    # per-expert padding: R*512*10 + e_local*63 <= 64*max_tiles.
                    # Clamp surplus lanes. A nested modulo can lose the warp boundary.
                    first = T.min(lane, e_local // 2 - 1) * 2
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
                    if tx < 192:
                        worker = tx // 8
                        ce = plan_sm[off_ec + worker]
                        packed = T.call_extern("int32", "ppu_shfl_i32", prefix - n1 - n0, worker // 2)
                        before = (packed & 65535) + (worker & 1) * T.call_extern("int32", "ppu_shfl_i32", n0, worker // 2)
                        position = T.alloc_var("int32", init=0)
                        for gi in T.unroll(3):
                            g = gi * 8 + tx % 8
                            cnt_g = plan_sm[off_ec + g]
                            key_g = ((cnt_g + 15) // 16) * 32 + g
                            key_me = ((ce + 15) // 16) * 32 + worker
                            position = position + T.if_then_else(key_g < key_me, (cnt_g + 63) // 64, 0)
                        position = position + T.call_extern("int32", "ppu_shfl_i32", position, lane ^ 1)
                        position = position + T.call_extern("int32", "ppu_shfl_i32", position, lane ^ 2)
                        position = position + T.call_extern("int32", "ppu_shfl_i32", position, lane ^ 4)
                        if tx % 8 == 0:
                            exp_base[worker] = before * width
                        j = T.alloc_var("int32", init=tx % 8)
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
                            # Both FC1 jobs for a pair process its 65-96
                            # live rows, using complementary output stripes.
                            if cutoff:
                                # Pair the short tail with its predecessor.
                                mark = T.if_then_else(
                                    (last - j) % 2 == 1,
                                    128,
                                    T.if_then_else(j > 0, 256, 0),
                                )
                                tmap_big[position + j, 2] = height + mark
                            else:
                                tmap_big[position + j, 2] = height
                            j = j + 8

        return dispatch_tokens

    return build()
