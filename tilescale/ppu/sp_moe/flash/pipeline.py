# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""EP16 persistent block wavefront. A block is one expert's padded M tile."""

from functools import lru_cache

import tilelang
from tilelang.ppu import language as T

from . import dispatch as d
from .device import INTRINSICS, PROJECTIONS

PIPE = r"""
// Warp 0 owns A and its scale loads. Each lane acquires one producer.
// The synchronized warp can issue A, and all other warps must meet it
// at the first staging barrier before using any of the newly published data.
static __device__ __forceinline__ void await_slots(int* slots, int count, int epoch) {
    if (threadIdx.x < 32) {
        if (threadIdx.x < count) {
            int* p = slots + threadIdx.x;
            while (ppu_ldbl_u32(uint64_t(p)) != unsigned(epoch))
                asm volatile("ppu.nanosleep.u32 64;" ::: "memory");
            while (ppu_gpu_ld_acq_i32(p) != epoch)
                asm volatile("ppu.nanosleep.u32 64;" ::: "memory");
        }
        __syncwarp();
    }
}
// Use a monotonically assigned ticket, never a hardware block ID, for work
// ownership. All prerequisites of a waiting task have already been issued.
// No CTA holding a producer task can reserve a new ticket before publishing.
static __device__ __forceinline__ void wavefront(
    void* sm, int* ticket, int* cursor, const int* queue, int nt, uint64_t off,
    int m, int ud, uint64_t* tags, int* received, int epoch,
    unsigned char* a, uint16_t* sa, const void* w1, const void* s1,
    unsigned char* mid, uint16_t* ms, const void* w2, const void* s2) {
    constexpr int up = 2 * TS_INTERMEDIATE / 256, down = TS_HIDDEN / 256;
    // Issue 'ud' tiles of FC1, then interleave each new tile with FC2
    // from 'ud' tiles back. The remaining FC2 tiles form the drain.
    ud = min(ud, nt);
    constexpr int width = up + down;
    int p2 = ud * up, p3 = p2 + (nt - ud) * width;
    int limit = nt * width;
    // Only jobs in the FC1 prologue can be reserved. Backfill CTAs
    // and later iterations claim tickets strictly after the reserved prefix.
    int fixed = min(p2, TS_RESERVED);
#ifdef SP_DYNAMIC
    // Only a resident producer can own a prediction. Pending CTAs cannot
    // hold the dispatch grid or an FC2 consumer behind a reserved prefix.
    int initial = TS_PRIMARY ? *ticket : -1;
    const int predicted = initial;
#else
    int initial = TS_PRIMARY && int(blockIdx.x) < fixed ? int(blockIdx.x) : -1;
#endif
    for (;;) {
        if (!threadIdx.x)
            *ticket = initial >= 0 ? initial : fixed + ppu_gpu_add_rlx_i32(cursor, 1);
        initial = -1;
        __syncthreads();
        int job = *ticket;
        if (job >= limit) break;
        int wave, stripe;
        if (job < p2) {
            wave = job / up;
            stripe = job % up;
        } else if (job < p3) {
            wave = ud + (job - p2) / width;
            stripe = (job - p2) % width;
        } else {
            wave = nt + (job - p3) / down;
            stripe = up + (job - p3) % down;
        }
        int tile = wave - (stripe >= up ? ud : 0);
        int e = queue[tile * 3], row = queue[tile * 3 + 1], v = queue[tile * 3 + 2];
        if (stripe < up) {
            await_slots(received + TS_INPUT_OFF + tile * 16, (v + 3) / 4, epoch);
            int b = stripe;
            // Skipped experts and multi-tile experts shift the mapping.
            // Re-read all packets on a mismatch; no routing assumptions.
#ifdef SP_DYNAMIC
            int cached = job == predicted && job < p2 && job < TS_PRIMED && e == tile ? 3 : 0;
#else
            int cached = job < fixed && e == tile ? 3 : 0;
#endif
            ts_mx_pipe<TS_STAGES, 2 * TS_INTERMEDIATE, TS_HIDDEN>(sm, a, w1, sa, s1, m, e, b * 256, row,
                                      mid + row * (TS_INTERMEDIATE / 2) + b * 64,
                       ms + b * 2 * m + row, v, cached);
            __ppu_wait_vstcnt(0);
            __syncthreads();
            if (!threadIdx.x)
                ppu_gpu_st_rel_i32(received + TS_FC1_OFF + tile * 32 + b, epoch);
        } else {
            await_slots(received + TS_FC1_OFF + tile * 32, up, epoch);
            int b = stripe - up;
            dn_pipe<TS_STAGES, TS_HIDDEN, TS_INTERMEDIATE>(sm, mid, w2, ms, s2, m, e, b * 256, row,
                       tags + row, v, off + OUT_OFF * 4 + b * 512);
        }
    }
}
"""


@lru_cache(maxsize=5)
def build_pipe(*, geometry, compact, grid=153, trace=False, hw=0, comm=False, ces=0, shared_blocks=0):
    h, i, local = geometry.hidden, geometry.intermediate, geometry.local
    cut = 64
    stages, threads = 3, 128
    total_grid = grid
    if hw:
        # The three-CU engine is part of the communication mask.
        extra = 4 * (4 * ces - 1)
        primary = grid - extra
        total_grid = primary + extra
        grid = extra if comm else primary
    # Compact slot: 4096 B A + 16384 B B + 256 B B scales + up to
    # 512 B A scales. Round to 1024 B to keep subsequent AIU loads aligned.
    step = 21504 if compact else 16384 + cut * 64
    data_bytes = stages * step
    words = (data_bytes + (0 if compact else stages * 1280)) // 128
    max_rows, max_tiles = geometry.max_rows, geometry.max_rows // 64
    _, _, _, _, out, _, stride, _ = d.window_layout(geometry)
    sf1, sf2 = (1, 1) if compact else (h // 64, i // 64)
    s1_width, s2_width = (2 * i // 128, h // 128) if compact else (2 * i, h)
    w1_bytes = h // 2 + (h // 128 if compact else 0)
    w2_bytes = i // 2 + (i // 128 if compact else 0)
    dynamic = bool(hw and geometry.situ)
    reserved = primary if hw and not shared_blocks and not dynamic else 0
    inline_shared = bool(hw and not comm and shared_blocks)
    stage_weights = bool(hw and not comm and not inline_shared)
    source = INTRINSICS + ("\n#define SP_SITU 1\n" if geometry.situ else "") + PROJECTIONS + PIPE
    if dynamic:
        source = "#define SP_DYNAMIC 1\n" + source
    source += f"\n// mask {hw}\n"
    for k, v in [
        ("TS_RESERVED", reserved),
        ("TS_PRIMARY", int(stage_weights)),
        ("TS_PRIMED", primary if hw else 0),
        ("TS_FC1_OFF", d.SP_FC1 - d.ST_TOTAL),
        ("TS_INPUT_OFF", geometry.input_offset - d.ST_TOTAL),
        ("TS_COMPACT", int(compact)),
        ("TS_SPLIT", 1),
        ("TS_STAGES", stages),
        ("TS_DATA_BYTES", data_bytes),
        ("TS_HIDDEN", h),
        ("TS_INTERMEDIATE", i),
        ("CUT_ROWS", cut),
        ("TS_SF_BASE", 20736 if compact else data_bytes),
        ("TS_SF_STEP", step if compact else 1280),
        ("STRIDE", step),
        ("A_BYTES", cut * 64),
        ("OUT_OFF", out),
    ]:
        source = source.replace(k, str(v))
    length = geometry.state_words
    received_off = d.ST_TOTAL
    from .exchange import SP_HELPERS, make_gather

    gather = make_gather(geometry, False, reserved)
    help_first = make_gather(geometry, True, reserved, 0)
    help_second = make_gather(geometry, True, reserved, 1)
    public_offset = d.window_layout(geometry)[-1] + 4096
    source += SP_HELPERS.replace("SP_INPUT_BYTES", str(public_offset)).replace("SP_TRACE", str(int(trace)))
    if stage_weights and not dynamic:
        from .device import PACK_INPUT
        from .exchange import EARLY_PACK

        source += PACK_INPUT.replace("ts_pair(", "ts_input_pair(") + EARLY_PACK
    source = source.replace("SP_H", str(h)).replace("SP_TOP", str(geometry.topk))
    counter = d.C_N_BIG
    if inline_shared:
        from ..partition import shared_source

        source += shared_source()
    routed_blocks = grid - shared_blocks

    @tilelang.jit(
        target={"kind": "ppu", "arch": "ppu_15"},
        execution_backend="hgrtc" if hw else "tvm_ffi",
        pass_configs={
            "tl.disable_aiu_lower": False,
            "tl.disable_thread_storage_sync": True,
            "tl.enable_aggressive_shared_memory_merge": True,
            "tl.disable_ldmat_swzl": False,
            "tl.disable_warp_specialized": True,
        },
    )
    def build():
        @T.prim_func
        def flow(
            a: T.Tensor((max_rows, h // 2), T.uint8),
            sa: T.Tensor((h // 64, max_rows), T.uint16),
            w1: T.Tensor((local * 2 * i, w1_bytes), T.int8),
            s1: T.Tensor((local * sf1, s1_width), T.uint16),
            mid: T.Tensor((max_rows, i // 2), T.uint8),
            ms: T.Tensor((i // 64, max_rows), T.uint16),
            w2: T.Tensor((local * h, w2_bytes), T.int8),
            s2: T.Tensor((local * sf2, s2_width), T.uint16),
            tags: T.Tensor((max_rows,), T.uint64),
            queue: T.Tensor((max_tiles, 3), T.int32),
            bases: T.Tensor((local + 1,), T.int32),
            prefix: T.Tensor((local, 16), T.int32),
            peers: T.Tensor((16,), T.int64),
            state: T.Tensor((length,), T.int32),
            rank: T.int32,
            ud: T.int32,
            xaddr: T.int64,
            nrows: T.int32,
            place: T.int64,
            dx: T.int64,
            ds: T.int64,
            du: T.int64,
            dsu: T.int64,
            dd: T.int64,
            dsd: T.int64,
            act: T.int64,
            dm: T.int64,
            dms: T.int64,
            output: T.int64,
            lut: T.int64,
        ):
            with T.Kernel(grid, threads=threads) as _bx:
                T.import_source(source)
                ep = state[d.ST_EPOCH] + 1 if hw and not comm else state[1]
                slot = ep & 1
                base = T.if_then_else(slot == 0, d.ST_SLOT0, d.ST_SLOT1)

                # One allocation. An earlier scalar ticket would move the AIU
                # staging area by 16 bytes and invalidate its alignment.
                sm = T.alloc_shared((words + 1, 32), T.uint32)
                ticket = T.view(sm, ((words + 1) * 32,), "int32")
                nt = T.alloc_var("int32", init=0)
                if stage_weights:
                    if dynamic:
                        first = T.call_extern(
                            "int32", "sp_next", T.access_ptr(state[base + d.C_PROJECT_ROW], "rw"), T.access_ptr(ticket[words * 32], "rw")
                        )
                        T.call_extern(
                            "void", "prestage_weights", T.access_ptr(sm[0, 0], "w"), T.access_ptr(w1[0, 0], "r"), T.min(first, grid - 1)
                        )
                    else:
                        T.call_extern("void", "prestage_weights", T.access_ptr(sm[0, 0], "w"), T.access_ptr(w1[0, 0], "r"), _bx)
                if stage_weights and not dynamic:
                    mine = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), rank)
                    nt = T.call_extern(
                        "int32",
                        "sp_prepare",
                        T.access_ptr(ticket[0], "rw"),
                        T.access_ptr(state[base + d.C_PACK_DONE], "rw"),
                        T.access_ptr(state[base + d.C_PLAN_READY], "r"),
                        xaddr,
                        nrows,
                        mine + T.uint64(public_offset),
                    )
                else:
                    nt = state[base + counter]
                if hw:
                    if trace:
                        T.call_extern("void", "sp_record", T.access_ptr(state[8], "rw"), 0 if comm else 1)
                    if dynamic and not comm:
                        # Keep the first resident producers available for the
                        # tail even if the communication grid is issued late.
                        if ticket[words * 32] < 12:
                            gather(a, sa, tags, queue, bases, prefix, peers, state, rank, nt, slot, ticket)
                        else:
                            help_first(a, sa, tags, queue, bases, prefix, peers, state, rank, nt, slot, ticket)
                            help_second(a, sa, tags, queue, bases, prefix, peers, state, rank, nt, slot, ticket)
                    elif comm or inline_shared:
                        # The shared CTAs read their independent PTPC input and can
                        # start FC1 immediately. The other CTAs drain all pull tickets.
                        if comm or _bx < routed_blocks:
                            gather(a, sa, tags, queue, bases, prefix, peers, state, rank, nt, slot, ticket)
                        if trace:
                            T.call_extern("void", "sp_record", T.access_ptr(state[8], "rw"), 2)
                    else:
                        help_first(a, sa, tags, queue, bases, prefix, peers, state, rank, nt, slot, ticket)
                        # Bound compute-side assistance. Long pulls stay on
                        # the communication partition as FC1 starts.
                        help_second(a, sa, tags, queue, bases, prefix, peers, state, rank, nt, slot, ticket)
                    if stage_weights:
                        T.call_extern("void", "finish_prestage")
                else:
                    gather(a, sa, tags, queue, bases, prefix, peers, state, rank, nt, slot, ticket)
                if inline_shared:  # noqa: SIM102 - specialize before lowering the runtime CTA predicate
                    if _bx >= routed_blocks:
                        T.call_extern(
                            "void",
                            "ts_flash::inline_ptpc",
                            T.access_ptr(sm[0, 0], "rw"),
                            _bx - routed_blocks,
                            T.access_ptr(state[d.ST_TOTAL + 80], "rw"),
                            place,
                            dx,
                            ds,
                            du,
                            dsu,
                            dd,
                            dsd,
                            act,
                            dm,
                            dms,
                            output,
                            lut,
                        )
                T.call_extern(
                    "void",
                    "wavefront",
                    T.access_ptr(sm[0, 0], "rw"),
                    T.access_ptr(ticket[words * 32], "rw"),
                    T.access_ptr(state[base + d.C_PROJECT_ROW], "rw"),
                    T.access_ptr(queue[0, 0], "r"),
                    nt,
                    T.cast(d.SYM_HEADER + slot * stride, "uint64") * T.uint64(4),
                    max_rows,
                    ud,
                    T.access_ptr(tags[0], "rw"),
                    T.access_ptr(state[received_off], "rw"),
                    ep,
                    T.access_ptr(a[0, 0], "rw"),
                    T.access_ptr(sa[0, 0], "rw"),
                    T.access_ptr(w1[0, 0], "r"),
                    T.access_ptr(s1[0, 0], "r"),
                    T.access_ptr(mid[0, 0], "rw"),
                    T.access_ptr(ms[0, 0], "rw"),
                    T.access_ptr(w2[0, 0], "r"),
                    T.access_ptr(s2[0, 0], "r"),
                )
                T.call_extern("void", "ppu_wait_remote_stores")
                T.call_extern("void", "ppu_warp_fence_sys_uncache")
                tx = T.get_thread_binding()
                T.sync_threads()
                if tx == 0:
                    sm[0, 0] = T.cast(
                        T.call_extern(
                            "int32",
                            "ppu_gpu_add_acqrel_i32",
                            T.access_ptr(state[base + d.C_FC2_DONE], "w"),
                            1,
                        ),
                        "uint32",
                    )
                T.sync_threads()
                if sm[0, 0] == total_grid - 1:
                    my_peer = T.call_extern(
                        "uint64",
                        "ppu_load_peer_addr",
                        T.access_ptr(peers[0], "r"),
                        rank,
                    )
                    if tx < d.R:
                        dst = T.call_extern(
                            "uint64",
                            "ppu_load_peer_addr",
                            T.access_ptr(peers[0], "r"),
                            tx,
                        )
                        flag = T.cast(
                            (d.SYM_RET_FLAG_OFF + rank * d.FLAG_STRIDE_U32) * 4,
                            "uint64",
                        )
                        T.call_extern("void", "ppu_stbl_u32", dst + flag, T.cast(ep, "uint32"))
                        T.call_extern("void", "ppu_wait_remote_stores")
                        r_addr = my_peer + T.cast(
                            (d.SYM_RET_FLAG_OFF + tx * d.FLAG_STRIDE_U32) * 4,
                            "uint64",
                        )
                        while (
                            T.call_extern(
                                "int32",
                                "ppu_u32_lt",
                                T.call_extern("uint32", "ppu_ldbl_u32", r_addr),
                                T.cast(ep, "uint32"),
                            )
                            != 0
                        ):
                            pass
                    T.sync_threads()
                    if tx == 0:
                        T.call_extern(
                            "void",
                            "ppu_gpu_st_rel_i32",
                            T.access_ptr(state[d.ST_EPOCH], "w"),
                            ep,
                        )

        return flow

    return build()
