# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""EP16 persistent block wavefront. A block is one expert's padded M tile."""

from functools import lru_cache

import tilelang
from tilelang.ppu import language as T

from . import dispatch as d
from .device import INTRINSICS, PROJECTIONS

PIPE = r"""
template <int W>
static __device__ __forceinline__ void pull_rows(
    const int64_t* peers, uint64_t off, int rank, int expert, int row, int valid,
    int part, int parts, const int* prefix, const int* bases, uint64_t* tags,
    unsigned char* a, uint16_t* sa, int m) {
    int lane = threadIdx.x & 31;
    int j0 = row - bases[expert];
    int sum = prefix[expert * 16 + (lane & 15)];
    uint64_t me = ppu_load_peer_addr(peers, rank) + off;
    int first = part * W + threadIdx.x / 32;
    int step = parts * W;
    int my_j = first + lane * step;
    int n = j0 + my_j;
    int k = 0;
// Lanes 0..3 look up one metadata record each, then broadcast to the warp.
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int kk = __popc(__ballot_sync(0xffffffffu, j0 + first + r * step >= sum) &
                        65535u);
        if (lane == r) k = kk;
    }
    int prev = __shfl_sync(0xffffffffu, sum, (k + 15) & 15);
    int src = (k + rank) & 15;
    int ix = (expert * 16 + src) * 512 + n - (k ? prev : 0);
    int tk = 0;
    uint64_t peer = 0;
    if (my_j < valid) {
        tk = ppu_ldbl_u32(me + (ROUTE_OFF + ix) * 4);
        peer = ppu_load_peer_addr(peers, src);
        tags[row + my_j] =
            peer + uint64_t((tk >> 4) * 10 + (tk & 15)) * 5120 + (src == rank);
    }
#pragma unroll 2
    for (int j = first, r = 0; j < valid; j += step, r++) {
        int token = __shfl_sync(0xffffffffu, tk, r) >> 4;
        int who = __shfl_sync(0xffffffffu, src, r);
        uint64_t base = uint64_t(__shfl_sync(0xffffffffu, unsigned(peer >> 32), r))
                        << 32;
        base |= __shfl_sync(0xffffffffu, unsigned(peer), r);
        ts_pull_input(base + off + X_OFF * 4 + token * 2560, who == rank,
                      a + (row + j) * 1280, sa + row + j, m);
    }
}
static __device__ __forceinline__ void handoff(int* p) {
    // Drain the vector writes before the CTA barrier. The leader's device
    // scope acq_rel RMW then publishes writes from the whole block.
    __ppu_wait_vstcnt(0);
    __syncthreads();
    if (!threadIdx.x) ppu_gpu_add_acqrel_i32(p, 1);
}
static __device__ __forceinline__ void await_count(int* p, int count) {
    // Only warp 0 reads A and its scale planes. Warp 1 may issue the
    // independent B copy immediately. All four warps meet at ts_stage_wait
    // before reading either operand from shared memory. FC2 reads the
    // return tags only after this same first block barrier.
    if (threadIdx.x < 32) {
        if (!threadIdx.x)
            while (ppu_gpu_ld_acq_i32(p) < count) {
            }
        __syncwarp();
    }
}
// Use a monotonically assigned ticket, never a hardware block ID, for work
// ownership. All prerequisites of a waiting task have already been issued.
// No CTA holding a producer task can reserve a new ticket before publishing.
template <int W, bool G, bool D>
static __device__ __forceinline__ void wavefront(
    void* sm, int* ticket, int* cursor, int* ready, const int* queue,
    const int* bases, const int* prefix, const int64_t* peers, int rank, int nt,
    uint64_t off, int m, int dynamic_parts, int gu, int ud, uint64_t* tags,
    unsigned char* a, uint16_t* sa, const void* w1, const void* s1,
    unsigned char* mid, uint16_t* ms, const void* w2, const void* s2) {
    int parts = 4;
    if (!nt) return;
    if (!G) {
        parts = 0;
        gu = 0;
    }
    if (!D) ud = 0;
    int width = parts + 20 + (D ? 10 : 0);
    // A short queue can still overlap gather, FC1 and FC2. Keep every
    // producer ahead of its consumer and every wave length nonnegative.
    if (nt < gu + ud) {
        gu = 4;
        ud = nt >= 16 ? 12 : 6;
        if (nt < gu + ud) gu = ud = 0;
    }
    int p1 = parts * gu, p2 = p1 + ud * (parts + 20),
        p3 = p2 + (nt - gu - ud) * width, p4 = p3 + gu * (width - parts);
    int limit = nt * width;
    for (;;) {
        if (!threadIdx.x) *ticket = ppu_gpu_add_rlx_i32(cursor, 1);
        __syncthreads();
        // The first tickets now own the initial gathers as well.
        int job = *ticket;
        if (job >= limit) break;
        int wave, stripe;
        if (job < p1) {
            wave = job / parts;
            stripe = job % parts;
        } else if (job < p2) {
            wave = gu + (job - p1) / (parts + 20);
            stripe = (job - p1) % (parts + 20);
        } else if (job < p3) {
            wave = gu + ud + (job - p2) / width;
            stripe = (job - p2) % width;
        } else if (job < p4) {
            wave = nt + (job - p3) / (width - parts);
            stripe = parts + (job - p3) % (width - parts);
        } else {
            wave = nt + gu + (job - p4) / 10;
            stripe = parts + 20 + (job - p4) % 10;
        }
        int tile =
            wave - (stripe >= parts ? gu : 0) - (stripe >= parts + 20 ? ud : 0);
        int e = queue[tile * 3], row = queue[tile * 3 + 1], v = queue[tile * 3 + 2];
        int* flag = ready + tile * 3;
        if (G && stripe < parts) {
            pull_rows<W>(peers, off, rank, e, row, v, stripe, parts, prefix, bases,
                         tags, a, sa, m);
            handoff(flag);
        } else if (stripe < parts + 20) {
            if (G) await_count(flag, parts);
            int b = stripe - parts;
            ts_mx_pipe<4, 5120, 2560>(sm, a, w1, sa, s1, m, e, b * 256, row,
                                      mid + row * 1280 + b * 64,
                                      ms + b * 2 * m + row, v, 0, 0, 0, 0, 0);
            if (D) handoff(flag + 1);
        } else if (D) {
            await_count(flag + 1, 20);
            int b = stripe - parts - 20;
            dn_pipe<4, 2560, 2560>(sm, mid, w2, ms, s2, m, e, b * 256, row, peers,
                                   tags + row, v, rank, off + OUT_OFF * 4 + b * 512,
                                   0, 0, 0, 0, 0);
        }
    }
}
"""


@lru_cache(maxsize=1)
def build_pipe():
    # Four gather CTAs, 20 FC1 stripes and ten FC2 stripes per tile.
    cut = 64
    grid, threads, words = 117, 128, 170
    max_rows, max_tiles = 85760, 1340
    _, top, _, xoff, out, _, stride, _ = d.window_layout()
    source = INTRINSICS + PROJECTIONS + PIPE
    for k, v in [
        ("CUT_ROWS", cut),
        ("STRIDE", 16384 + cut * 64),
        ("A_BYTES", cut * 64),
        ("ROUTE_OFF", top),
        ("X_OFF", xoff),
        ("OUT_OFF", out),
    ]:
        source = source.replace(k, str(v))
    project = "wavefront<4,1,1>"
    counter = d.C_N_BIG

    @tilelang.jit(
        target={"kind": "ppu", "arch": "ppu_15"},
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
            a: T.Tensor((max_rows, 1280), T.uint8),
            sa: T.Tensor((40, max_rows), T.uint16),
            w1: T.Tensor((204800, 1280), T.int8),
            s1: T.Tensor((1600, 5120), T.uint16),
            mid: T.Tensor((max_rows, 1280), T.uint8),
            ms: T.Tensor((40, max_rows), T.uint16),
            w2: T.Tensor((102400, 1280), T.int8),
            s2: T.Tensor((1600, 2560), T.uint16),
            tags: T.Tensor((max_rows,), T.uint64),
            queue: T.Tensor((max_tiles, 3), T.int32),
            ready: T.Tensor((max_tiles, 3), T.int32),
            bases: T.Tensor((41,), T.int32),
            prefix: T.Tensor((40, 16), T.int32),
            peers: T.Tensor((16,), T.int64),
            state: T.Tensor((d.ST_TOTAL,), T.int32),
            rank: T.int32,
            parts: T.int32,
            gu: T.int32,
            ud: T.int32,
        ):
            with T.Kernel(grid, threads=threads) as _bx:
                T.import_source(source)
                ep = state[1]
                slot = ep & 1
                base = T.if_then_else(slot == 0, d.ST_SLOT0, d.ST_SLOT1)
                nt = state[base + counter]
                sm = T.alloc_shared((words, 128), T.uint32)
                ticket = T.alloc_shared((1,), T.int32)
                T.call_extern(
                    "void",
                    project,
                    T.access_ptr(sm[0, 0], "rw"),
                    T.access_ptr(ticket[0], "rw"),
                    T.access_ptr(state[base + d.C_PROJECT_ROW], "rw"),
                    T.access_ptr(ready[0, 0], "rw"),
                    T.access_ptr(queue[0, 0], "r"),
                    T.access_ptr(bases[0], "r"),
                    T.access_ptr(prefix[0, 0], "r"),
                    T.access_ptr(peers[0], "r"),
                    rank,
                    nt,
                    T.cast(d.SYM_HEADER + slot * stride, "uint64") * T.uint64(4),
                    max_rows,
                    parts,
                    gu,
                    ud,
                    T.access_ptr(tags[0], "rw"),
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
                if sm[0, 0] == grid - 1:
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
