# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""EP32 persistent block wavefront. A block is one expert's padded M tile."""

from functools import lru_cache
from pathlib import Path

import tilelang

try:
    from tilelang.ppu import language as T
except ImportError:
    import tilelang.language as T

from . import ep32_dispatch as d
from ..ep16.qwen45.device import INTRINSICS
from .ep32_device import FC1_WEIGHT_ROWS_PER_TILE, GATE_EP32, INPUT_EP32, PROJECTIONS_EP32

PIPE_EP32 = r"""
template <int W>
static __device__ __forceinline__ void pull_rows(
    const int64_t* peers, uint64_t off, int rank, int expert, int row, int valid,
    int part, int parts, const int* prefix, const int* bases, uint64_t* tags,
    unsigned char* a, uint16_t* sa, int m) {
    int lane = threadIdx.x & 31;
    int j0 = row - bases[expert];
    int sum = prefix[expert * EP_SIZE + (lane & (EP_SIZE - 1))];
    uint64_t me = ppu_load_peer_addr(peers, rank) + off;
    int first = part * W + threadIdx.x / 32;
    int step = parts * W;
    int my_j = first + lane * step;
    int n = j0 + my_j;
    int k = 0;
// Lanes 0..3 look up one metadata record each, then broadcast to the warp.
#pragma unroll
    for (int r = 0; r < TILE_COPY_ROWS; r++) {
        int kk = __popc(__ballot_sync(0xffffffffu, j0 + first + r * step >= sum) &
                        SOURCE_MASK);
        if (lane == r) k = kk;
    }
    int prev = __shfl_sync(0xffffffffu, sum, (k + EP_SIZE - 1) & (EP_SIZE - 1));
    int src = (k + rank) & (EP_SIZE - 1);
    int ix = (expert * EP_SIZE + src) * 512 + n - (k ? prev : 0);
    int tk = 0;
    uint64_t peer = 0;
    if (my_j < valid) {
        tk = ppu_ldbl_u32(me + (ROUTE_OFF + ix) * 4);
        peer = ppu_load_peer_addr(peers, src);
        tags[row + my_j] =
            peer + uint64_t((tk >> 4) * 10 + (tk & 15)) * 5248 + (src == rank);
    }
#pragma unroll 2
    for (int j = first, r = 0; j < valid; j += step, r++) {
        int token = __shfl_sync(0xffffffffu, tk, r) >> 4;
        int who = __shfl_sync(0xffffffffu, src, r);
        uint64_t base = uint64_t(__shfl_sync(0xffffffffu, unsigned(peer >> 32), r))
                        << 32;
        base |= __shfl_sync(0xffffffffu, unsigned(peer), r);
        ts_pull_input(base + off + X_OFF * 4 + token * 2560, who == rank,
                      a + (row + j) * 1280,
                      sa + (EP_SIZE == 32 ? ts_scale_index(row + j, 0) : row + j),
                      EP_SIZE == 32 ? 16 : m);
    }
}
static __device__ __forceinline__ void handoff(int* p) {
    // Drain the vector writes before the CTA barrier. The leader's device
    // scope acq_rel RMW then publishes writes from the whole block.
    __ppu_wait_vstcnt(0);
    __syncthreads();
    if (threadIdx.x==96) ppu_gpu_add_acqrel_i32(p, 1);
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
    uint64_t off, int m, int origins, int gu, int ud, uint64_t* tags,
    unsigned char* a, uint16_t* sa, const void* w1, const void* s1,
    unsigned char* mid, uint16_t* ms, const void* w2, const void* s2) {
    int parts = GATHER_PARTS;
    if (!nt) return;
    if (!G) {
        parts = 0;
        gu = 0;
    }
    if (!D) ud = 0;
    int width = parts + 20 + (D ? 10 : 0);
    // A short rank must not discard the entire overlap window.
    if (EP_SIZE == 32 && nt < gu + ud) {
        gu = min(gu, nt / 2);
        ud = min(ud, nt - gu);
    } else if (nt < gu + ud) gu = ud = 0;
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
        // All FC1 producers (including the paired neighbor) must have
        // earlier tickets. Rotate only consumer indices, never ready flags.
        if (stripe>=parts+20 && ud>5) {
            tile+=4;
            if (tile>=nt) tile-=nt;
        }
        int e = queue[tile * 3], row = queue[tile * 3 + 1], v = queue[tile * 3 + 2];
        int* flag = ready + tile * 3;
        int mark = v >> 7;
        v &= 127;
        // When a lead collapses, fall back to separate tiles. Positive leads
        // issue both producers before a consumer can reserve its ticket.
        bool merged = mark && gu > 0 && ud > 0;
        int other = tile + (mark == 1 ? 1 : -1);
        // Both adjacent tiles publish to the first tile. Preserve acq_rel
        // handoff for every contribution and acquire the full pair once.
        int *joint = flag - ((merged && mark == 2) ? 3 : 0);
        if (G && stripe < parts) {
            pull_rows<W>(peers, off, rank, e, row, v, stripe, parts, prefix, bases,
                         tags, a, sa, m);
            handoff(joint);
#ifdef PACK_UP
        } else {
          const bool up = stripe < parts + 20;
          const int first = merged && mark == 2 ? other : tile;
          const int start = queue[first * 3 + 1];
          const int rows = merged ? v + (queue[other * 3 + 2] & 127) : v;
          const int block = up ? stripe - parts : stripe - parts - 20;
          const int col =
              merged ? ((mark - 1) * (up ? 20 : 10) + block) * 128 : block * 256;
          if (up) {
            await_count(joint, merged ? 2 * parts : parts);
            dynflex::run_tile<5120, PACK_UP>(static_cast<char*>(sm), a, w1, sa, s1, m, e, col,
                                   start, rows, origins & 255, mid, ms, nullptr, 0);
            handoff(joint + 1);
          } else {
            await_count(joint + 1, merged ? 40 : 20);
            dynflex::run_tile<2560, true>(static_cast<char*>(sm), mid, w2, ms, s2, m, e, col,
                                 start, rows, origins >> 8, nullptr, nullptr, tags,
                                 off + OUT_OFF * 4);
          }
#else
        } else if (stripe < parts + 20) {
            if (G) await_count(joint, merged ? 2*parts : parts);
            int b = stripe - parts;

            if (merged) {
                int row0 = mark == 2 ? queue[other * 3 + 1] : row;
                int rows = v + (queue[other * 3 + 2] & 127);
                int cc = (mark - 1) * 20 + b;
                if(rows<=96) {
                wide_up<4, 5120, 2560, 48>(
                    sm, a, w1, sa, s1, m, e, cc * 128, row0,
                    mid + row0 * 1280 + cc * 32, ms + cc * 32,
                    rows, 0, 0, 0, 0, 0);
                } else {
                wide_up_128<3, 5120, 2560, 64>(
                    sm, a, w1, sa, s1, m, e, cc * 128, row0,
                    mid + row0 * 1280 + cc * 32, ms + cc * 32,
                    rows, 0, 0, 0, 0, 0);
                }
            } else ts_mx_pipe<3, 5120, 2560>(sm, a, w1, sa, s1, m, e, b * 256, row,
                                      mid + row * 1280 + b * 64,
                                      ms + (EP_SIZE == 32 ? b * 64 : b * 2 * m + row),
                                      v, 0, 0, 0, 0, 0);
            if (D) handoff(joint + 1);
        } else if (D) {
            await_count(joint + 1, merged ? 40 : 20);
            int b = stripe - parts - 20;
            if (merged) {
                int first=mark==1?tile:other, row0=queue[first*3+1];
                int nrow=v+(queue[other*3+2]&127);
                int cc=(mark-1)*10+b;
                void* dest=reinterpret_cast<void*>(off + OUT_OFF*4 + cc*256);
                if(nrow<=96) wide_up<4,2560,2560,48>(
                    sm,mid,w2,ms,s2,m,e,cc*128,row0,tags+row0,dest,nrow,0,0,0,0,0);
                else wide_up_128<3,2560,2560,64>(
                    sm,mid,w2,ms,s2,m,e,cc*128,row0,tags+row0,dest,nrow,0,0,0,0,0);
            } else
                dn_pipe<3, 2560, 2560>(sm, mid, w2, ms, s2, m, e, b * 256, row, peers,
                                   tags + row, v, rank, off + OUT_OFF * 4 + b * 512,
                                   0, 0, 0, 0, 0);
#endif
        }
    }
}
"""


@lru_cache(maxsize=3)
def build_pipe(packed_up=None):
    """None uses full scales. False packs FC2 only. True packs both projections."""
    R, gather_parts = 32, 4
    # 20 FC1 stripes and ten FC2 stripes per tile.
    cut = 64
    grid, threads, words = 153, 128, 510
    local = 24
    max_tiles = 2584
    max_rows = max_tiles * 64
    _, top, _, xoff, out, _, stride, _ = d.window_layout(R)
    if packed_up is None:
        source = INTRINSICS + PROJECTIONS_EP32 + PAIRED_FC1 + PIPE_EP32
    else:
        projection = Path(__file__).with_name("ep32_dynflex.cuh").read_text()
        source = INTRINSICS + INPUT_EP32 + GATE_EP32 + projection + f"\n#define PACK_UP {int(packed_up)}\n" + PIPE_EP32
    up_planes = 20 if packed_up else 40
    down_planes = 40 if packed_up is None else 20
    for k, v in [
        ("EP_SIZE", R),
        ("FC1_WEIGHT_TILE_ROWS", FC1_WEIGHT_ROWS_PER_TILE),
        ("GATHER_PARTS", gather_parts),
        ("TILE_COPY_ROWS", 16 // gather_parts),
        ("SOURCE_MASK", "0xffffffffu"),
        ("CUT_ROWS", cut),
        ("STRIDE", 16384 + cut * 64),
        ("A_BYTES", cut * 64),
        ("ROUTE_OFF", top),
        ("X_OFF", xoff),
        ("OUT_OFF", out),
    ]:
        source = source.replace(k, str(v))
    split = 4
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
            w1: T.Tensor((local * 5120, 1280), T.int8),
            s1: T.Tensor((local * up_planes, 5120), T.uint16),
            mid: T.Tensor((max_rows, 1280), T.uint8),
            ms: T.Tensor((40, max_rows), T.uint16),
            w2: T.Tensor((local * 2560, 1280), T.int8),
            s2: T.Tensor((local * down_planes, 2560), T.uint16),
            tags: T.Tensor((max_rows,), T.uint64),
            queue: T.Tensor((max_tiles, 3), T.int32),
            ready: T.Tensor((max_tiles, 3), T.int32),
            bases: T.Tensor((local + 1,), T.int32),
            prefix: T.Tensor((local, R), T.int32),
            peers: T.Tensor((R,), T.int64),
            state: T.Tensor((d.ST_TOTAL,), T.int32),
            rank: T.int32,
            origins: T.int32,
            gu: T.int32,
            ud: T.int32,
        ):
            with T.Kernel(grid, threads=threads) as _bx:
                T.import_source(source)
                ep = state[1]
                slot = ep & 1
                base = T.if_then_else(slot == 0, d.ST_SLOT0, d.ST_SLOT1)
                nt = state[base + counter]
                sm = T.alloc_shared((words, 32), T.uint32)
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
                    T.cast((2 * R * d.FLAG_STRIDE_U32) + slot * stride, "uint64") * T.uint64(4),
                    max_rows,
                    origins,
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
                    if (tx % 32) < R // split and tx < 32 * split:
                        dest_rank = (tx // 32) * (R // split) + tx % 32
                        dst = T.call_extern(
                            "uint64",
                            "ppu_load_peer_addr",
                            T.access_ptr(peers[0], "r"),
                            dest_rank,
                        )
                        flag = T.cast(
                            ((R * d.FLAG_STRIDE_U32) + rank * d.FLAG_STRIDE_U32) * 4,
                            "uint64",
                        )
                        T.call_extern("void", "ppu_stbl_u32", dst + flag, T.cast(ep, "uint32"))
                        # Result stores and the system fence precede C_FC2_DONE.
                        # Only the epoch announcement overlaps inbound polling.
                        # The next dispatch handshake precedes any reuse.
                    if tx < R:
                        r_addr = my_peer + T.cast(
                            ((R * d.FLAG_STRIDE_U32) + tx * d.FLAG_STRIDE_U32) * 4,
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


# The 96-by-128 projection shares one B panel across two adjacent 48-row
# warp groups. Gather continues using the standard 64-row tiles.
PAIRED_FC1 = r"""
template <int M, int N, int K, int Threads>
static __device__ __forceinline__ void wide_load(void* aa, void* bb, void* asf,
                                                     void* bsf, const void* a,
                                                     const void* w, const void* sa,
                                                     const void* sw, int m, int e,
                                                     int col, int row, int p,
                                                     int height = M) {
    constexpr int nw = 1;
    int tx = threadIdx.x;
    int warp = __ppu_read_firstlane(tx / 32);
    if (warp == 0)
        tl::aiu_load(static_cast<char*>(aa) + warp * (M / nw) * 64, a, K / 2, m, 64,
                     height / nw, K / 2, p * 64, row + warp * (M / nw), 1);
    if (warp == 1 || (warp == 2 && (N==5120 ? 1 : 1))) {
        constexpr int cols=N==5120 ? 64 : 64;
        int localcol=(warp-1)*cols;
        auto dst=static_cast<char*>(bb)+localcol*64;
        if constexpr(N==5120) load_fc1_weight<N,cols>(dst,w,e,col+localcol,p);
        else {
            int pitch=p<3?192:1088;
            tl::aiu_load(dst, static_cast<const char*>(w)+
                (long long)e*N*1280+(p<3?0:N*192),pitch,N,64,cols,pitch,
                (p<3?p:p-3)*64,col+localcol,1);
        }
    }
    if (tx < 96 / 4) {
        tl::cp_async_gs<16>(
            static_cast<uint16_t*>(asf) + tx % (96 / 16) * 8 + tx / (96 / 16) * 64,
            static_cast<const uint16_t*>(sa) +
                (EP_SIZE == 32 && N == 5120
                    ? ts_scale_index(row + tx % (96 / 8) * 8,
                                     p * 2 + tx / (96 / 8))
                    : ts_mid_index(row + tx % (96 / 8)*8,p*2 + tx/(96/8))));
    }
    // Two K64 scale planes per K128 weight panel. One warp transfers
    // each plane as 32 contiguous 16-byte copies. The existing wait and
    // block barrier cover these copies and the AIU operand loads.
    int si = threadIdx.x - 32;
    if (unsigned(si) < 32u) {
        tl::cp_async_gs<16>((uint16_t*)bsf + si * 8,
                            (const uint16_t*)sw +
                                (e * (K / 64) + p * 2 + (si >> 4)) * N + col +
                                (si & 15) * 8);
    }
    tl::cp_async_commit();
}

template <int Rows>
struct WideK64 {
    unsigned a[4][4], b[4][4], sa, sb;
    __device__ __forceinline__ void prefetch(char* base, int slot, int k) {
        int tid = threadIdx.x;
        int wm = __ppu_read_firstlane(tid>>6), wn = __ppu_read_firstlane((tid>>5)&1);
        char* s = base + slot * 14336;
        tl::tix_ldmatrix_x1_trans(
            base + (4*14336) + slot * 1024 + k * 256 + wm * 128 + (tid & 7) * 16, &sa);
        tl::tix_ldmatrix_x1_trans(
            base + (4*14336) + slot * 1024 + 512 + k * 256 + wn * 128 + (tid & 7) * 16,
            &sb);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < Rows / 16)
                tl::tix_ldmatrix_swzl_x4(s + wm * (96 * 32) + i * 1024 + k * 32,
                                         a[i], 1, false);
            tl::tix_ldmatrix_swzl_x4(s + (96*64) + wn * 4096 + i * 1024 + k * 32,
                                     b[i], 1, true);
        }
    }

    // Keep only one K64 fragment. Replace an operand as soon as its
    // entire fan-out into the current accumulators has been issued.
    template <bool More>
    __device__ __forceinline__ void advance(float* c, char* base, int slot, int k) {
        int tid = threadIdx.x;
        int wm = __ppu_read_firstlane(tid>>6), wn = __ppu_read_firstlane((tid>>5)&1);
        char* s = base + slot * 14336;
        unsigned sa2, sb2;
        if (More) {
            tl::tix_ldmatrix_x1_trans(
                base + (4*14336) + slot * 1024 + k * 256 + wm * 128 + (tid & 7) * 16,
                &sa2);
            tl::tix_ldmatrix_x1_trans(base + (4*14336) + slot * 1024 + 512 + k * 256 +
                                          wn * 128 + (tid & 7) * 16,
                                      &sb2);
        }
        {
#pragma unroll
            for (int j=0;j<4;++j) {
#pragma unroll
                for (int r=0;r<Rows/16;++r) {
                    int i=(j&1) ? Rows/16-1-r : r;
                    tl::mma_sync_scaled<
                        tl::DataType::kFloat4_e2m1fn, tl::DataType::kFloat4_e2m1fn,
                        tl::DataType::kFloat32, 16, 16, 64, false, true>(
                        c + i * 32 + j * 8, a[i], b[j], sa, sb, i, j);

                    if (More && j==3)
                        tl::tix_ldmatrix_swzl_x4(
                            s + wm * (96 * 32) + i * 1024 + k * 32,
                                             a[i], 1, false);
                }
                if (More) tl::tix_ldmatrix_swzl_x4(
                            s + (96*64) + wn * 4096 + j * 1024 + k * 32,
                            b[j], 1, true);
            }
        }
        if (More) {
            sa = sa2;
            sb = sb2;
        }
    }
};

template <int Stages, int N, int K, int Rows>
static __device__ __forceinline__ void wide_up(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, void* dst, void* sc, int valid, int iteration,
    int more, int en, int rn, int cn) {
    static_assert(Stages >= 2 && Stages <= 4 && (N==5120 || N==2560) && K==2560);
    char* sm = static_cast<char*>(workspace);
    auto issue = [&](int p, int sl) {
        char* s = sm + sl * 14336;
        wide_load<Rows, N, K, 128>(
            s, s + (96*64), sm + (4*14336) + sl * 1024,
            sm + (4*14336) + sl * 1024 + 512, a, w, sa, sw, m, e, col, row, p,
            __ppu_read_firstlane(valid));
    };
    auto future = [&](int p) {
        char* s = sm + (p % Stages) * 14336;
        wide_load<96, N, K, 128>(
            s, s + (96*64), sm + (4*14336) + (p % Stages) * 1024,
            sm + (4*14336) + (p % Stages) * 1024 + 512, a, w, sa, sw, m, en, cn, rn, p);
    };
    constexpr int Steps = K / 128;
    // Fill every slot, then advance a half-panel at a time. Read
    // both K64 halves before releasing the slot to the next producer.
    // Both Qwen4.5 projections use 20 K128 panels per expert.
    // FC1 can use all four slots for input staging.
    constexpr int Ahead = (K == 2304 ? 2 : 4);
    if (!iteration) {
#pragma unroll
        for (int p = 0; p < Stages; ++p) issue(p,p);
    } else {
#pragma unroll
        for (int p = Ahead; p < Stages; ++p) issue(p,p);
    }
    float c[Rows * 2] = {};
    WideK64<Rows> fragment;
    ts_stage_wait<Stages - 1>();
    uint64_t cached=0;
    if constexpr(N==2560){
        int my=(threadIdx.x>>5)+4*(threadIdx.x&31);
        cached=static_cast<const uint64_t*>(dst)[my<valid?my:0]
            +reinterpret_cast<uint64_t>(sc);
    }
    fragment.prefetch(sm, 0, 0);
    unsigned ring=Stages==3?0x24924924u:0xe4e4e4e4u;
#pragma unroll 1
    for (int p = 0; p < Steps - 4; ++p) {
        int slot=ring&3; ring>>=2;int nxt=p==15?16%Stages:ring&3;
        fragment.template advance<true>(c, sm, slot, 1);
        ts_stage_wait<Stages - 2>();
        if (p + Stages < Steps)
            issue(p + Stages, slot);
        else if (more && p >= Steps - Ahead)
            future(p - Steps + Ahead);
        else
            tl::cp_async_commit();
        if (p + 1 < Steps)
            fragment.template advance<true>(c, sm, nxt, 0);
        else
            fragment.template advance<false>(c, sm, 0, 0);

    }
#pragma unroll
    for (int p = Steps - 4; p < Steps; ++p) {
        fragment.template advance<true>(c, sm, p % Stages, 1);
        ts_stage_wait<Stages - 2>();
        if (p + Stages < Steps)
            issue(p + Stages, p % Stages);
        else if (more && p >= Steps - Ahead)
            future(p - Steps + Ahead);
        else
            tl::cp_async_commit();
        if (p + 1 < Steps)
            fragment.template advance<true>(c, sm, (p + 1) % Stages, 0);
        else
            fragment.template advance<false>(c, sm, 0, 0);
    }
    if (!more) tl::cp_async_wait<0>();

    const int tx = threadIdx.x;
    const int wm = tx >> 6, wn = (tx>>5)&1;
    if constexpr(N==2560){
        // One warp sends two 32-word planes per row. The 68-word
        // stride keeps 16-byte packs aligned and staggers shared banks.
        int warp=tx>>5, lane=tx&31;
        int outrow=warp;
        auto* hits=static_cast<const uint64_t*>(dst);
        __syncthreads();
        unsigned *ret=reinterpret_cast<unsigned*>(sm);
#pragma unroll
        for(int i=0;i<Rows/8;i++){
            int r=wm*Rows+i*8+(tx&31)/4;
#pragma unroll
            for(int j=0;j<8;j++){
                int ix=(i/2)*32+(i%2)*2+4*j;
                ret[68*r+wn*32+j*4+(tx&3)]=ppu_pack_bf16x2(c[ix],c[ix+1]);
            }
        }
        __syncthreads();
#pragma unroll 2
        for(int j=outrow;j<valid;j+=4){
            uint64_t tag=__shfl_sync(0xffffffffu,unsigned(cached),j/4);
            tag|=uint64_t(__shfl_sync(0xffffffffu,unsigned(cached>>32),j/4))<<32;
            uint2 val=make_uint2(ret[68*j+lane],ret[68*j+32+lane]);
            uint2* target=reinterpret_cast<uint2*>(tag & ~1ull)+lane;
            if(tag&1) __ppu_global_store_bulk_b32x2(target,val);
            else __ppu_remote_store_bulk_ncp_b32x2(target,val);
        }
    } else {
#pragma unroll
    for (int i = 0; i < Rows / 8; ++i) {
        int r = wm * (96 / 2) + i * 8 + (tx & 31) / 4;
        unsigned scale;
        unsigned packed = ts_gate_block(c + (i / 2) * 32 + (i % 2) * 2, scale);
        if (r < valid) {
            static_cast<unsigned*>(dst)[r * (N / 16) + wn * 4 + (tx & 3)] = packed;
            if (!(tx & 3))
                static_cast<unsigned char*>(
                    sc)[EP_SIZE == 32
                           ? 2 * ts_mid_index(row + r, wn >> 1) + (wn & 1)
                           : (wn >> 1) * 2 * m + 2 * r + (wn & 1)] = scale;
        }
    }
    }
}
"""

PAIRED_FC1 += r"""
template <int M, int N, int K, int Threads>
static __device__ __forceinline__ void wide_load_128(void* aa, void* bb, void* asf,
                                                     void* bsf, const void* a,
                                                     const void* w, const void* sa,
                                                     const void* sw, int m, int e,
                                                     int col, int row, int p,
                                                     int height = M) {
    constexpr int nw = 1;
    int tx = threadIdx.x;
    int warp = __ppu_read_firstlane(tx / 32);
    if (warp == 0)
        tl::aiu_load(static_cast<char*>(aa) + warp * (M / nw) * 64, a, K / 2, m, 64,
                     height / nw, K / 2, p * 64, row + warp * (M / nw), 1);
    if (warp == 1 || (warp == 2 && (N==5120 ? 1 : 1))) {
        constexpr int cols=N==5120 ? 64 : 64;
        int localcol=(warp-1)*cols;
        auto dst=static_cast<char*>(bb)+localcol*64;
        if constexpr(N==5120) load_fc1_weight<N,cols>(dst,w,e,col+localcol,p);
        else {
            int pitch=p<3?192:1088;
            tl::aiu_load(dst, static_cast<const char*>(w)+
                (long long)e*N*1280+(p<3?0:N*192),pitch,N,64,cols,pitch,
                (p<3?p:p-3)*64,col+localcol,1);
        }
    }
    if (tx < 128 / 4) {
        tl::cp_async_gs<16>(
            static_cast<uint16_t*>(asf) + tx % (128 / 16) * 8 + tx / (128 / 16) * 64,
            static_cast<const uint16_t*>(sa) +
                (EP_SIZE == 32 && N == 5120
                    ? ts_scale_index(row + tx % (128 / 8) * 8,
                                     p * 2 + tx / (128 / 8))
                    : ts_mid_index(row + tx % (128 / 8)*8,p*2 + tx/(128/8))));
    }
    // Two K64 scale planes per K128 weight panel. One warp transfers
    // each plane as 32 contiguous 16-byte copies. The existing wait and
    // block barrier cover these copies and the AIU operand loads.
    int si = threadIdx.x - 32;
    if (unsigned(si) < 32u) {
        tl::cp_async_gs<16>((uint16_t*)bsf + si * 8,
                            (const uint16_t*)sw +
                                (e * (K / 64) + p * 2 + (si >> 4)) * N + col +
                                (si & 15) * 8);
    }
    tl::cp_async_commit();
}

template <int Rows>
struct WideK64_128 {
    unsigned a[4][4], b[4][4], sa, sb;
    __device__ __forceinline__ void prefetch(char* base, int slot, int k) {
        int tid = threadIdx.x;
        int wm = __ppu_read_firstlane(tid>>6), wn = __ppu_read_firstlane((tid>>5)&1);
        char* s = base + slot * 16384;
        tl::tix_ldmatrix_x1_trans(
            base + (3*16384) + slot * 1024 + k * 256 + wm * 128 + (tid & 7) * 16, &sa);
        tl::tix_ldmatrix_x1_trans(
            base + (3*16384) + slot * 1024 + 512 + k * 256 + wn * 128 + (tid & 7) * 16,
            &sb);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < Rows / 16)
                tl::tix_ldmatrix_swzl_x4(s + wm * (128 * 32) + i * 1024 + k * 32,
                                         a[i], 1, false);
            tl::tix_ldmatrix_swzl_x4(s + (128*64) + wn * 4096 + i * 1024 + k * 32,
                                     b[i], 1, true);
        }
    }

    // Keep only one K64 fragment. Replace an operand as soon as its
    // entire fan-out into the current accumulators has been issued.
    template <bool More>
    __device__ __forceinline__ void advance(float* c, char* base, int slot, int k) {
        int tid = threadIdx.x;
        int wm = __ppu_read_firstlane(tid>>6), wn = __ppu_read_firstlane((tid>>5)&1);
        char* s = base + slot * 16384;
        unsigned sa2, sb2;
        if (More) {
            tl::tix_ldmatrix_x1_trans(
                base + (3*16384) + slot * 1024 + k * 256 + wm * 128 + (tid & 7) * 16,
                &sa2);
            tl::tix_ldmatrix_x1_trans(base + (3*16384) + slot * 1024 + 512 + k * 256 +
                                          wn * 128 + (tid & 7) * 16,
                                      &sb2);
        }
        {
#pragma unroll
            for (int j=0;j<4;++j) {
#pragma unroll
                for (int r=0;r<Rows/16;++r) {
                    int i=(j&1) ? Rows/16-1-r : r;
                    tl::mma_sync_scaled<
                        tl::DataType::kFloat4_e2m1fn, tl::DataType::kFloat4_e2m1fn,
                        tl::DataType::kFloat32, 16, 16, 64, false, true>(
                        c + i * 32 + j * 8, a[i], b[j], sa, sb, i, j);

                    if (More && j==3)
                        tl::tix_ldmatrix_swzl_x4(
                            s + wm * (128 * 32) + i * 1024 + k * 32,
                                             a[i], 1, false);
                }
                if (More) tl::tix_ldmatrix_swzl_x4(
                            s + (128*64) + wn * 4096 + j * 1024 + k * 32,
                            b[j], 1, true);
            }
        }
        if (More) {
            sa = sa2;
            sb = sb2;
        }
    }
};

template <int Stages, int N, int K, int Rows>
static __device__ __forceinline__ void wide_up_128(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, void* dst, void* sc, int valid, int iteration,
    int more, int en, int rn, int cn) {
    static_assert(Stages >= 2 && Stages <= 4 && (N==5120 || N==2560) && K==2560);
    char* sm = static_cast<char*>(workspace);
    auto issue = [&](int p, int sl) {
        char* s = sm + sl * 16384;
        wide_load_128<Rows, N, K, 128>(
            s, s + (128*64), sm + (3*16384) + sl * 1024,
            sm + (3*16384) + sl * 1024 + 512, a, w, sa, sw, m, e, col, row, p,
            __ppu_read_firstlane(valid));
    };
    auto future = [&](int p) {
        char* s = sm + (p % Stages) * 16384;
        wide_load_128<128, N, K, 128>(
            s, s + (128*64), sm + (3*16384) + (p % Stages) * 1024,
            sm + (3*16384) + (p % Stages) * 1024 + 512, a, w, sa, sw, m, en, cn, rn, p);
    };
    constexpr int Steps = K / 128;
    // Fill every slot, then advance a half-panel at a time. Read
    // both K64 halves before releasing the slot to the next producer.
    // Both Qwen4.5 projections use 20 K128 panels per expert.
    // FC1 can use all four slots for input staging.
    constexpr int Ahead = (K == 2304 ? 2 : 4);
    if (!iteration) {
#pragma unroll
        for (int p = 0; p < Stages; ++p) issue(p,p);
    } else {
#pragma unroll
        for (int p = Ahead; p < Stages; ++p) issue(p,p);
    }
    float c[Rows * 2] = {};
    WideK64_128<Rows> fragment;
    ts_stage_wait<Stages - 1>();
    uint64_t cached=0;
    if constexpr(N==2560){
        int my=(threadIdx.x>>5)+4*(threadIdx.x&31);
        cached=static_cast<const uint64_t*>(dst)[my<valid?my:0]
            +reinterpret_cast<uint64_t>(sc);
    }
    fragment.prefetch(sm, 0, 0);
    unsigned ring=Stages==3?0x24924924u:0xe4e4e4e4u;
#pragma unroll 1
    for (int p = 0; p < Steps - 4; ++p) {
        int slot=ring&3; ring>>=2;int nxt=p==15?16%Stages:ring&3;
        fragment.template advance<true>(c, sm, slot, 1);
        ts_stage_wait<Stages - 2>();
        if (p + Stages < Steps)
            issue(p + Stages, slot);
        else if (more && p >= Steps - Ahead)
            future(p - Steps + Ahead);
        else
            tl::cp_async_commit();
        if (p + 1 < Steps)
            fragment.template advance<true>(c, sm, nxt, 0);
        else
            fragment.template advance<false>(c, sm, 0, 0);

    }
#pragma unroll
    for (int p = Steps - 4; p < Steps; ++p) {
        fragment.template advance<true>(c, sm, p % Stages, 1);
        ts_stage_wait<Stages - 2>();
        if (p + Stages < Steps)
            issue(p + Stages, p % Stages);
        else if (more && p >= Steps - Ahead)
            future(p - Steps + Ahead);
        else
            tl::cp_async_commit();
        if (p + 1 < Steps)
            fragment.template advance<true>(c, sm, (p + 1) % Stages, 0);
        else
            fragment.template advance<false>(c, sm, 0, 0);
    }
    if (!more) tl::cp_async_wait<0>();

    const int tx = threadIdx.x;
    const int wm = tx >> 6, wn = (tx>>5)&1;
    if constexpr(N==2560){
        // One warp sends two 32-word planes per row. The 68-word
        // stride keeps 16-byte packs aligned and staggers shared banks.
        int warp=tx>>5, lane=tx&31;
        int outrow=warp;
        auto* hits=static_cast<const uint64_t*>(dst);
        __syncthreads();
        unsigned *ret=reinterpret_cast<unsigned*>(sm);
#pragma unroll
        for(int i=0;i<Rows/8;i++){
            int r=wm*Rows+i*8+(tx&31)/4;
#pragma unroll
            for(int j=0;j<8;j++){
                int ix=(i/2)*32+(i%2)*2+4*j;
                ret[68*r+wn*32+j*4+(tx&3)]=ppu_pack_bf16x2(c[ix],c[ix+1]);
            }
        }
        __syncthreads();
#pragma unroll 2
        for(int j=outrow;j<valid;j+=4){
            uint64_t tag=__shfl_sync(0xffffffffu,unsigned(cached),j/4);
            tag|=uint64_t(__shfl_sync(0xffffffffu,unsigned(cached>>32),j/4))<<32;
            uint2 val=make_uint2(ret[68*j+lane],ret[68*j+32+lane]);
            uint2* target=reinterpret_cast<uint2*>(tag & ~1ull)+lane;
            if(tag&1) __ppu_global_store_bulk_b32x2(target,val);
            else __ppu_remote_store_bulk_ncp_b32x2(target,val);
        }
    } else {
#pragma unroll
    for (int i = 0; i < Rows / 8; ++i) {
        int r = wm * (128 / 2) + i * 8 + (tx & 31) / 4;
        unsigned scale;
        unsigned packed = ts_gate_block(c + (i / 2) * 32 + (i % 2) * 2, scale);
        if (r < valid) {
            static_cast<unsigned*>(dst)[r * (N / 16) + wn * 4 + (tx & 3)] = packed;
            if (!(tx & 3))
                static_cast<unsigned char*>(
                    sc)[EP_SIZE == 32
                           ? 2 * ts_mid_index(row + r, wn >> 1) + (wn & 1)
                           : (wn >> 1) * 2 * m + 2 * r + (wn & 1)] = scale;
        }
    }
    }
}
"""
