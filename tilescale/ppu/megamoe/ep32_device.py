# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tiled MXFP4 projections for the paired EP32 pipeline."""

FC1_WEIGHT_ROWS_PER_TILE = 1024


INPUT_EP32 = r"""
#include <hggc_bf16.h>

static __device__ __forceinline__ uint8_t ts_pair(float lo, float hi) {
    uint8_t bits;
    asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;\n"
                 : "=c"(bits)
                 : "f"(hi), "f"(lo));
    return bits;
}

static __device__ __forceinline__ uint64_t ts_uniform_addr(uint64_t p) {
    return (uint64_t(__ppu_read_firstlane(unsigned(p >> 32))) << 32) |
           __ppu_read_firstlane(unsigned(p));
}

// Three warp loads fetch a 1280-byte payload and its 80 scale bytes.
// The final load holds the last 256 payload bytes and 20 scale words.
// Each 40-plane UE8M0 buffer still contains 40*m uint16 values.
// Keep the eight consecutive rows used by each 16-byte copy aligned.
static __device__ __forceinline__ int ts_scale_index(int r, int k) {
    return (r & -16) * 40 + k * 16 + (r & 15);
}
static __device__ __forceinline__ int ts_mid_index(int r, int k) {
    return (r & -32) * 40 + k * 32 + (r & 31);
}
static __device__ __forceinline__ void ts_pull_input(uint64_t row, int local,
                                                     void* a, void* scales,
                                                     int stride) {
    int lane = threadIdx.x & 31;
    row = ts_uniform_addr(row);
    const int4* src = reinterpret_cast<const int4*>(row) + lane;
    int4* dst = reinterpret_cast<int4*>(ts_uniform_addr(uint64_t(a))) + lane;
    uint4 data[2];
    uint4 last;
    if (__ppu_read_firstlane(unsigned(local))) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
            data[i] = __ppu_global_ldcg_bulk_b32x4(src + 32 * i);
        last = __ppu_global_ldcg_bulk_b32x4(src + 64);
    } else {
#pragma unroll
        for (int i = 0; i < 2; ++i)
            data[i] = __ppu_remote_load_bulk_b32x4(src + 32 * i);
        last = __ppu_remote_load_bulk_b32x4(src + 64);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) __ppu_global_stbl_bulk_b32x4(dst + 32 * i, data[i]);
    reinterpret_cast<unsigned*>(dst - lane)[256 + lane] = last.x;
    reinterpret_cast<unsigned*>(dst - lane)[288 + lane] = last.y;
    auto sf = static_cast<uint16_t*>(scales);
    for (int k = lane; k < 20; k += 32) {
        uint32_t word = last.z;
        sf[(2 * k) * stride] = uint16_t(word);
        sf[(2 * k + 1) * stride] = uint16_t(word >> 16);
    }
}

"""

_PRELUDE = (
    INPUT_EP32
    + r"""
// The two adjacent accumulators belong to the same lane.
static __device__ __forceinline__ float ts_gate(const float* p) {
    float g = p[0], u = p[1];
    float gg = __ppu_sgmdf(.5f * g) * 2.f - 1.f;
    float uu = __ppu_sgmdf(.08f * u) * 2.f - 1.f;
    return (100.f * gg) * (__ppu_sgmdf(g) * uu);
}

// T.copy materializes row-major BF16. A 512B warp store consumes four
// 32-word planes, so lane l must supply words l, l+32, l+64 and l+96.
static __device__ __forceinline__ void ep16_store(uint64_t dst_lane0_bytes,
                                                  int is_local,
                                                  const void* smem_lane0) {
    int lane = threadIdx.x & 31;
    unsigned s_base =
        __ppu_read_firstlane((unsigned)__cvta_generic_to_shared(smem_lane0));
    unsigned s = s_base + (unsigned)(lane * 4);
    unsigned r0, r1, r2, r3;
    asm("ld.shared.u32 %0, [%1];" : "=r"(r0) : "r"(s));
    asm("ld.shared.u32 %0, [%1+128];" : "=r"(r1) : "r"(s));
    asm("ld.shared.u32 %0, [%1+256];" : "=r"(r2) : "r"(s));
    asm("ld.shared.u32 %0, [%1+384];" : "=r"(r3) : "r"(s));
    uint64_t u_base =
        ((uint64_t)__ppu_read_firstlane((unsigned)(dst_lane0_bytes >> 32)) << 32) |
        (uint64_t)__ppu_read_firstlane((unsigned)(dst_lane0_bytes & 0xFFFFFFFFULL));
    int u_loc = (int)__ppu_read_firstlane((unsigned)is_local);
    uint4 val = make_uint4(r0, r1, r2, r3);
    uint4* dst = reinterpret_cast<uint4*>(u_base) + lane;
    if (u_loc) {
        __ppu_global_store_bulk_b32x4(dst, val);
    } else {
        __ppu_remote_store_bulk_ncp_b32x4(dst, val);
    }
}

#include <tl_templates/ppu/copy.h>
// EP32 FC1 stores each K128 panel contiguously for one group of weight rows.
template <int N, int Columns>
static __device__ __forceinline__ void load_fc1_weight(
    void* dst, const void* weights, int expert, int col, int panel) {
    constexpr int rows = FC1_WEIGHT_TILE_ROWS;
    constexpr int k_bytes = 1280, panel_bytes = 64;
    const auto* src = static_cast<const char*>(weights) +
                      static_cast<long long>(expert) * N * k_bytes +
                      (col / rows) * rows * k_bytes + panel * rows * panel_bytes;
    tl::aiu_load(static_cast<char*>(dst), src, panel_bytes, rows, panel_bytes,
                 Columns, panel_bytes, 0, col % rows, 1);
}

// K128 MXFP4 panels carry 64 bytes per row and two packed K64 scales.
// Rows are padded to M. All scale copies are aligned to eight uint16s.
"""
)

GATE_EP32 = r"""
// A group of four lanes owns an MX block of 32 adjacent SiTU values.
// Each lane contributes eight interleaved pairs of gate/up accumulators.
static __device__ __forceinline__ unsigned ts_gate_block(const float* a,
                                                         unsigned& e) {
    float y[8];
    unsigned peak = 0x2edbe6ffu;
#if EP_SIZE == 32
    // Batch independent sigmoid instructions before using their results.
    float gate[8], up[8], sig[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        gate[j] = __ppu_sgmdf(.5f * a[4 * j]) * 2.f - 1.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        sig[j] = __ppu_sgmdf(a[4 * j]);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        up[j] = __ppu_sgmdf(.08f * a[4 * j + 1]) * 2.f - 1.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        y[j] = (100.f * gate[j]) * (sig[j] * up[j]);

    peak = max(peak, max(max(__float_as_uint(fabsf(y[0])),
                             __float_as_uint(fabsf(y[1]))),
                         max(__float_as_uint(fabsf(y[2])),
                             __float_as_uint(fabsf(y[3])))));
    peak = max(peak, max(max(__float_as_uint(fabsf(y[4])),
                             __float_as_uint(fabsf(y[5]))),
                         max(__float_as_uint(fabsf(y[6])),
                             __float_as_uint(fabsf(y[7])))));
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        y[i] = ts_gate(a + 4 * i);
        peak = max(peak, __float_as_uint(fabsf(y[i])));
    }
#endif
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 1, 4));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 2, 4));
    e = (peak - 0x01400000u + 0x007fffffu) >> 23;
    float inv = __uint_as_float((254u - e) << 23);
    unsigned v = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v |= unsigned(ts_pair(y[2 * i] * inv, y[2 * i + 1] * inv)) << (i * 8);
    return v;
}

"""

PROJECTIONS_EP32 = (
    _PRELUDE
    + r"""
template <int M, int N, int K, int Threads>
static __device__ __forceinline__ void ts_load_stage(void* aa, void* bb, void* asf,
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
    if (warp == 1 || warp == 2) {
        constexpr int cols=N==5120 ? 128 : 128;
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
    if (tx < M / 4) {
        tl::cp_async_gs<16>(
            static_cast<uint16_t*>(asf) + tx % (M / 8) * 8 + tx / (M / 8) * 64,
            static_cast<const uint16_t*>(sa) +
                (EP_SIZE == 32 && N == 2560
                    ? ts_mid_index(row + tx % (M / 8) * 8,
                                     p * 2 + tx / (M / 8))
                    :
                (EP_SIZE == 32 && N == 5120
                    ? ts_scale_index(row + tx % (M / 8) * 8,
                                     p * 2 + tx / (M / 8))
                    : (p * 2 + tx / (M / 8)) * m + row +
                tx % (M / 8) * 8)));
    }
    // Two K64 scale planes per K128 weight panel. One warp transfers
    // each plane as 32 contiguous 16-byte copies. The existing wait and
    // block barrier cover these copies and the AIU operand loads.
    int si = threadIdx.x - 0;
    if (unsigned(si) < 64u) {
        tl::cp_async_gs<16>((uint16_t*)bsf + si * 8,
                            (const uint16_t*)sw +
                                (e * (K / 64) + p * 2 + (si >> 5)) * N + col +
                                (si & 31) * 8);
    }
    tl::cp_async_commit();
}

template <int Pending>
static __device__ __forceinline__ void ts_stage_wait() {
    tl::cp_async_wait<Pending>();
    __syncthreads();
}

#include <tl_templates/ppu/instruction/mma.h>
#include <tl_templates/ppu/hggc_fp4.h>
#include <tl_templates/ppu/copy.h>
#include <tl_templates/ppu/ldsm.h>
"""
    + GATE_EP32
    + r"""
template <int Rows, bool RefillBOnLastRow = false>
struct TsK64 {
    unsigned a[4][4], b[4][4], sa, sb;
    __device__ __forceinline__ void prefetch(char* base, int slot, int k) {
        int tid = threadIdx.x;
        int wm = __ppu_read_firstlane(0), wn = __ppu_read_firstlane(tid >> 5);
        char* s = base + slot * STRIDE;
        tl::tix_ldmatrix_x1_trans(
            base + 61440 + slot * 1280 + k * 128 + wm * 128 + (tid & 7) * 16, &sa);
        tl::tix_ldmatrix_x1_trans(
            base + 61440 + slot * 1280 + 256 + k * 512 + wn * 128 + (tid & 7) * 16,
            &sb);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < Rows / 16)
                tl::tix_ldmatrix_swzl_x4(s + wm * 4096 + i * 1024 + k * 32, a[i], 1,
                                         false);
            tl::tix_ldmatrix_swzl_x4(s + A_BYTES + wn * 4096 + i * 1024 + k * 32,
                                     b[i], 1, true);
        }
    }

    // Keep only one K64 fragment. Replace an operand as soon as its
    // entire fan-out into the current accumulators has been issued.
    template <bool More>
    __device__ __forceinline__ void advance(float* c, char* base, int slot, int k) {
        int tid = threadIdx.x;
        int wm = __ppu_read_firstlane(0), wn = __ppu_read_firstlane(tid >> 5);
        char* s = base + slot * STRIDE;
        unsigned sa2, sb2;
        if (More) {
            tl::tix_ldmatrix_x1_trans(
                base + 61440 + slot * 1280 + k * 128 + wm * 128 + (tid & 7) * 16,
                &sa2);
            tl::tix_ldmatrix_x1_trans(base + 61440 + slot * 1280 + 256 + k * 512 +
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
                            s + wm * 4096 + i * 1024 + k * 32,
                                             a[i], 1, false);
                }
                if (More) tl::tix_ldmatrix_swzl_x4(
                            s + A_BYTES + wn * 4096 + j * 1024 + k * 32, b[j],
                            1, true);
            }
        }
        if (More) {
            sa = sa2;
            sb = sb2;
        }
    }
};

template <int Stages, int N, int K, int Rows>
static __device__ __forceinline__ void ts_low_inner(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, void* dst, void* sc, int valid, int iteration,
    int more, int en, int rn, int cn) {
    static_assert(Stages >= 2 && Stages <= 4 && N == 5120 && K == 2560);
    char* sm = static_cast<char*>(workspace);
    auto issue = [&](int p, int sl) {
        char* s = sm + sl * STRIDE;
        ts_load_stage<Rows, N, K, 128>(
            s, s + A_BYTES, sm + 61440 + sl * 1280,
            sm + 61440 + sl * 1280 + 256, a, w, sa, sw, m, e, col, row, p,
            __ppu_read_firstlane(valid));
    };
    auto future = [&](int p) {
        char* s = sm + (p % Stages) * STRIDE;
        ts_load_stage<CUT_ROWS, N, K, 128>(
            s, s + A_BYTES, sm + 61440 + (p % Stages) * 1280,
            sm + 61440 + (p % Stages) * 1280 + 256, a, w, sa, sw, m, en, cn, rn, p);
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
    TsK64<Rows, (EP_SIZE == 32)> fragment;
    ts_stage_wait<Stages - 1>();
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
    // EP32 FC1 quantizes registers only. handoff() drains stores and
    // synchronizes the CTA before it publishes or reuses shared memory.
#if EP_SIZE != 32
    __syncthreads();
#endif
    const int tx = threadIdx.x;
    const int wm = 0, wn = tx >> 5;
#pragma unroll
    for (int i = 0; i < Rows / 8; ++i) {
        int r = wm * 64 + i * 8 + (tx & 31) / 4;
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
template <int Stages, int N, int K>
static __device__ __forceinline__ void ts_mx_pipe(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, void* dst, void* sc, int valid, int iteration,
    int more, int en, int rn, int cn) {
    // Avoid a third 16-row fragment for short experts in the 48-row bin.
    if ((3 & 4) && valid <= 16) {
        ts_low_inner<Stages, N, K, 16>(workspace, a, w, sa, sw, m, e, col, row, dst,
                                       sc, valid, iteration, more, en, rn, cn);
    } else if ((3 & 1) && valid <= 32) {
        ts_low_inner<Stages, N, K, 32>(workspace, a, w, sa, sw, m, e, col, row, dst,
                                       sc, valid, iteration, more, en, rn, cn);
    } else if ((3 & 2) && valid <= 48) {
        ts_low_inner<Stages, N, K, 48>(workspace, a, w, sa, sw, m, e, col, row, dst,
                                       sc, valid, iteration, more, en, rn, cn);
    } else {
        ts_low_inner<Stages, N, K, CUT_ROWS>(workspace, a, w, sa, sw, m, e, col,
                                             row, dst, sc, valid, iteration, more,
                                             en, rn, cn);
    }
}
template <int Stages, int N, int K, int Rows>
static __device__ __forceinline__ void dn_inner(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, const void* peers, const uint64_t* hits,
    int valid, int rank, uint64_t offset, int iteration, int more, int en, int rn,
    int cn) {
    static_assert(Stages >= 2 && Stages <= 4 && N == 2560 && K == 2560);
    char* sm = static_cast<char*>(workspace);
    auto issue = [&](int p, int sl) {
        char* s = sm + sl * STRIDE;
        ts_load_stage<Rows, N, K, 128>(
            s, s + A_BYTES, sm + 61440 + sl * 1280,
            sm + 61440 + sl * 1280 + 256, a, w, sa, sw, m, e, col, row, p,
            __ppu_read_firstlane(valid));
    };
    auto future = [&](int p) {
        char* s = sm + (p % Stages) * STRIDE;
        ts_load_stage<CUT_ROWS, N, K, 128>(
            s, s + A_BYTES, sm + 61440 + (p % Stages) * 1280,
            sm + 61440 + (p % Stages) * 1280 + 256, a, w, sa, sw, m, en, cn, rn, p);
    };
    constexpr int Steps = K / 128;
    // Fill every slot, then advance a half-panel at a time. Read
    // both K64 halves before releasing the slot to the next producer.
    // Both Qwen4.5 projections use 20 K128 panels per expert.
    // Reserve the first one or two panels for the next job, then stage BF16.
    constexpr int Ahead = (CUT_ROWS == 48 ? 1 : 2);
    if (!iteration) {
#pragma unroll
        for (int p = 0; p < Stages; ++p) issue(p,p);
    } else {
#pragma unroll
        for (int p = Ahead; p < Stages; ++p) issue(p,p);
    }
    float c[Rows * 2] = {};
    TsK64<Rows> fragment;
    // Lane k caches the destination of this warp's k-th output row.
    // Only valid rows reach the writeback. Offset is even and preserves
    // the local/remote flag in bit 0. Never load a padded row's tag.
    const int lane_id = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int addr_row = warp_id + lane_id * 4;
    ts_stage_wait<Stages - 1>();
    // The activation loader has acquired the ready counter by this barrier.
    uint64_t tag0 = hits[addr_row < valid ? addr_row : 0] + offset;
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
    __syncthreads();
    const int tx = threadIdx.x;
    const int wm = 0, wn = tx >> 5;
    unsigned* ret =
        reinterpret_cast<unsigned*>(sm + STRIDE);
#pragma unroll
    for (int i = 0; i < Rows / 8; ++i) {
        int r = wm * 64 + i * 8 + (tx & 31) / 4;

#pragma unroll
        for (int j = 0; j < 8; j++) {
            int idx = (i / 2) * 32 + (i % 2) * 2 + 4 * j;
            ret[132 * r + wn * 32 + j * 4 + (tx & 3)] =
                ppu_pack_bf16x2(c[idx], c[idx + 1]);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int j = warp_id; j < valid; j += 4) {
        unsigned lo = __shfl_sync(0xffffffffu, unsigned(tag0), j / 4);
        unsigned hi = __shfl_sync(0xffffffffu, unsigned(tag0 >> 32), j / 4);
        uint64_t tag = (uint64_t(hi) << 32) | lo;
        ep16_store(tag & ~1ull, tag & 1, ret + 132 * j);
    }
}
template <int Stages, int N, int K>
static __device__ __forceinline__ void dn_pipe(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, const void* peers, const uint64_t* hits,
    int valid, int rank, uint64_t offset, int iteration, int more, int en, int rn,
    int cn) {
    // Avoid a third 16-row fragment for short experts in the 48-row bin.
    if ((3 & 4) && valid <= 16) {
        dn_inner<Stages, N, K, 16>(workspace, a, w, sa, sw, m, e, col, row, peers,
                                   hits, valid, rank, offset, iteration, more, en,
                                   rn, cn);
    } else if ((3 & 1) && valid <= 32) {
        dn_inner<Stages, N, K, 32>(workspace, a, w, sa, sw, m, e, col, row, peers,
                                   hits, valid, rank, offset, iteration, more, en,
                                   rn, cn);
    } else if ((3 & 2) && valid <= 48) {
        dn_inner<Stages, N, K, 48>(workspace, a, w, sa, sw, m, e, col, row, peers,
                                   hits, valid, rank, offset, iteration, more, en,
                                   rn, cn);
    } else {
        dn_inner<Stages, N, K, CUT_ROWS>(workspace, a, w, sa, sw, m, e, col, row,
                                         peers, hits, valid, rank, offset,
                                         iteration, more, en, rn, cn);
    }
}
"""
)
