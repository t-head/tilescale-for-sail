# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""PPU 1.5 intrinsics and native MXFP4 projections imported by TileLang."""

from ..._sdk_compat import api_builtin_source

INTRINSICS = r"""
#include <stdint.h>
#include <hggc_runtime.h>
#include <hggc_fp16.h>
#include <hggc_fp8.h>
#include <hgrt/hggc_extend_device_functions.h>

static __device__ __forceinline__ unsigned ppu_pack_bf16x2(float a, float b) {
    unsigned r;
    asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;\n"
                 : "=r"(r)
                 : "f"(b), "f"(a));
    return r;
}

static __device__ __forceinline__ int ppu_shfl_i32(int v, int src) {
    return __shfl_sync(0xFFFFFFFFu, v, src);
}

static __device__ __forceinline__ int ppu_warp_scan_inc_i32(int v) {
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

static __device__ __forceinline__ uint64_t ppu_load_peer_addr(const void* peers_ptr,
                                                              int idx) {
    return ((const uint64_t*)peers_ptr)[idx];
}

static __device__ __forceinline__ void ppu_store_peer_split(unsigned* sm_lo,
                                                            unsigned* sm_hi,
                                                            int idx, uint64_t val) {
    sm_lo[idx] = (unsigned)(val & 0xFFFFFFFFULL);
    sm_hi[idx] = (unsigned)(val >> 32);
}

static __device__ __forceinline__ uint64_t
ppu_load_peer_split(const unsigned* sm_lo, const unsigned* sm_hi, int idx) {
    return ((uint64_t)sm_hi[idx] << 32) | (uint64_t)sm_lo[idx];
}

static __device__ __forceinline__ unsigned ppu_ldbl_u32(uint64_t addr) {
    asm volatile("" ::: "memory");
    return __ldbl(reinterpret_cast<const unsigned*>(addr));
}

static __device__ __forceinline__ void ppu_stbl_u32(uint64_t addr, unsigned v) {
    __stbl(reinterpret_cast<unsigned*>(addr), v);
}

static __device__ __forceinline__ void ppu_stbl_i32_ptr(int* p, int v) {
    __stbl(p, v);
}

static __device__ __forceinline__ void ppu_warp_fence_sys_uncache() {
    __syncwarp();
    if ((threadIdx.x & 31) == 0) {
        __ppu_threadfence_system_uncache();
    }
}

static __device__ __forceinline__ int ppu_gpu_ld_acq_i32(const int* p) {
    int v;
    asm volatile("ld.global.acquire.gpu.s32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p)
                 : "memory");
    return v;
}

static __device__ __forceinline__ void ppu_gpu_st_rel_i32(int* p, int v) {
    asm volatile("st.global.release.gpu.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ int ppu_gpu_add_acqrel_i32(int* p, int v) {
    int old;
    asm volatile("atom.global.acq_rel.gpu.add.s32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(p), "r"(v)
                 : "memory");
    return old;
}

static __device__ __forceinline__ int ppu_gpu_add_rlx_i32(int* p, int v) {
    int old;
    asm volatile("atom.global.relaxed.gpu.add.s32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(p), "r"(v)
                 : "memory");
    return old;
}

static __device__ __forceinline__ int ppu_smem_add_i32(int* p, int v) {
    return atomicAdd(p, v);
}

static __device__ __forceinline__ void ppu_wait_remote_stores() {
    __ppu_wait_remote_vstcnt(0);
    __ppu_wait_vstcnt(0);
}

static __device__ __forceinline__ int ppu_u32_lt(unsigned a, unsigned b) {
    return a < b ? 1 : 0;
}
"""

PACK_INPUT = (
    "\n#include <hggc_bf16.h>\n"
    + api_builtin_source()
    + r"""
static __device__ __forceinline__ uint8_t ts_pair(float lo, float hi) {
    uint8_t bits;
    asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;\n"
                 : "=c"(bits)
                 : "f"(hi), "f"(lo));
    return bits;
}

// A warp packs 512-element input chunks. Each lane pair produces a 16-byte block
// and a UE8M0 scale byte.
template <int Segments, int Chunks = 5>
static __device__ __forceinline__ void ts_pack_input(const void* x, uint64_t row,
                                                     int segment, uint64_t scales = 0) {
    static_assert(Segments == 1 || Segments == 5);
    int lane = threadIdx.x & 31;
#pragma unroll 5
    for (int i = segment; i < Chunks; i += Segments) {
        int chunk = i * 32 + lane;
        uint4 data[2];
        data[0] = static_cast<const uint4*>(x)[2 * chunk];
        data[1] = static_cast<const uint4*>(x)[2 * chunk + 1];
        auto v = reinterpret_cast<const __ppu_bfloat162*>(data);
        __ppu_bfloat162 peak = TS_PPU_FLOAT2BF162_RN(0.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) peak = __hmax2(peak, __habs2(v[j]));
        __ppu_bfloat16 m = __hmax(peak.x, peak.y);
        m = __hmax(m, __shfl_xor_sync(0xffffffffu, m, 1, 2));
        __ppu_bfloat16 scaled = __hmul(m, TS_PPU_FLOAT2BF16(1.f / 6.f));
        unsigned e = (*reinterpret_cast<uint16_t*>(&scaled) + 127u) >> 7;
        if (!(lane & 1)) reinterpret_cast<uint8_t*>(scales ? scales : row + Chunks * 256)[chunk / 2] = e;
        __ppu_bfloat162 inv =
            TS_PPU_FLOAT2BF162_RN(__uint_as_float((254u - e) << 23));
        uint64_t packed = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            __ppu_bfloat162 p = __hmul2(v[j], inv);
            packed |=
                uint64_t(ts_pair(TS_PPU_BF162FLOAT(p.x), TS_PPU_BF162FLOAT(p.y)))
                << (8 * j);
        }
        reinterpret_cast<uint64_t*>(row)[chunk] = packed;
    }
}

// Preserve the FP4SPSymmBuffer public views on the specialized SP path.
// The dummy BF16 tensor identifies a prepacked replay without a host flag.
template<int H>
static __device__ __forceinline__ void ts_public_input(
    const void* src, int segment, int t, const int* ports) {
    const auto* ptr = reinterpret_cast<const uint64_t*>(ports);
    uint64_t values = ptr[0] + t * (H / 2ull);
    uint64_t sf = ptr[1] + t * (H / 32ull);
    if (uint64_t(src) != ptr[2] + t * (2ull * H))
        ts_pack_input<H == 2560 ? 1 : 5,H/512>(src,values,segment,sf);
}
"""
)

PROJECTIONS = r"""
#ifndef SP_ROW_MAJOR
#define SP_ROW_MAJOR 0
#endif
#include <hggc_bf16.h>

static __device__ __forceinline__ uint8_t ts_pair(float lo, float hi) {
    uint8_t bits;
    asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;\n"
                 : "=c"(bits)
                 : "f"(hi), "f"(lo));
    return bits;
}

// The two adjacent accumulators belong to the same lane.
static __device__ __forceinline__ float ts_gate(const float* p) {
    float g = p[0], u = p[1];
#ifdef SP_SITU
    float gg = __ppu_sgmdf(.5f * g) * 2.f - 1.f;
    float uu = __ppu_sgmdf(.08f * u) * 2.f - 1.f;
    return (100.f * gg) * (__ppu_sgmdf(g) * uu);
#else
#ifdef SP_CLAMP
    constexpr float limit = SP_CLAMP;
#else
    constexpr float limit = 10.f;
#endif
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(u, limit));
    return (g * __ppu_sgmdf(g)) * u;
#endif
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
template<int Columns,int Bytes>
static __device__ __forceinline__ void sp_linear(char* dst,const char* src) {
    constexpr int rows=Columns*64/Bytes;
    unsigned sm = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::256B.padz.linear.b8 "
                 "[%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %7;"
                 :: "r"(sm), "l"(src), "r"(Bytes), "r"(rows), "r"(1),
                    "l"(uint64_t(Bytes)), "l"(uint64_t(rows*Bytes)), "r"(0) : "memory");
}
// A hardware compute CTA can predict its first gate/up column before
// the router finishes. These copies target B only. The input packer and
// transfer macros use a disjoint shared word in the A region.
static __device__ __forceinline__ void prestage_weights(void* sm, const void* w, int job) {
    const int warp = threadIdx.x / 32;
    if (warp == 1 || warp == 2) {
        int offset = (warp - 1) * (TS_COMPACT ? 8320 : 8192);
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            auto dst = static_cast<char*>(sm) + p * STRIDE + 4096 + offset;
#ifdef SP_SITU
            auto src = static_cast<const char*>(w) + (job * (TS_HIDDEN / 128) + p) * 16384ll;
            sp_linear<128,64>(dst, src + offset);
#else
            auto src = static_cast<const char*>(w) + (job * (TS_HIDDEN / 128) + p) * 16640ll + offset;
            sp_linear<130,64>(dst, src);
#endif
        }
    }
    tl::cp_async_commit();
}
static __device__ __forceinline__ void finish_prestage() {
    // Resolve even a discarded prediction before any slot is recycled.
    tl::cp_async_wait<0>();
    __syncthreads();
}
// K128 MXFP4 panels carry 64 bytes per row and two packed K64 scales.
// Rows are padded to M. All scale copies are aligned to eight uint16s.
template <int M, int N, int K>
static __device__ __forceinline__ void ts_load_stage(void* aa, void* bb, void* asf,
                                                     void* bsf, const void* a,
                                                     const void* w, const void* sa,
                                                     const void* sw, int m, int e,
                                                     int col, int row, int p,
                                                     int height = M, bool preloaded = false) {
    constexpr int columns = 256;
    int tx = threadIdx.x;
    int warp = __ppu_read_firstlane(tx / 32);
    if (warp == 0) {
        // Five planes hold four or eight K128 groups apiece. FC2 uses
        // row-major data even when both projections have the same K.
        if constexpr (TS_SPLIT && N == 2*TS_INTERMEDIATE)
            tl::aiu_load(static_cast<char*>(aa), a, K / 10, m * 5, 64, height, K / 10,
                         (p % (K/640)) * 64, row + (p / (K/640)) * m, 1, tl::AiuPrefetch::kLLC128B);
        else
            tl::aiu_load(static_cast<char*>(aa), a, K / 2, m, 64, height, K / 2,
                         p * 64, row, 1, tl::AiuPrefetch::kLLC128B);
    }
    constexpr int stripe = columns / 2;
#ifdef SP_SITU
    // Full exponent panels use one transfer for both K64 scale planes.
    const long long tile = (e * (N / 256) + col / 256) * (K / 128) + p;
    if ((warp == 1 || warp == 2) && !preloaded) {
        int offset = (warp - 1) * 8192;
        sp_linear<128,64>(static_cast<char*>(bb)+offset, static_cast<const char*>(w)+tile*16384+offset);
    }
    if (warp == 3)
        sp_linear<16,64>(static_cast<char*>(bsf), static_cast<const char*>(sw)+tile*1024);
#else
    if constexpr (TS_COMPACT) {
        // In the compact format each 16,640 B panel carries all four
        // N64 warp groups and 256 B of lossless exponent deltas.
        auto packet = static_cast<const char*>(w) +
                      ((e * (N / 256) + col / 256) * (K / 128) + p) * 16640ll;
        auto dst = static_cast<char*>(bb);
        if ((warp == 1 || warp == 2) && !preloaded) {
            // Two equally sized contiguous requests, including scales.
            int offset = (warp - 1) * 8320;
            sp_linear<130,64>(dst + offset, packet + offset);
        }
    } else if (warp == 1 || warp == 2) {
        int shift = (warp - 1) * stripe;
        auto dst = static_cast<char*>(bb) + shift * 64;
        auto src = static_cast<const char*>(w) + static_cast<long long>(e) * N * (K / 2);
        int pitch = p < 3 ? (K < 384 ? K / 2 : 192) : K / 2 - 192;
        tl::aiu_load(dst, src + (p < 3 ? 0 : N * 192), pitch, N, 64, stripe,
                     pitch, (p < 3 ? p : p - 3) * 64, col + shift, 1);
    }
#endif
    if (tx < M / 4) {
        int index = row + tx % (M / 8) * 8;
        int plane = p * 2 + tx / (M / 8);
        int offset = TS_SPLIT && N == 2 * TS_INTERMEDIATE ? (index & -16)*(K/64) + plane*16 + (index & 15) : plane*m + index;
        tl::cp_async_gs<16>(
            static_cast<uint16_t*>(asf) + tx % (M / 8) * 8 + tx / (M / 8) * 64,
            static_cast<const uint16_t*>(sa) + offset);
    }
#ifndef SP_SITU
    constexpr int copies = columns / 8;
    int si = threadIdx.x;
    if (!TS_COMPACT && unsigned(si) < 2 * copies) {
        tl::cp_async_gs<16>((uint16_t*)bsf + si * 8,
                            (const uint16_t*)sw +
                                (e * (K / 64) + p * 2 + si / copies) * N + col +
                                (si % copies) * 8);
    }
#endif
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
// A group of four lanes owns an MX block of 32 adjacent SiTU values.
// Each lane contributes eight interleaved pairs of gate/up accumulators.
static __device__ __forceinline__ unsigned ts_gate_block(const float* a,
                                                         unsigned& e) {
    float y[8];
    unsigned peak = 0x2edbe6ffu;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        y[i] = ts_gate(a + 4 * i);
        peak = max(peak, __float_as_uint(fabsf(y[i])));
    }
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

template <int Rows>
struct TsK64 {
    static constexpr int b_start = A_BYTES;
    static constexpr int a_scale = 128;
    static constexpr int b_scale = 512;
    unsigned a[4][4], b[4][4], sa, sb, origin;
    template<int N,int K>
    __device__ __forceinline__ void start(const void* src,int e,int col) {
        if constexpr (TS_COMPACT) {
            int n=col+((threadIdx.x>>6)*128);
            origin = ((const uint16_t*)src)[e*(N/128) + n/128] * 0x01010101u;
        }
    }
    __device__ __forceinline__ unsigned weight_scale(char* base, int slot, int k, int wn, int tid) {
        unsigned val;
        auto src = base + TS_SF_BASE + slot * TS_SF_STEP + 2*a_scale + (tid&7)*16;
        if constexpr (TS_COMPACT) {
            tl::tix_ldmatrix_x1_trans(base+slot*STRIDE+20480+(wn>>1)*128+(tid&7)*16,&val);
            return ((val >> (4*(wn&1)+2*k)) & 0x03030303u) + origin;
        } else {
            tl::tix_ldmatrix_x1_trans(src+k*b_scale+wn*128,&val);
            return val;
        }
    }
    __device__ __forceinline__ void prefetch(char* base, int slot, int k) {
        int tid = threadIdx.x;
        int wn = __ppu_read_firstlane((tid >> 5) & 3);
        char* s = base + slot * STRIDE;
        tl::tix_ldmatrix_x1_trans(
            base + TS_SF_BASE + slot * TS_SF_STEP + k * a_scale + (tid & 7) * 16, &sa);
        sb=weight_scale(base,slot,k,wn,tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < Rows / 16)
                tl::tix_ldmatrix_swzl_x4(s + i * 1024 + k * 32, a[i], 1,
                                         false);
            tl::tix_ldmatrix_swzl_x4(s + b_start + wn * 4096 + i * 1024 + k * 32,
                                     b[i], 1, true);
        }
    }

    // Keep only one K64 fragment. Replace an operand as soon as its
    // entire fan-out into the current accumulators has been issued.
    template <bool More>
    __device__ __forceinline__ void advance(float* c, char* base, int slot, int k) {
        int tid = threadIdx.x;
        int wn = __ppu_read_firstlane((tid >> 5) & 3);
        char* s = base + slot * STRIDE;
        unsigned sa2, sb2;
        if (More) {
            tl::tix_ldmatrix_x1_trans(
                base + TS_SF_BASE + slot * TS_SF_STEP + k * a_scale + (tid & 7) * 16,
                &sa2);
            sb2=weight_scale(base,slot,k,wn,tid);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int r = 0; r < Rows / 16; ++r) {
                int i = (j & 1) ? Rows / 16 - 1 - r : r;
                tl::mma_sync_scaled<
                    tl::DataType::kFloat4_e2m1fn, tl::DataType::kFloat4_e2m1fn,
                    tl::DataType::kFloat32, 16, 16, 64, false, true>(
                    c + i * 32 + j * 8, a[i], b[j], sa, sb, i, j);
                if (More && j == 3)
                    tl::tix_ldmatrix_swzl_x4(s + i * 1024 + k * 32, a[i], 1, false);
            }
            if (More)
                tl::tix_ldmatrix_swzl_x4(s + b_start + wn * 4096 + j * 1024 + k * 32, b[j], 1, true);
        }
        if (More) {
            sa = sa2;
            sb = sb2;
        }
    }
};

// The hardware pull plan reserves three stages. Keep two outstanding,
// then refill the free slot before consuming both halves of this K128.
// The caller may fetch return tags in the drain, after A is acquired.
template <int Stages, int N, int K, int Rows, class Issue, class BeforeDrain>
static __device__ __forceinline__ void stream_k128(
    char* sm, const void* sw, int e, int col, float* c, Issue issue, BeforeDrain before_drain) {
    static_assert(Stages == 3 && K % 128 == 0);
    constexpr int steps = K / 128;
    constexpr int lead = Stages - 1;
    TsK64<Rows> fragment;
    fragment.template start<N, K>(sw, e, col);
    auto consume = [&](int slot) {
        fragment.prefetch(sm, slot, 0);
        fragment.template advance<true>(c, sm, slot, 1);
        fragment.template advance<false>(c, sm, 0, 0);
    };
#pragma unroll
    for (int p = 0; p < (steps < lead ? steps : lead); ++p) issue(p);
    if constexpr (steps == 1) {
        ts_stage_wait<0>();
        before_drain();
        consume(0);
        return;
    }
#pragma unroll 1
    for (int p = 0; p < steps - lead; ++p) {
        ts_stage_wait<lead - 1>();
        issue(p + lead);
        consume(p % Stages);
    }
    before_drain();
    ts_stage_wait<1>();
    consume((steps + Stages - 2) % Stages);
    ts_stage_wait<0>();
    consume((steps - 1) % Stages);
}

template <int Stages, int N, int K, int Rows>
static __device__ __forceinline__ void ts_low_inner(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, void* dst, void* sc, int valid, int iteration) {
    static_assert(Stages >= 2 && Stages <= 4 && N == 2 * TS_INTERMEDIATE && K == TS_HIDDEN);
    char* sm = static_cast<char*>(workspace);
    auto issue = [&](int p) {
        char* s = sm + (p % Stages) * STRIDE;
        ts_load_stage<Rows, N, K>(
            s, s + A_BYTES, sm + TS_SF_BASE + (p % Stages) * TS_SF_STEP,
            TS_COMPACT ? s + 20480 : sm + TS_DATA_BYTES + (p % Stages) * 1280 + 256, a, w, sa, sw, m, e, col, row, p,
            __ppu_read_firstlane(valid), p < iteration);
    };
    float c[Rows * 2] = {};
    stream_k128<Stages, N, K, Rows>(sm, sw, e, col, c, issue, []() {});
    tl::cp_async_wait<0>();
    __syncthreads();
    const int tx = threadIdx.x;
    const int wn = (tx >> 5) & 3;
#pragma unroll
    for (int i = 0; i < Rows / 8; ++i) {
        int r = i * 8 + (tx & 31) / 4;
        unsigned scale;
        unsigned packed = ts_gate_block(c + (i / 2) * 32 + (i % 2) * 2, scale);
        if (r < valid) {
            static_cast<unsigned*>(dst)[r * (N / 16) + wn * 4 + (tx & 3)] = packed;
            if (!(tx & 3))
                static_cast<unsigned char*>(
                    sc)[(wn >> 1) * 2 * m + 2 * r + (wn & 1)] = scale;
        }
    }
}
template <int Stages, int N, int K>
static __device__ __forceinline__ void ts_mx_pipe(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, void* dst, void* sc, int valid, int iteration) {
    // Specialize the active M fragments without padding compute to 64 rows.
    if (valid <= 16) {
        ts_low_inner<Stages, N, K, 16>(workspace, a, w, sa, sw, m, e, col, row, dst,
                                       sc, valid, iteration);
    } else if (valid <= 32) {
        ts_low_inner<Stages, N, K, 32>(workspace, a, w, sa, sw, m, e, col, row, dst,
                                       sc, valid, iteration);
    } else if (valid <= 48) {
        ts_low_inner<Stages, N, K, 48>(workspace, a, w, sa, sw, m, e, col, row, dst,
                                       sc, valid, iteration);
    } else {
        ts_low_inner<Stages, N, K, CUT_ROWS>(workspace, a, w, sa, sw, m, e, col,
                                             row, dst, sc, valid, iteration);
    }
}
template <int Stages, int N, int K, int Rows>
static __device__ __forceinline__ void dn_inner(
    void* workspace, const void* a, const void* w, const void* sa, const void* sw,
    int m, int e, int col, int row, const uint64_t* hits,
    int valid, uint64_t offset) {
    static_assert(Stages >= 2 && Stages <= 4 && N == TS_HIDDEN && K == TS_INTERMEDIATE);
    char* sm = static_cast<char*>(workspace);
    // Each N256 gate/up tile produces one K128 fragment for the down projection.
    // Warp 0 is the only A loader. B and its scales may arrive independently.
    auto issue = [&](int p) {
        char* s = sm + (p % Stages) * STRIDE;
        ts_load_stage<Rows, N, K>(
            s, s + A_BYTES, sm + TS_SF_BASE + (p % Stages) * TS_SF_STEP,
            TS_COMPACT ? s + 20480 : sm + TS_DATA_BYTES + (p % Stages) * 1280 + 256, a, w, sa, sw, m, e, col, row, p,
            __ppu_read_firstlane(valid));
    };
    float c[Rows * 2] = {};
    const int lane_id = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int addr_row = warp_id + lane_id * 4;
    uint64_t tag0 = 0;
    stream_k128<Stages, N, K, Rows>(sm, sw, e, col, c, issue, [&]() {
        tag0 = hits[addr_row < valid ? addr_row : 0] + offset;
    });
    tl::cp_async_wait<0>();
    __syncthreads();
    const int tx = threadIdx.x;
    const int wn = (tx >> 5) & 3;
    unsigned* ret =
        reinterpret_cast<unsigned*>(sm);
#pragma unroll
    for (int i = 0; i < Rows / 8; ++i) {
        int r = i * 8 + (tx & 31) / 4;

#pragma unroll
        for (int j = 0; j < 8; j++) {
            int idx = (i / 2) * 32 + (i % 2) * 2 + 4 * j;
            ret[132 * r + wn * 32 + j * 4 + (tx & 3)] =
                ppu_pack_bf16x2(c[idx], c[idx + 1]);
        }
    }
    __syncthreads();
#if TS_COMPACT || defined(SP_SITU)
#pragma unroll 2
#else
#pragma unroll 1
#endif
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
    int m, int e, int col, int row, const uint64_t* hits,
    int valid, uint64_t offset) {
    // Specialize the active M fragments without padding compute to 64 rows.
    if (valid <= 16) {
        dn_inner<Stages, N, K, 16>(workspace, a, w, sa, sw, m, e, col, row, hits, valid, offset);
    } else if (valid <= 32) {
        dn_inner<Stages, N, K, 32>(workspace, a, w, sa, sw, m, e, col, row, hits, valid, offset);
    } else if (valid <= 48) {
        dn_inner<Stages, N, K, 48>(workspace, a, w, sa, sw, m, e, col, row, hits, valid, offset);
    } else {
        dn_inner<Stages, N, K, CUT_ROWS>(workspace, a, w, sa, sw, m, e, col, row, hits, valid, offset);
    }
}
"""
