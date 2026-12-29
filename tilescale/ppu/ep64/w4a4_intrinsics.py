"""Warp primitives for DS-V4.1 MXFP4 packets, fused FC1 quantization and BF16 return."""

from .._sdk_compat import api_builtin_source

MXFP4_SOURCE = (
    "\n#include <hggc_bf16.h>\n"
    + api_builtin_source()
    + r"""
static __device__ __forceinline__ uint8_t ts_pair(float lo, float hi) {
    uint8_t bits;
    asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;\n"
                 : "=c"(bits) : "f"(hi), "f"(lo));
    return bits;
}

// A warp owns all ten input chunks or two chunks spaced five apart.
// Every two lanes produce a
// 16-byte block and a UE8M0 byte. The row pitch stays compatible with V11.
template<int Segments>
static __device__ __forceinline__ void ts_pack_input(const void *x, uint64_t row, int segment) {
    static_assert(Segments == 1 || Segments == 5);
    int lane = threadIdx.x & 31;
    #pragma unroll 2
    for (int i = segment; i < 10; i += Segments) {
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
        if (!(lane & 1)) reinterpret_cast<uint8_t*>(row + 2560)[chunk / 2] = e;
        __ppu_bfloat162 inv = TS_PPU_FLOAT2BF162_RN(__uint_as_float((254u - e) << 23));
        uint64_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            __ppu_bfloat162 p = __hmul2(v[j], inv);
            packed |= uint64_t(ts_pair(TS_PPU_BF162FLOAT(p.x), TS_PPU_BF162FLOAT(p.y))) << (8*j);
        }
        reinterpret_cast<uint64_t*>(row)[chunk] = packed;
    }
}

static __device__ __forceinline__ uint64_t ts_uniform_addr(uint64_t p) {
    return (uint64_t(__ppu_read_firstlane(unsigned(p >> 32))) << 32) |
           __ppu_read_firstlane(unsigned(p));
}

// Five 512-byte payloads and a 256-byte scale packet share the same
// outstanding load window. The 5120-byte row pitch covers the 96-byte
// padding. Only the first 40 words are live, in two 32-lane planes.
static __device__ __forceinline__ void ts_pull_input(
        uint64_t row, int local, void *a, void *scales, int stride) {
    int lane = threadIdx.x & 31;
    row = ts_uniform_addr(row);
    const int4 *src = reinterpret_cast<const int4*>(row) + lane;
    int4 *dst = reinterpret_cast<int4*>(ts_uniform_addr(uint64_t(a))) + lane;
    uint4 data[5];
    uint2 tail;
    if (__ppu_read_firstlane(unsigned(local))) {
        #pragma unroll
        for (int i = 0; i < 5; ++i) data[i] = __ppu_global_ldcg_bulk_b32x4(src + 32*i);
        tail = __ppu_global_ldcg_bulk_b32x2(reinterpret_cast<const int4*>(row + 2560));
    } else {
        #pragma unroll
        for (int i = 0; i < 5; ++i) data[i] = __ppu_remote_load_bulk_b32x4(src + 32*i);
        tail = __ppu_remote_load_bulk_b32x2(reinterpret_cast<const int4*>(row + 2560));
    }
    #pragma unroll
    for (int i = 0; i < 5; ++i) __ppu_global_stbl_bulk_b32x4(dst + 32*i, data[i]);
    auto sf = static_cast<uint16_t*>(scales);
    for (int k = lane; k < 40; k += 32) {
        uint32_t word = k < 32 ? tail.x : tail.y;
        sf[(2*k)*stride] = uint16_t(word);
        sf[(2*k+1)*stride] = uint16_t(word >> 16);
    }
}

// The two adjacent accumulators belong to the same lane.
static __device__ __forceinline__ float ts_gate(const float *p) {
    float g = p[0], u = p[1];
    float gate = fminf(g, 10.f);
    return (gate * __ppu_sgmdf(gate)) * fmaxf(-10.f, fminf(u, 10.f));
}

// One row of 128 activated pairs per warp. The FC1 epilogue
// uses FP32 amax and the SDK's 1e-10 floor, unlike BF16 pre-dispatch.
static __device__ __forceinline__ void ts_gate_pack(
        const void *acc, void *q, void *scale, int stride) {
    int lane = threadIdx.x & 31;
    unsigned pair = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = static_cast<const float*>(acc)[i*32 + lane];
        unsigned peak = __reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(x)));
        unsigned e = ((peak < 0x2edbe6ffu ? 0x2edbe6ffu : peak) - 0x01400000u + 0x007fffffu) >> 23;
        float y = x * __uint_as_float((254u - e) << 23);
        float other = __shfl_xor_sync(0xffffffffu, y, 1);
        if (!(lane & 1)) static_cast<uint8_t*>(q)[16*i + lane/2] = ts_pair(y, other);
        if (!(i & 1)) pair = e;
        else if (!lane) static_cast<uint16_t*>(scale)[(i/2)*stride] = pair | (e << 8);
    }
}

// FC1's four-stage panel alias is linear. Each half-warp owns one
// K32 exponent. All 32 lanes encode adjacent pairs and write one byte.
static __device__ __forceinline__ void ts_gate_pack_128(
        const void *base, int r, void *q, void *scale, int stride) {
    int lane = threadIdx.x & 31;
    auto *row = static_cast<const float*>(base) + r * 128;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 v = reinterpret_cast<const float2*>(row)[i * 32 + lane];
        unsigned peak = max(0x2edbe6ffu, __float_as_uint(fmaxf(fabsf(v.x), fabsf(v.y))));
        #pragma unroll
        for (int step = 1; step < 16; step *= 2)
            peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, step, 16));
        unsigned e = (peak - 0x01400000u + 0x007fffffu) >> 23;
        float inv = __uint_as_float((254u - e) << 23);
        static_cast<uint8_t*>(q)[32 * i + lane] = ts_pair(v.x * inv, v.y * inv);
        unsigned second = __shfl_sync(0xffffffffu, e, 16);
        if (lane == 0) static_cast<uint16_t*>(scale)[i * stride] = e | (second << 8);
    }
}

// T.copy materializes row-major BF16. A 512B warp store consumes four
// 32-word planes, so lane l must supply words l, l+32, l+64 and l+96.
static __device__ __forceinline__ void ts_return_row(
        const void *acc, const void *peers, unsigned hit, int rank, uint64_t offset) {
    int dst = hit >> 20;
    int slot = ((hit >> 4) & 0xffff) * 6 + (hit & 15);
    uint64_t p = ppu_load_peer_addr(peers, dst) + offset + slot * 10240ull;
    ppu_st_bulk_smem_to_peer_512b(p, dst == rank, acc);
}

// Each thread loads one return address. All packets are 512-byte
// aligned, so the low bit can carry the local/remote store selector.
static __device__ __forceinline__ uint64_t ts_dist_addr(const void *peers, unsigned hit, int rank) {
    int dst = hit >> 20;
    int slot = ((hit >> 4) & 0xffff) * 6 + (hit & 15);
    return (static_cast<const uint64_t*>(peers)[dst] + slot * 10240ull) | uint64_t(dst == rank);
}

static __device__ __forceinline__ void ts_flush_512(const void *sm, uint64_t tag, uint64_t off) {
    ppu_st_bulk_smem_to_peer_512b((tag & ~1ull) + off, tag & 1, sm);
}
"""
)

MXFP4_STAGE = r"""
#include <tl_templates/ppu/copy.h>
// K128 MXFP4 panels carry 64 bytes per row and two packed K64 scales.
// Rows are padded to M. All scale copies are aligned to eight uint16s.
template<int M, int N, int K, int Threads>
static __device__ __forceinline__ void ts_load_stage(
        void *aa, void *bb, void *asf, void *bsf, const void *a, const void *w,
        const void *sa, const void *sw, int m, int e, int col, int row, int p) {
    constexpr int nw = Threads / 32;
    int tx = threadIdx.x;
    int warp = __ppu_read_firstlane(tx / 32);
    tl::aiu_load(static_cast<char*>(aa) + warp * (M / nw) * 64,
                 a, K / 2, m, 64, M / nw, K / 2, p * 64, row + warp * (M / nw), 1);
    tl::aiu_load(static_cast<char*>(bb) + warp * (256 / nw) * 64,
                 w, K / 2, N * 7, 64, 256 / nw, K / 2, p * 64, e * N + col + warp * (256 / nw), 1);
    if (tx < M / 4) {
        tl::cp_async_gs<16>(static_cast<uint16_t*>(asf) + tx * 8,
            static_cast<const uint16_t*>(sa) + (p * 2 + tx / (M / 8)) * m + row + tx % (M / 8) * 8);
    }
    if (tx < 64) {
        tl::cp_async_gs<16>(static_cast<uint16_t*>(bsf) + tx * 8,
            static_cast<const uint16_t*>(sw) + (e * (K / 64) + p * 2 + tx / 32) * N + col + tx % 32 * 8);
    }
    tl::cp_async_commit();
}

// The swizzle on the FP4 B view must not be applied to the linear
// activated rows subsequently read by ts_gate_pack.
static __device__ __forceinline__ void ts_write_gate(void *tile, int m, int col, const float *p) {
    static_cast<float*>(tile)[m*128 + (col >> 1)] = ts_gate(p);
}

template<int Pending>
static __device__ __forceinline__ void ts_stage_wait() {
    tl::cp_async_wait<Pending>();
    __syncthreads();
}
"""
