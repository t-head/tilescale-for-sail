#pragma once
// Device helpers for PPU MegaMoE. Compile with
// `-include tilescale/ppu/include/ppu_cg_helpers.h` (or copy next to the
// kernel). Cached-global loads/stores plus tc01/tc02 ldmatrix.
#include <stdint.h>

namespace tl {
static __device__ __forceinline__ void stg8_cg(void *p, uint32_t v) {
  asm volatile("st.global.cg.u8 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
template <typename T>
static __device__ __forceinline__ void stg16_cg(void *p, T v) {
  static_assert(sizeof(T) == 2, "stg16_cg expects 16-bit type");
  uint16_t bits = *reinterpret_cast<const uint16_t *>(&v);
  asm volatile("st.global.cg.u16 [%0], %1;" ::"l"(p), "h"(bits) : "memory");
}
static __device__ __forceinline__ void stg32_cg(void *p, uint32_t v) {
  asm volatile("st.global.cg.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ void stg_f32_cg(void *p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}
static __device__ __forceinline__ void stg_i64_cg(void *p, int64_t v) {
  asm volatile("st.global.cg.s64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
static __device__ __forceinline__ void stg64_cg(void *p, uint32_t v0,
                                                uint32_t v1) {
  asm volatile("st.global.cg.v2.b32 [%0], {%1, %2};" ::"l"(p), "r"(v0), "r"(v1)
               : "memory");
}
static __device__ __forceinline__ void
stg128_cg(void *p, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
  asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v0),
               "r"(v1), "r"(v2), "r"(v3)
               : "memory");
}
// Both addresses must be aligned to 16 bytes.
static __device__ __forceinline__ void stg128_cg(void *dst, const void *src) {
  const uint4 v = *static_cast<const uint4 *>(src);
  stg128_cg(dst, v.x, v.y, v.z, v.w);
}
static __device__ __forceinline__ void stg_f32x4_cg(void *dst,
                                                    const void *src) {
  const uint32_t *s = reinterpret_cast<const uint32_t *>(src);
  uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
  asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
               "r"(v0), "r"(v1), "r"(v2), "r"(v3)
               : "memory");
}
static __device__ __forceinline__ void stg_bf16x4_cg(void *dst,
                                                     const void *src) {
  const uint32_t *s = reinterpret_cast<const uint32_t *>(src);
  uint32_t v0 = s[0], v1 = s[1];
  asm volatile("st.global.cg.v2.b32 [%0], {%1, %2};" ::"l"(dst), "r"(v0),
               "r"(v1)
               : "memory");
}
static __device__ __forceinline__ void stg_bf16x8_cg(void *dst,
                                                     const void *src) {
  const uint32_t *s = reinterpret_cast<const uint32_t *>(src);
  uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
  asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
               "r"(v0), "r"(v1), "r"(v2), "r"(v3)
               : "memory");
}
static __device__ __forceinline__ uint32_t ldg32_cg(const void *p) {
  uint32_t r;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ float ldg_f32_cg(const void *p) {
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ int64_t ldg_i64_cg(const void *p) {
  int64_t r;
  asm volatile("ld.global.cg.s64 %0, [%1];" : "=l"(r) : "l"(p));
  return r;
}
static __device__ __forceinline__ void ldg_bf16x4_cg(const void *p, void *dst) {
  uint32_t r0, r1;
  asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
               : "=r"(r0), "=r"(r1)
               : "l"(p));
  uint32_t *d = reinterpret_cast<uint32_t *>(dst);
  d[0] = r0;
  d[1] = r1;
}
static __device__ __forceinline__ void ldg128_cg(const void *p, void *dst) {
  uint32_t r0, r1, r2, r3;
  asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "l"(p));
  uint32_t *d = reinterpret_cast<uint32_t *>(dst);
  d[0] = r0;
  d[1] = r1;
  d[2] = r2;
  d[3] = r3;
}
static __device__ __forceinline__ void ldg_f32x4_cg(const void *p, void *dst) {
  float r0, r1, r2, r3;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3)
               : "l"(p));
  float *d = reinterpret_cast<float *>(dst);
  d[0] = r0;
  d[1] = r1;
  d[2] = r2;
  d[3] = r3;
}
static __device__ __forceinline__ void
ldg_bf16_frag_cg(const void *p_r0, const void *p_r1, void *dst) {
  uint32_t r0_lo, r0_hi, r1_lo, r1_hi;
  asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
               : "=r"(r0_lo), "=r"(r0_hi)
               : "l"(p_r0));
  asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
               : "=r"(r1_lo), "=r"(r1_hi)
               : "l"(p_r1));
  uint32_t *d = reinterpret_cast<uint32_t *>(dst);
  d[0] = r0_lo;
  d[1] = r1_lo;
  d[2] = r0_hi;
  d[3] = r1_hi;
}
static __device__ __forceinline__ void atomic_or_sys(void *p, uint32_t v) {
  atomicOr_system(reinterpret_cast<unsigned int *>(p), v);
}
static __device__ __forceinline__ uint32_t warp_ballot(int pred) {
  return __ballot_sync(0xffffffffu, pred);
}
static __device__ __forceinline__ void p25_cp16_cg(void *smem_ptr,
                                                   const void *gmem_ptr) {
  unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(saddr),
               "l"(gmem_ptr)
               : "memory");
}
static __device__ __forceinline__ void p25_cp_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
static __device__ __forceinline__ void p25_cp_wait0() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}
static __device__ __forceinline__ void p25_cp_wait1() {
  asm volatile("cp.async.wait_group 1;" ::: "memory");
}
static __device__ __forceinline__ void
fma_bf16x8_smem(float *acc, const void *smem_16b, float w) {
  const uint4 q = *reinterpret_cast<const uint4 *>(smem_16b);
  acc[0] = __fmaf_rn(__uint_as_float(q.x << 16), w, acc[0]);
  acc[1] = __fmaf_rn(__uint_as_float(q.x & 0xffff0000u), w, acc[1]);
  acc[2] = __fmaf_rn(__uint_as_float(q.y << 16), w, acc[2]);
  acc[3] = __fmaf_rn(__uint_as_float(q.y & 0xffff0000u), w, acc[3]);
  acc[4] = __fmaf_rn(__uint_as_float(q.z << 16), w, acc[4]);
  acc[5] = __fmaf_rn(__uint_as_float(q.z & 0xffff0000u), w, acc[5]);
  acc[6] = __fmaf_rn(__uint_as_float(q.w << 16), w, acc[6]);
  acc[7] = __fmaf_rn(__uint_as_float(q.w & 0xffff0000u), w, acc[7]);
}
static __device__ __forceinline__ void add_bf16x8_cg(float *acc,
                                                     const void *gmem_16b) {
  uint32_t r0, r1, r2, r3;
  asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "l"(gmem_16b));
  acc[0] += __uint_as_float(r0 << 16);
  acc[1] += __uint_as_float(r0 & 0xffff0000u);
  acc[2] += __uint_as_float(r1 << 16);
  acc[3] += __uint_as_float(r1 & 0xffff0000u);
  acc[4] += __uint_as_float(r2 << 16);
  acc[5] += __uint_as_float(r2 & 0xffff0000u);
  acc[6] += __uint_as_float(r3 << 16);
  acc[7] += __uint_as_float(r3 & 0xffff0000u);
}
template <typename BF16T>
static __device__ __forceinline__ void stg_f32x8_as_bf16_cg(BF16T *dst,
                                                            const float *acc) {
  auto pack2 = [](float a, float b) -> uint32_t {
    BF16T ba = static_cast<BF16T>(a);
    BF16T bb = static_cast<BF16T>(b);
    uint16_t ua = *reinterpret_cast<const uint16_t *>(&ba);
    uint16_t ub = *reinterpret_cast<const uint16_t *>(&bb);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
  };
  uint32_t r0 = pack2(acc[0], acc[1]);
  uint32_t r1 = pack2(acc[2], acc[3]);
  uint32_t r2 = pack2(acc[4], acc[5]);
  uint32_t r3 = pack2(acc[6], acc[7]);
  asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
               "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}

// PPU tc02 ldmatrix. One instruction, address in a uniform/shared ptr.
// x2 -> 2 regs (4 bf16), 8B aligned. x4 -> 4 regs (8 bf16), 16B aligned.
// Fragment layout is the hardware ldmatrix layout, not a contiguous smem copy.
static __device__ __forceinline__ void ldmatrix_x2_b16(const void *smem,
                                                       void *dst) {
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  uint32_t *o = reinterpret_cast<uint32_t *>(dst);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
  asm volatile(
      "ppu.tc01.ex.ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(o[0]), "=r"(o[1])
      : "r"(addr));
#else
  asm volatile(
      "ppu.tc02.ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(o[0]), "=r"(o[1])
      : "r"(addr));
#endif
}
static __device__ __forceinline__ unsigned csw_std(unsigned rib, unsigned c) {
  return (((c >> 2) ^ ((rib >> 2) & 1u)) << 2) | ((c & 3u) ^ ((rib >> 1) & 3u));
}
static __device__ __forceinline__ unsigned ldm_bf16_h0(unsigned lane) {
  const unsigned rib = lane & 15u;
  const unsigned c0 = (lane >> 4) & 1u;
  return rib * 128u + csw_std(rib, c0) * 16u;
}
static __device__ __forceinline__ void rtr_cp16(unsigned saddr, const void *g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(saddr),
               "l"(g)
               : "memory");
}
static __device__ __forceinline__ void rtr_cp_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> static __device__ __forceinline__ void rtr_cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
static __device__ __forceinline__ void
mma_bf16_m16n8k16(float (&d)[4], const unsigned (&a)[4],
                  const unsigned (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]));
}
static __device__ __forceinline__ void ldmatrix_x4_addr(unsigned (&d)[4],
                                                        unsigned saddr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(saddr));
}

// 128-thread port of the CUDA V114 router (run_router_tc_16e_k2_ldm).
// Each physical warp accumulates the two K-tiles that an 8-warp CTA splits
// across warps. Shared layout is csw_std, 2 stages x (4 KiB X + 16 KiB W).
// noinline so this register footprint does not raise the persistent kernel's.
__device__ __noinline__ void router_k2_ldm_128(const void *x, const void *w,
                                               float *logits, int e0, int k_off,
                                               int k_len, int H, int stride,
                                               void *smem_in) {
  const int tx = threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  unsigned smem_base = static_cast<unsigned>(__cvta_generic_to_shared(smem_in));
  unsigned *smem = reinterpret_cast<unsigned *>(smem_in);
  const unsigned ldm_w0 = ldm_bf16_h0(static_cast<unsigned>(lane));
  const unsigned g = static_cast<unsigned>(lane >> 2);
  const unsigned t = static_cast<unsigned>(lane & 3);
  const int nch = k_len >> 9; // 512-BF16 chunks

  auto stage_base = [&](int st) -> unsigned {
    return smem_base + static_cast<unsigned>(st) * 20480u;
  };

  auto issue = [&](int ch, int st) {
    const unsigned base = stage_base(st);
    for (int rep = 0; rep < 2; ++rep) {
      const int tid256 = rep * 128 + tx;
      const int tk_ld = tid256 >> 6;
      const unsigned u64 = static_cast<unsigned>(tid256 & 63);
      const unsigned x_tile = u64 >> 3;
      const unsigned x_c = u64 & 7u;
      const unsigned x_rel =
          (x_tile * 4u + static_cast<unsigned>(tk_ld)) * 128u +
          csw_std(static_cast<unsigned>(tk_ld), x_c) * 16u;
      const char *xrow =
          static_cast<const char *>(x) +
          (static_cast<size_t>(tk_ld) * H + k_off + ch * 512) * 2;
      rtr_cp16(base + x_rel, reinterpret_cast<const uint4 *>(xrow) + u64);
    }
    for (int it = 0; it < 8; ++it) {
      const int idx = it * 128 + tx;
      const unsigned er = static_cast<unsigned>(idx >> 6);
      const unsigned u = static_cast<unsigned>(idx & 63);
      const unsigned wt = u >> 3;
      const unsigned wc = u & 7u;
      const unsigned dst =
          base + 4096u + wt * 2048u + er * 128u + csw_std(er, wc) * 16u;
      const char *wrow =
          static_cast<const char *>(w) +
          (static_cast<size_t>(e0 + er) * H + k_off + ch * 512) * 2;
      rtr_cp16(dst, reinterpret_cast<const uint4 *>(wrow) + u);
    }
    rtr_cp_commit();
  };

  if (nch > 0)
    issue(0, 0);
  if (nch > 1)
    issue(1, 1);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  int st = 0;
  for (int ch = 0; ch < nch; ++ch) {
    if (ch + 2 < nch)
      rtr_cp_wait<1>();
    else
      rtr_cp_wait<0>();
    __syncthreads();
    const unsigned x_b = stage_base(st);
    const unsigned w_b = x_b + 4096u;
    const unsigned *sx_base = smem + ((x_b - smem_base) >> 2);
    for (int half = 0; half < 2; ++half) {
      const unsigned L = static_cast<unsigned>(warp + half * 4);
      const unsigned w_tile = w_b + L * 2048u;
      const unsigned *sx = sx_base + L * 128u;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        unsigned a[4];
        ldmatrix_x4_addr(a,
                         w_tile + (ldm_w0 ^ (static_cast<unsigned>(s) * 32u)));
        unsigned b[2] = {0u, 0u};
        if (g < 4u) {
          b[0] =
              sx[g * 32u + csw_std(g, static_cast<unsigned>(s * 2)) * 4u + t];
          b[1] = sx[g * 32u +
                    csw_std(g, static_cast<unsigned>(s * 2 + 1)) * 4u + t];
        }
        mma_bf16_m16n8k16(acc, a, b);
      }
    }
    __syncthreads();
    if (ch + 2 < nch)
      issue(ch + 2, st);
    st ^= 1;
  }
  __syncthreads();
  float *red = reinterpret_cast<float *>(smem);
  if (t < 2u) {
    red[(warp * 16 + g) * 4 + 2 * t] = acc[0];
    red[(warp * 16 + g) * 4 + 2 * t + 1] = acc[1];
    red[(warp * 16 + g + 8) * 4 + 2 * t] = acc[2];
    red[(warp * 16 + g + 8) * 4 + 2 * t + 1] = acc[3];
  }
  __syncthreads();
  if (tx < 64) {
    const int er = tx >> 2;
    const int tk = tx & 3;
    float sum = 0.f;
#pragma unroll
    for (int ww = 0; ww < 4; ++ww)
      sum += red[(ww * 16 + er) * 4 + tk];
    float *dst = logits + tk * stride + e0 + er;
    asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(dst), "f"(sum) : "memory");
  }
  __syncthreads();
}

static __device__ __forceinline__ void ldmatrix_x4_b16(const void *smem,
                                                       void *dst) {
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  uint32_t *o = reinterpret_cast<uint32_t *>(dst);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
  asm volatile("ppu.tc01.ex.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, "
               "%2, %3}, [%4];\n"
               : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
               : "r"(addr));
#else
  asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, "
               "%3}, [%4];\n"
               : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
               : "r"(addr));
#endif
}
} // namespace tl
