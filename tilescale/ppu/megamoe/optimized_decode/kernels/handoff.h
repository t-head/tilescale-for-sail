#pragma once

// Map the last GEMM1 jobs to the first GEMM2 panels and stage register
// fragments.

#if TS_CAPACITY <= 32
#if TS_RANKS == 4 && TS_CAPACITY == 32
constexpr int kColumnGroups = 2;
#elif TS_RANKS == 8 && TS_CAPACITY == 4
constexpr int kColumnGroups = 16;
struct Handoff {
  int first, extra, free, workers;
};
__device__ __forceinline__ Handoff plan_handoff(int nt) {
  constexpr int G = kColumnGroups;
  const int n = gridDim.x, b = blockIdx.x, g = b % G, slot = b / G;
  const int tail = nt * 16 % n;
  const int workers = (n + G - 1 - g) / G;
  const int cut = (tail + G - 1 - g) / G;
  const int free = workers - cut;
  const int extra = tail ? free * 4 : 0;
  const int first = b < tail ? extra + free + slot : slot - cut;
  return {first * G + g, extra * G, free * G, workers * G};
}
#elif TS_RANKS == 8 && TS_CAPACITY == 8
constexpr int kColumnGroups = 8;
struct Handoff {
  int first, extra, free, workers;
};
__device__ __forceinline__ Handoff plan_handoff(int nt) {
  constexpr int G = kColumnGroups;
  const int n = gridDim.x, b = blockIdx.x, g = b % G, slot = b / G;
  const int tail = nt * 16 % n;
  const int workers = (n + G - 1 - g) / G;
  const int cut = (tail + G - 1 - g) / G;
  const int free = workers - cut;
  const int extra = tail ? free * 3 : 0;
  const int first = b < tail ? extra + free + slot : slot - cut;
  return {first * G + g, extra * G, free * G, workers * G};
}
#elif (TS_RANKS == 4 && TS_CAPACITY == 4) ||                                   \
    (TS_RANKS == 8 && TS_CAPACITY == 32)
constexpr int kColumnGroups = 4;
#elif TS_CAPACITY == 16
constexpr int kColumnGroups = 2;
struct Handoff {
  int first, extra, free, workers;
};
__device__ __forceinline__ Handoff plan_handoff(int nt) {
  constexpr int G = kColumnGroups;
  const int n = gridDim.x, b = blockIdx.x, g = b % G, slot = b / G;
  const int tail = nt * 16 % n;
  const int workers = (n + G - 1 - g) / G;
  const int cut = (tail + G - 1 - g) / G;
  const int free = workers - cut;
  const int extra = tail ? free * 4 : 0;
  const int first = b < tail ? extra + free + slot : slot - cut;
  return {first * G + g, extra * G, free * G, workers * G};
}
#else
constexpr int kColumnGroups = 8;
#endif
__device__ __forceinline__ int permute_column(int job) {
  constexpr int C = 32 / kColumnGroups;
  return job % kColumnGroups * C + job / kColumnGroups % C;
}
#if TS_RANKS == 8 && TS_CAPACITY == 8
template <int SelectB = 0>
__device__ __forceinline__ void mma_fragment(float (&d)[8], const U32 (&a)[4],
                                             const U32 (&b)[4], U32 sa,
                                             U32 sb) {
  asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},{%12,%13,%14,%15},"
               "{%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17},%18,%19,0;"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
                 "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(sa), "r"(sb), "r"(0u),
                 "r"(U32(SelectB)));
}
__device__ __forceinline__ U32 fragment_offset(int row, int lane) {
  return U32(row * 128 + (((row & 7) ^ ((lane >> 3) & 1)) * 16));
}
__device__ __forceinline__ void load_matrix(U32 addr, U32 (&v)[4]) {
  asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, "
               "%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(addr)
               : "memory");
}
struct Fragment {
  U32 a[4], b[4][4], sa, sb;
};
__device__ __forceinline__ void read_fragment(Fragment &f, int k, U32 xa,
                                              U32 wa, U32 xo, U32 wo,
                                              uint64_t lo, uint64_t hi, U32 ws,
                                              U32 bias) {
  load_matrix(xa + (xo ^ U32(k * 32)), f.a);
  U32 tmp = f.a[1];
  f.a[1] = f.a[2];
  f.a[2] = tmp;
  const U32 x = U32(lo >> (32 * (k / 2))), y = U32(hi >> (32 * (k / 2)));
  const U32 sel = (k & 1) ? 0x7632u : 0x5410u;
  asm("ppu.prmt.b32 %0, %1, %2, %3;" : "=r"(f.sa) : "r"(x), "r"(y), "r"(sel));
  const U32 packed_scale = (ws >> (8 * k)) & 255u;
  const U32 atom_lo = (packed_scale * 0x1001u) & 0x000f000fu;
  f.sb = bias + ((atom_lo * 0x41u) & 0x03030303u);
#pragma unroll
  for (int n = 0; n < 4; ++n)
    load_matrix(wa + (wo ^ U32(k * 32)) + n * 2048, f.b[n]);
}
__device__ __forceinline__ void apply_fragment(float (&acc)[4][8],
                                               const Fragment &f) {
  mma_fragment<0>(acc[0], f.a, f.b[0], f.sa, f.sb);
  mma_fragment<1>(acc[1], f.a, f.b[1], f.sa, f.sb);
  mma_fragment<2>(acc[2], f.a, f.b[2], f.sa, f.sb);
  mma_fragment<3>(acc[3], f.a, f.b[3], f.sa, f.sb);
}
constexpr int kBands = (kTileRows + 7) / 8;
__device__ __forceinline__ void prefetch_fragment(DecodeStage<256> &stage,
                                                  const Args &a,
                                                  const int (&off)[kBands],
                                                  int live, int step) {
  const int tid = threadIdx.x, v = tid % 8;
#pragma unroll
  for (int b = 0; b < kBands; ++b) {
    const int r = tid / 8 + b * 8;
    if (r < live) {
      const U32 *src = a.recv + off[b];
      copy_decode_operand_async<16>(&stage.x[r][(v ^ (r & 7)) * 4],
                                    src + step * 32 + v * 4);
      if (!v)
        copy_decode_operand_async<8>(
            stage.xs[r],
            reinterpret_cast<const uint16_t *>(src + PACKED) + step * 4);
    }
  }
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
#elif TS_RANKS == 8 &&                                                         \
    (TS_CAPACITY == 4 || TS_CAPACITY == 16 || TS_CAPACITY == 32)
template <int SelectB = 0>
__device__ __forceinline__ void mma_fragment(float (&d)[8], const U32 (&a)[4],
                                             const U32 (&b)[4], U32 sa,
                                             U32 sb) {
  asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},{%12,%13,%14,%15},"
               "{%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17},%18,%19,0;"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
                 "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(sa), "r"(sb), "r"(0u),
                 "r"(U32(SelectB)));
}
__device__ __forceinline__ U32 fragment_offset(int row, int lane) {
  return U32(row * 128 + (((row & 7) ^ ((lane >> 3) & 1)) * 16));
}
__device__ __forceinline__ void load_matrix(U32 addr, U32 (&v)[4]) {
  asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, "
               "%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(addr)
               : "memory");
}
struct Fragment {
  U32 a[4], b[4][4], sa, sb;
};
__device__ __forceinline__ void read_fragment(Fragment &f, int k, U32 xa,
                                              U32 wa, U32 xo, U32 wo,
                                              uint64_t lo, uint64_t hi, U32 ws,
                                              U32 bias) {
  load_matrix(xa + (xo ^ U32(k * 32)), f.a);
  U32 tmp = f.a[1];
  f.a[1] = f.a[2];
  f.a[2] = tmp;
  const U32 x = U32(lo >> (32 * (k / 2))), y = U32(hi >> (32 * (k / 2)));
  const U32 sel = (k & 1) ? 0x7632u : 0x5410u;
  asm("ppu.prmt.b32 %0, %1, %2, %3;" : "=r"(f.sa) : "r"(x), "r"(y), "r"(sel));
  f.sb = bias + ((ws >> (2 * k)) & 0x03030303u);
#pragma unroll
  for (int n = 0; n < 4; ++n)
    load_matrix(wa + (wo ^ U32(k * 32)) + n * 2048, f.b[n]);
}
__device__ __forceinline__ void apply_fragment(float (&acc)[4][8],
                                               const Fragment &f) {
  mma_fragment<0>(acc[0], f.a, f.b[0], f.sa, f.sb);
  mma_fragment<1>(acc[1], f.a, f.b[1], f.sa, f.sb);
  mma_fragment<2>(acc[2], f.a, f.b[2], f.sa, f.sb);
  mma_fragment<3>(acc[3], f.a, f.b[3], f.sa, f.sb);
}
constexpr int kBands = (kTileRows + 7) / 8;
__device__ __forceinline__ void prefetch_fragment(DecodeStage<256> &stage,
                                                  const Args &a,
                                                  const int (&off)[kBands],
                                                  int live, int step) {
  const int tid = threadIdx.x, v = tid % 8;
#pragma unroll
  for (int b = 0; b < kBands; ++b) {
    const int r = tid / 8 + b * 8;
    if (r < live) {
      const U32 *src = a.recv + off[b];
      copy_decode_operand_async<16>(&stage.x[r][(v ^ (r & 7)) * 4],
                                    src + step * 32 + v * 4);
      if (!v)
        copy_decode_operand_async<8>(
            stage.xs[r],
            reinterpret_cast<const uint16_t *>(src + PACKED) + step * 4);
    }
  }
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
#elif TS_CAPACITY <= 2
template <int SelectB = 0>
__device__ __forceinline__ void mma_fragment(float (&d)[8], const U32 (&a)[4],
                                             const U32 (&b)[4], U32 sa,
                                             U32 sb) {
  asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},{%12,%13,%14,%15},"
               "{%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17},%18,%19,0;"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]),
                 "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(sa), "r"(sb), "r"(0u),
                 "r"(U32(SelectB)));
}
__device__ __forceinline__ U32 fragment_offset(int row, int lane) {
  return U32(row * 128 + (((row & 7) ^ ((lane >> 3) & 1)) * 16));
}
__device__ __forceinline__ void load_matrix(U32 addr, U32 (&v)[4]) {
  asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, "
               "%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(addr)
               : "memory");
}
struct Fragment {
  U32 a[4], b[4][4], sa, sb;
};
__device__ __forceinline__ void read_fragment(Fragment &f, int k, U32 xa,
                                              U32 wa, U32 xo, U32 wo,
                                              uint64_t lo, uint64_t hi,
                                              const uint8_t *ws, U32 bias) {
  load_matrix(xa + (xo ^ U32(k * 32)), f.a);
  U32 tmp = f.a[1];
  f.a[1] = f.a[2];
  f.a[2] = tmp;
  const U32 x = U32(lo >> (32 * (k / 2))), y = U32(hi >> (32 * (k / 2)));
  const U32 sel = (k & 1) ? 0x7632u : 0x5410u;
  asm("ppu.prmt.b32 %0, %1, %2, %3;" : "=r"(f.sa) : "r"(x), "r"(y), "r"(sel));
  const U32 nib = (U32(ws[64 * k]) * 0x1001u) & 0x000f000fu;
  f.sb = bias + ((nib * 0x41u) & 0x03030303u);
#pragma unroll
  for (int n = 0; n < 4; ++n)
    load_matrix(wa + (wo ^ U32(k * 32)) + n * 2048, f.b[n]);
}
__device__ __forceinline__ void apply_fragment(float (&acc)[4][8],
                                               const Fragment &f) {
  mma_fragment<0>(acc[0], f.a, f.b[0], f.sa, f.sb);
  mma_fragment<1>(acc[1], f.a, f.b[1], f.sa, f.sb);
  mma_fragment<2>(acc[2], f.a, f.b[2], f.sa, f.sb);
  mma_fragment<3>(acc[3], f.a, f.b[3], f.sa, f.sb);
}
constexpr int kBands = (kTileRows + 7) / 8;
__device__ __forceinline__ void prefetch_fragment(DecodeStage<256> &stage,
                                                  const Args &a,
                                                  const int (&off)[kBands],
                                                  int live, int step) {
  const int tid = threadIdx.x, v = tid % 8;
#pragma unroll
  for (int b = 0; b < kBands; ++b) {
    const int r = tid / 8 + b * 8;
    if (r < live) {
      const U32 *src = a.recv + off[b];
      copy_decode_operand_async<16>(&stage.x[r][(v ^ (r & 7)) * 4],
                                    src + step * 32 + v * 4);
      if (!v)
        copy_decode_operand_async<8>(
            stage.xs[r],
            reinterpret_cast<const uint16_t *>(src + PACKED) + step * 4);
    }
  }
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
#endif
#endif
