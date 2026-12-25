// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// EP32 paired scale planes. Each K128 stage carries the offsets for two
// K64 steps. The low and high nibbles are decoded at the corresponding MMA.
#include <tl_templates/ppu/copy.h>
#include <tl_templates/ppu/hggc_fp4.h>
#include <tl_templates/ppu/ldsm.h>

namespace dynflex {

// EP32 K128 matrix data. LLC hints are expressed in bytes.
// SMEM addresses are byte offsets here (unlike swizzled ldmatrix).
template <int Operand>
static __device__ __forceinline__ void stage(void *dst, const void *src,
                                             unsigned pitch, unsigned rows,
                                             unsigned height, int x, int y) {
  const unsigned d = unsigned(__cvta_generic_to_shared(dst));
  const uint64_t px = pitch, plane = px * rows;
#define LOAD_PANEL(Hint)                                                       \
  asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile" Hint       \
               ".padz.swzl.b8 [%0], [%1], {%2, %3, %4}, {%5, %6, %7}, "        \
               "{%8, %9}, {%10, %11, %12}, %13;"                               \
               :                                                               \
               : "r"(d), "l"(src), "r"(pitch), "r"(rows), "r"(1), "r"(64),     \
                 "r"(height), "r"(1), "l"(px), "l"(plane), "r"(x), "r"(y),     \
                 "r"(0), "r"(1));
  if constexpr (Operand == 0) {
    LOAD_PANEL("");
  } else if constexpr (Operand == 1) {
    LOAD_PANEL(".rt.LLC::128B");
  } else {
    LOAD_PANEL(".LLC::128B");
  }
#undef LOAD_PANEL
}

template <int Pending> static __device__ __forceinline__ void ts_stage_wait() {
  tl::cp_async_wait<Pending>();
  __syncthreads();
}

// Pack eight words per lane, transposing each 4x4 region. An entire
// plane still contains exactly 32 words; the output address is unchanged.
static __device__ __forceinline__ int ep32_transposed(int lane) {
  return (lane & 16) | ((lane & 3) << 2) | ((lane & 12) >> 2);
}
static __device__ __forceinline__ void ep32_pack_row(unsigned *out,
                                                     const float *x) {
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const float *z = x + 16 * q;
    unsigned w0 = ppu_pack_bf16x2(z[0], z[1]);
    unsigned w1 = ppu_pack_bf16x2(z[4], z[5]);
    unsigned w2 = ppu_pack_bf16x2(z[8], z[9]);
    unsigned w3 = ppu_pack_bf16x2(z[12], z[13]);
    unsigned p = unsigned(__cvta_generic_to_shared(out + 16 * q));
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "r"(p), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
                 : "memory");
  }
}
static __device__ __forceinline__ void ep32_send4(uint64_t tag,
                                                  const unsigned *plane) {
  int lane = threadIdx.x & 31;
  const unsigned *p = plane + ep32_transposed(lane);
  uint4 val = make_uint4(p[0], p[32], p[64], p[96]);
  uint4 *dst = reinterpret_cast<uint4 *>(tag & ~1ull) + lane;
  if (tag & 1)
    __ppu_global_store_bulk_b32x4(dst, val);
  else
    __ppu_remote_store_bulk_ncp_b32x4(dst, val);
}
// PPU 1.5 inline PTX extension, EP32, one K64 slice at a time.
// A panel: M x 64 packed bytes. B panel: 256 or 128 x 64 packed bytes.
// No partial sums or regrouping of K. Each thread owns eight FP32 results per
// MMA.
template <int R, int M, bool Packed = false> struct EP32Asm {
  static constexpr bool Pair = M != 64;
  static constexpr int Pitch = Pair ? (M + 128) * 64 : 20480;
  static constexpr int ScaleBase = Pair ? (M == 96 ? 57344 : 49152) : 61440;
  static constexpr int ScalePitch = Pair ? 1024 : 1280;
  static constexpr int Frags = R / 16;
  static_assert((R == 16 || R == 32 || R == 48 || R == 64) &&
                (!Pair || 2 * R == M));
  unsigned origin;
  unsigned a[Frags][4], b[4][4], sa, sb;
  __device__ __forceinline__ int wm() const {
    return Pair ? __ppu_read_firstlane(int(threadIdx.x) >> 6) : 0;
  }
  __device__ __forceinline__ int wn() const {
    return __ppu_read_firstlane((int(threadIdx.x) >> 5) & (Pair ? 1 : 3));
  }
  __device__ __forceinline__ void scales(char *base, int slot, int half,
                                         unsigned &x, unsigned &y) const {
    const unsigned addr = unsigned(__cvta_generic_to_shared(base)) + ScaleBase +
                          slot * ScalePitch + (threadIdx.x & 7) * 16;
    unsigned u = addr + wm() * 128 + half * (Pair ? 256 : 128);
    unsigned v = addr + wn() * 128 + (Pair ? 512 : 256) +
                 (Packed ? 0 : half) * (Pair ? 256 : 512);
    // Lanes 0..7 select A, 8..15 select B.
    unsigned p = (threadIdx.x & 8) ? v : u;
    asm volatile("ppu.tc02.ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 "
                 "{%0,%1}, [%2];"
                 : "=r"(x), "=r"(y)
                 : "r"(p));
    if constexpr (Packed)
      y = ((y >> (half * 4)) & 0x0f0f0f0fu) + origin;
  }
  template <bool B>
  __device__ __forceinline__ void tile(unsigned *out, unsigned addr) const {
    // The swizzled bulk load takes a shared address in 16-byte units.
    asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.shared.b16 "
                 "{%0,%1,%2,%3}, [%4], %5, %6, %7;"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "r"(addr), "r"(B ? 32 : 1), "r"(B ? 1 : 32), "r"(1));
  }
  __device__ __forceinline__ void mac(float *d, int i, int j) const {
    // Tie accumulator inputs to outputs for register reuse.
    asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, "
                 "{%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, "
                 "{%16,%17}, %18, %19, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
                   "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]),
                   "r"(b[j][0]), "r"(b[j][1]), "r"(b[j][2]), "r"(b[j][3]),
                   "r"(sa), "r"(sb), "r"(i), "r"(j));
  }
  __device__ __forceinline__ void prefetch(char *base, int slot, int k) {
    scales(base, slot, k, sa, sb);
    unsigned p = unsigned(__cvta_generic_to_shared(base)) / 16 +
                 slot * (Pitch / 16) + k * 2;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      if (i < Frags)
        tile<false>(a[i], p + wm() * R * 4 + i * 64);
      tile<true>(b[i], p + M * 4 + wn() * 256 + i * 64);
    }
  }
  template <bool More>
  __device__ __forceinline__ void advance(float *c, char *base, int slot,
                                          int k) {
    unsigned p = unsigned(__cvta_generic_to_shared(base)) / 16 +
                 slot * (Pitch / 16) + k * 2;
    unsigned ap = p + wm() * R * 4, bp = p + M * 4 + wn() * 256;
    // Fetch the next B fragment before consuming the current column.
    // Do not clobber the old B registers until their last MMA is issued.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned next_b[4];
      if constexpr (More)
        tile<true>(next_b, bp + j * 64);
#pragma unroll
      for (int t = 0; t < Frags; ++t) {
        const int i = (j & 1) ? Frags - 1 - t : t;
        mac(c + 32 * i + 8 * j, i, j);
        if (More && j == 3)
          tile<false>(a[i], ap + i * 64);
      }
      if constexpr (More) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
          b[j][r] = next_b[r];
      }
    }
    // The old scales are dead after the fourth column.
    if constexpr (More)
      scales(base, slot, k, sa, sb);
  }
};

template <int Rows, int M, int N, bool Packed>
static __device__ __forceinline__ void
issue(char *sm, const void *a, const void *w, const void *sa, const void *sw,
      int m, int e, int col, int row, int p, int slot, int valid) {
  using Fragment = EP32Asm<Rows, M, Packed>;
  constexpr bool Pair = Fragment::Pair;
  constexpr int cols = Pair ? 64 : 128;
  char *aa = sm + slot * Fragment::Pitch;
  char *bb = aa + M * 64;
  auto *asf = reinterpret_cast<uint16_t *>(sm + Fragment::ScaleBase +
                                           slot * Fragment::ScalePitch);
  auto *bsf = asf + (Pair ? 256 : 128);
  int height = __ppu_read_firstlane(valid);
  int tx = threadIdx.x;
  int warp = __ppu_read_firstlane(tx / 32);
  if (warp == 0)
    stage<0>(aa, a, 1280, m, height, p * 64, row);
  if (warp == 1 || warp == 2) {
    int localcol = (warp - 1) * cols;
    auto dst = static_cast<char *>(bb) + localcol * 64;
    const auto *ptr = static_cast<const char *>(w) + (long long)e * N * 1280;
    if constexpr (N == 5120) {
      constexpr int rows = FC1_WEIGHT_TILE_ROWS;
      const auto *base = ptr + ((col + localcol) / rows) * rows * 1280;
      // Collapse the panel dimension into the row coordinate.
      stage<1>(dst, base, 64, rows * 20, cols, 0,
               p * rows + (col + localcol) % rows);
    } else {
      const unsigned pitch = p < 3 ? 192 : 1088;
      stage<2>(dst, ptr + (p < 3 ? 0 : N * 192), pitch, N, cols,
               (p < 3 ? p : p - 3) * 64, col + localcol);
    }
  }
  // Warp 0 acquired the producer's counter. Other warps may load B
  // immediately but must not access A before the first stage barrier.
  constexpr int height_tiles = Pair ? M : Rows;
  constexpr int groups = height_tiles / 8;
  constexpr int width = Pair ? groups / 2 : groups;
  if (tx < 2 * groups) {
    int r = row + (tx % groups) * 8, k = p * 2 + tx / groups;
    int offset = N == 5120 ? ts_scale_index(r, k) : ts_mid_index(r, k);
    tl::cp_async_gs<16>(asf + (tx % width) * 8 + (tx / width) * 64,
                        static_cast<const uint16_t *>(sa) + offset);
  }
  constexpr int loads = cols / 4;
  const auto *bs = static_cast<const uint16_t *>(sw);
  if constexpr (Packed) {
    int lane = tx - (N == 5120 ? 32 : 96);
    if (unsigned(lane) < loads)
      tl::cp_async_gs<16>(bsf + lane * 8,
                          bs + (e * 20 + p) * N + col + lane * 8);
  } else {
    int lane = tx - (Pair ? 32 : 0);
    if (unsigned(lane) < 2 * loads)
      tl::cp_async_gs<16>(bsf + lane * 8,
                          bs + (e * 40 + p * 2 + lane / loads) * N + col +
                              (lane % loads) * 8);
  }
  tl::cp_async_commit();
}

template <int Rows, int M, int N, bool Packed>
static __device__ __forceinline__ void
project(char *sm, const void *a, const void *w, const void *sa, const void *sw,
        int m, int e, int col, int row, int valid, unsigned origin,
        unsigned char *mid, uint16_t *ms, const uint64_t *tags,
        uint64_t output) {
  constexpr int Stages = M == 96 ? 4 : 3, Steps = 20;
  constexpr bool Down = N == 2560, Pair = M != 64;
  auto load = [&](int p, int sl) {
    issue<Rows, M, N, Packed>(sm, a, w, sa, sw, m, e, col, row, p, sl, valid);
  };
#pragma unroll
  for (int p = 0; p < Stages; ++p)
    load(p, p);
  float c[Rows * 2] = {};
  EP32Asm<Rows, M, Packed> fragment;
  fragment.origin = origin * 0x01010101u;
  ts_stage_wait<Stages - 1>();
  uint64_t tag0 = 0;
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  if constexpr (Down) {
    const int j = warp + lane * 4;
    tag0 = tags[row + (j < valid ? j : 0)] + output + col * 2;
  }
  fragment.prefetch(sm, 0, 0);
  int stage = 0;
#pragma unroll 1
  for (int p = 0; p < Steps - 4; ++p) {
    const int slot = __ppu_read_firstlane(stage);
    const int nxt = (slot + 1 == Stages) ? 0 : slot + 1;
    stage = nxt;
    fragment.template advance<true>(c, sm, slot, 1);
    ts_stage_wait<Stages - 2>();
    if (p + Stages < Steps)
      load(p + Stages, slot);
    else
      tl::cp_async_commit();
    fragment.template advance<true>(c, sm, nxt, 0);
  }
#pragma unroll
  for (int p = Steps - 4; p < Steps; ++p) {
    fragment.template advance<true>(c, sm, p % Stages, 1);
    ts_stage_wait<Stages - 2>();
    if (p + Stages < Steps)
      load(p + Stages, p % Stages);
    else
      tl::cp_async_commit();
    if (p + 1 < Steps)
      fragment.template advance<true>(c, sm, (p + 1) % Stages, 0);
    else
      fragment.template advance<false>(c, sm, 0, 0);
  }
  tl::cp_async_wait<0>();
  constexpr int stride = Pair ? 68 : 132;
  const int wm = Pair ? warp / 2 : 0, wn = Pair ? warp % 2 : warp;
  auto *ret = reinterpret_cast<unsigned *>(sm + (Pair ? 0 : 20480));
  if constexpr (Down)
    __syncthreads();
#pragma unroll
  for (int i = 0; i < Rows / 8; ++i) {
    int r = wm * Rows + i * 8 + lane / 4;
    const float *part = c + (i / 2) * 32 + (i % 2) * 2;
    if constexpr (Down) {
      ep32_pack_row(ret + stride * r + wn * 32 + 4 * (lane & 3), part);
    } else {
      unsigned scale;
      unsigned packed = ts_gate_block(part, scale);
      if (r < valid) {
        reinterpret_cast<unsigned *>(
            mid)[(row + r) * 320 + col / 16 + wn * 4 + (lane & 3)] = packed;
        if (!(lane & 3))
          reinterpret_cast<unsigned char *>(
              ms)[col / 2 + 2 * ts_mid_index(row + r, wn / 2) + (wn & 1)] =
              scale;
      }
    }
  }
  if constexpr (Down) {
    __syncthreads();
#pragma unroll 1
    for (int j = warp; j < valid; j += 4) {
      uint64_t tag = __shfl_sync(0xffffffffu, unsigned(tag0), j / 4);
      tag |= uint64_t(__shfl_sync(0xffffffffu, unsigned(tag0 >> 32), j / 4))
             << 32;
      if constexpr (Pair) {
        const unsigned *p = ret + stride * j + ep32_transposed(lane);
        uint2 val = make_uint2(p[0], p[32]);
        auto *target = reinterpret_cast<uint2 *>(tag & ~1ull) + lane;
        if (tag & 1)
          __ppu_global_store_bulk_b32x2(target, val);
        else
          __ppu_remote_store_bulk_ncp_b32x2(target, val);
      } else
        ep32_send4(tag, ret + stride * j);
    }
  }
}

template <int N, bool Packed>
static __device__ __forceinline__ void
run_tile(char *sm, const void *a, const void *w, const void *sa, const void *sw,
         int m, int e, int col, int row, int valid, unsigned origin,
         unsigned char *mid, uint16_t *ms, const uint64_t *tags,
         uint64_t output) {
  if (valid <= 32)
    project<32, 64, N, Packed>(sm, a, w, sa, sw, m, e, col, row, valid, origin,
                               mid, ms, tags, output);
  else if (valid <= 48)
    project<48, 64, N, Packed>(sm, a, w, sa, sw, m, e, col, row, valid, origin,
                               mid, ms, tags, output);
  else if (valid <= 64)
    project<64, 64, N, Packed>(sm, a, w, sa, sw, m, e, col, row, valid, origin,
                               mid, ms, tags, output);
  else if (valid <= 96)
    project<48, 96, N, Packed>(sm, a, w, sa, sw, m, e, col, row, valid, origin,
                               mid, ms, tags, output);
  else
    project<64, 128, N, Packed>(sm, a, w, sa, sw, m, e, col, row, valid, origin,
                                mid, ms, tags, output);
}
} // namespace dynflex
