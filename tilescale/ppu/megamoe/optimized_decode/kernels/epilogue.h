#pragma once

// Apply SwiGLU and quantize the intermediate, or return the second projection
// to its source rank.

__device__ __forceinline__ void decode_swiglu(Args a, int row, int group,
                                              int lane,
                                              const float (&acc)[4][8], int p,
                                              bool active = true) {
  float v[4][2];
  float peak = 0.f;
#pragma unroll
  for (int atom = 0; atom < 4; ++atom) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int component = pair + 2 * p;
      const float g = fminf(TS_CLAMP, acc[atom][component]);
      const float u =
          fminf(TS_CLAMP, fmaxf(-TS_CLAMP, acc[atom][4 + component]));
      v[atom][pair] = __fdividef(g, 1.f + __expf(-g)) * u;
      peak = fmaxf(peak, fabsf(v[atom][pair]));
    }
  }
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
  const U32 exponent =
      ((max(__float_as_uint(peak), 0x2edbe6ffu) - 0x01400000u) + 0x007fffffu) >>
      23;
  const float scale = __uint_as_float((254u - exponent) << 23);
#if (TS_RANKS == 4 && TS_CAPACITY == 1) || (TS_RANKS == 8 && TS_CAPACITY == 2)
  U32 output_word = 0;
#pragma unroll
  for (int a = 0; a < 4; a++)
    output_word |= U32(fp4pair(v[a][1] * scale, v[a][0] * scale)) << (8 * a);
  const int low = lane & 3;
  U32 merged = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const U32 in = __shfl_sync(0xffffffff, output_word, (lane & ~3) + i);
    merged |= ((in >> (8 * low)) & 255) << (8 * i);
  }
  if (!active)
    return;
  if (!low)
    reinterpret_cast<uint8_t *>(a.asc)[row * (I / 32) + group] = exponent;
  a.act[row * (I / 8) + 4 * group + low] = merged;
#else
  if (!active)
    return;
  if (lane % 4 == 0)
    reinterpret_cast<uint8_t *>(a.asc)[row * (I / 32) + group] = exponent;
  auto *packed =
      reinterpret_cast<uint8_t *>(a.act) + row * (I / 2) + group * 16;
#pragma unroll
  for (int atom = 0; atom < 4; ++atom) {
    packed[atom * 4 + lane % 4] =
        fp4pair(v[atom][1] * scale, v[atom][0] * scale);
  }
#endif
}
__device__ __forceinline__ void
store_decode_fc2_peer(const Args &a, int row, int col0, int warp_col, int lane,
                      const float (&acc)[4][8], int p) {
  const int slot = a.source_slot[row];
  if (slot >= 0) {
    const int origin = slot / (a.capacity * TOP);
    const int origin_slot = slot % (a.capacity * TOP);
    auto *peer = reinterpret_cast<uint64_t *>(a.peers[origin]);
    auto *values = reinterpret_cast<BF *>(peer + 2 * RETURN_JOBS);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      BF *dst =
          values + origin_slot * H + col0 + warp_col + atom * 16 + lane % 4 * 4;
      U32 words[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const auto lo = TS_PPU_FLOAT2BF16(acc[atom][j + 2 * p]);
        const auto hi = TS_PPU_FLOAT2BF16(acc[atom][4 + j + 2 * p]);
        words[j] = U32(TS_PPU_BF16_AS_USHORT(lo)) |
                   (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
      }
      asm volatile("st.global.cg.v2.b32 [%0], {%1, %2};" ::"l"(dst),
                   "r"(words[0]), "r"(words[1])
                   : "memory");
    }
  }
}
#if TS_RANKS == 8 && TS_CAPACITY == 1
__device__ __forceinline__ int first_down_job(int nt) {
  const int n = gridDim.x, i = blockIdx.x;
  const int up = nt * 16;
  const int tail = up < n ? up : up % n;
  const int free = n - tail;
  const int first = nt * 32;
  const int small = first < n ? first : first % n;
  const int pos = i;
  constexpr int rot = 128;
  const int sum = pos + (rot < n ? rot : 0);
  return sum >= n ? sum - n : sum;
}
#elif TS_CAPACITY >= 64
template <int Cols>
__device__ __forceinline__ void
stage_fc2_fragment(uint4 *tile, int row, int warp_col, int lane,
                   const float (&acc)[4][8], int p) {
  constexpr int VectorsPerRow = Cols * sizeof(BF) / sizeof(uint4);
#pragma unroll
  for (int atom = 0; atom < 4; ++atom) {
    const int col = warp_col + atom * 16 + lane % 4 * 4;
    const int vector = (col / 8) ^ (row % VectorsPerRow);
    auto *dst = reinterpret_cast<uint2 *>(tile + row * VectorsPerRow + vector) +
                (col / 4) % 2;
    U32 words[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const auto lo = TS_PPU_FLOAT2BF16(acc[atom][j + 2 * p]);
      const auto hi = TS_PPU_FLOAT2BF16(acc[atom][4 + j + 2 * p]);
      words[j] = U32(TS_PPU_BF16_AS_USHORT(lo)) |
                 (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
    }
    *dst = {words[0], words[1]};
  }
}
template <int Cols, int Workers, bool PackedDestination>
__device__ __forceinline__ void store_staged_fc2(const Args &a,
                                                 const uint4 *tile, int row0,
                                                 int col0, int live) {
  constexpr int VectorsPerRow = Cols * sizeof(BF) / sizeof(uint4);
  for (int i = threadIdx.x; i < live * VectorsPerRow; i += Workers) {
    const int row = i / VectorsPerRow, vector = i % VectorsPerRow;
    {
      const auto *values = reinterpret_cast<const BF *>(
          reinterpret_cast<const uint64_t *>(a.source_slot)[row0 + row]);
      const uint4 v =
          tile[row * VectorsPerRow + (vector ^ (row % VectorsPerRow))];
      const BF *dst =
          values + (col0 / 1024) * (TOP * 1024) + col0 % 1024 + vector * 8;
      asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                   "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  }
}
#endif
