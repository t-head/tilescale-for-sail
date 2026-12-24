#pragma once
#include <stdint.h>

namespace tl {
// Launch from a participating warp. The caller owns commit and wait ordering.
template <int Cols, int Rows>
static __device__ __forceinline__ void
copy_2d_linear_b16(void *dst, const void *src, uint64_t pitch) {
  const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  constexpr uint32_t cols = Cols, rows = Rows, one = 1, zero = 0;
  const uint64_t plane_pitch = rows * pitch;
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
      "[%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %4;" ::"r"(
          address),
      "l"(src), "r"(cols), "r"(rows), "r"(one), "l"(pitch), "l"(plane_pitch),
      "r"(zero)
      : "memory");
}

// Transpose four words across each group of four adjacent lanes.
// Call with all lanes active. Lane i receives word i from each lane in its
// group.
static __device__ __forceinline__ uint4 transpose_warp_words_4x4(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int lane) {
  const bool bit0 = lane & 1, bit1 = lane & 2;
  const uint32_t x0 = __shfl_xor_sync(0xffffffff, bit0 ? w0 : w1, 1);
  const uint32_t x1 = __shfl_xor_sync(0xffffffff, bit0 ? w2 : w3, 1);
  w0 = bit0 ? x0 : w0;
  w1 = bit0 ? w1 : x0;
  w2 = bit0 ? x1 : w2;
  w3 = bit0 ? w3 : x1;
  const uint32_t y0 = __shfl_xor_sync(0xffffffff, bit1 ? w0 : w2, 2);
  const uint32_t y1 = __shfl_xor_sync(0xffffffff, bit1 ? w1 : w3, 2);
  return {bit1 ? y0 : w0, bit1 ? y1 : w1, bit1 ? w2 : y0, bit1 ? w3 : y1};
}
} // namespace tl
