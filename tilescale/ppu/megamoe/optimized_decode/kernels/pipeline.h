#pragma once

// Shared memory stages and asynchronous FP4 panel loads for the two
// projections.

#if TS_CAPACITY == 128
constexpr int DECODE_ROWS = 16, DECODE_COLS = 256, DECODE_K = 256;
#else
constexpr int DECODE_ROWS = 16, DECODE_COLS = 128, DECODE_K = 256;
#endif
template <int KBlock> struct DecodeStage {
#if TS_RANKS == 4 && TS_CAPACITY == 64
  alignas(16) U32 x[14][KBlock / 8];
  alignas(128) U32 w[DECODE_COLS][KBlock / 8];
  alignas(16) uint16_t ws[KBlock / 64][DECODE_COLS / 4];
  alignas(8) uint16_t xs[14][KBlock / 64];
#elif TS_RANKS == 8 && TS_CAPACITY == 64
  alignas(16) U32 x[24][KBlock / 8];
  alignas(128) U32 w[DECODE_COLS][KBlock / 8];
  alignas(16) uint16_t ws[KBlock / 64][DECODE_COLS / 4];
  alignas(8) uint16_t xs[24][KBlock / 64];
#elif TS_CAPACITY == 128
  alignas(16) U32 x[32][KBlock / 8];
  alignas(128) U32 w[DECODE_COLS][KBlock / 8];
  alignas(16) uint16_t ws[KBlock / 64][DECODE_COLS / 4];
  alignas(8) uint16_t xs[32][KBlock / 64];
#elif TS_CAPACITY >= 16 && TS_CAPACITY <= 32
  alignas(16) U32 x[12][KBlock / 8];
  alignas(128) U32 w[DECODE_COLS][KBlock / 8];
  alignas(16) uint16_t ws[KBlock / 64][DECODE_COLS / 4];
  alignas(8) uint16_t xs[12][KBlock / 64];
#else
  alignas(16) U32 x[8][KBlock / 8];
  alignas(128) U32 w[DECODE_COLS][KBlock / 8];
  alignas(16) uint16_t ws[KBlock / 64][DECODE_COLS / 4];
  alignas(8) uint16_t xs[8][KBlock / 64];
#endif
};
template <int Bytes>
__device__ __forceinline__ void copy_decode_operand_async(void *dst,
                                                          const void *src) {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16);
  const auto address = static_cast<U32>(__cvta_generic_to_shared(dst));
  if constexpr (Bytes == 16) {
    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(address),
                 "l"(src)
                 : "memory");
  } else if constexpr (Bytes == 8) {
    asm volatile("ppu.cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(address),
                 "l"(src)
                 : "memory");
  } else {
    asm volatile("ppu.cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(address),
                 "l"(src)
                 : "memory");
  }
}
template <int Pending> __device__ __forceinline__ void wait_for_stage() {
  if constexpr (Pending == 0) {
    asm volatile("ppu.cp.async.wait_all;" ::: "memory");
  } else {
    asm volatile("ppu.cp.async.wait_group %0;" ::"n"(Pending) : "memory");
  }
}
template <int KBlock = DECODE_K, bool NativeSwizzle = false, int Rows>
__device__ __forceinline__ const U32 *
decode_fragment_ptr(const U32 (&src)[Rows][KBlock / 8], int atom, int katom,
                    int lane, int live = Rows) {
  const int logical_row = atom * 16 + (lane % 8) * 2 + lane / 16;
  const int row = logical_row < live ? logical_row : 0;
  const int vector = katom * 2 + lane / 8 % 2;
  const int bank = NativeSwizzle && KBlock == 128 ? row / 2 : row;
  return &src[row][(vector ^ (bank % (KBlock / 32))) * 4];
}
__device__ __forceinline__ void load_decode_fragment(const U32 *src,
                                                     U32 (&reg)[4]) {
  const auto address = static_cast<U32>(__cvta_generic_to_shared(src));
  asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, "
               "%3}, [%4];"
               : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
               : "r"(address));
}
template <int Rows = 32, bool Streaming = false>
__device__ __forceinline__ void async_weight_panel(void *dst, const void *src,
                                                   uint64_t pitch) {
  const auto address = static_cast<U32>(__cvta_generic_to_shared(dst));
  const U32 cols = 128, rows = Rows, plane_count = 1, zero = 0;
  const uint64_t plane_pitch = rows * pitch;
  if constexpr (Streaming) {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.cs.LLC::128B.2d.tile.padz."
        "swzl.b8 "
        "[%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %7;" ::"r"(
            address),
        "l"(src), "r"(cols), "r"(rows), "r"(plane_count), "l"(pitch),
        "l"(plane_pitch), "r"(zero)
        : "memory");
    return;
  }
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl."
      "b8 "
      "[%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %7;" ::"r"(
          address),
      "l"(src), "r"(cols), "r"(rows), "r"(plane_count), "l"(pitch),
      "l"(plane_pitch), "r"(zero)
      : "memory");
}
