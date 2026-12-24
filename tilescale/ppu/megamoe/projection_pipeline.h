#pragma once
// One warp owns 64 raw output columns, or one 32-value SwiGLU scale group.
// Both K dimensions are divisible by the 256- and 128-element decode steps.
constexpr int DECODE_ROWS = 16, DECODE_COLS = 256, DECODE_K = 256;

template <int KBlock> struct DecodeStage {
  alignas(16) U32 x[DECODE_ROWS][KBlock / 8];
  alignas(128) U32 w[DECODE_COLS][KBlock / 8];
  alignas(16) uint16_t ws[KBlock / 64][DECODE_COLS];
  alignas(8) uint16_t xs[DECODE_ROWS][KBlock / 64];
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
  // The 64-byte AIU swizzle advances the XOR bank every two rows.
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

// Weight panels use the SDK's 128B swizzle. The physical row pitches
// below are the original RSInfer FP4 byte strides, with no weight repack.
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
