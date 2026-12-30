#pragma once

// Kernel ABI shared with runtime.py. The inline peer table is used only by EP8
// at capacity 8.

constexpr int THREADS = 128, WARPS = THREADS / 32, RETURN_JOBS = R * (H / 128);
struct Args {
  const BF *x;
  const int64_t *ids;
  const float *weights;
  const U32 *w1, *w2;
  const uint16_t *s1, *s2;
  int *taken;
  U32 *send, *recv;
  int *counts, *offset, *tiles, *ordinal, *row_token, *row_slot;
  float *fc1;
  U32 *act;
  uint16_t *asc;
  BF *fc2;
  float *partial;
  uint64_t *peers;
  BF *out;
  int *source_slot;
  void *decode_state;
  int capacity, tokens, rank, peer_dispatch, direct_fc2, dma_dispatch;
  U32 base1, base2;
#if TS_RANKS == 8 && TS_CAPACITY == 8
  uint64_t inline_peers[R];
#endif
};
__device__ __forceinline__ uint8_t fp4pair(float hi, float lo) {
  uint8_t result;
  asm("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;"
      : "=c"(result)
      : "f"(hi), "f"(lo));
  return result;
}
