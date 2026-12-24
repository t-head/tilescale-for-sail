#pragma once
constexpr int THREADS = 128, WARPS = THREADS / 32;
constexpr int RETURN_JOBS = R * (H / 128);

constexpr int PEER_OFFSET_BITS = 23;
constexpr int PEER_OFFSET_MASK = (1 << PEER_OFFSET_BITS) - 1;

struct DecodeState {
  int next_dispatch;
  int dispatched;
  int next_fc2;
  int fc2_done;
  int next_output;
  int next_fc1;
};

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
  DecodeState *decode_state;
  int capacity, tokens, rank, peer_dispatch, direct_fc2, dma_dispatch;
};

__device__ __host__ __forceinline__ bool use_fused_decode(const Args &a) {
  return a.peer_dispatch && a.direct_fc2 && a.capacity == 1;
}

__device__ __host__ __forceinline__ bool use_fused_dispatch(const Args &a) {
  return a.peer_dispatch && a.direct_fc2 &&
         (a.capacity == 1 || a.capacity == 4);
}

__device__ __forceinline__ bool use_double_packets(const Args &a) {
  return a.peer_dispatch && a.direct_fc2 &&
         (a.capacity == 1 || a.capacity >= 4);
}

__device__ __forceinline__ uint8_t fp4pair(float hi, float lo) {
  uint8_t result;
  asm("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;"
      : "=c"(result)
      : "f"(hi), "f"(lo));
  return result;
}

__device__ __forceinline__ U32 warp_max(float value) {
  return __reduce_max_sync(0xffffffff, __float_as_uint(fabsf(value)));
}

__device__ __forceinline__ void quant_group(float v, unsigned exponent,
                                            uint8_t *dst) {
  const int lane = threadIdx.x % 32;
  float scaled = v * __uint_as_float((254u - exponent) << 23);
  float next = __shfl_down_sync(0xffffffff, scaled, 1);
  if (!(lane & 1))
    dst[lane / 2] = fp4pair(next, scaled);
}
