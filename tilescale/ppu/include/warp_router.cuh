#pragma once
namespace tl {
__device__ __forceinline__ float router_bf16_lane(unsigned pair, unsigned high) {
  return __uint_as_float(high ? pair & 0xffff0000u : pair << 16);
}

// Each warp owns four expert rows and reuses four token fragments across them.
template <int K, int Split, bool Compensate>
__device__ __forceinline__ void warp_router_tile(
    const void* input, const void* weights, int panel, int split,
    float*, float* logits, int pitch) {
  static_assert(Split % 256 == 0, "incomplete vector tile");
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const auto* x = static_cast<const uint4*>(input);
  const auto* w = static_cast<const uint4*>(weights);
  const unsigned first = split*(Split/8) + lane;
  float acc[4][4] = {};
  float errors[4][4] = {};
  #pragma unroll 1
  for (int tile = 0; tile < Split/256; ++tile) {
    uint4 acts[4], rows[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      acts[i] = x[i*(K/8) + first + tile*32];
      rows[i] = w[(panel*16 + warp*4 + i)*(K/8) + first + tile*32];
    }
    #pragma unroll
    for (int tok = 0; tok < 4; ++tok) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        float block = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float a = router_bf16_lane(reinterpret_cast<const unsigned*>(&acts[tok])[j/2], j%2);
          const float b = router_bf16_lane(reinterpret_cast<const unsigned*>(&rows[r])[j/2], j%2);
          block = __fmaf_rn(a, b, block);
        }
        if (Compensate) {
          const float old = acc[tok][r];
          const float next = __fadd_rn(old, block), bp = __fsub_rn(next, old);
          errors[tok][r] += __fadd_rn(__fsub_rn(old,__fsub_rn(next,bp)),__fsub_rn(block,bp));
          acc[tok][r] = next;
        } else {
          acc[tok][r] += block;
        }
      }
    }
  }
  #pragma unroll
  for (int tok = 0; tok < 4; ++tok) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      float sum = acc[tok][r], err = 0.f;
      if (Compensate) err = errors[tok][r];
      #pragma unroll
      for (int step = 16; step; step >>= 1) {
        const float part = __shfl_xor_sync(0xffffffffu, sum, step);
        const float next = __fadd_rn(sum, part);
        if (Compensate) {
          const float bp = __fsub_rn(next, sum);
          err += __shfl_xor_sync(0xffffffffu, err, step);
          err += __fadd_rn(__fsub_rn(sum,__fsub_rn(next,bp)),__fsub_rn(part,bp));
        }
        sum = next;
      }
      if (!lane) stg_f32_cg(logits + (split*4 + tok)*pitch + panel*16 + warp*4 + r, sum+err);
    }
  }
}
}
