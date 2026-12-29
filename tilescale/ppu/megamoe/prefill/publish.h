#include <hggc_runtime.h>

#include <api_builtin.h>
#include <deep_gemm/impls/mega_moe_pre_dispatch.cuh>

#include <array>
#include <cstdint>

namespace input_stage {
namespace dg = deep_gemm;

using Buffer = dg::layout::SymBuffer<>;
using Signal = dg::layout::MegaMoESignals;
using BF = __ppu_bfloat16;
using BF2 = __ppu_bfloat162;
constexpr int ranks = INPUT_RANKS;
constexpr int capacity = INPUT_CAPACITY;
constexpr int experts_per_rank = INPUT_E_LOCAL;
constexpr int experts = experts_per_rank * ranks;
constexpr int k = 6;
constexpr int h = 5120;
constexpr int intermediate = 2304;
constexpr dg::layout::MegaMoEBufferLayout<false> bytes(ranks, experts, capacity,
                                                       k, h, intermediate);
template <int Width>
__device__ __forceinline__ void quantize(const BF *x, uint8_t *data,
                                         uint8_t *scales) {
  constexpr int vectors = Width / 8;
  int4 src[vectors];
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < vectors; ++i)
    src[i] = dg::tix::load_bf16x8<true>(x + tid * Width + 8 * i);

  BF2 val[Width / 2];
  BF2 peak[4];
#pragma unroll
  for (int j = 0; j < Width / 2; ++j) {
    val[j] = reinterpret_cast<const BF2 *>(src)[j];
    auto v = __habs2(val[j]);
    peak[j % 4] = j < 4 ? v : __hmax2(peak[j % 4], v);
  }
  BF2 p = __hmax2(__hmax2(peak[0], peak[1]), __hmax2(peak[2], peak[3]));
  BF maxval = __hmax(p.x, p.y);
#pragma unroll
  for (int stride = 1; stride < 32 / Width; stride *= 2)
    maxval = __hmax(maxval,
                    __shfl_xor_sync(0xffffffffu, maxval, stride, 32 / Width));
  BF multiplier;
  uint8_t exponent;
  dg::calculate_mxfp4_scales_bf16(maxval, multiplier, exponent);
  if (tid % (32 / Width) == 0)
    scales[tid * Width / 32] = exponent;
  BF2 factor = TS_PPU_HALVES2BF162(multiplier, multiplier);
  using Packed = std::conditional_t<Width == 16, int2, int>;
  Packed packed;
#pragma unroll
  for (int j = 0; j < Width / 2; ++j) {
    auto f = TS_PPU_BF1622FLOAT2(__hmul2(val[j], factor));
    reinterpret_cast<uint8_t *>(&packed)[j] = dg::cvt_f32x2_to_fp4x2(f.y, f.x);
  }
  reinterpret_cast<Packed *>(data)[tid] = packed;
}

} // namespace input_stage
using namespace input_stage;
#define TSDEV __device__ __forceinline__
TSDEV Signal *ts_self(const int64_t *p) {
  return reinterpret_cast<Signal *>(p[p[8]]);
}
TSDEV uint32_t ts_epoch(const int64_t *p) {
  auto old = dg::comm::resolve_fused_round_generation(*ts_self(p));
  return old < dg::kFusedRoundGenerationLimit ? old + 1u : 2u;
}
TSDEV void ts_count(const int64_t *p, uint32_t gen, int owner, int expert,
                    int count) {
  auto dst = bytes.staging_counts[gen & 1].data<uint32_t>(
      reinterpret_cast<Signal *>(p[owner]));
  __stbl(dst + p[8] * 52 + expert, uint32_t(count));
}
TSDEV void ts_pad(const int64_t *p, int i) {
  bytes.topk_idx.data<int64_t>(ts_self(p))[i] = -1;
  bytes.topk_weights.data<float>(ts_self(p))[i] = 0.f;
}
TSDEV void ts_quant(const int64_t *p, const uint16_t *a, uint8_t *sf, int t,
                    int b, int col, int width) {
  auto x = reinterpret_cast<const BF *>(a) + t * h + col;
  auto data = bytes.dispatch_data.data(ts_self(p)) + (t * h + col) / 2;
  auto scales = sf + b * 160 + col / 32;
  if (width == 16)
    quantize<16>(x, data, scales);
  else
    quantize<8>(x, data, scales);
}
TSDEV int ts_slot(const int64_t *p, uint32_t gen, const int64_t *ids,
                  const float *weights, int pos) {
  auto *state = ts_self(p);
  const int64_t idx = ids[pos];
  const bool valid = uint64_t(idx) < 416;
  const int e = valid ? int(idx) : -1;
  bytes.topk_idx.data<int64_t>(state)[pos] = e;
  bytes.topk_weights.data<float>(state)[pos] = valid ? weights[pos] : 0.f;
  int rank = 8, row = 0;
  if (valid) {
    uint32_t slot = atomicAdd(state->dispatch_counts[gen & 1] + e, 1u);
    if (slot < capacity) {
      rank = e / 52;
      row = ((e % 52) * 8 + p[8]) * capacity + slot;
    }
  }
  uint32_t same = __match_any_sync(63u, rank);
  return rank == 8 ? -1
                   : row | (rank << 24) |
                         ((same & __ppu_read_lanemask_lt()) ? 0 : 1 << 27);
}
TSDEV void ts_send(const int64_t *p, uint32_t gen, const uint8_t *scales, int t,
                   int b, int kidx, int slot) {
  const int lane = threadIdx.x % 32;
  auto *base = reinterpret_cast<Signal *>(p[(slot >> 24) & 7]);
  if (!lane)
    __stbl(bytes.staging_tokens[gen & 1].data<uint32_t>(base) +
               (slot & 0xffffff),
           uint32_t(t * 6 + kidx));
  if ((slot & (1 << 27)) && lane < 10) {
    auto dst = bytes.staging_scales[gen & 1].data<int4>(base) +
               (p[8] * capacity + t) * 10;
    __stbl(dst + lane, reinterpret_cast<const int4 *>(scales + 160 * b)[lane]);
  }
}
TSDEV void ts_release(const int64_t *p, uint32_t gen) {
  // Counts already exist from the successful slot reservations. All
  // producers finish before the last ticket holder publishes the counts.
  auto *state = ts_self(p);
  __shared__ unsigned last;
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    __ppu_threadfence_system_uncache();
  __syncthreads();
  if (threadIdx.x == 0)
    last = atomicInc(state->dispatch_retire + (gen & 1), gridDim.x - 1) ==
           gridDim.x - 1;
  __syncthreads();
  if (last) {
    auto *counters = state->dispatch_counts[gen & 1];
    for (unsigned e = threadIdx.x; e < 416; e += blockDim.x) {
      unsigned count = __ldbl(counters + e);
      ts_count(p, gen, e / 52, e % 52, count);
      counters[e] = 0;
    }
    __syncwarp();
    if ((threadIdx.x & 31) == 0)
      __ppu_threadfence_system_uncache();
    __syncthreads();
    if (threadIdx.x == 0)
      __stbl(state->preprocess_ready, gen);
    if (threadIdx.x < 8) {
      auto *peer = reinterpret_cast<Signal *>(p[threadIdx.x]);
      __stbl(peer->dispatch_arrivals + p[8], gen);
    }
  }
}
