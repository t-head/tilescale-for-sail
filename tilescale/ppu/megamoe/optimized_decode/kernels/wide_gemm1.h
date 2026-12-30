#pragma once

// Wide GEMM1 for the largest eight-rank buckets. Two banks keep the next panel
// in flight.

#if TS_RANKS == 8 && TS_CAPACITY >= 64
#if TS_CAPACITY == 64
constexpr int kUpWidth = 128, kScaleWidth = 128, kPanelWidth = 64,
              kUpThreads = 128;
#else
constexpr int kUpWidth = 256, kScaleWidth = 256, kPanelWidth = 64,
              kUpThreads = 256;
#endif
constexpr bool kDual = false, kRoll = false;
constexpr bool kFull = false;
#if TS_CAPACITY == 64
static_assert(kCapacity == 64 && kTileRows == 24 && DECODE_COLS == kScaleWidth);
#else
static_assert(kCapacity == 128 && kTileRows == 32 &&
              DECODE_COLS == kScaleWidth);
#endif
constexpr int kUpSteps = H / 256, kUpStripes = 2 * I / kUpWidth,
              kUpSlots = kRoll ? 3 : 2;
constexpr int kUpParts = (kTileRows * 8 + kUpThreads - 1) / kUpThreads;
static_assert(H == 4096 && I == 1024 && META == 544 && PACKED == 512 &&
              DECODE_K == 256);
static_assert(!kRoll || (kDual && kPanelWidth == 64));
static_assert(kUpWidth % kPanelWidth == 0 && kUpThreads % 32 == 0 &&
              kTileRows <= 32);
struct UpStorage {
  alignas(128) U32 w[2][kUpWidth][32];
  alignas(128) U32 x[kUpSlots][kTileRows][32];
  alignas(128) uint64_t xs[kFull ? 2 : 1][kTileRows][16];
  alignas(128) uint8_t ws[2][4][kUpWidth / 2];
};
#if TS_CAPACITY == 64
static_assert(sizeof(UpStorage) == 42496);
#else
static_assert(sizeof(UpStorage) == 78848);
#endif
struct UpPlan {
  int row0, col0, live, first;
  int off[kUpParts];
};
__device__ __forceinline__ UpPlan plan_up(const Args &a, int job) {
  UpPlan p;
  const int tile = job / kUpStripes, desc = a.tiles[tile];
  p.row0 = tile * 32;
  p.live = desc >> 8;
  p.col0 = (job % kUpStripes) * kUpWidth;
  p.first = (desc & 255) * (2 * I) + p.col0;
#pragma unroll
  for (int i = 0; i < kUpParts; i++) {
    const int row = int(threadIdx.x) / 8 + i * (kUpThreads / 8);
    p.off[i] =
        row < p.live ? kPayloadOffset + a.row_token[p.row0 + row] * META : 0;
  }
  return p;
}
__device__ __forceinline__ void gather_rows(UpStorage &s, const Args &a,
                                            const UpPlan &p, int step, int slot,
                                            int bank) {
  const int tid = threadIdx.x, v = tid % 8;
#pragma unroll
  for (int i = 0; i < kUpParts; i++) {
    const int r = tid / 8 + i * (kUpThreads / 8);
    if (r < p.live) {
      const U32 *src = a.recv + p.off[i];
      copy_decode_operand_async<16>(&s.x[slot][r][(v ^ (r & 7)) * 4],
                                    src + 32 * step + 4 * v);
      if (kFull ? step == 0 : ((step == 0 && v < 4) || (step == 4 && v >= 4))) {
        copy_decode_operand_async<16>(&s.xs[bank][r][2 * (v ^ ((r / 2) & 7))],
                                      src + PACKED + 4 * v);
      }
    }
  }
}
__device__ __forceinline__ void load_weights(UpStorage &s, const Args &a,
                                             const UpPlan &p, int step) {
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32,
            slot = step & 1;
  if (tid < 32 * (kUpWidth / kPanelWidth)) {
    const int row = warp * kPanelWidth;
    async_weight_panel<kPanelWidth, true>(
        s.w[slot][row], a.w1 + (p.first + row) * (H / 8) + step * 32, H / 2);
  }
  const int g = tid ^ 32;
  if (kRoll ? lane < 8 : g < kUpWidth / 8) {
    const int k = kRoll ? lane / 2 : g / (kUpWidth / 32);
    const int c =
        kRoll ? warp * 64 + (lane & 1) * 32 : (g % (kUpWidth / 32)) * 32;
    const int n = p.first + c;
    const int index = (n / kScaleWidth) * (H / 64) * (kScaleWidth / 2) +
                      (step * 4 + k) * (kScaleWidth / 2) +
                      (n % kScaleWidth) / 2;
    const auto *src = reinterpret_cast<const uint8_t *>(a.s1) + 128 + index;
    copy_decode_operand_async<16>(&s.ws[slot][k][c / 2], src);
  }
}
__device__ __forceinline__ void commit_group() {
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ uint64_t load_scales(const UpStorage &s, int bank,
                                                int r, int step) {
  return s.xs[bank][r][step ^ (r & 14)];
}
__device__ __forceinline__ U32 join_group(uint64_t lo, uint64_t hi, int k) {
  return (U32(lo >> (16 * k)) & 65535u) | (U32(hi >> (16 * k)) << 16);
}
template <bool High>
__device__ __forceinline__ void
dot_up(const Args &a, UpStorage &s, int step, int slot, int bank, int live,
       int band, int w, float (&acc)[4][8], float (&upper)[4][8]) {
  const int lane = threadIdx.x % 32, pair = 2 * (lane / 4) + band * 16;
  const int index = w * 32 + (lane % 4) * 8 + lane / 4;
  const uint64_t lo = load_scales(s, bank, pair < live ? pair : 0, step);
  const uint64_t hi =
      load_scales(s, bank, pair + 1 < live ? pair + 1 : 0, step);
  uint64_t lo1 = 0, hi1 = 0;
  if constexpr (High) {
    lo1 = load_scales(s, bank, pair + 16 < live ? pair + 16 : 0, step);
    hi1 = load_scales(s, bank, pair + 17 < live ? pair + 17 : 0, step);
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    U32 x[4], y[4];
    load_decode_fragment(
        decode_fragment_ptr<256, false>(s.x[slot], band, k, lane, live), x);
    const U32 tmp = x[1];
    x[1] = x[2];
    x[2] = tmp;
    const U32 sx = join_group(lo, hi, k);
    U32 sy = 0;
    if constexpr (High) {
      load_decode_fragment(
          decode_fragment_ptr<256, false>(s.x[slot], 1, k, lane, live), y);
      const U32 t = y[1];
      y[1] = y[2];
      y[2] = t;
      sy = join_group(lo1, hi1, k);
    }
    const U32 sb = unpack_exp(s.ws[step & 1][k], index, a.base1);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      U32 b[4];
      load_decode_fragment(
          decode_fragment_ptr<256, true>(s.w[step & 1], w * 4 + j, k, lane), b);
      if (j == 0) {
        mma<0>(acc[0], x, b, sx, sb);
        if constexpr (High)
          mma<0>(upper[0], y, b, sy, sb);
      } else if (j == 1) {
        mma<1>(acc[1], x, b, sx, sb);
        if constexpr (High)
          mma<1>(upper[1], y, b, sy, sb);
      } else if (j == 2) {
        mma<2>(acc[2], x, b, sx, sb);
        if constexpr (High)
          mma<2>(upper[2], y, b, sy, sb);
      } else {
        mma<3>(acc[3], x, b, sx, sb);
        if constexpr (High)
          mma<3>(upper[3], y, b, sy, sb);
      }
    }
  }
}
template <bool High>
__device__ __forceinline__ void compute_up(const Args &a, UpStorage &s,
                                           UpPlan &p, int next, bool more,
                                           int bank, int &cursor) {
  const int row0 = p.row0, col0 = p.col0, live = p.live;
  const int lane = threadIdx.x % 32, w = (threadIdx.x / 32) % (kUpWidth / 64);
  const int band = kDual ? 0 : int(threadIdx.x) / (kUpWidth / 2);
  const bool active = band == 0 || live > 16;
  float acc[4][8] = {}, upper[4][8] = {};
#pragma unroll 2
  for (int step = 0; step < kUpSteps; step++) {
    const bool refill = step + 2 < kUpSteps || more;
    const int incoming = (step + 2) % kUpSteps;
    const int dest = kFull && step + 2 >= kUpSteps ? (bank ^ 1) : bank;
    if (step == kUpSteps - 2 && more)
      p = plan_up(a, next);
    if (step + 1 < kUpSteps || more)
      wait_for_stage<1>();
    else
      wait_for_stage<0>();
    __syncthreads();
    const int slot = kRoll ? cursor : (step & 1);
    if constexpr (kRoll) {
      if (refill)
        gather_rows(s, a, p, incoming, slot == 0 ? 2 : slot - 1, dest);
      cursor = slot == 2 ? 0 : slot + 1;
    }
    if (active)
      dot_up<High>(a, s, step, slot, bank, live, band, w, acc, upper);
    if constexpr (kRoll) {
      __syncwarp();
    } else {
      __syncthreads();
    }
    if (refill) {
      load_weights(s, a, p, incoming);
      if constexpr (!kRoll)
        gather_rows(s, a, p, incoming, slot, dest);
      commit_group();
    }
  }
  if (active) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
      const int r = band * 16 + 2 * (lane / 4) + q, group = col0 / 64 + w;
      decode_swiglu(a, row0 + r, group, lane, acc, q, r < live);
      if constexpr (High)
        decode_swiglu(a, row0 + r + 16, group, lane, upper, q, r + 16 < live);
    }
  }
}
__global__ void gemm1_wide(Args a) {
  __shared__ UpStorage s;
  const int jobs = a.offset[E] * kUpStripes;
  int job = blockIdx.x;
  if (job >= jobs)
    return;
  UpPlan plan = plan_up(a, job);
#pragma unroll
  for (int step = 0; step < 2; step++) {
    load_weights(s, a, plan, step);
    gather_rows(s, a, plan, step, step, 0);
    commit_group();
  }
  int bank = 0, cursor = 0;
  for (; job < jobs; job += int(gridDim.x)) {
    const int next = job + int(gridDim.x);
    if (kDual && plan.live > 16)
      compute_up<true>(a, s, plan, next, next < jobs, bank, cursor);
    else
      compute_up<false>(a, s, plan, next, next < jobs, bank, cursor);
    if constexpr (kFull)
      bank ^= 1;
  }
}
#endif
