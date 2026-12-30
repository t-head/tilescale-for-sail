#pragma once

// Large buckets launch separate grids for each projection and the final top-k
// reduction.

#if TS_CAPACITY >= 64
template <bool Down, int Rows> __global__ void project_to_peers(Args a) {
  constexpr int Stripes = (Down ? H : 2 * I) / DECODE_COLS;
  struct Shared {
    DecodeStage<256> single[2];
  };
  __shared__ Shared sm;
  const int jobs = a.offset[E] * Stripes;
  for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
    static_assert(Rows == 16);
    project_tile<Down, Down, true, 256, true, true>(a, job, sm.single);
    __syncthreads();
  }
}
template <bool Down, int Rows>
static void launch_projection(Args a, hggcStream_t stream) {
  constexpr int K = Down ? I : H, N = Down ? H : 2 * I;
  static_assert(N % DECODE_COLS == 0 && STRIDE % 4 == 0);
  static_assert(K >= 2 * DECODE_K && K % DECODE_K == 0);
  static_assert(Rows == DECODE_ROWS || Rows == 2 * DECODE_ROWS);
#if TS_RANKS == 4 && TS_CAPACITY == 64
  project_to_peers<Down, Rows><<<234, 64, 0, stream>>>(a);
}
__device__ __forceinline__ void combine_return_tile(const Args &a,
                                                    const uint64_t *local,
                                                    int token, int stripe) {
  constexpr int Cols = 2 * THREADS;
  const int col = stripe * Cols + 2 * threadIdx.x;
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  float even = 0.f, odd = 0.f;
#pragma unroll
  for (int j = 0; j < TOP; ++j) {
    const int slot = token * TOP + j;
    if (uint64_t(a.ids[slot]) < E * R) {
      U32 bits;
      asm volatile("ld.global.cg.b32 %0, [%1];"
                   : "=r"(bits)
                   : "l"(values + slot * H + col)
                   : "memory");
      const float weight = a.weights[slot];
      even += __uint_as_float(bits << 16) * weight;
      odd += __uint_as_float(bits & 0xffff0000u) * weight;
    }
  }
  BF *dst = a.out + token * H + col;
  const auto lo = TS_PPU_FLOAT2BF16(even), hi = TS_PPU_FLOAT2BF16(odd);
  if (reinterpret_cast<uintptr_t>(dst) % alignof(U32) == 0) {
    *reinterpret_cast<U32 *>(dst) =
        U32(TS_PPU_BF16_AS_USHORT(lo)) | (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
  } else {
    dst[0] = lo;
    dst[1] = hi;
  }
}
__device__ __forceinline__ void combine_return_vector(const Args &a,
                                                      const uint64_t *local,
                                                      int token, int stripe) {
  constexpr int Words = 4, Cols = 2 * THREADS * Words;
  const int col = stripe * Cols + 2 * Words * threadIdx.x;
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  float even[Words] = {}, odd[Words] = {};
#pragma unroll
  for (int j = 0; j < TOP; ++j) {
    const int slot = token * TOP + j;
    if (uint64_t(a.ids[slot]) < E * R) {
      U32 bits[Words];
      asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3])
                   : "l"(values + token * TOP * H +
                         (col / 1024) * (TOP * 1024) + j * 1024 + col % 1024)
                   : "memory");
      const float weight = a.weights[slot];
#pragma unroll
      for (int w = 0; w < Words; ++w) {
        even[w] += __uint_as_float(bits[w] << 16) * weight;
        odd[w] += __uint_as_float(bits[w] & 0xffff0000u) * weight;
#elif TS_RANKS == 4 && TS_CAPACITY == 128
  project_to_peers<Down, Rows><<<117, 256, 0, stream>>>(a);
}
__device__ __forceinline__ void combine_return_tile(const Args &a,
                                                    const uint64_t *local,
                                                    int token, int stripe) {
  constexpr int Cols = 2 * THREADS;
  const int col = stripe * Cols + 2 * threadIdx.x;
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  float even = 0.f, odd = 0.f;
#pragma unroll
  for (int j = 0; j < TOP; ++j) {
    const int slot = token * TOP + j;
    if (uint64_t(a.ids[slot]) < E * R) {
      U32 bits;
      asm volatile("ld.global.cg.b32 %0, [%1];"
                   : "=r"(bits)
                   : "l"(values + slot * H + col)
                   : "memory");
      const float weight = a.weights[slot];
      even += __uint_as_float(bits << 16) * weight;
      odd += __uint_as_float(bits & 0xffff0000u) * weight;
    }
  }
  BF *dst = a.out + token * H + col;
  const auto lo = TS_PPU_FLOAT2BF16(even), hi = TS_PPU_FLOAT2BF16(odd);
  if (reinterpret_cast<uintptr_t>(dst) % alignof(U32) == 0) {
    *reinterpret_cast<U32 *>(dst) =
        U32(TS_PPU_BF16_AS_USHORT(lo)) | (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
  } else {
    dst[0] = lo;
    dst[1] = hi;
  }
}
__device__ __forceinline__ void combine_return_vector(const Args &a,
                                                      const uint64_t *local,
                                                      int token, int stripe) {
  constexpr int Words = 4, Cols = 2 * THREADS * Words;
  const int col = stripe * Cols + 2 * Words * threadIdx.x;
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  float even[Words] = {}, odd[Words] = {};
#pragma unroll
  for (int j = 0; j < TOP; ++j) {
    const int slot = token * TOP + j;
    if (uint64_t(a.ids[slot]) < E * R) {
      U32 bits[Words];
      asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3])
                   : "l"(values + token * TOP * H +
                         (col / 1024) * (TOP * 1024) + j * 1024 + col % 1024)
                   : "memory");
      const float weight = a.weights[slot];
#pragma unroll
      for (int w = 0; w < Words; ++w) {
        even[w] += __uint_as_float(bits[w] << 16) * weight;
        odd[w] += __uint_as_float(bits[w] & 0xffff0000u) * weight;
#elif TS_RANKS == 8 && TS_CAPACITY == 64
  if constexpr (Down) {
    project_to_peers<Down, Rows><<<234, 128, 0, stream>>>(a);
  } else
    gemm1_wide<<<234, kUpThreads, 0, stream>>>(a);
}
template <bool FirstStripe>
__device__ __forceinline__ void combine_stripe(const Args &a, int task,
                                               uint64_t *local) {
  constexpr int Words = 4, kOutputChunks = 256, Cols = 8 * kOutputChunks,
                Stripes = H / Cols;
  const int token = task / Stripes, stripe = task % Stripes;
  const int lane = threadIdx.x % 32, col = stripe * Cols + 8 * threadIdx.x;
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  bool active[TOP];
  float ws[TOP];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
    ws[j] = a.weights[token * TOP + j];
  }
  if constexpr (FirstStripe)
    __syncthreads();
  U32 data[TOP][4];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
      U32 *bits = data[j];
      asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3])
                   : "l"(values + begin + j * 1024)
                   : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
#else
  if constexpr (Down) {
    project_to_peers<Down, Rows><<<117, 256, 0, stream>>>(a);
  } else
    gemm1_wide<<<117, kUpThreads, 0, stream>>>(a);
}
template <bool FirstStripe>
__device__ __forceinline__ void combine_stripe(const Args &a, int task,
                                               uint64_t *local) {
  constexpr int Words = 4, kOutputChunks = 256, Cols = 8 * kOutputChunks,
                Stripes = H / Cols;
  const int token = task / Stripes, stripe = task % Stripes;
  const int lane = threadIdx.x % 32, col = stripe * Cols + 8 * threadIdx.x;
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  const int idx = token * TOP + lane;
  const unsigned valid =
      __ballot_sync(0xffffffffu, lane < TOP && uint64_t(a.ids[idx]) < E * R);
  float wt = lane < TOP ? a.weights[idx] : 0.f;
  float ws[TOP];
#pragma unroll
  for (int j = 0; j < TOP; j++)
    ws[j] = __shfl_sync(0xffffffffu, wt, j);
  if constexpr (FirstStripe)
    __syncthreads();
  U32 data[TOP][4];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (valid & (1u << j)) {
      U32 *bits = data[j];
      asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3])
                   : "l"(values + begin + j * 1024)
                   : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (valid & (1u << j)) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
#endif
      }
    }
  }
  BF *dst = a.out + token * H + col;
  if (reinterpret_cast<uintptr_t>(dst) % alignof(uint4) == 0) {
    U32 packed[Words];
#pragma unroll
    for (int w = 0; w < Words; ++w) {
      const auto lo = TS_PPU_FLOAT2BF16(even[w]),
                 hi = TS_PPU_FLOAT2BF16(odd[w]);
      packed[w] = U32(TS_PPU_BF16_AS_USHORT(lo)) |
                  (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
    }
    *reinterpret_cast<uint4 *>(dst) = {packed[0], packed[1], packed[2],
                                       packed[3]};
  } else {
#pragma unroll
    for (int w = 0; w < Words; ++w) {
      dst[2 * w] = TS_PPU_FLOAT2BF16(even[w]);
      dst[2 * w + 1] = TS_PPU_FLOAT2BF16(odd[w]);
    }
  }
}
#if TS_RANKS == 4
template <int Width> __global__ void reduce_slots(Args a) {
  constexpr int Stripes = H / Width;
  const int token = blockIdx.x / Stripes, stripe = blockIdx.x % Stripes;
#else
__global__ void combine_outputs(Args a) {
  constexpr int kReturnPitch = 16;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#endif
  auto *local = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
#if TS_RANKS == 4 && TS_CAPACITY == 64
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    static_assert((R + 1) * 16 < 2 * RETURN_JOBS);
    int send = 0;
    if (!lane && PeerAtomic(*local).load(hggc::memory_order_relaxed) < epoch)
      send = PeerAtomic(*local).exchange(epoch, hggc::memory_order_acq_rel) <
             epoch;
    if (__shfl_sync(0xffffffffu, send, 0) && lane < R && lane != a.rank) {
      auto *target = peer_address(a, lane) + 16 * (1 + a.rank);
      PeerAtomic(*target).store(epoch, hggc::memory_order_release);
    }
    if (lane < R && lane != a.rank) {
      auto *slot = local + 16 * (1 + lane);
      while (PeerAtomic(*slot).load(hggc::memory_order_acquire) < epoch) {
      }
    }
  }
  if (token >= a.tokens)
    return;
  __syncthreads();
  if constexpr (Width == 1024)
    combine_return_vector(a, local, token, stripe);
  else
    combine_return_tile(a, local, token, stripe);
#elif TS_RANKS == 4 && TS_CAPACITY == 128
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    static_assert((R + 1) * 16 < 2 * RETURN_JOBS);
    using Tag = uint64_t;
    using Arrival = hggc::atomic_ref<Tag, hggc::thread_scope_system>;
    if (lane < R && lane != a.rank) {
      auto *to = peer_address(a, lane) + 16 * (1 + a.rank);
      Arrival(*reinterpret_cast<Tag *>(to))
          .store(Tag(epoch), hggc::memory_order_release);
    }
    if (lane < R && lane != a.rank) {
      auto *from = local + 16 * (1 + lane);
      auto ready = Arrival(*reinterpret_cast<Tag *>(from));
      while (ready.load(hggc::memory_order_acquire) != Tag(epoch)) {
      }
    }
  }
  if (token >= a.tokens)
    return;
  __syncthreads();
  if constexpr (Width == 1024)
    combine_return_vector(a, local, token, stripe);
  else
    combine_return_tile(a, local, token, stripe);
#else
if (blockIdx.x == 0 && warp == 0) {
  if (!lane)
    reinterpret_cast<uint64_t *>(a.recv)[-1] = epoch;
  if (lane < R && lane != a.rank)
    PeerAtomic(peer_address(a, lane)[16 + kReturnPitch * a.rank])
        .store(epoch, hggc::memory_order_release);
}
if (warp == 1 && lane < R && lane != a.rank) {
  auto here = PeerAtomic(local[16 + kReturnPitch * lane]);
  while (here.load(hggc::memory_order_relaxed) != epoch) {
  }
  hggc::atomic_thread_fence(hggc::memory_order_acquire,
                            hggc::thread_scope_system);
}
const int total = a.tokens * (H / (8 * 256));
int task = blockIdx.x;
if (task >= total)
  return;
combine_stripe<true>(a, task, local);
for (task += int(gridDim.x); task < total; task += int(gridDim.x))
  combine_stripe<false>(a, task, local);
#endif
}
#endif
