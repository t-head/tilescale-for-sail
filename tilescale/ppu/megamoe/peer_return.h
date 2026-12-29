#pragma once
__device__ __forceinline__ float peer_load_float(const float *src) {
  float value;
  asm volatile("ld.global.cg.f32 %0, [%1];"
               : "=f"(value)
               : "l"(src)
               : "memory");
  return value;
}

__global__ void combine_peer_decode(Args a) {
  constexpr int Cols = 128, Stripes = H / Cols;
  const int job = blockIdx.x, origin = job / Stripes;
  const int col0 = (job % Stripes) * Cols;
  auto *local = peer_address(a, a.rank);
  auto *values = reinterpret_cast<float *>(local + 2 * RETURN_JOBS);
  __shared__ uint64_t epoch;
  if (threadIdx.x == 0) {
    const uint64_t old =
        PeerAtomic(local[job]).load(hggc::memory_order_relaxed);
    while (
        PeerAtomic(local[RETURN_JOBS + job]).load(hggc::memory_order_acquire) <
        old) {
    }
    epoch = old + 1;
  }
  __syncthreads();
  for (int t = 0; t < a.capacity; ++t) {
    const int token = origin * a.capacity + t;
    for (int col = col0 + threadIdx.x; col < col0 + Cols; col += blockDim.x) {
      values[token * H + col] = token_partial(a, token, col);
    }
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0)
    PeerAtomic(local[job]).store(epoch, hggc::memory_order_release);

  // Only the destination CTAs wait for peers. The remaining producers
  // can run independently and publish their own stripes.
  if (origin == a.rank) {
    if (threadIdx.x < R) {
      const auto src = peer_address(a, threadIdx.x);
      while (PeerAtomic(src[job]).load(hggc::memory_order_acquire) < epoch) {
      }
    }
    __syncthreads();
    for (int t = 0; t < a.tokens; ++t) {
      for (int col = col0 + threadIdx.x; col < col0 + Cols; col += blockDim.x) {
        float sum = 0;
#pragma unroll
        for (int peer = 0; peer < R; ++peer) {
          const auto *buffer = peer_address(a, peer);
          const int token = origin * a.capacity + t;
          const auto *src =
              reinterpret_cast<const float *>(buffer + 2 * RETURN_JOBS);
          sum += peer_load_float(src + token * H + col);
        }
        a.out[t * H + col] = TS_PPU_FLOAT2BF16(sum);
      }
    }
    __syncthreads();
    if (threadIdx.x < R) {
      auto *src = peer_address(a, threadIdx.x);
      PeerAtomic(src[RETURN_JOBS + job])
          .store(epoch, hggc::memory_order_release);
    }
  }
}

// Each FC2 job stores one BF16 expert result directly in its owner's slot.
// Reusing that window on replay is safe after gathering the next packet
// epoch, since every rank publishes its packet after finishing its prior
// output.
__device__ __host__ __forceinline__ int peer_packet_offset(int capacity) {
  return 2 * RETURN_JOBS * sizeof(uint64_t) + R * capacity * H * sizeof(float);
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
                   : "l"(values + slot * H + col)
                   : "memory");
      const float weight = a.weights[slot];
#pragma unroll
      for (int w = 0; w < Words; ++w) {
        even[w] += __uint_as_float(bits[w] << 16) * weight;
        odd[w] += __uint_as_float(bits[w] & 0xffff0000u) * weight;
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
