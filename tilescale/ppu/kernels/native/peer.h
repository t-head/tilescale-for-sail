#pragma once
#include <hggc/atomic>
#include <hggc_runtime.h>
#include <stdint.h>

// Device operations on the mapped symmetric heap. PE numbers are team-local.
// All lanes of a CTA participate. The caller owns the lifetime of both spans.
namespace tilescale {
using Signal = hggc::atomic_ref<uint64_t, hggc::thread_scope_system>;

template <typename T>
__device__ void copy_block(T *dst, const T *src, int count) {
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    dst[i] = src[i];
}

template <typename T>
__device__ void put_nbi(T **peers, int pe, const T *src, int count) {
  copy_block(peers[pe], src, count);
}

template <typename T>
__device__ void get_nbi(T *dst, T **peers, int pe, int count) {
  copy_block(dst, peers[pe], count);
}

__device__ void quiet() {
  __threadfence_system();
  __syncthreads();
}

template <typename T>
__device__ void put_signal(T **peers, int pe, const T *src, int count,
                           uint64_t *signal, uint64_t value) {
  put_nbi(peers, pe, src, count);
  quiet();
  if (!threadIdx.x)
    Signal(*signal).store(value, hggc::memory_order_release);
}

__device__ void wait_until(uint64_t *signal, uint64_t value) {
  if (!threadIdx.x) {
    while (Signal(*signal).load(hggc::memory_order_acquire) < value) {
    }
  }
  __syncthreads();
}

// One CTA per participating rank. Each rank owns its monotonically increasing
// counter. Do not reuse the counters for unrelated signals.
__device__ void team_sync(uint64_t **epochs, int rank, int size) {
  quiet();
  if (!threadIdx.x) {
    Signal local(epochs[rank][0]);
    uint64_t next = local.load(hggc::memory_order_relaxed) + 1;
    local.store(next, hggc::memory_order_release);
    for (int i = 0; i < size; ++i)
      while (Signal(epochs[i][0]).load(hggc::memory_order_acquire) < next) {
      }
  }
  __syncthreads();
}

// One writer per (stage, CTA). Record an interval on one device clock only.
struct Interval {
  uint64_t *record;
  __device__ Interval(uint64_t *trace, int stage, int stride)
      : record(trace ? trace + 2 * (stage * stride + blockIdx.x) : nullptr) {
    if (record && !threadIdx.x)
      record[0] = clock64();
  }
  __device__ void finish() {
    if (record) {
      __syncthreads();
      if (!threadIdx.x)
        record[1] = clock64();
    }
  }
};
} // namespace tilescale
