// SPDX-License-Identifier: MIT
// Adapted from t-head/sp-moe at 85adcbeb7677403936b63824e04c9edbe52ee962.
// Copyright (c) 2026 Alibaba Group
// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// The full license is in LICENSES/sp-moe.txt.

#include <hggc_bf16.h>
#include <hggc_runtime.h>
#include <stdint.h>

namespace ts_flash {
using bf16 = __ppu_bfloat16;
}

namespace ts_flash::isa {

template <int Rows, bool Rt = false, int Width = 128, bool L2Cache = false>
__device__ __forceinline__ void copy_linear_tile(void *dst, const void *src,
                                                 int y = 0, int height = Rows) {
  const uint32_t address = uint32_t(__cvta_generic_to_shared(dst));
  if constexpr (Rt) {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::256B.padz."
        "linear.b8 "
        "[%0], [%1], {%2,%8,%4}, {%2,%3,%4}, {%5,%6}, {%7,%9,%7}, %7;" ::"r"(
            address),
        "l"(src), "r"(Width), "r"(Rows), "r"(1), "l"(uint64_t(Width)),
        "l"(uint64_t(Width) * height), "r"(0), "r"(height), "r"(y)
        : "memory");
  } else if constexpr (L2Cache) {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.L2::256B.padz."
        "linear.b8 "
        "[%0], [%1], {%2,%8,%4}, {%2,%3,%4}, {%5,%6}, {%7,%9,%7}, %7;" ::"r"(
            address),
        "l"(src), "r"(Width), "r"(Rows), "r"(1), "l"(uint64_t(Width)),
        "l"(uint64_t(Width) * height), "r"(0), "r"(height), "r"(y)
        : "memory");
  } else {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b8 "
        "[%0], [%1], {%2,%8,%4}, {%2,%3,%4}, {%5,%6}, {%7,%9,%7}, %7;" ::"r"(
            address),
        "l"(src), "r"(Width), "r"(Rows), "r"(1), "l"(uint64_t(Width)),
        "l"(uint64_t(Width) * height), "r"(0), "r"(height), "r"(y)
        : "memory");
  }
}

template <int TileRows, int Chunk>
__device__ __forceinline__ void copy_swizzled_rows(uint8_t *dst,
                                                   const uint8_t *src, int rows,
                                                   int stride, int x = 0) {
  const uint32_t address = __cvta_generic_to_shared(dst);
  const uint64_t row_bytes = stride;
  const uint64_t bytes = row_bytes * rows;
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.L2::256B.padz.swzl."
      "b8 "
      "[%0], [%1], {%10,%3,%4}, {%2,%5,%4}, {%6,%7}, {%11,%8,%8}, %9;" ::"r"(
          address),
      "l"(src), "r"(Chunk), "r"(rows), "r"(1), "r"(TileRows), "l"(row_bytes),
      "l"(bytes), "r"(0), "r"(Chunk == 128 ? 0 : 1), "r"(stride), "r"(x)
      : "memory");
}

__device__ __forceinline__ void commit_group() {
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}

template <int Remaining> __device__ __forceinline__ void wait_group() {
  asm volatile("ppu.cp.async.wait_group %0;" ::"n"(Remaining) : "memory");
}

__device__ __forceinline__ void wait_all() {
  asm volatile("ppu.cp.async.wait_all;" ::: "memory");
}

} // namespace ts_flash::isa

namespace ts_flash::isa {

__device__ __forceinline__ uint16_t fp8_pair(float lo, float hi) {
  uint16_t result;
  asm("ppu.cvt.rtte.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(result)
      : "f"(hi), "f"(lo));
  return result;
}

__device__ __forceinline__ uint32_t e5m2_quad(float x0, float x1, float x2,
                                              float x3) {
  uint32_t packed;
  asm volatile("{\n"
               ".reg .b16 lo, hi;\n"
               "ppu.cvt.rtte.satfinite.e5m2x2.f32 lo, %1, %2;\n"
               "ppu.cvt.rtte.satfinite.e5m2x2.f32 hi, %3, %4;\n"
               "ppu.mov.b32 %0, {lo, hi};\n"
               "}"
               : "=r"(packed)
               : "f"(x1), "f"(x0), "f"(x3), "f"(x2));
  return packed;
}

__device__ __forceinline__ float round_bf16(float value) {
  return float(bf16(value));
}

__device__ __forceinline__ uint32_t bf16_pair(float lo, float hi) {
  uint32_t result;
  asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
  return result;
}

__device__ __forceinline__ float unpack_bf16(uint32_t pair, int half) {
  return __uint_as_float((pair << (half ? 0 : 16)) & 0xffff0000u);
}

} // namespace ts_flash::isa

namespace ts_flash::isa {

__device__ __forceinline__ uint32_t acquire(const uint32_t *address) {
  uint32_t result;
  asm volatile("ppu.ld.acquire.sys.global.b32 %0, [%1];"
               : "=r"(result)
               : "l"(address)
               : "memory");
  return result;
}

__device__ __forceinline__ uint32_t acquire_device(const uint32_t *address) {
  uint32_t result;
  asm volatile("ppu.ld.acquire.gpu.b32 %0, [%1];"
               : "=r"(result)
               : "l"(address)
               : "memory");
  return result;
}

__device__ __forceinline__ void release_device(uint32_t *address,
                                               uint32_t value) {
  asm volatile("ppu.st.release.gpu.b32 [%0], %1;" ::"l"(address), "r"(value)
               : "memory");
}

__device__ __forceinline__ void release_system(uint32_t *address,
                                               uint32_t value) {
  asm volatile("ppu.st.release.sys.global.b32 [%0], %1;" ::"l"(address),
               "r"(value)
               : "memory");
}

__device__ __forceinline__ uint32_t fetch_add_device(uint32_t *word,
                                                     uint32_t count) {
  uint32_t old;
  asm volatile("ppu.atom.add.acq_rel.gpu.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(word), "r"(count)
               : "memory");
  return old;
}

__device__ __forceinline__ void pause() {
  asm volatile("ppu.nanosleep.u32 64;" ::: "memory");
}

__device__ __forceinline__ uint32_t unit_id() {
  uint32_t unit;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(unit));
  return unit;
}

// Bypass local caches for mailbox data shared across CEs or ranks.
template <class T>
__device__ __forceinline__ auto load_bypass(const T *address) {
  return __ldbl(address);
}

template <class T, class U>
__device__ __forceinline__ void store_bypass(T *address, U value) {
  __stbl(address, value);
}

__device__ __forceinline__ uint4 load_bulk(const uint4 *src) {
  return __ppu_global_ldbl_bulk_b32x4(src);
}

__device__ __forceinline__ uint4 load_bulk_shared(const uint4 *src) {
  return __ppu_shared_load_bulk_b32x4(src);
}

__device__ __forceinline__ uint4 load_bulk_remote(const uint4 *src) {
  return __ppu_remote_load_bulk_b32x4(src);
}

__device__ __forceinline__ void store_bulk(uint4 *dst, uint4 value) {
  __ppu_global_stbl_bulk_b32x4(dst, value);
}

__device__ __forceinline__ void store_bulk_remote(uint4 *dst, uint4 value) {
  __ppu_remote_store_bulk_ncp_b32x4(dst, value);
}

__device__ __forceinline__ void wait_loads(int pending = 0) {
  __ppu_wait_vldcnt(pending);
}

__device__ __forceinline__ void wait_stores() { __ppu_wait_vstcnt(0); }

__device__ __forceinline__ void wait_remote_stores() {
  __ppu_wait_remote_vstcnt(0);
}

__device__ __forceinline__ void sync_tsm() { __ppu_barrier_sync_nocnt(0, 1); }

__device__ __forceinline__ void fence_system_uncached() {
  __ppu_threadfence_system_uncache();
}

} // namespace ts_flash::isa

namespace ts_flash::isa {

template <int Chunk>
__device__ __forceinline__ uint4 matrix_fragment(const uint8_t *src) {
  const uint64_t address = __cvta_generic_to_shared(src) / 16;
  uint4 result;
  asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 "
               "{%0,%1,%2,%3}, [%4], %5, %6, %7;"
               : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
               : "l"(address), "r"(1), "r"(Chunk / 2), "r"(Chunk == 128 ? 0 : 1)
               : "memory");
  return result;
}

// Each A or B fragment uses four 32-bit registers per lane: 32 MXFP4
// values at K64 or 16 FP8 values at K32. W4A8 uses E4M3 A and E5M2 B.
template <bool FP4, bool FP8_FP4 = false>
__device__ __forceinline__ void mma(float (&c)[8], uint4 a, uint4 b,
                                    uint32_t a_scale = 0, uint32_t b_scale = 0,
                                    int a_panel = 0, int b_panel = 0) {
  if constexpr (FP4) {
    asm("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, %18, %19, 0;"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]), "+r"(c[4]),
          "+r"(c[5]), "+r"(c[6]), "+r"(c[7])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z),
          "r"(b.w), "r"(a_scale), "r"(b_scale), "r"(a_panel), "r"(b_panel));
  } else {
#define SP_MOE_FP8_MMA(format)                                                 \
  asm("ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3." format ".f32 "   \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};"                                             \
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]), "+r"(c[4]),            \
        "+r"(c[5]), "+r"(c[6]), "+r"(c[7])                                     \
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z),  \
        "r"(b.w))
    if constexpr (FP8_FP4)
      SP_MOE_FP8_MMA("e5m2");
    else
      SP_MOE_FP8_MMA("e4m3");
#undef SP_MOE_FP8_MMA
  }
}

} // namespace ts_flash::isa

namespace ts_flash::isa {

template <class T> __device__ __forceinline__ auto first_lane(T value) {
  return __ppu_read_firstlane(value);
}

__device__ __forceinline__ void schedule_boundary() { __ppu_sched_bound(); }

} // namespace ts_flash::isa

namespace ts_flash::copy {

template <int Chunk> struct ActivationCopy {

  __device__ __forceinline__ static uint4 load(const uint8_t *tile, int row,
                                               int slice) {
    return isa::matrix_fragment<Chunk>(tile + row * Chunk + slice * 32);
  }
};

template <int Words, int Groups, int Width, bool Streaming> struct WeightCopy {
  static_assert(Words * sizeof(uint4) % Width == 0);
  static constexpr int Height = Words * sizeof(uint4) / Width;

  __device__ __forceinline__ static void issue(uint4 *stage, const uint4 *b,
                                               int pair, int k) {
    isa::copy_linear_tile<Height, Streaming, Width, !Streaming>(
        stage + pair * Words, b + pair * Groups * Words, k * Height,
        Groups * Height);
  }
};

} // namespace ts_flash::copy

namespace ts_flash::mma {

// Each TC02 instruction updates eight FP32 registers per lane.
struct Accumulator {
  float v[8]{};
};

template <bool FP4, bool FP8_FP4> struct MmaAtom {
  static_assert(!(FP4 && FP8_FP4));
  // Both K64 FP4 and K32 FP8 fragments consume 32 bytes per row.
  static constexpr int KBytes = 32;

  __device__ __forceinline__ static void fma(Accumulator &acc, uint4 a, uint4 b,
                                             uint32_t asf, uint32_t bsf, int m,
                                             int n) {
    isa::mma<FP4, FP8_FP4>(acc.v, a, b, asf, bsf, m, n);
  }
};

// N64 x K64 MXFP4 reserves eight uint4 scale words after 128 weight words.
// A compact transfer needs just two words of deltas; the origin is separate.
template <bool Compact> constexpr int MXWeightWords = Compact ? 130 : 136;

template <int M, int N, int KBytes, int ChunkBytes, int StageCount,
          int RowPanels>
struct BlockShape {
  static constexpr int MPanels = RowPanels;
  // Each warp consumes one packed group of four N16 panels.
  static constexpr int NWarps = N / 64;
  static_assert(N % 128 == 0);
  static constexpr int MWarps = M / (16 * RowPanels);
  static constexpr int Threads = NWarps * MWarps * 32;
  static constexpr int NPanels = N / (16 * NWarps);
  static constexpr int Chunk = ChunkBytes;
  static constexpr int BWords = NPanels * 32;
  static constexpr int KGroups = KBytes / Chunk;
  static constexpr int Stages =
      StageCount <= KGroups + 1 ? StageCount : KGroups + 1;
  static_assert(M % (16 * RowPanels) == 0 && NPanels == 4 &&
                KBytes % Chunk == 0);

  struct Result {
    Accumulator block[RowPanels][NPanels];
  };
};

// AIU consumes one descriptor per warp. Broadcast the base before the K loop.
template <class T>
__device__ __forceinline__ const T *uniform_address(const T *ptr) {
  const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  return reinterpret_cast<const T *>(
      uint64_t(isa::first_lane(uint32_t(addr))) |
      (uint64_t(isa::first_lane(uint32_t(addr >> 32))) << 32));
}

template <bool Invalidate = true>
__device__ __forceinline__ void wait_tile(const uint32_t *ready,
                                          uint32_t epoch) {
  while (isa::load_bypass(ready) != epoch)
    isa::pause();
  if constexpr (Invalidate)
    isa::acquire_device(ready);
  else
    // Avoid __ATOMIC_ACQUIRE, which emits a full CE-L2 wbinv on ppu_15.
    asm volatile("" ::: "memory");
}

template <int Words>
constexpr int copy_width = Words * sizeof(uint4) % 512 == 0
                               ? 512
                               : (Words * sizeof(uint4) % 256 == 0 ? 256 : 128);

// Dense FP8 x FP8 uses two K32 slices per stage and no inline scales.
template <int M, int N, int KBytes, int StageCount, int RowPanels,
          int PacketWidth = 0>
struct DenseProject : BlockShape<M, N, KBytes, 64, StageCount, RowPanels> {
  using Shape = BlockShape<M, N, KBytes, 64, StageCount, RowPanels>;
  using Result = typename Shape::Result;

  struct alignas(128) Stage {
    uint8_t a[M * 64];
    uint4 packets[Shape::NWarps * 2 * Shape::BWords];
  };
  static constexpr int ScratchBytes = sizeof(Stage) * Shape::Stages;

  template <bool RtWeights, int CycleCount, bool TileReady,
            bool InvalidateReady = true>
  __device__ __forceinline__ static Result
  run(const uint8_t *a, const uint4 *b, int rows, Stage *stages,
      const uint32_t *ready, uint32_t epoch) {
    using Activation = copy::ActivationCopy<64>;
    auto slot_for = [&](int k) -> Stage & { return stages[k % Shape::Stages]; };
    const int warp = threadIdx.x / 32;
    const int warp_m = warp % Shape::MWarps;
    const int warp_n = warp / Shape::MWarps;
    const int lane = threadIdx.x % 32;

    constexpr int PacketWords = 4 * Shape::BWords;
    auto issue_weights = [&](int k, Stage &stage) {
      if (warp > 0 && warp <= Shape::NWarps / 2 && lane == 0) {
        constexpr int width =
            PacketWidth
                ? PacketWidth
                : (M >= 32 && Shape::NWarps >= 4 && RtWeights ? 64 : 512);
        copy::WeightCopy<PacketWords, Shape::KGroups, width, RtWeights>::issue(
            stage.packets, b, warp - 1, k);
      }
    };
    auto issue = [&](int k, Stage &stage) {
      if (warp == 0 && lane == 0) {
        if constexpr (TileReady)
          if (k == 0)
            wait_tile<InvalidateReady>(ready, epoch);
        isa::copy_swizzled_rows<M, 64>(stage.a, a, rows, KBytes, k * 64);
      }
      issue_weights(k, stage);
      isa::commit_group();
    };
    Result result{};
    constexpr int Ahead = Shape::Stages - 1;
    static_assert(Ahead >= 1 && Ahead <= Shape::KGroups);
#pragma unroll
    for (int k = 0; k < Ahead; ++k)
      issue(k, slot_for(k));
    auto compute = [&](int k) {
      Stage &stage = slot_for(k);
      const auto *packet = stage.packets + (warp_n / 2) * PacketWords;
#pragma unroll
      for (int slice = 0; slice < 2; ++slice) {
        uint4 av[RowPanels];
#pragma unroll
        for (int m = 0; m < RowPanels; ++m)
          av[m] =
              Activation::load(stage.a, (warp_m * RowPanels + m) * 16, slice);
        const int step = (warp_n % 2) * 2 + slice;
#pragma unroll
        for (int n = 0; n < Shape::NPanels; ++n) {
          const uint4 bv = packet[step * Shape::BWords + n * 32 + lane];
#pragma unroll
          for (int m = 0; m < RowPanels; ++m)
            MmaAtom<false, false>::fma(result.block[m][n], av[m], bv, 0, 0, 0,
                                       0);
        }
      }
    };
    constexpr int Step = Shape::Stages * CycleCount;
    constexpr int Steady = (Shape::KGroups - Ahead) / Step * Step;
    for (int base = 0; base < Steady; base += Step) {
#pragma unroll
      for (int slot = 0; slot < Step; ++slot) {
        isa::wait_group<Ahead - 1>();
        isa::sync_tsm();
        const int k = base + slot;
        issue(k + Ahead, slot_for(slot + Ahead));
        compute(k);
      }
    }
#pragma unroll
    for (int k = Steady; k < Shape::KGroups; ++k) {
      if (k + Ahead <= Shape::KGroups)
        isa::wait_group<Ahead - 1>();
      else
        isa::wait_all();
      isa::sync_tsm();
      if (k + Ahead < Shape::KGroups)
        issue(k + Ahead, slot_for(k + Ahead));
      compute(k);
    }
    return result;
  }
};

} // namespace ts_flash::mma

namespace ts_flash::comm {

// Remote transfers use ICN. Producer warps drain and fence their writes
// before the joined finalize kernel publishes the output epoch.
__device__ __forceinline__ uint4 load_peer(const uint4 *src, bool local) {
  if (!local)
    return isa::load_bulk_remote(src);
  return isa::load_bulk(src);
}

__device__ __forceinline__ void store_peer(uint4 *dst, uint4 payload,
                                           bool local) {
  if (local)
    isa::store_bulk(dst, payload);
  else
    isa::store_bulk_remote(dst, payload);
}

__device__ __forceinline__ void publish_epoch(uint32_t *notice,
                                              uint32_t epoch) {
  isa::release_system(notice, epoch);
}

} // namespace ts_flash::comm
