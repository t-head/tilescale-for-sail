// SPDX-License-Identifier: MIT
// Adapted from t-head/sp-moe at 85adcbeb7677403936b63824e04c9edbe52ee962.
// Copyright (c) 2026 Alibaba Group
// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// The full license is in LICENSES/sp-moe.txt.

namespace ts_flash {
namespace mma {

// One N16 x K64 MXFP4 tile is the left operand. The right operand
// selects 16 columns, arranged so each lane gets four consecutive K
// values per output row. E2M1 one has code 2 and E8M0 one has code 127.
struct MxFp4Decoder {
  uint4 selectors;

  __device__ __forceinline__ explicit MxFp4Decoder(int lane) {
    const int column = lane / 4;
    const int offset = (column & 1) + (column / 2) * 4 - (lane % 4) * 8;
    auto select = [=](int k) {
      const unsigned pos = unsigned(offset + k);
      return pos < 8 ? 2u << (4 * (pos & 7)) : 0u;
    };
    selectors = {select(0), select(2), select(16), select(18)};
  }

  __device__ __forceinline__ uint4 matrix(int k32, int half) const {
    const uint32_t lo = half ? selectors.z : selectors.x;
    const uint32_t hi = half ? selectors.w : selectors.y;
    return k32 ? uint4{0, lo, 0, hi} : uint4{lo, 0, hi, 0};
  }

  __device__ __forceinline__ static uint4 pack(const Accumulator &a,
                                               const Accumulator &b) {
    // With E8M0 in [114, 140], every nonzero decoded weight is a
    // normal E5M2 value. The FP32 to E5M2 conversion is lossless.
    auto word = [](const float *row) {
      return isa::e5m2_quad(row[0], row[1], row[4], row[5]);
    };
    return {word(a.v), word(b.v), word(a.v + 2), word(b.v + 2)};
  }
};

template <int M, int N, int KBytes, int ChunkBytes, int StageCount,
          int RowPanels, int AStride>
struct FP8FP4Project
    : BlockShape<M, N, KBytes, ChunkBytes, StageCount, RowPanels> {
  using Shape = BlockShape<M, N, KBytes, ChunkBytes, StageCount, RowPanels>;
  using Result = typename Shape::Result;
  using Atom = MmaAtom<false, true>;

  static_assert(M <= 64 && Shape::Chunk == 64 && Shape::Stages == 3 &&
                KBytes % 128 == 0);
  static constexpr int WeightSlices = 1;
  // With three K64 stages, two K128 activation slots cover both the
  // lookahead and the second use. Keep weight loads at K64 granularity.
  static constexpr int AChunk = 128;
  using Packets = uint4[Shape::NWarps * WeightSlices * MXWeightWords<false>];
  struct alignas(128) Stage {
    Packets packets;
  };
  static constexpr int ScratchBytes =
      sizeof(Stage) * Shape::Stages + 2 * M * AChunk;

  // Read the K64 weight codes and scales once. Each K32 half has its
  // own MX decode, E5M2 conversion and MMA. W2 reads the FP8 input
  // at the double-byte pitch of the original BF16 rows.
  template <bool Compact>
  __device__ __forceinline__ static void
  multiply(Result &result, const uint8_t *tile_a, const uint4 *pair_base,
           int warp_m, int warp_n, int lane, uint32_t origin) {
    using Activation = copy::ActivationCopy<AChunk>;
    static_assert(N == 256 && Shape::MWarps == 1 && RowPanels >= 3);
    constexpr int Batch = 2;
    constexpr int Words = MXWeightWords<Compact>;
    const MxFp4Decoder decoder(lane);
#pragma unroll
    for (int block = 0; block < WeightSlices; ++block) {
      const uint4 *packet = pair_base + block * 2 * Words;
      const int stripe = warp_n % 2;
      const auto *scales =
          reinterpret_cast<const uint32_t *>(packet + 2 * Shape::BWords);
      // Each N64 stripe uses eight uint32 words of compact deltas or
      // 32 words of full exponents. Adding a delta cannot carry across bytes.
      const uint32_t scale =
          Compact
              ? origin + ((scales[stripe * 8 + lane % 8] >> (2 * (lane / 8))) &
                          0x03030303u)
              : scales[stripe * 32 + lane];
      uint4 codes[Shape::NPanels];
#pragma unroll
      for (int n = 0; n < Shape::NPanels; ++n)
        codes[n] = packet[stripe * Shape::BWords + n * 32 + lane];

#pragma unroll
      for (int k = 0; k < 2; ++k) {
        uint4 av[RowPanels];
#pragma unroll
        for (int m = 0; m < RowPanels; ++m)
          av[m] = Activation::load(tile_a, (warp_m * RowPanels + m) * 16,
                                   block * 2 + k);
        auto consume = [&](int n, const uint4 &weight) {
#pragma unroll
          for (int row = 0; row < RowPanels; ++row)
            Atom::fma(result.block[row][n], av[row], weight, 0, 0, 0, 0);
        };
#pragma unroll
        for (int base = 0; base < Shape::NPanels; base += Batch) {
          Accumulator decoded[Batch][2]{};
          uint4 bv[Batch];
          auto decode = [&](int j, int half) {
            isa::mma<true>(decoded[j][half].v, codes[base + j],
                           decoder.matrix(k, half), scale, 0x7f7f7f7fu,
                           base + j, 0);
          };
          auto pack = [&](int j) {
            bv[j] = decoder.pack(decoded[j][0], decoded[j][1]);
          };
          auto accumulate = [&](int j) { consume(base + j, bv[j]); };
          decode(0, 0);
          decode(1, 0);
          decode(0, 1);
          decode(1, 1);
          isa::schedule_boundary();
          pack(0);
          pack(1);
          isa::schedule_boundary();
          accumulate(0);
          accumulate(1);
        }
      }
    }
  }

  template <int CycleCount, bool Compact, class Prefetch>
  __device__ __forceinline__ static Result
  run(const uint8_t *a, const uint4 *b, int rows, Stage *stages,
      const uint32_t *ready, uint32_t epoch, uint32_t origin,
      Prefetch prefetch) {
    constexpr int weight_words = MXWeightWords<Compact>;
    auto slot_for = [&](int k) -> Stage & { return stages[k % Shape::Stages]; };
    const int warp = int(isa::first_lane(threadIdx.x / 32));
    const int warp_m = warp % Shape::MWarps;
    const int warp_n = warp / Shape::MWarps;
    const int lane = threadIdx.x % 32;

    a = uniform_address(a);
    b = uniform_address(b);
    rows = isa::first_lane(rows);
    auto activation = [&](int k) -> uint8_t * {
      return reinterpret_cast<uint8_t *>(stages + Shape::Stages) +
             ((k / 2) % 2) * M * AChunk + (k % 2) * Shape::Chunk;
    };
    auto issue = [&](int k, Stage &stage) {
      if (warp > 0 && warp <= Shape::NWarps / 2) {
        constexpr int words = 2 * WeightSlices * weight_words;
        constexpr int width = Compact ? Shape::Chunk : copy_width<words>;
        copy::WeightCopy<words, Shape::KGroups, width, true>::issue(
            stage.packets, b, warp - 1, k);
      }
      if (warp == 0) {
        if (k == 0)
          wait_tile(ready, epoch);
        // Commit on every step, including odd steps with no A
        // copy, so wait_group counts the same K64 steps for A and B.
        if ((k & 1) == 0)
          isa::copy_swizzled_rows<M, AChunk>(activation(k), a, rows, AStride,
                                             k * Shape::Chunk);
      }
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
      const auto *tile_a = activation(k);
      const auto *pair_base =
          stage.packets + (warp_n / 2) * 2 * WeightSlices * weight_words;
      multiply<Compact>(result, tile_a, pair_base, warp_m, warp_n, lane,
                        origin);
    };
    constexpr int Step = Shape::Stages * CycleCount;
    constexpr int Steady = (Shape::KGroups - Ahead) / Step * Step;
    constexpr int LoopEnd = Shape::KGroups - Ahead;
    for (int base = 0; base < LoopEnd; base += Step) {
#pragma unroll
      for (int slot = 0; slot < Step; ++slot) {
        if constexpr (LoopEnd > Steady)
          if (slot == LoopEnd - Steady && base == Steady)
            break;
        isa::wait_group<Ahead - 1>();
        __syncthreads();
        const int k = base + slot;
        issue(k + Ahead, slot_for(slot + Ahead));
        // Keep the prefetch at the original tail boundary. Test only
        // slot zero in the longer, partially unrolled iteration.
        if constexpr (LoopEnd > Steady)
          if (slot == 0 && base == Steady)
            prefetch();
        compute(k);
      }
    }
#pragma unroll
    for (int k = LoopEnd; k < Shape::KGroups; ++k) {
      if (k + Ahead <= Shape::KGroups)
        isa::wait_group<Ahead - 1>();
      else
        isa::wait_all();
      __syncthreads();
      // The operand loaders have acquired the input and joined this
      // CTA barrier even if the main loop did not run. Prefetch the
      // epilogue inputs while the last MMA stages are still in flight.
      if (k == Steady)
        prefetch();
      compute(k);
    }
    return result;
  }
};

} // namespace mma

// Routed and shared compute
struct TileGeometry {
  static constexpr int N = 256;
  // W2 reuses W1's BF16 rows with a double-byte pitch.
  template <int M, bool First>
  using Project =
      mma::FP8FP4Project<M, N, First ? H : I, 64, 3, M / 16, First ? H : 2 * I>;
  using Gate = Project<64, true>;
  using Down = Project<64, false>;
  static constexpr int Threads = Gate::Threads;
  static constexpr int Bytes =
      ts_meta::max(Gate::ScratchBytes, Down::ScratchBytes);
};

template <int Height, int Width, int Panels, int Stages, int Unroll>
struct SharedGeometry {
  static constexpr int M = Height;
  static constexpr int N = Width;
  static constexpr int Cycles = Unroll;
  // N128 tiles with four M panels per warp stream a pair of N64 weight panels.
  static constexpr int PacketWidth = N == 128 && Panels == 4 ? 64 : 0;
  using SharedGate = mma::DenseProject<M, N, H, Stages, Panels, PacketWidth>;
  using SharedDown = mma::DenseProject<M, N, I, Stages, Panels, PacketWidth>;
  static constexpr int Threads = SharedGate::Threads;
  static constexpr int Bytes =
      ts_meta::max(SharedGate::ScratchBytes, SharedDown::ScratchBytes);
};

template <bool First, int ProjectRows>
__device__ __forceinline__ void project_tile(const Launch &p, int idx, int col,
                                             const Tile &tile,
                                             uint8_t *memory) {
  constexpr int Rows = 64;
  using G = TileGeometry;
  using P = typename G::template Project<ProjectRows, First>;
  static_assert(P::Threads == G::Threads && P::ScratchBytes <= G::Bytes);
  constexpr int K = First ? H : I;
  constexpr int Columns = (First ? 2 * I : H) / G::N;
  // TileScale allocates all padded rows for one epoch.
  const int slot = idx;
  const int base = slot * Rows;
  const auto *a =
      (First ? p.grouped_x : p.mid) + int64_t(base) * (First ? H : 2 * I);
  const auto *weights = First ? p.w1 : p.w2;
  const bool compact = First ? p.options.w1_compact : p.options.w2_compact;
  // Only the activation warp waits for this tile. Other warps may
  // prefetch the first weight packets while dispatch or quantization runs.
  const uint32_t *ready = (First ? p.tile_ready : p.finished_first) + slot;
  RowScales<P::MPanels> scales;
  static_assert(P::ScratchBytes >= ProjectRows * G::N * sizeof(bf16));
  uint32_t descriptor = 0;
  uint64_t peer = 0;
  auto prefetch = [&]() {
    const int warp_m = (threadIdx.x / 32) % P::MWarps;
    scales.load((First ? p.grouped_sf : p.mid_sf) + base,
                First ? p.options.w1_inv_scale : p.options.w2_inv_scale,
                tile.rows, warp_m * P::MPanels * TileM, threadIdx.x % 32);
    if constexpr (!First) {
      // One descriptor per lane, striped across the four return warps.
      const int lane = threadIdx.x % 32;
      const int row = int(threadIdx.x / 32) + lane * (P::Threads / 32);
      descriptor = isa::load_bypass(p.return_rows + idx * Rows +
                                    min(row, tile.rows - 1));
      peer = reinterpret_cast<uint64_t>(p.peers[lane < p.ranks ? lane : 0] +
                                        p.return_offset);
    }
  };
  auto project = [&](auto narrow) {
    constexpr bool Narrow = decltype(narrow)::value;
    constexpr int N = Columns * G::N;
    constexpr int Words = mma::MXWeightWords<Narrow>;
    constexpr int64_t ColumnWords = int64_t(P::NWarps) * (K / 64) * Words;
    constexpr int64_t ExpertWords =
        Narrow ? compact_expert_bytes(N, K) / sizeof(uint4)
               : Columns * ColumnWords;
    const auto *expert = weights + tile.expert * ExpertWords;
    uint32_t origin = 0;
    if constexpr (Narrow) {
      const auto *origins =
          reinterpret_cast<const uint32_t *>(expert + Columns * ColumnWords);
      const int warp_n = threadIdx.x / 32 / P::MWarps;
      origin = isa::load_bypass(origins + (col * P::NWarps + warp_n) / 2);
    }
    return P::template run<4, Narrow>(
        a, expert + col * ColumnWords, tile.rows,
        reinterpret_cast<typename P::Stage *>(memory), ready, First ? Rows : 1,
        origin, prefetch);
  };
  auto acc =
      compact ? project(ts_meta::true_type{}) : project(ts_meta::false_type{});
  if constexpr (First) {
    store_gate<P>(p, acc, tile.rows, base, col, scales);
  } else {
    scale_down<P>(acc, scales);
    routed_staged_store<ProjectRows, G::N, P>(p, acc, tile.rows, col, memory,
                                              descriptor, peer);
  }
}

template <bool First, int Rows, typename Project, int Cycles>
__device__ __forceinline__ void
run_shared_tile(const Launch &p, int tile, int column, int teams,
                uint8_t *memory, const uint32_t *ready = nullptr,
                uint32_t expected = 0) {
  constexpr int K = First ? H : I;
  const int base = tile * Rows;
  const int rows = min(Rows, p.tokens - base);
  const auto *a = (First ? p.shared_x : p.shared_mid) + int64_t(base) * K;
  const int task = column * Project::NWarps;
  const auto *b =
      (First ? p.shared_w1 : p.shared_w2) + task * (K / 32) * Project::BWords;
  auto project = [&](auto *shape) {
    using P = ts_meta::remove_pointer_t<decltype(shape)>;
    static_assert(P::Threads == Project::Threads &&
                  P::ScratchBytes <= Project::ScratchBytes);
    // Reuse the SE weights in L2 across independent M tiles.
    auto multiply = [&](auto streaming) {
      return P::template run < decltype(streaming)::value, Cycles,
             !First &&
                 !TS_NATURAL > (a, b, rows,
                                reinterpret_cast<typename P::Stage *>(memory),
                                ready, expected);
    };
    const auto acc = teams > 1 ? multiply(ts_meta::false_type{})
                               : multiply(ts_meta::true_type{});
    shared_epilogue<First, P>(p, acc, rows, base, task);
  };
  // On a half-full M128 tile each M warp can drop two M16 panels
  // without changing the tile stride or gate and quantization credits.
  if constexpr (Rows == 128 && Project::MPanels == 4) {
    using Half =
        mma::DenseProject<64, Project::NWarps * 64, K, Project::Stages, 2>;
    if (rows <= 64)
      return project(static_cast<Half *>(nullptr));
  }
  project(static_cast<Project *>(nullptr));
}
} // namespace ts_flash
