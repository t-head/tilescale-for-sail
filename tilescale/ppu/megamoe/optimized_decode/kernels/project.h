#pragma once

// One output tile per job. Each block consumes the full K dimension. GEMM2
// acquires all column completions for its input row tile.

template <bool Down, bool Direct, bool Live, int KBlock = DECODE_K,
          bool BulkScales = false, bool Coalesced = false>
#if TS_RANKS == 4 && TS_CAPACITY == 2
__device__ __forceinline__ void
project_tile(const Args &a, int job, DecodeStage<KBlock> (&stages)[2],
             int successor = -1, bool first = false, int first_descriptor = -1,
             int initial_count = -1) {
#elif TS_RANKS == 8 && TS_CAPACITY == 1
__device__ __forceinline__ void
project_tile(const Args &a, int job, DecodeStage<KBlock> (&stages)[2],
             int first_descriptor = -1, int initial_count = -1) {
#elif (TS_RANKS == 4 && TS_CAPACITY == 4) || (TS_RANKS == 8 && TS_CAPACITY == 8)
__device__ __forceinline__ void
project_tile(const Args &a, int job, DecodeStage<KBlock> (&stages)[2],
             int successor = -1, bool first = false, U32 return_tag = 1u) {
#elif (TS_RANKS == 4 &&                                                        \
       (TS_CAPACITY == 1 || TS_CAPACITY == 64 || TS_CAPACITY == 128)) ||       \
    (TS_RANKS == 8 && TS_CAPACITY >= 64)
__device__ __forceinline__ void project_tile(const Args &a, int job,
                                             DecodeStage<KBlock> (&stages)[2]) {
#else
__device__ __forceinline__ void
project_tile(const Args &a, int job, DecodeStage<KBlock> (&stages)[2],
             int successor = -1, bool first = false) {
#endif
  constexpr int K = Down ? I : H, N = Down ? H : 2 * I;
  constexpr int Stripes = N / DECODE_COLS, KStages = K / KBlock;
  const int tile = job / Stripes;
#if TS_RANKS == 4 && TS_CAPACITY == 64
  const int row0 = 16 * tile, desc = a.tiles[tile];
  const int expert = Live ? desc & 0xff : desc;
  const int col0 = job % Stripes * DECODE_COLS;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row_pair = lane / 4 * 2;
#elif (TS_RANKS == 4 && TS_CAPACITY == 2) || (TS_RANKS == 8 && TS_CAPACITY == 1)
  const int row0 = 16 * tile,
            desc = first_descriptor >= 0 ? first_descriptor : a.tiles[tile];
  const int expert = Live ? desc & 0xff : desc;
  const int col0 = (Down ? permute_column(job) : job % Stripes) * DECODE_COLS;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row_pair = lane / 4 * 2;
#elif (TS_RANKS == 4 && TS_CAPACITY == 128) ||                                 \
    (TS_RANKS == 8 && TS_CAPACITY >= 64)
  const int row0 = 32 * tile, desc = a.tiles[tile];
  const int expert = Live ? desc & 0xff : desc;
  const int col0 = job % Stripes * DECODE_COLS;
  const int lane = threadIdx.x % 32,
            warp = threadIdx.x / 32 % (DECODE_COLS / 64);
  const int band = threadIdx.x / (DECODE_COLS / 2);
  const int row_pair = lane / 4 * 2 + band * 16;
#else
  const int row0 = 16 * tile, desc = a.tiles[tile];
  const int expert = Live ? desc & 0xff : desc;
  const int col0 = (Down ? permute_column(job) : job % Stripes) * DECODE_COLS;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row_pair = lane / 4 * 2;
#endif
  const int warp_col = warp * 64;
  static_assert(DECODE_ROWS * (DECODE_K / 32) == THREADS);
  const int live = Live ? desc >> 8 : DECODE_ROWS;
#if TS_CAPACITY >= 64
  const int next = job + gridDim.x;
  const bool validNext = next < a.offset[E] * Stripes;
#if TS_RANKS == 8 && TS_CAPACITY == 64
  uint64_t dest[2] = {};
  if constexpr (Down) {
#pragma unroll
    for (int p = 0; p < 2; ++p)
      if (row_pair + p < live)
        dest[p] = reinterpret_cast<const uint64_t *>(
            a.source_slot)[row0 + row_pair + p];
  }
#elif TS_CAPACITY == 128
  __shared__ uint64_t early[32];
  if constexpr (Down) {
    if (threadIdx.x < live)
      early[threadIdx.x] =
          reinterpret_cast<const uint64_t *>(a.source_slot)[row0 + threadIdx.x];
  }
#endif
  float acc[4][8] = {};
  if (job < gridDim.x)
    prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
        stages[0], a, row0, expert, col0, 0, live);
#if TS_RANKS == 8 && TS_CAPACITY == 64
  constexpr bool early_prefetch = Down;
  if (!early_prefetch || job < gridDim.x)
    prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
        stages[1], a, row0, expert, col0, KBlock, live);
#else
  prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
      stages[1], a, row0, expert, col0, KBlock, live);
#endif
#pragma unroll 2
  for (int step = 0; step < KStages; ++step) {
    if (step + 1 < KStages || validNext)
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
  const int next = successor >= 0 ? successor : job + gridDim.x;
  const bool validNext = next < a.offset[E] * Stripes;
  const int active_tiles = a.offset[E];
#if TS_CAPACITY == 32
  const int grid_workers = int(gridDim.x), lane_in_grid = int(blockIdx.x);
  const int tail_jobs = (active_tiles * (2 * I / DECODE_COLS)) % grid_workers;
  const int free_workers = grid_workers - tail_jobs;
  const int down_job = lane_in_grid < tail_jobs
                           ? free_workers * (3 + 1) + lane_in_grid
                           : lane_in_grid - tail_jobs;
#else
  const int lane_in_grid = int(blockIdx.x);
  const int down_job = plan_handoff(active_tiles).first;
#endif
  const bool cross_projection =
      !Down && !validNext && down_job < active_tiles * (H / DECODE_COLS);
  const bool prefetched_down =
      Down && first && (lane_in_grid < active_tiles * (2 * I / DECODE_COLS));
  float acc[4][8] = {};
#if TS_RANKS == 8 && TS_CAPACITY == 8
  static_assert(KBlock == 256 && Live && Direct == Down && BulkScales);
  static_assert(DECODE_COLS == 128 && KStages % 2 == 0 && kTileRows <= 16);
  static_assert(sizeof(stages[0].xs[0]) == 8 && sizeof(stages[0].ws) == 256);
  constexpr int Held = 2;
  constexpr bool Gather = false && !Down;
  const int logical_position = (lane % 8) * 2 + lane / 16;
  const U32 input_offset =
      fragment_offset(logical_position < live ? logical_position : 0, lane);
  const U32 weight_offset = fragment_offset(logical_position, lane);
  const int frag_lo = row_pair < live ? row_pair : 0;
  const int frag_hi = row_pair + 1 < live ? row_pair + 1 : 0;
#elif TS_RANKS == 8 && TS_CAPACITY >= 16
  static_assert(KBlock == 256 && Live && Direct == Down && BulkScales);
  static_assert(DECODE_COLS == 128 && KStages % 2 == 0 && kTileRows <= 16);
  static_assert(sizeof(stages[0].xs[0]) == 8 && sizeof(stages[0].ws) == 256);
  constexpr int Held = 4;
  constexpr bool Gather = false && !Down;
  const int logical_position = (lane % 8) * 2 + lane / 16;
  const U32 input_offset =
      fragment_offset(logical_position < live ? logical_position : 0, lane);
  const U32 weight_offset = fragment_offset(logical_position, lane);
  const int frag_lo = row_pair < live ? row_pair : 0;
  const int frag_hi = row_pair + 1 < live ? row_pair + 1 : 0;
#endif
  if (successor >= 0 ? first : job < gridDim.x)
    prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
        stages[0], a, row0, expert, col0, 0, live, prefetched_down);
  constexpr bool early_prefetch = !Down;
  if (!early_prefetch || (successor >= 0 ? first : job < gridDim.x))
    prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
        stages[1], a, row0, expert, col0, KBlock, live, prefetched_down);
#if TS_RANKS == 8
  int tile_offset[kBands] = {};
  if constexpr (Gather) {
#pragma unroll
    for (int b = 0; b < kBands; ++b) {
      const int r = int(threadIdx.x) / 8 + b * 8;
      if (r < live)
        tile_offset[b] = kPayloadOffset + a.row_token[row0 + r] * META;
    }
  }
#endif
#pragma unroll 2
  for (int step = 0; step < KStages; ++step) {
    if (step + 1 < KStages || validNext || cross_projection)
#else
#if TS_RANKS == 4 && TS_CAPACITY == 1
  const int next = job + gridDim.x;
  const bool validNext = next < a.offset[E] * Stripes;
  const int active_tiles = a.offset[E];
  const int down_job = blockIdx.x;
#elif TS_RANKS == 4 && TS_CAPACITY == 2
  const int next = successor >= 0 ? successor : job + gridDim.x;
  const bool validNext =
      next < (initial_count >= 0 ? initial_count : a.offset[E]) * Stripes;
  const int active_tiles = (initial_count >= 0 ? initial_count : a.offset[E]);
  const int grid_workers = int(gridDim.x), lane_in_grid = int(blockIdx.x);
  const int tail_jobs = (active_tiles * (2 * I / DECODE_COLS)) % grid_workers;
  const int free_workers = grid_workers - tail_jobs;
  const int down_job = lane_in_grid < tail_jobs
                           ? free_workers * (3 + 1) + lane_in_grid
                           : lane_in_grid - tail_jobs;
#elif TS_RANKS == 8 && TS_CAPACITY == 1
  const int next = job + gridDim.x;
  const bool validNext = next < a.offset[E] * Stripes;
  const int active_tiles = a.offset[E];
  const int down_job = first_down_job(active_tiles);
#elif TS_RANKS == 8 && TS_CAPACITY == 4
  const int next = successor >= 0 ? successor : job + gridDim.x;
  const bool validNext = next < a.offset[E] * Stripes;
  const int active_tiles = a.offset[E];
  const int lane_in_grid = int(blockIdx.x);
  const int down_job = plan_handoff(active_tiles).first;
#else
  const int next = successor >= 0 ? successor : job + gridDim.x;
  const bool validNext = next < a.offset[E] * Stripes;
  const int active_tiles = a.offset[E];
  const int grid_workers = int(gridDim.x), lane_in_grid = int(blockIdx.x);
  const int tail_jobs = (active_tiles * (2 * I / DECODE_COLS)) % grid_workers;
  const int free_workers = grid_workers - tail_jobs;
  const int down_job = lane_in_grid < tail_jobs
                           ? free_workers * (3 + 1) + lane_in_grid
                           : lane_in_grid - tail_jobs;
#endif
  const bool cross_projection =
      !Down && !validNext && down_job < active_tiles * (H / DECODE_COLS);
  const bool prefetched_down =
#if TS_RANKS == 4 && TS_CAPACITY == 1
      Down && job < gridDim.x && (job < active_tiles * (2 * I / DECODE_COLS));
  float acc[4][8] = {};
  static_assert(KBlock == 256 && Live && Direct == Down && BulkScales);
  static_assert(DECODE_COLS == 128 && KStages % 2 == 0 && kTileRows <= 16);
  static_assert(sizeof(stages[0].xs[0]) == 8 && sizeof(stages[0].ws) == 256);
  constexpr int Held = 4;
  constexpr bool Gather = false && !Down;
  const int logical_position = (lane % 8) * 2 + lane / 16;
  const U32 input_offset =
      fragment_offset(logical_position < live ? logical_position : 0, lane);
  const U32 weight_offset = fragment_offset(logical_position, lane);
  const int frag_lo = row_pair < live ? row_pair : 0;
  const int frag_hi = row_pair + 1 < live ? row_pair + 1 : 0;
  const int row_pair_index = warp_col / 2 + (lane % 4) * 8 + lane / 4;
  if (job < gridDim.x)
#elif TS_RANKS == 8 && TS_CAPACITY == 1
      Down && job < gridDim.x &&
      (int(blockIdx.x) < active_tiles * (2 * I / DECODE_COLS));
  float acc[4][8] = {};
  static_assert(KBlock == 256 && Live && Direct == Down && BulkScales);
  static_assert(DECODE_COLS == 128 && KStages % 2 == 0 && kTileRows <= 16);
  static_assert(sizeof(stages[0].xs[0]) == 8 && sizeof(stages[0].ws) == 256);
  constexpr int Held = 2;
  constexpr bool Gather = false && !Down;
  const int logical_position = (lane % 8) * 2 + lane / 16;
  const U32 input_offset =
      fragment_offset(logical_position < live ? logical_position : 0, lane);
  const U32 weight_offset = fragment_offset(logical_position, lane);
  const int frag_lo = row_pair < live ? row_pair : 0;
  const int frag_hi = row_pair + 1 < live ? row_pair + 1 : 0;
  const int row_pair_index = warp_col / 2 + (lane % 4) * 8 + lane / 4;
  if (job < gridDim.x)
#elif TS_RANKS == 8 && TS_CAPACITY == 4
      Down && first && (lane_in_grid < active_tiles * (2 * I / DECODE_COLS));
  float acc[4][8] = {};
  static_assert(KBlock == 256 && Live && Direct == Down && BulkScales);
  static_assert(DECODE_COLS == 128 && KStages % 2 == 0 && kTileRows <= 16);
  static_assert(sizeof(stages[0].xs[0]) == 8 && sizeof(stages[0].ws) == 256);
  constexpr int Held = 4;
  constexpr bool Gather = false && !Down;
  const int logical_position = (lane % 8) * 2 + lane / 16;
  const U32 input_offset =
      fragment_offset(logical_position < live ? logical_position : 0, lane);
  const U32 weight_offset = fragment_offset(logical_position, lane);
  const int frag_lo = row_pair < live ? row_pair : 0;
  const int frag_hi = row_pair + 1 < live ? row_pair + 1 : 0;
  if (successor >= 0 ? first : job < gridDim.x)
#elif TS_CAPACITY == 2
      Down && first && (lane_in_grid < active_tiles * (2 * I / DECODE_COLS));
  float acc[4][8] = {};
  static_assert(KBlock == 256 && Live && Direct == Down && BulkScales);
  static_assert(DECODE_COLS == 128 && KStages % 2 == 0 && kTileRows <= 16);
  static_assert(sizeof(stages[0].xs[0]) == 8 && sizeof(stages[0].ws) == 256);
  constexpr int Held = 2;
  constexpr bool Gather = false && !Down;
  const int logical_position = (lane % 8) * 2 + lane / 16;
  const U32 input_offset =
      fragment_offset(logical_position < live ? logical_position : 0, lane);
  const U32 weight_offset = fragment_offset(logical_position, lane);
  const int frag_lo = row_pair < live ? row_pair : 0;
  const int frag_hi = row_pair + 1 < live ? row_pair + 1 : 0;
  const int row_pair_index = warp_col / 2 + (lane % 4) * 8 + lane / 4;
  if (successor >= 0 ? first : job < gridDim.x)
#else
      Down && first && (lane_in_grid < active_tiles * (2 * I / DECODE_COLS));
  float acc[4][8] = {};
  if (successor >= 0 ? first : job < gridDim.x)
#endif
    prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
        stages[0], a, row0, expert, col0, 0, live, prefetched_down);
#if TS_RANKS == 4 && TS_CAPACITY == 4
  prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
      stages[1], a, row0, expert, col0, KBlock, live, prefetched_down);
#elif TS_RANKS == 4 && TS_CAPACITY == 8
  constexpr bool early_prefetch = !Down;
  if (!early_prefetch || (successor >= 0 ? first : job < gridDim.x))
    prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
        stages[1], a, row0, expert, col0, KBlock, live, prefetched_down);
#else
  prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
      stages[1], a, row0, expert, col0, KBlock, live, prefetched_down);
  int tile_offset[kBands] = {};
  if constexpr (Gather) {
#pragma unroll
    for (int b = 0; b < kBands; ++b) {
      const int r = int(threadIdx.x) / 8 + b * 8;
      if (r < live)
        tile_offset[b] =
            kPayloadOffset + (a.row_token[row0 + r] & 65535) * META;
    }
  }
#endif
#pragma unroll 2
  for (int step = 0; step < KStages; ++step) {
    if (step + 1 < KStages || validNext || cross_projection)
#endif
      wait_for_stage<1>();
    else
      wait_for_stage<0>();
    __syncthreads();
    auto &stage = stages[step % 2];
#if TS_RANKS == 8 && TS_CAPACITY == 4
    const U32 input_address =
        static_cast<U32>(__cvta_generic_to_shared(stage.x));
    const U32 weight_address =
        static_cast<U32>(__cvta_generic_to_shared(stage.w[warp_col]));
    U32 weight_scale;
    __builtin_memcpy(
        &weight_scale,
        reinterpret_cast<const uint8_t *>(stage.ws) + 4 * threadIdx.x, 4);
    const U32 slot_bias = Down ? a.base2 : a.base1;
    uint64_t input_lo, input_hi;
    __builtin_memcpy(&input_lo, stage.xs[frag_lo], 8);
    __builtin_memcpy(&input_hi, stage.xs[frag_hi], 8);
#pragma unroll
    for (int k = 0; k < 4 - Held; ++k) {
      Fragment now;
      read_fragment(now, k, input_address, weight_address, input_offset,
                    weight_offset, input_lo, input_hi, weight_scale, slot_bias);
      apply_fragment(acc, now);
    }
    Fragment tail_position[Held ? Held : 1];
#pragma unroll
    for (int h = 0; h < Held; ++h)
      read_fragment(tail_position[h], 4 - Held + h, input_address,
                    weight_address, input_offset, weight_offset, input_lo,
                    input_hi, weight_scale, slot_bias);
    __syncthreads();
    if (step + 2 < KStages) {
      if constexpr (Gather) {
        prefetch_stage<false, false, false, 256, false, true, true>(
            stage, a, row0, expert, col0, (step + 2) * 256, live);
        prefetch_fragment(stage, a, tile_offset, live, step + 2);
      } else {
        prefetch_stage<Down, Down, true, 256, true, true, true>(
            stage, a, row0, expert, col0, (step + 2) * 256, live);
      }
    } else if (step + 2 == KStages && validNext) {
#elif TS_RANKS == 8 && TS_CAPACITY == 64
    if (band == 0 || live > 16) {
#pragma unroll
      for (int k = 0; k < KBlock / 64; ++k) {
        U32 av[4];
        load_decode_fragment(decode_fragment_ptr < KBlock,
                             Down && Direct > (stage.x, band, k, lane, live),
                             av);
        const U32 a1 = av[1];
        av[1] = av[2];
        av[2] = a1;
        const int lo = row_pair < live ? row_pair : 0;
        const int hi = row_pair + 1 < live ? row_pair + 1 : 0;
        const U32 scale_a = U32(stage.xs[lo][k]) | (U32(stage.xs[hi][k]) << 16);
        const int scale_row = warp_col + (lane % 4) * 16 + (row_pair % 16);
        U32 scale_b;
        scale_b = unpack_exp(stage.ws, (DECODE_COLS * k + scale_row) / 2,
                             (Down ? a.base2 : a.base1));
#pragma unroll
        for (int offset = 0; offset < 4; offset += 2) {
          U32 fragments[2][4];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int atom = offset + i;
            load_decode_fragment(decode_fragment_ptr<KBlock, true>(
                                     stage.w, warp * 4 + atom, k, lane),
                                 fragments[i]);
          }
          if (offset == 0) {
            mma<0>(acc[0], av, fragments[0], scale_a, scale_b);
            mma<1>(acc[1], av, fragments[1], scale_a, scale_b);
          } else {
            mma<2>(acc[2], av, fragments[0], scale_a, scale_b);
            mma<3>(acc[3], av, fragments[1], scale_a, scale_b);
          }
        }
      }
    }
    __syncthreads();
    if (step + 2 < KStages) {
      prefetch_stage<Down, Down && Direct, true, KBlock, true, true,
                     BulkScales>(stage, a, row0, expert, col0,
                                 (step + 2) * KBlock, live);
    } else if (validNext && (step + 2 == KStages || early_prefetch)) {
#elif TS_RANKS == 4 && (TS_CAPACITY == 4 || TS_CAPACITY == 64)
#pragma unroll
    for (int k = 0; k < KBlock / 64; ++k) {
      U32 av[4];
      load_decode_fragment(decode_fragment_ptr < KBlock,
                           Down && Direct > (stage.x, 0, k, lane, live), av);
      const U32 a1 = av[1];
      av[1] = av[2];
      av[2] = a1;
      const int lo = row_pair < live ? row_pair : 0;
      const int hi = row_pair + 1 < live ? row_pair + 1 : 0;
      const U32 scale_a = U32(stage.xs[lo][k]) | (U32(stage.xs[hi][k]) << 16);
      const int scale_row = warp_col + (lane % 4) * 16 + row_pair;
      U32 scale_b;
      scale_b = unpack_exp(stage.ws, (DECODE_COLS * k + scale_row) / 2,
                           (Down ? a.base2 : a.base1));
#pragma unroll
      for (int offset = 0; offset < 4; offset += 2) {
        U32 fragments[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int atom = offset + i;
          load_decode_fragment(decode_fragment_ptr<KBlock, true>(
                                   stage.w, warp * 4 + atom, k, lane),
                               fragments[i]);
        }
        if (offset == 0) {
          mma<0>(acc[0], av, fragments[0], scale_a, scale_b);
          mma<1>(acc[1], av, fragments[1], scale_a, scale_b);
        } else {
          mma<2>(acc[2], av, fragments[0], scale_a, scale_b);
          mma<3>(acc[3], av, fragments[1], scale_a, scale_b);
        }
      }
    }
    __syncthreads();
    if (step + 2 < KStages) {
      prefetch_stage<Down, Down && Direct, true, KBlock, true, true,
                     BulkScales>(stage, a, row0, expert, col0,
                                 (step + 2) * KBlock, live);
    } else if (step + 2 == KStages && validNext) {
#elif TS_CAPACITY == 128
  if (band == 0 || live > 16) {
#pragma unroll
    for (int k = 0; k < KBlock / 64; ++k) {
      U32 av[4];
      load_decode_fragment(decode_fragment_ptr < KBlock,
                           Down && Direct > (stage.x, band, k, lane, live), av);
      const U32 a1 = av[1];
      av[1] = av[2];
      av[2] = a1;
      const int lo = row_pair < live ? row_pair : 0;
      const int hi = row_pair + 1 < live ? row_pair + 1 : 0;
      const U32 scale_a = U32(stage.xs[lo][k]) | (U32(stage.xs[hi][k]) << 16);
      const int scale_row = warp_col + (lane % 4) * 16 + (row_pair % 16);
      U32 scale_b;
      scale_b = unpack_exp(stage.ws, (DECODE_COLS * k + scale_row) / 2,
                           (Down ? a.base2 : a.base1));
#pragma unroll
      for (int offset = 0; offset < 4; offset += 2) {
        U32 fragments[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int atom = offset + i;
          load_decode_fragment(decode_fragment_ptr<KBlock, true>(
                                   stage.w, warp * 4 + atom, k, lane),
                               fragments[i]);
        }
        if (offset == 0) {
          mma<0>(acc[0], av, fragments[0], scale_a, scale_b);
          mma<1>(acc[1], av, fragments[1], scale_a, scale_b);
        } else {
          mma<2>(acc[2], av, fragments[0], scale_a, scale_b);
          mma<3>(acc[3], av, fragments[1], scale_a, scale_b);
        }
      }
    }
  }
  __syncthreads();
  if (step + 2 < KStages) {
    prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
        stage, a, row0, expert, col0, (step + 2) * KBlock, live);
  } else if (step + 2 == KStages && validNext) {
#elif TS_RANKS == 4 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32
#pragma unroll
  for (int k = 0; k < KBlock / 64; ++k) {
    U32 av[4];
    load_decode_fragment(decode_fragment_ptr < KBlock,
                         Down && Direct > (stage.x, 0, k, lane, live), av);
    const U32 a1 = av[1];
    av[1] = av[2];
    av[2] = a1;
    const int lo = row_pair < live ? row_pair : 0;
    const int hi = row_pair + 1 < live ? row_pair + 1 : 0;
    const U32 scale_a = U32(stage.xs[lo][k]) | (U32(stage.xs[hi][k]) << 16);
    const int scale_row = warp_col + (lane % 4) * 16 + row_pair;
    U32 scale_b;
    scale_b = unpack_exp(stage.ws, (DECODE_COLS * k + scale_row) / 2,
                         (Down ? a.base2 : a.base1));
#pragma unroll
    for (int offset = 0; offset < 4; offset += 2) {
      U32 fragments[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int atom = offset + i;
        load_decode_fragment(decode_fragment_ptr<KBlock, true>(
                                 stage.w, warp * 4 + atom, k, lane),
                             fragments[i]);
      }
      if (offset == 0) {
        mma<0>(acc[0], av, fragments[0], scale_a, scale_b);
        mma<1>(acc[1], av, fragments[1], scale_a, scale_b);
      } else {
        mma<2>(acc[2], av, fragments[0], scale_a, scale_b);
        mma<3>(acc[3], av, fragments[1], scale_a, scale_b);
      }
    }
  }
  __syncthreads();
  if (step + 2 < KStages) {
    prefetch_stage<Down, Down && Direct, true, KBlock, true, true, BulkScales>(
        stage, a, row0, expert, col0, (step + 2) * KBlock, live);
  } else if (validNext && (step + 2 == KStages || early_prefetch)) {
#elif TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32
const U32 input_address = static_cast<U32>(__cvta_generic_to_shared(stage.x));
const U32 weight_address =
    static_cast<U32>(__cvta_generic_to_shared(stage.w[warp_col]));
U32 weight_scale;
__builtin_memcpy(&weight_scale,
                 reinterpret_cast<const uint8_t *>(stage.ws) + 4 * threadIdx.x,
                 4);
const U32 slot_bias = Down ? a.base2 : a.base1;
uint64_t input_lo, input_hi;
__builtin_memcpy(&input_lo, stage.xs[frag_lo], 8);
__builtin_memcpy(&input_hi, stage.xs[frag_hi], 8);
#pragma unroll
for (int k = 0; k < 4 - Held; ++k) {
  Fragment now;
  read_fragment(now, k, input_address, weight_address, input_offset,
                weight_offset, input_lo, input_hi, weight_scale, slot_bias);
  apply_fragment(acc, now);
}
Fragment tail_position[Held ? Held : 1];
#pragma unroll
for (int h = 0; h < Held; ++h)
  read_fragment(tail_position[h], 4 - Held + h, input_address, weight_address,
                input_offset, weight_offset, input_lo, input_hi, weight_scale,
                slot_bias);
__syncthreads();
if (step + 2 < KStages) {
  if constexpr (Gather) {
    prefetch_stage<false, false, false, 256, false, true, true>(
        stage, a, row0, expert, col0, (step + 2) * 256, live);
    prefetch_fragment(stage, a, tile_offset, live, step + 2);
  } else {
    prefetch_stage<Down, Down, true, 256, true, true, true>(
        stage, a, row0, expert, col0, (step + 2) * 256, live);
  }
} else if (validNext && (step + 2 == KStages || early_prefetch)) {
#else
const U32 input_address = static_cast<U32>(__cvta_generic_to_shared(stage.x));
const U32 weight_address =
    static_cast<U32>(__cvta_generic_to_shared(stage.w[warp_col]));
const auto *weight_scale =
    reinterpret_cast<const uint8_t *>(stage.ws) + row_pair_index;
const U32 slot_bias = Down ? a.base2 : a.base1;
uint64_t input_lo, input_hi;
__builtin_memcpy(&input_lo, stage.xs[frag_lo], 8);
__builtin_memcpy(&input_hi, stage.xs[frag_hi], 8);
#pragma unroll
for (int k = 0; k < 4 - Held; ++k) {
  Fragment now;
  read_fragment(now, k, input_address, weight_address, input_offset,
                weight_offset, input_lo, input_hi, weight_scale, slot_bias);
  apply_fragment(acc, now);
}
Fragment tail_position[Held ? Held : 1];
#pragma unroll
for (int h = 0; h < Held; ++h)
  read_fragment(tail_position[h], 4 - Held + h, input_address, weight_address,
                input_offset, weight_offset, input_lo, input_hi, weight_scale,
                slot_bias);
__syncthreads();
if (step + 2 < KStages) {
  if constexpr (Gather) {
    prefetch_stage<false, false, false, 256, false, true, true>(
        stage, a, row0, expert, col0, (step + 2) * 256, live);
    prefetch_fragment(stage, a, tile_offset, live, step + 2);
  } else {
    prefetch_stage<Down, Down, true, 256, true, true, true>(
        stage, a, row0, expert, col0, (step + 2) * 256, live);
  }
} else if (step + 2 == KStages && validNext) {
#endif
      const int t = next / Stripes, v = a.tiles[t];
      prefetch_stage<Down, Down && Direct, true, KBlock, true, true,
#if TS_CAPACITY >= 64
#if TS_RANKS == 4 && TS_CAPACITY == 64
                     BulkScales>(stage, a, t * 16, v & 255,
                                 next % Stripes * DECODE_COLS, 0, v >> 8);
#elif TS_RANKS == 8 && TS_CAPACITY == 64
                     BulkScales>(stage, a, t * 32, v & 255,
                                 next % Stripes * DECODE_COLS,
                                 (step + 2 - KStages) * KBlock, v >> 8);
#else
                     BulkScales>(stage, a, t * 32, v & 255,
                                 next % Stripes * DECODE_COLS, 0, v >> 8);
#endif
    }
  }
#if TS_RANKS == 4 && TS_CAPACITY == 64
  if constexpr (Down && Direct && Coalesced) {
    static_assert(DECODE_ROWS * DECODE_COLS * sizeof(BF) <= sizeof(stages));
    auto *out_tile = reinterpret_cast<uint4 *>(stages[1].w);
#pragma unroll
    for (int p = 0; p < 2; ++p)
      stage_fc2_fragment<DECODE_COLS>(out_tile, row_pair + p, warp_col, lane,
                                      acc, p);
    __syncthreads();
    store_staged_fc2<DECODE_COLS, DECODE_COLS / 2, true>(a, out_tile, row0,
                                                         col0, live);
    return;
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int row = row0 + row_pair + p;
    if constexpr (Down && Direct) {
      store_decode_fc2_peer(a, row, col0, warp_col, lane, acc, p);
    } else if constexpr (Down) {
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        auto *dst =
            a.fc2 + row * N + col0 + warp_col + atom * 16 + lane % 4 * 4;
        store_fc2x4(dst, acc[atom], p);
      }
    } else {
#elif TS_RANKS == 8 && TS_CAPACITY == 64
  if constexpr (Down) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      constexpr bool Native = false, Wide = false;
      const int row = row_pair + p;
      constexpr U32 mask = 0xffffffff;
      const bool odd = lane & 1;
      uint4 values[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        uint2 low, high;
        U32 pack[2][2];
#pragma unroll
        for (int atom = 0; atom < 2; ++atom) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float a0 = acc[side * 2 + atom][2 * p + j],
                  a1 = acc[side * 2 + atom][4 + 2 * p + j];
            if constexpr (Native) {
              auto pair = TS_PPU_FLOATS2BF162_RN(a0, a1);
              __builtin_memcpy(&pack[atom][j], &pair, 4);
            } else {
              pack[atom][j] =
                  U32(TS_PPU_BF16_AS_USHORT(TS_PPU_FLOAT2BF16(a0))) |
                  (U32(TS_PPU_BF16_AS_USHORT(TS_PPU_FLOAT2BF16(a1))) << 16);
            }
          }
        }
        const U32 v0 = __shfl_xor_sync(mask, pack[!odd][0], 1);
        const U32 v1 = __shfl_xor_sync(mask, pack[!odd][1], 1);
        if (!odd)
          values[side] = {pack[0][0], pack[0][1], v0, v1};
        else
          values[side] = {v0, v1, pack[1][0], pack[1][1]};
      }
      const int off = (col0 / 1024) * (TOP * 1024) + col0 % 1024 + warp_col +
                      (lane & 1) * 16 + ((lane >> 1) & 1) * 8;
      if constexpr (Wide) {
        const bool upper = lane & 4;
        const auto cross = values[!upper];
        uint4 other = {__shfl_xor_sync(mask, cross.x, 4),
                       __shfl_xor_sync(mask, cross.y, 4),
                       __shfl_xor_sync(mask, cross.z, 4),
                       __shfl_xor_sync(mask, cross.w, 4)};
        uint64_t ptr = __shfl_xor_sync(mask, dest[p], 4);
#pragma unroll
        for (int i = 0; i < 2; i++) {
          bool local = i == int(upper);
          if ((row_pair & ~3) + i * 2 + p < live) {
            uint4 v = local ? values[i] : other;
            auto *dst = reinterpret_cast<BF *>(local ? dest[p] : ptr) + off +
                        upper * 32;
            asm volatile(
                "st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                : "memory");
          }
        }
      } else if (row < live) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
          uint4 v = values[i];
          auto *dst = reinterpret_cast<BF *>(dest[p]) + off + i * 32;
          asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                       "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                       : "memory");
        }
      }
    }
    return;
  } else if (band == 0 || live > 16) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      int row = row0 + row_pair + p;
#else
  if constexpr (Down) {
    auto *out_tile = reinterpret_cast<uint4 *>(stages[1].w);
#pragma unroll
    for (int q = 0; q < 2; ++q)
      stage_fc2_fragment<DECODE_COLS>(out_tile, row_pair + q, warp_col, lane,
                                      acc, q);
    __syncthreads();
    constexpr int Vec = DECODE_COLS / 8;
#pragma unroll
    for (int step = 0; step < 32 * Vec; step += 256) {
      const int idx = threadIdx.x + step;
      const int row = idx / Vec, vector = idx % Vec;
      if (row < live) {
        const auto *values = reinterpret_cast<const BF *>(early[row]);
        const uint4 v = out_tile[row * Vec + (vector ^ (row % Vec))];
        const BF *dst =
            values + (col0 / 1024) * (TOP * 1024) + col0 % 1024 + vector * 8;
        asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                     "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      int row = row0 + row_pair + p;
#endif
      decode_swiglu(a, row, (col0 + warp_col) / 64, lane, acc, p,
                    row_pair + p < live);
    }
  }
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
                     BulkScales>(
          stage, a, t * 16, v & 255,
          (Down ? permute_column(next) : next % Stripes) * DECODE_COLS,
          (step + 2 - KStages) * KBlock, v >> 8);
    } else if (cross_projection && step + 2 >= KStages) {
      constexpr int Dn = H / DECODE_COLS;
      const int downExpert = a.tiles[down_job / Dn] & 255;
      const int start = (step + 2 - KStages) * 256;
      prefetch_stage<true, true, true, 256, false, true, true>(
          stage, a, 0, downExpert, permute_column(down_job) * DECODE_COLS,
          start, 0);
    }
#if TS_RANKS == 8
#pragma unroll
    for (int h = 0; h < Held; ++h)
      apply_fragment(acc, tail_position[h]);
#endif
  }
  uint64_t dest[2] = {};
  if constexpr (Down) {
#pragma unroll
    for (int p = 0; p < 2; ++p)
      if (row_pair + p < live)
        dest[p] = reinterpret_cast<const uint64_t *>(
            a.source_slot)[row0 + row_pair + p];
  }
  if constexpr (Down) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      constexpr bool Native = false, Wide = false;
      const int row = row_pair + p;
      constexpr U32 mask = 0xffffffff;
      const bool odd = lane & 1;
      uint4 values[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        uint2 low, high;
        U32 pack[2][2];
#pragma unroll
        for (int atom = 0; atom < 2; ++atom) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float a0 = acc[side * 2 + atom][2 * p + j],
                  a1 = acc[side * 2 + atom][4 + 2 * p + j];
            if constexpr (Native) {
              auto pair = TS_PPU_FLOATS2BF162_RN(a0, a1);
              __builtin_memcpy(&pack[atom][j], &pair, 4);
            } else {
              pack[atom][j] =
                  U32(TS_PPU_BF16_AS_USHORT(TS_PPU_FLOAT2BF16(a0))) |
                  (U32(TS_PPU_BF16_AS_USHORT(TS_PPU_FLOAT2BF16(a1))) << 16);
            }
          }
        }
        const U32 v0 = __shfl_xor_sync(mask, pack[!odd][0], 1);
        const U32 v1 = __shfl_xor_sync(mask, pack[!odd][1], 1);
        if (!odd)
          values[side] = {pack[0][0], pack[0][1], v0, v1};
        else
          values[side] = {v0, v1, pack[1][0], pack[1][1]};
      }
      const int off = (col0 / 1024) * (TOP * 1024) + col0 % 1024 + warp_col +
                      (lane & 1) * 16 + ((lane >> 1) & 1) * 8;
      if constexpr (Wide) {
        const bool upper = lane & 4;
        const auto cross = values[!upper];
        uint4 other = {__shfl_xor_sync(mask, cross.x, 4),
                       __shfl_xor_sync(mask, cross.y, 4),
                       __shfl_xor_sync(mask, cross.z, 4),
                       __shfl_xor_sync(mask, cross.w, 4)};
        uint64_t ptr = __shfl_xor_sync(mask, dest[p], 4);
#pragma unroll
        for (int i = 0; i < 2; i++) {
          bool local = i == int(upper);
          if ((row_pair & ~3) + i * 2 + p < live) {
            uint4 v = local ? values[i] : other;
            auto *dst = reinterpret_cast<BF *>(local ? dest[p] : ptr) + off +
                        upper * 32;
            asm volatile(
                "st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                : "memory");
          }
        }
      } else if (row < live) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
          uint4 v = values[i];
#if TS_RANKS == 8 && TS_CAPACITY == 8
          auto *dst = reinterpret_cast<uint64_t *>(dest[p]) + off / 8 + i * 4;
          constexpr int PlaneWords = kCapacity * TOP * (H / 8);
          const uint64_t ready_tag = uint64_t(return_tag) << 48;
          PeerAtomic(dst[0]).store(ready_tag | (uint64_t(v.w & 65535u) << 32) |
                                       v.x,
                                   hggc::memory_order_relaxed);
          PeerAtomic(dst[PlaneWords])
              .store(ready_tag | (uint64_t(v.w >> 16) << 32) | v.y,
                     hggc::memory_order_relaxed);
          PeerAtomic(dst[2 * PlaneWords])
              .store(ready_tag | v.z, hggc::memory_order_relaxed);
#else
          auto *dst = reinterpret_cast<BF *>(dest[p]) + off + i * 32;
          asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                       "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                       : "memory");
#endif
        }
      }
    }
    return;
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int row = row0 + row_pair + p;
    if constexpr (Down && Direct) {
      store_decode_fc2_peer(a, row, col0, warp_col, lane, acc, p);
    } else if constexpr (Down) {
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        auto *dst =
            a.fc2 + row * N + col0 + warp_col + atom * 16 + lane % 4 * 4;
        store_fc2x4(dst, acc[atom], p);
      }
    } else {
      decode_swiglu(a, row, (col0 + warp_col) / 64, lane, acc, p,
                    row_pair + p < live);
    }
  }
#else
                     BulkScales>(
          stage, a, t * 16, v & 255,
#if TS_RANKS == 4 && TS_CAPACITY == 8
          (Down ? permute_column(next) : next % Stripes) * DECODE_COLS,
          (step + 2 - KStages) * KBlock, v >> 8);
#else
          (Down ? permute_column(next) : next % Stripes) * DECODE_COLS, 0,
          v >> 8);
#endif
    } else if (cross_projection && step + 2 >= KStages) {
      constexpr int Dn = H / DECODE_COLS;
      const int downExpert = a.tiles[down_job / Dn] & 255;
      const int start = (step + 2 - KStages) * 256;
      prefetch_stage<true, true, true, 256, false, true, true>(
          stage, a, 0, downExpert, permute_column(down_job) * DECODE_COLS,
          start, 0);
    }
#if (TS_RANKS == 4 && TS_CAPACITY <= 2) || (TS_RANKS == 8)
#pragma unroll
    for (int h = 0; h < Held; ++h)
      apply_fragment(acc, tail_position[h]);
#endif
  }
  uint64_t dest[2] = {};
  if constexpr (Down) {
#pragma unroll
    for (int p = 0; p < 2; ++p)
      if (row_pair + p < live)
        dest[p] = reinterpret_cast<const uint64_t *>(
            a.source_slot)[row0 + row_pair + p];
  }
  if constexpr (Down) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#if TS_RANKS == 4 && TS_CAPACITY == 8
      constexpr bool Native = false, Wide = false;
#elif TS_CAPACITY == 2
      if (p >= live)
        continue;
      constexpr bool Native = true, Wide = false;
#else
      if (p >= live)
        continue;
      constexpr bool Native = false, Wide = false;
#endif
      const int row = row_pair + p;
      constexpr U32 mask = 0xffffffff;
      const bool odd = lane & 1;
      uint4 values[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        uint2 low, high;
        U32 pack[2][2];
#pragma unroll
        for (int atom = 0; atom < 2; ++atom) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float a0 = acc[side * 2 + atom][2 * p + j],
                  a1 = acc[side * 2 + atom][4 + 2 * p + j];
            if constexpr (Native) {
              auto pair = TS_PPU_FLOATS2BF162_RN(a0, a1);
              __builtin_memcpy(&pack[atom][j], &pair, 4);
            } else {
              pack[atom][j] =
                  U32(TS_PPU_BF16_AS_USHORT(TS_PPU_FLOAT2BF16(a0))) |
                  (U32(TS_PPU_BF16_AS_USHORT(TS_PPU_FLOAT2BF16(a1))) << 16);
            }
          }
        }
#if (TS_RANKS == 4 && TS_CAPACITY >= 4) || (TS_RANKS == 8 && TS_CAPACITY == 1)
        const U32 v0 = __shfl_xor_sync(mask, pack[!odd][0], 1);
        const U32 v1 = __shfl_xor_sync(mask, pack[!odd][1], 1);
        if (!odd)
          values[side] = {pack[0][0], pack[0][1], v0, v1};
        else
          values[side] = {v0, v1, pack[1][0], pack[1][1]};
      }
      const int off = (col0 / 1024) * (TOP * 1024) + col0 % 1024 + warp_col +
                      (lane & 1) * 16 + ((lane >> 1) & 1) * 8;
#else
        values[side] = {pack[0][0], pack[0][1], pack[1][0], pack[1][1]};
      }
      static_assert(!Wide);
      const int off = (col0 / 1024) * (TOP * 1024) + col0 % 1024 + warp_col +
                      (lane & 3) * 8;
#endif
      if constexpr (Wide) {
        const bool upper = lane & 4;
        const auto cross = values[!upper];
        uint4 other = {__shfl_xor_sync(mask, cross.x, 4),
                       __shfl_xor_sync(mask, cross.y, 4),
                       __shfl_xor_sync(mask, cross.z, 4),
                       __shfl_xor_sync(mask, cross.w, 4)};
        uint64_t ptr = __shfl_xor_sync(mask, dest[p], 4);
#pragma unroll
        for (int i = 0; i < 2; i++) {
          bool local = i == int(upper);
          if ((row_pair & ~3) + i * 2 + p < live) {
            uint4 v = local ? values[i] : other;
            auto *dst = reinterpret_cast<BF *>(local ? dest[p] : ptr) + off +
                        upper * 32;
            asm volatile(
                "st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                : "memory");
          }
        }
      } else if (row < live) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
          uint4 v = values[i];
#if TS_RANKS == 4 && TS_CAPACITY == 4
          auto *dst = reinterpret_cast<uint64_t *>(dest[p]) + off / 8 + i * 4;
          constexpr int PlaneWords = kCapacity * TOP * (H / 8);
          const uint64_t ready_tag = uint64_t(return_tag) << 48;
          PeerAtomic(dst[0]).store(ready_tag | (uint64_t(v.w & 65535u) << 32) |
                                       v.x,
                                   hggc::memory_order_relaxed);
          PeerAtomic(dst[PlaneWords])
              .store(ready_tag | (uint64_t(v.w >> 16) << 32) | v.y,
                     hggc::memory_order_relaxed);
          PeerAtomic(dst[2 * PlaneWords])
              .store(ready_tag | v.z, hggc::memory_order_relaxed);
#elif TS_RANKS == 4 && TS_CAPACITY == 8
          auto *dst = reinterpret_cast<BF *>(dest[p]) + off + i * 32;
          asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                       "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                       : "memory");
#else
            auto *dst =
                reinterpret_cast<uint64_t *>(dest[p]) + off / 2 + i * 16;
            PeerAtomic(dst[0]).store((1ull << 32) | v.x,
                                     hggc::memory_order_relaxed);
            PeerAtomic(dst[1]).store((1ull << 32) | v.y,
                                     hggc::memory_order_relaxed);
            PeerAtomic(dst[2]).store((1ull << 32) | v.z,
                                     hggc::memory_order_relaxed);
            PeerAtomic(dst[3]).store((1ull << 32) | v.w,
                                     hggc::memory_order_relaxed);
#endif
        }
      }
    }
    return;
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int row = row0 + row_pair + p;
    if constexpr (Down && Direct) {
      store_decode_fc2_peer(a, row, col0, warp_col, lane, acc, p);
    } else if constexpr (Down) {
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        auto *dst =
            a.fc2 + row * N + col0 + warp_col + atom * 16 + lane % 4 * 4;
        store_fc2x4(dst, acc[atom], p);
      }
    } else {
#if TS_RANKS == 4 && TS_CAPACITY == 8
      decode_swiglu(a, row, (col0 + warp_col) / 64, lane, acc, p,
                    row_pair + p < live);
#else
      if (p < live)
        decode_swiglu(a, row, (col0 + warp_col) / 64, lane, acc, p,
                      row_pair + p < live);
#endif
    }
  }
#endif
}
