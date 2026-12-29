#pragma once
__device__ __forceinline__ void async_fc2_activation(void *dst, const void *src,
                                                     int live) {
  const auto address = static_cast<U32>(__cvta_generic_to_shared(dst));
  const U32 width = DECODE_K / 2, height = DECODE_ROWS, one = 1, zero = 0;
  const uint64_t pitch = I / 2;
  const uint64_t plane_pitch = pitch * live;
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl."
      "b8 "
      "[%0], [%1], {%2,%3,%4}, {%2,%5,%4}, {%6,%7}, {%8,%8,%8}, %8;" ::"r"(
          address),
      "l"(src), "r"(width), "r"(U32(live)), "r"(one), "r"(height), "l"(pitch),
      "l"(plane_pitch), "r"(zero)
      : "memory");
}

// Use an aligned row base and a byte coordinate for the 64B swizzle.
template <int Rows>
__device__ __forceinline__ void
async_narrow_panel(void *dst, const U32 *base, uint64_t pitch, int byte_offset,
                   int valid_rows) {
  const auto address = static_cast<U32>(__cvta_generic_to_shared(dst));
  const U32 width = 64, rows = Rows, live = valid_rows, one = 1, zero = 0;
  const uint64_t plane_pitch = pitch * live;
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl."
      "b8 "
      "[%0], [%1], {%2,%3,%4}, {%5,%6,%4}, {%7,%8}, {%9,%10,%10}, %4;" ::"r"(
          address),
      "l"(base), "r"(U32(pitch)), "r"(live), "r"(one), "r"(width), "r"(rows),
      "l"(pitch), "l"(plane_pitch), "r"(byte_offset), "r"(zero)
      : "memory");
}

template <int KBlock, int NCols>
__device__ __forceinline__ void
prefetch_decode_weight_scales(void *dst, const uint16_t *src, uint64_t pitch) {
  tl::copy_2d_linear_b16<NCols, KBlock / 64>(dst, src, pitch);
}

template <bool Down, bool BulkActivation, bool Commit = true,
          int KBlock = DECODE_K, bool CopyActivation = true,
          bool WideWeight = false, bool BulkScales = false>
__device__ __forceinline__ void
prefetch_decode_stage(DecodeStage<KBlock> &stage, const Args &a, int row0,
                      int expert, int col0, int k0, int rows) {
  static_assert(!BulkActivation || Down);
  static_assert(KBlock == 128 || KBlock == DECODE_K);
  constexpr int K = Down ? I : H;
  constexpr int N = Down ? H : 2 * I;
  const int tid = threadIdx.x;
  const U32 *weights = Down ? a.w2 : a.w1;
  const uint16_t *scales = Down ? a.s2 : a.s1;

  constexpr int LoadThreads = DECODE_COLS / 2;
  constexpr int Vectors = KBlock / 32;
  constexpr int PanelRows = KBlock == 128 || WideWeight ? 64 : 32;
  const int first = (tid / 32) * 64;
#pragma unroll
  for (int row = first; row < first + 64; row += PanelRows) {
    const U32 *base = weights + (expert * N + col0 + row) * (K / 8);
    if constexpr (KBlock == 128) {
      async_narrow_panel<PanelRows>(stage.w[row], base, K / 2, k0 / 2,
                                    PanelRows);
    } else {
      async_weight_panel<PanelRows>(stage.w[row], base + k0 / 8, K / 2);
    }
  }

  if constexpr (BulkScales) {
    if (tid < 32) {
      const auto *scale = scales + (expert * (K / 64) + k0 / 64) * N + col0;
      prefetch_decode_weight_scales<KBlock, DECODE_COLS>(stage.ws[0], scale,
                                                         N * sizeof(uint16_t));
    }
  } else {
    for (int index = tid; index < (KBlock / 64) * (DECODE_COLS / 8);
         index += LoadThreads) {
      const int k = index / (DECODE_COLS / 8);
      const int row = index % (DECODE_COLS / 8) * 8;
      copy_decode_operand_async<16>(
          &stage.ws[k][row],
          scales + (expert * (K / 64) + k0 / 64 + k) * N + col0 + row);
    }
  }
  if constexpr (CopyActivation) {
    // FC2 activation rows are contiguous, so AIU can copy their packed FP4
    // window.
    if constexpr (BulkActivation) {
      if (tid < 32) {
        const auto *base = a.act + row0 * (I / 8);
        if constexpr (KBlock == 128) {
          async_narrow_panel<DECODE_ROWS>(stage.x[0], base, I / 2, k0 / 2,
                                          rows);
        } else {
          async_fc2_activation(stage.x[0], base + k0 / 8, rows);
        }
      }
    } else {
      if (tid < rows * Vectors) {
        const int row = tid / Vectors;
        const int vector = tid % Vectors;
        const int token = Down ? row0 + row : a.row_token[row0 + row];
        const U32 *src =
            Down ? a.act + token * (I / 8) : a.recv + token * STRIDE;
        copy_decode_operand_async<16>(
            &stage.x[row][(vector ^ (row % Vectors)) * 4],
            src + k0 / 8 + vector * 4);
      }
    }
    if constexpr (BulkActivation) {
      if (tid < rows) {
        const auto *src = a.asc + (row0 + tid) * (I / 64) + k0 / 64;
        copy_decode_operand_async<KBlock / 32>(stage.xs[tid], src);
      }
    } else if constexpr (Down) {
      if (tid < rows * (KBlock / 64)) {
        const int row = tid / (KBlock / 64);
        const int k = tid % (KBlock / 64);
        stage.xs[row][k] = a.asc[(row0 + row) * (I / 64) + k0 / 64 + k];
      }
    } else {
      // Copy each token's K64 scale pairs with its FP4 payload.
      if (tid < rows) {
        const int token = a.row_token[row0 + tid];
        const auto *scale = reinterpret_cast<const uint16_t *>(
            a.recv + token * STRIDE + PACKED);
        copy_decode_operand_async<KBlock / 32>(stage.xs[tid], scale + k0 / 64);
      }
    }
  }
  if constexpr (Commit)
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void decode_swiglu(Args a, int row, int group,
                                              int lane,
                                              const float (&acc)[4][8], int p) {
  // Each lane holds four adjacent raw outputs of each atom. Gate/up
  // are interleaved, so those outputs become two adjacent FP4 values.
  float v[4][2];
  float peak = 0.f;
#pragma unroll
  for (int atom = 0; atom < 4; ++atom) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int component = pair + 2 * p;
      const float g = fminf(TS_CLAMP, acc[atom][component]);
      const float u =
          fminf(TS_CLAMP, fmaxf(-TS_CLAMP, acc[atom][4 + component]));
      v[atom][pair] = __fdividef(g, 1.f + __expf(-g)) * u;
      peak = fmaxf(peak, fabsf(v[atom][pair]));
    }
  }
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
  const U32 exponent =
      ((max(__float_as_uint(peak), 0x2edbe6ffu) - 0x01400000u) + 0x007fffffu) >>
      23;
  const float scale = __uint_as_float((254u - exponent) << 23);
  if (lane % 4 == 0)
    reinterpret_cast<uint8_t *>(a.asc)[row * (I / 32) + group] = exponent;
  auto *packed =
      reinterpret_cast<uint8_t *>(a.act) + row * (I / 2) + group * 16;
#pragma unroll
  for (int atom = 0; atom < 4; ++atom) {
    packed[atom * 4 + lane % 4] =
        fp4pair(v[atom][1] * scale, v[atom][0] * scale);
  }
}

__device__ __forceinline__ void
store_decode_fc2_peer(const Args &a, int row, int col0, int warp_col, int lane,
                      const float (&acc)[4][8], int p) {
  const int slot = a.source_slot[row];
  if (slot >= 0) {
    const int origin = slot / (a.capacity * TOP);
    const int origin_slot = slot % (a.capacity * TOP);
    auto *peer = reinterpret_cast<uint64_t *>(a.peers[origin]);
    auto *values = reinterpret_cast<BF *>(peer + 2 * RETURN_JOBS);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      BF *dst =
          values + origin_slot * H + col0 + warp_col + atom * 16 + lane % 4 * 4;
      U32 words[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const auto lo = TS_PPU_FLOAT2BF16(acc[atom][j + 2 * p]);
        const auto hi = TS_PPU_FLOAT2BF16(acc[atom][4 + j + 2 * p]);
        words[j] = U32(TS_PPU_BF16_AS_USHORT(lo)) |
                   (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
      }
      asm volatile("st.global.cg.v2.b32 [%0], {%1, %2};" ::"l"(dst),
                   "r"(words[0]), "r"(words[1])
                   : "memory");
    }
  }
}

template <int Cols>
__device__ __forceinline__ void
stage_fc2_fragment(uint4 *tile, int row, int warp_col, int lane,
                   const float (&acc)[4][8], int p) {
  constexpr int VectorsPerRow = Cols * sizeof(BF) / sizeof(uint4);
#pragma unroll
  for (int atom = 0; atom < 4; ++atom) {
    const int col = warp_col + atom * 16 + lane % 4 * 4;
    const int vector = (col / 8) ^ (row % VectorsPerRow);
    auto *dst = reinterpret_cast<uint2 *>(tile + row * VectorsPerRow + vector) +
                (col / 4) % 2;
    U32 words[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const auto lo = TS_PPU_FLOAT2BF16(acc[atom][j + 2 * p]);
      const auto hi = TS_PPU_FLOAT2BF16(acc[atom][4 + j + 2 * p]);
      words[j] = U32(TS_PPU_BF16_AS_USHORT(lo)) |
                 (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
    }
    *dst = {words[0], words[1]};
  }
}

template <int Cols, int Workers, bool PackedDestination>
__device__ __forceinline__ void store_staged_fc2(const Args &a,
                                                 const uint4 *tile, int row0,
                                                 int col0, int live) {
  constexpr int VectorsPerRow = Cols * sizeof(BF) / sizeof(uint4);
  for (int i = threadIdx.x; i < live * VectorsPerRow; i += Workers) {
    const int row = i / VectorsPerRow, vector = i % VectorsPerRow;
    const int slot = a.source_slot[row0 + row];
    if (slot >= 0) {
      const int origin = PackedDestination ? slot >> PEER_OFFSET_BITS
                                           : slot / (a.capacity * TOP);
      const int offset = PackedDestination ? slot & PEER_OFFSET_MASK
                                           : slot % (a.capacity * TOP) * H;
      auto *peer = reinterpret_cast<uint64_t *>(a.peers[origin]);
      auto *values = reinterpret_cast<BF *>(peer + 2 * RETURN_JOBS) + offset;
      const uint4 v =
          tile[row * VectorsPerRow + (vector ^ (row % VectorsPerRow))];
      const BF *dst = values + col0 + vector * 8;
      asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
                   "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  }
}

template <bool Down, bool Direct, bool Live, int KBlock = DECODE_K,
          bool BulkScales = false, bool Coalesced = false>
__device__ __forceinline__ void
project_decode_tile(const Args &a, int job, DecodeStage<KBlock> (&stages)[2]) {
  constexpr int K = Down ? I : H, N = Down ? H : 2 * I;
  constexpr int Stripes = N / DECODE_COLS, KStages = K / KBlock;
  const int tile = job / Stripes;
  const int row0 = 16 * tile, desc = a.tiles[tile];
  const int expert = Live ? desc & 0xff : desc;
  const int col0 = job % Stripes * DECODE_COLS;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row_pair = lane / 4 * 2;
  const int warp_col = warp * 64;
  static_assert(DECODE_ROWS * (DECODE_K / 32) == THREADS);
  const int live = Live ? desc >> 8 : DECODE_ROWS;

  float acc[4][8] = {};
  prefetch_decode_stage<Down, Down && Direct, true, KBlock, true, false,
                        BulkScales>(stages[0], a, row0, expert, col0, 0, live);
  prefetch_decode_stage<Down, Down && Direct, true, KBlock, true, false,
                        BulkScales>(stages[1], a, row0, expert, col0, KBlock,
                                    live);

#pragma unroll 1
  for (int step = 0; step < KStages; ++step) {
    if (step + 1 < KStages)
      wait_for_stage<1>();
    else
      wait_for_stage<0>();
    __syncthreads();
    auto &stage = stages[step % 2];
#pragma unroll
    for (int k = 0; k < KBlock / 64; ++k) {
      U32 av[4];
      load_decode_fragment(decode_fragment_ptr < KBlock,
                           Down && Direct > (stage.x, 0, k, lane, live), av);
      // A expects K-major register pairs, B expects row-major pairs.
      const U32 a1 = av[1];
      av[1] = av[2];
      av[2] = a1;
      const int lo = row_pair < live ? row_pair : 0;
      const int hi = row_pair + 1 < live ? row_pair + 1 : 0;
      const U32 scale_a = U32(stage.xs[lo][k]) | (U32(stage.xs[hi][k]) << 16);
      const int scale_row = warp_col + (lane % 4) * 16 + row_pair;
      U32 scale_b;
      __builtin_memcpy(&scale_b, &stage.ws[k][scale_row], sizeof(scale_b));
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
      prefetch_decode_stage<Down, Down && Direct, true, KBlock, true, false,
                            BulkScales>(stage, a, row0, expert, col0,
                                        (step + 2) * KBlock, live);
    }
  }

  if constexpr (Down && Direct && Coalesced) {
    static_assert(DECODE_ROWS * DECODE_COLS * sizeof(BF) <= sizeof(stages));
    auto *out_tile = reinterpret_cast<uint4 *>(stages);
#pragma unroll
    for (int p = 0; p < 2; ++p)
      stage_fc2_fragment<DECODE_COLS>(out_tile, row_pair + p, warp_col, lane,
                                      acc, p);
    __syncthreads();
    store_staged_fc2<DECODE_COLS, THREADS, false>(a, out_tile, row0, col0,
                                                  live);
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
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dst[j] = TS_PPU_FLOAT2BF16(acc[atom][j % 2 * 4 + j / 2 + 2 * p]);
        }
      }
    } else {
      decode_swiglu(a, row, (col0 + warp_col) / 64, lane, acc, p);
    }
  }
}

template <bool Down, bool Direct = false, bool Live = false,
          int KBlock = DECODE_K>
__global__ void project_decode(Args a) {
  constexpr int Stripes = (Down ? H : 2 * I) / DECODE_COLS;
  const int total_jobs = a.offset[E] * Stripes;
  __shared__ DecodeStage<KBlock> stages[2];
  for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
    project_decode_tile<Down, Direct, Live, KBlock>(a, job, stages);
    if (!a.direct_fc2)
      __syncthreads();
  }
  if constexpr (Direct)
    __threadfence_system();
}

template <int KBlock> struct DecodePairStage {
  DecodeStage<KBlock> first;
  alignas(128) U32 extra_x[DECODE_ROWS][KBlock / 8];
  alignas(8) uint16_t extra_scale[DECODE_ROWS][KBlock / 64];
};

template <bool Down, bool WidePanels, bool BulkScales, int KBlock>
__device__ __forceinline__ void
prefetch_decode_pair(DecodePairStage<KBlock> &stage, const Args &a, int row0,
                     int expert, int col0, int k0) {
  constexpr bool BulkActivation = Down && WidePanels;
  prefetch_decode_stage<Down, false, false, KBlock, !BulkActivation, WidePanels,
                        BulkScales>(stage.first, a, row0, expert, col0, k0,
                                    DECODE_ROWS);
  if constexpr (BulkActivation) {
    const int tid = threadIdx.x, extra0 = row0 + DECODE_ROWS;
    if (tid < 32) {
      const auto *first = a.act + row0 * (I / 8);
      const auto *extra = a.act + extra0 * (I / 8);
      if constexpr (KBlock == 128) {
        async_narrow_panel<DECODE_ROWS>(stage.first.x[0], first, I / 2, k0 / 2,
                                        DECODE_ROWS);
        async_narrow_panel<DECODE_ROWS>(stage.extra_x[0], extra, I / 2, k0 / 2,
                                        DECODE_ROWS);
      } else {
        async_fc2_activation(stage.first.x[0], first + k0 / 8, DECODE_ROWS);
        async_fc2_activation(stage.extra_x[0], extra + k0 / 8, DECODE_ROWS);
      }
    }
    if (tid < DECODE_ROWS) {
      copy_decode_operand_async<KBlock / 32>(
          stage.first.xs[tid], a.asc + (row0 + tid) * (I / 64) + k0 / 64);
      copy_decode_operand_async<KBlock / 32>(
          stage.extra_scale[tid], a.asc + (extra0 + tid) * (I / 64) + k0 / 64);
    }
  } else {
    constexpr int Vectors = KBlock / 32;
    const int tid = threadIdx.x, row = tid / Vectors, vector = tid % Vectors;
    const int extra0 = row0 + DECODE_ROWS;
    if (tid < DECODE_ROWS * Vectors) {
      const int token = Down ? extra0 + row : a.row_token[extra0 + row];
      const auto *src =
          Down ? a.act + token * (I / 8) : a.recv + token * STRIDE;
      copy_decode_operand_async<16>(
          &stage.extra_x[row][(vector ^ (row % Vectors)) * 4],
          src + k0 / 8 + vector * 4);
    }
    if (tid < DECODE_ROWS) {
      const int t = Down ? extra0 + tid : a.row_token[extra0 + tid];
      const auto *scale = Down ? a.asc + t * (I / 64)
                               : reinterpret_cast<const uint16_t *>(
                                     a.recv + t * STRIDE + PACKED);
      copy_decode_operand_async<KBlock / 32>(stage.extra_scale[tid],
                                             scale + k0 / 64);
    }
  }
  asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}

template <bool Down, bool Direct, bool WidePanels, bool BulkScales = false,
          bool Coalesced = false, int KBlock>
__device__ __forceinline__ void
project_decode_pair_tile(const Args &a, int job,
                         DecodePairStage<KBlock> (&stages)[2]) {
  constexpr int K = Down ? I : H, N = Down ? H : 2 * I;
  constexpr int Stripes = N / DECODE_COLS, KStages = K / KBlock;
  const int tile = job / Stripes, row0 = DECODE_ROWS * tile,
            expert = Direct ? a.tiles[tile] & 0xff : a.tiles[tile];
  const int col0 = job % Stripes * DECODE_COLS;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row_pair = lane / 4 * 2, warp_col = warp * 64;

  float acc0[4][8] = {}, acc1[4][8] = {};
  prefetch_decode_pair<Down, WidePanels, BulkScales>(stages[0], a, row0, expert,
                                                     col0, 0);
  prefetch_decode_pair<Down, WidePanels, BulkScales>(stages[1], a, row0, expert,
                                                     col0, KBlock);

#pragma unroll 1
  for (int step = 0; step < KStages; ++step) {
    if (step + 1 < KStages)
      wait_for_stage<1>();
    else
      wait_for_stage<0>();
    __syncthreads();
    auto &stage = stages[step % 2];
#pragma unroll
    for (int k = 0; k < KBlock / 64; ++k) {
      U32 a0[4], a1[4];
      load_decode_fragment(decode_fragment_ptr < KBlock,
                           Down && WidePanels > (stage.first.x, 0, k, lane),
                           a0);
      load_decode_fragment(decode_fragment_ptr < KBlock,
                           Down && WidePanels > (stage.extra_x, 0, k, lane),
                           a1);
      const U32 tmp0 = a0[1], tmp1 = a1[1];
      a0[1] = a0[2];
      a0[2] = tmp0;
      a1[1] = a1[2];
      a1[2] = tmp1;
      const U32 sa0 = U32(stage.first.xs[row_pair][k]) |
                      (U32(stage.first.xs[row_pair + 1][k]) << 16);
      const U32 sa1 = U32(stage.extra_scale[row_pair][k]) |
                      (U32(stage.extra_scale[row_pair + 1][k]) << 16);
      const int scale_row = warp_col + (lane % 4) * 16 + row_pair;
      U32 sb;
      __builtin_memcpy(&sb, &stage.first.ws[k][scale_row], sizeof(sb));
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        U32 b[4];
        load_decode_fragment(decode_fragment_ptr<KBlock, true>(
                                 stage.first.w, warp * 4 + atom, k, lane),
                             b);
        if (atom == 0) {
          mma<0>(acc0[0], a0, b, sa0, sb);
          mma<0>(acc1[0], a1, b, sa1, sb);
        } else if (atom == 1) {
          mma<1>(acc0[1], a0, b, sa0, sb);
          mma<1>(acc1[1], a1, b, sa1, sb);
        } else if (atom == 2) {
          mma<2>(acc0[2], a0, b, sa0, sb);
          mma<2>(acc1[2], a1, b, sa1, sb);
        } else if (atom == 3) {
          mma<3>(acc0[3], a0, b, sa0, sb);
          mma<3>(acc1[3], a1, b, sa1, sb);
        }
      }
    }
    __syncthreads();
    if (step + 2 < KStages) {
      prefetch_decode_pair<Down, WidePanels, BulkScales>(
          stage, a, row0, expert, col0, (step + 2) * KBlock);
    }
  }

  if constexpr (Down && Direct && Coalesced) {
    static_assert(2 * DECODE_ROWS * DECODE_COLS * sizeof(BF) <= sizeof(stages));
    auto *out_tile = reinterpret_cast<uint4 *>(stages);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      stage_fc2_fragment<DECODE_COLS>(out_tile, row_pair + p, warp_col, lane,
                                      acc0, p);
      stage_fc2_fragment<DECODE_COLS>(out_tile, DECODE_ROWS + row_pair + p,
                                      warp_col, lane, acc1, p);
    }
    __syncthreads();
    const int live = DECODE_ROWS + (a.tiles[tile + 1] >> 8);
    store_staged_fc2<DECODE_COLS, THREADS, false>(a, out_tile, row0, col0,
                                                  live);
    return;
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int row = row0 + row_pair + p;
    if constexpr (Down && Direct) {
      store_decode_fc2_peer(a, row, col0, warp_col, lane, acc0, p);
      store_decode_fc2_peer(a, row + DECODE_ROWS, col0, warp_col, lane, acc1,
                            p);
    } else if constexpr (Down) {
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        auto *dst =
            a.fc2 + row * N + col0 + warp_col + atom * 16 + lane % 4 * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int part = j % 2 * 4 + j / 2 + 2 * p;
          dst[j] = TS_PPU_FLOAT2BF16(acc0[atom][part]);
          dst[DECODE_ROWS * N + j] = TS_PPU_FLOAT2BF16(acc1[atom][part]);
        }
      }
    } else {
      const int group = (col0 + warp_col) / 64;
      decode_swiglu(a, row, group, lane, acc0, p);
      decode_swiglu(a, row + DECODE_ROWS, group, lane, acc1, p);
    }
  }
}

template <bool Down, bool Direct = false, bool WidePanels = false>
__global__ void project_decode_pairs(Args a) {
  constexpr int Stripes = (Down ? H : 2 * I) / DECODE_COLS;
  const int tiles = a.offset[E];
  union Shared {
    DecodePairStage<DECODE_K> stages[2];
    DecodeStage<DECODE_K> tail[2];
  };
  __shared__ Shared shared;
  // Expert tiles are consecutive. The first tile of each pair owns both
  // outputs.
  for (int job = blockIdx.x; job < tiles * Stripes; job += gridDim.x) {
    const int tile = job / Stripes;
    const int expert = Direct ? a.tiles[tile] & 0xff : a.tiles[tile];
    if ((tile - a.offset[expert]) % 2 != 0)
      continue;
    if (tile + 1 < a.offset[expert + 1])
      project_decode_pair_tile<Down, Direct, WidePanels>(a, job, shared.stages);
    else
      project_decode_tile<Down, Down && Direct, Direct>(a, job, shared.tail);
    __syncthreads();
  }
  if constexpr (Down && Direct)
    __threadfence_system();
}
