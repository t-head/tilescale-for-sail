#pragma once

// Load the weight panel and the matching exponent strip. In a fused grid,
// acquire the token data before consuming it.

__device__ __forceinline__ unsigned unpack_exp(const void *ptr, int pair,
                                               unsigned base) {
  unsigned x = reinterpret_cast<const unsigned char *>(ptr)[pair];
  return base + ((x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u);
}
__device__ __forceinline__ void store_fc2x4(BF *dst, const float (&x)[8],
                                            int p) {
  U32 w[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int i = 2 * p + j;
    w[j] = U32(TS_PPU_BF16_AS_USHORT(TS_PPU_FLOAT2BF16(x[i]))) |
           (U32(TS_PPU_BF16_AS_USHORT(TS_PPU_FLOAT2BF16(x[i + 4]))) << 16);
  }
  asm volatile("st.global.cg.v2.b32 [%0], {%1, %2};" ::"l"(dst), "r"(w[0]),
               "r"(w[1])
               : "memory");
}
__device__ __forceinline__ void async_fc2_activation(void *dst, const void *src,
                                                     int live) {
  const auto address = static_cast<U32>(__cvta_generic_to_shared(dst));
#if TS_RANKS == 8 && TS_CAPACITY == 64
  const U32 width = DECODE_K / 2, height = live > 16 ? 24 : 16, one = 1,
            zero = 0;
#elif TS_CAPACITY == 128
  const U32 width = DECODE_K / 2, height = live > 16 ? 32 : 16, one = 1,
            zero = 0;
#else
  const U32 width = DECODE_K / 2, height = kTileRows, one = 1, zero = 0;
#endif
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
prefetch_stage(DecodeStage<KBlock> &stage, const Args &a, int row0, int expert,
#if TS_CAPACITY >= 64
               int col0, int k0, int rows) {
#else
               int col0, int k0, int rows, bool stagedW = false) {
#endif
  static_assert(!BulkActivation || Down);
  static_assert(KBlock == 128 || KBlock == DECODE_K);
  constexpr int K = Down ? I : H;
  constexpr int N = Down ? H : 2 * I;
  const int tid = threadIdx.x;
  const U32 *weights = Down ? a.w2 : a.w1;
  const uint16_t *scales = Down ? a.s2 : a.s1;
  constexpr int LoadThreads = DECODE_COLS / 2;
  constexpr int Vectors = KBlock / 32;
#if TS_CAPACITY >= 64
#if TS_RANKS == 4 && TS_CAPACITY == 64
  if (tid < 32) {
    const int row = (tid / 32) * 128;
    const U32 *base = weights + (expert * N + col0 + row) * (K / 8) + k0 / 8;
    async_weight_panel<128, true>(stage.w[row], base, K / 2);
  }
  if constexpr (BulkScales) {
    if constexpr (true) {
      constexpr int Line = DECODE_COLS / 2;
      constexpr int Bytes = 16;
      constexpr int Entries = Line / Bytes;
      constexpr int Steps = KBlock / 64;
      const int v = tid ^ 32;
      if (v < Entries * Steps) {
        const int k = v / Entries;
        const int c = v % Entries;
        const auto *base = reinterpret_cast<const uint8_t *>(scales) + 128 +
                           ((expert * N + (col0 & ~255)) * (K / 64) +
                            (k0 / 64 + k) * 256 + (col0 & 255)) /
                               2;
        copy_decode_operand_async<Bytes>(reinterpret_cast<uint8_t *>(stage.ws) +
                                             v * Bytes,
                                         base + c * Bytes);
#elif TS_RANKS == 4 && TS_CAPACITY == 128
  if (tid < 64) {
    const int row = (tid / 32) * 128;
    const U32 *base = weights + (expert * N + col0 + row) * (K / 8) + k0 / 8;
    async_weight_panel<128, true>(stage.w[row], base, K / 2);
  }
  if constexpr (BulkScales) {
    if constexpr (true) {
      constexpr int Line = DECODE_COLS / 2;
      constexpr int Bytes = 16;
      constexpr int Entries = Line / Bytes;
      constexpr int Steps = KBlock / 64;
      const int v = tid ^ 32;
      if (v < Entries * Steps) {
        const int k = v / Entries;
        const int c = v % Entries;
        const auto *base = reinterpret_cast<const uint8_t *>(scales) + 128 +
                           ((expert * N + (col0 & ~255)) * (K / 64) +
                            (k0 / 64 + k) * 256 + (col0 & 255)) /
                               2;
        copy_decode_operand_async<Bytes>(reinterpret_cast<uint8_t *>(stage.ws) +
                                             v * Bytes,
                                         base + c * Bytes);
#else
  constexpr int PanelRows = KBlock == 128 || WideWeight ? 64 : 32;
  if (tid < DECODE_COLS / 2) {
    const int first = (tid / 32) * 64;
#pragma unroll
    for (int row = first; row < first + 64; row += PanelRows) {
      const U32 *base = weights + (expert * N + col0 + row) * (K / 8);
      if constexpr (KBlock == 128) {
        async_narrow_panel<PanelRows>(stage.w[row], base, K / 2, k0 / 2,
                                      PanelRows);
      } else {
        async_weight_panel<PanelRows, true>(stage.w[row], base + k0 / 8, K / 2);
#endif
      }
#if TS_RANKS == 8 && TS_CAPACITY == 64
    }
  }
  constexpr int Teams = KBlock * DECODE_COLS / (128 * 16);
  const int group = tid ^ 32;
  if (group < Teams) {
    const auto *src = reinterpret_cast<const uint8_t *>(scales) + 128 +
                      (expert * N + col0) * (K / 128) +
                      k0 * (DECODE_COLS / 128);
    copy_decode_operand_async<16>(
        reinterpret_cast<uint8_t *>(stage.ws) + 16 * group, src + 16 * group);
  }
#elif TS_RANKS == 8 && TS_CAPACITY == 128
    }
  }
  if constexpr (BulkScales) {
    if constexpr (true) {
      constexpr int Line = DECODE_COLS / 2;
      constexpr int Bytes = 16;
      constexpr int Entries = Line / Bytes;
      constexpr int Steps = KBlock / 64;
      const int v = tid ^ 32;
      if (v < Entries * Steps) {
        const int k = v / Entries;
        const int c = v % Entries;
        const auto *base = reinterpret_cast<const uint8_t *>(scales) + 128 +
                           ((expert * N + (col0 & ~255)) * (K / 64) +
                            (k0 / 64 + k) * 256 + (col0 & 255)) /
                               2;
        copy_decode_operand_async<Bytes>(reinterpret_cast<uint8_t *>(stage.ws) +
                                             v * Bytes,
                                         base + c * Bytes);
      }
    } else {
      constexpr int Piece = DECODE_COLS > 256 ? 256 : DECODE_COLS;
      if (tid < 32 * (DECODE_COLS / Piece)) {
        const int chunk = tid / 32;
        const int c = col0 + chunk * 256;
        const auto *scale = scales + 64 +
                            ((expert * N + (c & ~255)) * (K / 64) +
                             (k0 / 64) * 256 + (c & 255)) /
                                4;
        auto *dst = stage.ws[0] + chunk * (KBlock / 64) * Piece / 4;
        prefetch_decode_weight_scales<KBlock, Piece / 4>(dst, scale, 128);
      }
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
#else
    }
    else {
      constexpr int Piece = DECODE_COLS > 256 ? 256 : DECODE_COLS;
      if (tid < 32 * (DECODE_COLS / Piece)) {
        const int chunk = tid / 32;
        const int c = col0 + chunk * 256;
        const auto *scale = scales + 64 +
                            ((expert * N + (c & ~255)) * (K / 64) +
                             (k0 / 64) * 256 + (c & 255)) /
                                4;
        auto *dst = stage.ws[0] + chunk * (KBlock / 64) * Piece / 4;
        prefetch_decode_weight_scales<KBlock, Piece / 4>(dst, scale, 128);
      }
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
#endif
  if constexpr (CopyActivation) {
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
  if (!stagedW) {
#if TS_RANKS == 4 && TS_CAPACITY == 16
    static_assert(DECODE_COLS == 128 && KBlock == 256);
    if (tid < 32) {
      const int row = (tid / 32) * 128;
      const U32 *plane =
          weights + (expert * N + col0) * (K / 8) + k0 * (DECODE_COLS / 8);
      async_weight_panel<128, true>(stage.w[row], plane + row * (KBlock / 8),
                                    128);
    }
    constexpr int Teams = KBlock * DECODE_COLS / (128 * 16);
    const int group = tid ^ 32;
    if (group < Teams) {
      const auto *src = reinterpret_cast<const uint8_t *>(scales) + 128 +
                        (expert * N + col0) * (K / 128) +
                        k0 * (DECODE_COLS / 128);
      copy_decode_operand_async<16>(
          reinterpret_cast<uint8_t *>(stage.ws) + 16 * group, src + 16 * group);
#elif TS_RANKS == 4 && TS_CAPACITY == 32
    if (tid < 32) {
      const int row = (tid / 32) * 128;
      const U32 *base = weights + (expert * N + col0 + row) * (K / 8) + k0 / 8;
      async_weight_panel<128, true>(stage.w[row], base, K / 2);
    }
    if constexpr (BulkScales) {
      if constexpr (true) {
        constexpr int Line = DECODE_COLS / 2;
        constexpr int Bytes = 16;
        constexpr int Entries = Line / Bytes;
        constexpr int Steps = KBlock / 64;
        const int v = tid ^ 32;
        if (v < Entries * Steps) {
          const int k = v / Entries;
          const int c = v % Entries;
          const auto *base = reinterpret_cast<const uint8_t *>(scales) + 128 +
                             ((expert * N + (col0 & ~255)) * (K / 64) +
                              (k0 / 64 + k) * 256 + (col0 & 255)) /
                                 2;
          copy_decode_operand_async<Bytes>(
              reinterpret_cast<uint8_t *>(stage.ws) + v * Bytes,
              base + c * Bytes);
        }
      } else {
        constexpr int Piece = DECODE_COLS > 256 ? 256 : DECODE_COLS;
        if (tid < 32 * (DECODE_COLS / Piece)) {
          const int chunk = tid / 32;
          const int c = col0 + chunk * 256;
          const auto *scale = scales + 64 +
                              ((expert * N + (c & ~255)) * (K / 64) +
                               (k0 / 64) * 256 + (c & 255)) /
                                  4;
          auto *dst = stage.ws[0] + chunk * (KBlock / 64) * Piece / 4;
          prefetch_decode_weight_scales<KBlock, Piece / 4>(dst, scale, 128);
        }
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
#elif TS_RANKS == 8 && TS_CAPACITY == 8
    static_assert(DECODE_COLS == 128 && KBlock == 256);
    constexpr int kPanelSpan = 1, kPanelSteps = K / 256;
    static_assert((N / 128) % kPanelSpan == 0);
    const int panel_number = (expert * N + col0) / 128;
    const int panel_index =
        ((panel_number / kPanelSpan) * kPanelSteps + (k0 / 256)) * kPanelSpan +
        (panel_number % kPanelSpan);
    if (tid < 32) {
      const int row = (tid / 32) * 128;
      const U32 *plane = weights + panel_index * 4096;
      async_weight_panel<128, true>(stage.w[row], plane + row * (KBlock / 8),
                                    128);
    }
    constexpr int Teams = KBlock * DECODE_COLS / (128 * 16);
    const int group = tid ^ 32;
    if (group < Teams) {
      const auto *src = reinterpret_cast<const uint8_t *>(scales) + 128 +
                        (expert * N + col0) * (K / 128) +
                        k0 * (DECODE_COLS / 128);
      copy_decode_operand_async<16>(
          reinterpret_cast<uint8_t *>(stage.ws) + 16 * group, src + 16 * group);
#else
    static_assert(DECODE_COLS == 128 && KBlock == 256);
    constexpr int kPanelSpan = 4, kPanelSteps = K / 256;
    static_assert((N / 128) % kPanelSpan == 0);
    const int panel_number = (expert * N + col0) / 128;
    const int panel_index =
        ((panel_number / kPanelSpan) * kPanelSteps + (k0 / 256)) * kPanelSpan +
        (panel_number % kPanelSpan);
    if (tid < 32) {
      const int row = (tid / 32) * 128;
      const U32 *plane = weights + panel_index * 4160;
      async_weight_panel<128, true>(stage.w[row], plane + row * (KBlock / 8),
                                    128);
    }
    constexpr int Teams = KBlock * DECODE_COLS / (128 * 16);
    const int group = tid ^ 32;
    if (group < Teams) {
      const auto *src = reinterpret_cast<const uint8_t *>(weights) +
                        panel_index * 16640 + 16384;
      copy_decode_operand_async<16>(
          reinterpret_cast<uint8_t *>(stage.ws) + 16 * group, src + 16 * group);
#endif
    }
  }
  if constexpr (CopyActivation) {
    if constexpr (Down && BulkScales) {
#if TS_RANKS == 4 && TS_CAPACITY == 32
      if (k0 == 0) {
        if (!tid) {
#else
      static_assert(BulkActivation && kTileRows <= 16);
      if (k0 == 0) {
        if (tid < 32) {
#endif
          auto done = hggc::atomic_ref<int, hggc::thread_scope_device>(
              a.ordinal[row0 / 16]);
          while (done.load(hggc::memory_order_relaxed) != 16) {
          }
          hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                    hggc::thread_scope_device);
        }
#if TS_RANKS == 4 && TS_CAPACITY == 32
        __syncthreads();
#else
        __syncwarp();
#endif
      }
    }
#else
  if (!stagedW) {
  static_assert(DECODE_COLS == 128 && KBlock == 256);
#if TS_RANKS == 8 && TS_CAPACITY == 4
  constexpr int kPanelSpan = 4, kPanelSteps = K / 256;
  static_assert((N / 128) % kPanelSpan == 0);
  const int panel_number = (expert * N + col0) / 128;
  const int panel_index =
      ((panel_number / kPanelSpan) * kPanelSteps + (k0 / 256)) * kPanelSpan +
      (panel_number % kPanelSpan);
  if (tid < 32) {
    const int row = (tid / 32) * 128;
    const U32 *plane = weights + panel_index * 4160;
    if (!Down && k0 < K / 2)
      async_weight_panel<128, false>(stage.w[row], plane + row * (KBlock / 8),
                                     128);
    else
      async_weight_panel<128, true>(stage.w[row], plane + row * (KBlock / 8),
                                    128);
  }
  constexpr int Teams = KBlock * DECODE_COLS / (128 * 16);
  const int group = tid ^ 32;
  if (group < Teams) {
    const auto *src = reinterpret_cast<const uint8_t *>(weights) +
                      panel_index * 16640 + 16384;
    copy_decode_operand_async<16>(
        reinterpret_cast<uint8_t *>(stage.ws) + 16 * group, src + 16 * group);
#elif TS_RANKS == 4 && (TS_CAPACITY == 2 || TS_CAPACITY == 8)
  if (tid < 32) {
    const int row = (tid / 32) * 128;
    const U32 *plane =
        weights + (expert * N + col0) * (K / 8) + k0 * (DECODE_COLS / 8);
    async_weight_panel<128, true>(stage.w[row], plane + row * (KBlock / 8),
                                  128);
  }
  if constexpr (BulkScales) {
    if constexpr (true) {
      constexpr int Line = DECODE_COLS / 2;
      constexpr int Bytes = 16;
      constexpr int Entries = Line / Bytes;
      constexpr int Steps = KBlock / 64;
      const int v = tid ^ 32;
      if (v < Entries * Steps) {
        const int k = v / Entries;
        const int c = v % Entries;
        const auto *base = reinterpret_cast<const uint8_t *>(scales) + 128 +
                           ((expert * N + (col0 & ~255)) * (K / 64) +
                            (k0 / 64 + k) * 256 + (col0 & 255)) /
                               2;
        copy_decode_operand_async<Bytes>(reinterpret_cast<uint8_t *>(stage.ws) +
                                             v * Bytes,
                                         base + c * Bytes);
      }
    } else {
      constexpr int Piece = DECODE_COLS > 256 ? 256 : DECODE_COLS;
      if (tid < 32 * (DECODE_COLS / Piece)) {
        const int chunk = tid / 32;
        const int c = col0 + chunk * 256;
        const auto *scale = scales + 64 +
                            ((expert * N + (c & ~255)) * (K / 64) +
                             (k0 / 64) * 256 + (c & 255)) /
                                4;
        auto *dst = stage.ws[0] + chunk * (KBlock / 64) * Piece / 4;
        prefetch_decode_weight_scales<KBlock, Piece / 4>(dst, scale, 128);
      }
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
#else
  if (tid < 32) {
    const int row = (tid / 32) * 128;
    const U32 *plane =
        weights + (expert * N + col0) * (K / 8) + k0 * (DECODE_COLS / 8);
    async_weight_panel<128, true>(stage.w[row], plane + row * (KBlock / 8),
                                  128);
  }
  constexpr int Teams = KBlock * DECODE_COLS / (128 * 16);
  const int group = tid ^ 32;
  if (group < Teams) {
    const auto *src = reinterpret_cast<const uint8_t *>(scales) + 128 +
                      (expert * N + col0) * (K / 128) +
                      k0 * (DECODE_COLS / 128);
    copy_decode_operand_async<16>(
        reinterpret_cast<uint8_t *>(stage.ws) + 16 * group, src + 16 * group);
#endif
  }
  }
  if constexpr (CopyActivation) {
#if TS_RANKS == 4 && TS_CAPACITY == 4
  if constexpr (!Down && WideWeight && BulkScales) {
    if (k0 == 0 && row0 + (col0 / DECODE_COLS) < int(gridDim.x)) {
      if (tid == 0) {
        auto input_gate = hggc::atomic_ref<int, hggc::thread_scope_device>(
            a.row_slot[448 + int(blockIdx.x) % 4]);
        const int expected_color =
            int(reinterpret_cast<const uint64_t *>(a.recv)[-1] & 1u);
        while (input_gate.load(hggc::memory_order_relaxed) != expected_color) {
        }
        hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                  hggc::thread_scope_device);
      }
      __syncthreads();
    }
  }
#elif TS_RANKS == 8 && TS_CAPACITY == 4
  if constexpr (!Down && WideWeight && BulkScales) {
    if (k0 == 0 && row0 + (col0 / DECODE_COLS) < int(gridDim.x)) {
      if (tid == 0) {
        auto input_gate = hggc::atomic_ref<int, hggc::thread_scope_device>(
            a.row_slot[448 + int(blockIdx.x) % 16]);
        const int expected_color =
            int(reinterpret_cast<const uint64_t *>(a.recv)[-1] & 1u);
        while (input_gate.load(hggc::memory_order_relaxed) != expected_color) {
        }
        hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                  hggc::thread_scope_device);
      }
      __syncthreads();
    }
  }
#elif TS_CAPACITY == 1
  if constexpr (!Down && WideWeight && BulkScales) {
    if (k0 == 0) {
      for (int current_epoch = tid; current_epoch < rows * 8;
           current_epoch += 64) {
        const auto stage_epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1];
        auto *input_state = reinterpret_cast<uint64_t *>(a.recv) +
                            int(stage_epoch & 1) * 9 * R * kCapacity;
        auto ready_bit =
            PeerAtomic(input_state[(2 + current_epoch % 8) * R * kCapacity +
                                   a.row_token[row0 + current_epoch / 8]]);
        while (ready_bit.load(hggc::memory_order_relaxed) != stage_epoch) {
        }
        hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                  hggc::thread_scope_system);
      }
      __syncthreads();
    }
  }
#elif TS_CAPACITY == 2
  if constexpr (!Down && WideWeight && BulkScales) {
    if (k0 == 0 && row0 + (col0 / DECODE_COLS) < int(gridDim.x)) {
      if (tid == 0) {
        auto input_gate = hggc::atomic_ref<int, hggc::thread_scope_device>(
            a.row_slot[448 + int(blockIdx.x) % 8]);
        const int expected_color =
            int(reinterpret_cast<const uint64_t *>(a.recv)[-1] & 1u);
        while (input_gate.load(hggc::memory_order_relaxed) != expected_color) {
        }
        hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                  hggc::thread_scope_device);
      }
      __syncthreads();
    }
  }
#endif
  if constexpr (Down && BulkScales) {
    static_assert(BulkActivation && kTileRows <= 16);
    if (k0 == 0) {
      if (tid < 32) {
        auto done = hggc::atomic_ref<int, hggc::thread_scope_device>(
            a.ordinal[row0 / 16]);
        while (done.load(hggc::memory_order_relaxed) != 16) {
        }
        hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                  hggc::thread_scope_device);
      }
      __syncwarp();
    }
  }
#endif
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
#if TS_RANKS == 8 && TS_CAPACITY == 64
      for (int v = tid; v < rows * Vectors; v += 128) {
#elif TS_CAPACITY == 128
      for (int v = tid; v < rows * Vectors; v += 256) {
#else
    for (int v = tid; v < rows * Vectors; v += 64) {
#endif
        const int row = v / Vectors;
        const int vector = v % Vectors;
        const int token = Down ? row0 + row : a.row_token[row0 + row];
        const U32 *src = Down ? a.act + token * (I / 8)
                              : a.recv + kPayloadOffset + token * META;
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
      if (tid < rows) {
        const int token = a.row_token[row0 + tid];
        const auto *scale = reinterpret_cast<const uint16_t *>(
            a.recv + kPayloadOffset + token * META + PACKED);
        copy_decode_operand_async<KBlock / 32>(stage.xs[tid], scale + k0 / 64);
      }
    }
  }
  if constexpr (Commit)
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
