// SPDX-License-Identifier: MIT
// Adapted from t-head/sp-moe at 85adcbeb7677403936b63824e04c9edbe52ee962.
// Copyright (c) 2026 Alibaba Group
// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// The full license is in LICENSES/sp-moe.txt.

namespace ts_flash {
// The sender writes only its own interval in each destination's bank.
// Alternating the banks keeps new route metadata separate from the previous
// iteration until every source (even an empty one) has advanced.
__device__ __forceinline__ uint32_t *route_bank(const Launch &p, int dest,
                                                int source, uint32_t epoch) {
  auto *ptr =
      reinterpret_cast<uint32_t *>(p.peers[dest] + p.options.routes_offset);
  const int words = 2 * (Experts / p.ranks) + p.capacity * TopK;
  return ptr + (int64_t(epoch & 1u) * p.ranks + source) * words;
}

// Claim whole rows from the dispatch grid. The elected publisher also
// participates so progress never depends on a later CTA starting.
__device__ __forceinline__ void prepare_input(const Launch &p) {
  auto *local = p.peers[p.rank];
  auto *x = local + p.x_offset;
  auto *sf = reinterpret_cast<float *>(local + p.sf_offset);
  auto *counts = p.route_counts;
  const uint32_t tokens = p.tokens;
  const uint32_t warps = blockDim.x / 32;
  __shared__ uint32_t claim;
  uint32_t completed = 0;
  for (;;) {
    if (!threadIdx.x)
      claim = atomicAdd(counts, warps);
    __syncthreads();
    const uint32_t first = claim;
    if (first >= tokens)
      break;
    const uint32_t row = first + threadIdx.x / 32;
    if (row < tokens) {
      const int64_t offset = int64_t(row) * H;
      quantize_row<false, H>(p.input + offset, x + offset, sf + row);
    }
    completed += min(warps, tokens - first);
    __syncthreads();
  }
  if (completed) {
    isa::wait_stores();
    __syncwarp();
    if (threadIdx.x % 32 == 0)
      isa::fence_system_uncached();
    __syncthreads();
    if (!threadIdx.x)
      isa::fetch_add_device(counts + 1, completed);
  }
}

// The low three arrival bits identify the epoch. In the remaining 29
// bits an inline packet holds a five-bit count and up to 24 descriptor
// bits. The two high bits set together mark a count-only list. That
// leaves 27 bits, enough for all 2^26 possible slots of one sender.
struct RoutePacket {
  static constexpr int SlotBits = 4;
  static constexpr int Limit = 1 << SlotBits;
  static constexpr int ExpertBits = CompactExperts <= 16 ? 4 : 6;
  static constexpr int EntryBits = SlotBits + ExpertBits;
  static constexpr int Inline = 24 / EntryBits;
  static constexpr uint32_t ListTag = 3u << 27;
  static constexpr int TagBits = 3;
  static constexpr uint32_t TagMask = (1u << TagBits) - 1;
  static_assert(ReturnPeerShift == 26 && (Limit << 24) < ListTag);

  uint32_t payload;

  __device__ __forceinline__ int size() const {
    return payload >= ListTag ? payload & ~ListTag : payload >> 24;
  }

  __device__ __forceinline__ uint32_t entry(const uint32_t *in, int idx) const {
    if (idx >= Inline || payload >= ListTag)
      return isa::load_bypass(in + idx);
    const uint32_t bits =
        (payload >> (EntryBits * idx)) & ((1u << EntryBits) - 1);
    return ((bits >> SlotBits) << ReturnPeerShift) | (bits & (Limit - 1));
  }

  template <int Threads>
  __device__ static __forceinline__ RoutePacket
  exchange(const Launch &p, uint32_t epoch, int src, uint32_t *sent) {
    constexpr int Peers = CompactRanks, Local = CompactExperts;
    static_assert(Local <= (1 << ExpertBits) && Threads % Peers == 0 &&
                  Threads / Peers >= Inline);
    __shared__ uint32_t heads[Peers][Inline], inbox[Peers];
    const auto *ids = p.topk_idx;
    const int t = threadIdx.x;
    const int routes = p.tokens * TopK;
    uint32_t word = 0;
    if (routes <= Limit) {
      // Warp zero partitions up to 16 routes into inline entries and spills.
      if (t < 32) {
        bool spill = false;
        if (t < routes) {
          const uint64_t e = uint64_t(isa::load_bypass(ids + t));
          if (e < Experts) {
            const int dst = int(e) / Local;
            const uint32_t off = atomicAdd(sent + dst, 1u);
            const uint32_t expert = uint32_t(e) % Local;
            if (off < Inline) {
              heads[dst][off] = (expert << SlotBits) | t;
            } else {
              spill = true;
              isa::store_bypass(route_bank(p, dst, p.rank, epoch) + off,
                                (expert << ReturnPeerShift) | t);
            }
          }
        }
        __syncwarp();
        if (__ballot_sync(0xffffffffu, spill)) {
          isa::wait_remote_stores();
          __syncwarp();
          if (t == 0)
            isa::fence_system_uncached();
          __syncwarp();
        }
      }
      if (t < Peers) {
        const unsigned size = sent[t];
        word = size << 24;
#pragma unroll
        for (int j = 0; j < Inline; ++j)
          if (j < size)
            word |= heads[t][j] << (j * EntryBits);
      }
    } else {
      // Overlap the next ID load with this route's atomic and peer store.
      uint64_t current =
          t < routes ? uint64_t(isa::load_bypass(ids + t)) : uint64_t(Experts);
      for (int j = t; j < routes; j += Threads) {
        const uint64_t e = current;
        if (j + Threads < routes)
          current = uint64_t(isa::load_bypass(ids + j + Threads));
        if (e < Experts) {
          const int dst = int(e) / Local;
          const uint32_t off = atomicAdd(sent + dst, 1u);
          isa::store_bypass(route_bank(p, dst, p.rank, epoch) + off,
                            (uint32_t(e) % Local << ReturnPeerShift) | j);
        }
      }
      isa::wait_remote_stores();
      __syncwarp();
      if (t % 32 == 0)
        isa::fence_system_uncached();
      __syncthreads();
      if (t < Peers)
        word = sent[t] | ListTag;
    }
    // Prepare any remaining work here as well. Publication never
    // depends on another CTA starting, even with a single dispatch CU.
    if (p.input) {
      prepare_input(p);
      if (!t) {
        const uint32_t expected = uint32_t(p.tokens);
        while (isa::acquire_device(p.route_counts + 1) != expected)
          isa::pause();
      }
      __syncthreads();
    }
    // Every source publishes once, even when empty. The previous word
    // in this bank is two epochs old (four on wrap), so its tag differs.
    if (t < Peers) {
      const uint32_t tag = epoch & TagMask;
      comm::publish_epoch(header(p, t).arrivals[epoch & 1u] + p.rank,
                          (word << TagBits) | tag);
      const auto *flag = header(p, p.rank).arrivals[epoch & 1u] + t;
      while (((word = isa::acquire(flag)) & TagMask) != tag)
        isa::pause();
      inbox[t] = word >> TagBits;
    }
    __syncthreads();
    return {inbox[src]};
  }
};

// Dispatch
__device__ __forceinline__ void wait_for(const uint32_t *word,
                                         uint32_t expected) {
  while (isa::load_bypass(word) != expected)
    isa::pause();
  (void)isa::acquire_device(word);
}

__device__ __forceinline__ uint32_t arrive(uint32_t *word, uint32_t count = 1) {
  return isa::fetch_add_device(word, count);
}

__device__ __forceinline__ void trace_unit(const Launch &p, int role) {
  if (p.options.placement && threadIdx.x == 0) {
    const uint32_t unit = isa::unit_id();
    if (unit < 128)
      atomicOr(p.options.placement + role * 4 + unit / 32, 1u << (unit % 32));
  }
}

__device__ __forceinline__ uint32_t next_epoch(const Launch &p) {
  const uint32_t previous =
      isa::load_bypass(header(p, p.rank).outputs_ready + p.rank);
  // Zero is the unpublished sentinel. Keep the bank alternating at wrap.
  return previous == 0xffffffffu ? 2u : previous + 1u;
}
// Send one packed (expert, slot) descriptor per live route.
// The sender owns a disjoint interval in each alternating bank. The first
// resident CTA to claim this epoch publishes routing metadata for all pulls.
template <int DispatchThreads, bool LongFirst>
__device__ __forceinline__ void compact_routes(const Launch &p, Queues &q) {
  constexpr int Local = CompactExperts, Peers = CompactRanks;
  constexpr int Rows = 64;
  static_assert(Local <= 32);
  const int t = threadIdx.x;
  // Initialize the exchange counters at the same barrier as the election.
  __shared__ uint32_t owner_epoch, sent[Peers];
  __shared__ uint32_t count[Local], cursor[Local], base[Local];
  if (t < Peers)
    sent[t] = 0;
  if (t < Local)
    count[t] = 0;
  if (t == 0) {
    // All CTAs participate once, even those that skip the pull. The
    // first resident CTA wins and the last arrival resets the counter
    // for the next launch, whose grid size may differ.
    const bool owner = atomicInc(&q.arrived, gridDim.x - 1) == 0;
    const uint32_t epoch = next_epoch(p);
    if (owner) {
      q.start = epoch;
      q.w1_ticket = q.ready = q.pull = 0;
    } else if (!p.input) {
      wait_for(&q.metadata, epoch);
    }
    owner_epoch = owner ? epoch : 0;
  }
  __syncthreads();
  const uint32_t epoch = owner_epoch;
  if (!epoch) {
    if (p.input) {
      prepare_input(p);
      if (!t)
        wait_for(&q.metadata, next_epoch(p));
      __syncthreads();
    }
    return;
  }
  constexpr int Team = DispatchThreads / Peers;
  const int src = t / Team;
  const auto *in = route_bank(p, p.rank, src, epoch);
  const auto packet =
      RoutePacket::exchange<DispatchThreads>(p, epoch, src, sent);
  const int n = packet.size();
  // Keep the common routes and their histogram offsets in registers.
  // Count uncached routes first so they own the first rows of each
  // expert. Cached routes reserve positions after that prefix.
  constexpr int Cached = 4;
  const int lane_in_team = t % Team;
  const int overflow = lane_in_team + Cached * Team;
  uint32_t entries[Cached]{};
  int positions[Cached]{};
#pragma unroll
  for (int j = 0; j < Cached; ++j) {
    const int idx = lane_in_team + j * Team;
    if (idx < n)
      entries[j] = packet.entry(in, idx);
  }
  for (int j = overflow; j < n; j += Team)
    atomicAdd(count + (isa::load_bypass(in + j) >> ReturnPeerShift), 1u);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Cached; ++j)
    if (lane_in_team + j * Team < n)
      positions[j] = atomicAdd(count + (entries[j] >> ReturnPeerShift), 1u);
  __syncthreads();
  // All 24 local experts fit into one warp.
  if (t < 32) {
    const uint32_t rows = t < Local ? count[t] : 0;
    uint32_t tiles = (rows + Rows - 1) / Rows;
    const int lane = t % 32;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const uint32_t blocks = __shfl_up_sync(0xffffffff, tiles, i);
      if (lane >= i)
        tiles += blocks;
    }
    if (lane == 31)
      isa::store_bypass(&q.tiles, tiles);
    if constexpr (LongFirst) {
      // Deterministic tie breaking keeps the ticket ranges disjoint.
      uint32_t offset = 0;
#pragma unroll
      for (int j = 0; j < Local; ++j) {
        const uint32_t n = __shfl_sync(0xffffffffu, rows, j);
        if (n > rows || (n == rows && j < t))
          offset += (n + Rows - 1) / Rows;
      }
      if (t < Local)
        base[t] = offset;
    } else if (t < Local) {
      base[t] = tiles - (rows + Rows - 1) / Rows;
    }
    __syncwarp();
  }
  if (t < Local) {
    const int rows = count[t];
    const uint32_t tiles = base[t];
    cursor[t] = 0;
    if (p.stats)
      p.stats[t] += rows;
    const int split = short_start(rows);
    for (int off = 0; off < rows; off += Rows) {
      const int idx = tiles + off / Rows;
      isa::store_bypass(&p.tiles[idx].expert, t);
      const int live =
          off < split ? min(Rows, rows - off)
                      : min(Short, rows - split - (off - split) / Rows * Short);
      isa::store_bypass(&p.tiles[idx].rows, live);
      isa::store_bypass(p.tile_ready + idx, 0u);
      isa::store_bypass(p.options.retired + idx, 0u);
      isa::store_bypass(p.finished_first + idx, 0u);
    }
  }
  __syncthreads();
  auto scatter = [&](uint32_t entry, int row) {
    const int e = entry >> ReturnPeerShift;
    const int tail = max(0, row - short_start(count[e]));
    const int dest = base[e] * Rows + row + (tail / Short) * (Rows - Short);
    isa::store_bypass(p.return_rows + dest,
                      encode_return_row(src, int(entry & ReturnSlotMask)));
  };
#pragma unroll
  for (int j = 0; j < Cached; ++j)
    if (lane_in_team + j * Team < n)
      scatter(entries[j], positions[j]);
  for (int j = overflow; j < n; j += Team) {
    const uint32_t entry = isa::load_bypass(in + j);
    scatter(entry, atomicAdd(cursor + (entry >> ReturnPeerShift), 1u));
  }
  isa::wait_stores();
  __syncthreads();
  if (t == 0)
    isa::release_device(&q.metadata, epoch);
}

// Each warp moves an E4M3 row and one FP32 scale. Its caller owns
// publication so several warps can share a single release operation.
template <int Rows>
__device__ __forceinline__ void pull_row(const Launch &p, int slot, int r,
                                         int src, int j) {
  const int lane = threadIdx.x % 32;
  const int dest = slot * Rows + r;
  const auto *peer = p.peers[src];
  const int token = j / TopK;
  constexpr int Vectors = H / 16;
  const auto *x = reinterpret_cast<const uint4 *>(peer + p.x_offset) +
                  int64_t(token) * Vectors;
  auto *out = reinterpret_cast<uint4 *>(p.grouped_x) + int64_t(dest) * Vectors;
  const auto *sf = reinterpret_cast<const float *>(peer + p.sf_offset);
  const float scale = lane == 0 ? isa::load_bypass(sf + token) : 0.f;
  uint4 data[(Vectors + 31) / 32];
#pragma unroll
  for (int k = 0; k < (Vectors + 31) / 32; ++k)
    if (k * 32 + lane < Vectors) {
      const auto *ptr = x + k * 32 + lane;
      data[k] = comm::load_peer(ptr, isa::first_lane(src) == p.rank);
    }
  if (lane == 0) {
    isa::store_bypass(p.grouped_sf + dest, scale);
  }
#pragma unroll
  for (int k = 0; k < (Vectors + 31) / 32; ++k)
    if (k * 32 + lane < Vectors) {
      isa::store_bulk(out + k * 32 + lane, data[k]);
    }
}

// A live pull can observe a completed FC1 tile in the same launch.
__device__ __forceinline__ void publish_pull(const Launch &p, const Queues &q,
                                             int slot, uint32_t credit,
                                             bool live) {
  if (p.options.placement && live && isa::load_bypass(&q.ready))
    atomicOr(p.options.placement + 20, 1u);
  arrive(p.tile_ready + slot, credit);
}

// The compact exchange has already written every live row's return
// descriptor. Reuse it for the pull instead of decoding the route twice.
// Each CTA copies interleaved stripes of one tile. Even an empty
// stripe contributes its credit, so the final count is exactly Rows.
template <int Rows, int Threads, int Groups>
__device__ __forceinline__ void pull_tiles(const Launch &p, Queues &q,
                                           int tiles) {
  static_assert(Groups > 1 && Rows % Groups == 0);
  constexpr int Warps = Threads / 32;
  __shared__ int job;
  for (;;) {
    if (!threadIdx.x)
      job = int(atomicAdd(&q.pull, 1u));
    __syncthreads();
    const int ticket = job;
    const int tile = ticket / Groups;
    if (tile >= tiles)
      return;
    const int rows = isa::load_bypass(&p.tiles[tile].rows);
    const int first = ticket % Groups * Warps + int(threadIdx.x) / 32;
    for (int row = first; row < rows; row += Warps * Groups) {
      const uint32_t desc = isa::load_bypass(p.return_rows + tile * Rows + row);
      pull_row<Rows>(p, tile, row, desc >> ReturnPeerShift,
                     desc & ReturnSlotMask);
    }
    isa::wait_stores();
    __syncthreads();
    if (!threadIdx.x)
      publish_pull(p, q, tile, Rows / Groups, first < rows);
  }
}

} // namespace ts_flash
