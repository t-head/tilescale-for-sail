#pragma once

// Count assignments, lay out row tiles and scatter source addresses. Logical
// counters stay in the original expert order.

#if TS_RANKS == 8 && TS_CAPACITY == 8
__device__ __forceinline__ void wait_for_payloads(const Args &a,
                                                  uint64_t epoch) {
  constexpr int All = R * kCapacity;
  static_assert(All <= 512);
  if (threadIdx.x < All) {
    auto *ready = reinterpret_cast<uint64_t *>(a.recv) + kInboxOffset +
                  int(epoch & 1) * 3 * All + 2 * All;
    auto cell = PeerAtomic(ready[threadIdx.x]);
    while (cell.load(hggc::memory_order_relaxed) != epoch) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
}
#elif TS_RANKS == 8 && TS_CAPACITY == 16
__device__ __forceinline__ void wait_for_payloads(const Args &a,
                                                  uint64_t epoch) {
  constexpr int All = R * kCapacity;
  static_assert(All <= 512);
  if (threadIdx.x < All) {
    auto *ready = reinterpret_cast<uint64_t *>(a.recv) + kInboxOffset + 2 * All;
    auto cell = PeerAtomic(ready[threadIdx.x]);
    while (cell.load(hggc::memory_order_relaxed) != epoch) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
}
#endif
__device__ __forceinline__ void build_route(const Args &a, uint64_t epoch) {
#if TS_CAPACITY >= 64
#if TS_RANKS == 4 && TS_CAPACITY == 64
  constexpr int Workers = 1024, Batch = 3 * (Workers / 32);
  constexpr int Tokens = R * kCapacity, Passes = (Tokens + Batch - 1) / Batch;
  constexpr int Group = E / 32;
  static_assert(Workers >= E && Workers % 32 == 0 && E % 32 == 0);
  const int tid = threadIdx.x, lane = tid % 32, base = 3 * (tid / 32);
  __shared__ int hist[E], logical[E], start[E];
  if (tid < E) {
#elif TS_RANKS == 4 && TS_CAPACITY == 128
  constexpr int Workers = 1024, Batch = Workers / 2;
  constexpr int Tokens = R * kCapacity, Lines = (Tokens + Batch - 1) / Batch,
                Passes = 5 * Lines;
  constexpr int Group = E / 32;
  static_assert(Workers >= E && Workers % 32 == 0 && E % 32 == 0);
  const int tid = threadIdx.x, lane = tid % 32, base = 3 * (tid / 32);
  __shared__ int hist[E], logical[E], start[E];
  if (tid < E) {
#elif TS_RANKS == 8 && TS_CAPACITY == 64
  constexpr int Workers = 512, Batch = Workers / 2;
  constexpr int Tokens = R * kCapacity, Lines = (Tokens + Batch - 1) / Batch,
                Passes = 5 * Lines;
  constexpr int Group = E / 32;
  static_assert(Workers >= E && Workers % 32 == 0 && E % 32 == 0);
  const int tid = threadIdx.x, lane = tid % 32, base = 3 * (tid / 32);
  __shared__ int hist[E], logical[E], start[E];
  if (tid < E) {
#else
  constexpr int Workers = 512, All = R * kCapacity, NG = 4, Tokens = All / NG,
                Batch = Workers / 2;
  static_assert(All % NG == 0 && kExpertBlock == E && E == 64);
  constexpr int Lines = (Tokens + Batch - 1) / Batch, Passes = 5 * Lines,
                Group = 2;
  const int tid = threadIdx.x, lane = tid % 32, base = int(blockIdx.x) * Tokens;
  using Atomic = hggc::atomic_ref<int, hggc::thread_scope_device>;
  __shared__ int hist[E];
  if (tid < E)
#endif
    hist[tid] = 0;
#if TS_RANKS == 4 && TS_CAPACITY == 64
    if constexpr (kExpertBlock != E)
      logical[tid] = 0;
  }
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv);
  int experts[Passes], ordinals[Passes];
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < Passes; ++pass) {
    const int first = base + pass * Batch;
    const int token = first + lane / 10;
    uint64_t msg = 0;
    if (lane < 6 && first + lane / 2 < Tokens) {
      auto ready = PeerAtomic(inbox[2 * first + lane]);
      do {
        msg = ready.load(hggc::memory_order_acquire);
      } while ((msg >> 50) != (epoch & 0x3fffu));
    }
    const U32 lo = __shfl_sync(0xffffffffu, U32(msg), lane / 5);
    const U32 hi = __shfl_sync(0xffffffffu, U32(msg >> 32), lane / 5);
    const uint64_t ids = (uint64_t(hi) << 32) | lo;
    const unsigned id = unsigned(ids >> (10 * (lane % 5))) & 1023u;
    int e = -1, n = -1;
    if (lane < 30 && token < Tokens && id < R * E) {
      if constexpr (kExpertBlock != E) {
        if (id / E == unsigned(a.rank))
          atomicAdd(logical + id % E, 1);
      }
      if (expert_owner(id) == a.rank) {
        e = int(id / (R * kExpertBlock) * kExpertBlock + id % kExpertBlock);
        n = atomicAdd(hist + e, 1);
      }
    }
    experts[pass] = e;
    ordinals[pass] = n;
  }
  __syncthreads();
  if (tid == 0)
    packet_header(a, a.rank)[0] = epoch;
  if (tid < E) {
    a.counts[tid] = hist[tid];
    if (a.taken)
      a.taken[tid] += kExpertBlock == E ? hist[tid] : logical[tid];
  }
  if (tid < 32) {
    int slabs[Group], total = 0;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      slabs[i] = (hist[lane * Group + i] + kTileRows - 1) / kTileRows;
      total += slabs[i];
    }
    int end = total;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, end, i);
      if (lane >= i)
        end += x;
    }
    int tile = end - total;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      const int e = lane * Group + i;
      start[e] = tile;
      a.offset[e] = tile;
      tile += slabs[i];
    }
    if (lane == 31)
      a.offset[E] = end;
#elif TS_RANKS == 4 && TS_CAPACITY == 128
    if constexpr (kExpertBlock != E)
      logical[tid] = 0;
  }
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv);
  int experts[Passes], ordinals[Passes];
  __syncthreads();
#pragma unroll
  for (int line = 0; line < Lines; ++line) {
    const int token = line * Batch + tid / 2;
    uint64_t msg = 0;
    if (token < Tokens) {
      auto ready = PeerAtomic(inbox[line * Workers + tid]);
      do {
        msg = ready.load(hggc::memory_order_relaxed);
      } while ((msg >> 50) != (epoch & 0x3fffu));
    }
#pragma unroll
    for (int r = 0; r < 5; r++) {
      const int pass = line * 5 + r;
      const unsigned id = unsigned(msg >> (10 * r)) & 1023u;
      int e = -1, n = -1;
      if (token < Tokens && id < R * E) {
        if constexpr (kExpertBlock != E) {
          if (id / E == unsigned(a.rank))
            atomicAdd(logical + id % E, 1);
        }
        if (expert_owner(id) == a.rank) {
          e = int(id / (R * kExpertBlock) * kExpertBlock + id % kExpertBlock);
          n = atomicAdd(hist + e, 1);
        }
      }
      experts[pass] = e;
      ordinals[pass] = n;
    }
  }
  __syncthreads();
  hggc::atomic_thread_fence(hggc::memory_order_acquire,
                            hggc::thread_scope_system);
  if (tid == 0)
    packet_header(a, a.rank)[0] = epoch;
  if (tid < E) {
    a.counts[tid] = hist[tid];
    if (a.taken)
      a.taken[tid] += kExpertBlock == E ? hist[tid] : logical[tid];
  }
  if (tid < 32) {
    int slabs[Group], total = 0;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      slabs[i] = (hist[lane * Group + i] + kTileRows - 1) / kTileRows;
      total += slabs[i];
    }
    int end = total;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, end, i);
      if (lane >= i)
        end += x;
    }
    int tile = end - total;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      const int e = lane * Group + i;
      start[e] = tile;
      a.offset[e] = tile;
      tile += slabs[i];
    }
    if (lane == 31)
      a.offset[E] = end;
#elif TS_RANKS == 8 && TS_CAPACITY == 64
    if constexpr (kExpertBlock != E)
      logical[tid] = 0;
  }
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv) + kInboxOffset;
  int experts[Passes], ordinals[Passes];
  __syncthreads();
#pragma unroll
  for (int line = 0; line < Lines; ++line) {
    const int token = line * Batch + tid / 2;
    uint64_t msg = 0;
    if (token < Tokens) {
      auto ready = PeerAtomic(inbox[line * Workers + tid]);
      do {
        msg = ready.load(hggc::memory_order_relaxed);
      } while ((msg >> 51) != (epoch & 0x1fffu));
    }
#pragma unroll
    for (int r = 0; r < 5; r++) {
      const int pass = line * 5 + r;
      const unsigned id = unsigned(msg >> (10 * r)) & 1023u;
      int e = -1, n = -1;
      if (token < Tokens && id < R * E) {
        if constexpr (kExpertBlock != E) {
          if (id / E == unsigned(a.rank))
            atomicAdd(logical + id % E, 1);
        }
        if (expert_owner(id) == a.rank) {
          e = int(id / (R * kExpertBlock) * kExpertBlock + id % kExpertBlock);
          n = atomicAdd(hist + e, 1);
        }
      }
      experts[pass] = e;
      ordinals[pass] = n;
    }
  }
  __syncthreads();
  if (tid == 0)
    packet_header(a, a.rank)[0] = epoch;
  if (tid < E) {
    a.counts[tid] = hist[tid];
    if (a.taken)
      a.taken[tid] += kExpertBlock == E ? hist[tid] : logical[tid];
  }
  if (tid < 32) {
    int slabs[Group], total = 0;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      slabs[i] = (hist[lane * Group + i] + kTileRows - 1) / kTileRows;
      total += slabs[i];
    }
    int end = total;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, end, i);
      if (lane >= i)
        end += x;
    }
    int tile = end - total;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      const int e = lane * Group + i;
      start[e] = tile;
      a.offset[e] = tile;
      tile += slabs[i];
    }
    if (lane == 31)
      a.offset[E] = end;
#else
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv) + kInboxOffset;
  int experts[Passes], ordinals[Passes], route_slots[Passes];
  __syncthreads();
#pragma unroll
  for (int line = 0; line < Lines; ++line) {
    const int token = line * Batch + tid / 2;
    uint64_t msg = 0;
    if (token < Tokens) {
      auto ready = PeerAtomic(inbox[2 * base + line * Workers + tid]);
      do {
        msg = ready.load(hggc::memory_order_relaxed);
      } while ((msg >> 35) != (epoch & 0x1fffffffu));
    }
    U32 hits = U32(msg >> 30) & 31u;
#pragma unroll
    for (int r = 0; r < 5; r++) {
      const int pass = line * 5 + r;
      int n = -1;
      const int slot = __ffs(hits | 32u) - 1;
      const int e = (unsigned(msg) >> (6 * slot)) & 63u;
      if (hits) {
        n = atomicAdd(hist + e, 1);
        hits &= hits - 1;
      }
      experts[pass] = e;
      ordinals[pass] = n;
      route_slots[pass] = slot;
    }
  }
  __syncthreads();
  if (tid < E)
    hist[tid] = atomicAdd(a.row_slot + tid, hist[tid]);
  __syncthreads();
  if (tid < 32) {
    int last = 0;
    if (!tid)
      last = Atomic(a.row_slot[128]).fetch_add(1, hggc::memory_order_acq_rel) ==
             NG - 1;
    last = __shfl_sync(0xffffffffu, last, 0);
    __syncwarp();
    if (last) {
      int slabs[Group], total = 0;
#pragma unroll
      for (int j = 0; j < Group; j++) {
        const int e = lane * Group + j;
        const int num = a.row_slot[e];
        slabs[j] = (num + kTileRows - 1) / kTileRows;
        total += slabs[j];
        a.counts[e] = num;
        if (a.taken)
          a.taken[e] += num;
        a.row_slot[e] = 0;
      }
      int end = total;
#pragma unroll
      for (int i = 1; i < 32; i *= 2) {
        const int v = __shfl_up_sync(0xffffffffu, end, i);
        if (lane >= i)
          end += v;
      }
      int off = end - total;
#pragma unroll
      for (int j = 0; j < Group; j++) {
        a.offset[lane * Group + j] = off;
        off += slabs[j];
      }
      if (lane == 31)
        a.offset[E] = end;
      if (!tid) {
        packet_header(a, a.rank)[0] = epoch;
        Atomic(a.row_slot[128]).store(0, hggc::memory_order_relaxed);
      }
      __syncwarp();
      if (!tid)
        Atomic(a.row_slot[160]).store(int(epoch), hggc::memory_order_release);
    }
  }
  if (tid == 0) {
    while (Atomic(a.row_slot[160]).load(hggc::memory_order_acquire) !=
           int(epoch)) {
    }
#endif
  }
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
  constexpr int Workers = 512, Batch = Workers / 2;
  constexpr int Tokens = R * kCapacity, Lines = (Tokens + Batch - 1) / Batch,
#if TS_RANKS == 8 && TS_CAPACITY == 8
                kMsgLanes = 2, kMessagePitch = 2 * kMsgLanes,
                kIdSlots = (5 + kMsgLanes - 1) / kMsgLanes,
                kMsgWaves = (Tokens * kMessagePitch + Workers - 1) / Workers,
                Passes = kIdSlots * kMsgWaves;
#else
                Passes = 5 * Lines;
#endif
  constexpr int Group = E / 32;
  static_assert(Workers >= E && Workers % 32 == 0 && E % 32 == 0);
  const int tid = threadIdx.x, lane = tid % 32, base = 3 * (tid / 32);
#if TS_RANKS == 8 && TS_CAPACITY == 8
  constexpr int JoinPitch = 4;
  if (tid < 8)
#elif TS_RANKS == 8 && TS_CAPACITY == 32
  constexpr int JoinPitch = R * kCapacity * TOP >= 32 ? 16 : 1;
  static_assert(kColumnGroups * JoinPitch <= R * kCapacity * TOP);
  if (tid < kColumnGroups)
#else
  constexpr int JoinPitch = R * kCapacity * TOP >= 32 ? 16 : 1;
  if (tid < 2)
#endif
    a.row_slot[tid * JoinPitch] = 0;
  __shared__ int hist[E], logical[E], start[E];
  if (tid < E) {
    hist[tid] = 0;
    if constexpr (kExpertBlock != E)
      logical[tid] = 0;
  }
  constexpr int Total = R * kCapacity * TOP;
  constexpr int Bound = Total > E ? E + (Total - E) / kTileRows : Total;
  for (int c = tid; c < 1 * Bound; c += Workers)
    a.ordinal[c] = 0;
#if TS_RANKS == 8 && TS_CAPACITY == 8
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv) + kInboxOffset +
                int(epoch & 1) * 3 * R * kCapacity;
  static_assert(Lines == 1);
  int experts[Passes], ordinals[Passes], positions[Passes];
  __syncthreads();
#pragma unroll
  for (int l = 0; l < kMsgWaves; l++) {
    int word = l * Workers + tid, token = word / kMessagePitch;
    uint64_t msg = ~uint64_t(0);
    if (token < Tokens) {
      auto src = PeerAtomic(inbox[word / kMsgLanes]);
      do {
        msg = src.load(hggc::memory_order_relaxed);
      } while ((msg >> 51) != (epoch & 8191u));
    }
#pragma unroll
    for (int j = 0; j < kIdSlots; j++) {
      int slot = word % kMsgLanes + j * kMsgLanes;
      unsigned id = unsigned(msg >> (10 * (slot < 5 ? slot : 0))) & 1023u;
      int e = -1, n = -1;
      if (slot < 5 && token < Tokens && id < R * E) {
        if (id / E == unsigned(a.rank))
          atomicAdd(logical + id % E, 1);
        if (expert_owner(id) == a.rank) {
          e = id / (R * kExpertBlock) * kExpertBlock + id % kExpertBlock;
          n = atomicAdd(hist + e, 1);
        }
      }
      const int pass = l * kIdSlots + j;
      positions[pass] = slot;
      experts[pass] = e;
      ordinals[pass] = n;
#elif TS_RANKS == 8 && TS_CAPACITY == 16
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv) + kInboxOffset;
  static_assert(Lines == 1);
  int experts[Passes], ordinals[Passes], positions[Passes];
  __syncthreads();
#pragma unroll
  for (int line = 0; line < Lines; ++line) {
    const int token = line * Batch + tid / 2;
    uint64_t msg = 0;
    if (token < Tokens) {
      auto ready = PeerAtomic(inbox[line * Workers + tid]);
      do {
        msg = ready.load(hggc::memory_order_relaxed);
      } while ((msg >> 40) != (epoch & 0xffffffu));
    }
    unsigned hits = unsigned(msg >> 30) & 31u;
    if constexpr (kExpertBlock != E) {
      unsigned logmask = unsigned(msg >> 35) & 31u;
      while (logmask) {
        const int slot = __ffs(logmask) - 1;
        const int e = int((msg >> (6 * slot)) & 63u);
        const int g = e / kExpertBlock;
        const int rotation = ((335 * g + 250) >> 8) & (R - 1);
        const int bank = a.rank ^ rotation;
        const int logical_e =
            (hits & (1u << slot))
                ? ((g * R + bank) * kExpertBlock + e % kExpertBlock) % E
                : e;
        atomicAdd(logical + logical_e, 1);
        logmask &= logmask - 1;
      }
    }
#pragma unroll
    for (int r = 0; r < 5; r++) {
      int n = -1, e = -1, slot = 0;
      if (hits) {
        slot = __ffs(hits) - 1;
        e = int((msg >> (6 * slot)) & 63u);
        n = atomicAdd(hist + e, 1);
        hits &= hits - 1;
      }
      positions[r] = slot;
      experts[r] = e;
      ordinals[r] = n;
#else
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv);
  int experts[Passes], ordinals[Passes];
  __syncthreads();
#pragma unroll
  for (int line = 0; line < Lines; ++line) {
    const int token = line * Batch + tid / 2;
    uint64_t msg = 0;
    if (token < Tokens) {
      auto ready = PeerAtomic(inbox[line * Workers + tid]);
      do {
        msg = ready.load(hggc::memory_order_relaxed);
      } while ((msg >> 51) != (epoch & 0x1fffu));
    }
#pragma unroll
    for (int r = 0; r < 5; r++) {
      const int pass = line * 5 + r;
      const unsigned id = unsigned(msg >> (10 * r)) & 1023u;
      int e = -1, n = -1;
      if (token < Tokens && id < R * E) {
        if constexpr (kExpertBlock != E) {
          if (id / E == unsigned(a.rank))
            atomicAdd(logical + id % E, 1);
        }
        if (expert_owner(id) == a.rank) {
          e = int(id / (R * kExpertBlock) * kExpertBlock + id % kExpertBlock);
          n = atomicAdd(hist + e, 1);
        }
      }
      experts[pass] = e;
      ordinals[pass] = n;
#endif
    }
  }
  __syncthreads();
#if TS_RANKS == 8 && TS_CAPACITY == 8
  if (!tid)
    reinterpret_cast<uint64_t *>(a.recv)[-2] = epoch;
#else
  if (tid == 0)
    packet_header(a, a.rank)[0] = epoch;
#endif
  if (tid < E) {
    a.counts[tid] = hist[tid];
    if (a.taken)
      a.taken[tid] += kExpertBlock == E ? hist[tid] : logical[tid];
  }
  if (tid < 32) {
#if TS_RANKS == 8 && TS_CAPACITY == 8
    static_assert(E == 64);
    const int lo = hist[lane], hi = hist[lane + 32];
    if (!__ballot_sync(0xffffffffu, lo > kTileRows || hi > kTileRows)) {
      unsigned l = __ballot_sync(0xffffffffu, lo != 0);
      unsigned h = __ballot_sync(0xffffffffu, hi != 0);
      unsigned pre = (1u << lane) - 1;
      a.offset[lane] = start[lane] = __popc(l & pre);
      a.offset[lane + 32] = start[lane + 32] = __popc(l) + __popc(h & pre);
      if (!lane)
        a.offset[E] = __popc(l) + __popc(h);
    } else {
      int slabs[Group], total = 0;
#pragma unroll
      for (int i = 0; i < Group; ++i) {
        slabs[i] = (hist[lane * Group + i] + kTileRows - 1) / kTileRows;
        total += slabs[i];
      }
      int end = total;
#pragma unroll
      for (int i = 1; i < 32; i *= 2) {
        const int x = __shfl_up_sync(0xffffffffu, end, i);
        if (lane >= i)
          end += x;
      }
      int tile = end - total;
#pragma unroll
      for (int i = 0; i < Group; ++i) {
        const int e = lane * Group + i;
        start[e] = tile;
        a.offset[e] = tile;
        tile += slabs[i];
      }
      if (lane == 31)
        a.offset[E] = end;
    }
#elif TS_RANKS == 8 && TS_CAPACITY == 16
    static_assert(E == 64);
    const int lo = hist[lane], hi = hist[lane + 32];
    if (!__ballot_sync(0xffffffffu, lo > kTileRows || hi > kTileRows)) {
      const unsigned l = __ballot_sync(0xffffffffu, lo != 0);
      const unsigned h = __ballot_sync(0xffffffffu, hi != 0);
      const unsigned before = (1u << lane) - 1;
      start[lane] = __popc(l & before);
      start[lane + 32] = __popc(l) + __popc(h & before);
      a.offset[lane] = start[lane];
      a.offset[lane + 32] = start[lane + 32];
      if (!lane)
        a.offset[E] = __popc(l) + __popc(h);
    } else {
      int slabs[Group], total = 0;
#pragma unroll
      for (int i = 0; i < Group; ++i) {
        slabs[i] = (hist[lane * Group + i] + kTileRows - 1) / kTileRows;
        total += slabs[i];
      }
      int end = total;
#pragma unroll
      for (int i = 1; i < 32; i *= 2) {
        const int x = __shfl_up_sync(0xffffffffu, end, i);
        if (lane >= i)
          end += x;
      }
      int tile = end - total;
#pragma unroll
      for (int i = 0; i < Group; ++i) {
        const int e = lane * Group + i;
        start[e] = tile;
        a.offset[e] = tile;
        tile += slabs[i];
      }
      if (lane == 31)
        a.offset[E] = end;
    }
#else
    int slabs[Group], total = 0;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      slabs[i] = (hist[lane * Group + i] + kTileRows - 1) / kTileRows;
      total += slabs[i];
    }
    int end = total;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, end, i);
      if (lane >= i)
        end += x;
    }
    int tile = end - total;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      const int e = lane * Group + i;
      start[e] = tile;
      a.offset[e] = tile;
      tile += slabs[i];
    }
    if (lane == 31)
      a.offset[E] = end;
#endif
  }
#else
  constexpr int Workers = 64, Batch = Workers / 2;
  constexpr int Tokens = R * kCapacity, Lines = (Tokens + Batch - 1) / Batch,
#if TS_RANKS == 4 && TS_CAPACITY == 4
                kIdLanes = 2, kSeparate = 0,
                kCodes = (5 + kIdLanes - 1) / kIdLanes;
  constexpr int kIdWidth = 2 * kIdLanes * (1 + kSeparate),
                kIdWaves = (Tokens * kIdWidth + Workers - 1) / Workers,
                Passes = kCodes * kIdWaves;
#elif (TS_RANKS == 4 && TS_CAPACITY <= 2) || (TS_RANKS == 8 && TS_CAPACITY == 1)
                kIdLanes = 4, kSeparate = 0,
                kCodes = (5 + kIdLanes - 1) / kIdLanes;
  constexpr int kIdWidth = 2 * kIdLanes * (1 + kSeparate),
                kIdWaves = (Tokens * kIdWidth + Workers - 1) / Workers,
                Passes = kCodes * kIdWaves;
#else
                Passes = 5 * Lines;
#endif
  constexpr int Group = E / 32;
  static_assert(Workers >= 32 && Workers % 32 == 0 && E % 32 == 0);
  const int tid = threadIdx.x, lane = tid % 32, base = 3 * (tid / 32);
#if TS_RANKS == 4 && TS_CAPACITY == 8
  constexpr int JoinPitch = R * kCapacity * TOP >= 128 ? 16 : 1;
  if (tid < 8)
    a.row_slot[320 + tid * JoinPitch] = 0;
#elif (TS_RANKS == 4 && (TS_CAPACITY == 1 || TS_CAPACITY == 4)) ||             \
    (TS_RANKS == 8 && TS_CAPACITY == 4)
  constexpr int JoinPitch = 1;
#else
  constexpr int JoinPitch = R * kCapacity * TOP >= 128 ? 16 : 1;
#endif
  __shared__ int hist[E], logical[E], start[E];
  for (int expert_index = tid; expert_index < E; expert_index += Workers) {
    hist[expert_index] = 0;
    if constexpr (kExpertBlock != E)
      logical[expert_index] = 0;
  }
  constexpr int Total = R * kCapacity * TOP;
  constexpr int Bound = Total > E ? E + (Total - E) / kTileRows : Total;
  for (int c = tid; c < 1 * Bound; c += Workers)
    a.ordinal[c] = 0;
#if TS_RANKS == 4 && TS_CAPACITY == 8
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv);
#else
  auto *inbox = reinterpret_cast<uint64_t *>(a.recv) +
                int(epoch & 1) * 10 * R * kCapacity;
#endif
  int experts[Passes], ordinals[Passes];
  __syncthreads();
#pragma unroll
#if (TS_RANKS == 4 && TS_CAPACITY == 8) || (TS_RANKS == 8 && TS_CAPACITY >= 2)
  for (int line = 0; line < Lines; ++line) {
    const int token = line * Batch + tid / 2;
    uint64_t msg = 0;
    if (token < Tokens) {
      auto ready = PeerAtomic(inbox[line * Workers + tid]);
#else
  for (int line = 0; line < kIdWaves; ++line) {
    const int id_word = line * Workers + tid;
    const int token = id_word / kIdWidth;
    const int half_idx = id_word / kIdLanes % 2;
    const int id_pitch = id_word % kIdLanes;
    const bool id_count = kSeparate && id_word / (kIdLanes * 2) % 2;
    uint64_t msg = 0;
    if (token < Tokens) {
      auto ready = PeerAtomic(inbox[2 * token + half_idx]);
#endif
      do {
        msg = ready.load(hggc::memory_order_relaxed);
      } while ((msg >> 51) != (epoch & 0x1fffu));
    }
#pragma unroll
#if (TS_RANKS == 4 && TS_CAPACITY == 8) || (TS_RANKS == 8 && TS_CAPACITY >= 2)
    for (int r = 0; r < 5; r++) {
      const int pass = line * 5 + r;
      const unsigned id = unsigned(msg >> (10 * r)) & 1023u;
      int e = -1, n = -1;
      if (token < Tokens && id < R * E) {
        if constexpr (kExpertBlock != E) {
          if (id / E == unsigned(a.rank))
            atomicAdd(logical + id % E, 1);
        }
        if (expert_owner(id) == a.rank) {
#else
    for (int r = 0; r < kCodes; r++) {
      const int pass = line * kCodes + r;
      const int route_slot = id_pitch + r * kIdLanes;
      const unsigned id =
          unsigned(msg >> (10 * (route_slot < 5 ? route_slot : 0))) & 1023u;
      int e = -1, n = -1;
      if (route_slot < 5 && token < Tokens && id < R * E) {
        if constexpr (kExpertBlock != E) {
          if ((!kSeparate || id_count) && id / E == unsigned(a.rank))
            atomicAdd(logical + id % E, 1);
        }
        if (!id_count && expert_owner(id) == a.rank) {
#endif
          e = int(id / (R * kExpertBlock) * kExpertBlock + id % kExpertBlock);
          n = atomicAdd(hist + e, 1);
        }
      }
      experts[pass] = e;
      ordinals[pass] = n;
    }
  }
  __syncthreads();
  if (tid == 0)
#if TS_RANKS == 4 && TS_CAPACITY == 1
    reinterpret_cast<uint64_t *>(a.recv)[-1] = epoch;
  __shared__ int tile_count;
#elif TS_RANKS == 4 && TS_CAPACITY == 4
    packet_header(a, a.rank)[1] = epoch;
  for (int expert_index = tid; expert_index < E; expert_index += Workers) {
    a.counts[expert_index] = hist[expert_index];
    if (a.taken)
      a.taken[expert_index] +=
          kExpertBlock == E ? hist[expert_index] : logical[expert_index];
  }
  __shared__ int tile_count;
#elif (TS_RANKS == 4 && TS_CAPACITY == 2) || (TS_RANKS == 8 && TS_CAPACITY == 1)
  reinterpret_cast<uint64_t *>(a.recv)[-1] = epoch;
__shared__ int tile_count, initial_tiles[20];
static_assert(E <= 128 && kTileRows <= 16 && Bound < 256);
#else
  packet_header(a, a.rank)[1] = epoch;
for (int expert_index = tid; expert_index < E; expert_index += Workers) {
  a.counts[expert_index] = hist[expert_index];
  if (a.taken)
    a.taken[expert_index] +=
        kExpertBlock == E ? hist[expert_index] : logical[expert_index];
}
#endif
  if (tid < 32) {
    int slabs[Group], total = 0;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      slabs[i] = (hist[lane * Group + i] + kTileRows - 1) / kTileRows;
      total += slabs[i];
    }
    int end = total;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, end, i);
      if (lane >= i)
        end += x;
    }
    int tile = end - total;
#pragma unroll
    for (int i = 0; i < Group; ++i) {
      const int e = lane * Group + i;
      start[e] = tile;
      a.offset[e] = tile;
      tile += slabs[i];
    }
#if (TS_RANKS == 4 && TS_CAPACITY == 8) || (TS_RANKS == 8 && TS_CAPACITY >= 2)
    if (lane == 31)
      a.offset[E] = end;
#else
    if (lane == 31) {
      a.offset[E] = end;
      tile_count = end;
    }
#endif
  }
#endif
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < Passes; ++pass) {
#if TS_CAPACITY >= 64
#if TS_RANKS == 4 && TS_CAPACITY == 64
    const int n = ordinals[pass];
    if (n >= 0) {
      const int e = experts[pass], token = base + pass * Batch + lane / 10;
      const int tile = start[e] + n / kTileRows;
      const int row = 16 * tile + n % kTileRows;
#elif TS_RANKS == 8 && TS_CAPACITY == 128
    if (ordinals[pass] >= 0) {
      const int e = experts[pass], token = base + (pass / 5) * Batch + tid / 2;
      const int n = ordinals[pass] + hist[e];
      const int tile = a.offset[e] + n / kTileRows;
      const int row = 32 * tile + n % kTileRows;
#else
    const int n = ordinals[pass];
    if (n >= 0) {
      const int e = experts[pass], token = (pass / 5) * Batch + tid / 2;
      const int tile = start[e] + n / kTileRows;
      const int row = 32 * tile + n % kTileRows;
#endif
      if (n % kTileRows == 0) {
#if TS_RANKS == 8 && TS_CAPACITY == 128
        a.tiles[tile] = e | (min(kTileRows, a.counts[e] - n) << 8);
#else
        a.tiles[tile] = e | (min(kTileRows, hist[e] - n) << 8);
#endif
      }
      a.row_token[row] = token;
      auto *ptr = peer_address(a, token / kCapacity) + 2 * RETURN_JOBS;
      auto *dst = reinterpret_cast<BF *>(ptr) +
#if TS_RANKS == 4 && TS_CAPACITY == 64
                  (token % kCapacity) * (TOP * H) + (lane % 10) * 1024;
#elif TS_RANKS == 8 && TS_CAPACITY == 128
                  (token % kCapacity) * (TOP * H) +
                  ((tid & 1) * 5 + route_slots[pass]) * 1024;
#else
                  (token % kCapacity) * (TOP * H) +
                  ((tid & 1) * 5 + pass % 5) * 1024;
#endif
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
    const int n = ordinals[pass];
    if (n >= 0) {
#if TS_RANKS == 8 && TS_CAPACITY == 8
      const int word_index = pass / kIdSlots * Workers + tid,
                token = word_index / kMessagePitch;
      const int e = experts[pass];
#else
      const int e = experts[pass], token = (pass / 5) * Batch + tid / 2;
#endif
      const int tile = start[e] + n / kTileRows;
      const int row = 16 * tile + n % kTileRows;
      if (n % kTileRows == 0) {
        a.tiles[tile] = e | (min(kTileRows, hist[e] - n) << 8);
      }
#if TS_RANKS == 8 && TS_CAPACITY == 8
      a.row_token[row] = token + int(epoch & 1) * R * kCapacity;
#else
      a.row_token[row] = token;
#endif
      auto *ptr = peer_address(a, token / kCapacity) + 2 * RETURN_JOBS;
#if TS_RANKS == 8 && TS_CAPACITY == 8
      auto *dst = ptr + (token % kCapacity) * (TOP * H / 8) +
                  ((word_index / kMsgLanes % 2) * 5 + positions[pass]) * 128;
#elif TS_RANKS == 8 && TS_CAPACITY == 16
      auto *dst = reinterpret_cast<BF *>(ptr) +
                  (token % kCapacity) * (TOP * H) +
                  ((tid & 1) * 5 + positions[pass]) * 1024;
#else
      auto *dst = reinterpret_cast<BF *>(ptr) +
                  (token % kCapacity) * (TOP * H) +
                  ((tid & 1) * 5 + pass % 5) * 1024;
#endif
#else
    const int n = ordinals[pass];
    if (n >= 0) {
#if (TS_RANKS == 4 && TS_CAPACITY == 8) || (TS_RANKS == 8 && TS_CAPACITY >= 2)
      const int e = experts[pass], token = (pass / 5) * Batch + tid / 2;
#else
      const int item_index = (pass / kCodes) * Workers + tid;
      const int e = experts[pass], token = item_index / kIdWidth;
      const int topk_index = item_index / kIdLanes % 2 * 5 +
                             item_index % kIdLanes + pass % kCodes * kIdLanes;
#endif
      const int tile = start[e] + n / kTileRows;
      const int row = 16 * tile + n % kTileRows;
      if (n % kTileRows == 0) {
#if TS_RANKS == 4 && TS_CAPACITY == 8
        a.tiles[tile] = e | (min(kTileRows, hist[e] - n) << 8);
      }
      a.row_token[row] = token;
#elif (TS_RANKS == 4 && TS_CAPACITY == 2) || (TS_RANKS == 8 && TS_CAPACITY == 1)
        const int descriptor = e | (min(kTileRows, hist[e] - n) << 8);
        a.tiles[tile] = descriptor;
        if (tile < 20)
          initial_tiles[tile] = descriptor;
      }
      a.row_token[row] = token + int(epoch & 1) * R * kCapacity;
#else
      a.tiles[tile] = e | (min(kTileRows, hist[e] - n) << 8);
    }
    a.row_token[row] = token + int(epoch & 1) * R * kCapacity;
#endif
      auto *ptr = peer_address(a, token / kCapacity) + 2 * RETURN_JOBS;
#if TS_RANKS == 4 && TS_CAPACITY == 4
      auto *dst = ptr + (token % kCapacity) * (TOP * H / 8) + topk_index * 128;
#elif TS_RANKS == 4 && TS_CAPACITY == 8
      auto *dst = reinterpret_cast<BF *>(ptr) +
                  (token % kCapacity) * (TOP * H) +
                  ((tid & 1) * 5 + pass % 5) * 1024;
#elif TS_RANKS == 8 && TS_CAPACITY >= 2
    auto *dst = reinterpret_cast<U32 *>(ptr) + (token % kCapacity) * (TOP * H) +
                ((tid & 1) * 5 + pass % 5) * 1024;
#else
      auto *dst = reinterpret_cast<U32 *>(ptr) +
                  (token % kCapacity) * (TOP * H) + topk_index * 1024;
#endif
#endif
      reinterpret_cast<uint64_t *>(a.source_slot)[row] =
          reinterpret_cast<uint64_t>(dst);
    }
  }
#if TS_CAPACITY >= 64
#if TS_RANKS == 8 && TS_CAPACITY == 64
  for (int v = tid; v < Tokens; v += Workers) {
    auto token_ready = PeerAtomic(inbox[2 * R * kCapacity + v]);
    while (token_ready.load(hggc::memory_order_relaxed) != epoch) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
#elif TS_RANKS == 8 && TS_CAPACITY == 128
  for (int v = tid; v < Tokens; v += Workers) {
    auto token_ready = PeerAtomic(inbox[2 * R * kCapacity + base + v]);
    while (token_ready.load(hggc::memory_order_relaxed) != epoch) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
#endif
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
#if TS_RANKS == 8 && TS_CAPACITY == 8
  wait_for_payloads(a, epoch);
#elif (TS_RANKS == 4) || (TS_RANKS == 8 && TS_CAPACITY == 32)
#pragma unroll
  for (int line = 0; line < Lines; line++) {
    const int idx = line * Workers + tid;
    if (idx < 2 * Tokens) {
      auto cell = PeerAtomic(inbox[idx]);
      const uint64_t finaltag = ((epoch & 0x1fff) << 1) | 1;
      while ((cell.load(hggc::memory_order_relaxed) >> 50) != finaltag) {
      }
    }
  }
  hggc::atomic_thread_fence(hggc::memory_order_acquire,
                            hggc::thread_scope_system);
#endif
#else
#if TS_RANKS == 4 && TS_CAPACITY == 1
  __syncthreads();
  if (tid < 16)
    hggc::atomic_ref<int, hggc::thread_scope_device>(a.row_slot[320 + tid])
        .store(((tile_count << 1) | int(epoch & 1u)),
               hggc::memory_order_release);
  for (int expert_index = tid; expert_index < E; expert_index += Workers) {
    a.counts[expert_index] = hist[expert_index];
    if (a.taken)
      a.taken[expert_index] +=
          kExpertBlock == E ? hist[expert_index] : logical[expert_index];
  }
  for (int idx = tid; idx < 8 * Tokens; idx += Workers) {
    auto cell = PeerAtomic(inbox[2 * Tokens + idx]);
    while (cell.load(hggc::memory_order_relaxed) != epoch) {
#elif TS_RANKS == 4 && TS_CAPACITY == 4
  __syncthreads();
  if (tid < 16)
    hggc::atomic_ref<int, hggc::thread_scope_device>(a.row_slot[320 + tid])
        .store(((tile_count << 1) | int(epoch & 1u)),
               hggc::memory_order_release);
  for (int idx = tid; idx < 8 * Tokens; idx += Workers) {
    auto cell = PeerAtomic(inbox[2 * Tokens + idx]);
    while (cell.load(hggc::memory_order_relaxed) != epoch) {
#elif TS_RANKS == 4 && TS_CAPACITY == 8
#pragma unroll
for (int line = 0; line < Lines; line++) {
  const int idx = line * Workers + tid;
  if (idx < 2 * Tokens) {
    auto cell = PeerAtomic(inbox[idx]);
    const uint64_t finaltag = ((epoch & 0x1fff) << 1) | 1;
    while ((cell.load(hggc::memory_order_relaxed) >> 50) != finaltag) {
    }
#elif (TS_RANKS == 4 && TS_CAPACITY == 2) || (TS_RANKS == 8 && TS_CAPACITY == 1)
  __syncthreads();
  if (tid < 20 && tid * 16 < int(gridDim.x)) {
    int h = tid < tile_count ? initial_tiles[tid] : 0;
    int ticket = (h << 9) | (tile_count << 1) | int(epoch & 1);
    hggc::atomic_ref<int, hggc::thread_scope_device>(a.row_slot[320 + tid])
        .store(ticket, hggc::memory_order_release);
  }
  for (int expert_index = tid; expert_index < E; expert_index += Workers) {
    a.counts[expert_index] = hist[expert_index];
    if (a.taken)
      a.taken[expert_index] +=
          kExpertBlock == E ? hist[expert_index] : logical[expert_index];
  }
  for (int idx = tid; idx < 8 * Tokens; idx += Workers) {
    auto cell = PeerAtomic(inbox[2 * Tokens + idx]);
    while (cell.load(hggc::memory_order_relaxed) != epoch) {
#else
  __syncthreads();
  if (tid < 32)
    hggc::atomic_ref<int, hggc::thread_scope_device>(a.row_slot[320 + tid])
        .store(int(epoch & 1u), hggc::memory_order_release);
  for (int idx = tid; idx < 8 * Tokens; idx += Workers) {
    auto cell = PeerAtomic(inbox[2 * Tokens + idx]);
    while (cell.load(hggc::memory_order_relaxed) != epoch) {
#endif
    }
  }
  hggc::atomic_thread_fence(hggc::memory_order_acquire,
                            hggc::thread_scope_system);
  __syncthreads();
#if TS_RANKS == 4 && TS_CAPACITY == 8
  if (tid < kColumnGroups)
    hggc::atomic_ref<int, hggc::thread_scope_device>(a.row_slot[448 + tid])
        .store(1, hggc::memory_order_release);
  __syncthreads();
#elif (TS_RANKS == 4 && TS_CAPACITY >= 2 && TS_CAPACITY <= 4) ||               \
    (TS_RANKS == 8 && TS_CAPACITY >= 2)
  if (tid < kColumnGroups)
    hggc::atomic_ref<int, hggc::thread_scope_device>(a.row_slot[448 + tid])
        .store(int(epoch & 1u), hggc::memory_order_release);
  __syncthreads();
#endif
  if (!tid)
#if (TS_RANKS == 4 && TS_CAPACITY <= 2) || (TS_RANKS == 8 && TS_CAPACITY == 1)
    reinterpret_cast<uint64_t *>(a.recv)[-2] = epoch;
#else
    packet_header(a, a.rank)[0] = epoch;
#endif
#endif
}
#if TS_RANKS == 4 && TS_CAPACITY >= 64
__global__ void route_tokens(Args a) {
  build_route(a, packet_header(a, a.rank)[0] + 1);
}
#endif
