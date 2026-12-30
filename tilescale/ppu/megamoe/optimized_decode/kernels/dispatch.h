#pragma once

// Publish expert IDs separately from the quantized activations. Only the
// selected peers need the data payload.

__device__ __forceinline__ void store_packet(uint4 *dst, uint4 v) {
  asm volatile("st.global.cg.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
#if TS_CAPACITY >= 64
__global__ void dispatch_tokens(Args a) {
#if TS_RANKS == 4 && TS_CAPACITY == 64
  constexpr int Fan = 4, Ports = Fan < 4 ? Fan : 4;
#elif TS_RANKS == 4 && TS_CAPACITY == 128
  constexpr int Fan = 2, Ports = Fan < 4 ? Fan : 4;
#else
  constexpr int Fan = 8, Ports = Fan < 4 ? Fan : 4;
#endif
  constexpr bool Masked = true;
  constexpr int Values = 8, Lanes = 32 / Values;
  static_assert(R % Fan == 0 && PACKED == 512 && META == 544);
#if TS_RANKS == 8 && TS_CAPACITY == 64
  const int tid = threadIdx.x;
  constexpr int NG = 1, Step = 16, Begin = 5;
  static_assert(R == 8 && kCapacity % Step == 0 && TOP * Step <= 512 &&
                2 * R * Step <= 512);
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1] + 1;
  const int b = blockIdx.x;
  if (b < NG) {
    build_route(a, epoch);
    return;
  }
  if (b < NG + kCapacity / Step) {
    const int base = (b - NG) * Step;
    __shared__ U32 ids_ptr[Step * TOP];
    if (tid < Step * TOP) {
      const uint64_t id = base * TOP + tid < a.tokens * TOP
                              ? uint64_t(a.ids[base * TOP + tid])
                              : ~uint64_t(0);
      ids_ptr[tid] = id < R * E ? U32(id) : 1023u;
    }
    __syncthreads();
    if (tid < 2 * R * Step) {
      const int to = (a.rank + tid / (2 * Step)) % R;
      const int half = tid % (2 * Step);
      uint64_t v = epoch << 51;
#pragma unroll
      for (int i = 0; i < 5; i++)
        v |= uint64_t(ids_ptr[5 * half + i]) << (10 * i);
      auto *ptr = packet_header(a, to) + 2 + kInboxOffset;
      PeerAtomic(ptr[2 * (a.rank * kCapacity + base) + half])
          .store(v, hggc::memory_order_relaxed);
    }
    return;
  }
  if (b < Begin) {
    const int n = (b - NG - kCapacity / Step) * 512 + tid;
    if (n < R * kCapacity) {
      auto *ptr = reinterpret_cast<uint64_t *>(a.recv) + kInboxOffset +
                  2 * R * kCapacity;
      auto ready = PeerAtomic(ptr[n]);
      while (ready.load(hggc::memory_order_relaxed) != epoch) {
      }
      hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                hggc::thread_scope_system);
    }
    return;
  }
  __shared__ uint4 packet[META / 4];
  __shared__ U32 owners;
  for (int token = b - Begin; token < kCapacity;
       token += int(gridDim.x) - Begin) {
    const int group = tid / Lanes, in_group = tid % Lanes;
    const int index = a.rank * kCapacity + token;
    if (tid < 32) {
      const uint64_t raw = token < a.tokens && tid < TOP
                               ? uint64_t(a.ids[token * TOP + tid])
                               : ~uint64_t(0);
      U32 bits = raw < R * E ? 1u << expert_owner(U32(raw)) : 0u;
#pragma unroll
      for (int d = 8; d; d /= 2)
        bits |= __shfl_xor_sync(0xffffffffu, bits, d);
      if (!tid)
        owners = bits;
    }
    if (token < a.tokens) {
      const BF *input = a.x + token * H + group * 32 + in_group * Values;
      U32 words[Values / 2];
      __builtin_memcpy(words, input, sizeof(words));
      U32 largest = 0;
#elif TS_RANKS == 8 && TS_CAPACITY == 128
  const int tid = threadIdx.x;
  constexpr int NG = 4, Step = 16, Begin = 12;
  static_assert(R == 8 && kCapacity % Step == 0 && TOP * Step <= 512 &&
                2 * R * Step <= 512);
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1] + 1;
  const int b = blockIdx.x;
  if (b < NG) {
    build_route(a, epoch);
    return;
  }
  if (b < NG + kCapacity / Step) {
    const int base = (b - NG) * Step;
    __shared__ U32 ids_ptr[Step * TOP];
    if (tid < Step * TOP) {
      const uint64_t id = base * TOP + tid < a.tokens * TOP
                              ? uint64_t(a.ids[base * TOP + tid])
                              : ~uint64_t(0);
      ids_ptr[tid] = id < R * E ? U32(id) : 1023u;
    }
    __syncthreads();
    if (tid < 2 * R * Step) {
      const int to = (a.rank + tid / (2 * Step)) % R;
      const int half = tid % (2 * Step);
      static_assert(kExpertBlock == E && E == 64 && R == 8);
      U32 ids = 0, hits = 0;
#pragma unroll
      for (int i = 0; i < 5; i++) {
        const U32 id = ids_ptr[5 * half + i];
        ids |= (id & 63u) << (6 * i);
        hits |= U32(id / 64 == unsigned(to)) << i;
      }
      const uint64_t v = (epoch << 35) | (uint64_t(hits) << 30) | ids;
      auto *ptr = packet_header(a, to) + 2 + kInboxOffset;
      PeerAtomic(ptr[2 * (a.rank * kCapacity + base) + half])
          .store(v, hggc::memory_order_relaxed);
    }
    return;
  }
  if (b < Begin) {
    const int n = (b - NG - kCapacity / Step) * 512 + tid;
    if (n < R * kCapacity) {
      auto *ptr = reinterpret_cast<uint64_t *>(a.recv) + kInboxOffset +
                  2 * R * kCapacity;
      auto ready = PeerAtomic(ptr[n]);
      while (ready.load(hggc::memory_order_relaxed) != epoch) {
      }
      hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                hggc::thread_scope_system);
    }
    return;
  }
  __shared__ uint4 packet[META / 4];
  __shared__ U32 owners;
  for (int token = b - Begin; token < kCapacity;
       token += int(gridDim.x) - Begin) {
    const int group = tid / Lanes, in_group = tid % Lanes;
    const int index = a.rank * kCapacity + token;
    if (tid < 32) {
      const uint64_t raw = token < a.tokens && tid < TOP
                               ? uint64_t(a.ids[token * TOP + tid])
                               : ~uint64_t(0);
      U32 bits = raw < R * E ? 1u << expert_owner(U32(raw)) : 0u;
#pragma unroll
      for (int d = 8; d; d /= 2)
        bits |= __shfl_xor_sync(0xffffffffu, bits, d);
      if (!tid)
        owners = bits;
    }
    if (token < a.tokens) {
      const BF *input = a.x + token * H + group * 32 + in_group * Values;
      U32 words[Values / 2];
      __builtin_memcpy(words, input, sizeof(words));
      U32 largest = 0;
#else
  const int tid = threadIdx.x, token = blockIdx.x;
  const int group = tid / Lanes, in_group = tid % Lanes;
  const int first = a.rank + token + int(blockIdx.y) * Fan;
  const int index = a.rank * kCapacity + token;
  auto *header = reinterpret_cast<uint64_t *>(a.recv) - 2;
  const uint64_t epoch = header[0] + 1;
  __shared__ uint4 packet[META / 4];
  __shared__ uint64_t halves[2];
  __shared__ U32 owners;
  if (tid < 32) {
    const uint64_t raw = token < a.tokens && tid < TOP
                             ? uint64_t(a.ids[token * TOP + tid])
                             : ~uint64_t(0);
    const U32 id = raw < R * E ? U32(raw) : 1023u;
    if constexpr (Masked) {
      U32 mask = id < R * E ? 1u << expert_owner(id) : 0u;
#pragma unroll
      for (int d = 8; d; d /= 2)
        mask |= __shfl_xor_sync(0xffffffffu, mask, d);
      if (tid == 0)
        owners = mask;
    }
    uint64_t msg = epoch << 50;
#endif
#pragma unroll
#if TS_RANKS == 4
      for (int j = 0; j < 5; ++j) {
        const U32 x = __shfl_sync(0xffffffffu, id, 5 * (tid & 1) + j);
        msg |= uint64_t(x) << (10 * j);
      }
      if (tid < 2)
        halves[tid] = msg;
    }
    if (token < a.tokens) {
      const BF *input = a.x + token * H + group * 32 + in_group * Values;
      U32 words[Values / 2];
      __builtin_memcpy(words, input, sizeof(words));
      U32 largest = 0;
#pragma unroll
      for (int i = 0; i < Values / 2; ++i) {
        largest = max(largest, words[i] & 0x7fffu);
        largest = max(largest, words[i] >> 16 & 0x7fffu);
      }
#pragma unroll
      for (int delta = Lanes / 2; delta; delta /= 2)
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, delta));
      const unsigned source_exponent = largest >> 7;
      unsigned exponent;
      if constexpr (Values == 8) {
        if (source_exponent >= 4 && source_exponent < 255)
          exponent = source_exponent - 2 + ((largest & 127u) >= 65u);
        else {
#else
      for (int i = 0; i < Values / 2; ++i) {
        largest = max(largest, words[i] & 0x7fffu);
        largest = max(largest, words[i] >> 16 & 0x7fffu);
      }
#pragma unroll
      for (int delta = Lanes / 2; delta; delta /= 2)
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, delta));
      const unsigned source_exponent = largest >> 7;
      unsigned exponent;
      if constexpr (Values == 8) {
        if (source_exponent >= 4 && source_exponent < 255)
          exponent = source_exponent - 2 + ((largest & 127u) >= 65u);
        else {
          const BF scale_bf =
              __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(largest << 16)),
                     TS_PPU_FLOAT2BF16(1.f / 6.f));
          exponent = (TS_PPU_BF16_AS_USHORT(scale_bf) + 127u) >> 7;
        }
      } else {
#endif
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
#if TS_RANKS == 8 && TS_CAPACITY == 8
constexpr int kIdBlocks = 1, kFirstPayloadBlock = 1 + kIdBlocks + 0;
#elif TS_RANKS == 8 && TS_CAPACITY == 16
constexpr int kIdBlocks = 1, kFirstPayloadBlock = 1 + kIdBlocks + 1;
#endif
__global__ void dispatch_tokens(Args a) {
#if TS_RANKS == 4
  constexpr int Fan = 4, Ports = Fan < 4 ? Fan : 4;
#else
  constexpr int Fan = 8, Ports = Fan < 4 ? Fan : 4;
#endif
  constexpr bool Masked = true;
  constexpr int Values = 8, Lanes = 32 / Values;
  static_assert(R % Fan == 0 && PACKED == 512 && META == 544);
  const int tid = threadIdx.x;
#if TS_RANKS == 8 && TS_CAPACITY <= 16
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1] + 1;
  const int block_index = int(blockIdx.x);
  if (!block_index) {
#else
  const uint64_t epoch = packet_header(a, a.rank)[0] + 1;
  if (!blockIdx.x) {
#endif
    build_route(a, epoch);
    return;
  }
#if TS_RANKS == 8 && TS_CAPACITY == 8
  if (block_index <= kIdBlocks) {
    constexpr int Width = 2 * kCapacity, Peers = R / kIdBlocks;
    static_assert(TOP == 10 && R == 8 && E == 64 && R % kIdBlocks == 0);
    static_assert(Width * Peers <= 512 && kCapacity * TOP <= 512);
    static_assert(kIdBlocks == 1 && kCapacity == 8);
    if (tid < 256) {
      const int lane = tid & 31, token = tid / 32;
      const uint64_t v = lane < TOP && token < a.tokens
                             ? uint64_t(a.ids[token * TOP + lane])
                             : ~uint64_t(0);
      const unsigned id = v < 512u ? unsigned(v) : 1023u;
      uint64_t msg = epoch << 51;
#pragma unroll
      for (int j = 0; j < 5; j++)
        msg |= uint64_t(__shfl_sync(0xffffffffu, id, 5 * (lane & 1) + j))
               << (10 * j);
      if (lane < 2 * R) {
        const int to = (a.rank + lane / 2) % R;
        auto *id_destination = packet_header(a, to) + 2 + kInboxOffset +
                               int(epoch & 1) * 3 * R * kCapacity;
        PeerAtomic(
            id_destination[2 * (a.rank * kCapacity + token) + (lane & 1)])
            .store(msg, hggc::memory_order_relaxed);
      }
    }
    return;
  }
  if (block_index < kFirstPayloadBlock) {
    wait_for_payloads(a, epoch);
    return;
  }
  static_assert(Fan == R && Values == 8 && H == 512 * Values);
  const int token = block_index - kFirstPayloadBlock;
  const int index = a.rank * kCapacity + token;
  const int group = tid / Lanes, in_group = tid % Lanes;
  __shared__ uint4 packet[META / 4];
  __shared__ U32 owners;
  if (tid < 32) {
    const uint64_t raw = token < a.tokens && tid < TOP
                             ? uint64_t(a.ids[token * TOP + tid])
                             : ~uint64_t(0);
    const U32 id = raw < R * E ? U32(raw) : 1023u;
    if constexpr (Masked) {
      U32 mask = id < R * E ? 1u << expert_owner(id) : 0u;
#elif TS_RANKS == 8 && TS_CAPACITY == 16
  if (block_index <= kIdBlocks) {
    constexpr int Width = 2 * kCapacity, Peers = R / kIdBlocks;
    static_assert(TOP == 10 && R == 8 && E == 64 && R % kIdBlocks == 0);
    static_assert(Width * Peers <= 512 && kCapacity * TOP <= 512);
    __shared__ U32 id_ptr[kCapacity * TOP];
    if (tid < kCapacity * TOP) {
      const uint64_t raw =
          tid < a.tokens * TOP ? uint64_t(a.ids[tid]) : ~uint64_t(0);
      id_ptr[tid] = raw < R * E ? U32(raw) : 1023u;
    }
    __syncthreads();
    if (tid < Width * Peers) {
      const int to = (a.rank + (block_index - 1) * Peers + tid / Width) % R;
      const int half_idx = tid % Width;
      uint64_t msg = epoch << 40;
#pragma unroll
      for (int j = 0; j < 5; j++) {
        const U32 id = id_ptr[5 * half_idx + j];
        const bool hit = id < R * E && expert_owner(id) == to;
        const bool count = id / E == unsigned(to);
        const U32 e =
            id / (R * kExpertBlock) * kExpertBlock + id % kExpertBlock;
        msg |= uint64_t(hit ? e : id % E) << (6 * j);
        msg |= uint64_t(hit) << (30 + j);
        msg |= uint64_t(count) << (35 + j);
      }
      auto *remote_inbox = packet_header(a, to) + 2 + kInboxOffset;
      PeerAtomic(remote_inbox[a.rank * Width + half_idx])
          .store(msg, hggc::memory_order_relaxed);
    }
    return;
  }
  if (block_index < kFirstPayloadBlock) {
    wait_for_payloads(a, epoch);
    return;
  }
  static_assert(Fan == R && Values == 8 && H == 512 * Values);
  const int token = block_index - kFirstPayloadBlock;
  const int index = a.rank * kCapacity + token;
  const int group = tid / Lanes, in_group = tid % Lanes;
  __shared__ uint4 packet[META / 4];
  __shared__ U32 owners;
  if (tid < 32) {
    const uint64_t raw = token < a.tokens && tid < TOP
                             ? uint64_t(a.ids[token * TOP + tid])
                             : ~uint64_t(0);
    const U32 id = raw < R * E ? U32(raw) : 1023u;
    if constexpr (Masked) {
      U32 mask = id < R * E ? 1u << expert_owner(id) : 0u;
#else
static_assert(Fan == R);
for (int token = blockIdx.x - 1; token < kCapacity;
     token += int(gridDim.x) - 1) {
  const int group = tid / Lanes, in_group = tid % Lanes;
  const int first = a.rank + token + int(blockIdx.y) * Fan;
  const int index = a.rank * kCapacity + token;
  auto *header = reinterpret_cast<uint64_t *>(a.recv) - 2;
  __shared__ uint4 packet[META / 4];
  __shared__ uint64_t halves[2];
  __shared__ U32 owners;
  if (tid < 32) {
    const uint64_t raw = token < a.tokens && tid < TOP
                             ? uint64_t(a.ids[token * TOP + tid])
                             : ~uint64_t(0);
    const U32 id = raw < R * E ? U32(raw) : 1023u;
    if constexpr (Masked) {
      U32 mask = id < R * E ? 1u << expert_owner(id) : 0u;
#pragma unroll
      for (int d = 8; d; d /= 2)
        mask |= __shfl_xor_sync(0xffffffffu, mask, d);
      if (tid == 0)
        owners = mask;
    }
    uint64_t msg = epoch << 51;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const U32 x = __shfl_sync(0xffffffffu, id, 5 * (tid & 1) + j);
      msg |= uint64_t(x) << (10 * j);
    }
    if (tid < 2)
      halves[tid] = msg | (uint64_t(1) << 50);
    if (tid < 2 * R) {
      const int to = (a.rank + tid / 2) % R;
      auto *inbox = packet_header(a, to) + 2;
      PeerAtomic(inbox[2 * index + tid % 2])
          .store(msg, hggc::memory_order_relaxed);
    }
  }
  if (token < a.tokens) {
    const BF *input = a.x + token * H + group * 32 + in_group * Values;
    U32 words[Values / 2];
    __builtin_memcpy(words, input, sizeof(words));
    U32 largest = 0;
#endif
#pragma unroll
#if TS_RANKS == 8 && TS_CAPACITY <= 16
      for (int d = 8; d; d /= 2)
        mask |= __shfl_xor_sync(0xffffffffu, mask, d);
      if (tid == 0)
        owners = mask;
    }
  }
  if (token < a.tokens) {
    const BF *input = a.x + token * H + group * 32 + in_group * Values;
    U32 words[Values / 2];
    __builtin_memcpy(words, input, sizeof(words));
    U32 largest = 0;
#pragma unroll
    for (int i = 0; i < Values / 2; ++i) {
      largest = max(largest, words[i] & 0x7fffu);
      largest = max(largest, words[i] >> 16 & 0x7fffu);
    }
#pragma unroll
    for (int delta = Lanes / 2; delta; delta /= 2)
      largest = max(largest, __shfl_xor_sync(0xffffffff, largest, delta));
    const unsigned source_exponent = largest >> 7;
    unsigned exponent;
    if constexpr (Values == 8) {
      if (source_exponent >= 4 && source_exponent < 255)
        exponent = source_exponent - 2 + ((largest & 127u) >= 65u);
      else {
#else
      for (int i = 0; i < Values / 2; ++i) {
        largest = max(largest, words[i] & 0x7fffu);
        largest = max(largest, words[i] >> 16 & 0x7fffu);
      }
#pragma unroll
      for (int delta = Lanes / 2; delta; delta /= 2)
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, delta));
      const unsigned source_exponent = largest >> 7;
      unsigned exponent;
      if constexpr (Values == 8) {
        if (source_exponent >= 4 && source_exponent < 255)
          exponent = source_exponent - 2 + ((largest & 127u) >= 65u);
        else {
          const BF scale_bf =
              __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(largest << 16)),
                     TS_PPU_FLOAT2BF16(1.f / 6.f));
          exponent = (TS_PPU_BF16_AS_USHORT(scale_bf) + 127u) >> 7;
        }
      } else {
#endif
#else
__device__ __forceinline__ void send_fragment(const Args &a, uint4 *packet,
                                              int item, uint64_t epoch) {
  constexpr int Values = 8, Lanes = 4, Fan = R;
#if TS_RANKS == 4 && TS_CAPACITY >= 4
  constexpr bool Masked = true;
  const int tid = threadIdx.x, token = item / 8, part = item % 8;
#elif TS_RANKS == 8 && TS_CAPACITY >= 2
  constexpr bool Masked = false;
  const int tid = threadIdx.x, token = item % kCapacity,
            part = item / kCapacity;
#else
  constexpr bool Masked = false;
  const int tid = threadIdx.x, token = item / 8, part = item % 8;
#endif
  const int group = part * 16 + tid / Lanes, in_group = tid % Lanes;
  const int first = a.rank + token + int(blockIdx.y) * Fan;
  const int index = a.rank * kCapacity + token;
  auto *header = reinterpret_cast<uint64_t *>(a.recv) - 2;
  auto *halves = reinterpret_cast<uint64_t *>(packet + 17);
  U32 &owners = *reinterpret_cast<U32 *>(packet + 18);
#if TS_RANKS == 4 && TS_CAPACITY == 8
  if (tid < 32) {
#else
  if (tid < 32 && Masked) {
#endif
    const uint64_t raw = token < a.tokens && tid < TOP
                             ? uint64_t(a.ids[token * TOP + tid])
                             : ~uint64_t(0);
    const U32 id = raw < R * E ? U32(raw) : 1023u;
    if constexpr (Masked) {
      U32 mask = id < R * E ? 1u << expert_owner(id) : 0u;
#pragma unroll
      for (int d = 8; d; d /= 2)
        mask |= __shfl_xor_sync(0xffffffffu, mask, d);
      if (tid == 0)
        owners = mask;
    }
#if TS_RANKS == 4 && TS_CAPACITY == 8
    uint64_t msg = epoch << 51;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const U32 x = __shfl_sync(0xffffffffu, id, 5 * (tid & 1) + j);
      msg |= uint64_t(x) << (10 * j);
    }
    if (tid < 2)
      halves[tid] = msg | (uint64_t(1) << 50);
    if (!part && tid < 2 * R) {
      const int to = (a.rank + tid / 2) % R;
      auto *inbox = packet_header(a, to) + 2;
      PeerAtomic(inbox[2 * index + tid % 2])
          .store(msg, hggc::memory_order_relaxed);
    }
#endif
  }
  if (token < a.tokens) {
    const BF *input = a.x + token * H + group * 32 + in_group * Values;
    U32 words[Values / 2];
    __builtin_memcpy(words, input, sizeof(words));
    U32 largest = 0;
#pragma unroll
    for (int i = 0; i < Values / 2; ++i) {
      largest = max(largest, words[i] & 0x7fffu);
      largest = max(largest, words[i] >> 16 & 0x7fffu);
    }
#pragma unroll
    for (int delta = Lanes / 2; delta; delta /= 2)
      largest = max(largest, __shfl_xor_sync(0xffffffff, largest, delta));
    const unsigned source_exponent = largest >> 7;
    unsigned exponent;
    if constexpr (Values == 8) {
      if (source_exponent >= 4 && source_exponent < 255)
        exponent = source_exponent - 2 + ((largest & 127u) >= 65u);
      else {
#endif
          const BF scale_bf =
              __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(largest << 16)),
                     TS_PPU_FLOAT2BF16(1.f / 6.f));
          exponent = (TS_PPU_BF16_AS_USHORT(scale_bf) + 127u) >> 7;
        }
#if TS_RANKS == 4 && TS_CAPACITY == 8
      } else {
        const BF scale_bf =
            __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(largest << 16)),
                   TS_PPU_FLOAT2BF16(1.f / 6.f));
        exponent = (TS_PPU_BF16_AS_USHORT(scale_bf) + 127u) >> 7;
      }
      const float scale = __uint_as_float((254u - exponent) << 23);
      uint8_t bytes[Values / 2];
#pragma unroll
      for (int i = 0; i < Values / 2; ++i) {
        const float lo = __uint_as_float(words[i] << 16) * scale;
        const float hi = __uint_as_float(words[i] & 0xffff0000u) * scale;
        bytes[i] = fp4pair(hi, lo);
      }
      __builtin_memcpy(reinterpret_cast<U32 *>(packet) + tid, bytes,
                       sizeof(bytes));
      if (!in_group)
        reinterpret_cast<uint8_t *>(packet + 16)[group % 16] = exponent;
    }
    __syncthreads();
    if (token < a.tokens) {
      const int vec = tid % 16;
#pragma unroll
      for (int k = 0; k < R; k += 4) {
        const int to = (a.rank + token + k + tid / 16) % R;
        if (!Masked || (owners & (1u << to))) {
          auto *recv = reinterpret_cast<U32 *>(packet_header(a, to) + 2);
          auto *dst =
              reinterpret_cast<uint4 *>(recv + kPayloadOffset + index * META);
          store_packet(dst + 16 * part + vec, packet[vec]);
          if (!vec)
            store_packet(dst + 128 + part, packet[16]);
        }
      }
    }
    __syncthreads();
    if (tid < 32) {
      int last = 0;
      if (!tid) {
        auto counter = hggc::atomic_ref<int, hggc::thread_scope_device>(
            a.row_slot[16 + token]);
        last = counter.fetch_add(1, hggc::memory_order_acq_rel) == 7;
        if (last)
          counter.store(0, hggc::memory_order_relaxed);
      }
      last = __shfl_sync(0xffffffffu, last, 0);
      __syncwarp();
      if (last && tid < 2 * R) {
        auto *inbox = packet_header(a, (a.rank + tid / 2) % R) + 2;
        PeerAtomic(inbox[2 * index + (tid & 1)])
            .store(halves[tid & 1], hggc::memory_order_release);
      }
    }
#elif TS_RANKS == 8 && TS_CAPACITY == 8
    } else {
      const BF scale_bf =
          __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(largest << 16)),
                 TS_PPU_FLOAT2BF16(1.f / 6.f));
      exponent = (TS_PPU_BF16_AS_USHORT(scale_bf) + 127u) >> 7;
    }
    const float scale = __uint_as_float((254u - exponent) << 23);
    uint8_t bytes[Values / 2];
#pragma unroll
    for (int i = 0; i < Values / 2; ++i) {
      const float lo = __uint_as_float(words[i] << 16) * scale;
      const float hi = __uint_as_float(words[i] & 0xffff0000u) * scale;
      bytes[i] = fp4pair(hi, lo);
    }
    __builtin_memcpy(reinterpret_cast<U32 *>(packet) + tid, bytes,
                     sizeof(bytes));
    if (!in_group)
      reinterpret_cast<uint8_t *>(packet + PACKED / 4)[group] = exponent;
  }
  __syncthreads();
  constexpr int L = 32;
  const int port = tid / L, vec = tid % L;
  if (token < a.tokens && port < Fan) {
    const int to = (a.rank + port) % R;
    if (!Masked || (owners & (1u << to))) {
      auto *recv = reinterpret_cast<U32 *>(packet_header(a, to) + 2);
      auto *dst = reinterpret_cast<uint4 *>(
          recv + kPayloadOffset +
          (int(epoch & 1) * R * kCapacity + index) * META);
#pragma unroll
      for (int u = 0; u < 128 / L; u++) {
        const int v = vec + u * L;
        store_packet(dst + v, packet[v]);
      }
      if (vec < 8)
        store_packet(dst + 128 + vec, packet[128 + vec]);
    }
  }
  __syncthreads();
  if (tid < R) {
    auto *remote_inbox = packet_header(a, (a.rank + tid) % R) + 2 +
                         kInboxOffset + int(epoch & 1) * 3 * R * kCapacity;
    PeerAtomic(remote_inbox[2 * R * kCapacity + index])
        .store(epoch, hggc::memory_order_release);
  }
#elif TS_RANKS == 8 && TS_CAPACITY == 16
    } else {
      const BF scale_bf =
          __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(largest << 16)),
                 TS_PPU_FLOAT2BF16(1.f / 6.f));
      exponent = (TS_PPU_BF16_AS_USHORT(scale_bf) + 127u) >> 7;
    }
    const float scale = __uint_as_float((254u - exponent) << 23);
    uint8_t bytes[Values / 2];
#pragma unroll
    for (int i = 0; i < Values / 2; ++i) {
      const float lo = __uint_as_float(words[i] << 16) * scale;
      const float hi = __uint_as_float(words[i] & 0xffff0000u) * scale;
      bytes[i] = fp4pair(hi, lo);
    }
    __builtin_memcpy(reinterpret_cast<U32 *>(packet) + tid, bytes,
                     sizeof(bytes));
    if (!in_group)
      reinterpret_cast<uint8_t *>(packet + PACKED / 4)[group] = exponent;
  }
  __syncthreads();
  constexpr int L = 64;
  const int port = tid / L, vec = tid % L;
  if (token < a.tokens && port < Fan) {
    const int to = (a.rank + port) % R;
    if (!Masked || (owners & (1u << to))) {
      auto *recv = reinterpret_cast<U32 *>(packet_header(a, to) + 2);
      auto *dst =
          reinterpret_cast<uint4 *>(recv + kPayloadOffset + index * META);
#pragma unroll
      for (int u = 0; u < 128 / L; u++) {
        const int v = vec + u * L;
        store_packet(dst + v, packet[v]);
      }
      if (vec < 8)
        store_packet(dst + 128 + vec, packet[128 + vec]);
    }
  }
  __syncthreads();
  if (tid < R) {
    auto *remote_inbox =
        packet_header(a, (a.rank + tid) % R) + 2 + kInboxOffset;
    PeerAtomic(remote_inbox[2 * R * kCapacity + index])
        .store(epoch, hggc::memory_order_release);
  }
#elif TS_RANKS == 8 && TS_CAPACITY == 64
const float scale = __uint_as_float((254u - exponent) << 23);
uint8_t bytes[Values / 2];
#pragma unroll
for (int i = 0; i < Values / 2; ++i) {
  const float lo = __uint_as_float(words[i] << 16) * scale;
  const float hi = __uint_as_float(words[i] & 0xffff0000u) * scale;
  bytes[i] = fp4pair(hi, lo);
}
__builtin_memcpy(reinterpret_cast<U32 *>(packet) + tid, bytes, sizeof(bytes));
if (!in_group)
  reinterpret_cast<uint8_t *>(packet + PACKED / 4)[group] = exponent;
}
__syncthreads();
constexpr int L = 32;
const int port = tid / L, vec = tid % L;
const int to = (a.rank + token + port) % R;
if (port < R && token < a.tokens && (owners & (1u << to))) {
  auto *recv = reinterpret_cast<U32 *>(packet_header(a, to) + 2);
  auto *dst = reinterpret_cast<uint4 *>(recv + kPayloadOffset + index * META);
#pragma unroll
  for (int u = 0; u < 128 / L; u++) {
    const int v = vec + u * L;
    store_packet(dst + v, packet[v]);
  }
  if (vec < 8)
    store_packet(dst + 128 + vec, packet[128 + vec]);
}
__syncthreads();
if (tid < R) {
  auto *ptr = packet_header(a, (a.rank + tid) % R) + 2 + kInboxOffset;
  PeerAtomic(ptr[2 * R * kCapacity + index])
      .store(epoch, hggc::memory_order_release);
}
if (token + int(gridDim.x) - Begin < kCapacity)
  __syncthreads();
}
#elif TS_RANKS == 8 && TS_CAPACITY == 128
const float scale = __uint_as_float((254u - exponent) << 23);
uint8_t bytes[Values / 2];
#pragma unroll
for (int i = 0; i < Values / 2; ++i) {
  const float lo = __uint_as_float(words[i] << 16) * scale;
  const float hi = __uint_as_float(words[i] & 0xffff0000u) * scale;
  bytes[i] = fp4pair(hi, lo);
}
__builtin_memcpy(reinterpret_cast<U32 *>(packet) + tid, bytes, sizeof(bytes));
if (!in_group)
  reinterpret_cast<uint8_t *>(packet + PACKED / 4)[group] = exponent;
}
__syncthreads();
constexpr int L = 64;
const int port = tid / L, vec = tid % L;
const int to = (a.rank + token + port) % R;
if (port < R && token < a.tokens && (owners & (1u << to))) {
  auto *recv = reinterpret_cast<U32 *>(packet_header(a, to) + 2);
  auto *dst = reinterpret_cast<uint4 *>(recv + kPayloadOffset + index * META);
#pragma unroll
  for (int u = 0; u < 128 / L; u++) {
    const int v = vec + u * L;
    store_packet(dst + v, packet[v]);
  }
  if (vec < 8)
    store_packet(dst + 128 + vec, packet[128 + vec]);
}
__syncthreads();
if (tid < R) {
  auto *ptr = packet_header(a, (a.rank + tid) % R) + 2 + kInboxOffset;
  PeerAtomic(ptr[2 * R * kCapacity + index])
      .store(epoch, hggc::memory_order_release);
}
if (token + int(gridDim.x) - Begin < kCapacity)
  __syncthreads();
}
#elif TS_RANKS == 4 && TS_CAPACITY >= 64
}
else {
  const BF scale_bf = __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(largest << 16)),
                             TS_PPU_FLOAT2BF16(1.f / 6.f));
  exponent = (TS_PPU_BF16_AS_USHORT(scale_bf) + 127u) >> 7;
}
const float scale = __uint_as_float((254u - exponent) << 23);
uint8_t bytes[Values / 2];
#pragma unroll
for (int i = 0; i < Values / 2; ++i) {
  const float lo = __uint_as_float(words[i] << 16) * scale;
  const float hi = __uint_as_float(words[i] & 0xffff0000u) * scale;
  bytes[i] = fp4pair(hi, lo);
}
__builtin_memcpy(reinterpret_cast<U32 *>(packet) + tid, bytes, sizeof(bytes));
if (!in_group)
  reinterpret_cast<uint8_t *>(packet + PACKED / 4)[group] = exponent;
}
__syncthreads();
const int port = tid / 128, vec = tid % 128;
if (token < a.tokens && port < Ports) {
#pragma unroll
  for (int p = 0; p < Fan; p += Ports) {
    const int to = (first + port + p) % R;
    if (!Masked || (owners & (1u << to))) {
      auto *recv = reinterpret_cast<U32 *>(packet_header(a, to) + 2);
      auto *dst =
          reinterpret_cast<uint4 *>(recv + kPayloadOffset + index * META);
      store_packet(dst + vec, packet[vec]);
      if (vec < 8)
        store_packet(dst + 128 + vec, packet[128 + vec]);
    }
  }
}
__syncthreads();
if (tid < 2 * Fan) {
  const int to = (first + tid / 2) % R;
  auto *inbox = packet_header(a, to) + 2;
  PeerAtomic(inbox[2 * index + tid % 2])
      .store(halves[tid % 2], hggc::memory_order_release);
}
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY == 32)
const float scale = __uint_as_float((254u - exponent) << 23);
uint8_t bytes[Values / 2];
#pragma unroll
for (int i = 0; i < Values / 2; ++i) {
  const float lo = __uint_as_float(words[i] << 16) * scale;
  const float hi = __uint_as_float(words[i] & 0xffff0000u) * scale;
  bytes[i] = fp4pair(hi, lo);
}
__builtin_memcpy(reinterpret_cast<U32 *>(packet) + tid, bytes, sizeof(bytes));
if (!in_group)
  reinterpret_cast<uint8_t *>(packet + PACKED / 4)[group] = exponent;
}
__syncthreads();
constexpr int L = 64;
const int port = tid / L, vec = tid % L;
if (token < a.tokens && port < Fan) {
  const int to = (a.rank + port) % R;
  if (!Masked || (owners & (1u << to))) {
    auto *recv = reinterpret_cast<U32 *>(packet_header(a, to) + 2);
    auto *dst = reinterpret_cast<uint4 *>(recv + kPayloadOffset + index * META);
#pragma unroll
    for (int u = 0; u < 128 / L; u++) {
      const int v = vec + u * L;
      store_packet(dst + v, packet[v]);
    }
    if (vec < 8)
      store_packet(dst + 128 + vec, packet[128 + vec]);
  }
}
__syncthreads();
if (tid < 2 * Fan) {
  const int to = (a.rank + tid / 2) % R;
  auto *inbox = packet_header(a, to) + 2;
  PeerAtomic(inbox[2 * index + tid % 2])
      .store(halves[tid % 2], hggc::memory_order_release);
}
__syncthreads();
}
#else
}
else {
  const BF scale_bf = __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(largest << 16)),
                             TS_PPU_FLOAT2BF16(1.f / 6.f));
  exponent = (TS_PPU_BF16_AS_USHORT(scale_bf) + 127u) >> 7;
}
const float scale = __uint_as_float((254u - exponent) << 23);
uint8_t bytes[Values / 2];
#pragma unroll
for (int i = 0; i < Values / 2; ++i) {
  const float lo = __uint_as_float(words[i] << 16) * scale;
  const float hi = __uint_as_float(words[i] & 0xffff0000u) * scale;
  bytes[i] = fp4pair(hi, lo);
}
__builtin_memcpy(reinterpret_cast<U32 *>(packet) + tid, bytes, sizeof(bytes));
if (!in_group)
  reinterpret_cast<uint8_t *>(packet + 16)[group % 16] = exponent;
}
__syncthreads();
if (token < a.tokens) {
  const int vec = tid % 16;
#pragma unroll
  for (int k = 0; k < R; k += 4) {
    const int to = (a.rank + token + k + tid / 16) % R;
    if (!Masked || (owners & (1u << to))) {
      auto *recv = reinterpret_cast<U32 *>(packet_header(a, to) + 2);
      auto *dst = reinterpret_cast<uint4 *>(
          recv + kPayloadOffset +
          (index + int(epoch & 1) * R * kCapacity) * META);
      store_packet(dst + 16 * part + vec, packet[vec]);
      if (!vec)
        store_packet(dst + 128 + part, packet[16]);
    }
  }
}
__syncthreads();
if (tid < R) {
  auto *inbox = packet_header(a, (a.rank + tid + part) % R) + 2 +
                int(epoch & 1) * 10 * R * kCapacity;
  PeerAtomic(inbox[2 * R * kCapacity + part * (R * kCapacity) + index])
      .store(epoch, hggc::memory_order_release);
}
#endif
  }
