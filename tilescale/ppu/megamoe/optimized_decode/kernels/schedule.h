#pragma once

// One cooperative grid schedules both projections. Counters publish complete
// row tiles to GEMM2 before the last GEMM1 job finishes.

#if TS_CAPACITY <= 32
__global__ void fused_projection(Args a) {
  __shared__ DecodeStage<256> sm[2];
#if (TS_RANKS == 4 && TS_CAPACITY >= 16) || (TS_RANKS == 8 && TS_CAPACITY >= 8)
  const int nt = a.offset[E];
#else
  using LocalAtomic = hggc::atomic_ref<int, hggc::thread_scope_device>;
#if TS_RANKS == 4 && TS_CAPACITY == 1
  LocalAtomic route_ticket(a.row_slot[320 + int(blockIdx.x) % 16]);
  __shared__ int tile_count;
  const int block_index = blockIdx.x;
  if (!block_index) {
    build_route(a, reinterpret_cast<uint64_t *>(a.recv)[-2] + 1);
  } else {
    if (block_index > 8 * kCapacity && block_index <= 9 * kCapacity) {
      const int tid = threadIdx.x, token = block_index - 1 - 8 * kCapacity;
      const int index = a.rank * kCapacity + token;
      const uint64_t epoch = reinterpret_cast<uint64_t *>(a.recv)[-2] + 1;
      if (tid < 32) {
        const uint64_t raw = token < a.tokens && tid < TOP
                                 ? uint64_t(a.ids[token * TOP + tid])
                                 : ~uint64_t(0);
        const U32 id = raw < R * E ? U32(raw) : 1023u;
        uint64_t msg = epoch << 51;
#pragma unroll
        for (int j = 0; j < 5; j++) {
          const U32 x = __shfl_sync(0xffffffffu, id, 5 * (tid & 1) + j);
          msg |= uint64_t(x) << (10 * j);
        }
        if (tid < 2 * R) {
          const int to = (a.rank + tid / 2) % R;
          auto *inbox =
              packet_header(a, to) + 2 + int(epoch & 1) * 10 * R * kCapacity;
          PeerAtomic(inbox[2 * index + tid % 2])
              .store(msg, hggc::memory_order_relaxed);
        }
      }
    }
    if (block_index <= 8 * kCapacity) {
      const uint64_t epoch = reinterpret_cast<uint64_t *>(a.recv)[-2] + 1;
#elif TS_RANKS == 4 && TS_CAPACITY == 4
  LocalAtomic route_ticket(a.row_slot[320 + int(blockIdx.x) % 16]);
  __shared__ int tile_count;
  const int block_index = blockIdx.x;
  if (!block_index) {
    build_route(a, packet_header(a, a.rank)[0] + 1);
  } else {
    if (block_index > 8 * kCapacity && block_index <= 9 * kCapacity) {
      const int tid = threadIdx.x, token = block_index - 1 - 8 * kCapacity;
      const int index = a.rank * kCapacity + token;
      const uint64_t epoch = packet_header(a, a.rank)[0] + 1;
      if (tid < 32) {
        const uint64_t raw = token < a.tokens && tid < TOP
                                 ? uint64_t(a.ids[token * TOP + tid])
                                 : ~uint64_t(0);
        const U32 id = raw < R * E ? U32(raw) : 1023u;
        uint64_t msg = epoch << 51;
#pragma unroll
        for (int j = 0; j < 5; j++) {
          const U32 x = __shfl_sync(0xffffffffu, id, 5 * (tid & 1) + j);
          msg |= uint64_t(x) << (10 * j);
        }
        if (tid < 2 * R) {
          const int to = (a.rank + tid / 2) % R;
          auto *inbox =
              packet_header(a, to) + 2 + int(epoch & 1) * 10 * R * kCapacity;
          PeerAtomic(inbox[2 * index + tid % 2])
              .store(msg, hggc::memory_order_relaxed);
        }
      }
    }
    if (block_index <= 8 * kCapacity) {
      const uint64_t epoch = packet_header(a, a.rank)[0] + 1;
#elif TS_RANKS == 4 && TS_CAPACITY == 8
  LocalAtomic route_ticket(a.row_slot[448 + int(blockIdx.x) % kColumnGroups]);
  const int block_index = blockIdx.x;
  if (!block_index) {
    build_route(a, packet_header(a, a.rank)[0] + 1);
  } else {
    if (block_index <= 8 * kCapacity) {
      const uint64_t epoch = packet_header(a, a.rank)[0] + 1;
#elif (TS_RANKS == 4 && TS_CAPACITY == 2) || (TS_RANKS == 8 && TS_CAPACITY == 1)
  LocalAtomic route_ticket(a.row_slot[320 + int(blockIdx.x) / 16]);
  __shared__ int tile_count;
  const int block_index = blockIdx.x;
  if (!block_index) {
    build_route(a, reinterpret_cast<uint64_t *>(a.recv)[-2] + 1);
  } else {
    if (block_index > 8 * kCapacity && block_index <= 9 * kCapacity) {
      const int tid = threadIdx.x, token = block_index - 1 - 8 * kCapacity;
      const int index = a.rank * kCapacity + token;
      const uint64_t epoch = reinterpret_cast<uint64_t *>(a.recv)[-2] + 1;
      if (tid < 32) {
        const uint64_t raw = token < a.tokens && tid < TOP
                                 ? uint64_t(a.ids[token * TOP + tid])
                                 : ~uint64_t(0);
        const U32 id = raw < R * E ? U32(raw) : 1023u;
        uint64_t msg = epoch << 51;
#pragma unroll
        for (int j = 0; j < 5; j++) {
          const U32 x = __shfl_sync(0xffffffffu, id, 5 * (tid & 1) + j);
          msg |= uint64_t(x) << (10 * j);
        }
        if (tid < 2 * R) {
          const int to = (a.rank + tid / 2) % R;
          auto *inbox =
              packet_header(a, to) + 2 + int(epoch & 1) * 10 * R * kCapacity;
          PeerAtomic(inbox[2 * index + tid % 2])
              .store(msg, hggc::memory_order_relaxed);
        }
      }
    }
    if (block_index <= 8 * kCapacity) {
      const uint64_t epoch = reinterpret_cast<uint64_t *>(a.recv)[-2] + 1;
#else
  LocalAtomic route_ticket(a.row_slot[320 + int(blockIdx.x) % 32]);
  const int block_index = blockIdx.x;
  if (!block_index) {
    build_route(a, packet_header(a, a.rank)[0] + 1);
  } else {
    if (block_index > 8 * kCapacity && block_index <= 9 * kCapacity) {
      const int tid = threadIdx.x, token = block_index - 1 - 8 * kCapacity;
      const int index = a.rank * kCapacity + token;
      const uint64_t epoch = packet_header(a, a.rank)[0] + 1;
      if (tid < 32) {
        const uint64_t raw = token < a.tokens && tid < TOP
                                 ? uint64_t(a.ids[token * TOP + tid])
                                 : ~uint64_t(0);
        const U32 id = raw < R * E ? U32(raw) : 1023u;
        uint64_t msg = epoch << 51;
#pragma unroll
        for (int j = 0; j < 5; j++) {
          const U32 x = __shfl_sync(0xffffffffu, id, 5 * (tid & 1) + j);
          msg |= uint64_t(x) << (10 * j);
        }
        if (tid < 2 * R) {
          const int to = (a.rank + tid / 2) % R;
          auto *inbox =
              packet_header(a, to) + 2 + int(epoch & 1) * 10 * R * kCapacity;
          PeerAtomic(inbox[2 * index + tid % 2])
              .store(msg, hggc::memory_order_relaxed);
        }
      }
    }
    if (block_index <= 8 * kCapacity) {
      const uint64_t epoch = packet_header(a, a.rank)[0] + 1;
#endif
      static_assert(sizeof(sm[0].x) >= 20 * sizeof(uint4));
      for (int item = block_index - 1; item < 8 * kCapacity;
           item += int(gridDim.x) - 1) {
        send_fragment(a, reinterpret_cast<uint4 *>(sm[0].x), item, epoch);
        __syncthreads();
      }
    }
    if (!threadIdx.x) {
#if TS_RANKS == 4 && TS_CAPACITY == 8
      while (!route_ticket.load(hggc::memory_order_relaxed)) {
      }
#elif TS_RANKS == 8 && TS_CAPACITY >= 2
      const int previous_color = a.row_slot[blockIdx.x];
      int route_descriptor;
      do {
        route_descriptor = route_ticket.load(hggc::memory_order_relaxed);
      } while ((route_descriptor & 1) == previous_color);
      a.row_slot[blockIdx.x] = route_descriptor & 1;
#else
      const int previous_color = a.row_slot[blockIdx.x];
      int route_descriptor;
      do {
        route_descriptor = route_ticket.load(hggc::memory_order_relaxed);
      } while ((route_descriptor & 1) == previous_color);
      a.row_slot[blockIdx.x] = route_descriptor & 1;
      tile_count = route_descriptor >> 1;
#endif
      hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                hggc::thread_scope_device);
    }
  }
  __syncthreads();
#if TS_RANKS == 4 && (TS_CAPACITY == 1 || TS_CAPACITY == 4)
  const int nt =
      block_index ? tile_count : reinterpret_cast<volatile int *>(a.offset)[E];
#elif (TS_RANKS == 4 && TS_CAPACITY == 2) || (TS_RANKS == 8 && TS_CAPACITY == 1)
  const int nt = block_index ? (tile_count & 255)
                             : reinterpret_cast<volatile int *>(a.offset)[E];
#else
  const int nt = reinterpret_cast<volatile int *>(a.offset)[E];
#endif
#endif
  constexpr int Up = (2 * I) / DECODE_COLS, Dn = H / DECODE_COLS;
  static_assert(Up == 16 && Dn == 32);
  using Counter = hggc::atomic_ref<int, hggc::thread_scope_device>;
#if TS_RANKS == 4 && TS_CAPACITY == 2
  int job = blockIdx.x;
  for (; job < nt * Up; job += gridDim.x) {
    project_tile<false, false, true, 256, true, true>(
        a, job, sm, -1, false,
        (block_index && job < int(gridDim.x)) ? tile_count >> 8 : -1, nt);
#elif TS_RANKS == 8 && TS_CAPACITY == 1
  int job = blockIdx.x;
  for (; job < nt * Up; job += gridDim.x) {
    project_tile<false, false, true, 256, true, true>(
        a, job, sm,
        (block_index && job < int(gridDim.x)) ? tile_count >> 8 : -1, nt);
#elif TS_CAPACITY == 4
  if (blockIdx.x >= nt * Up) {
    if (!threadIdx.x) {
      auto input_gate = hggc::atomic_ref<int, hggc::thread_scope_device>(
          a.row_slot[448 + int(blockIdx.x) % kColumnGroups]);
      const int expected_color =
          int(reinterpret_cast<const uint64_t *>(a.recv)[-1] & 1u);
      while (input_gate.load(hggc::memory_order_relaxed) != expected_color) {
      }
      hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                hggc::thread_scope_device);
    }
    __syncthreads();
  }
  int job = blockIdx.x;
  for (; job < nt * Up; job += gridDim.x) {
    project_tile<false, false, true, 256, true, true>(a, job, sm);
#else
  int job = blockIdx.x;
  for (; job < nt * Up; job += gridDim.x) {
    project_tile<false, false, true, 256, true, true>(a, job, sm);
#endif
    __syncthreads();
    if (!threadIdx.x)
      Counter(a.ordinal[job / 16]).fetch_add(1, hggc::memory_order_release);
  }
#if TS_RANKS == 4 && TS_CAPACITY == 1
  for (job = blockIdx.x; job < nt * Dn; job += gridDim.x) {
    project_tile<true, true, true, 256, true, true>(a, job, sm);
    __syncthreads();
  }
  const int stripe_block = int(blockIdx.x), num_rows = int(gridDim.x);
  for (int combine_id = (num_rows + num_rows / 4 - 1 - stripe_block) % num_rows;
       combine_id < (a.tokens * 32 + gridDim.x - 1) / gridDim.x * gridDim.x;
       combine_id += gridDim.x) {
    const int consumer = combine_id;
    if (consumer >= a.tokens * 32)
      continue;
    constexpr int Words = 1, kOutputChunks = 64,
                  Cols = 2 * Words * kOutputChunks, Stripes = H / Cols;
    const int token = consumer / Stripes, stripe = consumer % Stripes;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
              col = stripe * Cols + 2 * Words * threadIdx.x;
    auto *local = reinterpret_cast<uint64_t *>(
        reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
    const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1];
    static_assert(
        (Stripes % kColumnGroups == 0 || kColumnGroups % Stripes == 0) &&
        16 + kColumnGroups * R <= 2 * RETURN_JOBS);
    constexpr int kParts =
        kColumnGroups > Stripes ? kColumnGroups / Stripes : 1;
    static_assert(kParts * R <= 32);
    const int group_id = (stripe * kColumnGroups) / Stripes;
    const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
    const int begin =
        token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
    float even[Words] = {}, odd[Words] = {};
    bool active[TOP];
    float ws[TOP];
#pragma unroll
    for (int j = 0; j < TOP; j++) {
      active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
      ws[j] = a.weights[token * TOP + j];
    }
    auto *tagged_words = local + 2 * RETURN_JOBS + begin / 2;
    U32 data[TOP][Words];
    bool remaining_slots;
    do {
      remaining_slots = false;
#pragma unroll
      for (int j = 0; j < TOP; j++) {
#pragma unroll
        for (int w = 0; w < Words; w++) {
          uint64_t word = PeerAtomic(tagged_words[512 * j + w])
                              .load(hggc::memory_order_relaxed);
          remaining_slots |= active[j] && !(word >> 32);
          data[j][w] = U32(word);
        }
      }
    } while (remaining_slots);
#pragma unroll
    for (int j = 0; j < TOP; j++) {
#pragma unroll
      for (int w = 0; w < Words; w++)
        PeerAtomic(tagged_words[512 * j + w])
            .store(0, hggc::memory_order_relaxed);
    }
#pragma unroll
    for (int j = 0; j < TOP; j++) {
      if (active[j]) {
#pragma unroll
        for (int w = 0; w < Words; w++) {
          even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
          odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
        }
      }
    }
    U32 packed_output[Words];
#pragma unroll
    for (int w = 0; w < Words; w++) {
      const auto lo = TS_PPU_FLOAT2BF16(even[w]),
                 hi = TS_PPU_FLOAT2BF16(odd[w]);
      packed_output[w] = U32(TS_PPU_BF16_AS_USHORT(lo)) |
                         (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
    }
#pragma unroll
    for (int i = 0; i < Words; i += 2) {
      const int x = col + 2 * i;
      const int real = (x & ~31) | ((x & 24) >> 1) | ((x & 4) << 2) | (x & 3);
      BF *output_ptr = a.out + token * H + real;
      __builtin_memcpy(output_ptr, packed_output + i, Words == 1 ? 4 : 8);
    }
    __syncwarp();
#elif TS_RANKS == 4 && TS_CAPACITY == 2
  const int workers = int(gridDim.x), lane = int(blockIdx.x);
  const int tail = (nt * Up) % workers, free = workers - tail;
  const int excess = tail ? free * 3 : 0;
  const int index = lane < tail ? free + lane : lane - tail;
  bool first = true;
  for (job = index + (lane < tail ? excess : 0); job < nt * Dn;) {
    const int next = job + (job < excess ? free : workers);
    project_tile<true, true, true, 256, true, true>(a, job, sm, next, first);
    __syncthreads();
    first = false;
    job = next;
  }
  const int stripe_block = int(blockIdx.x), num_rows = int(gridDim.x);
  for (int combine_id =
           (stripe_block + num_rows - 9 * kCapacity - 1) % num_rows;
       combine_id < (a.tokens * 32 + gridDim.x - 1) / gridDim.x * gridDim.x;
       combine_id += gridDim.x) {
    const int consumer = combine_id;
    if (consumer >= a.tokens * 32)
      continue;
    constexpr int Words = 1, kOutputChunks = 64,
                  Cols = 2 * Words * kOutputChunks, Stripes = H / Cols;
    const int token = consumer / Stripes, stripe = consumer % Stripes;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
              col = stripe * Cols + 2 * Words * threadIdx.x;
    auto *local = reinterpret_cast<uint64_t *>(
        reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
    const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1];
    static_assert(Stripes % kColumnGroups == 0 &&
                  16 + kColumnGroups * R <= 2 * RETURN_JOBS);
    const int group_id = stripe / (Stripes / kColumnGroups);
    const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
    const int begin =
        token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
    float even[Words] = {}, odd[Words] = {};
    bool active[TOP];
    float ws[TOP];
#pragma unroll
    for (int j = 0; j < TOP; j++) {
      active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
      ws[j] = a.weights[token * TOP + j];
    }
    auto *tagged_words = local + 2 * RETURN_JOBS + begin / 2;
    U32 data[TOP][Words];
    bool remaining_slots;
    do {
      remaining_slots = false;
#pragma unroll
      for (int j = 0; j < TOP; j++) {
#pragma unroll
        for (int w = 0; w < Words; w++) {
          uint64_t word = PeerAtomic(tagged_words[512 * j + w])
                              .load(hggc::memory_order_relaxed);
          remaining_slots |= active[j] && !(word >> 32);
          data[j][w] = U32(word);
        }
      }
    } while (remaining_slots);
#pragma unroll
    for (int j = 0; j < TOP; j++) {
#pragma unroll
      for (int w = 0; w < Words; w++)
        PeerAtomic(tagged_words[512 * j + w])
            .store(0, hggc::memory_order_relaxed);
    }
#pragma unroll
    for (int j = 0; j < TOP; j++) {
      if (active[j]) {
#pragma unroll
        for (int w = 0; w < Words; w++) {
          even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
          odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
        }
      }
    }
    U32 packed_output[Words];
#pragma unroll
    for (int w = 0; w < Words; w++) {
      const auto lo = TS_PPU_FLOAT2BF16(even[w]),
                 hi = TS_PPU_FLOAT2BF16(odd[w]);
      packed_output[w] = U32(TS_PPU_BF16_AS_USHORT(lo)) |
                         (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
    }
#pragma unroll
    for (int i = 0; i < Words; i += 2) {
      const int x = col + 2 * i;
      const int real = (x & ~31) | ((x & 24) >> 1) | ((x & 4) << 2) | (x & 3);
      BF *output_ptr = a.out + token * H + real;
      __builtin_memcpy(output_ptr, packed_output + i, Words == 1 ? 4 : 8);
    }
    __syncwarp();
#elif TS_RANKS == 4 && TS_CAPACITY == 4
  const U32 return_tag =
      1u + (U32(reinterpret_cast<const uint64_t *>(a.recv)[-1]) & 0x7fffu);
  const int workers = int(gridDim.x), lane = int(blockIdx.x);
  const int tail = (nt * Up) % workers, free = workers - tail;
  const int excess = tail ? free * 3 : 0;
  const int index = lane < tail ? free + lane : lane - tail;
  bool first = true;
  for (job = index + (lane < tail ? excess : 0); job < nt * Dn;) {
    const int next = job + (job < excess ? free : workers);
    project_tile<true, true, true, 256, true, true>(a, job, sm, next, first,
                                                    return_tag);
    __syncthreads();
    first = false;
    job = next;
  }
  constexpr int Words = 4, kCombineCells = 3, kCombineSlots = 5;
  constexpr int kCombineCols = 32 * 2 * Words,
                kCombineStripes = H / kCombineCols;
  static_assert(TOP == 10 && H == 4096 && 1024 % kCombineCols == 0);
  const bool full_sweep = return_tag == 1u;
  constexpr int PlaneWords = kCapacity * TOP * (H / 8);
  __shared__ float slot_prefix[2 * Words][32];
  auto *return_window = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  for (int stripe_id = int(gridDim.x) - 1 - int(blockIdx.x);
       stripe_id < (full_sweep ? kCapacity : a.tokens) * kCombineStripes;
       stripe_id += int(gridDim.x)) {
    const int token = stripe_id / kCombineStripes,
              stripe = stripe_id % kCombineStripes;
    const int lane = int(threadIdx.x) % 32, warp = int(threadIdx.x) / 32;
    const int col = stripe * kCombineCols + 2 * Words * lane;
    const int word_base = warp * kCombineSlots;
    const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) +
                      word_base * 1024 + col % 1024;
    auto *return_words = return_window + 2 * RETURN_JOBS + begin / 8;
    if (token < a.tokens) {
      float even[Words] = {}, odd[Words] = {};
      bool active[kCombineSlots];
      float ws[kCombineSlots];
      U32 data[kCombineSlots][Words];
#pragma unroll
      for (int j = 0; j < kCombineSlots; j++) {
        active[j] = uint64_t(a.ids[token * TOP + word_base + j]) < E * R;
        ws[j] = a.weights[token * TOP + word_base + j];
      }
      bool needed[kCombineSlots];
#pragma unroll
      for (int j = 0; j < kCombineSlots; j++)
        needed[j] = active[j];
      bool pending_groups;
      do {
        pending_groups = false;
#pragma unroll
        for (int j = 0; j < kCombineSlots; j++) {
          if (needed[j]) {
            const uint64_t low_word = PeerAtomic(return_words[j * 128])
                                          .load(hggc::memory_order_relaxed);
            const uint64_t high_word =
                PeerAtomic(return_words[j * 128 + PlaneWords])
                    .load(hggc::memory_order_relaxed);
            const uint64_t packed_pair =
                PeerAtomic(return_words[j * 128 + 2 * PlaneWords])
                    .load(hggc::memory_order_relaxed);
            const bool missing = (U32(low_word >> 48) != return_tag) |
                                 (U32(high_word >> 48) != return_tag) |
                                 (U32(packed_pair >> 48) != return_tag);
            data[j][0] = U32(low_word);
            data[j][1] = U32(high_word);
            data[j][2] = U32(packed_pair);
            data[j][3] =
                (U32(low_word >> 32) & 65535u) | (U32(high_word >> 32) << 16);
            pending_groups |= active[j] && missing;
            needed[j] = missing;
          }
        }
      } while (pending_groups);
#pragma unroll
      for (int iteration = 0; iteration < 2; iteration++) {
        if (warp == iteration) {
          if (iteration == 1) {
#pragma unroll
            for (int w = 0; w < Words; w++) {
              even[w] = slot_prefix[2 * w][lane];
              odd[w] = slot_prefix[2 * w + 1][lane];
            }
          }
#pragma unroll
          for (int j = 0; j < kCombineSlots; j++) {
            if (active[j]) {
#pragma unroll
              for (int w = 0; w < Words; w++) {
                even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
                odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
              }
            }
          }
          if (iteration == 0) {
#pragma unroll
            for (int w = 0; w < Words; w++) {
              slot_prefix[2 * w][lane] = even[w];
              slot_prefix[2 * w + 1][lane] = odd[w];
            }
          } else {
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
              *reinterpret_cast<uint4 *>(dst) = {packed[0], packed[1],
                                                 packed[2], packed[3]};
            } else {
#pragma unroll
              for (int w = 0; w < Words; ++w) {
                dst[2 * w] = TS_PPU_FLOAT2BF16(even[w]);
                dst[2 * w + 1] = TS_PPU_FLOAT2BF16(odd[w]);
              }
            }
          }
        }
        __syncthreads();
      }
    }
    if (full_sweep) {
#pragma unroll
      for (int j = 0; j < kCombineSlots; j++) {
#pragma unroll
        for (int w = 0; w < kCombineCells; w++)
          PeerAtomic(return_words[128 * j + w * PlaneWords])
              .store(0, hggc::memory_order_relaxed);
      }
    }
#elif TS_RANKS == 4 && TS_CAPACITY == 8
  const int workers = int(gridDim.x), lane = int(blockIdx.x);
  const int tail = (nt * Up) % workers, free = workers - tail;
  const int excess = tail ? free * 3 : 0;
  const int index = lane < tail ? free + lane : lane - tail;
  bool first = true;
  for (job = index + (lane < tail ? excess : 0); job < nt * Dn;) {
    const int next = job + (job < excess ? free : workers);
    project_tile<true, true, true, 256, true, true>(a, job, sm, next, first);
    __syncthreads();
    first = false;
    job = next;
  }
  if constexpr (true) {
    if (threadIdx.x < 32) {
      constexpr int kGroups = 8, Pitch = R * kCapacity * TOP >= 8 * 16 ? 16 : 1;
      const int lane = threadIdx.x;
      const int g = blockIdx.x % kGroups;
      const int need = (gridDim.x + kGroups - 1 - g) / kGroups;
      int last = 0;
      if (!lane) {
        auto count = hggc::atomic_ref<int, hggc::thread_scope_device>(
            a.row_slot[320 + g * Pitch]);
        last = count.fetch_add(1, hggc::memory_order_acq_rel) == need - 1;
        if (last)
          route_ticket.store(0, hggc::memory_order_release);
      }
      last = __shfl_sync(0xffffffffu, last, 0);
      __syncwarp();
      if (last && lane < R) {
        const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1];
        PeerAtomic(peer_address(a, lane)[16 + g * R + a.rank])
            .store(epoch, hggc::memory_order_release);
      }
    }
  }
  __syncthreads();
  for (int combine_id = blockIdx.x;
       combine_id < (a.tokens * 8 + gridDim.x - 1) / gridDim.x * gridDim.x;
       combine_id += gridDim.x) {
    const int consumer =
        ((combine_id % kColumnGroups) * (gridDim.x / kColumnGroups) +
         combine_id % gridDim.x / kColumnGroups +
         combine_id / gridDim.x * gridDim.x);
    if (consumer >= a.tokens * 8)
      continue;
    constexpr int Words = 4, kOutputChunks = 64, Cols = 8 * kOutputChunks,
                  Stripes = H / Cols;
    const int token = consumer / Stripes, stripe = consumer % Stripes;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
              col = stripe * Cols + 8 * threadIdx.x;
    auto *local = reinterpret_cast<uint64_t *>(
        reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
    const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1];
    static_assert(Stripes % kColumnGroups == 0 &&
                  16 + kColumnGroups * R <= 2 * RETURN_JOBS);
    const int group_id = stripe / (Stripes / kColumnGroups);
    const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
    const int begin =
        token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
    float even[Words] = {}, odd[Words] = {};
    bool active[TOP];
    float ws[TOP];
#pragma unroll
    for (int j = 0; j < TOP; j++) {
      active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
      ws[j] = a.weights[token * TOP + j];
    }
    if (threadIdx.x < R) {
      auto src = PeerAtomic(local[16 + group_id * R + threadIdx.x]);
      while (src.load(hggc::memory_order_relaxed) != epoch) {
      }
      hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                hggc::thread_scope_system);
    }
    __syncthreads();
    U32 data[TOP][4];
#pragma unroll
    for (int j = 0; j < TOP; j++) {
      if (active[j]) {
        U32 *bits = data[j];
        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]),
                       "=r"(bits[3])
                     : "l"(values + begin + j * 1024)
                     : "memory");
      }
    }
#pragma unroll
    for (int j = 0; j < TOP; j++) {
      if (active[j]) {
#pragma unroll
        for (int w = 0; w < Words; w++) {
          even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
          odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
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
    __syncthreads();
#elif TS_RANKS == 4 && TS_CAPACITY == 16
const Handoff p = plan_handoff(nt);
bool first = true;
for (job = p.first; job < nt * Dn;) {
  const int next = job + (job < p.extra ? p.free : p.workers);
  project_tile<true, true, true, 256, true, true>(a, job, sm, next, first);
  __syncthreads();
  first = false;
  job = next;
}
if constexpr (true) {
  if (threadIdx.x < 32) {
    constexpr int kGroups = 2, Pitch = R * kCapacity * TOP >= 2 * 16 ? 16 : 1;
    const int lane = threadIdx.x;
    const int g = blockIdx.x % kGroups;
    const int need = (gridDim.x + kGroups - 1 - g) / kGroups;
    int last = 0;
    if (!lane) {
      auto count = hggc::atomic_ref<int, hggc::thread_scope_device>(
          a.row_slot[g * Pitch]);
      last = count.fetch_add(1, hggc::memory_order_release) == need - 1;
      if (last)
        hggc::atomic_thread_fence(hggc::memory_order_acquire,
                                  hggc::thread_scope_device);
    }
    last = __shfl_sync(0xffffffffu, last, 0);
    __syncwarp();
    if (last && lane < R) {
      const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
      PeerAtomic(peer_address(a, lane)[16 + g * R + a.rank])
          .store(epoch, hggc::memory_order_release);
    }
  }
}
__syncthreads();
for (int combine_id = blockIdx.x;
     combine_id < (a.tokens * 8 + gridDim.x - 1) / gridDim.x * gridDim.x;
     combine_id += gridDim.x) {
  const int group_plan = combine_id % gridDim.x % kColumnGroups;
  const int group_offset = group_plan * (gridDim.x / kColumnGroups) +
                           min(group_plan, int(gridDim.x) % kColumnGroups);
  const int consumer = group_offset + combine_id % gridDim.x / kColumnGroups +
                       combine_id / gridDim.x * gridDim.x;
  if (consumer >= a.tokens * 8)
    continue;
  constexpr int Words = 4, kOutputChunks = 64, Cols = 8 * kOutputChunks,
                Stripes = H / Cols;
  const int token = consumer / Stripes, stripe = consumer % Stripes;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
            col = stripe * Cols + 8 * threadIdx.x;
  auto *local = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
  static_assert(Stripes % kColumnGroups == 0 &&
                16 + kColumnGroups * R <= 2 * RETURN_JOBS);
  const int group_id = stripe / (Stripes / kColumnGroups);
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  bool active[TOP];
  float ws[TOP];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
    ws[j] = a.weights[token * TOP + j];
  }
  if (threadIdx.x < R) {
    auto src = PeerAtomic(local[16 + group_id * R + threadIdx.x]);
    while (src.load(hggc::memory_order_relaxed) != epoch) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
  __syncthreads();
  U32 data[TOP][4];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
      U32 *bits = data[j];
      asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3])
                   : "l"(values + begin + j * 1024)
                   : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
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
  __syncthreads();
#elif TS_RANKS == 4 && TS_CAPACITY == 32
const int workers = int(gridDim.x), lane = int(blockIdx.x);
const int tail = (nt * Up) % workers, free = workers - tail;
const int excess = tail ? free * 3 : 0;
const int index = lane < tail ? free + lane : lane - tail;
bool first = true;
for (job = index + (lane < tail ? excess : 0); job < nt * Dn;) {
  const int next = job + (job < excess ? free : workers);
  project_tile<true, true, true, 256, true, true>(a, job, sm, next, first);
  __syncthreads();
  first = false;
  job = next;
}
if constexpr (true) {
  if (threadIdx.x < 32) {
    constexpr int kGroups = 2, Pitch = R * kCapacity * TOP >= 2 * 16 ? 16 : 1;
    const int lane = threadIdx.x;
    const int g = blockIdx.x % kGroups;
    const int need = (gridDim.x + kGroups - 1 - g) / kGroups;
    int last = 0;
    if (!lane) {
      auto count = hggc::atomic_ref<int, hggc::thread_scope_device>(
          a.row_slot[g * Pitch]);
      last = count.fetch_add(1, hggc::memory_order_acq_rel) == need - 1;
    }
    last = __shfl_sync(0xffffffffu, last, 0);
    __syncwarp();
    if (last && lane < R) {
      const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
      PeerAtomic(peer_address(a, lane)[16 + g * R + a.rank])
          .store(epoch, hggc::memory_order_release);
    }
  }
}
__syncthreads();
for (int combine_id = blockIdx.x;
     combine_id < (a.tokens * 8 + gridDim.x - 1) / gridDim.x * gridDim.x;
     combine_id += gridDim.x) {
  const int consumer =
      ((combine_id % kColumnGroups) * (gridDim.x / kColumnGroups) +
       combine_id % gridDim.x / kColumnGroups +
       combine_id / gridDim.x * gridDim.x);
  if (consumer >= a.tokens * 8)
    continue;
  constexpr int Words = 4, kOutputChunks = 64, Cols = 8 * kOutputChunks,
                Stripes = H / Cols;
  const int token = consumer / Stripes, stripe = consumer % Stripes;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
            col = stripe * Cols + 8 * threadIdx.x;
  auto *local = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
  static_assert(Stripes % kColumnGroups == 0 &&
                16 + kColumnGroups * R <= 2 * RETURN_JOBS);
  const int group_id = stripe / (Stripes / kColumnGroups);
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  bool active[TOP];
  float ws[TOP];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
    ws[j] = a.weights[token * TOP + j];
  }
  if (threadIdx.x < R) {
    auto src = PeerAtomic(local[16 + group_id * R + threadIdx.x]);
    while (src.load(hggc::memory_order_relaxed) != epoch) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
  __syncthreads();
  U32 data[TOP][4];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
      U32 *bits = data[j];
      asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3])
                   : "l"(values + begin + j * 1024)
                   : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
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
  __syncthreads();
#elif TS_RANKS == 8 && TS_CAPACITY == 1
for (job = first_down_job(nt); job < nt * Dn; job += gridDim.x) {
  project_tile<true, true, true, 256, true, true>(a, job, sm);
  __syncthreads();
}
const int stripe_block = int(blockIdx.x), num_rows = int(gridDim.x);
for (int combine_id = num_rows - 1 - stripe_block;
     combine_id < (a.tokens * 32 + gridDim.x - 1) / gridDim.x * gridDim.x;
     combine_id += gridDim.x) {
  const int consumer = combine_id;
  if (consumer >= a.tokens * 32)
    continue;
  constexpr int Words = 1, kOutputChunks = 64, Cols = 2 * Words * kOutputChunks,
                Stripes = H / Cols;
  const int token = consumer / Stripes, stripe = consumer % Stripes;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
            col = stripe * Cols + 2 * Words * threadIdx.x;
  auto *local = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1];
  static_assert(Stripes % kColumnGroups == 0 &&
                16 + kColumnGroups * R <= 2 * RETURN_JOBS);
  const int group_id = stripe / (Stripes / kColumnGroups);
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  bool active[TOP];
  float ws[TOP];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
    ws[j] = a.weights[token * TOP + j];
  }
  auto *tagged_words = local + 2 * RETURN_JOBS + begin / 2;
  U32 data[TOP][Words];
  bool remaining_slots;
  do {
    remaining_slots = false;
#pragma unroll
    for (int j = 0; j < TOP; j++) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        uint64_t word = PeerAtomic(tagged_words[512 * j + w])
                            .load(hggc::memory_order_relaxed);
        remaining_slots |= active[j] && !(word >> 32);
        data[j][w] = U32(word);
      }
    }
  } while (remaining_slots);
#pragma unroll
  for (int j = 0; j < TOP; j++) {
#pragma unroll
    for (int w = 0; w < Words; w++)
      PeerAtomic(tagged_words[512 * j + w])
          .store(0, hggc::memory_order_relaxed);
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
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
    __builtin_memcpy(dst, packed, sizeof(packed));
  } else {
#pragma unroll
    for (int w = 0; w < Words; ++w) {
      dst[2 * w] = TS_PPU_FLOAT2BF16(even[w]);
      dst[2 * w + 1] = TS_PPU_FLOAT2BF16(odd[w]);
    }
  }
  __syncwarp();
#elif TS_RANKS == 8 && TS_CAPACITY == 2
const int workers = int(gridDim.x), lane = int(blockIdx.x);
const int tail = (nt * Up) % workers, free = workers - tail;
const int excess = tail ? free * 3 : 0;
const int index = lane < tail ? free + lane : lane - tail;
bool first = true;
for (job = index + (lane < tail ? excess : 0); job < nt * Dn;) {
  const int next = job + (job < excess ? free : workers);
  project_tile<true, true, true, 256, true, true>(a, job, sm, next, first);
  __syncthreads();
  first = false;
  job = next;
}
for (int combine_id = blockIdx.x;
     combine_id < (a.tokens * 16 + gridDim.x - 1) / gridDim.x * gridDim.x;
     combine_id += gridDim.x) {
  const int consumer = combine_id;
  if (consumer >= a.tokens * 16)
    continue;
  constexpr int Words = 2, kOutputChunks = 64, Cols = 2 * Words * kOutputChunks,
                Stripes = H / Cols;
  const int token = consumer / Stripes, stripe = consumer % Stripes;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
            col = stripe * Cols + 2 * Words * threadIdx.x;
  auto *local = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1];
  static_assert(Stripes % kColumnGroups == 0 &&
                16 + kColumnGroups * R <= 2 * RETURN_JOBS);
  const int group_id = stripe / (Stripes / kColumnGroups);
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  bool active[TOP];
  float ws[TOP];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
    ws[j] = a.weights[token * TOP + j];
  }
  auto *tagged_words = local + 2 * RETURN_JOBS + begin / 2;
  U32 data[TOP][Words];
  bool remaining_slots;
  do {
    remaining_slots = false;
#pragma unroll
    for (int j = 0; j < TOP; j++) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        uint64_t word = PeerAtomic(tagged_words[512 * j + w])
                            .load(hggc::memory_order_relaxed);
        remaining_slots |= active[j] && !(word >> 32);
        data[j][w] = U32(word);
      }
    }
  } while (remaining_slots);
#pragma unroll
  for (int j = 0; j < TOP; j++) {
#pragma unroll
    for (int w = 0; w < Words; w++)
      PeerAtomic(tagged_words[512 * j + w])
          .store(0, hggc::memory_order_relaxed);
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
      }
    }
  }
  U32 packed_output[Words];
#pragma unroll
  for (int w = 0; w < Words; w++) {
    const auto lo = TS_PPU_FLOAT2BF16(even[w]), hi = TS_PPU_FLOAT2BF16(odd[w]);
    packed_output[w] =
        U32(TS_PPU_BF16_AS_USHORT(lo)) | (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
  }
#pragma unroll
  for (int i = 0; i < Words; i += 2) {
    const int x = col + 2 * i;
    const int real = (x & ~31) | ((x & 24) >> 1) | ((x & 4) << 2) | (x & 3);
    BF *output_ptr = a.out + token * H + real;
    __builtin_memcpy(output_ptr, packed_output + i, Words == 1 ? 4 : 8);
  }
  __syncwarp();
#elif TS_RANKS == 8 && TS_CAPACITY == 4
const Handoff p = plan_handoff(nt);
bool first = true;
for (job = p.first; job < nt * Dn;) {
  const int next = job + (job < p.extra ? p.free : p.workers);
  project_tile<true, true, true, 256, true, true>(a, job, sm, next, first);
  __syncthreads();
  first = false;
  job = next;
}
for (int combine_id = blockIdx.x;
     combine_id < (a.tokens * 16 + gridDim.x - 1) / gridDim.x * gridDim.x;
     combine_id += gridDim.x) {
  const int consumer = combine_id;
  if (consumer >= a.tokens * 16)
    continue;
  constexpr int Words = 2, kOutputChunks = 64, Cols = 2 * Words * kOutputChunks,
                Stripes = H / Cols;
  const int token = consumer / Stripes, stripe = consumer % Stripes;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
            col = stripe * Cols + 2 * Words * threadIdx.x;
  auto *local = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-1];
  static_assert(
      (Stripes % kColumnGroups == 0 || kColumnGroups % Stripes == 0) &&
      16 + kColumnGroups * R <= 2 * RETURN_JOBS);
  constexpr int kParts = kColumnGroups > Stripes ? kColumnGroups / Stripes : 1;
  static_assert(kParts * R <= 32);
  const int group_id = (stripe * kColumnGroups) / Stripes;
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  bool active[TOP];
  float ws[TOP];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
    ws[j] = a.weights[token * TOP + j];
  }
  auto *tagged_words = local + 2 * RETURN_JOBS + begin / 2;
  U32 data[TOP][Words];
  bool remaining_slots;
  do {
    remaining_slots = false;
#pragma unroll
    for (int j = 0; j < TOP; j++) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        uint64_t word = PeerAtomic(tagged_words[512 * j + w])
                            .load(hggc::memory_order_relaxed);
        remaining_slots |= active[j] && !(word >> 32);
        data[j][w] = U32(word);
      }
    }
  } while (remaining_slots);
#pragma unroll
  for (int j = 0; j < TOP; j++) {
#pragma unroll
    for (int w = 0; w < Words; w++)
      PeerAtomic(tagged_words[512 * j + w])
          .store(0, hggc::memory_order_relaxed);
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
      }
    }
  }
  U32 packed_output[Words];
#pragma unroll
  for (int w = 0; w < Words; w++) {
    const auto lo = TS_PPU_FLOAT2BF16(even[w]), hi = TS_PPU_FLOAT2BF16(odd[w]);
    packed_output[w] =
        U32(TS_PPU_BF16_AS_USHORT(lo)) | (U32(TS_PPU_BF16_AS_USHORT(hi)) << 16);
  }
#pragma unroll
  for (int i = 0; i < Words; i += 2) {
    const int x = col + 2 * i;
    const int real = (x & ~31) | ((x & 24) >> 1) | ((x & 4) << 2) | (x & 3);
    BF *output_ptr = a.out + token * H + real;
    __builtin_memcpy(output_ptr, packed_output + i, Words == 1 ? 4 : 8);
  }
  __syncwarp();
#elif TS_RANKS == 8 && TS_CAPACITY == 8
const U32 return_tag =
    1u + (U32(reinterpret_cast<const uint64_t *>(a.recv)[-2]) & 0x7fffu);
const Handoff p = plan_handoff(nt);
bool first = true;
for (job = p.first; job < nt * Dn;) {
  const int next = job + (job < p.extra ? p.free : p.workers);
  project_tile<true, true, true, 256, true, true>(a, job, sm, next, first,
                                                  return_tag);
  __syncthreads();
  first = false;
  job = next;
}
if (!blockIdx.x && !threadIdx.x)
  reinterpret_cast<uint64_t *>(a.recv)[-1] =
      reinterpret_cast<const uint64_t *>(a.recv)[-2];
constexpr int Words = 4, kCombineCells = 3, kCombineSlots = 5;
constexpr int kCombineCols = 32 * 2 * Words, kCombineStripes = H / kCombineCols;
static_assert(TOP == 10 && H == 4096 && 1024 % kCombineCols == 0);
const bool full_sweep = return_tag == 1u;
constexpr int PlaneWords = kCapacity * TOP * (H / 8);
__shared__ float slot_prefix[2 * Words][32];
auto *return_window = reinterpret_cast<uint64_t *>(
    reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
for (int stripe_id =
         (int(blockIdx.x) + int(gridDim.x) - (nt * 32 % int(gridDim.x))) %
         int(gridDim.x);
     stripe_id < (full_sweep ? kCapacity : a.tokens) * kCombineStripes;
     stripe_id += int(gridDim.x)) {
  const int token = stripe_id / kCombineStripes,
            stripe = stripe_id % kCombineStripes;
  const int lane = int(threadIdx.x) % 32, warp = int(threadIdx.x) / 32;
  const int col = stripe * kCombineCols + 2 * Words * lane;
  const int word_base = warp * kCombineSlots;
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) +
                    word_base * 1024 + col % 1024;
  auto *return_words = return_window + 2 * RETURN_JOBS + begin / 8;
  if (token < a.tokens) {
    float even[Words] = {}, odd[Words] = {};
    bool active[kCombineSlots];
    float ws[kCombineSlots];
    U32 data[kCombineSlots][Words];
#pragma unroll
    for (int j = 0; j < kCombineSlots; j++) {
      active[j] = uint64_t(a.ids[token * TOP + word_base + j]) < E * R;
      ws[j] = a.weights[token * TOP + word_base + j];
    }
    bool pending_groups;
    do {
      pending_groups = false;
#pragma unroll
      for (int j = 0; j < kCombineSlots; j++) {
        const uint64_t low_word =
            PeerAtomic(return_words[j * 128]).load(hggc::memory_order_relaxed);
        const uint64_t high_word =
            PeerAtomic(return_words[j * 128 + PlaneWords])
                .load(hggc::memory_order_relaxed);
        const uint64_t packed_pair =
            PeerAtomic(return_words[j * 128 + 2 * PlaneWords])
                .load(hggc::memory_order_relaxed);
        const bool missing = (U32(low_word >> 48) != return_tag) |
                             (U32(high_word >> 48) != return_tag) |
                             (U32(packed_pair >> 48) != return_tag);
        data[j][0] = U32(low_word);
        data[j][1] = U32(high_word);
        data[j][2] = U32(packed_pair);
        data[j][3] =
            (U32(low_word >> 32) & 65535u) | (U32(high_word >> 32) << 16);
        pending_groups |= active[j] && missing;
      }
    } while (pending_groups);
#pragma unroll
    for (int iteration = 0; iteration < 2; iteration++) {
      if (warp == iteration) {
        if (iteration == 1) {
#pragma unroll
          for (int w = 0; w < Words; w++) {
            even[w] = slot_prefix[2 * w][lane];
            odd[w] = slot_prefix[2 * w + 1][lane];
          }
        }
#pragma unroll
        for (int j = 0; j < kCombineSlots; j++) {
          if (active[j]) {
#pragma unroll
            for (int w = 0; w < Words; w++) {
              even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
              odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
            }
          }
        }
        if (iteration == 0) {
#pragma unroll
          for (int w = 0; w < Words; w++) {
            slot_prefix[2 * w][lane] = even[w];
            slot_prefix[2 * w + 1][lane] = odd[w];
          }
        } else {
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
      }
      __syncthreads();
    }
  }
  if (full_sweep) {
#pragma unroll
    for (int j = 0; j < kCombineSlots; j++) {
#pragma unroll
      for (int w = 0; w < kCombineCells; w++)
        PeerAtomic(return_words[128 * j + w * PlaneWords])
            .store(0, hggc::memory_order_relaxed);
    }
  }
#elif TS_RANKS == 8 && TS_CAPACITY == 16
const Handoff p = plan_handoff(nt);
bool first = true;
for (job = p.first; job < nt * Dn;) {
  const int next = job + (job < p.extra ? p.free : p.workers);
  project_tile<true, true, true, 256, true, true>(a, job, sm, next, first);
  __syncthreads();
  first = false;
  job = next;
}
if constexpr (true) {
  if (threadIdx.x < 32) {
    constexpr int kGroups = 2, Pitch = R * kCapacity * TOP >= 2 * 16 ? 16 : 1;
    const int lane = threadIdx.x;
    const int g = blockIdx.x % kGroups;
    const int need = (gridDim.x + kGroups - 1 - g) / kGroups;
    int last = 0;
    if (!lane) {
      auto count = hggc::atomic_ref<int, hggc::thread_scope_device>(
          a.row_slot[g * Pitch]);
      last = count.fetch_add(1, hggc::memory_order_acq_rel) == need - 1;
    }
    last = __shfl_sync(0xffffffffu, last, 0);
    __syncwarp();
    if (last && lane < R) {
      const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
      PeerAtomic(peer_address(a, lane)[16 + g * R + a.rank])
          .store(epoch, hggc::memory_order_release);
      if (!g && !lane)
        reinterpret_cast<uint64_t *>(a.recv)[-1] = epoch;
    }
  }
}
__syncthreads();
if (!a.tokens && blockIdx.x < kColumnGroups && threadIdx.x < R) {
  auto *message_base = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  auto ready_token =
      PeerAtomic(message_base[16 + blockIdx.x * R + threadIdx.x]);
  const uint64_t current = reinterpret_cast<const uint64_t *>(a.recv)[-2];
  while (ready_token.load(hggc::memory_order_relaxed) != current) {
  }
  hggc::atomic_thread_fence(hggc::memory_order_acquire,
                            hggc::thread_scope_system);
}
for (int combine_id = blockIdx.x;
     combine_id < (a.tokens * 8 + gridDim.x - 1) / gridDim.x * gridDim.x;
     combine_id += gridDim.x) {
  const int consumer = combine_id;
  if (consumer >= a.tokens * 8)
    continue;
  constexpr int Words = 4, kOutputChunks = 64, Cols = 8 * kOutputChunks,
                Stripes = H / Cols;
  const int token = consumer / Stripes, stripe = consumer % Stripes;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32,
            col = stripe * Cols + 8 * threadIdx.x;
  auto *local = reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(a.recv) - 16 - peer_packet_offset(a.capacity));
  const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
  static_assert(Stripes % kColumnGroups == 0 &&
                16 + kColumnGroups * R <= 2 * RETURN_JOBS);
  const int group_id = stripe / (Stripes / kColumnGroups);
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  bool active[TOP];
  float ws[TOP];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    active[j] = uint64_t(a.ids[token * TOP + j]) < E * R;
    ws[j] = a.weights[token * TOP + j];
  }
  if (threadIdx.x < R) {
    auto src = PeerAtomic(local[16 + group_id * R + threadIdx.x]);
    while (src.load(hggc::memory_order_relaxed) != epoch) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
  __syncthreads();
  U32 data[TOP][4];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
      U32 *bits = data[j];
      asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3])
                   : "l"(values + begin + j * 1024)
                   : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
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
  __syncthreads();
#else
const int workers = int(gridDim.x), lane = int(blockIdx.x);
const int tail = (nt * Up) % workers, free = workers - tail;
const int excess = tail ? free * 3 : 0;
const int index = lane < tail ? free + lane : lane - tail;
bool first = true;
for (job = index + (lane < tail ? excess : 0); job < nt * Dn;) {
  const int next = job + (job < excess ? free : workers);
  project_tile<true, true, true, 256, true, true>(a, job, sm, next, first);
  __syncthreads();
  first = false;
  job = next;
}
if constexpr (true) {
  if (threadIdx.x < 32) {
    constexpr int kGroups = kColumnGroups,
                  Pitch = R * kCapacity * TOP >= 2 * 16 ? 16 : 1;
    static_assert(kColumnGroups * Pitch <= R * kCapacity * TOP);
    const int lane = threadIdx.x;
    const int g = blockIdx.x % kGroups;
    const int need = (gridDim.x + kGroups - 1 - g) / kGroups;
    int last = 0;
    if (!lane) {
      auto count = hggc::atomic_ref<int, hggc::thread_scope_device>(
          a.row_slot[g * Pitch]);
      last = count.fetch_add(1, hggc::memory_order_acq_rel) == need - 1;
    }
    last = __shfl_sync(0xffffffffu, last, 0);
    __syncwarp();
    if (last && lane < R) {
      const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
      PeerAtomic(peer_address(a, lane)[16 + g * R + a.rank])
          .store(epoch, hggc::memory_order_release);
    }
  }
}
if (!a.tokens) {
  if (blockIdx.x < kColumnGroups && threadIdx.x < R) {
    const uint64_t phase = reinterpret_cast<const uint64_t *>(a.recv)[-2];
    auto flag_cell =
        PeerAtomic(peer_address(a, a.rank)[16 + blockIdx.x * R + threadIdx.x]);
    while (flag_cell.load(hggc::memory_order_relaxed) != phase) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
  return;
}
constexpr int Words = 4, kOutputChunks = 64, Cols = 8 * kOutputChunks,
              Stripes = H / Cols, PerGroup = Stripes / kColumnGroups;
static_assert(Stripes % kColumnGroups == 0 &&
              16 + kColumnGroups * R <= 2 * RETURN_JOBS);
static_assert(E == 64 && R == 8 && H == 4096 && TOP == 10 &&
              kColumnGroups <= 8);
auto *local = reinterpret_cast<uint64_t *>(reinterpret_cast<char *>(a.recv) -
                                           16 - peer_packet_offset(a.capacity));
const uint64_t epoch = reinterpret_cast<const uint64_t *>(a.recv)[-2];
const int groupBlock = blockIdx.x % kColumnGroups;
const int laneBlock = blockIdx.x / kColumnGroups;
const int groupWorkers = gridDim.x / kColumnGroups;
const int groupTasks = a.tokens * PerGroup;
for (int task = laneBlock; task < groupTasks; task += groupWorkers) {
  const int token = task / PerGroup;
  const int stripe = groupBlock * PerGroup + task % PerGroup;
  const int col = stripe * Cols + 8 * threadIdx.x;
  const int group_id = groupBlock;
  const auto *values = reinterpret_cast<const BF *>(local + 2 * RETURN_JOBS);
  const int begin = token * TOP * H + (col / 1024) * (TOP * 1024) + col % 1024;
  float even[Words] = {}, odd[Words] = {};
  bool active[TOP];
  float ws[TOP];
  unsigned responsible = 0;
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    const uint64_t linear_id = uint64_t(a.ids[token * TOP + j]);
    active[j] = linear_id < E * R;
    ws[j] = a.weights[token * TOP + j];
    if (active[j])
      responsible |= 1u << (unsigned)(linear_id / E);
  }
  if (threadIdx.x < R && (responsible & (1u << threadIdx.x))) {
    auto src = PeerAtomic(local[16 + group_id * R + threadIdx.x]);
    while (src.load(hggc::memory_order_relaxed) != epoch) {
    }
    hggc::atomic_thread_fence(hggc::memory_order_acquire,
                              hggc::thread_scope_system);
  }
  __syncthreads();
  U32 data[TOP][4];
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
      U32 *bits = data[j];
      asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3])
                   : "l"(values + begin + j * 1024)
                   : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < TOP; j++) {
    if (active[j]) {
#pragma unroll
      for (int w = 0; w < Words; w++) {
        even[w] += __uint_as_float(data[j][w] << 16) * ws[j];
        odd[w] += __uint_as_float(data[j][w] & 0xffff0000u) * ws[j];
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
#endif
  }
}
#endif
