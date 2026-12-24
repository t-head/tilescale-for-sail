#pragma once
// Row packets use a single input and return window per rank. The two
// header words are the local projection epoch and the DMA publication.
static_assert(R == 8 && TOP <= 2 * R && TS_TILE_ROWS);
__device__ __forceinline__ uint64_t *packet_header(const Args &a, int rank) {
  auto *base = reinterpret_cast<char *>(peer_address(a, rank));
  return reinterpret_cast<uint64_t *>(base + peer_packet_offset(a.capacity));
}

extern "C" int ep8_init_peer_return(void *address, int capacity,
                                    int header_bytes, hggcStream_t stream) {
  auto rc =
      hggcMemsetAsync(address, 0, 2 * RETURN_JOBS * sizeof(uint64_t), stream);
  if (rc != hggcSuccess)
    return rc;
  return hggcMemsetAsync(static_cast<char *>(address) +
                             peer_packet_offset(capacity),
                         0, header_bytes, stream);
}

template <bool Local> __global__ void route_packets(Args a) {
  const int source = Local ? a.rank : (a.rank + 1 + blockIdx.y) % R;
  if constexpr (!Local) {
    if (threadIdx.x == 0) {
      auto *header = packet_header(a, a.rank);
      const uint64_t epoch = header[0] + 1;
      // Any admitted CTA can publish. No occupancy-dependent barrier.
      PeerAtomic(header[1]).store(epoch, hggc::memory_order_release);
      auto ready = PeerAtomic(packet_header(a, source)[1]);
      while (ready.load(hggc::memory_order_acquire) < epoch) {
      }
    }
    __syncthreads();
  }
  const int pos = blockIdx.x * THREADS + threadIdx.x;
  if (pos >= a.capacity * TOP)
    return;
  const int slot = source * a.capacity * TOP + pos;
  const int expert =
      int(a.recv[(slot / TOP) * STRIDE + META + slot % TOP]) - a.rank * E;
  a.ordinal[slot] = unsigned(expert) < E ? atomicAdd(a.counts + expert, 1) : -1;
}

// The encoder's event also starts the seven peer streams. Process local
// routes concurrently, without polling an event from a later graph node.
extern "C" int ep8_route_pipelined(const Args *host, hggcStream_t stream) {
  auto rc = hggcMemsetAsync(host->counts, 0, E * sizeof(int), stream);
  if (rc != hggcSuccess)
    return rc;
  route_packets<true>
      <<<(host->capacity * TOP + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
          *host);
  return hggcGetLastError();
}

template <bool Down, int Rows> __global__ void project_to_peers(Args a) {
  constexpr int Stripes = (Down ? H : 2 * I) / DECODE_COLS;
  union Shared {
    DecodeStage<DECODE_K> single[2];
    DecodePairStage<DECODE_K> pair[2];
  };
  __shared__ Shared sm;
  const int jobs = a.offset[E] * Stripes;
  for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
    if constexpr (Rows == 32) {
      const int tile = job / Stripes, expert = a.tiles[tile] & 255;
      if ((tile - a.offset[expert]) % 2)
        continue;
      if (tile + 1 < a.offset[expert + 1]) {
        project_decode_pair_tile<Down, true, true, true, true>(a, job, sm.pair);
        __syncthreads();
        continue;
      }
    }
    project_decode_tile<Down, Down, true, DECODE_K, true, true>(a, job,
                                                                sm.single);
    __syncthreads();
  }
  // Each CTA sends coalesced BF16 vectors straight to uncompressed
  // (source rank, token, top-k slot) addresses while other CTAs compute.
  if constexpr (Down)
    __threadfence_system();
}

template <int Width> __global__ void reduce_slots(Args a) {
  constexpr int Stripes = H / Width;
  const int token = blockIdx.x / Stripes, stripe = blockIdx.x % Stripes;
  auto *local = peer_address(a, a.rank);
  const uint64_t epoch = packet_header(a, a.rank)[0];
  if (threadIdx.x == 0)
    PeerAtomic(*local).store(epoch, hggc::memory_order_release);
  // One CTA drains every producer, even on empty ranks. This prevents
  // replay from overwriting the previous input. Next epoch's dispatch
  // waits for all sources before any writer may reuse a return slot.
  if (blockIdx.x == 0) {
    if (threadIdx.x < R) {
      auto done = PeerAtomic(*peer_address(a, threadIdx.x));
      while (done.load(hggc::memory_order_acquire) < epoch) {
      }
    }
  } else if (token < a.tokens && threadIdx.x < TOP) {
    const uint64_t expert = a.ids[token * TOP + threadIdx.x];
    if (expert < R * E) {
      auto done = PeerAtomic(*peer_address(a, expert / E));
      while (done.load(hggc::memory_order_acquire) < epoch) {
      }
    }
  }
  if (token >= a.tokens)
    return;
  __syncthreads();
  if constexpr (Width == 1024)
    combine_return_vector(a, local, token, stripe);
  else
    combine_return_tile(a, local, token, stripe);
}
