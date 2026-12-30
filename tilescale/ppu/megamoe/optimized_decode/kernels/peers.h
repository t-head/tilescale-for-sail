#pragma once

// Addressing the IPC window. The return area precedes the epoch counters and
// the input inbox.

using PeerAtomic = hggc::atomic_ref<uint64_t, hggc::thread_scope_system>;

__device__ __forceinline__ uint64_t *peer_address(const Args &a, int rank) {
#if TS_RANKS == 8 && TS_CAPACITY == 8
  uint64_t peer_base = a.inline_peers[0];
#pragma unroll
  for (int j = 1; j < R; j++)
    peer_base = rank == j ? a.inline_peers[j] : peer_base;
  return reinterpret_cast<uint64_t *>(peer_base);
#else
  return reinterpret_cast<uint64_t *>(a.peers[rank]);
#endif
}

__device__ __host__ __forceinline__ int peer_packet_offset(int capacity) {
#if (TS_RANKS == 4 && TS_CAPACITY == 4) || (TS_RANKS == 8 && TS_CAPACITY == 8)
  return 2 * RETURN_JOBS * sizeof(uint64_t) +
         TOP * capacity * (H / 8) * 3 * sizeof(uint64_t);
#elif (TS_RANKS == 4 && TS_CAPACITY <= 2) || (TS_RANKS == 8 && TS_CAPACITY <= 4)
  return 2 * RETURN_JOBS * sizeof(uint64_t) + TOP * capacity * H * sizeof(U32);
#else
  return 2 * RETURN_JOBS * sizeof(uint64_t) +
         (2 * R > TOP ? 2 * R : TOP) * capacity * H * sizeof(BF);
#endif
}

__device__ __forceinline__ uint64_t *packet_header(const Args &a, int rank) {
  auto *base = reinterpret_cast<char *>(peer_address(a, rank));
  return reinterpret_cast<uint64_t *>(base + peer_packet_offset(a.capacity));
}
template <int SelectB = 0>

__device__ __forceinline__ void mma(float (&d)[8], const U32 (&a)[4],
                                    const U32 (&b)[4], U32 sa, U32 sb) {
  asm("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},{%12,%13,%14,%15},"
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17},%18,%19,0;"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]),
        "+r"(d[6]), "+r"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(b[2]), "r"(b[3]), "r"(sa), "r"(sb), "r"(0u), "r"(U32(SelectB)));
}
