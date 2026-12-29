#pragma once
template <bool Planes>
__device__ __forceinline__ void encode_packet_route(Args args, int token,
                                                    int route, U32 *tail) {
  const int slot = token * TOP + route;
  const int expert = token < args.tokens ? int(args.ids[slot]) : -1;
  if constexpr (Planes) {
    static_assert(R * E < 65535);
    auto *ids =
        reinterpret_cast<uint16_t *>(packet_route_plane(args.send, token));
    ids[(token % DecodePacketTokens) * TOP + route] =
        unsigned(expert) < R * E ? expert : 65535u;
  } else {
    tail[ScaleWords + route] = expert;
    tail[ScaleWords + TOP + route] =
        token < args.tokens ? __float_as_uint(args.weights[slot]) : 0;
  }
}

template <int Shards, bool Planes>
__device__ __forceinline__ void encode_packet(Args a, int part, U32 *dst,
                                              U32 *tail) {
  const int token = part / Shards;
  const int shard = part % Shards;
  const int lane = threadIdx.x % 32;
  if (token < a.tokens) {
    for (int g = shard * (H / 32 / Shards) + threadIdx.x / 32;
         g < (shard + 1) * (H / 32 / Shards); g += blockDim.x / 32) {
      float v = TS_PPU_BF162FLOAT(a.x[token * H + g * 32 + lane]);
      BF scaled = __hmul(TS_PPU_FLOAT2BF16(__uint_as_float(warp_max(v))),
                         TS_PPU_FLOAT2BF16(1.0f / 6.0f));
      unsigned ex = (TS_PPU_BF16_AS_USHORT(scaled) + 127u) >> 7;
      quant_group(v, ex, packet_activation_group<Planes>(dst, g));
      if (!lane)
        reinterpret_cast<uint8_t *>(tail)[g] = ex;
    }
  }
  if (shard == 0 && threadIdx.x < TOP)
    encode_packet_route<Planes>(a, token, threadIdx.x, tail);
}

template <int Shards, bool Planes = false>
__device__ __forceinline__ void prepare_packet_part(Args a, int part) {
  const int token = part / Shards;
  int row = token;
  if (use_double_packets(a)) {
    // A fast rank can publish its next packet before a peer finishes
    // consuming the current one. The next dispatch still waits for
    // every peer, so the previous bank cannot be overwritten twice.
    const auto *local = reinterpret_cast<const uint64_t *>(a.peers[a.rank]);
    row += ((*local + 1) & 1) * a.capacity;
  }
  auto *dst =
      Planes ? packet_activation_plane(a.send, token) : a.send + row * STRIDE;
  auto *tail = Planes ? packet_tail_plane(a.send, token) : dst + PACKED;
  encode_packet<Shards, Planes>(a, part, dst, tail);
  if (a.peer_dispatch)
    __threadfence_system();
}

template <int Shards, bool Planes = false> __global__ void prepare(Args a) {
  if constexpr (Planes) {
    if (a.dma_dispatch == 2 && a.direct_fc2 && blockIdx.x == 0 &&
        threadIdx.x == 0)
      a.ordinal[0] = 0;
  }
  prepare_packet_part<Shards, Planes>(a, blockIdx.x);
}
