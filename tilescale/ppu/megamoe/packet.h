#pragma once
#if TS_DMA_CAPACITY
constexpr int NarrowTokens = TS_DMA_CAPACITY <= 64 ? TS_DMA_CAPACITY : 64;
constexpr int DecodePacketTokens = TS_DMA_CAPACITY > 64 ? TS_DMA_CAPACITY : 256;
#else
constexpr int NarrowTokens = 64, DecodePacketTokens = 256;
#endif
constexpr int ScaleWords = META - PACKED;
static_assert(TOP % 2 == 0);
constexpr int DecodePacketAlignmentWords = 4096 / sizeof(U32);
constexpr int DecodePacketLiveWords = DecodePacketTokens * (META + TOP / 2);
constexpr int DecodePacketWords =
    (DecodePacketLiveWords + DecodePacketAlignmentWords - 1) /
    DecodePacketAlignmentWords * DecodePacketAlignmentWords;
static_assert((PACKED * sizeof(U32)) % 128 == 0);
static_assert((ScaleWords * sizeof(U32)) % 16 == 0);
constexpr int PacketActivationBandValues = 256;
constexpr int PacketActivationBandBytes = PacketActivationBandValues / 2;
constexpr int PacketActivationBandWords =
    PacketActivationBandBytes / sizeof(U32);
static_assert(H % PacketActivationBandValues == 0);

template <class Word>
__device__ __forceinline__ Word *packet_activation_plane(Word *buffer,
                                                         int token) {
  return buffer + (token / DecodePacketTokens) * DecodePacketWords +
         (token % DecodePacketTokens) * PacketActivationBandWords;
}

template <bool Planes>
__device__ __forceinline__ uint8_t *packet_activation_group(U32 *first_band,
                                                            int group) {
  constexpr int GroupsPerBand = PacketActivationBandValues / 32;
  const int byte = Planes ? (group / GroupsPerBand * DecodePacketTokens *
                                 PacketActivationBandBytes +
                             group % GroupsPerBand * 16)
                          : group * 16;
  return reinterpret_cast<uint8_t *>(first_band) + byte;
}

template <class Word>
__device__ __forceinline__ Word *packet_tail_plane(Word *buffer, int token) {
  return buffer + (token / DecodePacketTokens) * DecodePacketWords +
         DecodePacketTokens * PACKED +
         (token % DecodePacketTokens) * ScaleWords;
}

template <class Word>
__device__ __forceinline__ Word *packet_route_plane(Word *buffer, int token) {
  return buffer + (token / DecodePacketTokens) * DecodePacketWords +
         DecodePacketTokens * META;
}
