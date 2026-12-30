#pragma once

// Map logical experts to physical ranks. These constants must agree with the
// static layout in weights.py.

#if TS_RANKS == 4 && TS_CAPACITY == 1
constexpr int kCapacity = 1, kTileRows = 8, kExpertBlock = 2;
constexpr int kPayloadOffset = R * kCapacity * 40;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 4 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= 2 * R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = 1u * g + 1u * (g >> 2) + 0u * g * g;
  return int((q + rot) & (R - 1));
}
#elif TS_RANKS == 4 && TS_CAPACITY == 2
constexpr int kCapacity = 2, kTileRows = 8, kExpertBlock = 4;
constexpr int kPayloadOffset = R * kCapacity * 40;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 4 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= 2 * R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = 0u * g + 1u * (g >> 3) + 0u * g * g;
  return int((q + rot) & (R - 1));
}
#elif TS_RANKS == 4 && TS_CAPACITY == 4
constexpr int kCapacity = 4, kTileRows = 8, kExpertBlock = 2;
constexpr int kPayloadOffset = R * kCapacity * 40;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 4 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= 2 * R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = 3u * g + 1u * (g >> 1) + 0u * g * g;
  return int((q ^ rot) & (R - 1));
}
#elif TS_RANKS == 4 && TS_CAPACITY == 8
constexpr int kCapacity = 8, kTileRows = 8, kExpertBlock = 4;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 4 + 31) / 32) * 32 - 4;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 4 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = 0u * g + 1u * (g >> 3) + 0u * g * g;
  return int((q + rot) & (R - 1));
}
#elif TS_RANKS == 4 && TS_CAPACITY == 16
constexpr int kCapacity = 16, kTileRows = 12, kExpertBlock = 128;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 4 + 31) / 32) * 32 - 4;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 4 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  return int((id / kExpertBlock) % R);
}
#elif TS_RANKS == 4 && TS_CAPACITY == 32
constexpr int kCapacity = 32, kTileRows = 12, kExpertBlock = 128;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 4 + 31) / 32) * 32 - 4;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 4 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  return int((id / kExpertBlock) % R);
}
#elif TS_RANKS == 4 && TS_CAPACITY == 64
constexpr int kCapacity = 64, kTileRows = 14, kExpertBlock = E;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 4 + 31) / 32) * 32 - 4;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 4 && R * E == 512);
static_assert(kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) { return int(id / E); }
#elif TS_RANKS == 4 && TS_CAPACITY == 128
constexpr int kCapacity = 128, kTileRows = 32, kExpertBlock = E;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 4 + 31) / 32) * 32 - 4;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 4 && R * E == 512);
static_assert(kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) { return int(id / E); }
#elif TS_RANKS == 8 && TS_CAPACITY == 1
constexpr int kCapacity = 1, kTileRows = 8, kExpertBlock = 1;
constexpr int kPayloadOffset = R * kCapacity * 40;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 8 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= 2 * R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = (442u * g + 32u) >> 7;
  return int((q + rot) & (R - 1));
}
#elif TS_RANKS == 8 && TS_CAPACITY == 2
constexpr int kCapacity = 2, kTileRows = 8, kExpertBlock = 1;
constexpr int kPayloadOffset = R * kCapacity * 40;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 8 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= 2 * R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = 2u * g + 4u * (g >> 4) + 1u * g * g;
  return int((q + rot) & (R - 1));
}
#elif TS_RANKS == 8 && TS_CAPACITY == 4
constexpr int kCapacity = 4, kTileRows = 8, kExpertBlock = 1;
constexpr int kPayloadOffset = R * kCapacity * 40;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 8 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= 2 * R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = 3u * g + 7u * (g >> 4) + 3u * g * g;
  return int((q ^ rot) & (R - 1));
}
#elif TS_RANKS == 8 && TS_CAPACITY == 8
constexpr int kCapacity = 8, kTileRows = 8, kExpertBlock = 1;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 12 + 31) / 32) * 32 - 4;
constexpr int kInboxOffset = (kPayloadOffset - 12 * R * kCapacity) / 2;
static_assert(kInboxOffset == 14 &&
              kPayloadOffset == 2 * (kInboxOffset + 6 * R * kCapacity));
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 8 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= 2 * R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = 3u * g + 4u * (g >> 4) + 0u * g * g;
  return int((q + rot) & (R - 1));
}
#elif TS_RANKS == 8 && TS_CAPACITY == 16
constexpr int kCapacity = 16, kTileRows = 12, kExpertBlock = 1;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 6 + 31) / 32) * 32 - 4;
constexpr int kInboxOffset = (kPayloadOffset - 6 * R * kCapacity) / 2;
static_assert(kInboxOffset == 14 &&
              kPayloadOffset == 2 * (kInboxOffset + 3 * R * kCapacity));
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 8 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  const unsigned q = id / kExpertBlock, g = q / R;
  const unsigned rot = (335u * g + 250u) >> 8;
  return int((q ^ rot) & (R - 1));
}
#elif TS_RANKS == 8 && TS_CAPACITY == 32
constexpr int kCapacity = 32, kTileRows = 12, kExpertBlock = 64;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 4 + 31) / 32) * 32 - 4;
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 8 && R * E == 512);
static_assert(DECODE_COLS == 128 && DECODE_ROWS == 16 && DECODE_K == 256);
static_assert(E % kExpertBlock == 0 &&
              kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) {
  return int((id / kExpertBlock) % R);
}
#elif TS_RANKS == 8 && TS_CAPACITY == 64
constexpr int kCapacity = 64, kTileRows = 24, kExpertBlock = E;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 6 + 31) / 32) * 32 - 4;
constexpr int kInboxOffset = (kPayloadOffset - 6 * R * kCapacity) / 2;
static_assert(kInboxOffset == 14 &&
              kPayloadOffset == 2 * (kInboxOffset + 3 * R * kCapacity));
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 8 && R * E == 512);
static_assert(kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) { return int(id / E); }
#else
constexpr int kCapacity = 128, kTileRows = 32, kExpertBlock = E;
constexpr int kPayloadOffset = ((4 + R * kCapacity * 6 + 31) / 32) * 32 - 4;
constexpr int kInboxOffset = (kPayloadOffset - 6 * R * kCapacity) / 2;
static_assert(kInboxOffset == 14 &&
              kPayloadOffset == 2 * (kInboxOffset + 3 * R * kCapacity));
static_assert(H == 4096 && I == 1024 && TOP == 10 && R == 8 && R * E == 512);
static_assert(kPayloadOffset <= R * kCapacity * (STRIDE - META));
__device__ __forceinline__ int expert_owner(unsigned id) { return int(id / E); }
#endif
