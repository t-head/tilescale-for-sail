// SPDX-License-Identifier: MIT
// Adapted from t-head/sp-moe at 85adcbeb7677403936b63824e04c9edbe52ee962.
// Copyright (c) 2026 Alibaba Group
// Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// The full license is in LICENSES/sp-moe.txt.

namespace ts_meta {
template <class T> struct element;
template <class T> struct element<T *> {
  using type = T;
};
template <class T> using remove_pointer_t = typename element<T>::type;
struct true_type {
  static constexpr bool value = true;
};
struct false_type {
  static constexpr bool value = false;
};
constexpr int max(int a, int b) { return a > b ? a : b; }
} // namespace ts_meta
namespace ts_flash {

// Each N128 x K64 packet contains 4096 FP4 bytes and 64 delta bytes.
constexpr int64_t compact_expert_bytes(int n, int k) {
  const int64_t stripes = n / 128;
  return stripes * (k / 64) * (4096 + 64) + (stripes * 4 + 127) / 128 * 128;
}

struct FP8Options {
  uint32_t *retired;
  int64_t routes_offset;
  uint32_t *placement;
  float w1_inv_scale, w2_inv_scale;
  bool w1_compact, w2_compact, fast_math;
};
struct FP8Launch {
  using ReturnRow = uint32_t;
  struct Tile {
    int expert;
    int rows;
  };

  uint8_t *const *peers;
  uint8_t *grouped_x;
  float *grouped_sf;
  ReturnRow *return_rows;
  Tile *tiles;
  uint8_t *mid;
  float *mid_sf;
  const uint4 *w1;
  const uint4 *w2;
  const uint8_t *shared_x;
  const float *shared_x_sf;
  const uint4 *shared_w1;
  const float *shared_w1_sf;
  const uint4 *shared_w2;
  const float *shared_w2_sf;
  bf16 *shared_act;
  uint8_t *shared_mid;
  float *shared_mid_sf;
  bf16 *shared_out;
  bf16 *out;
  int *stats;
  const float *silu_table;
  uint32_t *route_counts;
  uint32_t *finished_first;
  uint32_t *tile_ready;
  uint32_t *role_meta;
  const bf16 *input;
  const int64_t *topk_idx;
  const float *topk_weights;
  int64_t x_offset, sf_offset, return_offset;
  int rank, ranks, capacity, tokens;
  FP8Options options;
  float clamp;
};

using Launch = FP8Launch;
using Tile = Launch::Tile;
using ReturnRow = Launch::ReturnRow;

constexpr int H = 5120, I = 2304, Experts = 384, TopK = 6, MaxRanks = 16;
// Pack (owner, route slot) in 32 bits for scalarized bulk return scatter.
constexpr int ReturnPeerShift = 26;
constexpr uint32_t ReturnSlotMask = (1u << ReturnPeerShift) - 1;
static_assert(MaxRanks <= (1 << (32 - ReturnPeerShift)));
constexpr int TileM = 16;

// Reserve four words per peer for the 16-byte ICN mapping probe. The
// W4A8 routing lists occupy their own double-buffered peer region.
struct Header {
  uint32_t arrivals[2][MaxRanks];
  uint32_t outputs_ready[MaxRanks];
  uint32_t reserved[MaxRanks];
};

__device__ __forceinline__ Header &header(const Launch &p, int rank) {
  return *reinterpret_cast<Header *>(p.peers[rank]);
}

__device__ __forceinline__ ReturnRow encode_return_row(int owner, int slot) {
  return (uint32_t(owner) << ReturnPeerShift) | uint32_t(slot);
}

// Compact dispatch elects one publisher per grid. Both dispatch paths
// publish metadata when the routing tables are ready for this epoch.
struct Queues {
  uint32_t start, arrived, tiles, metadata;
  uint32_t w1_ticket, ready, se_gate_done[1], se_quant_done[1], pull;
};
static_assert(sizeof(Queues) <= 32 * sizeof(uint32_t));

__device__ __forceinline__ Queues &queues(const Launch &p) {
  return *reinterpret_cast<Queues *>(p.role_meta);
}

constexpr int CompactRanks = MaxRanks, CompactExperts = Experts / CompactRanks;
// Split 65..96 live rows across two M48 projections at the M64 pitch.
constexpr int Short = 48;
__device__ __forceinline__ int short_start(int count) {
  return count > 64 && count <= 2 * Short ? 0 : count;
}
} // namespace ts_flash
