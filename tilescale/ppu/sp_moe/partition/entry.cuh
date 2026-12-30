// SPDX-License-Identifier: MIT
// Scalar kernel arguments keep graph captures independent of mutable host
// descriptors.
template <int Role, int Order>
__device__ __forceinline__ void
ts_stage(int64_t const *peers, void *raw_state, void *memory, int rank,
         int tokens, uint64_t x, uint64_t ids, uint64_t scores, uint64_t out,
         uint64_t stats, uint64_t first, uint64_t second, int flags,
         int inverse_a, int inverse_b, int limit, uint64_t a, uint64_t sa,
         uint64_t mid, uint64_t sm, uint64_t queue, uint64_t rows,
         uint64_t credits, uint64_t trace, uint64_t dx, uint64_t ds,
         uint64_t dw1, uint64_t ds1, uint64_t dw2, uint64_t ds2, uint64_t act,
         uint64_t dm, uint64_t dms, uint64_t result, uint64_t lut, int lead,
         int capacity, int scales, int routes, int output, int padded) {
  using namespace ts_flash;
  auto *state = static_cast<uint32_t *>(raw_state);
  Launch p{};
  p.peers = (uint8_t *const *)peers;
  p.rank = rank;
  p.ranks = 16;
  p.tokens = tokens;
  p.capacity = capacity;
  p.x_offset = 16 * 256;
  p.sf_offset = scales;
  p.return_offset = output;
  p.options.routes_offset = routes;
  p.role_meta = state;
  p.route_counts = state + 32;
  p.input = (const bf16 *)x;
  p.topk_idx = (const int64_t *)ids;
  p.topk_weights = (const float *)scores;
  p.out = (bf16 *)out;
  p.stats = (int *)stats;
  p.w1 = (const uint4 *)first;
  p.w2 = (const uint4 *)second;
  p.options.w1_compact = flags & 1;
  p.options.w2_compact = flags & 2;
  p.options.fast_math = flags & 4;
  p.options.w1_inv_scale = __int_as_float(inverse_a);
  p.options.w2_inv_scale = __int_as_float(inverse_b);
  p.clamp = __int_as_float(limit);
  p.grouped_x = (uint8_t *)a;
  p.grouped_sf = (float *)sa;
  p.mid = (uint8_t *)mid;
  p.mid_sf = (float *)sm;
  p.tiles = (Tile *)queue;
  p.return_rows = (ReturnRow *)rows;
  p.tile_ready = (uint32_t *)credits;
  p.finished_first = p.tile_ready + padded / 64;
  p.options.retired = p.finished_first + padded / 64;
  p.options.placement = (uint32_t *)trace;
  p.shared_x = (const uint8_t *)dx;
  p.shared_x_sf = (const float *)ds;
  p.shared_w1 = (const uint4 *)dw1;
  p.shared_w1_sf = (const float *)ds1;
  p.shared_w2 = (const uint4 *)dw2;
  p.shared_w2_sf = (const float *)ds2;
  p.shared_act = (bf16 *)act;
  p.shared_mid = (uint8_t *)dm;
  p.shared_mid_sf = (float *)dms;
  p.shared_out = (bf16 *)result;
  p.silu_table = (const float *)lut;
  auto *data = (uint8_t *)memory;
  if constexpr (Role == 0 || Role == 9) {
    // The integrated M160 worker shares the compute partition with PTPC.
    // Keep its communication CTAs resident for projection refill. This
    // removes a second graph launch that can wait for the full compute grid.
    constexpr int Threads = Role == 9 ? 128 : 512;
    constexpr int Groups = Role == 9 ? 8 : 4;
    trace_unit(p, 0);
    auto &q = queues(p);
    compact_routes<Threads, Order == 2>(p, q);
    pull_tiles<64, Threads, Groups>(p, q, isa::load_bypass(&q.tiles));
    if constexpr (Role == 9) {
      __syncthreads();
      consume(p, data, lead, 4);
    }
  }
  if constexpr (Role == 1 || Role == 4)
    consume(p, data, lead, Role);
  if constexpr (Role == 2)
    finish(p);
  if constexpr (Role == 3)
    joined_shared(p, data);
}
