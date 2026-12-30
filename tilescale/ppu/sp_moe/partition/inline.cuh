// SPDX-License-Identifier: MIT
// The last 40 resident CTAs of the compute partition own one shared
// expert. They rejoin the routed queue immediately after their last W2.
namespace ts_flash {
__device__ __forceinline__ void
inline_ptpc(void *sm, int col, void *barrier, uint64_t trace, uint64_t input,
            uint64_t sf, uint64_t up, uint64_t up_sf, uint64_t down,
            uint64_t down_sf, uint64_t act, uint64_t mid, uint64_t ms,
            uint64_t result, uint64_t table) {
  using G = SharedGeometry<160, 128, 5, 3, 1>;
  auto *data = static_cast<uint8_t *>(sm);
  auto *counters = static_cast<uint32_t *>(barrier);
  Launch p{};
  p.tokens = 160;
  p.clamp = 10.f;
  p.shared_x = (const uint8_t *)input;
  p.shared_x_sf = (const float *)sf;
  p.shared_w1 = (const uint4 *)up;
  p.shared_w1_sf = (const float *)up_sf;
  p.shared_w2 = (const uint4 *)down;
  p.shared_w2_sf = (const float *)down_sf;
  p.shared_act = (bf16 *)act;
  p.shared_mid = (uint8_t *)mid;
  p.shared_mid_sf = (float *)ms;
  p.shared_out = (bf16 *)result;
  p.silu_table = (const float *)table;
  if (trace && !threadIdx.x) {
    unsigned cu = isa::unit_id();
    if (cu < 128)
      atomicOr(reinterpret_cast<unsigned *>(trace) + 12 + cu / 32,
               1u << (cu % 32));
  }
  constexpr int team = 40;
  if (col < 36) {
    run_shared_tile<true, 160, G::SharedGate, 1>(p, 0, col, 1, data);
    isa::wait_stores();
    __syncthreads();
  }
  if (!threadIdx.x) {
    isa::fetch_add_device(counters, 1);
    while (isa::load_bypass(counters) != team)
      isa::pause();
    (void)isa::acquire_device(counters);
  }
  __syncthreads();
  for (int row = 4 * col + int(threadIdx.x) / 32; row < 160; row += 4 * team)
    quantize_row<true>(p.shared_act + row * I, p.shared_mid + row * I,
                       p.shared_mid_sf + row);
  isa::wait_stores();
  __syncthreads();
  if (!threadIdx.x) {
    isa::fetch_add_device(counters + 1, 1);
    while (isa::load_bypass(counters + 1) != team)
      isa::pause();
    (void)isa::acquire_device(counters + 1);
  }
  __syncthreads();
  {
    run_shared_tile<false, 160, G::SharedDown, 1>(p, 0, col, 1, data,
                                                  counters + 1, team);
    __syncthreads();
  }
  if constexpr (!TS_NATURAL) {
    if (!threadIdx.x && isa::fetch_add_device(counters + 2, 1) == team - 1) {
      counters[0] = 0;
      counters[1] = 0;
      counters[2] = 0;
    }
    __syncthreads();
  }
}
} // namespace ts_flash
