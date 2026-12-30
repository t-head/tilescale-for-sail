// SPDX-License-Identifier: MIT
// EP16 work queues and stream roles for TileLang. The scratch allocation
// is tile-local. The grouped rows are never recycled during this invocation.
namespace ts_flash {

using Router = TileGeometry;
using Dense = SharedGeometry<128, 128, 4, 3, 1>;
static_assert(Router::Threads == 128 && Router::Bytes <= 42496);
static_assert(Dense::Threads == 128 && Dense::Bytes <= 49152);

__device__ __forceinline__ void consume(const Launch &p, uint8_t *data,
                                        int lead, int role) {
  trace_unit(p, role);
  auto &q = queues(p);
  __shared__ int count;
  __shared__ uint32_t ticket;
  __shared__ int last;
  if (!threadIdx.x) {
    wait_for(&q.metadata, next_epoch(p));
    count = int(isa::load_bypass(&q.tiles));
  }
  __syncthreads();
  constexpr int UP = 2 * I / 256, DOWN = H / 256;
  const int warm = min(lead, count);
  const int first = warm * UP;
  const int tail = first + (count - warm) * (UP + DOWN);
  const int end = count * (UP + DOWN);
  // Each tile's W1 work is issued before its first W2 ticket.
  // A W2 warp can prefetch its own weights as the last W1 column
  // reduces the row max and requantizes the activation in place.
  for (;;) {
    if (!threadIdx.x)
      ticket = atomicAdd(&q.w1_ticket, 1u);
    __syncthreads();
    const int job = int(ticket);
    if (job >= end)
      break;
    int idx, col;
    bool up;
    if (job < first) {
      up = true;
      idx = job / UP;
      col = job % UP;
    } else if (job < tail) {
      int f = (job - first) % (UP + DOWN);
      up = f < UP;
      idx = (job - first) / (UP + DOWN) + (up ? warm : 0);
      col = up ? f : f - UP;
    } else {
      up = false;
      idx = count - warm + (job - tail) / DOWN;
      col = (job - tail) % DOWN;
    }
    Tile tile{isa::load_bypass(&p.tiles[idx].expert),
              isa::load_bypass(&p.tiles[idx].rows)};
    if (up) {
      if (tile.rows <= 48)
        project_tile<true, 48>(p, idx, col, tile, data);
      else
        project_tile<true, 64>(p, idx, col, tile, data);
      isa::wait_stores();
      __syncthreads();
      if (!threadIdx.x) {
        last = arrive(p.options.retired + idx) == UP - 1;
        if (last && p.options.placement)
          atomicAdd(&q.ready, 1u);
      }
      __syncthreads();
      if (last) {
        for (int j = threadIdx.x / 32; j < tile.rows; j += 4) {
          int row = idx * 64 + j;
          uint8_t *dst = p.mid + int64_t(row) * I * 2;
          quantize_row<false>((const bf16 *)dst, dst, p.mid_sf + row,
                              p.options.fast_math);
        }
        isa::wait_stores();
        __syncthreads();
        if (!threadIdx.x)
          isa::release_device(p.finished_first + idx, 1u);
      }
    } else {
      if (tile.rows <= 48)
        project_tile<false, 48>(p, idx, col, tile, data);
      else
        project_tile<false, 64>(p, idx, col, tile, data);
      if (p.options.placement && !threadIdx.x &&
          isa::load_bypass(&q.ready) < count)
        atomicOr(p.options.placement + 21, 1u);
    }
  }
  isa::wait_remote_stores();
  __syncwarp();
  if (threadIdx.x % 32 == 0)
    isa::fence_system_uncached();
}

// Each CTA owns a column stripe. Gate and down work share the same
// window. The final producer issues the release for the FP8 payload.
__device__ __forceinline__ void shared_gate(const Launch &p, uint8_t *data) {
  trace_unit(p, 3);
  int tiles = (p.tokens + 127) / 128;
  for (int j = blockIdx.x; j < tiles * 36; j += gridDim.x) {
    run_shared_tile<true, 128, Dense::SharedGate, 1>(p, j / 36, j % 36, 1,
                                                     data);
    isa::wait_stores();
    __syncthreads();
  }
}

__device__ __forceinline__ void shared_quant(const Launch &p) {
  for (int row = 4 * blockIdx.x + threadIdx.x / 32; row < p.tokens;
       row += gridDim.x * 4)
    quantize_row<true>(p.shared_act + row * I, p.shared_mid + row * I,
                       p.shared_mid_sf + row);
  isa::wait_stores();
}

__device__ __forceinline__ void shared_down(const Launch &p, uint8_t *data,
                                            const uint32_t *ready, int n) {
  int tiles = (p.tokens + 127) / 128;
  for (int j = blockIdx.x; j < tiles * 40; j += gridDim.x) {
    run_shared_tile<false, 128, Dense::SharedDown, 1>(p, j / 40, j % 40, 1,
                                                      data, ready, n);
    __syncthreads();
  }
}

__device__ __forceinline__ void joined_shared(const Launch &p, uint8_t *data) {
  auto &q = queues(p);
  shared_gate(p, data);
  if (!threadIdx.x)
    arrive(q.se_gate_done);
  __syncthreads();
  if (!threadIdx.x)
    wait_for(q.se_gate_done, gridDim.x);
  __syncthreads();
  shared_quant(p);
  __syncthreads();
  if (!threadIdx.x)
    arrive(q.se_quant_done);
  __syncthreads();
  shared_down(p, data, q.se_quant_done, gridDim.x);
}

__device__ __forceinline__ void finish(const Launch &p) {
  trace_unit(p, 2);
  auto &q = queues(p);
  auto epoch = isa::load_bypass(&q.metadata);
  const int lane = int(threadIdx.x) - 288;
  if (lane >= 0) {
    bool owner = lane == 0 && atomicExch(&q.start, 0u) == epoch;
    if (__ballot_sync(0xffffffffu, owner)) {
      if (lane < 2)
        p.route_counts[lane] = 0;
      if (!lane)
        q.se_gate_done[0] = q.se_quant_done[0] = 0;
      if (lane < 16)
        comm::publish_epoch(header(p, lane).outputs_ready + p.rank, epoch);
    }
  }
  combine_bulk_role<320, true>(p, epoch);
}

} // namespace ts_flash
