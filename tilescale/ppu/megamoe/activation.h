#pragma once
__global__ void activate(Args a) {
  int total = a.offset[E] * 16 * (I / 32);
  int lane = threadIdx.x % 32;
  for (int group = blockIdx.x * WARPS + threadIdx.x / 32; group < total;
       group += gridDim.x * WARPS) {
    int pos = group * 32 + lane;
    float g = fminf(TS_CLAMP, a.fc1[2 * pos]),
          u = fminf(TS_CLAMP, fmaxf(-TS_CLAMP, a.fc1[2 * pos + 1]));
    float v = g / (1.f + __expf(-g)) * u;
    U32 peak = warp_max(v);
    // UE8M0 rounds the group maximum divided by six up to a power of two.
    U32 ex = ((max(peak, 0x2edbe6ffu) - 0x01400000u) + 0x007fffffu) >> 23;
    quant_group(v, ex, reinterpret_cast<uint8_t *>(a.act) + group * 16);
    if (!lane)
      reinterpret_cast<uint8_t *>(a.asc)[group] = ex;
  }
}

__device__ __forceinline__ float token_partial(const Args &a, int token,
                                               int col) {
  float sum = 0;
#pragma unroll
  for (int j = 0; j < TOP; ++j) {
    int row = a.row_slot[token * TOP + j];
    if (row >= 0) {
      sum += TS_PPU_BF162FLOAT(a.fc2[row * H + col]) *
             __uint_as_float(a.recv[token * STRIDE + META + TOP + j]);
    }
  }
  return sum;
}

__global__ void combine(Args a) {
  int token = blockIdx.x;
  for (int col = threadIdx.x; col < H; col += blockDim.x) {
    a.partial[token * H + col] = token_partial(a, token, col);
  }
}
