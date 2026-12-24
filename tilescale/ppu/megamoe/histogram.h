#pragma once
__global__ void histogram(Args a) {
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= R * a.capacity * TOP)
    return;
  int e = int(a.recv[(slot / TOP) * STRIDE + META + slot % TOP]) - a.rank * E;
  a.ordinal[slot] = unsigned(e) < E ? atomicAdd(a.counts + e, 1) : -1;
}
