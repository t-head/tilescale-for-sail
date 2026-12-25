#pragma once
__global__ void layout(Args a) {
  int e = threadIdx.x;
  if (e >= E)
    return;
  if (e == 0 && a.direct_fc2) {
    // The collective consumed this rank's input after its previous return.
    // Keep the same epoch protocol as peer dispatch for the output window.
    auto *peer = reinterpret_cast<char *>(a.peers[a.rank]);
    ++*reinterpret_cast<uint64_t *>(peer + peer_packet_offset(a.capacity));
  }
  int first = 0;
  for (int j = 0; j < e; ++j) {
    first += (a.counts[j] + 15) / 16;
  }
  int n = a.counts[e], end = first + (n + 15) / 16;
  a.offset[e] = first;
  if (e == E - 1)
    a.offset[E] = end;
  if (a.taken)
    a.taken[e] += n;
  for (int tile = first; tile < end; ++tile) {
    const int rows = min(16, n - (tile - first) * 16);
    a.tiles[tile] = a.direct_fc2 ? e | (rows << 8) : e;
  }
  for (int row = first * 16 + n; row < end * 16; ++row) {
    a.row_token[row] = 0;
    if (a.direct_fc2)
      a.source_slot[row] = -1;
  }
}

__global__ void scatter_indices(Args a) {
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= R * a.capacity * TOP)
    return;
  int n = a.ordinal[slot];
  int token = slot / TOP;
  if (n >= 0) {
    int e = int(a.recv[token * STRIDE + META + slot % TOP]) - a.rank * E;
    n += 16 * a.offset[e];
    a.row_token[n] = token;
    if (a.direct_fc2)
      a.source_slot[n] = slot;
  }
  a.row_slot[slot] = n;
}
