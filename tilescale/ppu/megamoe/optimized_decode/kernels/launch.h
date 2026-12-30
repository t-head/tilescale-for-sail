#pragma once

// Launch only grids covered by the selected profile. Communication shares the
// caller's stream with the projections.

extern "C" int ep8_init_peer_return(void *address, int capacity,
                                    int header_bytes, hggcStream_t stream) {
#if TS_RANKS == 8 && TS_CAPACITY == 8
  auto rc = hggcMemsetAsync(address, 0, peer_packet_offset(capacity), stream);
  if (rc != hggcSuccess)
    return rc;
  return hggcMemsetAsync(
      static_cast<char *>(address) + peer_packet_offset(capacity), 0,
      header_bytes + 8 * kInboxOffset + 48 * R * capacity, stream);
#elif TS_RANKS == 8 &&                                                         \
    (TS_CAPACITY == 16 || TS_CAPACITY == 64 || TS_CAPACITY == 128)
  auto rc =
      hggcMemsetAsync(address, 0, 2 * RETURN_JOBS * sizeof(uint64_t), stream);
  if (rc != hggcSuccess)
    return rc;
  return hggcMemsetAsync(
      static_cast<char *>(address) + peer_packet_offset(capacity), 0,
      header_bytes + 8 * kInboxOffset + 24 * R * capacity, stream);
#elif TS_CAPACITY <= 4
  auto rc = hggcMemsetAsync(address, 0, peer_packet_offset(capacity), stream);
  if (rc != hggcSuccess)
    return rc;
  return hggcMemsetAsync(static_cast<char *>(address) +
                             peer_packet_offset(capacity),
                         0, header_bytes + 160 * R * capacity, stream);
#else
  auto rc =
      hggcMemsetAsync(address, 0, 2 * RETURN_JOBS * sizeof(uint64_t), stream);
  if (rc != hggcSuccess)
    return rc;
  return hggcMemsetAsync(static_cast<char *>(address) +
                             peer_packet_offset(capacity),
                         0, header_bytes + 16 * R * capacity, stream);
#endif
}
extern "C" int ep8_prepare(const Args *host, hggcStream_t stream) {
  if (host->dma_dispatch == 5 &&
      (!host->tokens || reinterpret_cast<uintptr_t>(host->x) % 16 == 0)) {
#if TS_CAPACITY >= 64
#if TS_RANKS == 4 && TS_CAPACITY == 64
    dispatch_tokens<<<dim3(kCapacity, R / 4), 512, 0, stream>>>(*host);
#elif TS_RANKS == 4 && TS_CAPACITY == 128
    dispatch_tokens<<<dim3(kCapacity, R / 2), 512, 0, stream>>>(*host);
#elif TS_RANKS == 8 && TS_CAPACITY == 64
    int active = 0;
    auto rc = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, dispatch_tokens, 512, 0);
    if (rc != hggcSuccess)
      return rc;
    if (active <= 0)
      return hggcErrorInvalidConfiguration;
    const int n = active * 39 < kCapacity + 5 ? active * 39 : kCapacity + 5;
    if (n <= 5)
      return hggcErrorInvalidConfiguration;
    Args a = *host;
    void *args[] = {&a};
    rc = hggcLaunchCooperativeKernel(reinterpret_cast<void *>(dispatch_tokens),
                                     dim3(n), dim3(512), args, 0, stream);
    if (rc != hggcSuccess)
      return rc;
#else
    int active = 0;
    auto rc = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, dispatch_tokens, 512, 0);
    if (rc != hggcSuccess)
      return rc;
    if (active <= 0)
      return hggcErrorInvalidConfiguration;
    const int n = active * 39 < kCapacity + 12 ? active * 39 : kCapacity + 12;
    if (n <= 12)
      return hggcErrorInvalidConfiguration;
    Args a = *host;
    void *args[] = {&a};
    rc = hggcLaunchCooperativeKernel(reinterpret_cast<void *>(dispatch_tokens),
                                     dim3(n), dim3(512), args, 0, stream);
    if (rc != hggcSuccess)
      return rc;
#endif
    return hggcGetLastError();
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
    int active = 0;
    auto rc = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, dispatch_tokens, 512, 0);
    if (rc != hggcSuccess)
      return rc;
    if (active <= 0)
      return hggcErrorInvalidConfiguration;
#if TS_RANKS == 8 && TS_CAPACITY <= 16
    constexpr int n = kCapacity + kFirstPayloadBlock;
    static_assert(n <= 39);
    if (active * 39 < n)
      return hggcErrorInvalidConfiguration;
#else
    const int n = active * 39 < kCapacity + 1 ? active * 39 : kCapacity + 1;
#endif
    Args a = *host;
    void *args[] = {&a};
    rc = hggcLaunchCooperativeKernel(reinterpret_cast<void *>(dispatch_tokens),
                                     dim3(n), dim3(512), args, 0, stream);
    if (rc != hggcSuccess)
      return rc;
    return hggcGetLastError();
#else
    return hggcSuccess;
#endif
  }
  return hggcErrorInvalidValue;
}
extern "C" int ep8_compute(const Args *host, hggcStream_t stream, int) {
  Args a = *host;
#if TS_CAPACITY >= 64
#if TS_RANKS == 4
  route_tokens<<<1, 1024, 0, stream>>>(a);
#endif
  launch_projection<false, TS_TILE_ROWS>(a, stream);
  launch_projection<true, TS_TILE_ROWS>(a, stream);
#if TS_RANKS == 4
  constexpr int Width = 1024;
  reduce_slots<Width><<<a.capacity *(H / Width), 128, 0, stream>>>(a);
#else
  {
    constexpr int NT = 256;
    int active = 0;
    auto rc = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, combine_outputs, NT, 0);
    if (rc != hggcSuccess)
      return rc;
    const int jobs = a.capacity * (H / (NT * 8));
    const int n = active * 39 < jobs ? active * 39 : jobs;
    if (n < R)
      return hggcErrorInvalidConfiguration;
    void *args[] = {&a};
    rc = hggcLaunchCooperativeKernel(reinterpret_cast<void *>(combine_outputs),
                                     dim3(n), dim3(NT), args, 0, stream);
    if (rc != hggcSuccess)
      return rc;
  }
#endif
#elif (TS_RANKS == 4 && TS_CAPACITY >= 16 && TS_CAPACITY <= 32) ||             \
    (TS_RANKS == 8 && TS_CAPACITY >= 8 && TS_CAPACITY <= 32)
  {
    int active = 0;
    auto rc = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, fused_projection, 64, 0);
    if (rc != hggcSuccess)
      return rc;
    if (active <= 0)
      return hggcErrorInvalidConfiguration;
#if TS_RANKS == 4 && TS_CAPACITY == 16
    const int nmax = active * 39 < 273 ? active * 39 : 273;
    const int n = nmax;
    if (n < 2)
#elif TS_RANKS == 4 && TS_CAPACITY == 32
    const int nmax = active * 39 < 273 ? active * 39 : 273;
    const int n = nmax / 2 * 2;
    if (n < 2)
#elif TS_RANKS == 8 && TS_CAPACITY == 8
    const int nmax = active * 39 < 234 ? active * 39 : 234;
    const int n = nmax;
    if (n < 2)
#elif TS_RANKS == 8 && TS_CAPACITY == 16
    const int nmax = active * 39 < 272 ? active * 39 : 272;
    const int n = nmax;
    if (n < 2)
#else
    const int nmax = active * 39 < 273 ? active * 39 : 273;
    const int n = nmax / kColumnGroups * kColumnGroups;
    if (n < kColumnGroups)
#endif
      return hggcErrorInvalidConfiguration;
    void *args[] = {&a};
    rc = hggcLaunchCooperativeKernel(reinterpret_cast<void *>(fused_projection),
                                     dim3(n), dim3(64), args, 0, stream);
    if (rc != hggcSuccess)
      return rc;
  }
#else
  {
    int active = 0;
    auto rc = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, fused_projection, 64, 0);
    if (rc != hggcSuccess)
      return rc;
    if (active <= 0)
      return hggcErrorInvalidConfiguration;
#if TS_RANKS == 4 && TS_CAPACITY == 1
    const int nmax = active * 39 < 168 ? active * 39 : 168;
    const int n = nmax / 8 * 8;
    if (n < 8)
#elif TS_RANKS == 4 && TS_CAPACITY == 4
    const int nmax = active * 39 < 272 ? active * 39 : 272;
    const int n = nmax / 4 * 4;
    if (n < 8)
#elif TS_RANKS == 4 && TS_CAPACITY == 8
    const int nmax = active * 39 < 273 ? active * 39 : 273;
    const int n = nmax / 8 * 8;
    if (n < 8)
#elif TS_RANKS == 8 && TS_CAPACITY == 1
    const int n = active * 39 < 192 ? active * 39 : 192;
    if (n < 8)
#elif TS_RANKS == 8 && TS_CAPACITY == 4
    const int n = active * 39 < 272 ? active * 39 : 272;
    if (n < 2)
#else
    const int nmax = active * 39 < 195 ? active * 39 : 195;
    const int n = nmax / 8 * 8;
    if (n < 8)
#endif
      return hggcErrorInvalidConfiguration;
    if (n <= 1)
      return hggcErrorInvalidConfiguration;
    void *args[] = {&a};
#if (TS_RANKS == 4 && TS_CAPACITY <= 4) || (TS_RANKS == 8)
    if (n > 320)
      return hggcErrorInvalidValue;
#endif
    rc = hggcLaunchCooperativeKernel(reinterpret_cast<void *>(fused_projection),
                                     dim3(n), dim3(64), args, 0, stream);
    if (rc != hggcSuccess)
      return rc;
  }
#endif
  return hggcGetLastError();
}
