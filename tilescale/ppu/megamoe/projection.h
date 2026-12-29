#pragma once
template <int SelectB = 0>
__device__ __forceinline__ void mma(float (&d)[8], const U32 (&a)[4],
                                    const U32 (&b)[4], U32 sa, U32 sb) {
  asm("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},{%12,%13,%14,%15},"
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%16,%17},%18,%19,0;"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]),
        "+r"(d[6]), "+r"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(b[2]), "r"(b[3]), "r"(sa), "r"(sb), "r"(0u), "r"(U32(SelectB)));
}

template <bool DOWN> __global__ void project(Args a) {
  constexpr int K = DOWN ? I : H, N = DOWN ? H : 2 * I;
  int lane = threadIdx.x % 32;
  int total = a.offset[E] * (N / 16);
  for (int job = blockIdx.x * WARPS + threadIdx.x / 32; job < total;
       job += gridDim.x * WARPS) {
    int tile = job / (N / 16), col = (job % (N / 16)) * 16, e = a.tiles[tile];
    int row = tile * 16 + lane / 4 * 2;
    int src0 = DOWN ? row : a.row_token[row],
        src1 = DOWN ? row + 1 : a.row_token[row + 1];
    const U32 *qa0 = DOWN ? a.act + src0 * (I / 8) : a.recv + src0 * STRIDE;
    const U32 *qa1 = DOWN ? a.act + src1 * (I / 8) : a.recv + src1 * STRIDE;
    const uint16_t *sa0 =
        DOWN ? a.asc + src0 * (I / 64)
             : reinterpret_cast<const uint16_t *>(qa0 + PACKED);
    const uint16_t *sa1 =
        DOWN ? a.asc + src1 * (I / 64)
             : reinterpret_cast<const uint16_t *>(qa1 + PACKED);
    const U32 *b0 =
        (DOWN ? a.w2 : a.w1) + (e * N + col + lane / 4 * 2) * (K / 8);
    const uint16_t *bs =
        (DOWN ? a.s2 : a.s1) + e * (K / 64) * N + col + lane / 4 * 2;
    float acc[8] = {};
// K=2304 has 36 atoms. The final four K64 atoms are real FC2 input.
#pragma unroll 4
    for (int k = 0; k < K / 64; ++k) {
      int pos = k * 8 + lane % 4;
      U32 av[4] = {qa0[pos], qa1[pos], qa0[pos + 4], qa1[pos + 4]};
      U32 bv[4] = {b0[pos], b0[pos + 4], b0[pos + K / 8], b0[pos + K / 8 + 4]};
      U32 sa = U32(sa0[k]) | (U32(sa1[k]) << 16);
      U32 sb = U32(bs[k * N]) | (U32(bs[k * N + 1]) << 16);
      mma(acc, av, bv, sa, sb);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int pos = (row + p) * N + col + lane % 4 * 4 + j;
        float v = acc[j % 2 * 4 + j / 2 + 2 * p];
        if (DOWN)
          a.fc2[pos] = TS_PPU_FLOAT2BF16(v);
        else
          a.fc1[pos] = v;
      }
    }
  }
}
