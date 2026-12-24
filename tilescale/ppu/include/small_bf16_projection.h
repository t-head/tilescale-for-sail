#pragma once
// Compile after ppu_cg_helpers.h. Four warps own disjoint K64 slices.
// Two output panels and up to eight tokens share the same staged input.
namespace tl {
template <int K, int Rows>
static __device__ __forceinline__ void
small_bf16_projection(const void *input, const void *weights, int n0, int n1,
                      void *workspace, float *reduction) {
  static_assert(K % 256 == 0 && (Rows == 4 || Rows == 8),
                "invalid panel geometry");
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned g = lane / 4, t = lane % 4;
  const auto *x = static_cast<const uint4 *>(input);
  const auto *w = static_cast<const uint4 *>(weights);
  const unsigned shared =
      static_cast<unsigned>(__cvta_generic_to_shared(workspace));
  auto issue = [&](int chunk, int stage) {
    const unsigned base = shared + stage * 20480u;
    for (unsigned idx = tid; idx < Rows * 32; idx += 128) {
      const unsigned token = idx / 32, u = idx % 32;
      const unsigned ofs =
          16384u + u / 8 * 1024u + token * 128u + csw_std(token, u % 8) * 16u;
      rtr_cp16(base + ofs, x + token * (K / 8) + chunk * 32 + u);
    }
#pragma unroll
    for (unsigned it = 0; it < 8; ++it) {
      const unsigned idx = it * 128 + tid, row = idx / 32, u = idx % 32;
      const unsigned inner = row % 16, bank = row / 16;
      const unsigned ofs = bank * 8192u + u / 8 * 2048u + inner * 128u +
                           csw_std(inner, u % 8) * 16u;
      const unsigned feature = (bank ? n1 : n0) * 16 + inner;
      rtr_cp16(base + ofs, w + feature * (K / 8) + chunk * 32 + u);
    }
    rtr_cp_commit();
  };
  float acc[2][4] = {};
  const unsigned ldm = ldm_bf16_h0(lane);
  const auto *words = static_cast<const unsigned *>(workspace);
  issue(0, 0);
#pragma unroll 1
  for (int chunk = 0; chunk < K / 256; ++chunk) {
    const unsigned stage = chunk % 2;
    if (chunk + 1 < K / 256) {
      issue(chunk + 1, 1 - stage);
      rtr_cp_wait<1>();
    } else {
      rtr_cp_wait<0>();
    }
    __syncthreads();
    const unsigned panel = shared + stage * 20480u + warp * 2048u;
    const auto *sx = words + (stage * 20480u + 16384u + warp * 1024u) / 4;
#pragma unroll
    for (unsigned s = 0; s < 4; ++s) {
      unsigned b[2] = {};
      if (g < Rows) {
        b[0] = sx[g * 32u + csw_std(g, s * 2) * 4u + t];
        b[1] = sx[g * 32u + csw_std(g, s * 2 + 1) * 4u + t];
      }
#pragma unroll
      for (unsigned bank = 0; bank < 2; ++bank) {
        unsigned a[4];
        ldmatrix_x4_addr(a, panel + bank * 8192u + (ldm ^ (s * 32u)));
        mma_bf16_m16n8k16(acc[bank], a, b);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned bank = 0; bank < 2; ++bank) {
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned token = t * 2 + i % 2, feature = g + i / 2 * 8;
      if (token < Rows) {
        const unsigned out_lane = token / 2 * 4 + feature / 4;
        const unsigned out_j =
            feature % 2 + 2 * (token % 2) + 4 * ((feature % 4) / 2);
        reduction[((warp * 2 + bank) * 8 + out_j) * 32 + out_lane] =
            acc[bank][i];
      }
    }
  }
}
} // namespace tl
