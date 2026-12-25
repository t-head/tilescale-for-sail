# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""EP32 fixed-row input packing and compact, double-buffered count exchange."""

from functools import lru_cache

import tilelang

try:
    from tilelang.ppu import language as T
except ImportError:
    import tilelang.language as T

from ..ep16.qwen45.device import INTRINSICS, PACK_INPUT
from .ep32_dispatch import FLAG_STRIDE_U32, ST_TOTAL, window_layout


@lru_cache(maxsize=1)
def build_pack():
    _, _, _, x_offset, _, _, stride, _ = window_layout()
    header = 2 * 32 * FLAG_STRIDE_U32
    source = (
        INTRINSICS
        + PACK_INPUT
        + r"""
static __device__ __forceinline__ void pack_routes(
    const unsigned* x, const int* ids, const int* lut, const unsigned char* pad,
    int* words, uint64_t slot) {
  int row = blockIdx.x, lane = threadIdx.x;
  if (lane < 10) {
    int i = row * 10 + lane;
    int id = ids[i];
    words[i] = (!pad[row] && unsigned(id) < 640u)
        ? (((row * 16 + lane) << 10) | lut[id]) : -1;
  }
  ts_pack_input<1>(x + row * 1280, slot + row * 2560, 0);
  ppu_wait_remote_stores();
  ppu_warp_fence_sys_uncache();
}
"""
    )

    @tilelang.jit(target={"kind": "ppu", "arch": "ppu_15"}, pass_configs={"tl.disable_thread_storage_sync": True})
    def build():
        @T.prim_func
        def pack(
            x: T.Tensor((160, 1280), "uint32"),
            ids: T.Tensor((160, 10), "int32"),
            lut: T.Tensor((640,), "int32"),
            pad: T.Tensor((160,), "uint8"),
            words: T.Tensor((160, 10), "int32"),
            peers: T.Tensor((32,), "int64"),
            state: T.Tensor((ST_TOTAL,), "int32"),
            rank: T.int32,
        ):
            with T.Kernel(160, threads=32) as _bx:
                T.import_source(source)
                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state[0], "r")) + 1
                base = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), rank)
                slot = base + T.cast(header + (ep & 1) * stride + x_offset, "uint64") * T.uint64(4)
                T.call_extern(
                    "void",
                    "pack_routes",
                    T.access_ptr(x[0, 0], "r"),
                    T.access_ptr(ids[0, 0], "r"),
                    T.access_ptr(lut[0], "r"),
                    T.access_ptr(pad[0], "r"),
                    T.access_ptr(words[0, 0], "w"),
                    slot,
                )

        return pack

    return build()


# Each source selects any physical expert at most once per token, so 160
# counts fit in one byte. Each 128-byte source header holds two 12-word
# banks, plus an unused word zero. A plan never mixes dispatch protocols.
COMPACT = r"""
static __device__ __forceinline__ void publish_routes(
    const int* words, int* counts, int rank, int owner, uint64_t dest,
    uint64_t header, unsigned epoch) {
  int t = threadIdx.x;
  unsigned codes[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    int i = t + 384 * j;
    codes[j] = i < 1600 ? unsigned(words[i]) : ~0u;
  }
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    unsigned code = codes[j], expert = (code >> 5) & 31;
    if ((code & 31) == owner && expert < 24) {
      int pos = ppu_smem_add_i32(counts + expert, 1);
      ppu_stbl_u32(dest + ((expert * 32 + rank) * 512 + pos) * 4, code >> 10);
    }
  }
  // Every sending warp drains its own route writes before any count is visible.
  ppu_wait_remote_stores();
  ppu_warp_fence_sys_uncache();
  __syncthreads();
  if (t < 12) {
    unsigned tag = 0x80000000u | (epoch << 16);
    unsigned pair = unsigned(counts[2*t]) | (unsigned(counts[2*t+1]) << 8);
    ppu_stbl_u32(header + 4 * (1 + 12 * (epoch & 1) + t), tag | pair);
  }
}

static __device__ __forceinline__ int read_pair(
    uint64_t header, unsigned epoch, int warp) {
  unsigned tag = 0x80000000u | (epoch << 16);
  uint64_t addr = header + 4 * (1 + 12 * (epoch & 1) + warp);
  for (;;) {
    unsigned word = ppu_ldbl_u32(addr);
    if ((word & 0xffff0000u) == tag)
      return (word & 255) | ((word & 0xff00) << 8);
    asm volatile("ppu.nanosleep.u32 64;" ::: "memory");
  }
}
"""
