"""Pre-stage MXFP4 weights in their exact PPU shared-memory layout."""

from functools import lru_cache
import tilelang
from tilelang.ppu import language as T
import torch

PACK = r"""
#include <tl_templates/ppu/copy.h>
template<int N,int K>
__device__ __forceinline__ void copy_panel(void* sm, const void* packed, void* output, int block) {
    constexpr int panels=K/128, tiles=N/256;
    int e=block/(panels*tiles), col=(block/panels%tiles)*256, p=block%panels;
    int pitch=p<3 ? (K<384 ? K/2 : 192) : K/2-192;
    auto src=static_cast<const char*>(packed)+uint64_t(e)*N*(K/2)+(p<3?0:N*192);
    if(threadIdx.x<32) tl::aiu_load(sm,src,pitch,N,64,256,pitch,(p<3?p:p-3)*64,col,1);
    tl::cp_async_commit();
    tl::cp_async_wait<0>();
    __syncthreads();
    auto out=static_cast<uint4*>(output)+uint64_t(block)*1024;
    for(int j=threadIdx.x; j<1024; j+=128) out[j]=static_cast<uint4*>(sm)[j];
}
"""


@lru_cache(None)
def _compile(n, k, experts):
    operation = f"copy_panel<{n},{k}>"
    blocks = experts * (n // 256) * (k // 128)

    @tilelang.jit(target={"kind": "ppu", "arch": "ppu_15"}, pass_configs={"tl.disable_thread_storage_sync": True})
    def build():
        @T.prim_func
        def transform(w: T.Tensor((experts, n, k // 2), T.int8), out: T.Tensor((experts, n, k // 2), T.int8)):
            with T.Kernel(blocks, threads=128) as bx:
                T.import_source(PACK)
                mem = T.alloc_shared((4096,), T.uint32)
                T.call_extern(
                    "void", operation, T.access_ptr(mem[0], "rw"), T.access_ptr(w[0, 0, 0], "r"), T.access_ptr(out[0, 0, 0], "w"), bx
                )

        return transform

    return build()


def pack_panel(w):
    out = torch.empty_like(w)
    _compile(w.size(1), 2 * w.size(2), w.size(0))(w, out)
    return out
