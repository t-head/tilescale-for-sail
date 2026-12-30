"""TileScale fabric transport for indexed E4M3 rows and BF16 returns."""

from functools import lru_cache

import tilelang
from tilelang.ppu import language as T

from .flash.device import INTRINSICS
from .kernels import macros


TRANSFER = r"""
template<bool Send>
static __device__ __forceinline__ void transfer(const int64_t* peer, const int* state, int rank,
        uint64_t queue_ptr, uint64_t ordered_ptr, uint64_t x, uint64_t scales) {
    const auto* q=reinterpret_cast<const int4*>(queue_ptr);
    const auto* order=reinterpret_cast<const int*>(ordered_ptr);
    int lane=threadIdx.x%32;
    int n=state[1]*SP_M;
    for(int m=blockIdx.x*4+threadIdx.x/32;m<n;m+=gridDim.x*4){
        if(m%SP_M>=q[m/SP_M].z) continue;
        int j=order[m], from=j/SP_SLOTS, slot=j%SP_SLOTS;
        int token=slot/SP_TOP;
        uint64_t base=peer[from];
        if constexpr(Send){
            auto dst=reinterpret_cast<uint4*>(base+SP_OUT+slot*(SP_H*2ull));
            auto src=reinterpret_cast<const int4*>(x+m*(SP_H*2ull));
            for(int k=lane;k<SP_H/8;k+=32){
                // A bulk store consumes four 32-word planes, not four
                // contiguous words per lane. Match its load instruction.
                uint4 v=__ppu_global_ldcg_bulk_b32x4(src+k);
                if(from==rank) __ppu_global_store_bulk_b32x4(dst+k,v);
                else __ppu_remote_store_bulk_ncp_b32x4(dst+k,v);
            }
        }else{
            auto src=reinterpret_cast<const int4*>(base+SP_X+uint64_t(token)*SP_H);
            auto dst=reinterpret_cast<int4*>(x+uint64_t(m)*SP_H);
            for(int k=lane;k<SP_H/16;k+=32){
                uint4 v=from==rank?__ppu_global_ldcg_bulk_b32x4(src+k):__ppu_remote_load_bulk_b32x4(src+k);
                __ppu_global_stbl_bulk_b32x4(dst+k,v);
            }
            if(!lane) reinterpret_cast<unsigned*>(scales)[m]=ppu_ldbl_u32(base+SP_SF+4ull*token);
        }
    }
    ppu_wait_remote_stores();
    if constexpr(Send) ppu_warp_fence_sys_uncache();
}
"""


@lru_cache(maxsize=64)
def transport(shape, layout, plan, send):
    source = macros(shape, layout, plan) + INTRINSICS + TRANSFER
    op = "transfer<true>" if send else "transfer<false>"
    size = 68 + 2 * shape.local_experts
    world = shape.ep
    blocks = min(512, shape.rows // 4)

    @tilelang.jit(target={"kind": "ppu", "arch": "ppu_15"}, pass_configs={"tl.disable_thread_storage_sync": True})
    def build():
        @T.prim_func
        def transfer_rows(
            peers: T.Tensor((world,), T.int64),
            state: T.Tensor((size,), T.int32),
            rank: T.int32,
            queue: T.int64,
            ordered: T.int64,
            data: T.int64,
            sf: T.int64,
        ):
            with T.Kernel(blocks, threads=128) as _bx:
                T.import_source(source)
                T.call_extern("void", op, T.access_ptr(peers[0], "r"), T.access_ptr(state[0], "r"), rank, queue, ordered, data, sf)

        return transfer_rows

    return build()
