"""Native MXFP4 x MXFP4 routed projections on a single 64-rank FABRIC domain."""

from functools import lru_cache

import tilelang
from tilelang.ppu import language as T

from . import ep64_decode as d
from .ep64_decode import H, I, R, ST_EPOCH, ST_SLOT0, ST_SLOT1, ST_TOTAL
from .ep64_intrinsics import DSV41_EP64_INTRINSICS, jit_target
from .w4a4_intrinsics import MXFP4_SOURCE, MXFP4_STAGE


@lru_cache(maxsize=12)
def compile_reg4_fc1(max_rows, max_tiles, part=0):
    """BM128 FC1 with K64 lookahead and register-resident SwiGLU + MXFP4."""
    assert part in (0, 1, 2) and (H, I, R) == (5120, 2304, 64)
    assert max_rows % 128 == 0
    n, k, bn, stages = 2 * I, H, 256, 4
    grid, threads, stripes = 78, 256, n // bn
    project = f"ts_mx_pipe<{stages},{n},{k}>"
    source = DSV41_EP64_INTRINSICS + MXFP4_SOURCE + MXFP4_STAGE + REG4

    @tilelang.jit(
        target=jit_target(),
        pass_configs={
            "tl.disable_aiu_lower": False,
            "tl.disable_thread_storage_sync": True,
            "tl.enable_aggressive_shared_memory_merge": True,
            "tl.disable_ldmat_swzl": False,
            "tl.disable_warp_specialized": True,
        },
    )
    def build():
        @T.prim_func
        def ep64_mxfp4(
            a: T.Tensor((max_rows, k), T.float4_e2m1fn),
            sa: T.Tensor((k // 64, max_rows), T.uint16),
            w: T.Tensor((7 * n, k), T.float4_e2m1fn),
            sw: T.Tensor((7 * (k // 64), n), T.uint16),
            mid: T.Tensor((max_rows, I // 2), T.uint8),
            smid: T.Tensor((I // 64, max_rows), T.uint16),
            hits: T.Tensor((max_rows,), T.uint32),
            queue: T.Tensor((max_tiles, 3), T.int32),
            peers: T.Tensor((R,), T.int64),
            state: T.Tensor((ST_TOTAL,), T.int32),
            rank: T.int32,
        ):
            with T.Kernel(grid, threads=threads) as bx:
                T.import_source(source)
                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state[ST_EPOCH], "r")) + 1
                slot = ep & 1
                base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                first = state[base + d.C_SPLIT_TILE] if part == 2 else 0
                end = state[base + d.C_SPLIT_TILE] if part == 1 else state[base + d.C_N_BIG]
                jobs = (end - first) * stripes
                # Per stage 8192 B for A, 16384 B for B and 1536 B for scales.
                result = T.alloc_shared((stages * 52, 128), T.uint32)
                for it in T.serial(T.ceildiv(jobs - bx, grid)):
                    job = bx + it * grid
                    tile = first + job // stripes
                    stripe = job % stripes
                    expert = queue[tile, 0]
                    row = queue[tile, 1]
                    valid = queue[tile, 2]
                    T.call_extern(
                        "void",
                        project,
                        T.access_ptr(result[0, 0], "rw"),
                        T.access_ptr(a[0, 0], "r"),
                        T.access_ptr(w[0, 0], "r"),
                        T.access_ptr(sa[0, 0], "r"),
                        T.access_ptr(sw[0, 0], "r"),
                        max_rows,
                        expert,
                        stripe * bn,
                        row,
                        T.access_ptr(mid[row, stripe * 64], "w"),
                        T.access_ptr(smid[stripe * 2, row], "w"),
                        valid,
                    )
                    T.sync_threads()

        return ep64_mxfp4

    return build()


REG4 = r"""
#include <tl_templates/ppu/instruction/mma.h>
#include <tl_templates/ppu/hggc_fp4.h>
#include <tl_templates/ppu/copy.h>
#include <tl_templates/ppu/ldsm.h>
// A group of four lanes owns an MX block of 32 adjacent SwiGLU values.
// Each lane contributes eight interleaved pairs of gate/up accumulators.
static __device__ __forceinline__ unsigned ts_gate_block(
        const float *a, unsigned &e) {
    float y[8];
    unsigned peak = 0x2edbe6ffu;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        y[i] = ts_gate(a + 4 * i);
        peak = max(peak, __float_as_uint(fabsf(y[i])));
    }
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 1, 4));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 2, 4));
    e = (peak - 0x01400000u + 0x007fffffu) >> 23;
    float inv = __uint_as_float((254u - e) << 23);
    unsigned v = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        v |= unsigned(ts_pair(y[2*i] * inv, y[2*i+1] * inv)) << (i*8);
    // Transpose four bytes per lane, then separate the low/high nibbles.
    unsigned out = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned b = (__shfl_sync(0xffffffffu, v, i, 4) >> ((threadIdx.x & 3)*8)) & 255u;
        out |= ((b & 15u) | ((b & 240u) << 12)) << (4*i);
    }
    return out;
}


struct TsK64 {
    unsigned a[4][4], b[4][4], sa, sb;
    __device__ __forceinline__ void prefetch(char *base, int slot, int k) {
        int tid = threadIdx.x;
        int wm = __ppu_read_firstlane((tid >> 5)&1), wn = __ppu_read_firstlane(tid >> 6);
        char *s = base + slot*26624;
        tl::tix_ldmatrix_x1_trans(s+24576 + k*256 + wm*128 + (tid&7)*16,&sa);
        tl::tix_ldmatrix_x1_trans(s+25088 + k*512 + wn*128 + (tid&7)*16,&sb);
        #pragma unroll
        for(int i=0;i<4;++i) {
            tl::tix_ldmatrix_swzl_x4(s+wm*4096+i*1024+k*32,a[i],1,false);
            tl::tix_ldmatrix_swzl_x4(s+8192+wn*4096+i*1024+k*32,b[i],1,true);
        }
    }
    __device__ __forceinline__ void mma(float *c) {
        #pragma unroll
        for(int i=0;i<4;++i) {
            #pragma unroll
            for(int j=0;j<4;++j)
                tl::mma_sync_scaled<tl::DataType::kFloat4_e2m1fn,tl::DataType::kFloat4_e2m1fn,
                   tl::DataType::kFloat32,16,16,64,false,true>(c+i*32+j*8,a[i],b[j],sa,sb,i,j);
        }
    }
};

template<int Stages,int N,int K>
static __device__ __forceinline__ void ts_mx_pipe(void *workspace,
        const void* a, const void *w,const void *sa,const void *sw,
        int m,int e,int col,int row,void *dst,void *sc,int valid) {
    static_assert(Stages == 4 && N == 4608 && K == 5120);
    char *sm = static_cast<char*>(workspace);
    auto issue = [&](int p) {
        char *s = sm+(p%Stages)*26624;
        ts_load_stage<128,N,K,256>(s,s+8192,s+24576,s+25088,a,w,sa,sw,m,e,col,row,p);
    };
    constexpr int Steps=K/128;
    // Fill every slot, then advance a half-panel at a time. Read
    // both K64 halves before releasing the slot to the next producer.
    #pragma unroll
    for(int p=0; p<Stages; ++p) issue(p);
    float c[128]={};
    TsK64 even, odd;
    ts_stage_wait<Stages-1>();
    even.prefetch(sm,0,0);
    #pragma unroll 1
    for(int p=0; p<Steps; ++p) {
        odd.prefetch(sm,p%Stages,1);
        even.mma(c);
        ts_stage_wait<Stages-2>();
        if(p+Stages<Steps) issue(p+Stages);
        else tl::cp_async_commit();
        if(p+1<Steps) even.prefetch(sm,(p+1)%Stages,0);
        odd.mma(c);
    }
    tl::cp_async_wait<0>();
    __syncthreads();
    const int tx=threadIdx.x;
    const int wm=(tx>>5)&1, wn=tx>>6;
    #pragma unroll
    for(int i=0;i<8;++i) {
        int r=wm*64+i*8+(tx&31)/4;
        unsigned scale;
        unsigned packed=ts_gate_block(c+(i/2)*32+(i%2)*2, scale);
        if (r < valid) {
            static_cast<unsigned*>(dst)[r*(N/16) + wn*4 + (tx&3)] = packed;
            if (!(tx&3)) static_cast<unsigned char*>(sc)[(wn>>1)*2*m + 2*r+(wn&1)] = scale;
        }
    }
}
"""
