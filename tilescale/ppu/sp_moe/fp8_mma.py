"""TileLang PPU warp projections on SP W4A8 and shared PTPC packets."""

from functools import lru_cache

import tilelang
from tilelang.ppu import language as T

from .schedule import FP8_TILE_ROWS


SOURCE = r"""
#include <stdint.h>
#include <hggc_runtime.h>

struct Fragment {
    float v[8];

    template<bool Dense>
    __device__ __forceinline__ void dot(uint4 a, uint4 b) {
#define TC_DOT(B) asm volatile( \
        "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3." B ".f32 " \
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, " \
        "{%0,%1,%2,%3,%4,%5,%6,%7};" \
        : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7]) \
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(b.z),"r"(b.w))
        if constexpr(Dense) { TC_DOT("e4m3"); }
        else { TC_DOT("e5m2"); }
#undef TC_DOT
    }
};

// Convert four E2M1 nibbles to E5M2. All nonzero magnitudes are normal
// after rebasing. Only the sign needs to be kept for either zero.
static __device__ __forceinline__ unsigned expand4(unsigned x, unsigned offset) {
    unsigned table0 = (0x0a080400u + offset) & 0xffffff00u;
    unsigned table1 = 0x12100e0cu + offset;
    unsigned sign = __byte_perm(x,x<<4,0x1504u) & 0x80808080u;
    return __byte_perm(table0,table1,x&0x7777u) | sign;
}

template<int Part>
static __device__ __forceinline__ uint4 unpack(uint4 l,uint4 h,unsigned sf,int odd) {
    const unsigned d = (sf-0x72727272u)*4;
    unsigned lo = __byte_perm(d,d,Part?0x1111:0x0000);
    unsigned hi = __byte_perm(d,d,Part?0x3333:0x2222);
    int shift=odd*16;
    return make_uint4(expand4((Part?l.z:l.x)>>shift,lo),expand4((Part?h.z:h.x)>>shift,lo),
                      expand4((Part?l.w:l.y)>>shift,hi),expand4((Part?h.w:h.y)>>shift,hi));
}

static __device__ __forceinline__ unsigned round_pair(float a,float b){
    unsigned out;
    asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(b),"f"(a));
    return out;
}

template<int N,int K,bool Up,bool Dense,bool Compact,int Panels>
static __device__ __forceinline__ void matmul(const float* scales,uint64_t x,uint64_t packed,
        uint64_t channel_sf,float inverse,uint64_t y,uint64_t queue,uint64_t state,int count){
    int lane=threadIdx.x%32, r=lane/4, c=lane%4;
    constexpr int NT=N/64, KT=K/64, G=N/128;
    constexpr int Packet=Dense?8192:(Compact?4160:4352);
    constexpr int64_t Body=int64_t(G)*KT*Packet;
    constexpr int64_t Pitch=Body+(Compact?((G+31)/32)*128:0);
    int tiles=Dense?(count+16*Panels-1)/(16*Panels):((int*)state)[1];
    for(int job=blockIdx.x*4+threadIdx.x/32;job<tiles*NT;job+=gridDim.x*4){
        int tid=job/NT, block=job%NT;
        int start=tid*16*Panels, live=count-start, expert=0;
        if constexpr(!Dense){
            int4 q=((const int4*)queue)[tid];
            start=q.y; live=q.z; expert=q.x;
        }
        int group=Up?block%G:block/2;
        uint64_t root=packed+Pitch*expert;
        uint64_t stripe=root+int64_t(group)*KT*Packet;
        unsigned base=0;
        if constexpr(Compact) base=((const unsigned*)(root+Body))[group];
        Fragment sum[Panels][4]={};
#pragma unroll 2
        for(int k=0;k<KT;k++){
            uint4 a[Panels][2];
#pragma unroll
            for(int m=0;m<Panels;m++){
                int row=m*16+r;
                const auto* xp=(const unsigned*)(x+(uint64_t(start)+row)*K+k*64)+c;
#pragma unroll
                for(int part=0;part<2;part++){
                    auto* v=xp+part*8;
                    a[m][part]=make_uint4(row<live?v[0]:0,row+8<live?v[K*2]:0,
                                         row<live?v[4]:0,row+8<live?v[K*2+4]:0);
                }
            }
#pragma unroll
            for(int n=0;n<4;n++){
                int half=Up?n/2:block%2;
                int panel=Up?(block/G)*2+n%2:n;
                auto* chunk=(const unsigned char*)(stripe+int64_t(k)*Packet);
                uint4 b0,b1;
                if constexpr(Dense){
                    auto* b=(const uint4*)(chunk+half*4096+panel*512);
                    b0=b[lane]; b1=b[128+lane];
                }else{
                    auto* b=(const uint4*)(chunk+half*2048+panel*512);
                    uint4 l=b[r*4+c/2],h=b[r*4+c/2+2];
                    unsigned sf;
                    if constexpr(Compact){
                        unsigned v=((const unsigned*)(chunk+4096+half*32))[(r%2)*4+panel];
                        sf=base+((v>>(2*(r/2)))&0x03030303u);
                    }else{
                        sf=((const unsigned*)(chunk+4096+half*128))[r*4+panel];
                    }
                    b0=unpack<0>(l,h,sf,c&1);
                    b1=unpack<1>(l,h,sf,c&1);
                }
#pragma unroll
                for(int m=0;m<Panels;m++){
                    sum[m][n].template dot<Dense>(a[m][0],b0);
                    sum[m][n].template dot<Dense>(a[m][1],b1);
                }
            }
        }
#pragma unroll
        for(int m=0;m<Panels;m++){
#pragma unroll
            for(int hr=0;hr<2;hr++){
                int row=16*m+r+hr*8;
                if(row<live){
                    float scale=scales[start+row]*inverse;
#pragma unroll
                    for(int n=0;n<4;n++){
#pragma unroll
                        for(int hc=0;hc<2;hc++){
                            int col=block*64+n*16+hc*8+c*2;
                            int j=4*hc+2*hr;
                            float p=sum[m][n].v[j]*scale;
                            float q=sum[m][n].v[j+1]*scale;
                            if constexpr(Dense){
                                p*=((const float*)channel_sf)[col];
                                q*=((const float*)channel_sf)[col+1];
                            }
                            int64_t dst=(int64_t(start+row)*N+col)/2;
                            if constexpr(Up && !Dense) ((float2*)y)[dst]=make_float2(p,q);
                            else ((unsigned*)y)[dst]=round_pair(p,q);
                        }
                    }
                }
            }
        }
    }
}
"""


@lru_cache(maxsize=96)
def build_projection(n, k, up, dense, compact, rows):
    panels = 2 if dense else FP8_TILE_ROWS // 16
    grid = min(1024, ((rows + 16 * panels - 1) // (16 * panels) * (n // 64) + 3) // 4)
    op = f"matmul<{n},{k},{int(up)},{int(dense)},{int(compact)},{panels}>"

    @tilelang.jit(target={"kind": "ppu", "arch": "ppu_15"}, pass_configs={"tl.disable_thread_storage_sync": True})
    def build():
        @T.prim_func
        def sp_fp8(
            sf: T.Tensor((rows, 1), T.float32),
            x: T.int64,
            w: T.int64,
            channel_sf: T.int64,
            inverse: T.float32,
            y: T.int64,
            q: T.int64,
            state: T.int64,
            tokens: T.int32,
        ):
            with T.Kernel(grid, threads=128) as _bx:
                T.import_source(SOURCE)
                T.call_extern("void", op, T.access_ptr(sf[0, 0], "r"), x, w, channel_sf, inverse, y, q, state, tokens)

        return sp_fp8

    return build()


def project(src, sf, pair, dst, n, k, up, queue, state, tokens):
    w, ws = pair
    dense = queue is None
    kernel = build_projection(n, k, up, dense, w.ndim == 2, src.size(0))
    kernel(
        sf,
        src.data_ptr(),
        w.data_ptr(),
        ws.data_ptr() if dense else 0,
        1.0 if dense else float(ws),
        dst.data_ptr(),
        0 if dense else queue.data_ptr(),
        0 if dense else state.data_ptr(),
        tokens,
    )
