"""TileLang PPU kernels for the shape-parametric W4A4 path.

Fabric data are published before counting. Each owner builds a compact
index on device, overlaps row pulls with FC1, then scatters FC2 directly
to original source slots. No CPU reads of token counts or gate choices.
"""

from functools import lru_cache
import tilelang
from tilelang.ppu import language as T
from .flash.exchange import SP_ROLES
from .flash.device import INTRINSICS, PACK_INPUT, PROJECTIONS

METADATA = r"""
static __device__ __forceinline__ void publish(const int64_t* peers, int* state, int r,
    int count, uint64_t x, uint64_t ids, uint64_t scores, uint64_t weights) {
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int step=gridDim.x*blockDim.x;
    uint64_t base=peers[r];
    // A separate descriptor array keeps staged routes intact in external mode.
    for(int j=tid;j<SP_SLOTS;j+=step){
        int64_t id=j<count*SP_TOP?((const int64_t*)ids)[j]:-1;
        bool valid=id>=0 && id<SP_E;
        ppu_stbl_u32(base+SP_ROUTES+4ull*j,valid?unsigned(id):0xffffffffu);
        if (j<count*SP_TOP) ((float*)weights)[j]=valid?((float*)scores)[j]:0.f;
    }
    if (x) {
        for(int j=tid/32;j<count*(SP_H/512);j+=step/32){
            int t=j/(SP_H/512), p=j%(SP_H/512);
            ts_pack_input<1,1>((const void*)(x+t*2ull*SP_H+p*1024),
                base+SP_X+t*(SP_H/2ull)+p*256,0,base+SP_SF+t*(SP_H/32ull)+p*16);
        }
    }
    for(int j=tid;j<SP_LOCAL;j+=step) state[4+j]=0;
    if(tid<64) state[4+2*SP_LOCAL+tid]=0;
    if(!tid) state[1]=state[2]=state[3]=0;
    ppu_wait_remote_stores();
    ppu_warp_fence_sys_uncache();
}

// Two disjoint sets of flags. The completion barrier ensures inputs cannot
// be recycled until the last remote consumer has finished using them.
template<int Phase>
static __device__ __forceinline__ void rendezvous(const int64_t* peers,int* state,int r) {
    int tid=threadIdx.x;
    unsigned ep=unsigned(state[0])+(Phase==0);
    int off=Phase*SP_WORLD*128;
    if(tid<SP_WORLD){
        ppu_stbl_u32(peers[tid]+off+r*128,ep);
        ppu_wait_remote_stores();
        uint64_t addr=peers[r]+off+tid*128;
        while(int(ppu_ldbl_u32(addr)-ep)<0) asm volatile("ppu.nanosleep.u32 64;":::"memory");
    }
    __syncthreads();
    if(!tid) state[0]=int(ep);
}
static __device__ __forceinline__ void histogram(const int64_t* peers,int* state,int r,uint64_t items) {
    for(int64_t j=blockIdx.x*blockDim.x+threadIdx.x;j<SP_ALL;j+=gridDim.x*blockDim.x){
        int from=j/SP_SLOTS, slot=j%SP_SLOTS;
        unsigned e=ppu_ldbl_u32(peers[from]+SP_ROUTES+slot*4ull)-unsigned(r*SP_LOCAL);
        int pos=e<SP_LOCAL ? atomicAdd(state+4+e,1) : -1;
        reinterpret_cast<int2*>(items)[j]=make_int2(int(e),pos);
    }
}
static __device__ __forceinline__ void prefix_sum(int* state,uint64_t stats){
    int lane=threadIdx.x;
    int prefix=0;
    for(int b=0;b<SP_LOCAL;b+=32){
        int e=b+lane, n=e<SP_LOCAL?state[4+e]:0;
        int tiles=(n+SP_M-1)/SP_M;
        int sum=ppu_warp_scan_inc_i32(tiles);
        if(e<SP_LOCAL){
            state[4+SP_LOCAL+e]=(prefix+sum-tiles)*SP_M;
            if(stats) reinterpret_cast<int*>(stats)[e]+=n;
        }
        prefix+=__shfl_sync(0xffffffffu,sum,31);
    }
    if(!lane) state[1]=prefix;
}
static __device__ __forceinline__ void index_rows(const int* state,uint64_t items,uint64_t sorted,uint64_t queue){
    for(int64_t j=blockIdx.x*blockDim.x+threadIdx.x;j<SP_ALL;j+=gridDim.x*blockDim.x){
        auto route=reinterpret_cast<const int2*>(items)[j];
        if(route.y<0) continue;
        int row=state[4+SP_LOCAL+route.x]+route.y;
        reinterpret_cast<int*>(sorted)[row]=int(j);
        if(row%SP_M==0){
            int tile=row/SP_M;
            int valid=min(SP_M,state[4+route.x]-route.y);
            reinterpret_cast<int4*>(queue)[tile]=make_int4(route.x,row,valid,0);
        }
    }
}
"""

PROJECT = r"""
static __device__ __forceinline__ void pull(const int64_t* peers,int r,int row,int src,
        unsigned char* a,uint16_t* sf,uint64_t* tags) {
    int lane=threadIdx.x%32, from=src/SP_SLOTS, slot=src%SP_SLOTS, t=slot/SP_TOP;
    uint64_t peer=peers[from];
    auto in=reinterpret_cast<const int4*>(peer+SP_X+t*(SP_H/2ull));
    auto dst=reinterpret_cast<int4*>(a+row*(SP_H/2ull));
    for(int j=0;j<SP_H/512;j++){
        auto p=in+j*16+lane;
        uint2 val=from==r?__ppu_global_ldcg_bulk_b32x2(p):__ppu_remote_load_bulk_b32x2(p);
        __ppu_global_stbl_bulk_b32x2(dst+j*16+lane,val);
    }
    for(int j=lane;j<SP_H/128;j+=32){
        unsigned v=ppu_ldbl_u32(peer+SP_SF+t*(SP_H/32ull)+4*j);
        sf[int64_t(2*j)*SP_ROWS+row]=uint16_t(v);
        sf[int64_t(2*j+1)*SP_ROWS+row]=uint16_t(v>>16);
    }
    if(!lane) tags[row]=peer+SP_OUT+slot*(2ull*SP_H)+(from==r);
}

template<bool Up>
static __device__ __forceinline__ void run_jobs(
        void* sm,int* claim,const int64_t* peers,int* state,int rank,
        uint64_t sorted,uint64_t table,uint64_t x,uint64_t xs,uint64_t w,uint64_t ws,
        uint64_t middle,uint64_t ms,uint64_t addresses) {
    constexpr int columns=Up?SP_I/128:SP_H/256;
    constexpr int parts=Up?SP_M/4:0;
    auto* tags=reinterpret_cast<uint64_t*>(addresses);
    auto* rows=reinterpret_cast<int*>(sorted);
    auto* queue=reinterpret_cast<int4*>(table);
    const int nt=state[1];
    const int lead=min(nt,SP_LEAD);
    const int limit=nt*(parts+columns);
    int* roles=state+4+2*SP_LOCAL;
    bool producing=false;
    if constexpr (Up && SP_CES>0) producing=sp_role(roles,claim,SP_CES)==2;
    for(;;){
        if(!threadIdx.x) *claim=atomicAdd(producing?roles+33:state+(Up?2:3),1);
        __syncthreads();
        int ticket=*claim;
        int tile, col;
        if constexpr (Up && SP_CES>0) {
            if(producing){
                if(ticket>=nt*parts){
                    producing=false;
                    __syncthreads();
                    continue;
                }
                tile=ticket/parts;
                col=ticket%parts-parts;
            } else {
                if(ticket>=nt*columns) break;
                tile=ticket/columns;
                col=ticket%columns;
            }
        } else if constexpr (Up) {
            if(ticket>=limit) break;
            // All producer tickets for a tile precede its consumers.
            int prologue=lead*parts;
            int end=prologue+(nt-lead)*(parts+columns);
            if(ticket<prologue) {
                tile=ticket/parts; col=ticket%parts-parts;
            } else if(ticket<end) {
                int wave=(ticket-prologue)/(parts+columns);
                col=(ticket-prologue)%(parts+columns)-parts;
                tile=wave+(col<0?lead:0);
            } else {
                tile=nt-lead+(ticket-end)/columns; col=(ticket-end)%columns;
            }
        } else {
            if(ticket>=limit) break;
            tile=ticket/columns; col=ticket%columns;
        }
        int e=queue[tile].x, row=queue[tile].y, valid=queue[tile].z;
        if constexpr (Up) {
            int* ready=&queue[tile].w;
            if(col<0){
                int first=(col+parts)*4;
                int j=first+threadIdx.x/32;
                if(j<valid) pull(peers,rank,row+j,rows[row+j],(unsigned char*)x,(uint16_t*)xs,tags);
                __ppu_wait_vstcnt(0);
                __syncthreads();
                if(!threadIdx.x && first<valid)
                    ppu_gpu_add_acqrel_i32(ready,min(4,valid-first));
            } else {
                if(threadIdx.x<32){
                    if(!threadIdx.x) while(ppu_gpu_ld_acq_i32(ready)<valid)
                        asm volatile("ppu.nanosleep.u32 64;":::"memory");
                    __syncwarp();
                }
                ts_mx_pipe<3,2*SP_I,SP_H>(sm,(void*)x,(void*)w,(void*)xs,(void*)ws,SP_ROWS,e,col*256,row,
                        (unsigned char*)middle+int64_t(row)*(SP_I/2)+col*64,
                        (uint16_t*)ms+int64_t(2*col)*SP_ROWS+row,valid,0);
            }
        } else {
            dn_pipe<3,SP_H,SP_I>(sm,(void*)middle,(void*)w,(void*)ms,(void*)ws,SP_ROWS,e,col*256,row,
                tags+row,valid,col*512);
        }
    }
    if constexpr(!Up){
        ppu_wait_remote_stores();
        ppu_warp_fence_sys_uncache();
    }
}
"""


def macros(shape, layout, plan):
    dims = dict(
        SP_CES=plan.comm_ces,
        SP_SLOTS=shape.slots,
        SP_TOP=shape.topk,
        SP_E=shape.experts,
        SP_H=shape.hidden,
        SP_I=shape.intermediate,
        SP_LOCAL=shape.local_experts,
        SP_WORLD=shape.ep,
        SP_ROWS=shape.rows,
        SP_ALL=shape.slots * shape.ep,
        SP_M=plan.tile_rows,
        SP_LEAD=plan.gather_lead,
        SP_X=layout.x,
        SP_SF=layout.x_sf,
        SP_ROUTES=layout.routes,
        SP_OUT=layout.returns,
    )
    return "".join(f"#define {key} {value}\n" for key, value in dims.items())


@lru_cache(maxsize=64)
def metadata(shape, layout, plan):
    source = "#ifndef TS_SP_ROUTE\n#define TS_SP_ROUTE\n" + macros(shape, layout, plan) + INTRINSICS + PACK_INPUT + METADATA + "\n#endif\n"
    world = shape.ep
    ns = 68 + 2 * shape.local_experts
    grid = min(512, (world * shape.slots + 127) // 128)
    packing = min(512, max(grid, (shape.capacity * (shape.hidden // 512) + 3) // 4))

    @tilelang.jit(target={"kind": "ppu", "arch": "ppu_15"}, pass_configs={"tl.disable_thread_storage_sync": True})
    def build():
        @T.prim_func
        def route(
            peers: T.Tensor((world,), T.int64),
            state: T.Tensor((ns,), T.int32),
            rank: T.int32,
            count: T.int32,
            x: T.int64,
            ids: T.int64,
            scores: T.int64,
            weights: T.int64,
            items: T.int64,
            stats: T.int64,
            ordered: T.int64,
            queue: T.int64,
        ):
            with T.Kernel(packing, threads=128) as _p:
                T.import_source(source)
                T.call_extern(
                    "void", "publish", T.access_ptr(peers[0], "r"), T.access_ptr(state[0], "rw"), rank, count, x, ids, scores, weights
                )
            with T.Kernel(1, threads=64) as _f:
                T.import_source(source)
                T.call_extern("void", "rendezvous<0>", T.access_ptr(peers[0], "r"), T.access_ptr(state[0], "rw"), rank)
            with T.Kernel(grid, threads=128) as _h:
                T.import_source(source)
                T.call_extern("void", "histogram", T.access_ptr(peers[0], "r"), T.access_ptr(state[0], "rw"), rank, items)
            with T.Kernel(1, threads=32) as _s:
                T.import_source(source)
                T.call_extern("void", "prefix_sum", T.access_ptr(state[0], "rw"), stats)
            with T.Kernel(grid, threads=128) as _i:
                T.import_source(source)
                T.call_extern("void", "index_rows", T.access_ptr(state[0], "r"), items, ordered, queue)

        return route

    return build()


@lru_cache(maxsize=64)
def project(shape, layout, plan, compact, up, clamp):
    step = 21504 if compact else 20480
    words = (3 * step + (0 if compact else 3 * 1280)) // 128
    limit = clamp if clamp is not None else 3.4028234663852886e38
    flags = dict(
        TS_SPLIT=0,
        TS_COMPACT=int(compact),
        TS_SF_BASE=20736 if compact else 3 * step,
        TS_SF_STEP=step if compact else 1280,
        TS_DATA_BYTES=3 * step,
        STRIDE=step,
        CUT_ROWS=64,
        A_BYTES=4096,
        TS_HIDDEN=shape.hidden,
        TS_INTERMEDIATE=shape.intermediate,
        SP_ROW_MAJOR=1,
        SP_CLAMP=float(limit).hex() + "f",
    )
    source = (
        macros(shape, layout, plan)
        + INTRINSICS
        + "".join(f"#define {k} {v}\n" for k, v in flags.items())
        + PROJECTIONS
        + SP_ROLES
        + PROJECT
    )
    world = shape.ep
    ns = 68 + 2 * shape.local_experts
    entry = "run_jobs<true>" if up else "run_jobs<false>"
    grid = plan.blocks

    @tilelang.jit(
        target={"kind": "ppu", "arch": "ppu_15"}, pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_warp_specialized": True}
    )
    def build():
        @T.prim_func
        def project_tiles(
            peers: T.Tensor((world,), T.int64),
            state: T.Tensor((ns,), T.int32),
            rank: T.int32,
            order: T.int64,
            queue: T.int64,
            x: T.int64,
            xs: T.int64,
            w: T.int64,
            ws: T.int64,
            mid: T.int64,
            ms: T.int64,
            tags: T.int64,
        ):
            with T.Kernel(grid, threads=128) as _bx:
                T.import_source(source)
                sm = T.alloc_shared((words + 1, 32), T.uint32)
                ticket = T.view(sm, ((words + 1) * 32,), "int32")
                T.call_extern(
                    "void",
                    entry,
                    T.access_ptr(sm[0, 0], "rw"),
                    T.access_ptr(ticket[words * 32], "rw"),
                    T.access_ptr(peers[0], "r"),
                    T.access_ptr(state[0], "rw"),
                    rank,
                    order,
                    queue,
                    x,
                    xs,
                    w,
                    ws,
                    mid,
                    ms,
                    tags,
                )

        return project_tiles

    return build()


@lru_cache(maxsize=64)
def finish(shape, layout, plan):
    source = "#ifndef TS_SP_ROUTE\n#define TS_SP_ROUTE\n" + macros(shape, layout, plan) + INTRINSICS + PACK_INPUT + METADATA + "\n#endif\n"
    world = shape.ep
    ns = 68 + 2 * shape.local_experts

    @tilelang.jit(target={"kind": "ppu", "arch": "ppu_15"}, pass_configs={"tl.disable_thread_storage_sync": True})
    def build():
        @T.prim_func
        def join(peers: T.Tensor((world,), T.int64), state: T.Tensor((ns,), T.int32), rank: T.int32):
            with T.Kernel(1, threads=64) as _f:
                T.import_source(source)
                T.call_extern("void", "rendezvous<1>", T.access_ptr(peers[0], "r"), T.access_ptr(state[0], "rw"), rank)

        return join

    return build()
