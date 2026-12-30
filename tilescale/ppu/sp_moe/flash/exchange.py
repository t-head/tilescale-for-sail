"""SP-MoE W4A4 communication partition. One warp per routed row on the SAIL fabric."""

from tilelang.ppu import language as T
from . import dispatch as d


SP_ROLES = r"""
static __device__ __forceinline__ int sp_cta_id() {
    return blockIdx.x;
}
// M890P has four CU IDs per CE. Each CE enrolls once, on first issue.
// A newly elected producer
// is already resident, even if the final grid cannot fit simultaneously.
static __device__ __forceinline__ int sp_role(int* roles, int* scratch, int budget) {
    if (!threadIdx.x) {
        unsigned unit;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(unit));
        int* group = roles + (unit >> 2);
        int v = atomicCAS(group,0,1);
        if (!v) {
            v = (atomicAdd(roles+32,1)<budget) ? 2 : 3;
            ppu_gpu_st_rel_i32(group,v);
        } else {
            while (v==1) v=ppu_gpu_ld_acq_i32(group);
        }
        *scratch=v;
    }
    __syncthreads();
    int v = *scratch;
    __syncthreads();
    return v;
}
"""

RECORD = r"""
static __device__ __forceinline__ void sp_record(int* bitmap, int role) {
    unsigned unit;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(unit));
    if (threadIdx.x == 0 && unit < 128)
        atomicOr(reinterpret_cast<unsigned*>(bitmap) + role * 4 + unit / 32, 1u << (unit & 31));
}
"""

SP_HELPERS = (
    SP_ROLES
    + RECORD
    + r"""
static __device__ __forceinline__ int sp_next(int* cursor, int* slot) {
    __syncthreads();
    if (!threadIdx.x) *slot=atomicAdd(cursor,1);
    __syncthreads();
    return *slot;
}

static __device__ __forceinline__ int sp_find_source(int pos, int end) {
    return __popc(__ballot_sync(0xffffffffu, pos >= end) & 65535u);
}

// Descriptor bits 0:3 are the original slot, 4:12 the source token.
static __device__ __forceinline__ void sp_transfer(
        int local, unsigned desc, int dest, unsigned char* a,
        uint16_t* sf, int stride, int* stats, uint64_t* tags, uint64_t peer) {
    int lane = threadIdx.x & 31;
    local = __ppu_read_firstlane(unsigned(local));
    // Public views have a fixed 512-row data pitch and dense K32 scales.
    uint64_t base=peer+SP_INPUT_BYTES, t=(desc>>4)&511;
    uint64_t packet=base+t*(SP_H/2), sf_base=base+512*(SP_H/2)+t*(SP_H/32);
    auto ptr = reinterpret_cast<const int4*>(sf_base);
    uint2 scales = local ? __ppu_global_ldcg_bulk_b32x2(ptr) : __ppu_remote_load_bulk_b32x2(ptr);
    uint32_t lo = scales.x, hi = scales.y;
    // Each activation consists of five equal K ranges. Each warp
    // moves one 256-byte or 512-byte vector per range.
    constexpr int bytes = SP_H / 10;
    static_assert(bytes == 256 || bytes == 512);
    uint2 narrow[5];
    uint4 wide[5];
#pragma unroll
    for (int k=0; k<5; ++k) {
        auto src = reinterpret_cast<const int4*>(packet) + k*(bytes/16) + lane;
        if constexpr (bytes == 256)
            narrow[k] = local ? __ppu_global_ldcg_bulk_b32x2(src) : __ppu_remote_load_bulk_b32x2(src);
        else
            wide[k] = local ? __ppu_global_ldcg_bulk_b32x4(src) : __ppu_remote_load_bulk_b32x4(src);
    }
    if (SP_TRACE && !lane) atomicAdd(stats,1);
    dest = __ppu_read_firstlane(unsigned(dest));
    if (!lane) {
        auto tag = peer + uint64_t(((desc >> 4) & 511) * SP_TOP + (desc & 15)) * (2*SP_H) + local;
        ppu_stbl_u32(uint64_t(tags+dest), unsigned(tag));
        ppu_stbl_u32(uint64_t(tags+dest)+4, unsigned(tag >> 32));
    }
    auto out = reinterpret_cast<int4*>(a + dest*bytes) + lane;
#pragma unroll
    for (int k=0; k<5; ++k) {
        auto dst = out + k*stride*(bytes/16);
        if constexpr (bytes == 256) __ppu_global_stbl_bulk_b32x2(dst,narrow[k]);
        else __ppu_global_stbl_bulk_b32x4(dst,wide[k]);
    }
    int offset = (dest & -16)*(SP_H/64)+(dest & 15);
    if (lane<SP_H/128) {
        sf[offset+(2*lane)*16]=uint16_t(lo);
        sf[offset+(2*lane+1)*16]=uint16_t(lo>>16);
    }
    if (lane<SP_H/128-32) {
        sf[offset+(64+2*lane)*16]=uint16_t(hi);
        sf[offset+(65+2*lane)*16]=uint16_t(hi>>16);
    }
    __ppu_wait_vstcnt(0);
    __syncwarp();
}
"""
)


def make_gather(geometry, assist=False, primary=0, phase=0):
    """Publish a four-row credit per ticket. Primary CTAs own the first
    two rounds. The communication grid drains the remaining tickets.
    """
    _, route, _, _, _, _, stride, _ = d.window_layout(geometry)
    pitch = d.route_pitch(geometry)
    rows = geometry.max_rows
    input_offset = geometry.input_offset

    @T.macro
    def gather(a, sa, tags, queue, bases, prefix, peers, state, rank, nt, slot, scratch):
        tx = T.get_thread_binding()
        lane = tx % 32
        off = T.cast((d.SYM_HEADER + slot * stride) * 4, "uint64")
        mine = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), rank)
        ticket = T.alloc_var("int32", init=0)
        if assist and primary:
            ticket = T.call_extern("int32", "sp_cta_id") + phase * primary
        else:
            ticket = (
                T.call_extern("int32", "sp_next", T.access_ptr(state[d.ST_TOTAL + 65], "rw"), T.access_ptr(scratch[0], "rw")) + 2 * primary
            )
        while ticket < nt * 16:
            tile = ticket // 16
            e = queue[tile, 0]
            begin = queue[tile, 1]
            encoded = queue[tile, 2]
            j = (ticket % 16) * 4 + tx // 32
            if j < encoded:
                row = begin + j
                ordinal = row - bases[e]
                src_ord = T.call_extern("int32", "sp_find_source", ordinal, prefix[e, lane % 16])
                src = (src_ord + rank) & 15
                before = T.if_then_else(src_ord == 0, 0, prefix[e, (src_ord + 15) & 15])
                addr = route + (e * 16 + src) * pitch + ordinal - before
                desc = T.cast(T.call_extern("uint32", "ppu_ldbl_u32", mine + off + T.cast(addr * 4, "uint64")), "int32")
                peer = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), src)
                T.call_extern(
                    "void",
                    "sp_transfer",
                    T.if_then_else(src == rank, 1, 0),
                    desc,
                    row,
                    T.access_ptr(a[0, 0], "rw"),
                    T.access_ptr(sa[0, 0], "rw"),
                    rows,
                    T.access_ptr(state[20], "rw"),
                    T.access_ptr(tags[0], "w"),
                    peer,
                )
            # sp_transfer drains stores in every active warp. Include
            # inactive warps in the barrier, but count only live rows.
            T.sync_threads()
            live = T.min(4, encoded - (ticket % 16) * 4)
            if tx == 0 and live > 0:
                T.call_extern("void", "ppu_gpu_st_rel_i32", T.access_ptr(state[input_offset + ticket], "w"), state[1])
            if assist:
                ticket = nt * 16
            else:
                ticket = (
                    T.call_extern("int32", "sp_next", T.access_ptr(state[d.ST_TOTAL + 65], "rw"), T.access_ptr(scratch[0], "rw"))
                    + 2 * primary
                )
        T.sync_threads()

    return gather


# The compute partition packs a striped subset of the input per resident
# block, then acquires the planner's tile count (+1 also encodes empty).
EARLY_PACK = r"""
static __device__ __forceinline__ int sp_prepare(
    int* scratch, int* done, int* plan, uint64_t x,
    int tokens, uint64_t public_base) {
    const int warpid=threadIdx.x>>5;
    int end=tokens*5; int credit=0;
    for(int j=blockIdx.x; j*4<end; j+=gridDim.x){
        int stripe=j*4+warpid;
        int t=stripe/5;
        if (stripe<end) {
            uint64_t values=public_base+(SP_H/2ull)*t;
            uint64_t sf=public_base+512*(SP_H/2)+(SP_H/32ull)*t;
            if (x) ts_pack_input<5,SP_H/512>((const char*)x+t*(2*SP_H),values,stripe%5,sf);
        }
        credit+=min(end-j*4,4);
    }
    if(credit) {
        ppu_wait_remote_stores();
        ppu_warp_fence_sys_uncache();
    }
    __syncthreads();
    if(!threadIdx.x && credit) ppu_gpu_add_acqrel_i32(done,credit);
    if(!threadIdx.x){
        int count;
        do {count=ppu_gpu_ld_acq_i32(plan);} while(!count);
        *scratch=count-1;
    }
    __syncthreads();
    int n=*scratch;
    __syncthreads();
    return n;
}
"""
