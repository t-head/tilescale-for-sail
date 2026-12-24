"""In-memory SAIL specializations for TileScale EP8 W4A4 prefill.

The 4K/8K/32K FC1 producer and FC2 consumer change a private ABI together.
Only specialize the validated headers. Never edit the installed SDK.
"""

import hashlib
from pathlib import Path
from types import MappingProxyType

# Large prefill FC1 specialization for the pinned SAIL headers, built in memory.
#
# Keep the MMA order and the SDK's FP4 conversion. Defer the last 64 rows of
# each SwiGLU tile to the following prologue. The shared allocation is private
# to one persistent CTA, so neither the workspace ABI nor FC2 changes.
_HEADERS = MappingProxyType(
    {
        "impls/sm89_fp4_fp4_mega_moe": "f9ab1cce9ef04086284e313082ecf73b3f8cd574c935dc5aa034f2ac2a0febe2",
        "impls/fp4_mega_moe_dispatch": "3f6824dee9678b92eb7974a0dd34c27e5bea69543659f0ce41adef8abeaffd59",
        "mma/fp4_mma": "030a7c187547152661ac25ae87f749976893b97a9c0d5f2dc279d5ecefb64bca",
        "epilogue/fp4_epilogue_silu_and_mul_post_quant": "cb7f43a473a1bd8aef59719373c1e8babe75fba4064bf8b8a86c00b10d34cb34",
        "scheduler/sm89_mega_moe": "09a32ebef682daa10b2b6be20545e4df63850427eb71b2bd0df6cb48d3b9ac2f",
    }
)

_STATE = """
            // A first tile owns no pending rows. Each warp processes one row
            // at a time with the same scale grouping and packing as apply().
            int prevRow = 0, prevCol = 0, prevCount = 0;
            auto drain = [&](int begin, int end) {
                const int lane = tid % 32, warp = tid / 32;
                auto* tail = reinterpret_cast<const float*>(smem_buf + 220 * 1024);
                #pragma unroll 1
                for (int j = begin + warp; j < min(prevCount, end); j += 16) {
                    float rc[4];
                    uint32_t bits[4];
                    uint8_t val[4];
                    typename Epilogue::VectorTypeOutputScale sf[2];
                    Epilogue::template downcast_to_mxfp4<4, 32>(
                        tail + j * 132 + lane, rc, bits, val, sf);
                    #pragma unroll
                    for (int q = 0; q < 2; ++q)
                        epilogue_params.ptr_SFD[prevRow + j + (prevCol * 2 + q) * epilogue_params.shape_m] =
                            *reinterpret_cast<uint16_t*>(&sf[q]);
                    if (!(lane & 1)) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q)
                            epilogue_params.ptr_D[(prevRow + j) * (N / 4) + prevCol * 64 + q * 16 + (lane >> 1)] = val[q];
                    }
                }
            };
            auto* tickets = reinterpret_cast<uint32_t*>(smem_buf + SharedStorageSize - 16);
            sched::MegaMoEWorkQueue queue{
                reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1), tickets};
            queue.claim(tid);
"""

_FETCH = """
                        // The ticket has its own word. The previous MMA drain
                        // separates each ticket read from the next claim.
                        __syncthreads();
                        sched::IndexedMegaMoEBlocks meta{
                            scheduler_params.copy_grouped_layout, scheduler.num_aligned_m_blocks};
                        uint32_t ticket = *reinterpret_cast<volatile uint32_t*>(tickets);
                        if (!scheduler.template select_work<BM, N / BN>(ticket, m_block, n_block, meta)) {
                            drain(0, 64);
                            break;
                        }"""


def fc1(source: str, inc: Path) -> str:
    def edit(text, old, new):
        if text.count(old) != 1:
            raise RuntimeError(f"Unsupported SAIL FC1 source near {old[:64]!r}")
        return text.replace(old, new)

    for name, digest in _HEADERS.items():
        path = f"deep_gemm/{name}.cuh"
        body = (inc / path).read_bytes()
        if hashlib.sha256(body).hexdigest() != digest:
            raise RuntimeError(f"Revalidate EP8 FC1 against changed SDK header {path}")
        if name.startswith("scheduler/"):
            continue
        if name == "impls/fp4_mega_moe_dispatch":
            body = body.replace(b"#include <deep_gemm/mma/fp4_mma.cuh>", b"")
        source = edit(source, f"#include <{path}>", body.decode())

    # The original mainloop and the first 192 activation rows alias the same
    # bytes at disjoint times. The last 64 rows and the ticket live beyond both.
    source = edit(
        source,
        "SharedStorageSize = cute::max(static_cast<int>(sizeof(SharedStorage)),",
        """SharedStorageSize = cute::max(220 * 1024 + 64 * 132 * 4 + 16,""",
    )
    source = edit(
        source,
        "        CUTLASS_DEVICE void operator()(MainloopArguments",
        """
        static_assert(kIsLinear1 && !WarpPipeline && BM == 256 && BN == 256 &&
                      WM == 64 && WN == 64 && BK == 128 && Stages == 3);
        static_assert(N == 4608 && K == 2560 && MaxThreadsPerBlock == 512);
        static_assert(sizeof(SharedStorage) <= 220 * 1024 && SharedStorageSize <= 256 * 1024);
        static_assert(ActivationEpilogue::TSM_PADDING == 4);
        CUTLASS_DEVICE void operator()(MainloopArguments""",
    )
    source = edit(
        source,
        "constexpr int act_offset = warp_iter_m * act_layout_stride_warp_iter_m",
        "constexpr int act_offset = (warp_iter_m == 3 ? 220 * 256 : warp_iter_m * act_layout_stride_warp_iter_m)",
    )
    source = edit(
        source,
        "min(WARP_ITER_NUM_M, cute::ceil_div(rows_left, WARP_NUM))",
        "min(12, cute::ceil_div(rows_left, WARP_NUM))",
    )
    marker = "            if (WarpPipeline && tid"
    source = edit(source, marker, _STATE + marker)
    source = edit(
        source,
        "if (!scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf)))\n                            break;",
        _FETCH,
    )
    source = edit(
        source,
        "                    auto residue = Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf);",
        """                    auto residue = Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf, drain);
                    prevRow = scheduler.curr_cumsum_m + m_block * BM + 192;
                    prevCol = n_block;
                    prevCount = int(get<0>(residue)) - 192;
                    queue.claim(tid);""",
    )

    # Pass a CTA-local callback into the unrolled mainloop prologue only.
    for old, new in (
        (
            "class BlockCoord, class Fragment>",
            "class BlockCoord, class Fragment, class Drain>",
        ),
        (
            "Fragment& accumulators, int thread_idx, char* smem) {",
            "Fragment& accumulators, int thread_idx, char* smem, Drain drain) {",
        ),
        (
            "size<2>(a), residue, thread_idx, smem);",
            "size<2>(a), residue, thread_idx, smem, drain);",
        ),
        (
            "    class ResidueMNK\n  >\n  CUTLASS_DEVICE void\n  operator() (",
            "    class ResidueMNK, class Drain\n  >\n  CUTLASS_DEVICE void\n  operator() (",
        ),
        ("      char *smem_buf)\n  {", "      char *smem_buf, Drain drain)\n  {"),
        (
            "      cp_async_fence();\n      --k_tile_count;",
            """      cp_async_fence();
      if (k_pipe == 0) drain(0, 32);
      if (k_pipe == 2) drain(32, 64);
      --k_tile_count;""",
        ),
    ):
        source = edit(source, old, new)
    return source


# Spread the BF16 scatter destinations within each FC2 tile.
#
# For each expert, transpose its complete BM256 blocks in two-row units.
# The last incomplete block stays in place. The three writers below must
# agree on the row map. No extra permutation kernel or workspace is used.
# The existing FC1 specialization checks BM256 and 16 warps at compile time.
def interleave(code: str, inc: Path) -> str:
    hdr = "deep_gemm/impls/expert_preprocess.cuh"
    body = (inc / hdr).read_bytes()
    if hashlib.sha256(body).hexdigest() != "75a98962d2a8fb8136e949af2da091a7d5aff6de5b889e711bea82305df49e4f":
        raise RuntimeError(f"Revalidate EP8 routing metadata against changed SDK header {hdr}")

    def edit(old, new, count=1):
        nonlocal code
        if code.count(old) != count:
            raise RuntimeError(f"Unexpected FC1 source at {old[:64]!r}")
        code = code.replace(old, new)

    # Private large prefill metadata for pack_returns() only. The second word stores
    # token * 120 + route (in 256-element sectors), the third stores
    # token % 20. This moves division out of the 20 FC2 stores per token.
    edit(f"#include <{hdr}>", body.decode())
    edit(
        "token_dst[row] = {source_rank, source_token, token_topk % TopK};",
        """
                    const uint32_t blocks = total_count / 256;
                    const uint32_t physical = row / 256 < blocks ?
                        ((row % 256) / 2) * blocks * 2 + (row / 256) * 2 + row % 2 : row;
                    const uint32_t slot = source_token * 120u + token_topk % 6u;
                    token_dst[physical] = {source_rank, slot, source_token % 20u};""",
    )

    # The SDK pointers start at m_coord * 256. Adjust the two destinations
    # together. A partial block or a single full block has unit stride.
    edit(
        "    int scale_row = warp_idx;",
        """
    const int jump = (m_coord < uint32_t(M) / 256u) ? (uint32_t(M) / 256u) : 1u;
    const int group = jump > 1 ? int(m_coord) * (2 - 256) : 0;
    int scale_row = group + (warp_idx & ~1) * jump + (warp_idx & 1);
    gD_ptr_iter += (scale_row - warp_idx) * out_quant_layout_stride_warp_m;
    out_quant_layout_stride_warp_iter_m *= jump;""",
    )
    edit("      scale_row += WARP_NUM;", "      scale_row += WARP_NUM * jump;")

    # The last 64 rows drain during the next tile, possibly in a different
    # expert. Fold the warp offset into the saved base point once per tile.
    edit(
        "int prevRow = 0, prevCol = 0, prevCount = 0;",
        "int prevRow = 0, prevCol = 0, prevCount = 0, prevJump = 1;",
    )
    edit(
        "prevRow = scheduler.curr_cumsum_m + m_block * BM + 192;",
        """
                    prevJump = m_block < m / 256 ? int(m / 256) : 1;
                    prevRow = scheduler.curr_cumsum_m + (m_block < m / 256 ?
                        m_block * 2 + 192 * prevJump : m_block * BM + 192);
                    prevRow += ((tid / 32) / 2) * prevJump * 2 + (tid / 32) % 2;""",
    )
    edit("prevRow + j", "prevRow + (j & ~15) * prevJump", count=2)
    # Each group of eight lanes supplies one scale matrix in A0/B0/A1/B1
    # order. Read K fragments 0 and 1 together, then 2 and 3. Refill the
    # first pair while consuming fragment 3. The MMA order stays unchanged.
    edit("kIsLinear1 ? get<1>(mainloop.problem_shape) : N", "N")
    edit("kIsLinear1 ? get<2>(mainloop.problem_shape) : K", "K")
    edit(
        "if constexpr (!kIsLinear1) {\n                get<0>(mainloop.dA)",
        "{\n                get<0>(mainloop.dA)",
    )
    edit("    if (lane_idx < valid_lane_id) {", "    if (lane_idx % 8 < valid_lane_id) {")
    edit(
        "      int group_idx = lane_idx / 2;",
        "      int group_idx = (lane_idx % 8) / 2;",
    )
    key = "    // PREFETCH register pipeline"
    edit(
        key,
        """    static_assert(std::is_same_v<SmemLayoutSFA,SmemLayoutSFB>);
    auto pair_scale = [&](auto kb, int stage) {
      constexpr int sk = size<1>(cute::stride(SmemLayoutSFA{}));
      constexpr int ss = size<2>(cute::stride(SmemLayoutSFA{}));
      auto sa = cast_smem_ptr_to_uint(cute::raw_pointer_cast(sSFA.data())+base_offset_sfa);
      auto sb = cast_smem_ptr_to_uint(cute::raw_pointer_cast(sSFB.data())+base_offset_sfb);
      static_assert(sizeof(ElementSFA)==2 && sizeof(ElementSFB)==2);
      static_assert(decltype(size<2>(tCrSFA))::value==4);
      if constexpr (kb%2==0) {
        auto addr=((lane_idx&8)?sb:sa) + 2*(stage*ss+(kb+(lane_idx>>4))*sk);
        uint32_t a0,b0,a1,b1;
        asm volatile ("ppu.tc02.ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
          : "=r"(a0),"=r"(b0),"=r"(a1),"=r"(b1) : "r"(addr));
        tCrSFA(_0{},_0{},kb)=a0;
        tCrSFB(_0{},_0{},kb)=b0;
        tCrSFA(_0{},_0{},kb+_1{})=a1;
        tCrSFB(_0{},_0{},kb+_1{})=b1;
      }
    };
"""
        + key,
    )
    for k, stage in [
        ("Int<0>{}", "0"),
        ("Int<0>{}", "smem_pipe_read"),
        ("k_block_next", "smem_pipe_read"),
    ]:
        edit(
            f"sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, {k}, {stage});",
            f"pair_scale({k}, {stage});",
        )
        edit(f"sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, {k}, {stage});", "")
    # Warp lanes 2p and 2p+1 exchange one scaled value. Even lanes
    # pack columns 2p and 2p+1 in groups 0/2, odd lanes in 1/3.
    # Preserve the low/high nibble order and the exact E8M0 scale groups.
    # Update the normal epilogue and deferred rows together.
    i = code.index("      auto val_quanted_tXv0_adjecent")
    j = code.index("    });", i)
    edit(
        code[i:j],
        """      rC[step_n]=val_quanted_tXv0;
    });
    const bool odd = (int(threadIdx.x)&1)!=0;
    cute::for_each(make_int_sequence<2>{}, [&](auto h){
      constexpr int t=h*2;
      float lo0=odd?rC[t+1]:rC[t];
      float hi0=odd?rC[t]:rC[t+1];
      float other=__shfl_xor_sync(0xffffffff,hi0,1);
      val_2f4_packeds[t]=deep_gemm::epilogue::quant::fp4_pair(odd?lo0:other,odd?other:lo0);
""",
    )
    i = code.index("      // 5. dump quanted")
    j = code.index("      smem_act_tensor_ptr_iter +=", i)
    edit(
        code[i:j],
        """      static_assert(!IsNBoundary && WARP_ITER_NUM_N==4);
      gD_ptr_iter[(lane_idx&1)*16] = val_2f4_packeds[0];
      gD_ptr_iter[(lane_idx&1)*16+32] = val_2f4_packeds[2];
""",
    )
    i = code.index("                    if (!(lane & 1)) {")
    j = code.index("                    }", i)
    edit(
        code[i:j],
        """                    {
                        #pragma unroll
                        for (int q = 0; q < 4; q+=2)
                            epilogue_params.ptr_D[(prevRow + (j & ~15) * prevJump) * (N / 4) + prevCol * 64 + (q+(lane&1))*16 + (lane>>1)] = val[q];
""",
    )
    return code


# Large prefill EP8 BF16 return pipeline for SAIL 1.1.0.
#
# The producer hands off four 32-row fragments to an ordered ring while the
# following block starts AIU loads. Scatter warps fetch routing metadata
# before waiting for the BF16 payload. Publication is still the SDK's
# per-warp system fence, grid release, and generation-tagged rank arrival.
def fc2(code: str, inc: Path) -> str:
    def edit(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise RuntimeError(f"Unexpected FC2 source at {old[:64]!r}")
        code = code.replace(old, new)

    headers = dict(_HEADERS)
    headers["epilogue/mega_moe_l2_epilogue"] = "f0559832e3ea0a5d9ca80cccf53916140a6f2e857aa3101103f318a4e7e6cc7c"
    for name, digest in headers.items():
        path = f"deep_gemm/{name}.cuh"
        body = (inc / path).read_bytes()
        if hashlib.sha256(body).hexdigest() != digest:
            raise RuntimeError(f"Revalidate EP8 FC2 against changed SDK header {path}")
        if name in ("mma/fp4_mma", "impls/fp4_mega_moe_dispatch"):
            if name.startswith("impls/"):
                body = body.replace(b"#include <deep_gemm/mma/fp4_mma.cuh>", b"")
            edit(f"#include <{path}>", body.decode())

    edit(
        "static constexpr int kPipelineSlots = 3;",
        "static constexpr int kPipelineSlots = 4;",
    )
    edit(
        "        using ProblemShape = Shape<int, int, int, int>;",
        """
        static_assert(!kIsLinear1 && WarpPipeline && BM == 128 && BN == 256 &&
                      WM == 64 && WN == 64 && BK == 128 && Stages == 3);
        static_assert(Ranks == 8 && N == 5120 && K == 1152);
        using ProblemShape = Shape<int, int, int, int>;""",
    )

    # Both local and remote slots use bulk writes. Only this paired consumer
    # may use the all-bulk read path. Masked slots are skipped by the SDK.
    a = code.index(
        "                            asm volatile(",
        code.index("if (destination_rank == scatter_buffer.rank_idx)"),
    )
    b = code.index("                        } else {", a)
    edit(
        code[a:b],
        """                            __ppu_global_stbl_bulk_b32x4(reinterpret_cast<int4*>(destination),
                                *reinterpret_cast<uint4*>(&value.packed));
""",
    )
    edit(
        "        if (remote) {\n            const uint4 bulk",
        "        {\n            const uint4 bulk",
    )
    a = code.index("    prefill_detail::combine_early_wait<CombineThreads")
    b = code.index("\n}", a)
    edit(
        code[a:b],
        """    dg::comm::rank_barrier<R, true>(state->scatter_arrivals, epoch,
        reinterpret_cast<uint32_t*>(workspace));
    dg::moe_reduce_dispatch<true, 6, 5120, 256, 1, 128>(
        scatter.template get_base_ptr<const __ppu_bfloat16*>(), output.ids, output.weights,
        static_cast<__ppu_bfloat16*>(output.output), T, G, scatter.rank_idx, output.tokens,
        *reinterpret_cast<uint64_t*>(workspace));""",
    )

    # Moving the wait past the metadata loads is safe because FC1 has retired.
    # Do not move a single payload load above it or release the slot early.
    edit(
        "                __ppu_barrier_sync(kReadyBarrier + smem_stage, scatter_pipeline::kCtaThreads);",
        "",
    )
    edit(
        "offset_m + subtile_m_begin, subtile_m_begin, valid_rows, n_base, scatter_buffer);",
        "offset_m + subtile_m_begin, subtile_m_begin, valid_rows, n_base, scatter_buffer, smem_stage);",
    )
    edit(
        "layout::SymBuffer<kWorldSize> const& scatter_buffer) {\n        using namespace cute;\n        constexpr int kSmemM",
        "layout::SymBuffer<kWorldSize> const& scatter_buffer, int slot=0) {\n        using namespace cute;\n        constexpr int kSmemM",
    )
    i = code.index(
        "        CUTLASS_PRAGMA_UNROLL\n        for (int row_base",
        code.index("    CUTLASS_DEVICE void scatter_subtile"),
    )
    code = (
        code[:i]
        + """        if constexpr (kWarpPipeline)
            __ppu_barrier_sync(kReadyBarrier + slot, scatter_pipeline::kCtaThreads);
"""
        + code[i:]
    )

    # Hold the previous FP32 accumulators until the next tile's prologue.
    # A zero pending_count makes the first callback a no-op. The final call
    # drains the entire remaining tile before joining the free barriers.
    edit(
        "                    Mma tiled_mma;\n                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));\n",
        "",
    )
    edit(
        "                #pragma clang loop licm(disable)",
        """                Mma tiled_mma;
                Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
                uint32_t pending_m = 0, pending_count = 0;
                Epilogue sink{epilogue_params, shared.epilogue};
                auto drain = [&](int lo, int hi) {
                    sink.produce(TileShape{}, pending_m, accum, tiled_mma, tid, epilogue_smem,
                                 pending_count, sequence, lo, hi);
                };
                #pragma clang loop licm(disable)""",
    )
    edit(
        "                    auto residue = Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf);",
        "                    auto residue = Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf, drain);",
    )
    edit(
        "epilogue.produce(TileShape{}, m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);",
        "pending_m = m_block; pending_count = m;",
    )
    edit(
        "                // Only producers drain",
        "                drain(0, 4);\n                // Only producers drain",
    )
    edit(
        "            uint32_t valid_rows, uint32_t& sequence) {",
        "            uint32_t valid_rows, uint32_t& sequence, int lo, int hi) {",
    )
    pos = code.index(
        "            const uint32_t subtile_m_begin =",
        code.index("    CUTLASS_DEVICE void produce("),
    )
    code = code[:pos] + "            if (step_m < lo || step_m >= hi) continue;\n" + code[pos:]
    edit("    clear(accumulators);", "")
    edit(
        "class BlockCoord, class Fragment>",
        "class BlockCoord, class Fragment, class Drain>",
    )
    edit(
        "Fragment& accumulators, int thread_idx, char* smem) {",
        "Fragment& accumulators, int thread_idx, char* smem, Drain drain) {",
    )
    edit(
        "size<2>(a), residue, thread_idx, smem);",
        "size<2>(a), residue, thread_idx, smem, drain);",
    )
    edit(
        "    class ResidueMNK\n  >\n  CUTLASS_DEVICE void\n  operator() (",
        "    class ResidueMNK, class Drain\n  >\n  CUTLASS_DEVICE void\n  operator() (",
    )
    edit("      char *smem_buf)\n  {", "      char *smem_buf, Drain drain)\n  {")
    edit(
        "      cp_async_fence();\n      --k_tile_count;",
        """      cp_async_fence();
      if (k_pipe == 0) drain(0, 2);
      if (k_pipe == 2) drain(2, 4);
      --k_tile_count;""",
    )
    edit(
        "    // MMA Atom partitioning",
        "    clear(accum);\n    // MMA Atom partitioning",
    )
    return code


# Private FC2-to-Combine storage for the EP8 prefill specialization.
#
# Each contiguous 256-element BF16 vector is one warp store. Neighbouring
# vectors cover the six routes for the same token and column tile.
# Each token rotates its 20 column tiles to avoid a common sector offset
# across simultaneously scattered rows. All writers
# and readers use the same bijection, including the masked reduction path.
# No writer or reader outside this translation unit may interpret the buffer.
def pack_returns(code: str) -> str:
    def edit(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise RuntimeError(f"Unexpected SAIL return layout near {old[:64]!r}")
        code = code.replace(old, new)

    # n_base is the first column in an aligned BN=256 tile. The lane
    # offset is added only once. The allocation size is unchanged.
    edit("get_base_ptr<__ppu_bfloat16*>() + n_base;", "get_base_ptr<__ppu_bfloat16*>();")
    start = code.index(
        "                    if constexpr (kWideScatterOffset)",
        code.index("void scatter_subtile"),
    )
    end = code.index("                    const auto* source =", start)
    edit(
        code[start:end],
        """                    static_assert(kSmemN == 256 && kVector == 8);
                    // interleave() provides the sector base in token_idx,
                    // and the circular shift in topk_idx. Both terms are <20.
                    uint32_t tile = n_base / 256u + token_info.topk_idx;
                    tile -= (tile >= 20u ? 20u : 0u);
                    destination += (token_info.token_idx + tile * 6u) * 256u + column;
""",
    )
    edit(
        "input + slots[index] * kHidden + column, remote_slots[index]",
        """input + ((token * 20 + (column / 256 + token % 20) % 20) * 6 + index) * 256
                      + column % 256, remote_slots[index]""",
    )
    return code


SCATTER = r"""#pragma once
// Each lane contributes 8 adjacent BF16 values. Preserve the destination
// computed by SAIL for that lane, including rank, route slot and row.
// Only the cache policy changes. Publication stays in scatter_release.
__device__ __forceinline__ void ts_scatter_bf16x8(void *dst, uint4 value) {
    __ppu_remote_store_bulk_ncp_b32x4(static_cast<uint4 *>(dst), value);
}
"""


def batch_scale_writes(s: str) -> str:
    """Distribute up to 12 rows of paired FP4 scales across warp lanes.

    All lanes have the same reduced scales. Lane i keeps row i's two
    uint16 values. Write the valid rows after the loop, preserving the
    interleaved row stride. The deferred 64 rows use a separate path.
    """

    def edit(old: str, new: str) -> None:
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError("Unexpected 32K FC1 scale loop")
        s = s.replace(old, new)

    key = "    #pragma unroll 1\n    for (int step_m"
    edit(key, "    uint32_t pending_scales = 0;\n" + key)
    i = s.index("      // 5-0. dump ")
    j = s.index("      static_assert(!IsNBoundary && WARP_ITER_NUM_N==4);", i)
    s = (
        s[:i]
        + """      static_assert(SCALE_WARP_ITER_NUM_N==2 && !IsBlockN64);
      uint32_t low=*reinterpret_cast<uint16_t*>(&scale_e8m0s[0]);
      uint32_t high=*reinterpret_cast<uint16_t*>(&scale_e8m0s[1]);
      if (lane_idx==step_m) pending_scales=low|(high<<16);
"""
        + s[j:]
    )
    edit(
        "      scale_row += WARP_NUM * jump;\n    }",
        """    }
    if (lane_idx<num_iter_m) {
      auto pos=scale_row+lane_idx*WARP_NUM*jump;
      gSFD_ptr[pos]=uint16_t(pending_scales);
      gSFD_ptr[pos+SFM]=uint16_t(pending_scales>>16);
    }""",
    )
    return s


def defer_half_tile(s: str) -> str:
    """For large inputs, quantize 128 rows during the following AIU prologue.

    Leave rows 128..191 in B stage 2 and one KiB of padding. Stages
    0 and 1 can fill independently. Synchronize all readers before stage
    2 starts. The final 64 rows use the original nonaliasing tail.
    """

    def change(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError(f"Unexpected FC1 window near {old[:64]!r}")
        s = s.replace(old, new)

    change(
        "    cute::array_aligned<ElementSFA, cute::cosize_v<SmemLayoutSFA>> smem_sfa;",
        """    // Previous 64x132 floats occupy B stage 2 plus the extra KiB.
    unsigned char late_pad[1024];
    cute::array_aligned<ElementSFA, cute::cosize_v<SmemLayoutSFA>> smem_sfa;""",
    )
    change(
        "    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);",
        """    static_assert(sizeof(SharedStorage::smem_a)==96*1024 && sizeof(SharedStorage::smem_b)==96*1024);
    static_assert(offsetof(SharedStorage,smem_b)==96*1024 && offsetof(SharedStorage,smem_sfa)>=193*1024);
    static_assert(cute::stride<2>(SmemLayoutB{})*sizeof(ElementB)==32*1024);
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);""",
    )
    change(
        "warp_iter_m == 3 ? 220 * 256 : warp_iter_m * act_layout_stride_warp_iter_m",
        "warp_iter_m == 3 ? 220 * 256 : warp_iter_m == 2 ? 160 * 256 : warp_iter_m * act_layout_stride_warp_iter_m",
    )
    change(
        "min(12, cute::ceil_div(rows_left, WARP_NUM))",
        "min(8, cute::ceil_div(rows_left, WARP_NUM))",
    )
    change(
        "m_block * 2 + 192 * prevJump : m_block * BM + 192",
        "m_block * 2 + 128 * prevJump : m_block * BM + 128",
    )
    change(
        "prevCount = int(get<0>(residue)) - 192;",
        "prevCount = int(get<0>(residue)) - 128;",
    )
    change(
        "auto* tail = reinterpret_cast<const float*>(smem_buf + 220 * 1024);",
        "auto* tail = reinterpret_cast<const float*>(smem_buf + (begin<64 ? 160*1024 : 220*1024-64*132*4));",
    )
    change(
        "                            drain(0, 64);",
        "                            drain(0, 64); drain(64,128);",
    )
    split = "if(k_pipe==0) drain(0,32); if(k_pipe==1) drain(32,64);"
    change(
        "      if (k_pipe == 0) drain(0, 32);\n      if (k_pipe == 2) drain(32, 64);",
        """      """
        + split
        + """
      // All readers must retire before AIU reclaims B stage 2.
      if(k_pipe==1) sync_compute_group();
      if(k_pipe==2) drain(64,128);""",
    )
    return s


def publish_after_store(s: str) -> str:
    """Drain each producer warp's TSM stores before its nonblocking arrival."""
    key = "                __ppu_barrier_arrive(kReadyBarrier + smem_stage, scatter_pipeline::kCtaThreads, 0);"
    if s.count(key) != 1:
        raise RuntimeError("Unexpected FC2 ready protocol")
    return s.replace(
        key,
        """                // Nonblocking arrivals must not overtake the last shared stores.
                __ppu_wait_tsmcnt(0);
"""
        + key,
    )


def pair_rows(s: str) -> str:
    """Interleave two independent rows of the immediate 128-row quantization.

    Each row still uses four independent 32-element amax groups. The deferred
    loop stays single-row. Never fetch a padded row for an odd tail.
    """

    def edit(a: str, b: str) -> None:
        nonlocal s
        if s.count(a) != 1:
            raise RuntimeError(f"Unexpected FC1 quantization near {a[:64]!r}")
        s = s.replace(a, b)

    edit(
        "constexpr uint32_t offset = step_n * QUANT_LAYOUT_STRIDE_WARP_ITER_N;",
        "constexpr uint32_t offset = (step_n%4) * QUANT_LAYOUT_STRIDE_WARP_ITER_N + (step_n/4)*16*132;",
    )
    edit(
        "cute::for_each(make_int_sequence<2>{}, [&](auto h){",
        "cute::for_each(make_int_sequence<WARP_ITER_NUM_N/2>{}, [&](auto h){",
    )
    start = s.index("    #pragma unroll 1\n    for (int step_m")
    end = s.index("    if (lane_idx<num_iter_m)", start)
    s = (
        s[:start]
        + """    auto put = [&](int i, auto count) {
      constexpr int rows=decltype(count)::value;
      float rc[4*rows];uint32_t bits[4*rows];uint8_t val[4*rows];
      VectorTypeOutputScale sf[2*rows];
      downcast_to_mxfp4<4*rows,32>(smem_act_tensor_ptr_iter+i*16*132,rc,bits,val,sf);
      #pragma unroll
      for(int j=0;j<rows;++j){
        uint32_t a=*reinterpret_cast<uint16_t*>(&sf[2*j]);
        uint32_t b=*reinterpret_cast<uint16_t*>(&sf[2*j+1]);
        if(lane_idx==i+j) pending_scales=a|(b<<16);
        auto* p=gD_ptr_iter+(i+j)*out_quant_layout_stride_warp_iter_m+(lane_idx&1)*16;
        p[0]=val[4*j]; p[32]=val[4*j+2];
      }
    };
    #pragma unroll 1
    for(int i=0;i+1<num_iter_m;i+=2) put(i,Int<2>{});
    if(num_iter_m&1) put(num_iter_m-1,Int<1>{});
"""
        + s[end:]
    )
    return s


def cross_tile(s: str) -> str:
    """Overlap the previous tile's FP4 epilogue with three AIU groups.

    In KiB, the four 64-row activation bands occupy [32,65), [65,98),
    [162,195) and [220,253). A and B start at 0 and 98. Their three
    stages consume 32 KiB each. The scale buffers start at or above 195.
    The ticket barrier publishes the activation. The first release lets
    warp 0 reclaim A1 after the first 160 rows. The second lets warps 0 and 1 reclaim A2 and B2.
    The first 128 rows pair adjacent warp iterations. Remaining rows and
    odd tails are scalar. The final band is disjoint. A failed ticket drains all remaining rows.
    """

    def edit(old: str, new: str) -> None:
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError(f"Unexpected EP8 FC1 layout near {old[:56]!r}")
        s = s.replace(old, new)

    # Leave activation stores in place, move the remaining quantization.
    a = s.index("    // 1. The input of Quantizationg tensor Layout")
    b = s.index("  template<\n    class ProblemShapeMNKL,", a)
    s = s[:a] + "  }\n\n" + s[b:]
    key = "    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;"
    edit(key, "    unsigned char pad_a[2048];\n" + key)
    edit(
        "offsetof(SharedStorage,smem_b)==96*1024 && offsetof(SharedStorage,smem_sfa)>=193*1024",
        "offsetof(SharedStorage,smem_b)==98*1024 && offsetof(SharedStorage,smem_sfa)>=195*1024",
    )
    key = "    static_assert(cute::stride<2>(SmemLayoutB{})"
    edit(
        key,
        "    static_assert(cute::stride<2>(SmemLayoutA{})*sizeof(ElementA)==32*1024);\n" + key,
    )
    edit(
        "warp_iter_m == 2 ? 160 * 256 : warp_iter_m * act_layout_stride_warp_iter_m",
        "warp_iter_m == 2 ? 162 * 256 : 32 * 256 + warp_iter_m * act_layout_stride_warp_iter_m",
    )
    edit(
        "m_block * 2 + 128 * prevJump : m_block * BM + 128",
        "m_block * 2 : m_block * BM",
    )
    edit(
        "prevCount = int(get<0>(residue)) - 128;",
        "prevCount = min(int(get<0>(residue)),256);",
    )
    edit(
        "                    prevRow += ((tid / 32) / 2) * prevJump * 2 + (tid / 32) % 2;",
        "\n                    prevRow += ((tid / 32) / 2) * prevJump * 2 + (tid / 32) % 2;",
    )
    edit("drain(0, 64); drain(64,128);", "drain(0,128); drain(128,192); drain(192,256);")
    a = s.index("            auto drain = ")
    b = s.index("            auto* tickets =", a)
    s = (
        s[:a]
        + """            auto drain = [&](int begin, int end) {
                const int lane=tid%32, warp=tid/32;
                const int origin=begin<128 ? 32*1024 : (begin<192 ? 162*1024-128*528 : 220*1024-192*528);
                auto* tail=reinterpret_cast<const float*>(smem_buf+origin);
                auto emit=[&](int j,auto n) {
                    constexpr int R=decltype(n)::value;
                    float rc[4*R]; uint32_t bits[4*R]; uint8_t val[4*R];
                    typename Epilogue::VectorTypeOutputScale sf[2*R];
                    Epilogue::template downcast_to_mxfp4<4*R,32>(tail+j*132+lane,rc,bits,val,sf);
                    #pragma unroll
                    for(int r=0;r<R;++r){
                        int pos=prevRow+((j&~15)+r*16)*prevJump;
                        #pragma unroll
                        for(int q=0;q<2;++q)
                            epilogue_params.ptr_SFD[pos+(prevCol*2+q)*epilogue_params.shape_m]=*reinterpret_cast<uint16_t*>(&sf[2*r+q]);
                        auto* p=epilogue_params.ptr_D+pos*(N/4)+prevCol*64+(lane&1)*16+(lane>>1);
                        p[0]=val[4*r];p[32]=val[4*r+2];
                    }
                };
                int j=begin+warp,stop=min(prevCount,end);
                if(begin==0){
                    #pragma unroll 1
                    for(;j+16*(2-1)<stop;j+=16*2) emit(j,cute::Int<2>{});
                }
                #pragma unroll 1
                for(;j<stop;j+=16)emit(j,cute::Int<1>{});
            };
"""
        + s[b:]
    )
    a = s.index("      if(k_pipe==0) drain(0,32);")
    b = s.index("      --k_tile_count;", a)
    return (
        s[:a]
        + """      if(k_pipe==0) {
        drain(0,128);drain(128,160);
        __ppu_wait_tsmcnt(0);
        if (warp_idx<1) __ppu_barrier_sync(4,512);
        else __ppu_barrier_arrive(4,512,0);
      }
      if(k_pipe==1) {

        drain(160,192);
        __ppu_wait_tsmcnt(0);
        if (warp_idx<2) __ppu_barrier_sync(5,512);
        else __ppu_barrier_arrive(5,512,0);
      }
      if(k_pipe==2) drain(192,256);
"""
        + s[b:]
    )


def release_bf16(s: str) -> str:
    """Retire a local slot as soon as its rows have been read.

    Keep all remote stores, the system fence and the final arrival intact.
    Invalid rows still have an allocated 32x256 shared slot. No metadata
    load or remote write may escape the original valid-row predicate.
    """

    def edit(old: str, new: str) -> None:
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError(f"Unexpected EP8 FC2 layout near {old[:56]!r}")
        s = s.replace(old, new)

    edit(
        "                __ppu_barrier_arrive(kFreeBarrier + smem_stage, scatter_pipeline::kCtaThreads, 0);",
        "",
    )
    mark = "            __ppu_barrier_sync(kReadyBarrier + slot, scatter_pipeline::kCtaThreads);"
    edit(
        mark,
        mark
        + """
        int4 block_data[kRowsPerSubtile];
        CUTLASS_PRAGMA_UNROLL
        for (int j=0;j<kRowsPerSubtile;++j) {
            int r=row_lane+j*kRowsPerIteration;
            block_data[j]=*reinterpret_cast<const int4*>(&shared_accumulator_stage(r,column));
        }
        #pragma unroll
        for(int j=0;j<kRowsPerSubtile;++j)
            asm volatile("" :: "v"(block_data[j].x), "v"(block_data[j].y), "v"(block_data[j].z), "v"(block_data[j].w));
        __ppu_wait_tsmcnt(0);
        __ppu_barrier_arrive(kFreeBarrier+slot,scatter_pipeline::kCtaThreads,0);
""",
    )
    edit(
        "                            value.packed = *reinterpret_cast<const int4*>(source);",
        "                            value.packed = block_data[row_base/kRowsPerIteration+pair];",
    )
    return s
