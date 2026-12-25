"""Native MXFP4 x MXFP4 routed projections on a single 64-rank FABRIC domain."""

from functools import lru_cache

import tilelang
from tilelang.ppu import language as T
import torch

from . import ep64_decode as d
from .ep64_decode import H, I, R, TOPK, ST_EPOCH, ST_SLOT0, ST_SLOT1, ST_TOTAL
from .ep64_intrinsics import DSV41_EP64_INTRINSICS, jit_target
from .w4a4_intrinsics import MXFP4_SOURCE, MXFP4_STAGE


@lru_cache(maxsize=48)
def compile_projection(down, bm, capacity, max_rows, max_tiles, part=0, *, unroll_ring=True, wave=0, fold=False):
    """Persistent dynamic work queue. Each job owns exactly one 256-column stripe."""
    assert bm in (32, 64, 128) and part in ((0,) if down else (0, 1, 2))
    # wave=1 owns a prefix, wave=2 its complement. The two queues must
    # use the same expert order, row extent and BM. Gather splitting
    # instead orders the FC1 queue by physical row and is incompatible.
    assert wave in (0, 1, 2)
    assert not fold or (down and wave == 1)
    assert not wave or (part == 0 and bm == 128)
    n, k = (H, I) if down else (2 * I, H)
    bn, bk = 256, 128
    explicit = bm >= 64
    stages = 4 if bm == 128 and not down else 2
    step_k = stages if unroll_ring else 1
    assert k % (bk * step_k) == 0
    threads = 256 if bm == 128 else 128
    # A 4-stage FC1 ring and its FP32 gated output both use 64 KiB
    # for the B panels or output. FC2 keeps the shorter two-stage ring.
    grid = 39 * (2 if bm == 128 else 4)
    stripes = n // bn
    up_stripes = (2 * I) // bn
    down_stripes = H // bn
    if wave:
        # The first full FC1 wave makes at least one FC2 wave ready.
        assert (grid // up_stripes) * down_stripes >= grid
    count = d.C_N_BIG2 if down else d.C_N_BIG
    load = f"ts_load_stage<{bm}, {n}, {k}, {threads}>"
    result_cols = bn if down else bn // 2
    result_type = "bfloat16" if down else "float32"
    _, _, _, _, off_out, _, slot_stride, _ = d._ep64_sym_layout(capacity, TOPK, 8, pull_only=True)
    source = DSV41_EP64_INTRINSICS + MXFP4_SOURCE + (MXFP4_STAGE if explicit else "")

    @tilelang.jit(
        target=jit_target(),
        pass_configs={
            "tl.disable_aiu_lower": False,
            # BM64 and BM128 explicitly fence each panel before reuse and after the
            # asynchronous wait. BM32 uses TileLang's generated pipeline.
            "tl.disable_thread_storage_sync": explicit,
            "tl.enable_aggressive_shared_memory_merge": bm != 32,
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
                tx = T.get_thread_binding()
                ep = T.call_extern("int32", "ppu_gpu_ld_acq_i32", T.access_ptr(state[ST_EPOCH], "r")) + 1
                slot = ep & 1
                base = T.if_then_else(slot == 0, ST_SLOT0, ST_SLOT1)
                first = state[base + d.C_SPLIT_TILE] if part == 2 else 0
                end = state[base + d.C_SPLIT_TILE] if part == 1 else state[base + count]
                jobs = (end - first) * stripes
                if wave:
                    # FC1 can end a full wave inside a tile. FC2 consumes
                    # only complete tiles from the beginning of the queue.
                    up_jobs = end * up_stripes
                    if down:
                        cut = T.if_then_else((up_jobs >= grid) & (up_jobs % grid != 0), jobs % grid, 0)
                    else:
                        cut = (up_jobs // grid) * grid
                    begin_job = cut if wave == 2 else 0
                    total = cut if wave == 1 else jobs - cut
                else:
                    begin_job = 0
                    total = jobs
                if explicit:
                    aa = T.alloc_shared((stages, bm, bk), T.float4_e2m1fn)
                    bb = T.alloc_shared((stages, bn, bk), T.float4_e2m1fn)
                    asf = T.alloc_shared((2 * stages, bm), T.uint16)
                    bsf = T.alloc_shared((2 * stages, bn), T.uint16)
                else:
                    aa = T.alloc_shared((bm, bk), T.float4_e2m1fn)
                    bb = T.alloc_shared((bn, bk), T.float4_e2m1fn)
                    asf = T.alloc_shared((bk // 64, bm), T.uint16)
                    bsf = T.alloc_shared((bk // 64, bn), T.uint16)
                acc = T.alloc_fragment((bm, bn), T.float32)
                if explicit and not down:
                    result = T.view(bb, (bm, result_cols), result_type)
                else:
                    result = T.alloc_shared((bm, result_cols), result_type)
                if down and explicit:
                    # Keep the AIU ring aligned on builds with 64-byte panel placement.
                    # Reuse the address table only after every warp has completed
                    # the final return and reached the CTA barrier.
                    addrs = T.alloc_shared((128,), "uint64")
                    done = T.view(addrs, (256,), T.int32)
                else:
                    done = T.alloc_shared((1,), T.int32)
                if fold:
                    # Keep at most two early stripes per CTA. If the last
                    # FC1 wave leaves enough room, each active CTA gets one.
                    job_step = T.max(grid - (up_jobs % grid), (total + 1) // 2)
                    rounds = T.if_then_else((bx < total) & (bx < job_step), T.if_then_else(bx + job_step < total, 2, 1), 0)
                else:
                    job_step = grid
                    rounds = T.ceildiv(total - bx, grid)
                for it in T.serial(rounds):
                    job = begin_job + bx + it * job_step
                    tile = first + job // stripes
                    stripe = job % stripes
                    expert = queue[tile, 0]
                    row = queue[tile, 1]
                    valid = queue[tile, 2]
                    # Stage one aligned destination per live row before the K loop.
                    # The first CTA barrier publishes addresses to the return warps.
                    if down and explicit and tx < valid:
                        addrs[tx] = T.call_extern("uint64", "ts_dist_addr", T.access_ptr(peers[0], "r"), hits[row + tx], rank)
                    T.clear(acc)
                    if down and explicit and not unroll_ring:
                        # Issue panel p, consume p - (stages - 1). Fence readers
                        # before recycling the oldest panel, then drain to zero.
                        for p in T.serial(k // bk + stages - 1):
                            T.sync_threads()
                            if p < k // bk:
                                T.call_extern(
                                    "void",
                                    load,
                                    T.access_ptr(aa[p % stages, 0, 0], "w"),
                                    T.access_ptr(bb[p % stages, 0, 0], "w"),
                                    T.access_ptr(asf[p % stages * 2, 0], "w"),
                                    T.access_ptr(bsf[p % stages * 2, 0], "w"),
                                    T.access_ptr(a[0, 0], "r"),
                                    T.access_ptr(w[0, 0], "r"),
                                    T.access_ptr(sa[0, 0], "r"),
                                    T.access_ptr(sw[0, 0], "r"),
                                    max_rows,
                                    expert,
                                    stripe * bn,
                                    row,
                                    p,
                                )
                            if p >= stages - 1:
                                if p < k // bk:
                                    T.call_extern("void", "ts_stage_wait<1>")
                                else:
                                    T.call_extern("void", "ts_stage_wait<0>")
                                T.gemm(
                                    aa[(p + 1) % stages, :, :],
                                    bb[(p + 1) % stages, :, :],
                                    acc,
                                    T.bool(False),
                                    T.bool(True),
                                    scale_A=asf[((p + 1) % stages) * 2 : ((p + 1) % stages) * 2 + 2, :],
                                    scale_B=bsf[((p + 1) % stages) * 2 : ((p + 1) % stages) * 2 + 2, :],
                                )
                    elif explicit:
                        # Prime the ring once. Optional full rotations expose
                        # fixed shared-memory offsets while keeping the K order.
                        for p in T.unroll(stages - 1):
                            T.call_extern(
                                "void",
                                load,
                                T.access_ptr(aa[p % stages, 0, 0], "w"),
                                T.access_ptr(bb[p % stages, 0, 0], "w"),
                                T.access_ptr(asf[p % stages * 2, 0], "w"),
                                T.access_ptr(bsf[p % stages * 2, 0], "w"),
                                T.access_ptr(a[0, 0], "r"),
                                T.access_ptr(w[0, 0], "r"),
                                T.access_ptr(sa[0, 0], "r"),
                                T.access_ptr(sw[0, 0], "r"),
                                max_rows,
                                expert,
                                stripe * bn,
                                row,
                                p,
                            )
                        for group in T.serial(k // bk // step_k):
                            for sub in T.unroll(step_k):
                                j = group * step_k + sub
                                if stages == 2:
                                    # Fill both slots. Fence before reusing
                                    # the previous panel, then wait after issuing.
                                    T.sync_threads()
                                else:
                                    # FC1 keeps one spare slot. The wait also
                                    # fences readers of the previous panel.
                                    if j < k // bk - 2:
                                        T.call_extern("void", "ts_stage_wait<2>")
                                    elif j < k // bk - 1:
                                        T.call_extern("void", "ts_stage_wait<1>")
                                    else:
                                        T.call_extern("void", "ts_stage_wait<0>")
                                if j + stages - 1 < k // bk:
                                    p_next = j + stages - 1
                                    T.call_extern(
                                        "void",
                                        load,
                                        T.access_ptr(aa[p_next % stages, 0, 0], "w"),
                                        T.access_ptr(bb[p_next % stages, 0, 0], "w"),
                                        T.access_ptr(asf[p_next % stages * 2, 0], "w"),
                                        T.access_ptr(bsf[p_next % stages * 2, 0], "w"),
                                        T.access_ptr(a[0, 0], "r"),
                                        T.access_ptr(w[0, 0], "r"),
                                        T.access_ptr(sa[0, 0], "r"),
                                        T.access_ptr(sw[0, 0], "r"),
                                        max_rows,
                                        expert,
                                        stripe * bn,
                                        row,
                                        p_next,
                                    )
                                if stages == 2:
                                    if j < k // bk - 1:
                                        T.call_extern("void", "ts_stage_wait<1>")
                                    else:
                                        T.call_extern("void", "ts_stage_wait<0>")
                                T.gemm(
                                    aa[j % stages, :, :],
                                    bb[j % stages, :, :],
                                    acc,
                                    T.bool(False),
                                    T.bool(True),
                                    scale_A=asf[(j % stages) * 2 : (j % stages) * 2 + 2, :],
                                    scale_B=bsf[(j % stages) * 2 : (j % stages) * 2 + 2, :],
                                )
                    else:
                        for p in T.Pipelined(k // bk, num_stages=2):
                            # Logical FP4 element offsets can exceed INT_MAX for T=1536.
                            T.copy(a[T.cast(row, "int64"), p * bk], aa)
                            T.copy(w[expert * n + stripe * bn, p * bk], bb)
                            T.copy(sa[p * 2, row], asf)
                            T.copy(sw[expert * (k // 64) + p * 2, stripe * bn], bsf)
                            T.gemm(aa, bb, acc, T.bool(False), T.bool(True), scale_A=asf, scale_B=bsf)
                    if explicit:
                        # No warp may overwrite B until the last MMA has read it.
                        T.sync_threads()
                    if down:
                        T.copy(acc, result)
                    else:
                        # PPU m16n16k64 owns adjacent gate/up registers per lane.
                        # Only the activated FP32 half-tile needs to go through shared memory.
                        for m, col in T.Parallel(bm, bn):
                            if col % 2 == 0:
                                if explicit and not down:
                                    T.call_extern(
                                        "void", "ts_write_gate", T.access_ptr(result[0, 0], "w"), m, col, T.access_ptr(acc[m, col], "r")
                                    )
                                else:
                                    result[m, col // 2] = T.call_extern(
                                        "float32",
                                        "ts_gate",
                                        T.access_ptr(acc[m, col], "r"),
                                    )
                    T.sync_threads()
                    for step in T.serial(bm // (threads // 32)):
                        r = step * (threads // 32) + tx // 32
                        if r < valid:
                            if down:
                                dst = d.SYM_HEADER + slot * slot_stride + off_out + stripe * 128
                                if explicit:
                                    T.call_extern(
                                        "void",
                                        "ts_flush_512",
                                        T.access_ptr(result[r, 0], "r"),
                                        addrs[r],
                                        T.cast(dst, "uint64") * T.uint64(4),
                                    )
                                else:
                                    T.call_extern(
                                        "void",
                                        "ts_return_row",
                                        T.access_ptr(result[r, 0], "r"),
                                        T.access_ptr(peers[0], "r"),
                                        hits[row + r],
                                        rank,
                                        T.cast(dst, "uint64") * T.uint64(4),
                                    )
                            else:
                                if explicit:
                                    T.call_extern(
                                        "void",
                                        "ts_gate_pack_128",
                                        T.access_ptr(result[0, 0], "r"),
                                        r,
                                        T.access_ptr(mid[row + r, stripe * 64], "w"),
                                        T.access_ptr(smid[stripe * 2, row + r], "w"),
                                        max_rows,
                                    )
                                else:
                                    T.call_extern(
                                        "void",
                                        "ts_gate_pack",
                                        T.access_ptr(result[r, 0], "r"),
                                        T.access_ptr(mid[row + r, stripe * 64], "w"),
                                        T.access_ptr(smid[stripe * 2, row + r], "w"),
                                        max_rows,
                                    )
                    T.sync_threads()
                if down:
                    # Empty ranks also publish. Elect after all posted writes are globally visible.
                    T.call_extern("void", "ppu_wait_remote_stores")
                    T.call_extern("void", "ppu_warp_fence_sys_uncache")
                    T.sync_threads()
                    # Both parts drain stores. Only the suffix, launched
                    # after the stream join, may notify peers, even if empty.
                    if wave != 1:
                        if tx == 0:
                            done[0] = T.call_extern("int32", "ppu_gpu_add_acqrel_i32", T.access_ptr(state[base + d.C_FC2_DONE], "w"), 1)
                        T.sync_threads()
                        if done[0] == grid - 1 and tx < R:
                            peer = T.call_extern("uint64", "ppu_load_peer_addr", T.access_ptr(peers[0], "r"), (rank + tx) & 63)
                            flag = (d.SYM_RET_FLAG_OFF + rank * d.FLAG_STRIDE_U32) * 4
                            T.call_extern("void", "ppu_stbl_u32", peer + T.cast(flag, "uint64"), T.cast(ep, "uint32"))

        return ep64_mxfp4

    return build()


class TileScaleEp64W4A4MegaMoE:
    """Graph-capturable W4A4 routed experts. One in-flight call per workspace."""

    def __init__(self, device, rank, group, capacity):
        self.ws = d._DecodeEp64Workspace(
            device,
            rank,
            group,
            experts_per_rank=7,
            max_tokens=capacity,
            mxfp4=True,
        )

    def close(self):
        self.ws.close()

    def __call__(self, x, ids, weights, l1, l2, taken, out, **options):
        """Same packed-projection contract as the other routed plans."""
        if len(l1) != 2 or len(l2) != 2:
            raise ValueError("EP64 W4A4 requires 2 entries per packed projection")
        return self.forward_routed(x, ids, weights, *l1, *l2, taken=taken, out=out, **options)

    def forward_routed(
        self,
        x,
        phys_idx,
        weights,
        w13,
        sf13,
        w2,
        sf2,
        *,
        shared_fn=None,
        taken=None,
        out=None,
        max_tokens_global=None,
        projection_schedule="serial",
    ):
        """IDs are distinct per token, in [0,448) or -1. Counts accumulate per local expert.

        Use a common max_tokens_global for ragged batches. It affects only local scheduling.
        Experimental "split" and "overlap" use the same queue cuts for
        large batches. The former serializes the two middle launches.
        "fold" also caps the number of active CTAs in the early FC2 launch.
        """
        if projection_schedule not in ("serial", "split", "overlap", "fold"):
            raise ValueError("Expected serial, split, overlap or fold")
        from .weights import view_mxfp4_projection

        ws = self.ws
        if ws.ipc is None or ws.ipc.peers is None:
            raise RuntimeError("EP64 W4A4 workspace is closed")
        peers = ws.ipc.peers
        t, cap = x.shape[0], ws.max_tokens
        bound = t if max_tokens_global is None else max_tokens_global
        if not t <= bound <= cap:
            raise ValueError(f"Expected local T <= global bound <= {cap}")
        device = ws.state_i32.device

        def check(name, tensor, shape, dtype):
            if tensor.device != device or tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous {dtype} {shape} on {device}")
            if dtype == torch.bfloat16 and tensor.data_ptr() % 16:
                raise ValueError(f"{name} must be 16-byte aligned")

        check("x", x, (t, H), torch.bfloat16)
        check("phys_idx", phys_idx, (t, TOPK), torch.int64)
        check("weights", weights, (t, TOPK), torch.float32)
        if taken is not None:
            check("taken", taken, (7,), torch.int32)
        if out is None:
            out = torch.empty_like(x)
        check("out", out, (t, H), torch.bfloat16)
        fc1 = view_mxfp4_projection(w13, sf13, 2 * I, H, device)
        fc2 = view_mxfp4_projection(w2, sf2, H, I, device)
        bm = 32 if bound <= 20 else (64 if bound <= 48 else 128)
        # Four tiles fit one 78-CTA FC1 wave. With an FP8 expert, use
        # one Gather and leave the side stream free for the shared work.
        split_wave = projection_schedule != "serial" and bound >= 512
        head = 4 if shared_fn is None and bound >= 256 and not split_wave else 0
        common = dict(t_max=cap, e_slots=ws.e_slots)
        # Five packet segments improve warp utilization for small tiles.
        # Keep the whole-row path for BM128.
        split = bound <= 48
        disp = d.compile_ep64_disp_v4(
            tok_ctas=48 if bound <= 48 else (16 if bound <= 64 else 88),
            mxfp4=True,
            split_mxfp4=split,
            **common,
        )
        plan = d.compile_ep64_disp_barrier_plan(
            bm,
            bm,
            bm,
            bm,
            e_local=7,
            max_tiles=ws.max_tiles,
            gather_head=head,
            parallel_uniform=True,
            **common,
        )
        parts = (1, 2) if head else (0,)
        gather = [
            d.compile_ep64_gath_worker(
                e_local=7,
                max_rows=ws.max_rows,
                mxfp4=True,
                part=p,
                **common,
            )
            for p in parts
        ]
        shape = bm, cap, ws.max_rows, ws.max_tiles
        # In the first BM128 bucket, retain the serial projection loops.
        # Long queues benefit from unrolling only the shorter FC2 ring.
        rotate = bm == 64 or bound > 64
        if split_wave:
            up = [compile_projection(False, *shape, unroll_ring=rotate and bound <= 512, wave=w) for w in (1, 2)]
            early = compile_projection(True, *shape, unroll_ring=rotate, wave=1, fold=projection_schedule == "fold")
            down = compile_projection(True, *shape, unroll_ring=rotate, wave=2)
        else:
            # Only the validated large Decode buckets use the register epilogue.
            if bound in (512, 1024) and ws.max_rows % 128 == 0:
                from .w4a4_reg4 import compile_reg4_fc1

                up = [compile_reg4_fc1(ws.max_rows, ws.max_tiles, p) for p in parts]
            else:
                up = [compile_projection(False, *shape, p, unroll_ring=rotate and bound <= 512) for p in parts]
            down = compile_projection(True, *shape, unroll_ring=rotate)
        barrier = d.compile_ep64_ret_barrier()
        combine = d.compile_ep64_combine(**common)

        main = torch.cuda.current_stream(device)
        ids = phys_idx if t else ws.dummy_idx
        disp(
            x.view(torch.uint32) if t else ws.dummy_io,
            ids,
            ids.view(-1),
            weights if t else ws.dummy_w,
            ws.local_weights,
            ws.phys_lut,
            ws.rank_phys_range,
            ws.local_exp_cnt,
            peers,
            ws.state_i32,
            t,
            ws.e_phys_total,
            ws.rank,
        )
        shared = ws.dummy_io
        add = int(t > 0 and shared_fn is not None)

        def launch_shared():
            ws.ev_sh_fork.record(main)
            with torch.cuda.stream(ws.side_stream):
                ws.side_stream.wait_event(ws.ev_sh_fork)
                y = shared_fn(x)
                check("shared", y, (t, H), torch.bfloat16)
                shared = y.view(torch.uint32)
                ws.ev_sh_join.record(ws.side_stream)
            shared.record_stream(main)
            return shared

        # Tiny batches benefit from launching the shared work at dispatch.
        if add and bound <= 20:
            shared = launch_shared()
        plan(
            peers,
            ws.state_i32,
            ws.exp_cnt,
            ws.exp_base,
            ws.exp_rank_prefix,
            ws.tmap_big,
            ws.tmap_tail,
            ws.tmap_big2,
            ws.tmap_tail2,
            ws.dummy_taken if taken is None else taken,
            ws.rank,
            int(taken is not None),
        )

        gather_args = (peers, ws.state_i32, ws.exp_cnt, ws.exp_base, ws.exp_rank_prefix, ws.hit_meta, ws.grouped_a, ws.grouped_s, ws.rank)
        up_args = (
            ws.grouped_a.view(torch.int8),
            ws.grouped_s,
            *fc1,
            ws.mid_q,
            ws.mid_s,
            ws.hit_meta,
            ws.tmap_big,
            peers,
            ws.state_i32,
            ws.rank,
        )
        gather[0](*gather_args)
        if head:
            ws.gather_start.record(main)
            with torch.cuda.stream(ws.gather_stream):
                ws.gather_stream.wait_event(ws.gather_start)
                gather[1](*gather_args)
                ws.gather_done.record(ws.gather_stream)
        if add and bound > 20:
            shared = launch_shared()
        up[0](*up_args)
        if head:
            main.wait_event(ws.gather_done)
            up[1](*up_args)
        down_args = (ws.mid_q.view(torch.int8), ws.mid_s, *fc2, ws.mid_q, ws.mid_s, ws.hit_meta, ws.tmap_big2, peers, ws.state_i32, ws.rank)
        if split_wave:
            if projection_schedule in ("overlap", "fold"):
                # The Gather stream is unused in this schedule. Keep the
                # shared-expert stream independent until the usual join.
                ws.gather_start.record(main)
                up[1](*up_args)
                with torch.cuda.stream(ws.gather_stream):
                    ws.gather_stream.wait_event(ws.gather_start)
                    early(*down_args)
                    ws.gather_done.record(ws.gather_stream)
                main.wait_event(ws.gather_done)
            else:
                up[1](*up_args)
                early(*down_args)
        down(*down_args)
        barrier(peers, ws.state_i32, ws.rank)
        if add:
            main.wait_event(ws.ev_sh_join)
        combine(ws.local_weights, shared, out.view(torch.uint32) if t else ws.dummy_io, peers, ws.state_i32, t, ws.rank, add)
        return out
