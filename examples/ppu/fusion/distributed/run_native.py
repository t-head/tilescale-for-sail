"""Multi-PPU numerical checks and optional interleaved timings for opt-in plans."""

from functools import partial
import argparse
import json
import os

import torch
import torch.distributed as dist

from tilescale.ppu.collectives import allgather, allreduce
from tilescale.ppu.kernels.native.reduce import AllReduce
from tilescale.ppu.kernels.native import sequence
from tilescale.ppu.kernels.sp import attention, gdn
from tilescale.ppu.runtime import DistributedContext
from tilescale.ppu.runtime.group import collectively


def verify(ctx, name, out, ref, atol=0.02):
    collectively(ctx.group, lambda: torch.testing.assert_close(out, ref, atol=atol, rtol=0.02), name)
    if ctx.rank == 0:
        print("PASS", name, flush=True)


def replay(ctx, name, call, x, ref, atol=0.02):
    # Caller already ran eager warmup. Exercise generation reuse and
    # detect stale result buffers by reversing the sign of the input.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = call()
    for sign in (-1, 1):
        x.neg_()
        graph.replay()
        verify(ctx, name + "_graph", result, ref * sign, atol)


def sequence_cases(ctx, rand):
    q, k, v = [rand(1, 3, 7, 32) for _ in range(3)]
    for causal in (False, True):
        expected = attention.allgather_attention(q, k, v, causal=causal)
        verify(ctx, f"ring_{causal}", sequence.ring_attention(q, k, v, causal=causal), expected)
    query = q[:, :, :1].contiguous()
    dist.broadcast(query, 0)
    keys, values = [allgather(t).permute(1, 2, 0, 3, 4).flatten(2, 3) for t in (k, v)]
    ref = torch.nn.functional.scaled_dot_product_attention(query.float(), keys.float(), values.float()).bfloat16()
    verify(ctx, "decode", sequence.flash_decode(query, k, v), ref)
    # Rank zero has no cached KV. Each query must still use the global maximum.
    part = slice(0, 0) if ctx.rank == 0 else slice(None)
    ref = torch.nn.functional.scaled_dot_product_attention(query.float(), keys[:, :, 7:].float(), values[:, :, 7:].float()).bfloat16()
    verify(ctx, "decode_empty", sequence.flash_decode(query, k[:, :, part].contiguous(), v[:, :, part].contiguous()), ref)
    k = torch.nn.functional.normalize(k.float(), dim=-1).bfloat16()
    decay = -torch.rand(q.shape[:-1], device=q.device)
    beta = torch.rand_like(decay)
    expected = gdn.gated_delta(q, k, v, decay, beta)
    output = sequence.gated_delta(q, k, v, decay, beta)
    verify(ctx, "gdn", output, expected)


def tp_cases(ctx, rand, args):
    from tilescale.ppu.kernels.native.projection import Projection
    from tilescale.ppu.kernels.tp.projection import gemm_allreduce
    from tilescale.ppu.profiler.distributed_timing import measure

    p = ctx.world_size
    m, n, k = 128, 4096, 256
    x, w = rand(m, k).sign(), rand(n, k).sign()
    for mode in ("ag", "ar", "qkv", "o"):
        if mode == "ag":
            ref = allgather(x).flatten(0, 1) @ w.t()
            data, weight = x, w
        elif mode == "ar":
            ref = allreduce(x @ w.t())
            data, weight = x, w
        elif mode == "qkv":
            data, weight = x, rand(3 * n, k).sign()
            ref = allgather((x @ weight.t()).reshape(m, 3, p, -1))[:, :, :, ctx.rank].flatten(0, 1).transpose(0, 1)
        else:
            data, weight = rand(p * m, k // p).sign(), w
            ref = allgather(data.view(p, m, -1))[:, ctx.rank].transpose(0, 1).flatten(1) @ w.t()
        plan = Projection(ctx, mode, m, n, k)
        verify(ctx, mode, plan(data, weight), ref, 0)
        if args.graph:
            replay(ctx, mode, partial(plan, data, weight), data, ref, 0)
        if mode == "ar" and p == 8:
            from tilescale.ppu.kernels.native.ar8 import GemmAllReduce8

            fast = GemmAllReduce8(ctx, m, n, k)
            verify(ctx, "ar8", fast(data, weight), ref, 0)
            if args.graph:
                replay(ctx, "ar8", partial(fast, data, weight), data, ref, 0)
            # Check both weight layouts and change the weights between replays.
            for rows in (128, 512):
                a, b = rand(rows, 1536).sign(), rand(4096, 1536).sign()
                expected = allreduce((a @ b.t()).float()).bfloat16()
                for packed in (False, True):
                    weight_view = b.t().contiguous() if packed else b
                    pull = GemmAllReduce8(ctx, rows, 4096, 1536, weight_kn=packed)
                    call = partial(pull, a, weight_view)
                    name = f"ar8_pull_{rows}_{'kn' if packed else 'nk'}"
                    verify(ctx, name, call(), expected, 0)
                    if args.graph:
                        replay(ctx, name, call, weight_view, expected, 0)
            # Exercise the general column layout with an odd count of row tiles.
            x_tail, w_tail = rand(192, 96).sign(), rand(1024, 96).sign()
            general = GemmAllReduce8(ctx, 192, 1024, 96)
            expected = allreduce((x_tail @ w_tail.t()).float()).bfloat16()
            verify(ctx, "ar8_columns", general(x_tail, w_tail), expected, 0)
            if args.graph:
                replay(ctx, "ar8_columns", partial(general, x_tail, w_tail), x_tail, expected, 0)
        if args.samples and mode == "ar":
            paths = {"stripes": partial(plan, data, weight)}
            if p == 8:
                paths["ar8"] = partial(fast, data, weight)
            for chunks in (1, 2, 4):
                paths[f"pccl_{chunks}"] = partial(gemm_allreduce, data, weight.t().contiguous(), chunks=chunks)
            stats = measure(paths, 10, args.samples, ctx.device)
            if not ctx.rank:
                print(json.dumps(stats), flush=True)


def fp8_cases(ctx, rand, args):
    from tilescale.ppu.kernels.native.low_precision import FP8AllGather, _pack
    from tilescale.ppu.kernels.tp.projection import pack_fp8, unpack_fp8

    x, w = rand(64, 128), rand(256, 128)
    # The first row contains values on either side of an E4M3 tie.
    x[0].zero_()
    x[0, 0], x[0, 1] = 3.0625, -2.515625
    x[1].zero_()
    for mx in (False, True):
        plan = FP8AllGather(ctx, 64, w, mx=mx, workers=3, chunks=2)
        raw, scales = _pack(x, mx)
        payload, reference = pack_fp8(x, mx=mx)

        def exact(raw=raw, scales=scales, payload=payload, reference=reference):
            torch.testing.assert_close(raw, payload.reshape_as(raw), atol=0, rtol=0)
            torch.testing.assert_close(scales, reference.reshape_as(scales), atol=0, rtol=0)

        collectively(ctx.group, exact, "FP8 packing")
        a, b = [unpack_fp8(*pack_fp8(t, mx=mx), torch.float32) for t in (x, w)]
        ref = allgather(a).flatten(0, 1) @ b.t()
        verify(ctx, f"fp8_mx={mx}", plan(x).float(), ref, 0.035)
        if args.graph:
            replay(ctx, f"fp8_mx={mx}", partial(plan, x), x, ref.bfloat16(), 0.035)


def direct_return_cases(ctx, rand, args):
    """Exercise direct FC2 writes with masks, duplicate routes, idle ranks and a short final chunk."""
    from tilescale.ppu.kernels.native.pipeline import PipelinedExperts

    h, width, capacity = 2048, 128, 33
    tokens = 0 if ctx.rank == 0 else 37
    ids = torch.zeros((tokens, 2), device=ctx.device, dtype=torch.int64)
    ids[1::3, 1] = -1
    ids[2::5, 0] = 1
    scores = torch.rand(ids.shape, device=ctx.device)
    x = rand(tokens, h)
    w1, w2 = rand(1, 2 * width, h) / h**0.5, rand(1, h, width) / width**0.5
    plan = PipelinedExperts(ctx, ids, 1, h, width, capacity=capacity, splits=2)
    call = partial(plan, x, w1, w2, scores)
    expected = call(overlap=False).clone()
    verify(ctx, "fc2_direct_serial", call(overlap=False, fuse_return=True), expected, 0)
    verify(ctx, "fc2_direct_overlap", call(), expected, 0)
    if args.graph:
        replay(ctx, "fc2_direct_overlap", call, scores, expected, 0)


def ep_cases(ctx, rand, args):
    from tilescale.ppu.kernels.native.experts import RoutedExperts, GroupedGemm
    from tilescale.ppu.kernels.ep.grouped import grouped_gemm

    n = 128
    x = rand(71, n)
    w = rand(3, 256, n) / 16
    ids = torch.arange(len(x), device=x.device) % 2
    local = GroupedGemm(ids, 3, 256, n, workers=3)
    verify(ctx, "grouped", local(x, w), grouped_gemm(x, ids, w.transpose(1, 2)))
    if args.graph:
        replay(ctx, "grouped", partial(local, x, w), x, grouped_gemm(x, ids, w.transpose(1, 2)))
    from tilescale.ppu.kernels.native.grouped import IndexedGemm

    indexed = IndexedGemm(ids, 3, 256, n)
    expected = grouped_gemm(x, ids, w.transpose(1, 2))
    verify(ctx, "indexed", indexed(x, w), expected)
    if args.graph:
        replay(ctx, "indexed", partial(indexed, x, w), x, expected)
    w2 = rand(3, n, n) / 16
    weights1, weights2 = [allgather(t).flatten(0, 1) for t in (w, w2)]
    tokens = 0 if ctx.rank == 0 else 71
    x = x[:tokens]
    ids = torch.randint(0, ctx.world_size * 3, (tokens, 2), device=x.device)
    ids[:66] = 0
    ids[-1:, -1] = -1
    scores = torch.rand(ids.shape, device=x.device)
    op = RoutedExperts(ctx, ids, 3, n, n, capacity=67, workers=3)
    if ctx.world_size == 8:
        from tilescale.ppu.kernels.native.pipeline import PipelinedExperts

        pipeline = PipelinedExperts(ctx, ids, 3, n, n, capacity=67, splits=2)
    for scale in (1.0, 0.5):
        data = x * scale
        ref = torch.zeros_like(data, dtype=torch.float32)
        for slot in range(2):
            choice = ids[:, slot]
            gate, up = grouped_gemm(data, choice.clamp_min(0), weights1.transpose(1, 2)).float().chunk(2, -1)
            act = (torch.nn.functional.silu(gate) * up).bfloat16()
            part = grouped_gemm(act, choice.clamp_min(0), weights2.transpose(1, 2))
            ref += part.float() * scores[:, slot, None] * (choice >= 0)[:, None]
        verify(ctx, f"routed_{scale}", op(data, w, w2, scores).float(), ref, 0.04)
        if args.graph:
            replay(ctx, "routed", partial(op, data, w, w2, scores), scores, ref.bfloat16(), 0.04)
        if ctx.world_size == 8:
            call = partial(pipeline, data, w, w2, scores)
            verify(ctx, "packed_serial", call(overlap=False).float(), ref, 0.04)
            verify(ctx, "packed_overlap", call().float(), ref, 0.04)
            if args.graph:
                replay(ctx, "packed_overlap", call, scores, ref.bfloat16(), 0.04)


def run(ctx, args):
    def rand(*shape):
        return torch.randn(*shape, device=ctx.device, dtype=torch.bfloat16)

    torch.manual_seed(523 + ctx.rank)
    if args.case in ("all", "ar"):
        plan = AllReduce(ctx, 128, 4096)
        x = rand(128, 4096).sign()
        ref = allreduce(x)
        for name in plan.paths:
            verify(ctx, name, plan(x, path=name), ref, 0)
            if args.graph:
                replay(ctx, name, partial(plan, x, path=name), x, ref, 0)
        if args.samples:
            stats = plan.calibrate(x, samples=args.samples)
            if not ctx.rank:
                print(json.dumps({"selected": plan.selected, "stats": stats}), flush=True)
    if args.case in ("all", "sp"):
        sequence_cases(ctx, rand)
    if args.case in ("all", "ep"):
        ep_cases(ctx, rand, args)
        if ctx.world_size == 8:
            direct_return_cases(ctx, rand, args)
    if args.case in ("all", "fp8"):
        fp8_cases(ctx, rand, args)
    if args.case in ("all", "tp"):
        tp_cases(ctx, rand, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", "ar", "sp", "tp", "fp8", "ep"), default="all")
    parser.add_argument("--graph", action="store_true", help="Replay reduction, expert and projection plans on changed inputs")
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--backend", choices=("ipc", "sailshmem"), default="ipc")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    if dist.get_world_size() not in (2, 4, 8):
        raise ValueError("Use two, four or eight PPU ranks for the fixed test shapes")
    try:
        with torch.cuda.stream(torch.cuda.Stream()), DistributedContext(backend=args.backend) as ctx:
            run(ctx, args)
    finally:
        dist.destroy_process_group()
