"""Matched latency measurements for eight local PPUs."""

import argparse
from functools import partial
import json
import os
from statistics import median

import torch
import torch.distributed as dist

from tilescale.ppu.collectives import dispatch_plan
from tilescale.ppu.kernels.ep.grouped import dispatch_grouped_gemm, grouped_gemm, grouped_gemm_combine
from tilescale.ppu.kernels.native.ar8 import GemmAllReduce8
from tilescale.ppu.kernels.native.experts import GroupedGemm, RoutedExperts
from tilescale.ppu.kernels.native.grouped import IndexedGemm
from tilescale.ppu.kernels.native.pipeline import PipelinedExperts
from tilescale.ppu.kernels.native.projection import Projection
from tilescale.ppu.kernels.tp.projection import gemm_allreduce
from tilescale.ppu.profiler.distributed_timing import measure
from tilescale.ppu.runtime import DistributedContext
from tilescale.ppu.runtime.group import collectively


def bench(ctx, args, label, paths, ref, *, atol=0.02, rtol=0.02):
    def check(name, call):
        actual = call()
        collectively(ctx.group, lambda: torch.testing.assert_close(actual, ref, atol=atol, rtol=rtol), name)

    for key, fn in paths.items():
        check(key, fn)
    stream = torch.cuda.current_stream()
    for mode in ("eager", "graph"):
        if mode == "graph":
            graphs = {}
            for key, fn in paths.items():
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = fn()

                def run(graph=graph, result=result):
                    graph.replay()
                    return result

                check(key, run)
                graphs[key] = run
            paths = graphs
        for i in range(args.rounds):
            times = measure(paths, 10, args.samples, ctx.device)
            if ctx.rank == 0:
                print("RESULT", json.dumps([label, mode, i, times]), flush=True)


def overlap_cost(ctx, plan, call):
    # Warm up the same one-chunk plan for every rank. Keep inputs and results
    # fixed so the transfer-only graph can safely reuse the original buffers.
    def gathers():
        for job in plan.jobs[0]:
            plan._copy(plan.stream, job.gather)

    def copies():
        gathers()
        for job in plan.jobs[0]:
            if job.scatter is not None:
                plan._copy(plan.stream, job.scatter)

    tasks = {"serial": partial(call, overlap=False), "overlap": call, "transfer": copies}
    if getattr(plan, "fused", None) is not None:
        # Hold the direct-return kernel fixed to isolate stream overlap.
        tasks["fused_serial"] = partial(call, overlap=False, fuse_return=True)
        tasks["gather"] = gathers
    graphs = {}
    for key, fn in tasks.items():
        fn()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=plan.stream):
            fn()
        graphs[key] = graph
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    windows = []
    for step in range(7):
        times = {}
        names = list(graphs)
        for key in names[step % len(names) :] + names[: step % len(names)]:
            graph = graphs[key]
            for _ in range(5):
                graph.replay()
            dist.barrier()
            torch.cuda.synchronize()
            a.record()
            for _ in range(30):
                graph.replay()
            b.record()
            b.synchronize()
            t = torch.tensor([a.elapsed_time(b) * 1000 / 30], device=ctx.device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            times[key] = round(t.item(), 3)
        windows.append(times)
        if ctx.rank == 0:
            print("WINDOW", json.dumps([step, times]), flush=True)
    if ctx.rank == 0:
        med = {key: median(w[key] for w in windows) for key in tasks}
        saved = med["serial"] - med["overlap"]
        report = dict(
            serial_us=med["serial"],
            overlap_us=med["overlap"],
            transfer_us=med["transfer"],
            estimated_pct=round(100 * saved / med["transfer"], 2),
        )
        if "fused_serial" in med:
            report.update(
                fused_serial_us=med["fused_serial"],
                gather_us=med["gather"],
                return_saved_us=round(med["serial"] - med["fused_serial"], 3),
                gather_hidden_pct=round(100 * (med["fused_serial"] - med["overlap"]) / med["gather"], 2),
            )
        print("HIDDEN", json.dumps(report), flush=True)


def run(ctx, args):
    torch.manual_seed(313 + ctx.rank)

    def rand(*shape):
        return torch.randn(shape, device=ctx.device, dtype=torch.bfloat16)

    if "ar" in args.case:
        m, n, k = 128, 4096, 256
        x, w = rand(m, k), rand(n, k) / 16
        wt = w.t().contiguous()
        ref = (x.float() @ w.float().t()).bfloat16().float()
        dist.all_reduce(ref)
        old = Projection(ctx, "ar", m, n, k)
        paths = {"previous": partial(old, x, w)}
        for c in (1, 2, 4):
            paths[f"pccl_{c}"] = partial(gemm_allreduce, x, wt, chunks=c)
        paths["native"] = partial(GemmAllReduce8(ctx, m, n, k), x, w)
        bench(ctx, args, "ar", paths, ref.bfloat16(), atol=0.08)
    if "grouped" in args.case:
        e, n, k = 8, 512, 512
        for m in (128, 1024):
            ids = torch.arange(m, device=ctx.device) % e
            x, w = rand(m, k), rand(e, n, k) / 32
            wt = w.transpose(1, 2)
            rows = tuple((ids == i).nonzero().flatten() for i in range(e))
            control = partial(grouped_gemm, x, ids, wt, expert_rows=rows)
            old = GroupedGemm(ids, e, n, k)
            paths = {"previous": partial(old, x, w), "torch": control}
            paths["native"] = partial(IndexedGemm(ids, e, n, k), x, w)
            bench(ctx, args, f"grouped_{m}", paths, control())
    if "ep" in args.case:
        for m in (256, 1024):
            ep_benchmark(ctx, args, rand, m)


def ep_benchmark(ctx, args, rand, m):
    e, h, i, top = 4, 512, 512, 2
    ids = torch.randint(ctx.world_size * e, (m, top), device=ctx.device)
    scores = torch.rand((m, top), device=ctx.device)
    x = rand(m, h)
    w1, w2 = rand(e, 2 * i, h) / 32, rand(e, h, i) / 32
    old = RoutedExperts(ctx, ids, e, h, i, capacity=m)
    control = partial(old, x, w1, w2, scores)
    dispatch = dispatch_plan(ids, e * 8)
    wt1, wt2 = w1.transpose(1, 2), w2.transpose(1, 2)

    def reference(mode):
        gate, up = dispatch_grouped_gemm(x, dispatch, wt1, mode=mode).float().chunk(2, -1)
        z = (torch.nn.functional.silu(gate) * up).bfloat16()
        return grouped_gemm_combine(z, dispatch, wt2, scores, mode=mode)

    ref = reference("latency")
    paths = {"previous": control, "torch": partial(reference, "latency"), "torch_overlap": partial(reference, "throughput")}
    plan = PipelinedExperts(ctx, ids, e, h, i, capacity=m)
    call = partial(plan, x, w1, w2, scores)
    paths["native"] = call
    if plan.splits == 2:
        paths["serial"] = partial(call, overlap=False)
        single = PipelinedExperts(ctx, ids, e, h, i, capacity=m, splits=1)
        paths["single"] = partial(single, x, w1, w2, scores)
    bench(ctx, args, f"ep_{m}", paths, ref, atol=0.04)
    if plan.splits == 2:
        overlap_cost(ctx, plan, call)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=("ar", "grouped", "ep"), default=["ar", "grouped", "ep"])
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.samples, args.rounds) < 1 or int(os.environ["WORLD_SIZE"]) != 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        parser.error("Need eight local ranks and positive sample and round counts")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        with torch.cuda.stream(torch.cuda.Stream()), DistributedContext(backend="ipc") as ctx:
            run(ctx, args)
    finally:
        dist.destroy_process_group()
