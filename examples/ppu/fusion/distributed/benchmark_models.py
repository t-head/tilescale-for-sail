"""BF16 model dimensions on eight local PPUs."""

import argparse
import json
import os
import sys
from functools import partial
from importlib import import_module
from pathlib import Path
from types import ModuleType

import torch
import torch.distributed as dist

from tilescale.ppu.collectives import dispatch_plan
from tilescale.ppu.kernels.ep.grouped import dispatch_grouped_gemm, grouped_gemm_combine
from tilescale.ppu.kernels.native.ar8 import GemmAllReduce8
from tilescale.ppu.kernels.native.grouped import IndexedGemm
from tilescale.ppu.kernels.native.pipeline import PipelinedExperts
from tilescale.ppu.kernels.tp.projection import gemm_allreduce
from tilescale.ppu.profiler.distributed_timing import measure
from tilescale.ppu.runtime import DistributedContext
from tilescale.ppu.runtime.group import collectively

if __package__:
    from .benchmark_native import overlap_cost
else:
    from benchmark_native import overlap_cost

# Shapes per rank. For TP8, split the attention output or FFN intermediate
# over the reduction dimension. For EP8, split contiguous routed experts.
TP = {
    "control": (128, 4096, 256),
    "8b-o": (128, 4096, 512),
    "8b-down": (128, 4096, 1536),
    "32b-down": (128, 5120, 3200),
    "30b-o": (128, 2048, 512),
    "lite-o": (128, 2048, 256),
    "4b-down": (128, 2560, 1216),
    "8b-prefill": (512, 4096, 1536),
    "8b-2k": (2048, 4096, 1536),
    "32b-1k": (1024, 5120, 3200),
}
EP = {
    "control": (1024, 512, 512, 4, 2),
    "qwen": (256, 2048, 768, 16, 8),
    "lite": (256, 2048, 1408, 8, 6),
}


def control_package(root):
    """Load the trusted comparison tree's native Python modules and HGGC source together."""
    path = root.resolve() / "tilescale/ppu/kernels/native"
    if not (path / "stream.hg").is_file():
        raise ValueError(f"No native kernels under {path}")
    name = "tilescale.ppu.kernels._control"
    package = ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package
    return import_module(name + ".ar8").GemmAllReduce8, import_module(name + ".pipeline").PipelinedExperts


def graph_bench(ctx, args, label, paths, ref, vary, atol):
    if args.paired:
        baseline = "inplace" if label.startswith("tp_") else "single"
        paths = {key: paths[key] for key in (baseline, "native")}
    if args.regression:
        names = ("native", "previous") if args.reverse else ("previous", "native")
        paths = {key: paths[key] for key in names}
    graphs = {}

    def check(key, result, sign=1):
        collectively(ctx.group, lambda: torch.testing.assert_close(result, ref * sign, atol=atol, rtol=0.02), key)

    for key, fn in paths.items():
        check(key, fn())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = fn()
        for sign in (-1, 1):
            vary.neg_()
            graph.replay()
            check(key, result, sign)
        graphs[key] = graph.replay
    for i in range(args.rounds):
        times = measure(graphs, 10, args.samples, ctx.device)
        if not ctx.rank:
            print("RESULT", json.dumps([label, i, times]), flush=True)


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def tp(ctx, args, label):
    m, n, k = TP[label]
    x, w = rand(m, k), rand(n, k) / k**0.5
    wt = w.t().contiguous()
    ref = (x.float() @ w.float().t()).bfloat16().float()
    dist.all_reduce(ref)

    def inplace():
        out = x @ wt
        dist.all_reduce(out)
        return out

    paths = {f"pccl_{c}": partial(gemm_allreduce, x, wt, chunks=c) for c in (1, 2, 4)}
    paths["inplace"] = inplace
    # Balance allocation order as well as capture order across regression runs.
    packed = GemmAllReduce8.supports_kn(m, n, k)
    variants = [("native", GemmAllReduce8, packed)]
    if args.control:
        variants.insert(0, ("previous", args.control[0], args.regression and packed))
    for key, choice, use_kn in reversed(variants) if args.reverse else variants:
        plan = choice(ctx, m, n, k, weight_kn=True) if use_kn else choice(ctx, m, n, k)
        paths[key] = partial(plan, x, wt if use_kn else w)
    if label in ("8b-2k", "32b-1k"):

        def inplace_nk():
            out = x @ w.t()
            dist.all_reduce(out)
            return out

        paths["inplace_nk"] = inplace_nk
    graph_bench(ctx, args, "tp_" + label, paths, ref.bfloat16(), x, 0.08)


def ep(ctx, args, label):
    m, h, i, e, top = EP[label]
    ids = torch.randn((m, e * 8), device=ctx.device).topk(top).indices
    scores = torch.rand((m, top), device=ctx.device).softmax(-1)
    x = rand(m, h)
    w1, w2 = rand(e, 2 * i, h) / h**0.5, rand(e, h, i) / i**0.5
    dispatch = dispatch_plan(ids, e * 8)
    wt1, wt2 = w1.transpose(1, 2), w2.transpose(1, 2)

    def torch_ep():
        gate, up = dispatch_grouped_gemm(x, dispatch, wt1, mode="latency").float().chunk(2, -1)
        z = (torch.nn.functional.silu(gate) * up).bfloat16()
        return grouped_gemm_combine(z, dispatch, wt2, scores, mode="latency")

    ref = torch_ep()
    paths = {"torch": torch_ep}
    variants = [("native", PipelinedExperts)]
    if args.control:
        variants.insert(0, ("previous", args.control[1]))
    plans = {}
    for key, choice in reversed(variants) if args.reverse else variants:
        plans[key] = plan = choice(ctx, ids, e, h, i, capacity=m, splits=2)
        paths[key] = partial(plan, x, w1, w2, scores)
    paths["serial"] = partial(paths["native"], overlap=False)
    paths["single"] = partial(PipelinedExperts(ctx, ids, e, h, i, capacity=m, splits=1), x, w1, w2, scores)
    if plans["native"].fused is not None:
        paths["fused_serial"] = partial(paths["native"], overlap=False, fuse_return=True)
    graph_bench(ctx, args, "ep_" + label, paths, ref, scores, 0.035)
    if args.regression:
        return
    for key, plan in plans.items():
        if not ctx.rank:
            print("COST", label, key, flush=True)
        overlap_cost(ctx, plan, paths[key])


def grouped(ctx, args, m):
    previous = import_module("tilescale.ppu.kernels._control.grouped").IndexedGemm
    e, n, k = 8, 512, 512
    ids = torch.arange(m, device=ctx.device) % e
    x, w = rand(m, k), rand(e, n, k) / 32
    ref = torch.empty_like(x)
    for index in range(e):
        ref[index::e] = x[index::e] @ w[index].T
    variants = [("previous", previous), ("native", IndexedGemm)]
    paths = {key: partial(cls(ids, e, n, k), x, w) for key, cls in (reversed(variants) if args.reverse else variants)}
    graph_bench(ctx, args, f"grouped_{m}", paths, ref, x, 0.02)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tp", nargs="+", choices=TP)
    parser.add_argument("--ep", nargs="+", choices=EP)
    parser.add_argument("--paired", action="store_true", help="Time only native and the in-place PCCL or single-batch control")
    parser.add_argument("--control", type=Path, help="Root of a trusted previous checkout with the same native APIs")
    parser.add_argument("--regression", action="store_true", help="Pair identical layouts against --control and include indexed GEMM")
    parser.add_argument("--reverse", action="store_true", help="Reverse allocation and capture order for a second regression run")
    args = parser.parse_args()
    if (args.regression and not args.control) or (args.reverse and not args.regression):
        parser.error("--reverse requires --regression, which requires --control")
    if min(args.samples, args.rounds) < 1 or int(os.environ.get("WORLD_SIZE", 0)) != 8 or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 8:
        parser.error("Need eight local ranks and positive sample and round counts")
    if not (args.tp or args.ep):
        args.tp, args.ep = list(TP), list(EP)
    if args.paired and args.control:
        parser.error("Use --paired separately from the previous checkout comparison")
    if args.control:
        args.control = control_package(args.control)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        with torch.cuda.stream(torch.cuda.Stream()), DistributedContext(backend="ipc") as ctx:
            for fn, labels in ((tp, args.tp), (ep, args.ep)):
                for name in labels or ():
                    torch.manual_seed(313 + ctx.rank)
                    fn(ctx, args, name)
            if args.regression:
                for m in (128, 1024):
                    torch.manual_seed(313 + ctx.rank)
                    grouped(ctx, args, m)
    finally:
        dist.destroy_process_group()
