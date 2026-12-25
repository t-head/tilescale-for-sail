"""Compare the original routed MLP with planned BF16 and MXFP8 exchanges."""

import argparse
from contextlib import nullcontext
from functools import partial
import json
import os
import socket

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tilescale.ppu.collectives import dispatch_plan
from tilescale.ppu.kernels.ep.grouped import dispatch_grouped_gemm, grouped_gemm_combine
from tilescale.ppu.kernels.ep.routed import RoutedMLP
from tilescale.ppu.profiler.distributed_timing import measure
from tilescale.ppu.runtime.group import collectively, gather


def prepare(fn, graph):
    for _ in range(3):
        fn()
    if not graph:
        return fn
    torch.cuda.current_stream().synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        output = fn()

    def replay():
        g.replay()
        return output

    return replay


def benchmark(args, shape, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    m, top, e, h, i = shape
    if min(shape) < 1 or h % 32 or top > world * e:
        raise ValueError("Invalid shape for MXFP8 EP")
    torch.manual_seed(585 + rank)
    dtype = torch.float32 if args.cpu else torch.bfloat16
    x = torch.randn(m, h, device=device, dtype=dtype)
    up = torch.randn(e, h, i, device=device, dtype=dtype) / h**0.5
    down = up.transpose(1, 2)
    ids = (torch.arange(m * top, device=device).view(m, top) + rank) % (world * e)
    if args.skew:
        ids = torch.randint(world * e, (m, top), device=device)
        ids[: m // 4, 0] = 0
    plan = dispatch_plan(ids, e * world)
    scores = torch.empty(m, top, device=device, dtype=torch.float32).fill_(1 / top)

    def original():
        hidden = dispatch_grouped_gemm(x, plan, up)
        return grouped_gemm_combine(F.silu(hidden), plan, down, scores)

    paths = {"original": original}
    for name in ("bf16", "mxfp8"):
        paths[name] = partial(RoutedMLP(plan, up, down, precision=name), x, scores)
    order = list(paths)
    if args.reverse:
        order.reverse()
    runs = {key: prepare(paths[key], args.graph) for key in order}
    for r in range(args.rounds):
        x.normal_()
        scores.copy_(torch.randn_like(scores).softmax(1))
        if top == 2 and r == 0:
            scores[:, 0], scores[:, 1] = 0.25, 0.75
        ref = original()
        results = {name: fn() for name, fn in runs.items()}

        def check(results=results, ref=ref):
            tol = 2e-5 if args.cpu else 0.09
            for key in ("original", "bf16"):
                torch.testing.assert_close(results[key], ref, atol=tol, rtol=tol)
            delta = (results["mxfp8"].float() - ref.float()).norm() / ref.float().norm()
            if not delta < 0.07:
                raise AssertionError(f"relative L2 error {delta.item()}")
            return delta.item()

        error = max(gather(collectively(None, check, "routed MLP")))
        times = measure(runs, 10, args.samples, device)
        if not rank:
            print("RESULT", json.dumps(dict(shape=shape, round=r, max_relative_l2=error, times=times)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=5, action="append", metavar=("M", "TOP", "E", "H", "I"))
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--require-hosts", type=int, default=2)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--skew", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if (args.graph and args.cpu) or min(args.rounds, args.samples, args.require_hosts) < 1:
        parser.error("Expected positive counts and a PPU for Graph capture")
    device = torch.device("cpu" if args.cpu else f"cuda:{os.environ['LOCAL_RANK']}")
    if not args.cpu:
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if args.cpu else "nccl")
    try:
        hosts = len(set(gather(socket.gethostname())))
        if hosts < args.require_hosts:
            raise ValueError(f"Found only {hosts} hosts")
        if not dist.get_rank():
            print("CONFIG", hosts, dist.get_world_size(), args, flush=True)
        with nullcontext() if args.cpu else torch.cuda.stream(torch.cuda.Stream()):
            for shape in args.shape or [(32, 2, 2, 128, 128), (256, 8, 4, 2048, 768)]:
                benchmark(args, shape, device)
    finally:
        dist.destroy_process_group()
