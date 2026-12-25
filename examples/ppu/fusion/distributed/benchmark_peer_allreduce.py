"""Compare direct peer publication with PCCL and tune its chunked fallback."""

import argparse
import json
import os

import torch
import torch.distributed as dist

from tilescale import autotune
from tilescale.ppu.collectives import allreduce
from tilescale.ppu.kernels.tp.peer_allreduce import PeerGemmAllReduce
from tilescale.ppu.kernels.tp.projection import gemm_allreduce
from tilescale.ppu.profiler.distributed_timing import measure
from tilescale.ppu.profiler.regression import overlap
from tilescale.ppu.runtime import DistributedContext
from tilescale.ppu.runtime.group import collectively


def benchmark(ctx, args):
    device = ctx.device
    g = torch.Generator(device=device).manual_seed(ctx.rank + 71)
    x = torch.randint(-1, 2, (args.rows, args.hidden), generator=g, device=device).bfloat16()
    weight = torch.randint(-1, 2, (args.hidden, args.width), generator=g, device=device).bfloat16()
    residual = torch.ones((args.rows, args.width), dtype=x.dtype, device=device)
    scale = torch.ones(args.width, dtype=x.dtype, device=device)
    ref = allreduce((x @ weight).float()).bfloat16()
    plain = PeerGemmAllReduce(ctx, args.rows, args.width, args.hidden, max_spins=args.max_spins)
    norm = PeerGemmAllReduce(ctx, args.rows, args.width, args.hidden, normalize=True, max_spins=args.max_spins)

    for _ in range(4):
        projected = plain(x, weight)
        y, skip = norm(x, weight, residual=residual, scale=scale)

        def verify(projected=projected, y=y, skip=skip):
            torch.testing.assert_close(projected, ref, atol=0, rtol=0)
            torch.testing.assert_close(skip, ref + residual, atol=0, rtol=0)
            expected = torch.nn.functional.rms_norm(skip.float(), (args.width,), scale.float(), 1e-6)
            torch.testing.assert_close(y, expected.bfloat16(), atol=0.015625, rtol=0.01)

        collectively(ctx.group, verify, "peer GEMM")

    @autotune([{"chunks": c} for c in (1, 2, 4)], key=["a", "b"], group=ctx.group)
    def pccl(a, b, chunks):
        return gemm_allreduce(a, b, ctx.group, chunks=chunks)

    pccl(x, weight)
    partial = torch.zeros_like(ref)
    paths = {
        "gemm": lambda: x @ weight,
        "communication": lambda: allreduce(partial, ctx.group, inplace=True),
        "pccl": lambda: pccl(x, weight),
        "peer": lambda: plain(x, weight),
        "peer_norm": lambda: norm(x, weight, residual=residual, scale=scale),
    }
    stats = measure(paths, 5, args.samples, device, group=ctx.group)
    if ctx.rank == 0:
        stats["pccl_overlap"] = overlap(*(stats[name]["p50_us"] for name in ("gemm", "communication", "pccl")))
        stats["best_config"] = next(iter(pccl.best_configs.values()))
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--max-spins", type=int, default=0)
    parser.add_argument("--backend", choices=["auto", "ipc", "sailshmem", "fabric"], default="auto")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        with DistributedContext(backend=args.backend) as ctx:
            benchmark(ctx, args)
    finally:
        dist.destroy_process_group()
