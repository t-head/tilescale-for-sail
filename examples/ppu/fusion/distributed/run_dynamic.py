"""PPU dynamic EP, TP MoE, symmetric mailbox and per-CTA timeline checks."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from tilescale.ppu.collectives import allgather
from tilescale.ppu.kernels.native.dynamic import DynamicMoE, ReplicatedDecode
from tilescale.ppu.kernels.native.peer import Mailbox
from tilescale.ppu.kernels.tp.projection import pack_fp8, unpack_fp8
from tilescale.ppu.profiler.distributed_timing import measure
from tilescale.ppu.runtime import DistributedContext
from tilescale.ppu.runtime.group import collectively


def reference(x, ids, scores, w1, w2, mode, mx):
    if mx:
        x = unpack_fp8(*pack_fp8(x, mx=True), x.dtype)
    if mode == "ep":
        w1, w2 = [allgather(w).flatten(0, 1) for w in (w1, w2)]
    z = torch.zeros((*ids.shape, x.size(1)), device=x.device)
    for e in range(len(w1)):
        row, slot = torch.where(ids == e)
        if len(row):
            gate, up = (x[row].float() @ w1[e].float().T).chunk(2, -1)
            z[row, slot] = (torch.nn.functional.silu(gate) * up).bfloat16().float() @ w2[e].float().T
    out = (z * scores.unsqueeze(-1)).sum(1)
    if mode != "ep":
        dist.all_reduce(out)
    return (out.chunk(dist.get_world_size())[dist.get_rank()] if mode == "rs" else out).bfloat16()


def mailbox(ctx):
    box = Mailbox(ctx, (32, 64))
    left, right = (ctx.rank - 1) % ctx.world_size, (ctx.rank + 1) % ctx.world_size
    x = torch.full_like(box.inbox.local, ctx.rank)
    y = torch.empty_like(x)
    box.team_sync()
    box.put_nbi(right, x)
    box.team_sync()
    box.get_nbi(right, y)
    box.quiet()
    box.team_sync()
    box.put_signal(right, x + 1, 1)
    z = box.wait_until(left, 1)
    box.team_sync()
    collectively(ctx.group, lambda: torch.testing.assert_close(y, x))
    collectively(ctx.group, lambda: torch.testing.assert_close(z, torch.full_like(z, left + 1)))


def decode(ctx, x, ids, scores, w1, w2):
    """Check a replicated single request including masked and duplicate experts."""
    for tensor in (x, ids, scores):
        dist.broadcast(tensor, 0)
    plan = ReplicatedDecode(ctx, ids.size(1), len(w1), x.size(1), w2.size(2))
    plan(x, ids, scores, w1, w2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = plan(x, ids, scores, w1, w2)
    for value in (None, 0, -1, len(w1) * ctx.world_size - 1):
        if value is not None:
            ids.fill_(value)
        scores.neg_()
        graph.replay()
        expected = reference(x, ids, scores, w1, w2, "ep", False)
        collectively(ctx.group, lambda expected=expected: torch.testing.assert_close(out, expected, rtol=0.025, atol=0.04))


def exercise(ctx, args, mode):
    m, k, e, h, i = args.shape
    torch.manual_seed(73 + (ctx.rank if mode == "ep" else 0))
    x = torch.randn(m, h, device=ctx.device, dtype=torch.bfloat16)
    ids = torch.randint(e * (ctx.world_size if mode == "ep" else 1), (m, k), device=ctx.device)
    scores = torch.randn(m, k, device=ctx.device).softmax(-1)
    torch.manual_seed(901 + ctx.rank)
    w1 = torch.randn(e, 2 * i, h, device=ctx.device, dtype=x.dtype) / h**0.5
    w2 = torch.randn(e, h, i, device=ctx.device, dtype=x.dtype) / i**0.5
    original = ids.clone()
    if mode == "ep":
        decode(ctx, x[:1].clone(), ids[:1].clone(), scores[:1].clone(), w1, w2)
    paths = {}
    keep = []
    for precision in ("bf16", "mxfp8", "prepacked") if mode == "ep" else ("bf16",):
        ids.copy_(original)
        plan = DynamicMoE(ctx, m, k, e, h, i, mode=mode, precision=precision, profile=args.trace is not None)
        plan(x, ids, scores, w1, w2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = plan(x, ids, scores, w1, w2)
        for layout in ("random", "skew", "empty", "restore"):
            if layout == "skew":
                ids.fill_(-1 if mode == "ep" and ctx.rank == 0 else 0)
            elif layout == "empty":
                ids.fill_(-1)
            elif layout == "restore":
                ids.copy_(original)
            scores.neg_()
            graph.replay()
            expected = reference(x, ids, scores, w1, w2, mode, precision != "bf16")
            collectively(
                ctx.group,
                lambda out=out, expected=expected: torch.testing.assert_close(out, expected, rtol=0.025, atol=0.04),
                mode + layout,
            )
        if precision == "mxfp8":
            fused = out.clone()
            payload = plan.data.local[plan.tags.local >= 0].clone()
        if precision == "prepacked":
            collectively(
                ctx.group,
                lambda payload=payload, plan=plan: torch.testing.assert_close(
                    payload, plan.data.local[plan.tags.local >= 0], rtol=0, atol=0
                ),
            )
            collectively(ctx.group, lambda out=out, fused=fused: torch.testing.assert_close(out, fused, rtol=0, atol=0))
        if plan.trace:
            args.trace.mkdir(parents=True, exist_ok=True)
            plan.trace.write(
                args.trace / f"{mode}-{precision}-{ctx.rank}.json", ctx.rank, torch.cuda.get_device_properties(ctx.device).clock_rate
            )
        keep.append(plan)
        paths[precision] = graph.replay
    result = measure(paths, 10, args.samples, ctx.device)
    if ctx.rank == 0:
        print(mode, args.shape, json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=5, default=(32, 2, 2, 256, 128), metavar=("M", "TOP", "E", "H", "I"))
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--backend", choices=("auto", "ipc", "fabric", "sailshmem"), default="auto")
    parser.add_argument("--case", choices=("ep", "ar", "rs", "all"), default="all")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        with torch.cuda.stream(torch.cuda.Stream()), DistributedContext(backend=args.backend) as ctx:
            mailbox(ctx)
            for mode in ("ep", "ar", "rs") if args.case == "all" else [args.case]:
                exercise(ctx, args, mode)
    finally:
        dist.destroy_process_group()
