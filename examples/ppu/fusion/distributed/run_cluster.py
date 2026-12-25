"""Run on one or more hosts with torchrun. Use --cpu for Gloo validation."""

import argparse
from functools import partial
import json
import os
import socket

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tilescale.ppu.collectives import allgather, combine, dispatch, dispatch_plan, reduce_scatter
from tilescale.ppu.kernels.ep.grouped import dispatch_grouped_gemm, grouped_gemm_combine
from tilescale.ppu.kernels.ep.routed import RoutedMLP
from tilescale.ppu.kernels.sp.packed import PackedAttention
from tilescale.ppu.profiler.distributed_timing import measure
from tilescale.ppu.runtime.group import collectively, gather
from tilescale.ppu.runtime.pipeline import Pipeline


def block(x, weights, group):
    """Local heads and intermediate channels, replicated residual."""
    qkv, proj, gate_up, down = weights
    h = x.size(-1)
    heads = qkv.size(1) // 3 // 32
    q, k, v = (F.rms_norm(x, (h,)) @ qkv).view(*x.shape[:2], 3, heads, 32).unbind(2)
    y = F.scaled_dot_product_attention(*(a.transpose(1, 2) for a in (q, k, v)), is_causal=True)
    y = y.transpose(1, 2).flatten(2) @ proj
    if group is not None:
        dist.all_reduce(y, group=group)
    x = x + y
    gate, up = (F.rms_norm(x, (h,)) @ gate_up).chunk(2, -1)
    y = (F.silu(gate) * up) @ down
    if group is not None:
        dist.all_reduce(y, group=group)
    return x + y


def pipeline(device, dtype, stages, microbatch):
    pipe = Pipeline(stages)
    h = 64 * pipe.width
    torch.manual_seed(73)
    x = torch.randn(5, 8, h, device=device, dtype=dtype)
    ref = x
    for stage in range(stages):
        weights = [torch.randn(a, b, device=device, dtype=dtype) / a**0.5 for a, b in ((h, 3 * h), (h, h), (h, 2 * h), (h, h))]
        ref = block(ref, weights, None)
        if stage == pipe.stage:

            def split(w, parts):
                return torch.cat([v.chunk(pipe.width, 1)[pipe.lane] for v in w.chunk(parts, 1)], 1)

            local = (
                split(weights[0], 3),
                weights[1].chunk(pipe.width)[pipe.lane],
                split(weights[2], 2),
                weights[3].chunk(pipe.width)[pipe.lane],
            )

    def run():
        return pipe.forward(lambda z, group: block(z, local, group), x, microbatch)

    return run, ref if pipe.stage == pipe.stages - 1 else None


def packed(device, dtype, rank, world, causal):
    lengths = [(r % 3, (r + 1) % 4, 2) for r in range(world)]
    plan = PackedAttention(lengths[rank], causal=causal)
    torch.manual_seed(127)
    local, ref = [], []
    for parts in zip(*lengths, strict=True):
        qkv = torch.randn(3, 2, sum(parts), 32, device=device, dtype=dtype)
        start = sum(parts[:rank])
        span = slice(start, start + parts[rank])
        ref.append(F.scaled_dot_product_attention(*qkv, is_causal=causal)[:, span])
        local.append(qkv[:, :, span])
    q, k, v = torch.cat(local, 2).transpose(1, 2).contiguous()
    return lambda: plan(q, k, v), torch.cat(ref, 1).transpose(0, 1)


def routed(device, dtype, rank, world, planned):
    """Route two choices per token and run two local experts on each rank."""
    torch.manual_seed(585)
    x = torch.randn(32, 128, device=device, dtype=dtype)
    weights = torch.randn(2 * world, 128, 128, device=device, dtype=dtype) / 128**0.5
    ids = (torch.arange(64, device=device).view(32, 2) + rank) % (2 * world)
    plan = dispatch_plan(ids, 2 * world)
    scores = torch.tensor([0.25, 0.75], device=device).expand(32, 2)
    local = weights.chunk(world)[rank]

    def project():
        hidden = dispatch_grouped_gemm(x, plan, local)
        return grouped_gemm_combine(F.silu(hidden), plan, local.transpose(1, 2), scores)

    selected = weights[ids]
    hidden = F.silu(x[:, None, None, :] @ selected)
    ref = (hidden @ selected.transpose(-1, -2)).squeeze(2)
    expected = (ref.float() * scores.unsqueeze(-1)).sum(1).to(dtype)
    cases = {"ep_mlp": (project, expected)}
    if planned:
        for precision in ("bf16", "mxfp8"):
            layer = RoutedMLP(plan, local, local.transpose(1, 2), precision=precision)
            cases[f"ep_mlp_{precision}"] = (partial(layer, x, scores.contiguous()), expected)
    return cases


def check(result, ref, tol, name):
    if ref is None:
        return
    if name == "ep_mlp_mxfp8":
        error = (result.float() - ref.float()).norm() / ref.float().norm()
        if not error < 0.07:
            raise AssertionError(f"relative L2 error {error.item()}")
    else:
        torch.testing.assert_close(result, ref, atol=tol, rtol=tol)


def run(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    hosts = gather(socket.gethostname())
    if args.require_hosts > len(set(hosts)):
        raise ValueError(f"Expected at least {args.require_hosts} distinct hosts, got {len(set(hosts))}")
    dtype = torch.float32 if args.cpu else torch.bfloat16
    x = torch.full((32, 128), rank + 1, device=device, dtype=dtype)
    ids = torch.arange(64, device=device).view(32, 2).add(rank) % world
    plan = dispatch_plan(ids, world)
    weights = torch.full(ids.shape, 0.5, device=device)

    def roundtrip():
        values, handle = dispatch(x, plan)
        return combine(values + rank, handle, weights)

    cases = {
        "ag": (lambda: allgather(x), torch.stack([torch.full_like(x, i + 1) for i in range(world)])),
        **routed(device, dtype, rank, world, args.planned_mlp),
        "ep": (roundtrip, (x.float() + ids.float().mean(1, keepdim=True)).to(dtype)),
        "causal": packed(device, dtype, rank, world, True),
        "noncausal": packed(device, dtype, rank, world, False),
        "pp_tp": pipeline(device, dtype, args.stages, args.microbatch),
    }
    full = x.repeat(world, 1)
    cases["rs"] = (lambda: reduce_scatter(full), torch.full_like(x, world * (world + 1) // 2))
    for name, (fn, ref) in cases.items():
        result = fn()
        tol = 2e-5 if args.cpu else 0.09
        collectively(None, partial(check, result, ref, tol, name), name)
    report = measure({name: pair[0] for name, pair in cases.items()}, 2, args.samples, device)
    if not rank:
        print(json.dumps(dict(hosts=len(set(hosts)), ranks=world, backend=dist.get_backend(), latency=report)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", type=int, default=2)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--require-hosts", type=int, default=1)
    parser.add_argument("--planned-mlp", action="store_true", help="Also validate planned BF16 and MXFP8 against dense indexing")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cpu" if args.cpu else f"cuda:{os.environ['LOCAL_RANK']}")
    if not args.cpu:
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if args.cpu else "nccl")
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()
