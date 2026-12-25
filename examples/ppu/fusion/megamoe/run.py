"""Standalone torchrun example for the routed MegaMoE API, without model or engine files."""

import argparse
import os
from statistics import median

from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, mega_moe, pack_experts, select_schedule


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        required=True,
        choices=[
            "qwen45",
            "qwen45-ep32",
            "ep8-decode",
            "ep8-prefill",
            "ep64-w4a8",
            "ep64-w4a4",
            "custom",
        ],
    )
    parser.add_argument("--tokens", type=int, nargs="+", required=True, help="Local row bounds to sweep")
    parser.add_argument("--capacity", type=int, help="Reuse one plan with this upper bound for the sweep")
    parser.add_argument("--shape", type=int, nargs=5, metavar=("EP", "H", "I", "E", "TOPK"))
    parser.add_argument("--profile", default="auto")
    parser.add_argument("--routing", choices=("uniform", "random", "skew"), default="uniform", help="Use cyclic, random or hot expert IDs")
    parser.add_argument(
        "--projection-schedule", choices=("serial", "split", "overlap", "fold"), default="serial", help="EP64 W4A4, T >= 512"
    )
    parser.add_argument("--repeat", type=int, default=1, help="Report the median of repeated graph timing windows")
    parser.add_argument("--philox", action="store_true", help="Select the EP64 W4A8 Philox schedule only")
    parser.add_argument("--ragged", action="store_true", help="Leave rank 0 empty and vary other local counts")
    parser.add_argument("--shared", action="store_true", help="Also run the Qwen4.5 shared FP8 branch")
    parser.add_argument("--row12s", action="store_true", help="Use the fixed 160-row EP32 compact dispatch and packed scales")
    parser.add_argument("--iters", type=int, default=0, help="Optional graph replay count for timing")
    parser.add_argument("--dry-run", action="store_true", help="Print plans without importing torch")
    args = parser.parse_args()
    if min(args.tokens) < 0 or args.iters < 0 or (args.capacity is not None and not 0 < max(1, max(args.tokens)) <= args.capacity):
        parser.error("Use nonnegative rows/iterations and a capacity covering every rank")
    if args.philox and args.case != "ep64-w4a8":
        parser.error("--philox requires EP64 W4A8")
    if args.repeat < 1 or (args.repeat > 1 and not args.iters):
        parser.error("--repeat needs a positive count and --iters for timing")
    if args.projection_schedule != "serial" and (args.case != "ep64-w4a4" or min(args.tokens) < 512):
        parser.error("split, overlap and fold require EP64 W4A4 and at least 512 rows per rank bound")
    if args.shared and args.case not in ("qwen45", "qwen45-ep32"):
        parser.error("--shared is specific to Qwen4.5")
    if args.row12s and (args.case != "qwen45-ep32" or args.ragged or args.capacity not in (None, 160) or set(args.tokens) != {160}):
        parser.error("--row12s requires --case qwen45-ep32 --tokens 160 without --ragged")
    if (args.case == "custom") != (args.shape is not None):
        parser.error("Use --shape EP H I E TOPK with --case custom only")
    return args


def settings(args, rows):
    cap = args.capacity if args.capacity is not None else max(1, rows)
    profile = args.profile
    if args.case in ("qwen45", "qwen45-ep32"):
        cfg = MegaMoEConfig.qwen45(cap, ep_size=32 if args.case == "qwen45-ep32" else 16, row12s=args.row12s)
    elif args.case == "ep8-prefill":
        cfg = MegaMoEConfig.rsinfer_prefill(cap)
        if profile == "auto":
            profile = "prefill"
    elif args.case == "ep8-decode":
        cfg = MegaMoEConfig.rsinfer(cap)
    elif args.case.startswith("ep64"):
        bits = 4 if args.case == "ep64-w4a4" else 8
        cfg = MegaMoEConfig.rsinfer_ep64(max(16, cap), activation_bits=bits, philox=args.philox)
    else:
        cfg = MegaMoEConfig(*args.shape, capacity=cap)
    return cfg, profile


def checkpoint(cfg, device):
    import torch

    def raw(n, k):
        w = torch.randint(0, 256, (cfg.num_experts // cfg.ep_size, n, k // 2), dtype=torch.uint8, device=device)
        scales = torch.full((cfg.num_experts // cfg.ep_size, n, k // 32), 119, dtype=torch.uint8, device=device)
        return w, scales

    return raw(2 * cfg.intermediate, cfg.hidden), raw(cfg.hidden, cfg.intermediate)


def shared_mlp(device):
    import torch

    def projection(n, k):
        w = torch.randn(1, n, k, device=device).to(torch.float8_e4m3fn)
        scale = torch.full((1, n // 128, k // 128), k**-0.5, device=device)
        return w, scale

    return projection(2560, 5120), projection(5120, 1280)


def route_ids(cfg, rows, routing, device):
    """Generate distinct physical or logical expert IDs without a model."""
    import torch

    if routing == "uniform":
        order = torch.randperm(cfg.num_experts, device=device)
        return order[torch.arange(rows * cfg.top_k, device=device).view(rows, cfg.top_k) % cfg.num_experts]
    scores = torch.rand(rows, cfg.num_experts, device=device)
    if routing == "skew":
        scores[:, : 3 * cfg.top_k] += 0.4
    return scores.topk(cfg.top_k, dim=1).indices


def run(cfg, plan, group, bound, packed, shared, args):
    import torch
    import torch.distributed as dist

    rank = dist.get_rank(group)
    t = bound if not args.ragged else (0 if rank == 0 else max(0, bound - rank % 4))
    x = torch.randn((t, cfg.hidden), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    taken = torch.zeros(cfg.local_experts, device=x.device, dtype=torch.int32)
    ids = route_ids(cfg, t, args.routing, x.device)
    if cfg.ep_size == 32:
        ids = ids.int()
    scores = torch.full(ids.shape, 1.0 / cfg.top_k, device=x.device)
    opts = {}
    if shared is not None:
        sx = torch.randn((t, 5120), device=x.device, dtype=x.dtype)
        opts.update(shared_weights=shared, shared_input=sx, shared_output=torch.empty_like(sx))
    if cfg.ep_size == 64:
        opts["max_tokens_global"] = bound
        if cfg.ep64_activation_bits == 4:
            opts["projection_schedule"] = args.projection_schedule

    def forward():
        return mega_moe(out, *packed, plan, x=x, topk_idx=ids, topk_weights=scores, taken=taken, **opts)

    def verify(masked):
        taken.zero_()
        out.fill_(float("nan"))
        if shared is not None:
            opts["shared_output"].fill_(float("nan"))
        forward()
        check_result(masked)

    def check_result(masked):
        counts = torch.zeros(cfg.num_experts, dtype=torch.int32, device=x.device)
        if not masked:
            counts.scatter_add_(0, ids.flatten().long(), torch.ones(ids.numel(), device=x.device, dtype=torch.int32))
        dist.all_reduce(counts, group=group)
        if cfg.activation == "situ":
            expected = counts[rank :: cfg.ep_size]
            if cfg.ep_size == 32:
                expected = torch.nn.functional.pad(expected, (0, cfg.local_experts - expected.numel()))
        else:
            expected = counts.view(cfg.ep_size, -1)[rank]
        ok = (taken == expected).all() & torch.isfinite(out).all()
        if masked:
            ok &= (out == 0).all()
        if shared is not None:
            ok &= torch.isfinite(opts["shared_output"]).all()
        status = ok.int()
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
        if not status.item():
            raise RuntimeError("Invalid expert counts, nonfinite output or failed mask check")

    verify(False)
    original = ids.clone()
    ids.fill_(-1)
    verify(True)
    ids.copy_(original)
    verify(False)
    if not rank:
        print(
            f"PASS bound={bound} capacity={cfg.capacity} shared={args.shared} ragged={args.ragged}",
            flush=True,
        )
    if args.iters:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()
        # The graph must consume updated buffers, including on an empty rank.
        if args.row12s:
            ids.fill_(-1)
            taken.zero_()
            out.fill_(float("nan"))
            graph.replay()
            check_result(True)
            ids.copy_(original)
        taken.zero_()
        out.fill_(float("nan"))
        graph.replay()
        check_result(False)
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize()
        dist.barrier(group=group)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(args.repeat):
            dist.barrier(group=group)
            start.record()
            for _ in range(args.iters):
                graph.replay()
            end.record()
            end.synchronize()
            mean_us = torch.tensor(start.elapsed_time(end) * 1000 / args.iters, device=x.device)
            dist.all_reduce(mean_us, op=dist.ReduceOp.MAX, group=group)
            samples.append(mean_us.item())
        if not rank:
            print(f"bound={bound} max_rank_mean_us={median(samples):.2f} routing={args.routing} repeat={args.repeat}", flush=True)
        del graph


def main():
    args = parse_args()
    sweep = [(settings(args, t), t) for t in args.tokens]
    for (cfg, profile), bound in sweep:
        schedule = select_schedule(cfg, profile)
        if int(os.getenv("RANK", "0")) == 0:
            print(f"bound={bound} {cfg} {schedule}", flush=True)
            if cfg.ep_size == 64:
                from tilescale.ppu.ep64 import philox_policy, select_ep64_regime, w4a4_policy

                if cfg.ep64_activation_bits == 4:
                    policy = w4a4_policy(bound, projection_schedule=args.projection_schedule)
                else:
                    policy = philox_policy(bound) if cfg.ep64_philox else select_ep64_regime(bound, e_local=7)
                print(f"EP64 default policy: {policy}", flush=True)
    if args.dry_run:
        return

    import torch
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    plan = None
    current = None
    try:
        cfg = sweep[0][0][0]
        if group.size() != cfg.ep_size:
            raise ValueError(f"Launch exactly {cfg.ep_size} workers")
        torch.manual_seed(1017 + dist.get_rank())
        packed = pack_experts(cfg, *checkpoint(cfg, "cuda"), group=group)
        shared = shared_mlp("cuda") if args.shared else None
        for key, bound in sweep:
            cfg, profile = key
            if key != current:
                if plan is not None:
                    plan.close()
                    plan = None
                plan = create_megamoe(cfg, group=group, profile=profile)
                current = key
            run(cfg, plan, group, bound, packed, shared, args)
    finally:
        if plan is not None:
            plan.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
