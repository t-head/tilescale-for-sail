"""DS1017 E448 Verify, physical Philox routing, routed W4A8 + shared FP8 graph replay."""

import argparse
import json
import os
from datetime import timedelta
from statistics import median

import torch
import torch.distributed as dist
import torch.nn.functional as F

from kernels.ppu import triton_ops as _triton_ops
from kernels.ppu.ops import PPUKernels
from kernels.ppu.random_gate import random_gate
from kernels.ppu.w4a8_megamoe.ep64_moe import TileScaleEp64W4A8MegaMoE as RSInferW4A8
from rsinfer import BF16, H, I, R, TWO_I, W4A8_V5_INV_SCALE, pack_weights, ppu_formats
from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe


def log(*args):
    if dist.get_rank() == 0:
        print(*args, flush=True)


def check(value, name):
    ok = torch.tensor(int(value))
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise RuntimeError(name)


def reference(x, idx, scores, w13, w2):
    # Exchange reference inputs and sparse partials over the host group outside timing.
    rank, t = dist.get_rank(), x.shape[0]

    def gather(a):
        cpu = a.cpu()
        buffers = [torch.empty_like(cpu) for _ in range(R)]
        dist.all_gather(buffers, cpu)
        return torch.cat(buffers)

    all_ids = gather(idx)
    all_x = gather(x.view(torch.uint8)).view(BF16).to(x.device)
    rows, slot = torch.where(all_ids // 7 == rank)
    expert = all_ids[rows, slot] % 7
    send = torch.empty((rows.numel(), H), device=x.device)
    for e in range(7):
        mask = torch.where(expert == e)[0]
        if mask.numel():
            inp = all_x.index_select(0, rows[mask].to(x.device)).float()
            up = F.linear(inp, w13[e].float())
            mid = F.silu(up[:, ::2].clamp(max=10)) * up[:, 1::2].clamp(-10, 10)
            send.index_copy_(0, mask.to(x.device), F.linear(mid, w2[e].float()))
    # Sender order is source rank, token, slot. Restore it after the all-to-all.
    dst = idx.cpu().flatten() // 7
    order = dst.argsort(stable=True)
    result = torch.empty((t * 6, H))
    dist.all_to_all_single(result, send.cpu(), torch.bincount(dst, minlength=R).tolist(), torch.bincount(rows // t, minlength=R).tolist())
    restored = result.index_select(0, order.argsort()).to(x.device).view(t, 6, H)
    return (restored * scores.unsqueeze(-1)).sum(1), torch.bincount(expert, minlength=7).int()


def shared_expert(device):
    sw13_u8, ss13_f32 = ppu_formats.quantize_fp8_128(torch.randn((TWO_I, H), device=device) * (H**-0.5))
    sw2_u8, ss2_f32 = ppu_formats.quantize_fp8_128(torch.randn((H, I), device=device) * (I**-0.5))

    backend = PPUKernels()

    def shared_fp8_fn(xc):
        return backend._shared_expert_bf16(xc, sw13_u8, ss13_f32, sw2_u8, ss2_f32, 10.0)

    return shared_fp8_fn


def bench(args, t, layers, bank, shared):
    rank = dist.get_rank()
    device = layers["tuned"].device
    torch.manual_seed(20000 + t // 4 + rank)
    x = torch.randn((t, H), device=device, dtype=BF16)
    scores, idx = _triton_ops.fused_random_gate(t, 448, 6, rank, device)
    weights, ids = random_gate(t, 448, 6, rank, torch.device("cpu"), None)
    check(torch.equal(idx.cpu(), ids) and torch.allclose(scores.cpu(), weights), "Philox mismatch")
    b1, s1, b2, s2, w13, w2 = bank
    inv = W4A8_V5_INV_SCALE
    ref, expected = reference(x, idx, scores, w13, w2)
    log("REFERENCE", t)
    graphs, records = {}, {}
    baseline = None
    for name in args.plans:
        ws = layers[name]
        taken = torch.zeros(7, device=device, dtype=torch.int32)
        out = torch.empty_like(x)

        def call(fn, tk, ws=ws, out=out):
            return ws.forward_routed(
                x, idx, scores, b1, s1, inv, b2, s2, inv, out=out, taken=tk, shared_fn=fn, max_tokens_global=t, uniform_batch=True
            )

        log("INIT", t, name)
        call(None, taken)
        a, b = out.float().flatten(), ref.flatten()
        metrics = torch.stack((-F.cosine_similarity(a, b, dim=0), (a - b).norm() / b.norm())).cpu()
        dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
        check(
            torch.equal(taken.cpu(), expected) and torch.isfinite(metrics).all() and -metrics[0] >= 0.9985, f"accuracy {metrics.tolist()}"
        )
        for _ in range(3):
            call(shared, None)
        if baseline is None:
            baseline = out.clone()
        check(torch.isfinite(out).all() and torch.equal(out, baseline), f"shared parity {name}")
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        dist.barrier()
        with torch.cuda.graph(graph):
            call(shared, None)
        out.fill_(float("nan"))
        for _ in range(10):
            graph.replay()
        check(torch.equal(out, baseline), f"graph parity {name}")
        log("PASS", t, name, -metrics[0].item(), metrics[1].item())
        graphs[name] = (graph, out)
        records[name] = []

    if args.blocks:
        for name in args.plans:
            for _ in range(80):
                graphs[name][0].replay()
        torch.cuda.synchronize()
    for cycle in range(args.blocks):
        for name in [*args.plans, *reversed(args.plans)]:
            graph = graphs[name][0]
            for _ in range(24):
                graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            # Absorb host barrier release skew before the first timed rendezvous.
            for _ in range(12):
                graph.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                graph.replay()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000 / args.iters
            sample = [None] * R
            dist.all_gather_object(sample, us)
            check(torch.equal(graphs[name][1], baseline), f"post-timing parity {name}")
            records[name].append(max(sample))
            log("RAW", json.dumps(dict(t=t, version=name, block=cycle, rank_us=sample)))
        log("MEDIANS", t, cycle, {k: round(median(v), 2) for k, v in records.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[256, 512, 1024, 32, 64, 128])
    parser.add_argument("--plans", nargs="+", choices=("off", "on", "tuned"), default=["off", "on", "tuned"])
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--iters", type=int, default=150)
    args = parser.parse_args()
    if int(os.environ["WORLD_SIZE"]) != 64 or not all(t in (32, 64, 128, 256, 512, 1024) for t in args.tokens):
        parser.error("Expected 64 ranks and supported verify shapes and policies")
    if args.iters <= 0 or args.blocks < 0 or len(set(args.plans)) != len(args.plans):
        parser.error("Invalid iteration counts or duplicate plans")
    if args.plans[0] != "off" or "tuned" not in args.plans:
        parser.error("Use off as the baseline and include tuned")
    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(local)
    dist.init_process_group("gloo", timeout=timedelta(seconds=420))
    rank = dist.get_rank()
    log("READY", args)
    torch.manual_seed(777)
    shared = shared_expert(device)
    chunks = []
    for e in range(rank * 7, rank * 7 + 7):
        torch.manual_seed(10200 + e % 384)
        chunks.append(pack_weights(1, device))
    bank = tuple(torch.cat(parts) for parts in zip(*chunks))
    del chunks
    dist.barrier()
    log("WEIGHTS")
    cfg = MegaMoEConfig.rsinfer_ep64(capacity=1280, philox=True)
    layers = {}
    try:
        for name in args.plans:
            if name == "tuned":
                layers[name] = create_megamoe(cfg, group=dist.group.WORLD, device=device)
            else:
                layers[name] = RSInferW4A8(
                    device,
                    rank,
                    dist.group.WORLD,
                    experts_per_rank=7,
                    topk=6,
                    decode_max_tokens=cfg.capacity,
                    optimize_e448=(name == "on"),
                )
        log("FABRIC")
        for t in args.tokens:
            bench(args, t, layers, bank, shared)
        log("DONE")
    finally:
        for layer in reversed(layers.values()):
            layer.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
