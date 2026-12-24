"""Benchmark the DeepSeek V4 Flash query projection with token-sharded input."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from tilescale.ppu.profiler.distributed_timing import latency_summary

if __package__:
    from .v4_projection_weights import projection_weight
else:
    from v4_projection_weights import projection_weight

from tilescale.ppu.allgather_gemm import AllGatherGemm, _supports_tilelang


def _profile_baseline(shard, paths, outputs, samples):
    # Measure the same collectives and GEMMs used by the unchunked paths.
    start, ready, done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    report = {}
    for name, path in paths.items():
        if path.chunks != 1:
            continue
        gather_us, gemm_us = [], []
        gathered = path._gathered[0]
        for _ in range(samples):
            dist.barrier()
            start.record()
            path._gather(shard, gathered)
            ready.record()
            path._project(gathered, outputs[name], 0)
            done.record()
            done.synchronize()
            gather_us.append(start.elapsed_time(ready) * 1000)
            gemm_us.append(ready.elapsed_time(done) * 1000)
        report[name] = {
            "allgather_p50_us": latency_summary(gather_us, shard.device)["p50_us"],
            "gemm_p50_us": latency_summary(gemm_us, shard.device)["p50_us"],
        }
    return report


def _measure(rows, weight, args, rank, activations):
    device = weight.device
    world = dist.get_world_size()
    if activations is None:
        activations = torch.stack(
            [torch.randn((rows, weight.shape[1]), generator=torch.Generator().manual_seed(310 + peer)) for peer in range(world)]
        )
    else:
        activations = activations[: world * rows].view(world, rows, weight.shape[1])
    activations = activations.to(device=device, dtype=weight.dtype)
    shard = activations[rank].clone()
    reference = (activations.flatten(0, 1) @ weight.t()).view(world, rows, weight.shape[0])
    paths = {}
    config = tuple(args.tilelang_config)
    for gemm in dict.fromkeys(args.gemm):
        for chunks in dict.fromkeys((1, *args.chunks)):
            if rows % chunks != 0:
                continue
            if gemm == "tilelang" and not _supports_tilelang(rows // chunks, weight.shape[0], weight.shape[1], config):
                continue
            kwargs = {"chunks": chunks, "gemm": gemm, "tilelang_config": config}
            if chunks == 1:
                paths[f"pccl-{gemm}"] = AllGatherGemm(rows, weight, **kwargs)
            else:
                paths[f"{gemm}-chunked-serial-{chunks}"] = AllGatherGemm(rows, weight, overlap=False, **kwargs)
                paths[f"{gemm}-pipeline-{chunks}"] = AllGatherGemm(rows, weight, **kwargs)
    if not paths:
        raise ValueError(f"No requested GEMM backend supports {rows} tokens per rank and the configured tiles")

    outputs = {name: torch.empty(path.output_shape, device=device, dtype=weight.dtype) for name, path in paths.items()}
    for _ in range(args.warmup):
        for name, path in paths.items():
            path(shard, outputs[name])
    torch.cuda.current_stream().synchronize()
    for name, output in outputs.items():
        torch.testing.assert_close(output, reference, rtol=0.02, atol=0.02, msg=lambda message, name=name: f"{name}: {message}")
    shard.mul_(-0.5)
    for name, path in paths.items():
        path(shard, outputs[name])
    torch.cuda.current_stream().synchronize()
    for name, output in outputs.items():
        torch.testing.assert_close(output, reference * -0.5, rtol=0.02, atol=0.02, msg=lambda message, name=name: f"{name}: {message}")

    names = list(paths)
    samples = {name: [] for name in names}
    for index in range(args.samples):
        for name in names if index % 2 == 0 else reversed(names):
            dist.barrier()
            torch.cuda.current_stream().synchronize()
            start = time.perf_counter_ns()
            paths[name](shard, outputs[name])
            torch.cuda.current_stream().synchronize()
            samples[name].append((time.perf_counter_ns() - start) / 1000)

    results = {name: latency_summary(timings, device) for name, timings in samples.items()}
    # Select among numerically checked paths using measured tail latency.
    selected = min(results, key=lambda name: results[name]["p95_us"])
    report = {"tokens_per_rank": rows, "total_tokens": rows * world, "selected": selected, "paths": results}
    if args.profile:
        report["baseline_events"] = _profile_baseline(shard, paths, outputs, args.samples)
    return report


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 64, 128, 256, 512, 2048], help="Input tokens per rank")
    parser.add_argument("--gemm", nargs="+", choices=["acblas", "tilelang", "torch"], default=["acblas", "tilelang", "torch"])
    parser.add_argument(
        "--tilelang-config",
        nargs=4,
        type=int,
        default=(128, 128, 32, 2),
        metavar=("BM", "BN", "BK", "STAGES"),
    )
    parser.add_argument("--chunks", type=int, nargs="*", default=[2, 4])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--profile", action="store_true", help="Measure AllGather and unchunked GEMMs separately with stream events")
    parser.add_argument("--checkpoint", type=Path, help="Optional local official safetensors shard containing wq_b")
    parser.add_argument("--weight-key", default="layers.0.attn.wq_b")
    parser.add_argument("--activations", type=Path, help="Optional safetensors file with query_latent after q_norm in token order")
    parser.add_argument("--output", type=Path, help="Write rank-zero JSON results to this path")
    args = parser.parse_args()
    if min(*args.rows, args.warmup, args.samples) < 1 or any(chunks < 2 for chunks in args.chunks):
        parser.error("positive rows, warmup and samples are required; pipeline chunks must be at least 2")

    if min(args.tilelang_config[:3]) <= 0 or args.tilelang_config[3] < 0:
        parser.error("TileLang tile sizes must be positive and stages must be nonnegative")

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    try:
        world = dist.get_world_size()
        if world != 2 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != world:
            raise RuntimeError("Run on one host with torchrun --standalone --nproc-per-node=2")
        weight = projection_weight(args.checkpoint, args.weight_key, rank, world, device)
        activations = None
        if args.activations:
            from safetensors.torch import load_file

            activations = load_file(args.activations)["query_latent"]
            if activations.ndim != 2 or activations.shape[1] != weight.shape[1] or activations.shape[0] < world * max(args.rows):
                raise ValueError("query_latent must have [tokens, 1024] shape and enough tokens for every rank")
        report = {
            "model": "deepseek-ai/DeepSeek-V4-Flash",
            "projection": args.weight_key,
            "input": "provided query_latent" if args.activations else "synthetic BF16 query activations",
            "weight": "checkpoint weights converted to BF16" if args.checkpoint else "synthetic BF16 weights with checkpoint dimensions",
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(device),
            "collective_version": torch.cuda.nccl.version(),
            "tp": world,
            "tilelang_config": args.tilelang_config,
            "samples": args.samples,
            "K": weight.shape[1],
            "N_per_rank": weight.shape[0],
            "results": [],
        }
        for rows in args.rows:
            result = _measure(rows, weight, args, rank, activations)
            if rank == 0:
                report["results"].append(result)
                print(json.dumps(result), flush=True)
        if rank == 0 and args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
