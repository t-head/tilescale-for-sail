"""Validate and benchmark TP8 Qwen3-8B down projection with a sequence-parallel RMSNorm."""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import tvm_ffi
import tilelang

from tilescale.ppu.profiler.distributed_timing import capture, measure

if __package__:
    from .benchmark_ppu_gemm_reduce_scatter import GemmReduceScatter as AcBlasReduceScatter
    from .benchmark_tp8_gemm_reduce_scatter import check_output, check_pccl, reduction_reference
else:
    from benchmark_ppu_gemm_reduce_scatter import GemmReduceScatter as AcBlasReduceScatter
    from benchmark_tp8_gemm_reduce_scatter import check_output, check_pccl, reduction_reference

from tilescale.ppu.gemm_reduce_scatter import GemmReduceScatter, _compile_rmsnorm
from tilescale.ppu.sailshmem import SailShmem


def benchmark(tokens, args, session):
    device, rank, world = session.device, session.rank, session.world
    rows, hidden, width, eps = tokens // world, 1536, 4096, 1e-6
    rng = torch.Generator(device=device).manual_seed(410 + rank)
    weight = (torch.randn((width, hidden), device=device, generator=rng) / math.sqrt(hidden)).bfloat16()
    x = torch.randn((tokens, hidden), device=device, generator=rng).bfloat16()
    residual = torch.randn((rows, width), device=device, generator=rng).bfloat16()
    gamma_rng = torch.Generator(device=device).manual_seed(733)
    gamma = (1.0 + 0.1 * torch.randn((width,), device=device, generator=gamma_rng)).bfloat16()
    updated, output, reduced = (torch.empty_like(residual) for _ in range(3))
    work_device = tilelang.tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), device.index)
    stream = torch.cuda.current_stream(device)
    add_norm = _compile_rmsnorm(rows, width, eps, add_residual=True)
    controls = {"acblas-pccl": AcBlasReduceScatter(x.view(world, rows, hidden), weight, 1)}
    for chunks in args.chunks:
        controls[f"acblas-pccl-pipeline-x{chunks}"] = AcBlasReduceScatter(x.view(world, rows, hidden), weight, chunks, overlap=True)

    def reference_epilogue(projected, skip):
        added = (projected.float() + skip.float()).bfloat16()
        fp = added.float()
        norm = (fp * torch.rsqrt(fp.square().mean(dim=-1, keepdim=True) + eps) * gamma.float()).bfloat16()
        return added, norm

    def expected(shard, skip):
        exact, magnitude = reduction_reference(shard, weight, rank)
        return reference_epilogue(exact.bfloat16(), skip), exact, magnitude

    def check(name, actual, target, *, epilogue_only=False):
        for label, value, want in zip(("residual", "normalized"), actual, target, strict=True):
            if epilogue_only:
                check_output(f"{name} {label}", value, want, fused=True, atol=0, rtol=0 if label == "residual" else 0.008)
            else:
                check_output(f"{name} {label}", value, want, fused=True)

    def baseline(plan):
        plan(reduced)
        with tvm_ffi.use_raw_stream(work_device, stream.cuda_stream):
            add_norm(reduced, residual, gamma, updated, output)

    shapes = ((1, 0), (-1, 0.25), (0.5, -0.25), (0, 1), (1, -0.5))
    inputs = [((x * scale + shift).bfloat16(), (residual * (1 + shift) - scale).bfloat16()) for scale, shift in shapes]
    inputs[0] = (x.clone(), residual.clone())
    answers = [expected(shard, skip) for shard, skip in inputs]
    destinations = [(torch.full_like(updated, float("nan")), torch.full_like(output, float("nan"))) for _ in inputs]

    with GemmReduceScatter(session, rows, weight, norm_weight=gamma, eps=eps, store_bytes=args.store_bytes) as fused:
        paths = {name: (lambda plan=plan: baseline(plan)) for name, plan in controls.items()}
        paths["tilescale"] = lambda: fused(x, output, residual=residual, updated=updated)

        def check_paths(calls, answer):
            target, exact, magnitude = answer
            for name, run in calls.items():
                updated.fill_(float("nan"))
                output.fill_(float("nan"))
                run()
                if name == "tilescale":
                    check(name, (updated, output), target)
                else:
                    check_pccl(name, reduced, exact, magnitude)
                    check(name, (updated, output), reference_epilogue(reduced, residual), epilogue_only=True)

        check_paths(paths, answers[0])
        dist.barrier()
        for i, ((shard, skip), (add, norm)) in enumerate(zip(inputs, destinations, strict=True)):
            if i == 1 and rank == 7:
                time.sleep(0.005)
            fused(shard, norm, residual=skip, updated=add)
        for actual, (target, _, _) in zip(destinations, answers, strict=True):
            check("queued TileScale", actual, target)

        summary = {"tokens": tokens, "tokens_per_rank": rows, "correctness": "passed"}
        if not args.check_only:
            summary["eager"] = measure(paths, args.warmup, args.samples, device)

        replays = {name: capture(run, stream) for name, run in paths.items()}
        x.copy_(inputs[-1][0])
        residual.copy_(inputs[-1][1])
        check_paths(replays, answers[-1])
        dist.barrier()
        for i, ((shard, skip), (add, norm)) in enumerate(zip(inputs, destinations, strict=True)):
            x.copy_(shard)
            residual.copy_(skip)
            if i == 1 and rank == 7:
                time.sleep(0.005)
            # The changing inputs and copied-out results are ordered on the graph stream.
            updated.fill_(float("nan"))
            output.fill_(float("nan"))
            replays["tilescale"]()
            add.copy_(updated)
            norm.copy_(output)
        for actual, (target, _, _) in zip(destinations, answers, strict=True):
            check("replayed TileScale", actual, target)

        if not args.check_only:
            x.copy_(inputs[0][0])
            residual.copy_(inputs[0][1])
            summary["graph"] = measure(replays, args.warmup, args.samples, device)
        del replays
    return summary


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 1024, 4096], choices=(512, 1024, 4096))
    parser.add_argument("--chunks", type=int, nargs="*", default=[2, 4, 8], choices=(2, 4, 8), help="Also test chunked PCCL pipelines")
    parser.add_argument("--store-bytes", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--check-only", action="store_true", help="Validate eager and graph outputs without timing")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.warmup, args.samples) < 1:
        parser.error("Warmup and sample counts must be positive")
    if int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 8 or int(os.environ.get("WORLD_SIZE", 0)) != 8:
        parser.error("Use torchrun --standalone --nproc-per-node=8 on one PPU 1.5 host")

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=3), device_id=device)
    report = {
        "device": torch.cuda.get_device_name(device),
        "tp": 8,
        "K_per_rank": 1536,
        "N": 4096,
        "dtype": "bfloat16",
        "store_bytes": args.store_bytes,
        "chunks": args.chunks,
        "warmup": args.warmup,
        "samples": args.samples,
        "check_only": args.check_only,
        "results": [],
    }
    with torch.cuda.stream(torch.cuda.Stream(device=device)), SailShmem(device) as session:
        for tokens in args.tokens:
            result = benchmark(tokens, args, session)
            report["results"].append(result)
            if session.rank == 0:
                print(json.dumps(result), flush=True)
    if dist.get_rank() == 0 and args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
