"""Benchmark TP8 V4 Flash q_norm + AllGather + wq_b on SAIL PPU."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from tilelang import tvm
import tvm_ffi

from tilescale.ppu.profiler.distributed_timing import latency_summary

if __package__:
    from .v4_projection_weights import projection_weight
else:
    from v4_projection_weights import projection_weight
from tilescale.ppu._acblas import AcBlasProjection
from tilescale.ppu.norm_push import QNormPushProjection, _compile_ready_gemm
from tilescale.ppu.q_projection import QNormAllGatherProjection, compile_q_norm
from tilescale.ppu.ready_gemm import compile_dense_ready_projection, make_ready_projection
from tilescale.ppu.sailshmem import SailShmem

_EPS = 1e-6


def _measure(rows, weight, scale, session, args):
    device, world, rank = session.device, session.world, session.rank
    width, hidden = weight.shape
    stream = torch.cuda.current_stream(device)
    rng = torch.Generator().manual_seed(59 + rank)
    shape = (rows, hidden)
    source = torch.randn(shape, generator=rng).to(device=device, dtype=torch.bfloat16)
    normed = torch.empty_like(source)
    dummy = torch.empty(rows // args.tile_rows, dtype=torch.int64, device=device)
    gathered = torch.empty((world, rows, hidden), dtype=torch.bfloat16, device=device)
    output = torch.empty((world, rows, width), dtype=torch.bfloat16, device=device)
    norm = compile_q_norm(rows, hidden, args.tile_rows, _EPS)
    blas = AcBlasProjection(weight, stream)

    def collect(shard):
        dist.all_gather_into_tensor(gathered.flatten(0, 1), shard, async_op=True).wait()

    def baseline(shard, out):
        norm(shard, scale, normed, dummy, 0)
        collect(normed)
        blas(gathered, out, 0)

    with ExitStack() as stack:
        paths = {"pccl-acblas": baseline}
        if args.packed_ready_gemm or args.norm_push:
            # Give the unfused controls the same pre-bound entry and work stream.
            work_device = tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), device.index)
            run_norm = norm.adapter.get_exportable_executable().jit().main

            def prepared_baseline(shard, out):
                with tvm_ffi.use_raw_stream(work_device, stream.cuda_stream):
                    run_norm(shard, scale, normed, dummy, 0)
                    collect(normed)
                    blas(gathered, out, 0)

            paths["pccl-acblas-prepared"] = prepared_baseline
        if args.norm_push and rows in (64, 128):
            small = _compile_ready_gemm(world, rows, width, hidden, wait=False).adapter.get_exportable_executable().jit().main
            small_weight = weight.t().contiguous()
            small_input = gathered.flatten(0, 1)
            unused_signals = torch.zeros((world, rows // 8), dtype=torch.int64, device=device)

            def pccl_small(shard, out):
                with tvm_ffi.use_raw_stream(work_device, stream.cuda_stream):
                    run_norm(shard, scale, normed, dummy, 0)
                    collect(normed)
                    small(small_input, small_weight, out, unused_signals, rank, 1)

            paths["pccl-small-gemm-prepared"] = pccl_small
            for gemm in ("acblas", "packed-ready"):
                paths[f"norm-push-{gemm}"] = stack.enter_context(QNormPushProjection(session, rows, scale, weight, gemm=gemm, eps=_EPS))
        for kind, enabled in (("dense", args.dense_ready_gemm), ("packed", args.packed_ready_gemm)):
            if not enabled:
                continue
            packed = kind == "packed"
            dense = compile_dense_ready_projection(world, rows, width, hidden, wait_for_shards=False, packed_weight=packed)
            matrix = weight.t().contiguous() if packed else weight
            all_markers = torch.ones((world,), dtype=torch.int64, device=device)

            def pccl_dense(shard, out, kernel=dense, w=matrix, markers=all_markers):
                norm(shard, scale, normed, dummy, 0)
                collect(normed)
                kernel(gathered.flatten(0, 1), w, out.flatten(0, 1), markers, rank, 1)

            paths[f"pccl-{kind}-gemm"] = pccl_dense
            if packed:
                run_dense = dense.adapter.get_exportable_executable().jit().main
                flat = gathered.flatten(0, 1)

                def prepared_dense(shard, out, w=matrix, markers=all_markers, kernel=run_dense, activations=flat):
                    with tvm_ffi.use_raw_stream(work_device, stream.cuda_stream):
                        run_norm(shard, scale, normed, dummy, 0)
                        collect(normed)
                        kernel(activations, w, out.flatten(0, 1), markers, rank, 1)

                paths["pccl-packed-gemm-prepared"] = prepared_dense
            paths[f"sailshmem-dma-{kind}-ready-gemm"] = stack.enter_context(
                QNormAllGatherProjection(
                    session,
                    rows,
                    scale,
                    weight,
                    first_ranks=world,
                    tile_rows=args.tile_rows,
                    eps=_EPS,
                    transport="dma",
                    dma_streams=args.dma_streams,
                    gemm=f"{kind}-ready",
                )
            )
        if args.ready_gemm:
            consumer = make_ready_projection(world, rows, width, hidden, device)
            all_ready = torch.ones((world,), dtype=torch.int64, device=device)

            def pccl_ready(shard, out):
                norm(shard, scale, normed, dummy, 0)
                collect(normed)
                consumer(gathered, weight, out, all_ready, rank, 1)

            paths["pccl-ready-gemm"] = pccl_ready
            paths["sailshmem-dma-ready-gemm"] = stack.enter_context(
                QNormAllGatherProjection(
                    session,
                    rows,
                    scale,
                    weight,
                    first_ranks=world,
                    tile_rows=args.tile_rows,
                    eps=_EPS,
                    transport="dma",
                    dma_streams=args.dma_streams,
                    gemm="ready",
                )
            )
        for transport in dict.fromkeys(args.transports):
            prefix = "sailshmem-dma" if transport == "dma" else "sailshmem"
            for first in dict.fromkeys(args.first_ranks):
                label = f"{prefix}-{first}+{world - first}"
                paths[label] = stack.enter_context(
                    QNormAllGatherProjection(
                        session,
                        rows,
                        scale,
                        weight,
                        first_ranks=first,
                        tile_rows=args.tile_rows,
                        eps=_EPS,
                        local_first=args.local_first,
                        transport=transport,
                        dma_streams=args.dma_streams,
                    )
                )

        # Queue different activations back to back to check publication and slot
        # reuse, then validate a result from each generation on every rank.
        inputs = [source * 0.5 + offset for offset in (0.0, 0.25, -0.5, 0.75)]
        expected = []
        for shard in inputs:
            values = shard.float()
            normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + _EPS)
            collect((normalized * scale).to(shard.dtype))
            expected.append((gathered.flatten(0, 1) @ weight.t()).view_as(output))
        outputs = [torch.empty_like(output) for _ in inputs]
        for name, run in paths.items():
            for result in outputs:
                result.fill_(float("nan"))
            for shard, result in zip(inputs, outputs):
                run(shard, result)
            for result, reference in zip(outputs, expected):
                torch.testing.assert_close(
                    result,
                    reference,
                    rtol=0.02,
                    atol=0.02,
                    msg=lambda message, name=name: f"{name}: {message}",
                )
            stream.synchronize()
            dist.barrier()
        del expected, outputs

        for run in paths.values():
            for _ in range(args.warmup):
                run(source, output)
            stream.synchronize()
            dist.barrier()
        samples = {name: [] for name in paths}
        trace_names = ("pccl-acblas-prepared", "sailshmem-dma-packed-ready-gemm", "norm-push-acblas", "norm-push-packed-ready")
        trace_times = {name: ([], []) for name in trace_names if name in paths} if args.trace_samples else {}
        # Asight timestamps use Linux's raw monotonic clock on SAIL.
        clock_ns = partial(time.clock_gettime_ns, time.CLOCK_MONOTONIC_RAW) if args.trace_samples else time.perf_counter_ns
        for i in range(args.samples):
            for name in paths if i % 2 == 0 else reversed(paths):
                dist.barrier()
                stream.synchronize()
                start = clock_ns()
                paths[name](source, output)
                if name in trace_times:
                    submitted = clock_ns()
                stream.synchronize()
                samples[name].append((clock_ns() - start) / 1000)
                if name in trace_times:
                    starts, issues = trace_times[name]
                    starts.append(start)
                    issues.append((submitted - start) / 1000)

        results = {name: latency_summary(timings, device) for name, timings in samples.items()}
        for name, (starts, issues) in trace_times.items():
            for key, values, dtype in (
                ("rank_starts_ns", starts, torch.int64),
                ("rank_submit_us", issues, torch.float64),
                ("rank_samples_us", samples[name], torch.float64),
            ):
                local = torch.tensor(values, dtype=dtype, device=device)
                gathered_values = torch.empty((world, args.samples), dtype=dtype, device=device)
                dist.all_gather_into_tensor(gathered_values.flatten(), local)
                results[name][key] = gathered_values.cpu().tolist()
    return {"tokens": world * rows, "rows_per_rank": rows, "paths": results}


def _q_norm_scale(args, hidden, device):
    if args.checkpoint is None:
        return torch.linspace(0.75, 1.25, hidden, dtype=torch.float32, device=device)
    from safetensors import safe_open

    key = args.weight_key.rsplit(".", 1)[0] + ".q_norm.weight"
    with safe_open(args.checkpoint, framework="pt", device="cpu") as checkpoint:
        scale = checkpoint.get_tensor(key)
    if scale.shape != (hidden,):
        raise ValueError(f"Expected {key} to have shape [{hidden}]")
    return scale.to(device=device, dtype=torch.float32)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[64, 128, 512], help="Input tokens per rank")
    parser.add_argument("--first-ranks", type=int, nargs="+", default=[7, 8], help="Number of consecutive rank shards in the first GEMM")
    parser.add_argument("--tile-rows", type=int, default=16, help="Row count per readiness signal")
    parser.add_argument("--transports", nargs="+", choices=["tilelang", "dma"], default=["tilelang"])
    parser.add_argument("--ready-gemm", action="store_true", help="Include the single-launch GEMM and its PCCL control")
    parser.add_argument(
        "--norm-push", action="store_true", help="Include direct norm publication to symmetric memory for 64/128 rows per rank"
    )
    parser.add_argument("--dense-ready-gemm", action="store_true", help="Include the ready GEMM with the dense grid and its PCCL control")
    parser.add_argument(
        "--packed-ready-gemm", action="store_true", help="Include the GEMM with prepared projection weights and its PCCL control"
    )
    parser.add_argument(
        "--trace-samples", action="store_true", help="Save per-rank host submission and completion times for Asight analysis"
    )
    parser.add_argument("--dma-streams", type=int, default=3, help="Number of PPU copy streams per rank for the DMA path")
    parser.add_argument("--local-first", action="store_true", help="Project the group containing this rank first")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weight-key", default="layers.0.attn.wq_b")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trace_samples and (
        not args.output or len(args.rows) != 1 or not (args.packed_ready_gemm or (args.norm_push and args.rows[0] in (64, 128)))
    ):
        parser.error("--trace-samples requires --output and one row size with a packed-ready or norm-push path")
    if min(*args.rows, args.warmup, args.samples, args.tile_rows, args.dma_streams) < 1 or any(rows % args.tile_rows for rows in args.rows):
        parser.error("sizes and sample counts must be positive and rows must be divisible by tile-rows")
    if any(not 1 <= first <= 8 for first in args.first_ranks):
        parser.error("first-ranks must be between 1 and 8")

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    try:
        world = dist.get_world_size()
        if world != 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != world:
            raise RuntimeError("Run on one host with torchrun --standalone --nproc-per-node=8")
        weight = projection_weight(args.checkpoint, args.weight_key, rank, world, device)
        scale = _q_norm_scale(args, weight.shape[1], device)
        with SailShmem(device) as session:
            report = {
                "device": torch.cuda.get_device_name(device),
                "tp": world,
                "samples": args.samples,
                "tile_rows": args.tile_rows,
                "local_first": args.local_first,
                "dma_streams": args.dma_streams,
                "input": "synthetic BF16 inputs before q_norm",
                "weights": "checkpoint weights" if args.checkpoint else "synthetic weights with V4 Flash dimensions",
                "K": weight.shape[1],
                "N_per_rank": weight.shape[0],
                "results": [],
            }
            for rows in args.rows:
                result = _measure(rows, weight, scale, session, args)
                if rank == 0:
                    report["results"].append(result)
                    if not args.trace_samples:
                        print(json.dumps(result), flush=True)
        if rank == 0 and args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
