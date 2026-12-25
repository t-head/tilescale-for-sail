"""Compare serial and overlapped row-parallel GEMM and PCCL ReduceScatter."""

import argparse
from datetime import timedelta
import json
import math
import os
import time

import torch
import torch.distributed as dist

from tilescale.ppu.profiler.distributed_timing import latency_summary

from tilescale.ppu._acblas import AcBlasProjection


class GemmReduceScatter:
    """Project K-sharded input and sum the partial output into token shards."""

    def __init__(self, inputs, weight, chunks, overlap=False):
        self._chunks = inputs.split(inputs.shape[1] // chunks, dim=1)
        self._compute = torch.cuda.current_stream(inputs.device)
        self._collective = torch.cuda.Stream(device=inputs.device) if overlap else self._compute
        self._project = AcBlasProjection(weight, self._compute)
        self._partial = [inputs.new_empty((inputs.shape[0], chunk.shape[1], weight.shape[0])) for chunk in self._chunks]
        self._overlap = overlap
        self._ready = [torch.cuda.Event() for _ in self._chunks] if overlap else []
        self._done = [torch.cuda.Event() for _ in self._chunks] if overlap else []

    @staticmethod
    def _reduce(partial, out):
        dist.reduce_scatter_tensor(out, partial.flatten(0, 1), async_op=True).wait()

    def __call__(self, out):
        for index, (inputs, partial, output) in enumerate(zip(self._chunks, self._partial, out.chunk(len(self._chunks)), strict=True)):
            self._project(inputs, partial, 0)
            if self._overlap:
                self._ready[index].record(self._compute)
                with torch.cuda.stream(self._collective):
                    self._collective.wait_event(self._ready[index])
                    self._reduce(partial, output)
                    self._done[index].record(self._collective)
            else:
                self._reduce(partial, output)
        # Join the collective stream so caller reads and repeated calls can
        # safely consume the output and reuse the scratch on the compute stream.
        for done in self._done:
            self._compute.wait_event(done)


def _profile_stages(path, out, samples):
    start, projected, done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    gemm_us, scatter_us = [], []
    for _ in range(samples):
        dist.barrier()
        start.record()
        path._project(path._chunks[0], path._partial[0], 0)
        projected.record()
        path._reduce(path._partial[0], out)
        done.record()
        done.synchronize()
        gemm_us.append(start.elapsed_time(projected) * 1000)
        scatter_us.append(projected.elapsed_time(done) * 1000)
    return {
        "gemm_p50_us": latency_summary(gemm_us, out.device)["p50_us"],
        "reduce_scatter_p50_us": latency_summary(scatter_us, out.device)["p50_us"],
    }


def _measure(rows, args, device, rank, world):
    rng = torch.Generator().manual_seed(410 + rank)
    inputs = torch.randn((world, rows, args.hidden), generator=rng).to(device=device, dtype=torch.bfloat16)
    weight = (torch.randn((args.width, args.hidden), generator=rng) / math.sqrt(args.hidden)).to(device=device, dtype=torch.bfloat16)
    reference = (inputs.flatten(0, 1) @ weight.t()).view(world, rows, args.width)
    dist.all_reduce(reference)
    reference = reference[rank]
    out = inputs.new_empty((rows, args.width))
    paths = {
        "acblas-serial": GemmReduceScatter(inputs, weight, 1),
        "acblas-chunked-serial": GemmReduceScatter(inputs, weight, args.chunks),
        "acblas-pipeline": GemmReduceScatter(inputs, weight, args.chunks, overlap=True),
    }
    for name, path in paths.items():
        for _ in range(args.warmup):
            path(out)
        torch.cuda.current_stream().synchronize()
        torch.testing.assert_close(out, reference, atol=0.04, rtol=0.02, msg=lambda msg, name=name: f"{name}: {msg}")

    samples = {name: [] for name in paths}
    for index in range(args.samples):
        names = paths if index % 2 == 0 else reversed(paths)
        for name in names:
            dist.barrier()
            torch.cuda.current_stream().synchronize()
            start = time.perf_counter_ns()
            paths[name](out)
            torch.cuda.current_stream().synchronize()
            samples[name].append((time.perf_counter_ns() - start) / 1000)

    return {
        "total_tokens": world * rows,
        "hidden_per_rank": args.hidden,
        "width": args.width,
        "chunks": args.chunks,
        "paths": {name: latency_summary(times, device) for name, times in samples.items()},
        "baseline_events": _profile_stages(paths["acblas-serial"], out, args.samples),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[128, 512, 2048], help="Output rows per rank")
    parser.add_argument("--hidden", type=int, default=512, help="Input K per rank")
    parser.add_argument("--width", type=int, default=4096, help="Output width")
    parser.add_argument("--chunks", type=int, default=2)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.chunks < 2 or min(*args.rows, args.hidden, args.width, args.samples, args.warmup) < 1:
        parser.error("rows, dimensions, and sample counts must be positive and chunks must be at least 2")
    if any(rows % args.chunks for rows in args.rows):
        parser.error("each row count must be divisible by chunks")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    try:
        world = dist.get_world_size()
        if world != 2 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != world:
            raise RuntimeError("Run with torchrun --standalone --nproc-per-node=2 on one PPU host")
        for rows in args.rows:
            result = _measure(rows, args, device, rank, world)
            if rank == 0:
                print(json.dumps(result), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
