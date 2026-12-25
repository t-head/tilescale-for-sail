"""Measure same-node PCCL AllGather and sailSHMEM peer-read GEMM on two PPUs."""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from tilescale.ppu.profiler.distributed_timing import latency_summary

if __package__:
    from .example_ppu_allgather_gemm import make_gemm
else:
    from example_ppu_allgather_gemm import make_gemm
import tilelang
from tilescale.ppu._acblas import AcBlasProjection
from tilescale.ppu.ipc import IpcRuntime
from tilescale.ppu.peer_gemm import make_resident_peer_gemm
from tilescale.ppu.sailshmem import SailShmem


def compile_resident_paths(rows, width, hidden, device, target, peer_rank):
    shared_limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    block_cols = min(512, 1 << (width.bit_length() - 1))
    output_tiles = (width + block_cols - 1) // block_cols
    threads = block_cols // 2
    rows_per_block = 64 if rows >= 1024 else 32
    block_k = 64 if hidden <= 1024 and hidden % 64 == 0 else 32
    # Smaller inputs have too few row blocks to occupy the PPU with one CTA
    # per row tile. Give their hybrid path more parallel column groups.
    hybrid_columns = min(output_tiles, 4) if rows < 1024 else None
    paths = {}
    for name, preferred_rows, tile_k, column_tiles, pipeline, source_rank in (
        ("sailshmem-row-resident", rows_per_block, block_k, None, False, None),
        ("sailshmem-column-grouped", 64, 32, 4, False, None),
        ("sailshmem-pipelined", rows_per_block, block_k, None, True, None),
        ("sailshmem-hybrid", rows_per_block, 32 if hybrid_columns is not None else block_k, hybrid_columns, True, peer_rank),
    ):
        if name == "sailshmem-column-grouped" and output_tiles <= column_tiles:
            continue
        # The activation and two pipelined weight tiles are BF16.
        max_rows = (shared_limit - 4 * block_cols * tile_k) // (2 * hidden)
        block_rows = next((size for size in (64, 32, 16) if size <= min(max_rows, preferred_rows)), None)
        if block_rows is None:
            continue
        program = make_resident_peer_gemm(
            rows,
            width,
            hidden,
            block_rows=block_rows,
            block_cols=block_cols,
            block_k=tile_k,
            threads=threads,
            column_tiles=column_tiles,
            pipeline_across_columns=pipeline,
            source_rank=source_rank,
        )
        kernel = tilelang.compile(
            program,
            target=target,
            execution_backend="tvm_ffi",
            pass_configs={"tl.disable_aiu_lower": False, "tl.disable_ldmat_swzl": False},
        )
        reads = math.ceil(output_tiles / (column_tiles or output_tiles))
        paths[name] = (kernel, reads, source_rank)
    return paths


def profile_steps(paths, args, stream, device):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for run in paths.values():
        for _ in range(args.warmup):
            run()
        stream.synchronize()
        dist.barrier()
    samples = {name: [] for name in paths}
    for index in range(args.samples):
        for name in paths if index % 2 == 0 else reversed(paths):
            dist.barrier()
            stream.synchronize()
            start.record(stream)
            paths[name]()
            stop.record(stream)
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000)
    return {name: latency_summary(times, device) for name, times in samples.items()}


def measure(rows, args, session):
    device = session.device
    shape = (rows, args.hidden)
    rng = torch.Generator().manual_seed(session.rank)
    shard = (torch.randn(shape, generator=rng) / math.sqrt(args.hidden)).to(device=device, dtype=torch.bfloat16)
    weight = torch.randn((args.hidden, args.width), generator=rng).to(device=device, dtype=shard.dtype)
    gathered = torch.empty((2, *shape), device=device, dtype=shard.dtype)
    local_pointers = torch.tensor([part.data_ptr() for part in gathered], device=device, dtype=torch.int64)
    out = torch.empty((2, rows, args.width), device=device, dtype=shard.dtype)
    stream = torch.cuda.current_stream(device)
    target = {"kind": "ppu", "arch": "ppu_15"}
    kernel = tilelang.compile(make_gemm(rows, args.width, args.hidden), target=target, execution_backend="tvm_ffi")
    rank, peer_rank = session.rank, 1 - session.rank
    resident = compile_resident_paths(rows, args.width, args.hidden, device, target, peer_rank)
    packed_weight = weight.t().contiguous()
    acblas = AcBlasProjection(packed_weight, stream)
    runtime = IpcRuntime()
    nbytes = shard.numel() * shard.element_size()
    peer_stream = torch.cuda.Stream(device=device) if "sailshmem-hybrid" in resident else None
    if peer_stream is not None:
        input_ready, peer_done = (torch.cuda.Event() for _ in range(2))
        local_input = shard.unsqueeze(0)
        local_output = out[rank : rank + 1]
        peer_output = out[peer_rank]

    def gather():
        dist.all_gather_into_tensor(gathered.flatten(0, 1), shard, async_op=True).wait()

    def pccl_tilelang():
        gather()
        kernel(local_pointers, weight, out.flatten(0, 1), 0)

    def pccl_acblas():
        gather()
        acblas(gathered, out, 0)

    with session.allocate(nbytes) as (address, peer_pointers), session.register(gathered):

        def preload():
            runtime.copy_from_tensor(address, shard, device=device.index, capacity=nbytes)
            session.barrier()

        def peer_read():
            kernel(peer_pointers, weight, out.flatten(0, 1), 0)

        def resident_read(resident_kernel, pointers, source_rank):
            if source_rank is None:
                resident_kernel(pointers, packed_weight, out.flatten(0, 1))
                return
            input_ready.record(stream)
            with torch.cuda.stream(peer_stream):
                peer_stream.wait_event(input_ready)
                resident_kernel(pointers, packed_weight, peer_output)
                peer_done.record(peer_stream)
            acblas(local_input, local_output, 0)
            stream.wait_event(peer_done)

        def staged(read):
            def run():
                preload()
                read()
                # Every rank must finish reading before the next write.
                session.barrier()

            return run

        def bulk_acblas():
            for rank in range(session.world):
                session.get(gathered[rank], address, rank)
            acblas(gathered, out, 0)

        paths = {
            "pccl-tilelang": pccl_tilelang,
            "sailshmem-preplaced": peer_read,
            "sailshmem-staged": staged(peer_read),
            "sailshmem-bulk-acblas": bulk_acblas,
            "pccl-acblas": pccl_acblas,
        }
        for name, (resident_kernel, _, source_rank) in resident.items():
            paths[name] = lambda resident_kernel=resident_kernel, source_rank=source_rank: resident_read(
                resident_kernel, peer_pointers, source_rank
            )
        if "sailshmem-row-resident" in paths:
            paths["sailshmem-row-resident-staged"] = staged(paths["sailshmem-row-resident"])

        def check_outputs():
            gather()
            expected = gathered @ weight
            preload()
            for name, run in paths.items():
                # Make a missed gather or output write fail the check.
                gathered.fill_(float("nan"))
                out.fill_(float("nan"))
                run()
                torch.testing.assert_close(out, expected, rtol=0.02, atol=0.02, msg=lambda message, name=name: f"{name}: {message}")
                stream.synchronize()
                dist.barrier()

        check_outputs()
        # Confirm reads see updated inputs and the allocation can be reused.
        shard.mul_(-0.5)
        check_outputs()

        for run in paths.values():
            for _ in range(args.warmup):
                run()
            stream.synchronize()
            # A staged path may overwrite an allocation read by the previous path.
            dist.barrier()
        samples = {name: [] for name in paths}
        for index in range(args.samples):
            for name in paths if index % 2 == 0 else reversed(paths):
                dist.barrier()
                stream.synchronize()
                start = time.perf_counter_ns()
                paths[name]()
                stream.synchronize()
                samples[name].append((time.perf_counter_ns() - start) / 1000)

        if args.profile:
            gather()
            probes = {
                "pccl-allgather": gather,
                "acblas-local": lambda: acblas(gathered, out, 0),
                "pccl-acblas": pccl_acblas,
            }
            for name, (resident_kernel, _, source_rank) in resident.items():
                probes[f"{name}-local"] = lambda resident_kernel=resident_kernel, source_rank=source_rank: resident_read(
                    resident_kernel, local_pointers, source_rank
                )
                probes[name] = paths[name]
            device_events = profile_steps(probes, args, stream, device)

    report = {
        "total_tokens": 2 * rows,
        "width_per_rank": args.width,
        "hidden": args.hidden,
        "logical_reads_per_remote_activation": {
            "sailshmem-preplaced": args.width // 128,
            **{name: reads for name, (_, reads, _) in resident.items()},
        },
        "paths": {name: latency_summary(times, device) for name, times in samples.items()},
    }
    if args.profile:
        report["device_events"] = device_events
    return report


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[128, 512, 2048], help="Input rows per rank")
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--profile", action="store_true", help="Time local and peer GEMMs and PCCL separately with device events")
    parser.add_argument("--nvshmem-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(rows <= 0 or rows % 128 for rows in args.rows) or args.width <= 0 or args.width % 128 or args.hidden <= 0 or args.hidden % 32:
        parser.error("rows and width must be positive multiples of 128 and hidden a positive multiple of 32")
    if min(args.warmup, args.samples) < 1:
        parser.error("warmup and samples must be positive")
    if os.environ.get("WORLD_SIZE") != "2" or os.environ.get("LOCAL_WORLD_SIZE") != "2":
        parser.error("use torchrun with two local ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((1, 5), (8, 9)):
        parser.error("the benchmark requires PPU 1.5")
    dist.init_process_group("nccl", timeout=timedelta(seconds=60), device_id=device)
    try:
        report = []
        with SailShmem(device, library_dir=args.nvshmem_dir) as session:
            for rows in args.rows:
                result = measure(rows, args, session)
                if session.rank == 0:
                    report.append(result)
                    print(json.dumps(result), flush=True)
        if args.output is not None and report:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
