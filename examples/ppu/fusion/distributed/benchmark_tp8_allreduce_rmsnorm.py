"""Time TP8 decode AllReduce + residual + RMSNorm against native PCCL and TileLang."""

import argparse
import ctypes as ct
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import tvm_ffi

from tilescale.ppu.profiler.distributed_timing import capture, measure

from tilescale.ppu.allreduce_rmsnorm import AllReduceResidualRMSNorm, _compile_norm
from tilescale.ppu.sailshmem import SailShmem


def bind_pccl(group, source, destination, stream):
    """Prebind native out-of-place AllReduce on a warmed, dedicated PCCL communicator."""
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    path = sdk / "targets/x86_64-linux/lib/libpccl.so"
    api = ct.CDLL(str(path) if path.is_file() else "libpccl.so")
    api.pcclAllReduce.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    api.pcclGetErrorString.argtypes = [ct.c_int]
    api.pcclGetErrorString.restype = ct.c_char_p
    # pcclBfloat16 = 9, pcclSum = 0 (pccl.h). The process group owns the communicator.
    comm = group._get_backend(source.device)._comm_ptr()
    if not comm:
        raise RuntimeError("Warm up the PCCL communicator before binding AllReduce")
    args = (source.data_ptr(), destination.data_ptr(), source.numel(), 9, 0, comm, stream.cuda_stream)

    def run():
        status = api.pcclAllReduce(*args)
        if status:
            raise RuntimeError(f"PCCL AllReduce failed: {api.pcclGetErrorString(status)!r}")

    return run


def reference(x, residual, weight, eps):
    accumulated = x.float()
    dist.all_reduce(accumulated)
    updated = (accumulated.bfloat16().float() + residual.float()).bfloat16()
    value = updated.float()
    normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps) * weight.float()
    return updated, normalized.bfloat16()


def verify(results, expected, name):
    error = None
    native = name.startswith("pccl-")
    for case, ((updated, output), (ref_res, ref_norm)) in enumerate(zip(results, expected, strict=True)):
        try:
            # PCCL can round at intermediate BF16 reductions.
            torch.testing.assert_close(updated, ref_res, atol=0.065 if native else 0, rtol=0.015 if native else 0)
            torch.testing.assert_close(output, ref_norm, atol=0.035 if native else 0.008, rtol=0.015 if native else 0.006)
        except AssertionError as exc:
            error = f"{name}, rank {dist.get_rank()}, input {case}: {exc}"
            break
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise AssertionError(next(err for err in errors if err))


def benchmark(tokens, args, session, group):
    device, rank = session.device, session.rank
    stream = torch.cuda.current_stream(device)
    rng = torch.Generator(device=device).manual_seed(345)
    shape = (tokens, 4096)
    weight = (torch.randn(4096, device=device, generator=rng) * 0.25 + 1).bfloat16()
    residual = torch.randn(shape, device=device, generator=rng).bfloat16()
    rng.manual_seed(1127 + rank)
    x = torch.randn(shape, device=device, generator=rng).bfloat16()
    reduced, updated, output = (torch.empty_like(x) for _ in range(3))
    allreduce = bind_pccl(group, x, reduced, stream)
    eps = 1e-6
    with AllReduceResidualRMSNorm(session, tokens, weight, eps=eps) as plan:
        scratch = torch.zeros(1, device=device, dtype=torch.uint64)
        norm_args = tuple(tvm_ffi.from_dlpack(t.detach()) for t in (reduced, residual, weight, updated, output, scratch))
        paths = {}
        for threads in args.norm_threads:
            norm = _compile_norm(tokens, eps, threads, packets=False)

            def baseline(norm=norm):
                allreduce()
                with tvm_ffi.use_raw_stream(plan._work_device, stream.cuda_stream):
                    norm(*norm_args)

            paths[f"pccl-tilelang-{threads}"] = baseline
        paths["tilescale"] = plan.bind(x, residual, updated, output)

        inputs = [
            (x.clone(), residual.clone()),
            (-x, -residual),
            (x * 0, residual * 0),
            (torch.full_like(x, rank + 1), torch.ones_like(residual)),
            (x * 0.25, residual + 2),
        ]
        expected = [reference(part, skip, weight, eps) for part, skip in inputs]
        snapshots = [(torch.empty_like(x), torch.empty_like(x)) for _ in inputs]

        def check_paths(runs):
            for name, run in runs.items():
                for i, ((part, skip), (dst_res, dst_norm)) in enumerate(zip(inputs, snapshots, strict=True)):
                    x.copy_(part)
                    residual.copy_(skip)
                    updated.fill_(float("nan"))
                    output.fill_(float("nan"))
                    if name == "tilescale" and i == 2 and rank == 7:
                        time.sleep(0.003)
                    run()
                    dst_res.copy_(updated)
                    dst_norm.copy_(output)
                verify(snapshots, expected, name)
            x.copy_(inputs[0][0])
            residual.copy_(inputs[0][1])

        # Check the ordinary call interface with different buffer addresses on every submission.
        for (part, skip), (dst_res, dst_norm) in zip(inputs, snapshots, strict=True):
            plan(part, skip, dst_res, dst_norm)
        verify(snapshots, expected, "tilescale-direct")
        # Exercise contiguous slices whose first BF16 element has a two-byte offset.
        views = [torch.empty(x.numel() + 1, device=device, dtype=x.dtype)[1:].view(shape) for _ in range(4)]
        views[0].copy_(inputs[0][0])
        views[1].copy_(inputs[0][1])
        plan(*views)
        verify([(views[2], views[3])], expected[:1], "tilescale-offset-view")
        check_paths(paths)
        eager = measure(paths, args.warmup, args.samples, device, trace_rank_entry=args.trace_rank_entry)
        graphs = {name: capture(run, stream) for name, run in paths.items()}
        check_paths(graphs)
        replay = measure(graphs, args.warmup, args.samples, device, trace_rank_entry=args.trace_rank_entry)
        del graphs
    return {"tokens": tokens, "eager": eager, "graph": replay}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--norm-threads", type=int, nargs="+", choices=(64, 128, 256, 512, 1024), default=[64, 128, 256, 512, 1024])
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--trace-rank-entry", action="store_true", help="Split the P95 sample at the last local rank’s entry time")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(not 1 <= n <= 32 for n in args.tokens) or min(args.warmup, args.samples) < 1:
        parser.error("Use 1 to 32 tokens and positive timing counts")
    if int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 8 or int(os.environ.get("WORLD_SIZE", 0)) != 8:
        parser.error("Use torchrun --standalone --nproc-per-node=8 on one PPU host")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=3))
    try:
        group = dist.new_group(backend="nccl")
        stream = torch.cuda.Stream(device=device)
        report = {
            "device": torch.cuda.get_device_name(device),
            "tp": 8,
            "hidden": 4096,
            "dtype": "bfloat16",
            "norm_threads": args.norm_threads,
            "warmup": args.warmup,
            "samples": args.samples,
            "trace_rank_entry": args.trace_rank_entry,
            "results": [],
        }
        with torch.cuda.stream(stream), SailShmem(device) as session:
            dist.all_reduce(torch.zeros(1, device=device), group=group)
            stream.synchronize()
            for tokens in args.tokens:
                row = benchmark(tokens, args, session, group)
                report["results"].append(row)
                if session.rank == 0:
                    print(json.dumps(row), flush=True)
        if dist.get_rank() == 0 and args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        dist.destroy_process_group(group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
