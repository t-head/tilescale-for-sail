"""Compare TP8 TileScale GEMM/ReduceScatter with AcBLAS/PCCL on Qwen3-8B down_proj shapes."""

import argparse
from copy import copy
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
from tilescale.ppu.profiler.rs_publication_trace import profile_publication

if __package__:
    from .benchmark_ppu_gemm_reduce_scatter import GemmReduceScatter as AcBlasReduceScatter
else:
    from benchmark_ppu_gemm_reduce_scatter import GemmReduceScatter as AcBlasReduceScatter

from tilescale.ppu import language as T
from tilescale.ppu.gemm_reduce_scatter import GemmReduceScatter, _compile_projection, _compile_reduction, _entry
from tilescale.ppu.sailshmem import SailShmem


def reduction_reference(x, weight, rank):
    # Match the communicating paths' BF16 partials, using FP32 GEMM and a
    # full FP32 reduction independently of the tested kernels and shard layout.
    partial = (x.float() @ weight.float().T).bfloat16().float()
    stats = torch.stack((partial, partial.abs()))
    dist.all_reduce(stats)
    return stats.chunk(dist.get_world_size(), dim=1)[rank].unbind(0)


def check_pccl(name, out, exact, magnitude):
    # PCCL may round after each BF16 addition. Scale by sum(abs(partials))
    # rather than abs(sum(partials)), which can be tiny after cancellation.
    error = (out.float() - exact).abs() / magnitude.clamp_min(1e-3)
    check_output(name + " PCCL reduction", error, torch.zeros_like(error), fused=False, atol=0.035, rtol=0)


def check_output(name, out, expected, *, fused, atol=None, rtol=None):
    # All ranks leave the collective workspace together on a numerical error.
    error = None
    try:
        torch.testing.assert_close(
            out,
            expected,
            atol=(0.035 if fused else 0.06) if atol is None else atol,
            rtol=(0.012 if fused else 0.02) if rtol is None else rtol,
        )
    except AssertionError as exc:
        error = f"rank {dist.get_rank()}, {name}: {exc}"
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise AssertionError(next(message for message in errors if message))


def _compile_ready_probe():
    @T.prim_func
    def wait_until_published(epochs: T.Tensor((2,), T.int64), counts: T.Tensor((2,), T.int64)):
        with T.Kernel(1, threads=32):
            if T.get_thread_binding() == 0:
                epoch = epochs[1]
                slot = T.cast(epoch % 2, T.int32)
                expected = ((epoch + 1) // 2) * 8
                while T.atomic_load(counts[slot], memory_order="acquire", scope="system") != expected:
                    T.evaluate(T.call_extern("int32", "__nanosleep", T.uint32(64)))

    return _entry(tilelang.compile(wait_until_published, target="ppu", execution_backend="tvm_ffi"))


def trace_fused_stages(fused, x, out, expected, paths, args, *, graph, ready_probe=None):
    """Measure stage intervals on the production stream in a separate round."""
    stream = torch.cuda.current_stream(x.device)
    phases = ("publish", "wait_and_reduce") if fused._publish is not None else ("barrier", "reduce")
    if ready_probe is not None:
        phases = ("publish", "ready_probe", "reduce_after_ready")
    phases = ("gemm_with_peer_stores", *phases)
    events = [torch.cuda.Event(enable_timing=True, external=graph) for _ in range(len(phases) + 1)]
    # Wrap the actual stage entries on a non-owning view of the active workspace.
    # This keeps the public launch path, mailbox and publication protocol identical.
    plan = copy(fused)

    def project(*inputs):
        events[0].record(stream)
        fused._project(*inputs)
        events[1].record(stream)

    def reduce_tiles(*inputs):
        events[2].record(stream)
        if ready_probe is not None:
            # The diagnostic adds a launch. The actual reducer still executes its own acquire.
            ready_probe(fused._epochs, fused._counts)
            events[3].record(stream)
        fused._reduce(*inputs)
        events[-1].record(stream)

    plan._project, plan._reduce = project, reduce_tiles

    def submit():
        plan(x, out)

    run = capture(submit, stream) if graph else submit
    out.fill_(float("nan"))
    run()
    check_output("stage trace", out, expected, fused=True)
    # Keep the reference paths and their rotation identical to the uninstrumented run.
    event_trace = {"tilescale": (phases, events)}
    return measure({**paths, "tilescale": run}, args.warmup, args.samples, x.device, stage_events=event_trace)["tilescale"]


def trace_publication(fused, x, out, expected, replays, args):
    counter = fused._publish is not None
    results = {"production": profile_publication(replays, args, x.device, counter=counter)}
    if counter:
        # Fork after this generation's GEMM has set epochs[1]. The observer
        # polls the existing mailbox counter while publication and reduction
        # proceed on the production stream. Join before the next epoch.
        plan = copy(fused)
        main = fused._stream
        observer = torch.cuda.Stream(device=x.device)
        probe = _compile_ready_probe()

        def publish(peers, epochs):
            observer.wait_stream(main)
            fused._publish(peers, epochs)
            with torch.cuda.stream(observer), tvm_ffi.use_raw_stream(fused._work_device, observer.cuda_stream):
                probe(epochs, fused._counts)

        plan._publish = publish

        def run():
            plan(x, out)
            main.wait_stream(observer)

        observed = capture(run, main)
        out.fill_(float("nan"))
        observed()
        check_output("publication observer", out, expected, fused=True)
        results["with_observer"] = profile_publication({**replays, "tilescale": observed}, args, x.device, counter=True, observer=True)
    return results


def benchmark(tokens, args, session):
    device, rank, world = session.device, session.rank, session.world
    rows, hidden, width = tokens // world, 1536, 4096
    rng = torch.Generator(device=device).manual_seed(410 + rank)
    weight = (torch.randn((width, hidden), device=device, generator=rng) / math.sqrt(hidden)).bfloat16()
    x = torch.randn((tokens, hidden), device=device, generator=rng).bfloat16()
    source = x.view(world, rows, hidden)
    out = x.new_empty((rows, width))
    baseline = AcBlasReduceScatter(source, weight, 1)
    controls = {"acblas-pccl-serial": baseline}
    for chunks in args.chunks:
        controls[f"acblas-pccl-pipeline-x{chunks}"] = AcBlasReduceScatter(source, weight, chunks, overlap=True)

    with GemmReduceScatter(session, rows, weight, store_bytes=args.store_bytes) as fused:
        paths = {name: (lambda plan=plan: plan(out)) for name, plan in controls.items()}
        paths["tilescale"] = lambda: fused(x, out)

        def check_paths(calls, stats):
            exact, magnitude = stats
            for name, run in calls.items():
                out.fill_(float("nan"))
                run()
                if name == "tilescale":
                    check_output(name, out, exact.bfloat16(), fused=True)
                else:
                    check_pccl(name, out, exact, magnitude)

        first = reduction_reference(x, weight, rank)
        check_paths(paths, first)

        # Queue five distinct generations on all ranks, delaying one producer.
        # Each output must survive two reuses of its symmetric mailbox slot.
        inputs = [(x * scale + shift).bfloat16() for scale, shift in ((1, 0), (-1, 0), (0.5, 0.25), (0, 1), (1, -0.25))]
        outputs = [torch.full_like(out, float("nan")) for _ in inputs]
        last = reduction_reference(inputs[-1], weight, rank)
        expected = [first[0].bfloat16()]
        expected.extend(reduction_reference(shard, weight, rank)[0].bfloat16() for shard in inputs[1:-1])
        expected.append(last[0].bfloat16())
        dist.barrier()
        for i, (shard, result) in enumerate(zip(inputs, outputs, strict=True)):
            if i == 1 and rank == 7:
                time.sleep(0.005)
            fused(shard, result)
        for result, ref in zip(outputs, expected, strict=True):
            check_output("queued TileScale", result, ref, fused=True)

        paths_summary = measure(paths, args.warmup, args.samples, device, trace_rank_entry=args.trace_rank_entry)

        graph_summary = {}
        if args.graph:
            stream = torch.cuda.current_stream(device)
            replays = {name: capture(run, stream) for name, run in paths.items()}
            # Capture binds x and out by address. Exercise changing values and
            # alternating mailbox slots before comparing replay latencies.
            x.copy_(inputs[-1])
            check_paths(replays, last)
            for i, (shard, result) in enumerate(zip(inputs, outputs, strict=True)):
                x.copy_(shard)
                if i == 1 and rank == 7:
                    time.sleep(0.005)
                replays["tilescale"]()
                result.copy_(out)
            for result, ref in zip(outputs, expected, strict=True):
                check_output("replayed TileScale", result, ref, fused=True)
            x.copy_(inputs[0])
            graph_summary = measure(replays, args.warmup, args.samples, device, trace_rank_entry=args.trace_rank_entry)
        stage_trace = {}
        if args.trace_stages:
            modes = {"eager": paths}
            if args.graph:
                modes["graph"] = replays
            ready_probe = _compile_ready_probe() if fused._publish is not None else None
            for mode, mode_paths in modes.items():
                stage_trace[mode] = trace_fused_stages(fused, x, out, expected[0], mode_paths, args, graph=mode == "graph")
                if ready_probe is not None:
                    stage_trace[mode + "_with_ready_probe"] = trace_fused_stages(
                        fused, x, out, expected[0], mode_paths, args, graph=mode == "graph", ready_probe=ready_probe
                    )
        publication = {}
        if args.trace_publication:
            publication = trace_publication(fused, x, out, expected[0], replays, args)
        if args.graph:
            del replays
        del inputs, outputs, expected

        local_gemm = _entry(
            _compile_projection(rows, width, hidden, fused.bm, fused.bn, fused.bk, scatter=False, store_bytes=args.store_bytes)
        )

        def tilescale_gemm():
            with tvm_ffi.use_raw_stream(fused._work_device, fused._stream.cuda_stream):
                local_gemm(x, fused._weight, fused._peers, rank, fused._epochs)

        partial = baseline._partial[0]
        baseline._project(source, partial, 0)
        stage_paths = {
            "acblas-gemm": lambda: baseline._project(source, partial, 0),
            "pccl-reduce-scatter": lambda: baseline._reduce(partial, out),
            "tilescale-local-gemm": tilescale_gemm,
        }
        stages = measure(stage_paths, args.warmup, args.samples, device)
        graph_stages = {}
        if args.graph:
            graph_stages = measure({name: capture(run, stream) for name, run in stage_paths.items()}, args.warmup, args.samples, device)

        # Isolate peer stores and the local sum. All producers finish writing
        # the same slot before any rank starts this standalone reducer.
        def peer_gemm():
            with tvm_ffi.use_raw_stream(fused._work_device, fused._stream.cuda_stream):
                fused._project(x, fused._weight, fused._peers, rank, fused._epochs)

        ready_sum = _entry(_compile_reduction(rows, width, fused.bm, fused.bn, wait=False))

        def local_sum():
            with tvm_ffi.use_raw_stream(fused._work_device, fused._stream.cuda_stream):
                ready_sum(fused._mailbox, out, fused._epochs, fused._counts)

        for name, run in (("tilescale-gemm-with-peer-stores", peer_gemm), ("tilescale-local-sum", local_sum)):
            session.barrier()
            stages.update(measure({name: run}, args.warmup, args.samples, device))
            if args.graph:
                graph_stages.update(measure({name: capture(run, stream)}, args.warmup, args.samples, device))

    return {
        "tokens": tokens,
        "tokens_per_rank": rows,
        "paths": paths_summary,
        "graph_paths": graph_summary,
        "standalone": stages,
        "graph_standalone": graph_stages,
        **({"stage_trace": stage_trace} if args.trace_stages else {}),
        **({"publication_trace": publication} if args.trace_publication else {}),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 1024, 4096], help="Global token counts")
    parser.add_argument("--store-bytes", type=int, choices=(4, 8, 16), default=4, help="Bytes per lane in the TileScale peer store")
    parser.add_argument("--chunks", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--graph", action="store_true", help="Also validate and time graph replay for every path")
    parser.add_argument("--trace-rank-entry", action="store_true", help="Split end-to-end samples at the last host entry and submit return")
    parser.add_argument(
        "--trace-stages", action="store_true", help="Run an additional interleaved round with device events on the TileScale stages"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--trace-publication", action="store_true", help="Profile graph kernel start/end and counter observation on each PPU"
    )
    args = parser.parse_args()
    if args.trace_publication and not args.graph:
        parser.error("--trace-publication requires --graph")
    if min(args.warmup, args.samples) < 1 or any(m < 512 or m % 512 for m in args.tokens):
        parser.error("Use positive timing counts and global token counts divisible by 512")
    if any(c < 2 or any((m // 8) % c for m in args.tokens) for c in args.chunks):
        parser.error("Each chunk count must be >= 2 and divide each local token count")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 8 or int(os.environ.get("WORLD_SIZE", 0)) != 8:
        parser.error("Use torchrun --standalone --nproc-per-node=8 on one PPU 1.5 host")
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=3), device_id=device)
    try:
        report = {
            "device": torch.cuda.get_device_name(device),
            "tp": 8,
            "K_per_rank": 1536,
            "N": 4096,
            "dtype": "bfloat16",
            "store_bytes": args.store_bytes,
            "warmup": args.warmup,
            "samples": args.samples,
            "trace_rank_entry": args.trace_rank_entry,
            "trace_stages": args.trace_stages,
            "trace_publication": args.trace_publication,
            "chunks": args.chunks,
            "results": [],
        }
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream), SailShmem(device) as session:
            for tokens in args.tokens:
                row = benchmark(tokens, args, session)
                report["results"].append(row)
                if session.rank == 0:
                    print(json.dumps(row), flush=True)
        if dist.get_rank() == 0 and args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
