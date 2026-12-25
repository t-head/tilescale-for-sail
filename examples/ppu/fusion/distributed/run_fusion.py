"""torchrun driver with independent reference checks, graph replay and JSON comparisons."""

import argparse
from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from tilescale.ppu.profiler.distributed_timing import measure
from tilescale.ppu.profiler.regression import compare, fingerprints, summarize
from tilescale.ppu.runtime.group import collectively
from tilescale.ppu.testing.cases import cases


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Use Gloo for local functional checks")
    parser.add_argument("--case", action="append", help="Run only named cases, repeatable")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--chunks", type=int, default=2)
    parser.add_argument("--stress", action="store_true", help="Empty rank 0 and route everything to expert 0")
    parser.add_argument("--delay-ms", type=float, default=0, help="Delay rank 0 before each invocation")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--graph", action="store_true", help="Also check and measure graph replay")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=0, help="Zero runs correctness only")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--artifact", type=Path, action="append", default=[])
    parser.add_argument("--p50-limit", type=float, default=0.03)
    parser.add_argument("--p95-limit", type=float, default=0.10)
    args = parser.parse_args()
    if (
        args.graph
        and args.cpu
        or args.baseline
        and not args.samples
        or min(args.rounds, args.chunks) < 1
        or min(args.samples, args.warmup, args.delay_ms) < 0
    ):
        parser.error("Invalid graph, sampling or delay configuration")
    return args


def graph_path(run):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = run()

    def replay():
        graph.replay()
        return result

    return replay


def delayed(run, delay):
    def call():
        if dist.get_rank() == 0:
            time.sleep(delay / 1000)
        return run()

    return call


def benchmark(args, device):
    rank = dist.get_rank()
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    config = {k: vars(args)[k] for k in ("tokens", "width", "chunks", "stress", "delay_ms", "bf16", "warmup", "samples", "rounds", "graph")}
    config.update(world=dist.get_world_size(), device=torch.cuda.get_device_name(device) if not args.cpu else "cpu")
    report = {"configuration": config, "cases": {}, "artifacts": fingerprints(args.artifact)}
    selected = set()
    for name, run, ref in cases(
        device, tokens=args.tokens, width=args.width, chunks=args.chunks, skew=args.stress, empty=args.stress, dtype=dtype
    ):
        if args.case and name not in args.case:
            continue
        selected.add(name)
        paths = {"eager": run}
        if args.graph:
            paths["graph"] = graph_path(run)
        for mode, path in paths.items():
            actual = path()
            tolerance = 0.02 if args.bf16 else 2e-4
            collectively(None, partial(torch.testing.assert_close, actual, ref, rtol=tolerance, atol=tolerance), f"{name}/{mode}")
            report["cases"][f"{name}/{mode}"] = {"correct": True}
        if args.samples:
            if args.delay_ms:
                paths = {key: delayed(path, args.delay_ms) for key, path in paths.items()}
            rounds = [measure(paths, args.warmup, args.samples, device) for _ in range(args.rounds)]
            for mode in paths:
                measurements = [row[mode] for row in rounds]
                report["cases"][f"{name}/{mode}"].update(summarize(measurements), rounds=measurements)
        if rank == 0:
            print(f"PASS {name}", flush=True)
    if args.case and set(args.case) - selected:
        raise ValueError(f"Unknown cases: {set(args.case) - selected}")
    if rank == 0:
        if args.baseline:
            old = json.loads(args.baseline.read_text())
            report["changed_artifacts"] = [
                key
                for key in old["artifacts"].keys() | report["artifacts"].keys()
                if old["artifacts"].get(key) != report["artifacts"].get(key)
            ]
            report["regressions"] = compare(old, report, p50_limit=args.p50_limit, p95_limit=args.p95_limit)
        payload = json.dumps(report, indent=2)
        if args.output:
            args.output.write_text(payload + "\n")
        else:
            print(payload)
        if report.get("regressions"):
            raise RuntimeError(report["regressions"])


if __name__ == "__main__":
    args = arguments()
    if args.cpu:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if args.cpu else "nccl", timeout=timedelta(seconds=180))
    try:
        with torch.inference_mode():
            benchmark(args, device)
    finally:
        dist.destroy_process_group()
