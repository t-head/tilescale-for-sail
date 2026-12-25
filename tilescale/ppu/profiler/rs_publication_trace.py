"""Correlate native TP8 graph kernel activities with host elapsed samples."""

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from .distributed_timing import measure


def _kernel_samples(events, host, warmup, *, counter, observer):
    launches = {e["args"]["correlation"]: e["ts"] for e in events if e.get("cat") == "cuda_runtime" and e["name"] == "cudaGraphLaunch"}
    groups = defaultdict(dict)
    labels = {
        "project_kernel": "gemm",
        "publish_kernel": "publish",
        "reduce_tiles_kernel": "reduce",
        "wait_until_published_kernel": "observer",
    }
    for e in events:
        if e.get("cat") != "kernel" or e["name"] not in labels:
            continue
        key = e["args"]["correlation"]
        if key not in launches:
            continue
        name = labels[e["name"]]
        if name in groups[key]:
            raise ValueError(f"Duplicate {name} kernel for graph launch {key}")
        start = round(e["ts"] * 1000)
        groups[key][name] = (start, start + round(e["dur"] * 1000))
    runs = [group for _, group in sorted(groups.items(), key=lambda pair: launches[pair[0]]) if "gemm" in group]
    if len(runs) != warmup + len(host):
        raise ValueError(f"Expected {warmup} warmup + {len(host)} measured TileScale launches, found {len(runs)}")
    required = {"gemm", "reduce"} | ({"publish"} if counter else set()) | ({"observer"} if observer else set())
    rows = []
    for (entry, submitted, end), kernels in zip(host, runs[warmup:], strict=True):
        if kernels.keys() != required:
            raise ValueError(f"Expected {required} in one graph, found {kernels.keys()}")
        stages = ["gemm", "publish", "reduce"] if counter else ["gemm", "reduce"]
        if any(kernels[a][1] > kernels[b][0] for a, b in zip(stages[:-1], stages[1:], strict=True)):
            raise ValueError("Overlapping kernel activities on the production stream")
        if observer and kernels["observer"][0] < kernels["gemm"][1]:
            raise ValueError("Observer activity precedes its GEMM fork")
        rows.append(dict(entry=entry, submitted=submitted, end=end, **kernels))
    return rows


def _clock_bounds(ranks, observer):
    # A rank-local activity clock plus an unknown offset is on the host's monotonic timeline.
    # Bound each offset by host entry before GEMM and sync return after all observed kernels.
    lo = [max(s["entry"] - s["gemm"][0] for s in rows) for rows in ranks]
    hi = [min(s["end"] - max(s["reduce"][1], s.get("observer", s["reduce"])[1]) for s in rows) for rows in ranks]
    if any(a > b for a, b in zip(lo, hi, strict=True)):
        raise ValueError("Host and device timing bounds disagree within the capture")
    # upper[i][j] bounds offset_i - offset_j. Each observer needs every sender's atomic.
    n = len(ranks)
    upper = [[0 if i == j else hi[i] - lo[j] for j in range(n)] for i in range(n)]
    if observer:
        for i, source in enumerate(ranks):
            for j, dest in enumerate(ranks):
                causal = min(r["observer"][1] - s["publish"][0] for s, r in zip(source, dest, strict=True))
                upper[i][j] = min(upper[i][j], causal)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    upper[i][j] = min(upper[i][j], upper[i][k] + upper[k][j])
        if any(upper[i][i] < 0 for i in range(n)):
            raise ValueError("Device clock alignment violates publication order")
    return upper, lo, hi


def _us(ns):
    return round(ns / 1000, 2)


def _interval(lo, hi):
    # Round bounds outwards to 0.01 us.
    return [lo // 10 / 100, -(-hi // 10) / 100]


def _snapshot(rows, clocks):
    upper, lo, hi = clocks
    n = len(rows)

    # Bound a receiver timestamp minus the latest marker across all senders.
    def since_latest(receiver, t, boundary):
        delta = [t - s["publish"][boundary] for s in rows]
        return min(delta[j] - upper[j][receiver] for j in range(n)), min(delta[j] + upper[receiver][j] for j in range(n))

    per_rank = []
    for i, r in enumerate(rows):
        gemm, reduce = r["gemm"], r["reduce"]
        device_end = max(reduce[1], r.get("observer", reduce)[1])
        before = gemm[0] - r["entry"]
        after = r["end"] - device_end
        stats = {
            "rank": i,
            "host_us": _us(r["end"] - r["entry"]),
            "submit_us": _us(r["submitted"] - r["entry"]),
            "host_entry_to_gemm_start_us": _interval(before + lo[i], before + hi[i]),
            "device_end_to_host_return_us": _interval(after - hi[i], after - lo[i]),
            "outside_device_span_us": _us(r["end"] - r["entry"] - (device_end - gemm[0])),
            "gemm_us": _us(gemm[1] - gemm[0]),
            "reduce_us": _us(reduce[1] - reduce[0]),
        }
        if "publish" in r:
            pub = r["publish"]
            stats.update(gemm_end_to_publish_start_us=_us(pub[0] - gemm[1]), publish_kernel_us=_us(pub[1] - pub[0]))
        else:
            stats["gemm_end_to_reduce_start_us"] = _us(reduce[0] - gemm[1])
        if "observer" in r:
            start, end = r["observer"]

            stats["observer_us"] = _us(end - start)
            stats["observer_active_before_last_publish"] = since_latest(i, start, 0)[1] < 0
            stats["last_publish_start_to_observed_us"] = _interval(*(max(0, x) for x in since_latest(i, end, 0)))
            stats["last_publish_end_to_observed_us"] = _interval(*since_latest(i, end, 1))
        per_rank.append(stats)
    return per_rank


def _summarize(ranks, observer):
    clocks = _clock_bounds(ranks, observer)
    upper, lo, hi = clocks
    aligned = list(zip(*ranks, strict=True))
    latencies = [max(r["end"] - r["entry"] for r in rows) for rows in aligned]
    order = sorted(range(len(aligned)), key=latencies.__getitem__)
    p95_index = math.ceil(len(order) * 0.95) - 1

    def describe(i):
        rows = _snapshot(aligned[i], clocks)
        slowest = max(range(len(rows)), key=lambda j: aligned[i][j]["end"] - aligned[i][j]["entry"])
        host_entries = [s["entry"] for s in aligned[i]]
        last_submit = max(s["submitted"] for s in aligned[i])
        starts = [s["gemm"][0] - last_submit for s in aligned[i]]
        sample = {
            "iteration": i,
            "host_us": _us(latencies[i]),
            "slowest_rank": slowest,
            "slowest_host_entry_to_gemm_start_us": rows[slowest]["host_entry_to_gemm_start_us"],
            "slowest_device_end_to_host_return_us": rows[slowest]["device_end_to_host_return_us"],
            "host_entry_spread_us": _us(max(host_entries) - min(host_entries)),
            "last_submit_return_to_last_gemm_start_us": _interval(
                max(t + offset for t, offset in zip(starts, lo, strict=True)), max(t + offset for t, offset in zip(starts, hi, strict=True))
            ),
            "max_gemm_us": max(r["gemm_us"] for r in rows),
            "max_outside_device_span_us": max(r["outside_device_span_us"] for r in rows),
        }
        for endpoint, name in enumerate(("gemm_start_spread_us", "gemm_end_spread_us")):
            times = [s["gemm"][endpoint] for s in aligned[i]]
            bounds = [(a - b - upper[k][j], a - b + upper[j][k]) for j, a in enumerate(times) for k, b in enumerate(times)]
            sample[name] = _interval(*(max(values) for values in zip(*bounds, strict=True)))
        for key in ("gemm_end_to_publish_start_us", "publish_kernel_us", "gemm_end_to_reduce_start_us"):
            if key in rows[0]:
                sample["max_" + key] = max(r[key] for r in rows)
        if observer:
            early = [r for r in rows if r["observer_active_before_last_publish"]]
            sample["early_observers"] = len(early)
            if early:
                sample["early_max_last_publish_start_to_observed_upper_us"] = max(r["last_publish_start_to_observed_us"][1] for r in early)
                sample["early_max_last_publish_end_to_observed_upper_us"] = max(r["last_publish_end_to_observed_us"][1] for r in early)
        return sample

    p95 = order[p95_index]
    return {
        "p50_us": _us(median(latencies)),
        "p95_us": _us(latencies[p95]),
        "p95_iteration": p95,
        "p95_slowest_rank": max(range(len(ranks)), key=lambda i: aligned[p95][i]["end"] - aligned[p95][i]["entry"]),
        "max_pairwise_clock_interval_width_us": _us(max(upper[i][j] + upper[j][i] for i in range(len(ranks)) for j in range(len(ranks)))),
        "p95_ranks": _snapshot(aligned[p95], clocks),
        "lower_median_sample": describe(order[(len(order) - 1) // 2]),
        "slowest_five_percent_including_p95": [describe(i) for i in order[p95_index:]],
    }


def profile_publication(paths, args, device, *, counter, observer=False):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        host = measure(paths, args.warmup, args.samples, device, return_intervals=True)
    try:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "activities.json"
            prof.export_chrome_trace(str(path))
            events = json.loads(path.read_bytes())["traceEvents"]
        local = _kernel_samples(events, host["tilescale"], args.warmup, counter=counter, observer=observer)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        local = f"Rank {dist.get_rank()}: {exc}"
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    for item in gathered:
        if isinstance(item, str):
            return {"error": item}
    try:
        return _summarize(gathered, observer)
    except ValueError as exc:
        return {"error": str(exc)}
