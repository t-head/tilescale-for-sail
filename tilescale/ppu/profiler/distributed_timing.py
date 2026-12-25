"""Summarize aligned latency samples from the slowest rank of each iteration."""

import math
import statistics
import time

import torch
import torch.distributed as dist


def latency_summary(samples, device, group=None):
    elapsed = torch.tensor(samples, device=device, dtype=torch.float64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group)
    ordered = sorted(elapsed.tolist())
    return {
        "p50_us": round(statistics.median(ordered), 2),
        "p95_us": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 2),
    }


def _summarize_rank_entries(ranks, stage_names=()):
    # perf_counter_ns shares a monotonic clock across processes on one host.
    samples = []
    for index, iteration in enumerate(zip(*ranks, strict=True)):
        slowest = max(range(len(iteration)), key=lambda rank: iteration[rank][2] - iteration[rank][0])
        last = max(range(len(iteration)), key=lambda rank: iteration[rank][0])
        start, _, end, *stages = iteration[slowest]
        entry = min(end, iteration[last][0])
        submitted = min(end, max(row[1] for row in iteration))
        duration = end - start
        if stage_names:
            stages.append(duration - sum(stages))
        samples.append((duration, index, slowest, last, entry - start, end - entry, submitted - entry, end - submitted, *stages))
    samples.sort(key=lambda row: row[0])
    n = len(samples)
    p95 = samples[math.ceil(0.95 * n) - 1]
    median_lo, median_hi = samples[(n - 1) // 2], samples[n // 2]
    result = {
        "p50_us": round((median_lo[0] + median_hi[0]) / 2000, 2),
        "p95_us": round(p95[0] / 1000, 2),
        "p95_iteration": p95[1],
        "p95_slowest_rank": p95[2],
        "p95_last_entry_rank": p95[3],
    }
    fields = ("before_last_entry", "after_last_entry", "last_entry_to_last_submit_return", "after_last_submit_return")
    if stage_names:
        fields += (*stage_names, "outside_stage_events")
    # For an even number of samples, use the same two middle observations as latency_summary.
    for column, field in enumerate(fields, start=4):
        result[f"p50_{field}_us"] = round((median_lo[column] + median_hi[column]) / 2000, 2)
        result[f"p95_{field}_us"] = round(p95[column] / 1000, 2)
    if stage_names:
        # Device clocks are local to each rank. Only host timestamps have a common origin.
        selected = [rank_samples[p95[1]] for rank_samples in ranks]
        origin = min(row[0] for row in selected)
        result["p95_ranks"] = [
            {
                "rank": rank,
                "entry_offset_us": round((start - origin) / 1000, 2),
                "submit_return_offset_us": round((submitted - origin) / 1000, 2),
                "end_offset_us": round((end - origin) / 1000, 2),
                **{name + "_us": round(ns / 1000, 2) for name, ns in zip(stage_names, stages, strict=True)},
            }
            for rank, (start, submitted, end, *stages) in enumerate(selected)
        ]
    return result


def _rank_entry_summary(intervals, device, stage_names=(), group=None):
    """Align single-host per-rank [entry, submit return, end, *stage durations] in ns."""
    local = torch.tensor(intervals, dtype=torch.int64, device=device)
    world = dist.get_world_size(group)
    gathered = local.new_empty((world * local.shape[0], local.shape[1]))
    dist.all_gather_into_tensor(gathered, local, group=group)
    ranks = gathered.view(world, *local.shape).tolist()
    return _summarize_rank_entries(ranks, stage_names)


def measure(paths, warmup, samples, device, *, trace_rank_entry=False, stage_events=None, return_intervals=False, group=None):
    """Time interleaved paths. Profilers may request unsummarized rank-local intervals."""
    if samples <= 0 or warmup < 0 or not paths:
        raise ValueError("Need paths, nonnegative warmup and positive sample count")
    stream = torch.cuda.current_stream(device) if torch.device(device).type == "cuda" else None
    synchronize = stream.synchronize if stream is not None else lambda: None
    for run in paths.values():
        for _ in range(warmup):
            run()
        synchronize()
    names = list(paths)
    times = {name: [] for name in names}
    intervals = {name: [] for name in names} if trace_rank_entry or stage_events or return_intervals else None
    for index in range(samples):
        start_name = index % len(names)
        order = names[start_name:] + names[:start_name]
        # Finish one rotation before reversing so each path occupies every position.
        for name in order if (index // len(names)) % 2 == 0 else reversed(order):
            dist.barrier(group=group)
            synchronize()
            start = time.perf_counter_ns()
            paths[name]()
            if intervals is not None:
                submitted = time.perf_counter_ns()
            synchronize()
            end = time.perf_counter_ns()
            if intervals is None:
                times[name].append((end - start) / 1000)
            else:
                device_ns = ()
                if stage_events and name in stage_events:
                    _, events = stage_events[name]
                    # Read this replay's events outside the timed interval, before they are reused.
                    device_ns = tuple(round(a.elapsed_time(b) * 1e6) for a, b in zip(events[:-1], events[1:], strict=True))
                intervals[name].append((start, submitted, end, *device_ns))
    if return_intervals:
        return intervals
    if intervals is not None:
        return {
            name: _rank_entry_summary(
                intervals[name], device, stage_events[name][0] if stage_events and name in stage_events else (), group
            )
            for name in names
        }
    return {name: latency_summary(values, device, group) for name, values in times.items()}


def capture(run, stream):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    return graph.replay
