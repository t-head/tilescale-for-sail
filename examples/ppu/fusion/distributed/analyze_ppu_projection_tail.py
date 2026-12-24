"""Align each timed TP8 packed projection with Asight marker and kernel completions."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import json
import math
from pathlib import Path
import sqlite3
import statistics


def _activities(db, query):
    ranks = defaultdict(list)
    for rank, issued, start, end, label in db.execute(query):
        ranks[rank].append((issued, start, end, label))
    return {rank: ([row[0] for row in rows], rows) for rank, rows in ranks.items()}


def _window(activities, rank, start, end):
    issued, rows = activities[rank]
    return rows[bisect_left(issued, start) : bisect_left(issued, end)]


def _clock_segments(bounds, first, stop):
    # Some captures drift by several microseconds. Subdivide only when no
    # constant offset satisfies the host launch and completion bounds.
    limits = []
    for device_bounds in zip(*bounds[first:stop]):
        lower, upper = zip(*device_bounds)
        limits.append((max(lower), min(upper)))
    if all(lo <= hi for lo, hi in limits):
        return [(first, stop, limits)]
    if stop == first + 1:
        raise ValueError(f"No causal CPU/device clock alignment for sample {first}")
    mid = (first + stop) // 2
    return _clock_segments(bounds, first, mid) + _clock_segments(bounds, mid, stop)


def _phases(sample, rank, starts, elapsed, compute, incoming):
    begin = starts[rank][sample]
    wall = elapsed[rank][sample]
    norm, gemm = compute[rank]
    ready, sender, issued = max([*incoming[rank], (norm[2], rank, norm[0])])
    finish = gemm[2]
    if not begin <= norm[1] <= norm[2] <= gemm[1] <= finish <= begin + round(wall * 1000) or ready > finish:
        raise ValueError(f"Inconsistent CPU/device clocks or incomplete trace at sample {sample}, rank {rank}")
    sender_begin = starts[sender][sample]
    sender_norm, sender_gemm = compute[sender]
    return {
        "rank": rank,
        "last_sender": sender,
        "wall_us": wall,
        "start_to_ready_us": (ready - begin) / 1000,
        "output_from_start_us": (finish - begin) / 1000,
        "ready_to_output_us": (finish - ready) / 1000,
        "output_to_host_end_us": wall - (finish - begin) / 1000,
        "last_issue_from_start_us": (issued - begin) / 1000,
        "last_issue_to_ready_us": (ready - issued) / 1000,
        "gemm_start_from_start_us": (gemm[1] - begin) / 1000,
        "sender_start_skew_us": (sender_begin - begin) / 1000,
        "sender_start_to_norm_issue_us": (sender_norm[0] - sender_begin) / 1000,
        "sender_norm_to_gemm_issue_us": (sender_gemm[0] - sender_norm[0]) / 1000,
        "sender_gemm_to_marker_issue_us": (issued - sender_gemm[0]) / 1000 if sender != rank else None,
    }


def analyze(db, report):
    world = report["tp"]
    if len(report["results"]) != 1:
        raise ValueError("Trace exactly one token count at a time")
    path = report["results"][0]["paths"]["sailshmem-dma-packed-ready-gemm"]
    starts = path["rank_starts_ns"]
    elapsed = path["rank_samples_us"]
    # Match host API calls to the measured CLOCK_MONOTONIC_RAW window on each rank.
    # Correlation IDs are process-local.
    join = """
        JOIN HGPTI_ACTIVITY_KIND_RUNTIME r
        ON r.correlationId = a.correlationId AND ((r.globalTid >> 24) << 24) = a.globalPid
    """
    kernels = _activities(
        db,
        f"""SELECT a.deviceId, r.start, a.start, a.end, s.value
        FROM HGPTI_ACTIVITY_KIND_KERNEL a {join} JOIN StringIds s ON a.shortName = s.id
        WHERE s.value IN ('q_norm_kernel', 'dense_ready_gemm_kernel') ORDER BY r.start""",
    )
    markers = _activities(
        db,
        f"""SELECT a.deviceId, r.start, a.start, a.end, a.dstDeviceId
        FROM HGPTI_ACTIVITY_KIND_MEMCPY a {join}
        WHERE a.copyKind = 10 AND a.bytes = 8 ORDER BY r.start""",
    )
    launches = []
    clock_bounds = []
    for sample in range(report["samples"]):
        launch = []
        bounds = []
        for sender in range(world):
            begin = starts[sender][sample]
            end = begin + round(elapsed[sender][sample] * 1000)
            sends = _window(markers, sender, begin, end)
            ops = _window(kernels, sender, begin, end)
            if len(sends) != world - 1 or [op[3] for op in ops] != ["q_norm_kernel", "dense_ready_gemm_kernel"]:
                raise ValueError(
                    f"Sample {sample}, rank {sender}: expected one norm, one GEMM and {world - 1} publications; saw {ops}, {sends}"
                )
            # Bound a constant per-device clock offset: no activity starts before
            # its host API call, and the GEMM ends before stream sync returns.
            bounds.append((max(issued - start for issued, start, _, _ in ops + sends), end - ops[-1][2]))
            launch.append((ops, sends))
        launches.append(launch)
        clock_bounds.append(bounds)
    segments = _clock_segments(clock_bounds, 0, len(launches))
    offsets = []
    for first, stop, limits in segments:
        offsets.extend([[(lo + hi) // 2 for lo, hi in limits]] * (stop - first))

    samples = []
    for sample, launch in enumerate(launches):
        incoming = [[] for _ in range(world)]
        compute = []
        for sender, (ops, sends) in enumerate(launch):
            delta = offsets[sample][sender]
            compute.append([(issued, start + delta, end + delta, name) for issued, start, end, name in ops])
            for offset, (issued, _, ready, dst_device) in enumerate(sends, 1):
                # The HGGC runtime can omit dstDeviceId for mapped peer pointers.
                # Dense projection submits one payload/marker pair per cyclic peer.
                dest = (sender + offset) % world
                if dst_device is not None and dst_device != dest:
                    raise ValueError(f"Trace destination {dst_device} disagrees with sender {sender}, offset {offset}")
                incoming[dest].append((ready + delta, sender, issued))

        per_rank = [_phases(sample, rank, starts, elapsed, compute, incoming) for rank in range(world)]
        slowest = max(range(world), key=lambda rank: elapsed[rank][sample])
        last_output = max(range(world), key=lambda rank: compute[rank][1][2])
        samples.append({"sample": sample, "slowest_wall": per_rank[slowest], "last_output": per_rank[last_output]})
    ordered = sorted(samples, key=lambda row: row["slowest_wall"]["wall_us"])
    cut = math.ceil(len(ordered) * 0.95) - 1

    def summary(rows):
        def median(key):
            values = [r["slowest_wall"][key] for r in rows if r["slowest_wall"][key] is not None]
            return round(statistics.median(values), 2) if values else None

        return {
            "count": len(rows),
            "slowest_wall_rank_equals_last_output_rank": sum(row["slowest_wall"]["rank"] == row["last_output"]["rank"] for row in rows),
            **{key: median(key) for key in rows[0]["slowest_wall"] if key.endswith("_us")},
        }

    return {
        "clock_segments": [
            {"first_sample": first, "stop_sample": stop, "device_offset_bounds_ns": bounds} for first, stop, bounds in segments
        ],
        "typical_middle_20_percent": summary(ordered[len(ordered) * 2 // 5 : max(1, math.ceil(len(ordered) * 3 / 5))]),
        "at_or_above_p95": summary(ordered[cut:]),
        "p95_sample": ordered[cut],
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="SQLite export from asys profile --trace=hggc")
    parser.add_argument("benchmark", type=Path, help="Projection benchmark JSON recorded with --trace-samples")
    parser.add_argument("--output", type=Path, help="Write all aligned samples as JSON")
    args = parser.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        result = analyze(db, json.loads(args.benchmark.read_text()))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
