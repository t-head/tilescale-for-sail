"""Reproducible distributed reports and median-of-rounds regression checks."""

import hashlib
from pathlib import Path
from statistics import median


def fingerprints(files):
    result = {}
    for file in files:
        path = Path(file)
        if path.name in result:
            raise ValueError(f"Duplicate artifact name: {path.name}")
        result[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def overlap(compute_us, communication_us, elapsed_us):
    """Estimate hidden time using isolated phases. Report excess time separately."""
    if min(compute_us, communication_us, elapsed_us) <= 0:
        raise ValueError("Timings must be positive")
    hidden = compute_us + communication_us - elapsed_us
    return {
        "compute_us": compute_us,
        "communication_us": communication_us,
        "exposed_us": max(0.0, elapsed_us - compute_us),
        "overlap": min(1.0, max(0.0, hidden / min(compute_us, communication_us))),
    }


def summarize(rounds):
    if not rounds:
        raise ValueError("No samples")
    return {key: median(row[key] for row in rounds) for key in ("p50_us", "p95_us")}


def compare(old, new, *, p50_limit=0.03, p95_limit=0.1):
    if old["configuration"] != new["configuration"] or old["cases"].keys() != new["cases"].keys():
        raise ValueError("Benchmark cases or configuration differ")
    failures = []
    for name, baseline in old["cases"].items():
        for metric, limit in (("p50_us", p50_limit), ("p95_us", p95_limit)):
            actual = new["cases"][name][metric]
            if actual > baseline[metric] * (1 + limit):
                failures.append(f"{name} {metric}: {baseline[metric]} -> {actual}")
    return failures
