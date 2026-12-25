"""Group-wide admission of measured communication paths, outside graph capture."""

from dataclasses import dataclass
import math
from statistics import median

from ...runtime.group import agree, collectively, gather
from ...profiler.distributed_timing import measure


@dataclass(frozen=True)
class Link:
    """Per-path startup in microseconds and sustained GB/s for this topology."""

    startup_us: float
    gbps: float

    def __post_init__(self):
        if not (0 <= self.startup_us < math.inf and 0 < self.gbps < math.inf):
            raise ValueError("Invalid link parameters")

    @classmethod
    def fit(cls, small_bytes, small_us, large_bytes, large_us):
        if not 0 < small_bytes < large_bytes or not 0 < small_us < large_us:
            raise ValueError("Need two increasing payloads and times")
        slope = (large_us - small_us) / (large_bytes - small_bytes)
        return cls(max(0, small_us - slope * small_bytes), 1 / (1000 * slope))

    def estimate(self, size, world, path):
        if size < 1 or world < 1:
            raise ValueError("Invalid payload or group")
        steps, volume = {
            "one_shot": (1, world - 1),
            "two_shot": (2, 2 * (world - 1) / world),
            "rs_ag": (2, 2 * (world - 1) / world),
            "dma": (world - 1, world - 1),
            "sailshmem": (world - 1, world - 1),
            "hierarchical": (3, 2 * (world - 1) / world),
            "peer": (1, world - 1),
            "pccl": (1, 2 * (world - 1) / world),
        }[path]
        return steps * self.startup_us + volume * size / (1000 * self.gbps)


def winner(report, baseline="pccl", min_gain=0.01):
    """Never trade a tail regression for a faster median."""
    if not 0 <= min_gain < 1:
        raise ValueError("Invalid minimum gain")

    def valid(row):
        return 0 < row["p50_us"] <= row["p95_us"] < math.inf

    base = report[baseline]
    if not valid(base):
        raise ValueError("Invalid baseline")
    accepted = [
        name
        for name, row in report.items()
        if valid(row) and row["p50_us"] < base["p50_us"] * (1 - min_gain) and row["p95_us"] <= base["p95_us"]
    ]
    return min(accepted, key=lambda name: report[name]["p50_us"], default=baseline)


def tune(paths, reference, device, group, *, samples=100, rounds=3, min_gain=0.01, links=None, size=None):
    """Validate candidate outputs collectively and return the selected callable's name and timings."""
    import torch
    import torch.distributed as dist

    agree((tuple(paths), samples, rounds, min_gain, links, size), group)
    if "pccl" not in paths or rounds < 1 or samples < 1 or (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        raise ValueError("Tune before capture, with a PCCL baseline and positive sample counts")
    if links:
        paths = dict(sorted(paths.items(), key=lambda item: links[item[0]].estimate(size, dist.get_world_size(group), item[0])))
    checked = {}
    for name, call in paths.items():
        result = call()

        def matches(result=result):
            return (
                result.shape == reference.shape
                and result.dtype == reference.dtype
                and torch.allclose(result, reference, atol=0.02, rtol=0.02)
            )

        if all(gather(collectively(group, matches, "path verification"), group)):
            checked[name] = call
    if "pccl" not in checked:
        raise ValueError("Baseline disagrees with reference")
    trials = [measure(checked, 5, samples, device, group=group) for _ in range(rounds)]
    report = {name: {key: median(record[name][key] for record in trials) for key in ("p50_us", "p95_us")} for name in checked}
    return agree(winner(report, min_gain=min_gain), group), report
