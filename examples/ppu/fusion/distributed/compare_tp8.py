"""Compare repeated TP8 reports without changing the measured operators."""

import argparse
import json
from math import isfinite
from pathlib import Path

from tilescale.ppu.profiler.regression import compare, summarize


def load_reports(files):
    configuration, rows = None, {}
    for index, path in enumerate(files):
        data = json.loads(path.read_text())
        samples = data.pop("results")
        if index and data != configuration:
            raise ValueError(f"Mismatched benchmark configuration in {path}")
        configuration = data
        cases = {}
        for sample in samples:
            for key, mode in (("paths", "eager"), ("graph_paths", "graph"), ("eager", "eager"), ("graph", "graph")):
                if not sample.get(key):
                    continue
                name = f"{sample['tokens']}/{mode}"
                value = sample[key]["tilescale"]
                if name in cases or not 0 < value["p50_us"] <= value["p95_us"] < float("inf"):
                    raise ValueError(f"Duplicate or invalid measurement {name} in {path}")
                cases[name] = value
        if not cases or (index and rows.keys() != cases.keys()):
            raise ValueError(f"Missing or inconsistent timing cases in {path}")
        for name, value in cases.items():
            rows.setdefault(name, []).append(value)
    return {"configuration": configuration, "cases": {name: summarize(values) for name, values in rows.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--p50-limit", type=float, default=0.0)
    parser.add_argument("--p95-limit", type=float, default=0.0)
    args = parser.parse_args()
    if not all(isfinite(v) and v >= 0 for v in (args.p50_limit, args.p95_limit)) or len(args.baseline) != len(args.candidate):
        parser.error("Use finite nonnegative limits and equal numbers of reports")
    a, b = load_reports(args.baseline), load_reports(args.candidate)
    failures = compare(a, b, p50_limit=args.p50_limit, p95_limit=args.p95_limit)
    print(json.dumps({"baseline": a, "candidate": b, "failures": failures}, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
