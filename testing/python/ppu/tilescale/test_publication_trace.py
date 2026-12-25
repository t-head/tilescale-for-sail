import pytest

from tilescale.ppu.profiler.rs_publication_trace import _clock_bounds, _kernel_samples, _summarize


def test_correlate_only_the_measured_graph_launches():
    events = []
    for launch, start in ((10, 0), (30, 20), (20, 10)):
        events.append({"cat": "cuda_runtime", "name": "cudaGraphLaunch", "args": {"correlation": launch}, "ts": start})
        for name, delta in (("project", 1), ("publish", 6), ("reduce_tiles", 8)):
            events.append({"cat": "kernel", "name": name + "_kernel", "args": {"correlation": launch}, "ts": start + delta, "dur": 1})
    events.append({"cat": "kernel", "name": "project_kernel", "args": {"correlation": 999}, "ts": 0, "dur": 1})
    host = [(101, 103, 200), (201, 203, 300)]
    rows = _kernel_samples(events, host, 1, counter=True, observer=False)
    assert [r["gemm"][0] for r in rows] == [11000, 21000]
    assert [r["entry"] for r in rows] == [101, 201]
    with pytest.raises(ValueError, match="launches"):
        _kernel_samples(events, host, 0, counter=True, observer=False)
    with pytest.raises(ValueError, match="observer"):
        _kernel_samples(events, host, 1, counter=True, observer=True)


def test_clock_intervals_contain_the_physical_delays_with_unrelated_clock_origins():
    def sample(offset, iteration, late):
        shift = iteration * 200000
        start = shift + (12000 if late else 2000)
        end = shift + 30000
        row = {
            "entry": shift,
            "submitted": shift + 500,
            "end": end + (2000 if late else 1000),
            "gemm": (start, start + 5000),
            "publish": (start + 6000, start + 8000),
            "reduce": (start + 9000, end),
            "observer": (start + 5300, shift + 22000),
        }
        for k in ("gemm", "publish", "reduce", "observer"):
            row[k] = tuple(x - offset for x in row[k])
        return row

    ranks = [[sample(offset, i, rank == 1) for i in range(2)] for rank, offset in enumerate((5000000, -3000000))]
    result = _summarize(ranks, True)
    assert result["p95_us"] == 32
    assert result["p95_slowest_rank"] == 1
    for r in result["p95_ranks"]:
        lo, hi = r["last_publish_start_to_observed_us"]
        assert lo <= 4 <= hi
        lo, hi = r["last_publish_end_to_observed_us"]
        assert lo <= 2 <= hi
        lo, hi = r["device_end_to_host_return_us"]
        assert lo <= (2 if r["rank"] == 1 else 1) <= hi
        lo, hi = r["host_entry_to_gemm_start_us"]
        assert lo <= (12 if r["rank"] == 1 else 2) <= hi
        assert r["gemm_end_to_publish_start_us"] == 1
    bounded = result["lower_median_sample"]["gemm_start_spread_us"]
    assert bounded[0] <= 10 <= bounded[1]
    # An observer returning before its own publication is impossible in this protocol.
    ranks[0][0]["observer"] = (0, ranks[0][0]["publish"][0] - 1)
    with pytest.raises(ValueError, match="publication order"):
        _clock_bounds(ranks, True)
