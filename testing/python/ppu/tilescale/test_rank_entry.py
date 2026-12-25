from tilescale.ppu.profiler.distributed_timing import _summarize_rank_entries


def test_stage_percentiles_follow_the_slowest_rank_of_the_same_iteration():
    # Host timestamps and device durations in ns. The slowest rank changes at iteration 1.
    ranks = [
        [(0, 1000, 10000, 3000, 4000), (20000, 22000, 25000, 1000, 2000)],
        [(2000, 3000, 7000, 2000, 2000), (18000, 21000, 32000, 5000, 7000)],
    ]
    result = _summarize_rank_entries(ranks, ("project", "reduce"))
    assert result["p50_us"] == 12
    assert result["p50_project_us"] == 4
    assert result["p50_reduce_us"] == 5.5
    assert result["p50_outside_stage_events_us"] == 2.5
    assert (result["p95_iteration"], result["p95_slowest_rank"], result["p95_last_entry_rank"]) == (1, 1, 0)
    assert (result["p95_us"], result["p95_before_last_entry_us"], result["p95_after_last_entry_us"]) == (14, 2, 12)
    assert result["p95_last_entry_to_last_submit_return_us"] == 2
    assert result["p95_after_last_submit_return_us"] == 10
    assert (result["p95_project_us"], result["p95_reduce_us"], result["p95_outside_stage_events_us"]) == (5, 7, 2)
    assert [rank["entry_offset_us"] for rank in result["p95_ranks"]] == [2, 0]
    assert [rank["project_us"] for rank in result["p95_ranks"]] == [1, 5]


def test_last_entry_after_the_slowest_rank_finishes():
    result = _summarize_rank_entries([[(1000, 2000, 8000)], [(10000, 11000, 12000)]])
    assert (result["p95_before_last_entry_us"], result["p95_after_last_entry_us"]) == (7, 0)
    assert (result["p95_last_entry_to_last_submit_return_us"], result["p95_after_last_submit_return_us"]) == (0, 0)
