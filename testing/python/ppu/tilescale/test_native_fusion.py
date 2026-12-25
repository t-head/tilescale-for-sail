"""CPU checks for static expert routing, admission policy, and hierarchical collectives."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tilescale.ppu.kernels.native.ar8 import _layout, _prefix_rows, _pull_stripe
from tilescale.ppu.kernels.native.experts import schedule
from tilescale.ppu.kernels.native.pipeline import packed_schedule, split_tiles
from tilescale.ppu.kernels.native.policy import Link, tune, winner
from tilescale.ppu.kernels.native.reduce import hierarchical_sum


@pytest.mark.parametrize("capacity", [1, 17, 64, 65, 150])
def test_tiles(capacity):
    ids = torch.randint(0, 12, (4, 137, 3), generator=torch.Generator().manual_seed(37))
    ids[0] = -1
    ids[1, :100, :2] = 0
    ids[2, 1::2, 2] = -1
    seen = torch.full_like(ids, -1)
    for rank in range(4):
        for step, blocks in enumerate(schedule(ids, rank, 3, capacity)):
            for source, expert, *slots in blocks:
                assert len(slots) == 64
                assert 0 <= expert < 3
                for slot in slots:
                    if slot == -1:
                        continue
                    row, choice = divmod(slot, 3)
                    assert row < capacity
                    index = (source, step * capacity + row, choice)
                    assert seen[index] == -1
                    seen[index] = rank * 3 + expert
    torch.testing.assert_close(seen, ids)


@pytest.mark.parametrize("bad", [-2, 6])
def test_bad_routes(bad):
    with pytest.raises(ValueError):
        list(schedule(torch.full((2, 1, 1), bad), 0, 3, 8))


def test_link():
    link = Link.fit(100000, 6, 300000, 8)
    assert link.gbps == pytest.approx(100)
    assert link.startup_us == pytest.approx(5)
    assert link.estimate(1024, 8, "one_shot") < link.estimate(1024, 8, "two_shot")
    assert link.estimate(2**20, 8, "one_shot") > link.estimate(2**20, 8, "two_shot")
    with pytest.raises(ValueError):
        Link.fit(1, 2, 2, 1)


def test_tail_guard():
    report = {
        "pccl": {"p50_us": 10, "p95_us": 12},
        "one_shot": {"p50_us": 6, "p95_us": 12.001},
        "two_shot": {"p50_us": 9.99, "p95_us": 11},
        "invalid": {"p50_us": float("nan"), "p95_us": 10},
    }
    assert winner(report) == "pccl"
    report["two_shot"]["p50_us"] = 9
    assert winner(report) == "two_shot"
    report["pccl"]["p50_us"] = 0
    with pytest.raises(ValueError):
        winner(report)


def _run(rank, init):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=4, timeout=timedelta(seconds=50))
    try:
        a, b, c, d = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3], [0, 2], [1, 3])]
        x = torch.arange(32, dtype=torch.float32).view(8, 4)
        result = hierarchical_sum(x + rank, (a, b)[rank // 2], (c, d)[rank % 2])
        torch.testing.assert_close(result, 4 * x + 6)
        paths = {"pccl": x.clone, "peer": lambda: x + int(rank == 1)}
        best, report = tune(paths, x, x.device, None, samples=3, rounds=1)
        assert best == "pccl" and list(report) == ["pccl"]
        with pytest.raises(ValueError, match="disagrees"):
            tune({"pccl": paths["peer"]}, x, x.device, None)
    finally:
        dist.destroy_process_group()


def test_process_grid(tmp_path):
    mp.spawn(_run, args=((tmp_path / "group").as_uri(),), nprocs=4, join=True)


@pytest.mark.parametrize("capacity", [1, 17, 64, 65, 150])
@pytest.mark.parametrize("bm", [32, 64])
def test_packed_routes(capacity, bm):
    ids = torch.randint(0, 12, (4, 137, 3), generator=torch.Generator().manual_seed(37))
    ids[0] = -1
    ids[1:, :90, :2] = 0
    ids[2, 1::2, 2] = -1
    seen = torch.full_like(ids, -1)
    for rank in range(4):
        for step, blocks in enumerate(packed_schedule(ids, rank, 3, capacity, bm)):
            for expert, codes in blocks:
                assert 0 <= expert < 3 and len(codes) == bm
                for code in codes:
                    if code == -1:
                        continue
                    assert 0 <= code < 4 * capacity * 3
                    token, slot = divmod(code, 3)
                    source, row = divmod(token, capacity)
                    index = source, step * capacity + row, slot
                    assert seen[index] == -1
                    seen[index] = rank * 3 + expert
    torch.testing.assert_close(seen, ids)


def test_cross_source_tiles():
    table = torch.zeros((8, 2, 2), dtype=torch.int64)
    assert list(packed_schedule(table, 0, 1, 2, 32)) == [[(0, list(range(32)))]]
    assert list(packed_schedule(table, 1, 1, 2, 32)) == [[]]
    for invalid in (-2, 8):
        with pytest.raises(ValueError):
            list(packed_schedule(table.fill_(invalid), 0, 1, 2, 32))


@pytest.mark.parametrize(
    "m,n,k", [(128, 4096, 256), (128, 4096, 1536), (128, 5120, 3200), (512, 4096, 1536), (192, 1024, 96), (128, 512, 96)]
)
def test_tp8_ownership(m, n, k):
    bm, bn, bk, _, by_row = _layout(m, n, k)
    assert m % bm == n % bn == k % bk == 0
    if by_row:
        # Every CTA must supply an integral number of complete owner stripes.
        assert bm % (m // 8) == 0
        assert (m // bm) * (bm // (m // 8)) == 8
    else:
        assert n % (8 * bn) == 0


@pytest.mark.parametrize("m,n,k", [(128, 4096, 1536), (128, 5120, 3200), (512, 4096, 1536)])
def test_peer_stripes(m, n, k):
    stripe = _pull_stripe(m, n, k)
    assert stripe % 512 == 0
    packets = m * n // 32
    assert packets % stripe == 0
    # Every output packet must have exactly one owner.
    offsets = torch.arange(packets)
    starts = offsets // stripe * 8 * stripe + offsets % stripe
    destinations = torch.cat([starts + rank * stripe for rank in range(8)])
    assert torch.equal(destinations.sort().values, torch.arange(m * n // 4))
    assert _pull_stripe(m, n, k + 32) is None


@pytest.mark.parametrize(
    "size,hidden,width,expected",
    [
        (0, 2048, 768, (0, False)),
        (1, 2048, 768, (1, False)),
        (3, 2048, 768, (1, True)),
        (39, 2048, 768, (10, True)),
        (28, 2048, 1408, (5, True)),
        (49, 512, 512, (25, False)),
        (23, 2048, 16384, (1, True)),
    ],
)
def test_ep_split(size, hidden, width, expected):
    assert split_tiles(size, 1, hidden, width) == (size, False)
    assert split_tiles(size, 2, hidden, width) == expected


@pytest.mark.parametrize("m,n,k,head", [(2048, 4096, 1536, 1792), (1024, 5120, 3200, 896), (512, 4096, 1536, 0), (2048, 4096, 512, 0)])
def test_prefill_schedule(m, n, k, head):
    assert _prefix_rows(m, n, k) == head
    if head:
        assert 0 < head < m and head % 128 == (m - head) % 128 == 0
        assert _pull_stripe(m, n, k) is None
