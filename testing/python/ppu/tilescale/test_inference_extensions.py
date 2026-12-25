"""CPU checks for the graph capacity bound, trace exporter and process groups."""

from datetime import timedelta
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tilescale.ppu.kernels.native.dynamic import tile_capacity
from tilescale.ppu.kernels.native.peer import device_header
from tilescale.ppu.kernels.sp.packed import PackedAttention
from tilescale.ppu.profiler.intervals import KernelIntervals
from tilescale.ppu.runtime.pipeline import Pipeline


@pytest.mark.parametrize("experts", [1, 2, 8, 128, 1024])
@pytest.mark.parametrize("slots", [1, 63, 64, 65, 127, 4096])
def test_tile_bound(experts, slots):
    bound = tile_capacity(slots, experts)
    gen = torch.Generator().manual_seed(91)
    for ids in (torch.zeros(slots, dtype=torch.long), torch.arange(slots) % experts, torch.randint(experts, (slots,), generator=gen)):
        counts = ids.bincount(minlength=experts)
        assert ((counts + 63) // 64).sum().item() <= bound <= slots


@pytest.mark.parametrize("slots,experts", [(0, 1), (2, 1025), (2, 0)])
def test_invalid_capacity(slots, experts):
    with pytest.raises(ValueError):
        tile_capacity(slots, experts)


def test_device_intervals(tmp_path):
    assert Path(device_header()).is_file()
    trace = KernelIntervals(("send", "wait"), 3, "cpu")
    trace.buffer[1, 2] = torch.tensor([100, 170])
    trace.write(tmp_path / "trace.json", rank=4, clock_khz=2000)
    (event,) = json.loads((tmp_path / "trace.json").read_text())["traceEvents"]
    assert event == dict(name="wait", ph="X", pid=4, tid=2, ts=50, dur=35, args={"cycles": 70})
    with pytest.raises(ValueError):
        trace.events(1, 0)
    trace.buffer[1, 2, 0] = 200
    with pytest.raises(ValueError):
        trace.events(1, 1000)


def _distributed(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url, timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(1234)
        q, k, v = torch.randn(3, 6, 2, 8)
        for lengths in (((2, 0), (1, 3)), ((0, 0), (3, 3))):
            for causal in (True, False):
                op = PackedAttention(lengths[rank], causal=causal)
                local, expected = [], []
                for i, length in enumerate(lengths[rank]):
                    start = 3 * i + (lengths[0][i] if rank else 0)
                    local.extend(range(start, start + length))
                    shard = slice(3 * i, 3 * i + 3)
                    ref = F.scaled_dot_product_attention(*(t[shard].transpose(0, 1) for t in (q, k, v)), is_causal=causal)
                    expected.append(ref.transpose(0, 1))
                torch.testing.assert_close(op(q[local], k[local], v[local]), torch.cat(expected)[local])
        with pytest.raises(ValueError):
            PackedAttention([rank - 1])
        with pytest.raises(ValueError):
            Pipeline(3)
        stage = Pipeline(2)
        batch = torch.arange(15).view(5, 3).float()
        for micro in (1, 2, 5, 8):
            out = stage.forward(lambda x, group: x + rank + 1, batch if not rank else torch.zeros_like(batch), micro)
            if rank:
                torch.testing.assert_close(out, batch + 3)
            else:
                assert out is None
    finally:
        dist.destroy_process_group()


def test_packed_and_pipeline(tmp_path):
    mp.spawn(_distributed, args=((tmp_path / "group").as_uri(),), nprocs=2)
