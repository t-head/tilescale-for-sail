"""Run with Gloo locally. Hardware runs use examples/ppu/fusion/distributed/run_fusion.py."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tilescale import autotune
from tilescale.ppu.collectives import allgather, allreduce, combine, dispatch, dispatch_plan, reduce_scatter
from tilescale.ppu.jit import compile_once
from tilescale.ppu.kernels.ep.routed import RoutedMLP
from tilescale.ppu.kernels.tp.projection import pack_fp8, unpack_fp8
from tilescale.ppu.runtime import Topology
from tilescale.ppu.testing.cases import cases


def _exercise(group, stress):
    for name, run, ref in cases("cpu", group, tokens=5, width=32, chunks=3, skew=stress, empty=stress):
        torch.testing.assert_close(run(), ref, atol=2e-5, rtol=2e-5, msg=lambda msg, name=name: f"{name}: {msg}")
    rank = dist.get_rank(group)
    size = dist.get_world_size(group)
    ids = torch.tensor([[0, 1], [1, 1]], dtype=torch.int64)[: 0 if stress and rank == 0 else 2]
    plan = dispatch_plan(ids, 2, group)
    for precision in ("fp8", "mxfp8"):
        x = torch.ones((len(ids), 32)) * (rank + 1)
        pending, handle = dispatch(x, plan, precision=precision, async_op=True)
        result = combine(pending.wait(), handle, torch.full(ids.shape, 0.5), precision=precision, async_op=True)
        torch.testing.assert_close(result.wait(), x)
    values = torch.arange(size, dtype=torch.float32) + rank
    torch.testing.assert_close(reduce_scatter(values, group), allreduce(values, group)[rank : rank + 1])
    assert allgather(values, group).shape == (size, size)


def _routed(group, rank):
    torch.manual_seed(37)
    up, down = torch.randn(4, 64, 48) / 8, torch.randn(4, 48, 64) / 7
    for ids in (torch.tensor([[3, 1], [2, 2], [1, 0]]), torch.zeros((rank * 3, 2), dtype=torch.long)):
        plan = dispatch_plan(ids, 4, group)
        x = torch.randn(len(ids), 64) + rank
        scores = torch.randn(ids.shape).softmax(1)
        for precision in ("bf16", "mxfp8"):
            layer = RoutedMLP(plan, up.chunk(2)[rank], down.chunk(2)[rank], precision=precision)

            def quantize(t, mode=precision):
                if mode == "bf16" or not t.numel():
                    return t
                return unpack_fp8(*pack_fp8(t.reshape(-1, 64), mx=True), t.dtype).view_as(t)

            for _ in range(2):
                x.normal_()
                scores.copy_(torch.randn_like(scores).softmax(1))
                hidden = torch.nn.functional.silu(quantize(x)[:, None, None, :] @ up[ids])
                projected = quantize((hidden @ down[ids]).squeeze(2))
                ref = (projected * scores[..., None]).sum(1)
                torch.testing.assert_close(layer(x, scores), ref, atol=2e-5, rtol=2e-5)
        with pytest.raises(RuntimeError, match="whole 32"):
            RoutedMLP(plan, up[:2, :33], down[:2, :, :33], precision="mxfp8")


def _worker(rank, init):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = dist.new_group([0, 1])
        assert Topology.discover(group, torch.device("cpu")).local
        assert compile_once(lambda: 1, group, load=lambda: 2) == rank + 1
        with pytest.raises(RuntimeError, match="node compilation"):
            compile_once(lambda: 1 / 0, group)
        with pytest.raises(RuntimeError, match="Invalid expert ID"):
            dispatch_plan(torch.tensor([[rank * 10]]), 2, group)

        @autotune(
            [{"factor": 1}, {"factor": 2}], key=["x"], group=group, cache_dir=init.removeprefix("file://") + "-cache", warmup=1, samples=2
        )
        def tune(x, *, factor):
            return allreduce(x * factor, group) / factor

        for _ in range(2):
            torch.testing.assert_close(tune(values := torch.ones(2)), values * 2)
        assert len(tune.best_configs) == 1
        tune.best_configs.clear()
        torch.testing.assert_close(tune(values), values * 2)

        @autotune(
            [{"block": 1}, {"block": 2}],
            key=["size"],
            group=group,
            cache_dir=init.removeprefix("file://") + "-cache",
            warmup=0,
            samples=2,
            runner=lambda kernel: kernel(),
        )
        def factory(size, *, block):
            return lambda: torch.ones(size) * block / block

        torch.testing.assert_close(factory(2)(), torch.ones(2))
        _exercise(group, False)
        _exercise(group, True)
        _routed(group, rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_ranks(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2, join=True)
