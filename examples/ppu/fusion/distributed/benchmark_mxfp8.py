"""Paired MXFP8 Graph measurements for dispatch alone and the complete EP layer."""

import argparse
from functools import partial
import json
import os

import torch
import torch.distributed as dist

from tilescale.ppu.kernels.native.dynamic import DynamicMoE
from tilescale.ppu.kernels.native.low_precision import _pack
from tilescale.ppu.profiler.distributed_timing import capture, measure
from tilescale.ppu.runtime import DistributedContext
from tilescale.ppu.runtime.group import collectively


def check_equal(fused, separate, outputs):
    """Unused slots are scratch. Only compare the communicated rows."""
    torch.testing.assert_close(fused.tags.local, separate.tags.local, atol=0, rtol=0)
    active = fused.tags.local >= 0
    torch.testing.assert_close(fused.data.local[active], separate.data.local[active], atol=0, rtol=0)
    torch.testing.assert_close(outputs["mxfp8"], outputs["prepacked"], atol=0, rtol=0)


def benchmark(ctx, args, shape):
    m, top, experts, h, width = shape
    if min(shape) <= 0 or top > ctx.world_size * experts:
        raise ValueError("Use positive dimensions and no more choices than global experts")
    torch.manual_seed(371 + ctx.rank)
    x = torch.randn(m, h, device=ctx.device, dtype=torch.bfloat16)
    ids = torch.zeros((m, top), device=x.device, dtype=torch.int64)
    scores = torch.empty_like(ids, dtype=torch.float32).fill_(1 / top)
    w1 = torch.randn(experts, 2 * width, h, device=x.device, dtype=x.dtype) / h**0.5
    w2 = torch.randn(experts, h, width, device=x.device, dtype=x.dtype) / width**0.5
    order = ["prepacked", "mxfp8"]
    if args.reverse:
        order.reverse()
    dispatch, layer, outputs, plans = {}, {}, {}, {}
    stream = torch.cuda.current_stream()
    for name in order:
        plan = plans[name] = DynamicMoE(ctx, *shape, precision=name)
        run = partial(plan, x, ids, scores, w1, w2)
        outputs[name] = run()
        dispatch[name] = capture(partial(plan._dispatch, x, ids), stream)
        layer[name] = capture(run, stream)
    if args.ready:
        # A second dispatch-only baseline for callers which already own FP8.
        # Capture its sources once and refresh their contents outside timing.
        ready = _pack(x, True)
        dispatch["prepacked"] = capture(partial(plans["prepacked"]._dispatch, x, ids, packed=ready), stream)
    for r in range(args.rounds):
        # Vary all three inputs at fixed addresses, outside the timed replays.
        x.normal_()
        logits = torch.randn(m, experts * ctx.world_size, device=x.device)
        values, choices = logits.topk(top)
        ids.copy_(choices)
        scores.copy_(values.softmax(-1))
        if args.ready:
            for dst, src in zip(ready, _pack(x, True), strict=True):
                dst.copy_(src)
        for scope, graphs in (("layer", layer), ("ready" if args.ready else "dispatch", dispatch)):
            for replay in graphs.values():
                replay()
            collectively(ctx.group, partial(check_equal, plans["mxfp8"], plans["prepacked"], outputs), scope)
            times = measure(graphs, 20, args.samples, ctx.device, group=ctx.group)
            if not ctx.rank:
                print("RESULT", json.dumps(dict(shape=shape, round=r, reverse=args.reverse, scope=scope, times=times)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=5, action="append", metavar=("M", "TOP", "E", "H", "I"))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--ready", action="store_true", help="Exclude packing cost in the dispatch-only control")
    parser.add_argument("--reverse", action="store_true", help="Swap allocation and capture order")
    args = parser.parse_args()
    if min(args.rounds, args.samples) < 1:
        parser.error("Expected positive rounds and samples")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            for shape in args.shape or [(256, 8, 16, 2048, 768)]:
                with DistributedContext(backend="ipc") as ctx:
                    benchmark(ctx, args, shape)
    finally:
        dist.destroy_process_group()
