# PPU MegaMoE decode

This opt-in plan targets one ZW-M890P host with 39 SMs per PPU.
It leaves the default MegaMoE profile unchanged.

Use four or eight ranks, 512 experts, top-10 routing, hidden size 4096,
intermediate size 1024 and SwiGLU with clamp 10. Each rank chooses the same
capacity from 1, 2, 4, 8, 16, 32, 64 or 128 and can supply fewer tokens.

## Preparing a layer

Pass CPU checkpoint pairs for the gate/up and down projections. For a matrix
of shape [E, N, K], codes are packed MXFP4 bytes [E, N, K/2] and the UE8M0
scale bytes have shape [E, N, K/32]. E is 512 divided by the group size.
Store the gate rows before the up rows. Do not pre-interleave them.

The plan stores each exponent as a two-bit offset from the projection minimum.
It rejects a span greater than three. For buckets that redistribute experts,
ranks must also share the same minimum for each projection. Select the standard
routed implementation for other weights. Redistribution runs once at load
time and needs temporary space for an all-gather. Placement is fixed for a
given group size and capacity. It does not inspect the current token IDs.

## Running a forward pass

Initialize the same-host process group and set the current device on each rank
before constructing the plan. In this example, `x` is contiguous BF16 [T, 4096],
`ids` holds logical int64 expert IDs [T, 10] and `scores` is float32 [T, 10].
All three tensors are on the local device.

```python
import torch

from tilescale.ppu.megamoe.optimized_decode import Decode

with Decode([(w1, s1), (w2, s2)], capacity=8, group=group) as plan:
    taken = torch.zeros(plan.experts, dtype=torch.int32, device=x.device)
    out = torch.empty_like(x)
    plan(x, ids, scores, taken, out)
```

Calls and teardown are collective. Use a single stream per plan. Warm up before
graph capture and destroy captured graphs before closing the plan. The optional
`taken` buffer accumulates assignment counts in logical expert order.

## Scheduling

The eight-rank capacity-8 plan launches two cooperative kernels. The first
publishes expert IDs separately so receivers can build row lists while other
blocks quantize and send activations to the selected peers. The second starts
GEMM2 for a row tile when its GEMM1 column blocks are complete. It returns
partial results to their source and combines ready column ranges there.
Other buckets use different launch schedules, including separate projection
grids at capacities 64 and 128.

The first construction uses `hgcc` from `PPU_SDK`. Compiled libraries are
cached under `TILELANG_CACHE_DIR`. Run the offline tests from the repository
root with `python -m pytest -q testing/python/ppu/tilescale/test_optimized_decode.py`.
