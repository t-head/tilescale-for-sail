"""Ulysses projections. Input/output local sequence shards use [B, S/P, ...]."""

import torch
import torch.distributed as dist

from ...collectives import alltoall


def qkv_gemm_alltoall(x, weight, heads, group=None):
    """Return three [B, H/P, S, D] tensors. Project K while Q is in flight."""
    p = dist.get_world_size(group)
    if heads <= 0 or heads % p or weight.size(-1) % (3 * heads):
        raise ValueError("QKV projection must partition into equal head shards")
    result = []
    pending = None

    def unpack(work):
        return work.wait().permute(1, 3, 0, 2, 4).flatten(2, 3)

    for w in weight.chunk(3, dim=-1):
        projected = (x @ w).unflatten(-1, (p, heads // p, -1))
        transfer = alltoall(projected.movedim(2, 0), group, async_op=True)
        if pending is not None:
            result.append(unpack(pending))
        pending = transfer
    return (*result, unpack(pending))


def alltoall_o_gemm(x, weight, group=None, *, chunks=2):
    """Exchange the sequence axis for heads, then project [B, S/P, H*D]."""
    p = dist.get_world_size(group)
    if x.size(2) % p or x.size(1) * p * x.size(3) != weight.size(0):
        raise ValueError("Incompatible sequence partition or projection width")
    parts = x.unflatten(2, (p, -1)).movedim(2, 0)
    outputs, pending = [], None

    def project(work):
        return work.wait().permute(1, 3, 0, 2, 4).flatten(2) @ weight

    for part in parts.chunk(chunks, dim=3):
        transfer = alltoall(part, group, async_op=True)
        if pending is not None:
            outputs.append(project(pending))
        pending = transfer
    outputs.append(project(pending))
    return torch.cat(outputs, dim=1)
