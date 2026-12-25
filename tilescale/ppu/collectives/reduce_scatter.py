import torch
import torch.distributed as dist

from .work import Pending


def reduce_scatter(x, group=None, *, async_op=False):
    world = dist.get_world_size(group)
    if x.size(0) % world:
        raise ValueError("Rows must divide evenly across ranks")
    x = x.contiguous()
    out = torch.empty_like(x[: x.size(0) // world])
    work = dist.reduce_scatter_tensor(out, x, group=group, async_op=True)
    return Pending(work, out, x).finish(async_op)
