import torch
import torch.distributed as dist

from .work import Pending


def allgather(x, group=None, *, async_op=False):
    """Gather equal-shaped shards into a new leading rank axis."""
    x = x.contiguous()
    out = torch.empty((dist.get_world_size(group), *x.shape), device=x.device, dtype=x.dtype)
    work = dist.all_gather(list(out.unbind()), x, group=group, async_op=True)
    return Pending(work, out, x).finish(async_op)
