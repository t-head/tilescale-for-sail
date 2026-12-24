import torch
import torch.distributed as dist

from .work import Pending


def alltoallv(x, send, recv, group=None, *, async_op=False):
    """Exchange variable numbers of leading rows. Splits are in process-group order."""
    world = dist.get_world_size(group)
    if len(send) != world or len(recv) != world or min(*send, *recv) < 0 or sum(send) != len(x):
        raise ValueError("Invalid AllToAllV splits")
    x = x.contiguous()
    out = x.new_empty((sum(recv), *x.shape[1:]))
    work = dist.all_to_all_single(out, x, list(recv), list(send), group=group, async_op=True)
    return Pending(work, out, x).finish(async_op)


def alltoall(x, group=None, *, async_op=False):
    """Exchange the leading destination axis for a source axis."""
    if len(x) != dist.get_world_size(group):
        raise ValueError("Expected a leading destination axis")
    x = x.contiguous()
    out = torch.empty_like(x)
    work = dist.all_to_all_single(out, x, group=group, async_op=True)
    return Pending(work, out, x).finish(async_op)
