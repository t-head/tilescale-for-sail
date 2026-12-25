import torch.distributed as dist

from .work import Pending


def allreduce(x, group=None, *, async_op=False, inplace=False):
    out = x if inplace else x.clone()
    work = dist.all_reduce(out, group=group, async_op=True)
    return Pending(work, out).finish(async_op)
