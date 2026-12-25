"""Symmetric allocations owned by a DistributedContext."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .group import agree, collectively, gather
from .transport.sailshmem import _SymmetricTensor


@dataclass
class SymmetricTensor:
    local: torch.Tensor
    peer_ptrs: torch.Tensor


def _view(address, shape, dtype, device):
    storage = _SymmetricTensor((shape.numel() * dtype.itemsize,), address, "|u1")
    local = torch.as_tensor(storage, device=device).view(dtype).view(shape)
    if local.data_ptr() != address:
        raise RuntimeError("Expected zero-copy view of symmetric storage")
    return local


@contextmanager
def allocate(ctx, shape, dtype, zero):
    group, device = ctx.group, ctx.device
    shape = torch.Size(shape)
    agree((tuple(shape), str(dtype), zero), group)
    if not shape.numel() or any(dim <= 0 for dim in shape):
        raise ValueError("Symmetric tensors must have positive dimensions")
    size = shape.numel() * dtype.itemsize
    with ExitStack() as owned:
        if ctx.backend == "ipc":
            local, handle = collectively(group, lambda: owned.enter_context(ctx.transport.allocate(device.index, size)))
            handles = gather(handle, group)
            owned.callback(dist.barrier, group=group)
            imports = owned.enter_context(ExitStack())

            def map_peers():
                addresses = [
                    local if i == ctx.rank else imports.enter_context(ctx.transport.open(device.index, h)) for i, h in enumerate(handles)
                ]
                return torch.tensor(addresses, device=device, dtype=torch.int64)

            peers = collectively(group, map_peers, "IPC map")
        elif ctx.backend == "fabric":
            window = ctx.transport(size, device, group)
            owned.callback(window.close)
            peers = window.peers
            local = peers[ctx.rank].item()
        else:
            local, peers = collectively(group, lambda: owned.enter_context(ctx.transport.allocate(size)))

        def make_tensor():
            tensor = _view(local, shape, dtype, device)
            if zero:
                tensor.zero_()
            torch.cuda.synchronize(device)
            return SymmetricTensor(tensor, peers)

        result = collectively(group, make_tensor, "map tensor")
        try:
            yield result
        finally:
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
