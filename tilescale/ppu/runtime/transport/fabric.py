"""One device allocation per rank, mapped on all peers in the process group."""

import torch
import torch.distributed as dist

from ..group import collectively


class FabricWindow:
    def __init__(self, nbytes, device, group):
        from ...ep16.native import extension

        self.group = group
        self.device = device
        self.allocations = []
        rank = dist.get_rank(group)

        def allocate():
            local = extension().allocate(device.index, nbytes)
            return local, (local.export_handle(), local.size)

        local, descriptor = collectively(group, allocate)
        descriptors = [None] * dist.get_world_size(group)
        dist.all_gather_object(descriptors, descriptor, group=group)

        def map_all():
            for peer, (handle, size) in enumerate(descriptors):
                if size != local.size:
                    raise ValueError("Peer FABRIC allocation sizes differ")
                alloc = local if peer == rank else extension().import_handle(handle, size)
                alloc.map(device.index)
                self.allocations.append(alloc)
            return torch.tensor([a.address for a in self.allocations], device=device, dtype=torch.int64)

        try:
            self.peers = collectively(group, map_all)
        except Exception:
            self.allocations.clear()
            raise

    def close(self):
        if self.allocations:
            with torch.cuda.device(self.device):
                torch.cuda.synchronize(self.device)
                dist.barrier(group=self.group)
                self.allocations.clear()
                self.peers = None
