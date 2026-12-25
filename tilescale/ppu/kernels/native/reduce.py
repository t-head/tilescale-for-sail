"""Reusable BF16 communication buffers. The default remains the process group."""

import torch
import torch.distributed as dist

from ...collectives import allgather, allreduce, reduce_scatter
from ...runtime.group import gather
from ._runtime import PeerPlan, check, launch
from .policy import tune


def hierarchical_sum(x, local, column):
    """Reduce-scatter within a node, sum equal stripes between nodes, then gather locally.

    Callers construct orthogonal groups in advance. The same local index
    across nodes belongs to the same column.
    """
    stripe = reduce_scatter(x, local)
    allreduce(stripe, column, inplace=True)
    return allgather(stripe, local).flatten(0, 1)


class AllReduce(PeerPlan):
    def __init__(self, ctx, rows, width, *, hierarchy=None):
        super().__init__(ctx, rows, width, hierarchy is not None)
        if min(rows, width) <= 0 or rows * width >= 2**31 - 256:
            raise ValueError("Expected positive, 32-bit indexable data")
        self.shape = (rows, width)
        self.src = ctx.empty_symmetric(self.shape)
        self.dst = ctx.empty_symmetric(self.shape)
        self.paths = {
            "pccl": lambda x: allreduce(x, ctx.group),
            "one_shot": lambda x: self._peer(x, 0),
            "two_shot": lambda x: self._peer(x, 1),
        }
        if rows % ctx.world_size == 0:
            self.paths["rs_ag"] = lambda x: allgather(reduce_scatter(x, ctx.group), ctx.group).flatten(0, 1)
        if hierarchy is not None:
            local, column = hierarchy
            coordinates = gather(
                (
                    dist.get_rank(local),
                    dist.get_rank(column),
                    tuple(dist.get_process_group_ranks(local)),
                    tuple(dist.get_process_group_ranks(column)),
                ),
                ctx.group,
            )
            ranks = dist.get_process_group_ranks(ctx.group)
            node_size = len(coordinates[0][2])
            if rows % node_size or any(
                len(a) != node_size
                or len(a) * len(b) != ctx.world_size
                or a[i] != r
                or b[j] != r
                or any(p not in ranks or coordinates[ranks.index(p)][0] != i for p in b)
                or any(p not in ranks or coordinates[ranks.index(p)][1] != j for p in a)
                for r, (i, j, a, b) in zip(ranks, coordinates, strict=True)
            ):
                raise ValueError("Invalid hierarchy")
            self.paths["hierarchical"] = lambda x: hierarchical_sum(x, local, column)

        if ctx.backend in ("ipc", "sailshmem"):
            self.staging = torch.empty((ctx.world_size, rows, width), dtype=torch.bfloat16, device=ctx.device)
            if ctx.backend == "sailshmem":
                ctx._stack.enter_context(ctx.transport.register(self.staging))
            self.addresses = self.src.peer_ptrs.tolist()
            self.paths["dma" if ctx.backend == "ipc" else "sailshmem"] = self._pull
        self.selected = "pccl"

    def _peer(self, x, two_shot):
        self.src.local.copy_(x)
        self.sync()
        launch("peer_sum", self.src.peer_ptrs, self.dst.peer_ptrs, self.ctx.rank, self.ctx.world_size, x.numel(), two_shot)
        self.sync()
        return self.dst.local

    def _pull(self, x):
        self.src.local.copy_(x)
        self.sync()
        for peer, part in enumerate(self.staging.unbind()):
            if peer == self.ctx.rank:
                part.copy_(x)
            elif self.ctx.backend == "ipc":
                self.ctx.transport.copy_to_peer(part.data_ptr(), self.addresses[peer], x.nbytes, self.stream)
            else:
                self.ctx.transport.get(part, self.src.local.data_ptr(), peer)
        self.sync()
        return self.staging.sum(0)

    def calibrate(self, x, **options):
        self.validate()
        check(x, self.shape)
        ref = allreduce(x.float(), self.ctx.group).bfloat16()
        paths = {name: lambda fn=fn: fn(x) for name, fn in self.paths.items()}
        self.selected, report = tune(paths, ref, x.device, self.ctx.group, size=x.nbytes, **options)
        return report

    def __call__(self, x, *, path=None):
        self.validate()
        check(x, self.shape)
        return self.paths[self.selected if path is None else path](x)
