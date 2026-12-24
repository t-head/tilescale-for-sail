"""Reusable top-k permutation and inverse. Expert ownership is contiguous by rank."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from ..runtime.group import agree, collectively
from .alltoall import alltoall, alltoallv


@dataclass(frozen=True)
class DispatchPlan:
    group: object
    tokens: int
    top_k: int
    local_experts: int
    order: torch.Tensor
    expert_ids: torch.Tensor
    send: tuple
    recv: tuple
    expert_rows: tuple
    local_rows: tuple
    remote_rows: tuple

    def pack(self, x):
        if x.size(0) != self.tokens:
            raise ValueError("Token count differs from routing plan")
        return x.index_select(0, self.order // self.top_k)

    def restore(self, y, weights):
        if tuple(weights.shape) != (self.tokens, self.top_k):
            raise ValueError("Top-k weights differ from routing plan")
        ordered = torch.empty_like(y).index_copy_(0, self.order, y)
        acc = torch.float64 if y.dtype == torch.float64 else torch.float32
        values = ordered.view(self.tokens, self.top_k, y.size(-1)).to(acc)
        return (values * weights.to(acc).unsqueeze(-1)).sum(1).to(y.dtype)


def dispatch_plan(topk_ids, num_experts, group=None):
    """Collective metadata phase. Rebuild only when the routing changes."""
    world = dist.get_world_size(group)
    agree(num_experts, group)

    def prepare():
        if num_experts <= 0 or num_experts % world:
            raise ValueError("Experts must be evenly partitioned")
        if topk_ids.ndim != 2 or not topk_ids.size(1) or topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer [tokens, top_k] routing")
        ids = topk_ids.flatten().long()
        if ((ids < 0) | (ids >= num_experts)).any().item():
            raise ValueError("Invalid expert ID")
        local = num_experts // world
        sorted_ids, order = ids.sort(stable=True)
        counts = torch.bincount(sorted_ids // local, minlength=world)
        return local, order, counts, sorted_ids % local

    local, order, counts, ids = collectively(group, prepare, "routing")
    incoming = alltoall(counts, group)
    send, recv = tuple(counts.tolist()), tuple(incoming.tolist())
    received = alltoallv(ids, send, recv, group)

    # One host synchronization during planning, never in captured expert GEMMs.
    def indices(values):
        rows = values.argsort(stable=True)
        lengths = torch.bincount(values, minlength=local).tolist()
        return rows.split(lengths)

    rank = dist.get_rank(group)
    start = sum(recv[:rank])
    stop = start + recv[rank]
    mine = received[start:stop]
    remote = torch.cat((received[:start], received[stop:]))
    return DispatchPlan(group, *topk_ids.shape, local, order, received, send, recv, indices(received), indices(mine), indices(remote))


class CompressedExchange:
    def __init__(self, x, send, recv, group, precision):
        from ..kernels.tp.projection import pack_fp8

        if precision not in ("fp8", "mxfp8"):
            raise ValueError("Expected fp8 or mxfp8 transport")
        self.dtype = x.dtype
        self.transfers = [alltoallv(v, send, recv, group, async_op=True) for v in pack_fp8(x, mx=precision == "mxfp8")]

    def wait(self):
        from ..kernels.tp.projection import unpack_fp8

        data, scale = (t.wait() for t in self.transfers)
        return unpack_fp8(data, scale, self.dtype)


def _exchange(x, send, recv, group, precision):
    if precision is not None:
        return CompressedExchange(x, send, recv, group, precision)
    return alltoallv(x, send, recv, group, async_op=True)


def dispatch(x, plan, *, async_op=False, precision=None):
    transfer = _exchange(plan.pack(x), plan.send, plan.recv, plan.group, precision)
    return (transfer if async_op else transfer.wait()), plan


class PendingCombine:
    def __init__(self, transfer, plan, weights):
        self.transfer, self.plan, self.weights = transfer, plan, weights

    def wait(self):
        return self.plan.restore(self.transfer.wait(), self.weights)


def combine(expert_out, handle, topk_weights, *, async_op=False, precision=None):
    transfer = _exchange(expert_out, handle.recv, handle.send, handle.group, precision)
    pending = PendingCombine(transfer, handle, topk_weights)
    return pending if async_op else pending.wait()
