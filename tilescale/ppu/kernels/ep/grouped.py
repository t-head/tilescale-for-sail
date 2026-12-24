"""Pipeline expert GEMMs against remote dispatch and return traffic."""

import torch
import torch.distributed as dist

from ...collectives import allgather, alltoallv, combine, dispatch


def grouped_gemm(x, ids, weights, *, expert_rows=None):
    """One matrix per local expert, weights [experts, in, out]."""
    if x.ndim != 2 or weights.ndim != 3 or x.size(1) != weights.size(1) or len(ids) != len(x):
        raise ValueError("Invalid grouped GEMM shapes")
    # Dynamic nonzero has to synchronize the device. Use a fixed-shape
    # selection during capture, including experts that receive no tokens.
    if expert_rows is None and x.is_cuda and torch.cuda.is_current_stream_capturing():
        return torch.bmm(x.unsqueeze(1), weights.index_select(0, ids.long())).squeeze(1)
    output = x.new_empty((len(x), weights.size(2)))
    for index, weight in enumerate(weights.unbind()):
        rows = (ids == index).nonzero().flatten() if expert_rows is None else expert_rows[index]
        output.index_copy_(0, rows, x.index_select(0, rows) @ weight)
    return output


def allgather_grouped_gemm(x, ids, weights, group=None):
    """Gather local routes and activations while computing the local shard."""
    routes = allgather(ids, group, async_op=True)
    activations = allgather(x, group, async_op=True)
    rank = dist.get_rank(group)
    mine = grouped_gemm(x, ids, weights)
    xs, indices = activations.wait(), routes.wait()
    return torch.cat([mine if i == rank else grouped_gemm(a, j, weights) for i, (a, j) in enumerate(zip(xs, indices, strict=True))])


def _without(x, span):
    return torch.cat((x[: span.start], x[span.stop :]))


def _split(plan):
    # Exclude local traffic so its GEMM can overlap the network.
    rank = dist.get_rank(plan.group)
    start = sum(plan.recv[:rank])
    stop = start + plan.recv[rank]
    first = sum(plan.send[:rank])
    last = first + plan.send[rank]
    send, recv = list(plan.send), list(plan.recv)
    send[rank] = recv[rank] = 0
    return slice(start, stop), slice(first, last), send, recv


def dispatch_grouped_gemm(x, plan, weights, *, mode="throughput"):
    if len(weights) != plan.local_experts:
        raise ValueError("Unexpected local expert count")
    if mode == "latency":
        values, _ = dispatch(x, plan)
        return grouped_gemm(values, plan.expert_ids, weights, expert_rows=plan.expert_rows)
    if mode != "throughput":
        raise ValueError("Expected latency or throughput mode")
    local, origin, send, recv = _split(plan)
    pending = alltoallv(_without(plan.pack(x), origin), send, recv, plan.group, async_op=True)
    mine = grouped_gemm(x.index_select(0, plan.order[origin] // plan.top_k), plan.expert_ids[local], weights, expert_rows=plan.local_rows)
    other = grouped_gemm(pending.wait(), _without(plan.expert_ids, local), weights, expert_rows=plan.remote_rows)
    return torch.cat((other[: local.start], mine, other[local.start :]))


def grouped_gemm_combine(x, plan, weights, topk_weights, *, mode="throughput"):
    if len(weights) != plan.local_experts:
        raise ValueError("Unexpected local expert count")
    if mode == "latency":
        return combine(grouped_gemm(x, plan.expert_ids, weights, expert_rows=plan.expert_rows), plan, topk_weights)
    if mode != "throughput":
        raise ValueError("Expected latency or throughput mode")
    local, origin, send, recv = _split(plan)
    other = grouped_gemm(_without(x, local), _without(plan.expert_ids, local), weights, expert_rows=plan.remote_rows)
    pending = alltoallv(other, recv, send, plan.group, async_op=True)
    mine = grouped_gemm(x[local], plan.expert_ids[local], weights, expert_rows=plan.local_rows)
    returned = pending.wait()
    return plan.restore(torch.cat((returned[: origin.start], mine, returned[origin.start :])), topk_weights)
