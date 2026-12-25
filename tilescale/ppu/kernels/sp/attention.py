"""Context parallel attention on [batch, heads, local sequence, channels]."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ...collectives import allgather


def allgather_attention(q, k, v, group=None, *, causal=False):
    """Gather KV by head group and overlap the next exchange with SDPA."""

    def attend(query, work):
        keys, values = work.wait().permute(1, 2, 3, 0, 4, 5).flatten(3, 4).unbind()
        return F.scaled_dot_product_attention(query, keys, values, attn_mask=mask)

    mask = None
    if causal:
        rows = torch.arange(q.size(2), device=q.device) + dist.get_rank(group) * q.size(2)
        cols = torch.arange(k.size(2) * dist.get_world_size(group), device=k.device)
        mask = rows[:, None] >= cols
    pending, output = None, []
    for query, key, value in zip(q.chunk(2, 1), k.chunk(2, 1), v.chunk(2, 1), strict=True):
        work = allgather(torch.stack((key, value)), group, async_op=True)
        if pending is not None:
            output.append(attend(*pending))
        pending = query, work
    output.append(attend(*pending))
    return torch.cat(output, 1)


def ring_attention(q, k, v, group=None, *, causal=False):
    """Pass KV to the next rank while merging local softmax statistics in FP32."""
    p, rank = dist.get_world_size(group), dist.get_rank(group)
    group = dist.group.WORLD if group is None else group
    prev_rank = dist.get_global_rank(group, (rank - 1) % p)
    next_rank = dist.get_global_rank(group, (rank + 1) % p)
    kv = torch.stack((k, v))
    maximum = torch.full_like(q[..., :1], -torch.inf, dtype=torch.float32)
    mass, output = torch.zeros_like(maximum), torch.zeros_like(q, dtype=torch.float32)
    queries = q.float() * q.size(-1) ** -0.5
    for step in range(p):
        owner = (rank - step) % p
        if step + 1 < p:
            incoming = torch.empty_like(kv)
            requests = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, kv, next_rank, group),
                    dist.P2POp(dist.irecv, incoming, prev_rank, group),
                ]
            )
        if not causal or owner <= rank:
            scores = queries @ kv[0].float().transpose(-1, -2)
            if causal and owner == rank:
                mask = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
                scores.masked_fill_(mask, -torch.inf)
            new_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            rescale = (maximum - new_max).exp()
            prob = (scores - new_max).exp()
            output = output * rescale + prob @ kv[1].float()
            mass = mass * rescale + prob.sum(-1, keepdim=True)
            maximum = new_max
        if step + 1 < p:
            for req in requests:
                req.wait()
            kv = incoming
    return (output / mass).to(q.dtype)
