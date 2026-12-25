"""Packed self-attention with unequal sequence lengths on each rank."""

import torch
import torch.distributed as dist

from ...collectives import allgather
from ...runtime.group import gather


class PackedAttention:
    """Each rank supplies its consecutive chunk of each sequence, in batch order."""

    def __init__(self, lengths, group=None, *, causal=True):
        self.group, self.causal = group, causal
        self.rank = dist.get_rank(group)
        self.lengths = gather(tuple(lengths), group)
        if not lengths or any(len(part) != len(lengths) or any(n < 0 for n in part) for part in self.lengths):
            raise ValueError("Require the same positive batch size and nonnegative lengths")
        self.capacity = max(map(sum, self.lengths))
        if not self.capacity:
            raise ValueError("At least one nonempty sequence is required")

    def __call__(self, q, k, v):
        if q.ndim != 3 or q.shape != k.shape or k.shape != v.shape or len(q) != sum(self.lengths[self.rank]):
            raise ValueError("Expected packed [tokens, heads, dim] Q/K/V matching local lengths")
        packed = k.new_zeros((2, self.capacity, *k.shape[1:]))
        packed[0, : len(k)].copy_(k)
        packed[1, : len(v)].copy_(v)
        parts = allgather(packed, self.group)
        chunks = [part[:, : sum(ns)].split(ns, dim=1) for part, ns in zip(parts, self.lengths, strict=True)]
        result = []
        for seq, query in enumerate(q.split(self.lengths[self.rank])):
            if not len(query):
                continue
            key, value = torch.cat([p[seq] for p in chunks], dim=1)
            mask = None
            if self.causal:
                offset = sum(ns[seq] for ns in self.lengths[: self.rank])
                mask = torch.arange(len(key), device=q.device) <= torch.arange(len(query), device=q.device)[:, None] + offset
            out = torch.nn.functional.scaled_dot_product_attention(
                query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1), attn_mask=mask
            )
            result.append(out.transpose(0, 1))
        return torch.cat(result) if result else q.new_empty(q.shape)
