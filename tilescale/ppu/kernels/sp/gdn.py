"""Sequence-parallel gated delta rule via affine prefix composition."""

import torch
import torch.distributed as dist

from ...collectives import allgather


def gated_delta(q, k, v, log_decay, beta, group=None, *, initial=None):
    """Shards are consecutive in group order. q,k,v [B,H,S,D], gates [B,H,S].

    Each rank builds S_out = A @ S_in + B. Exchange only A and B and overlap
    communication with the local zero-state readout, then add the prefix correction.
    """
    if q.shape != k.shape or q.shape[:-1] != v.shape[:-1] or log_decay.shape != q.shape[:-1] or beta.shape != log_decay.shape:
        raise ValueError("Incompatible gated delta shapes")
    d = k.size(-1)
    identity = torch.eye(d, device=k.device).expand(*k.shape[:2], d, d)
    a = identity
    b = torch.zeros((*k.shape[:2], d, v.size(-1)), device=k.device, dtype=torch.float32)
    rows, offsets = [], []
    for i in range(q.size(2)):
        key = k[:, :, i].float().unsqueeze(-1)
        update = key * beta[:, :, i, None, None].float()
        decay = log_decay[:, :, i, None, None].float().exp()
        kt = key.transpose(-1, -2)
        a = decay * (a - update @ (kt @ a))
        b = decay * (b - update @ (kt @ b)) + update @ v[:, :, i, None, :].float()
        rows.append(q[:, :, i, None, :].float() @ a)
        offsets.append(b)
    summaries = allgather(torch.cat((a, b), -1), group, async_op=True)
    if offsets:
        local = (q.float().unsqueeze(-2) @ torch.stack(offsets, dim=2)).squeeze(-2)
    state = torch.zeros_like(b) if initial is None else initial.float()
    for summary in summaries.wait()[: dist.get_rank(group)]:
        state = summary[..., :d] @ state + summary[..., d:]
    y = local + torch.cat(rows, dim=2) @ state if rows else v.float()
    return y.to(v.dtype), a @ state + b
