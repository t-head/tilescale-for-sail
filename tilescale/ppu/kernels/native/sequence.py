"""BF16 streaming attention and recurrent sequence parallelism on SAIL."""

import torch
import torch.distributed as dist

from ...collectives import allgather
from ._runtime import check, launch


def _check_qkv(q, k, v):
    b, h, s, d = q.shape
    if min(b, h, s, d) <= 0 or d > 128 or (b * h * s) * (d + 2) >= 2**31:
        raise ValueError("Expected nonempty [B,H,S,D] with D <= 128")
    check(q, (b, h, s, d))
    check(k, (b, h, k.size(2), d))
    check(v, k.shape)
    return b * h, s, d


def flash_decode(q, k, v, group=None):
    """Replicated queries and possibly uneven, empty KV shards. Exchange only softmax summaries."""
    heads, rows, d = _check_qkv(q, k, v)
    if heads * rows * (d + 2) * dist.get_world_size(group) >= 2**31:
        raise ValueError("Summary index overflow")
    part = q.new_empty((heads, rows, d + 2), dtype=torch.float32)
    launch("attention_step", q, k, v, part, heads, rows, k.size(2), d, 0, 1)
    parts = allgather(part, group)
    out = torch.empty_like(q)
    launch("attention_merge", parts, out, heads * rows, d, len(parts))
    return out


def ring_attention(q, k, v, group=None, *, causal=False):
    """Overlap each native online-softmax update with a nonblocking KV rotation."""
    heads, rows, d = _check_qkv(q, k, v)
    if q.shape != k.shape:
        raise ValueError("Ring requires equal query and KV shards")
    group = dist.group.WORLD if group is None else group
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    left, right = [dist.get_global_rank(group, (rank + i) % world) for i in (-1, 1)]
    partial = q.new_empty((heads, rows, d + 2), dtype=torch.float32)
    kv = torch.stack((k, v))
    scratch = torch.empty_like(kv)
    for step in range(world):
        if step + 1 < world:
            requests = dist.batch_isend_irecv([dist.P2POp(dist.isend, kv, right, group), dist.P2POp(dist.irecv, scratch, left, group)])
        if not causal or step <= rank:
            launch("attention_step", q, kv[0], kv[1], partial, heads, rows, rows, d, int(causal and step == 0), int(step == 0))
        if step + 1 < world:
            for work in requests:
                work.wait()
            kv, scratch = scratch, kv
    out = torch.empty_like(q)
    launch("attention_merge", partial, out, heads * rows, d, 1)
    return out


def gated_delta(q, k, v, log_decay, beta, group=None, *, initial=None):
    """Pass the final FP32 state down the rank chain. Suitable for memory-limited decoding."""
    b, h, s, d = q.shape
    width = v.size(-1)
    if min(b, h, s, d, width) <= 0 or d > 128 or b * h > 65535 or b * h * d * width >= 2**31:
        raise ValueError("Invalid recurrent dimensions")
    check(q, (b, h, s, d))
    check(k, q.shape)
    check(v, (b, h, s, width))
    for gate in (log_decay, beta):
        check(gate, (b, h, s), torch.float32)
    shape = (b, h, d, width)
    if initial is not None:
        check(initial, shape, torch.float32)
    group = dist.group.WORLD if group is None else group
    rank = dist.get_rank(group)
    state = torch.zeros(shape, device=q.device, dtype=torch.float32) if initial is None else initial.clone()
    if rank:
        dist.irecv(state, src=dist.get_global_rank(group, rank - 1), group=group).wait()
    out = torch.empty_like(v)
    launch("gated_delta_step", q, k, v, log_decay, beta, state, out, b * h, s, d, width)
    if rank + 1 < dist.get_world_size(group):
        dist.isend(state, dst=dist.get_global_rank(group, rank + 1), group=group).wait()
    return out, state
