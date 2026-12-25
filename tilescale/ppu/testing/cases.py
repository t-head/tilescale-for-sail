"""Deterministic, independently computed global references for small distributed runs."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..collectives import dispatch_plan
from ..kernels.ep.grouped import allgather_grouped_gemm, dispatch_grouped_gemm, grouped_gemm_combine
from ..kernels.sp.attention import allgather_attention, ring_attention
from ..kernels.sp.gdn import gated_delta
from ..kernels.sp.ulysses import alltoall_o_gemm, qkv_gemm_alltoall
from ..kernels.tp.projection import fp8_allgather_gemm, gemm_allreduce


def cases(device, group=None, *, tokens=8, width=64, chunks=2, skew=False, empty=False, dtype=torch.float32):
    """Yield name, a rerunnable implementation, and an independent expected result."""
    p, r = dist.get_world_size(group), dist.get_rank(group)
    if tokens < 1 or width % 32 or width < 32:
        raise ValueError("Use positive tokens and a width divisible by 32")
    generator = torch.Generator().manual_seed(974)

    def rand(*shape):
        return (torch.randn(shape, generator=generator) * 0.125).to(device=device, dtype=dtype)

    def local(x):
        return x[r].contiguous()

    x, w = rand(p, tokens, width), rand(p, width, width)
    residual, norm = rand(tokens, width), rand(width)
    expected = (x.float() @ w.float()).sum(0).to(dtype)
    yield "gemm_ar", lambda: gemm_allreduce(local(x), local(w), group, chunks=chunks), expected
    skip = expected + residual
    yield (
        "gemm_ar_norm",
        lambda: gemm_allreduce(local(x), local(w), group, chunks=chunks, residual=residual, scale=norm),
        (F.rms_norm(skip.float(), (width,), norm.float(), 1e-6).to(dtype), skip),
    )
    for mx in (False, True):
        # Quantize the full reference before GEMM, without using the pack/unpack implementation.
        values = x.float().reshape(-1, 32 if mx else width)
        factor = values.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448
        if mx:
            factor = torch.pow(2.0, torch.ceil(torch.log2(factor)))
        quantized = (values / factor).clamp(-448, 448).to(torch.float8_e4m3fn)
        ref = (quantized.float() * factor).reshape(-1, width).to(dtype) @ local(w)
        yield (
            "mxfp8_ag_gemm" if mx else "fp8_ag_gemm",
            lambda mx=mx: fp8_allgather_gemm(local(x), local(w), group, mx=mx, chunks=chunks),
            ref,
        )

    idx = torch.arange(p * tokens, device=device).view(p, tokens) % 2
    weights = rand(p, 2, width, width)
    ref = torch.einsum("ti,tij->tj", x.flatten(0, 1), local(weights)[idx.flatten()])
    yield "ag_grouped_gemm", lambda: allgather_grouped_gemm(local(x), local(idx), local(weights), group), ref
    # Global routing is known on every rank. Derive receive order independently, including duplicate IDs.
    routes = torch.randint(2 * p, (p, tokens, 2), generator=generator).to(device)
    if skew:
        routes.zero_()
    counts = [0 if empty and rank == 0 else tokens for rank in range(p)]
    ids = local(routes)[: counts[r]]
    plan = dispatch_plan(ids, 2 * p, group)
    local_x = local(x)[: counts[r]]
    alpha = rand(tokens, 2)[: counts[r]]
    second = rand(p, 2, width, width)
    refs = []
    for source in range(p):
        for expert in range(2):
            rows = (routes[source, : counts[source]] == r * 2 + expert).nonzero()[:, 0]
            refs.append(x[source, rows] @ weights[r, expert])
    received = torch.cat(refs)
    first = torch.einsum("ti,tkij->tkj", local_x, weights.flatten(0, 1)[ids])
    projected = torch.einsum("tki,tkij->tkj", first, second.flatten(0, 1)[ids])
    combined = (projected.float() * alpha.float().unsqueeze(-1)).sum(1).to(dtype)
    for mode in ("throughput", "latency"):
        yield f"dispatch_gemm_{mode}", lambda mode=mode: dispatch_grouped_gemm(local_x, plan, local(weights), mode=mode), received
        yield f"gemm_combine_{mode}", lambda mode=mode: grouped_gemm_combine(received, plan, local(second), alpha, mode=mode), combined

    heads = p * 2
    channels = 16
    qkv_weight = rand(width, 3 * heads * channels)
    qkv = (x.flatten(0, 1) @ qkv_weight).view(1, p * tokens, 3, heads, channels).permute(2, 0, 3, 1, 4)
    shard = slice(r * tokens, (r + 1) * tokens)
    head_shard = slice(r * 2, (r + 1) * 2)
    yield "qkv_a2a", lambda: qkv_gemm_alltoall(local(x)[None], qkv_weight, heads, group), tuple(qkv[:, :, head_shard].unbind())
    out_weight = rand(heads * channels, width)
    yield (
        "a2a_o_gemm",
        lambda: alltoall_o_gemm(qkv[2, :, head_shard], out_weight, group, chunks=chunks),
        (qkv[2, :, :, shard].transpose(1, 2).flatten(2) @ out_weight),
    )

    q, k, v = (t[:, :2].contiguous() for t in qkv.unbind())
    q_s, k_s, v_s = (t[:, :, shard].contiguous() for t in (q, k, v))
    for causal in (False, True):
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)[:, :, shard]
        for name, fn in (("ag_attention", allgather_attention), ("ring_attention", ring_attention)):
            yield name + ("_causal" if causal else ""), lambda fn=fn, causal=causal: fn(q_s, k_s, v_s, group, causal=causal), ref

    keys = F.normalize(k.float(), dim=-1).to(dtype)
    log_decay = -rand(*q.shape[:-1]).abs()
    beta = rand(*q.shape[:-1]).sigmoid()
    initial = rand(1, 2, channels, channels).float()
    state, outputs = initial, []
    for i in range(shard.stop):
        key = keys[:, :, i, :, None].float()
        state = log_decay[:, :, i, None, None].float().exp() * state
        delta = v[:, :, i, None, :].float() - key.transpose(-2, -1) @ state
        state = state + beta[:, :, i, None, None].float() * (key @ delta)
        outputs.append(q[:, :, i, None, :].float() @ state)
    yield (
        "gdn",
        lambda: gated_delta(q_s, keys[:, :, shard], v_s, log_decay[..., shard], beta[..., shard], group, initial=initial),
        (torch.cat(outputs[shard], dim=2).to(dtype), state),
    )
