"""Pipelined row-parallel projections and compressed activation exchange."""

import torch

from ...collectives import allreduce, allgather


def gemm_allreduce(x, weight, group=None, *, chunks=2, residual=None, scale=None, eps=1e-6):
    """Launch reduction of chunk i before GEMM i+1. Return (normalized, residual) for the fused epilogue."""
    if chunks <= 0 or (residual is None) != (scale is None):
        raise ValueError("Positive chunks and paired residual/scale required")
    if residual is not None and (residual.shape != (len(x), weight.size(1)) or scale.shape != (weight.size(1),)):
        raise ValueError("Invalid residual or RMSNorm scale shape")
    outputs, updated = [], []
    pending = None

    def finish(work, start):
        y = work.wait()
        if residual is not None:
            y = y + residual[start : start + len(y)]
            updated.append(y)
            z = y.float()
            y = (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps) * scale).to(y.dtype)
        outputs.append(y)

    start = 0
    for part in x.chunk(chunks):
        current = allreduce(part @ weight, group, inplace=True, async_op=True)
        if pending is not None:
            finish(*pending)
        pending = current, start
        start += len(part)
    finish(*pending)
    return torch.cat(outputs) if residual is None else (torch.cat(outputs), torch.cat(updated))


def pack_fp8(x, *, mx=False):
    """E4M3 activation payload with rowwise FP32 or block-32 E8M0 scale bytes."""
    if x.ndim != 2 or x.size(1) == 0 or (mx and x.size(1) % 32):
        raise ValueError("MXFP8 needs whole 32-channel blocks")
    values = x.float().unflatten(1, (-1, 32 if mx else x.size(1)))
    scale = values.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448
    if mx:
        exponent = scale.log2().ceil().clamp(-127, 127)
        scale = exponent.exp2()
        metadata = (exponent + 127).byte()
    else:
        metadata = scale
    payload = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return payload, metadata


def unpack_fp8(payload, metadata, dtype):
    scale = (metadata.float() - 127).exp2() if metadata.dtype == torch.uint8 else metadata
    values = payload.view(torch.float8_e4m3fn).float() * scale
    return values.flatten(-2).to(dtype)


def fp8_allgather_gemm(x, weight, group=None, *, mx=False, chunks=2):
    """Exchange packed bytes and scale metadata. Overlap the next shard with dequantization and GEMM."""
    outputs, pending = [], None

    def project(pair):
        packed, scales = pair
        return unpack_fp8(packed.wait(), scales.wait(), weight.dtype) @ weight

    for part in x.chunk(chunks):
        pair = tuple(allgather(t, group, async_op=True) for t in pack_fp8(part, mx=mx))
        if pending is not None:
            outputs.append(project(pending))
        pending = pair
    outputs.append(project(pending))
    return torch.cat(outputs, dim=1).flatten(0, 1)
