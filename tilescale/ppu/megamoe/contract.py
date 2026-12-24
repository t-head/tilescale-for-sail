"""Tensor contract shared by MXFP4 routed expert implementations."""

import torch


def validate_inputs(config, device, x, ids, weights, l1, l2, taken, out, *, aligned):
    HIDDEN, TOPK = config.hidden, config.top_k
    t = x.shape[0]
    if t > config.capacity:
        raise ValueError("Input exceeds the collective bucket capacity")
    for key, buf, shape, dtype in (
        ("x", x, (t, HIDDEN), torch.bfloat16),
        ("ids", ids, (t, TOPK), torch.int64),
        ("weights", weights, (t, TOPK), torch.float32),
        ("out", out, (t, HIDDEN), torch.bfloat16),
    ):
        if buf.shape != shape or buf.dtype != dtype or buf.device != device or not buf.is_contiguous():
            raise ValueError(f"Invalid {key}, expected contiguous {shape} {dtype} on {device}")
    validate_experts(config, device, l1, l2, taken, aligned=aligned)
    return t


def validate_experts(config, device, l1, l2, taken, *, aligned):
    _, _, HIDDEN, INTERMEDIATE, EXPERTS, _ = config.kernel_dims
    for name, pair, n, k in (("1", l1, 2 * INTERMEDIATE, HIDDEN), ("2", l2, HIDDEN, INTERMEDIATE)):
        w, s = pair
        if (
            w.shape != (EXPERTS, n, k // 2)
            or w.dtype != torch.uint8
            or not w.is_contiguous()
            or s.shape != (EXPERTS, n, k // 64)
            or s.stride() != (n * k // 64, 1, n)
            or s.dtype != torch.uint16
            or w.device != device
            or s.device != device
        ):
            raise ValueError(f"Invalid RSInfer MXFP4 weight/scale layout for FC{name}")
        if aligned and (w.data_ptr() % 128 or s.data_ptr() % 16):
            raise ValueError(f"FC{name} requires 128-byte weight and 16-byte scale alignment for AIU")
    if taken is not None and (
        taken.shape != (EXPERTS,) or taken.dtype != torch.int32 or taken.device != device or not taken.is_contiguous()
    ):
        raise ValueError("Invalid EPLB counter tensor")
