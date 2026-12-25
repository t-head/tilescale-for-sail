# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Lossless UE8M0 compression for the EP32 decode projections, before capture."""


def _compress(scales):
    import torch

    experts, planes, cols = scales.shape
    raw = scales.view(torch.uint8).view(experts, planes // 2, 2, cols * 2)
    lo, hi = map(int, torch.aminmax(raw))
    if hi - lo > 15:
        return None, 0
    delta = raw - lo
    codes = delta[:, :, 0] | (delta[:, :, 1] << 4)
    decoded = torch.stack(((codes & 15) + lo, (codes >> 4) + lo), dim=2)
    if not torch.equal(raw, decoded):
        raise RuntimeError("EP32 scale packing failed to round-trip")
    return codes.contiguous().view(torch.uint16), lo


def pack_scales(up, down):
    """Each projection has its own byte origin. The packed kernels require packed FC2."""
    packed_down, down_min = _compress(down)
    if packed_down is None:
        return up, down, 0
    packed_up, up_min = _compress(up)
    return up if packed_up is None else packed_up, packed_down, up_min | (down_min << 8)
