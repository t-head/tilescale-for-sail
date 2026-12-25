"""Rank-local BF16 weights for the V4 Flash query projection benchmarks."""

import math

import torch


def projection_weight(checkpoint_path, weight_key, rank, world, device):
    # DeepSeek-V4-Flash uses q_lora_rank=1024, 64 heads, and head_dim=512.
    hidden, total_width = 1024, 64 * 512
    width = total_width // world
    if checkpoint_path is None:
        rng = torch.Generator().manual_seed(140 + rank)
        return (torch.randn((width, hidden), generator=rng) / math.sqrt(hidden)).to(device=device, dtype=torch.bfloat16)

    from safetensors import safe_open

    start, stop = rank * width, (rank + 1) * width
    with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
        matrix = checkpoint.get_slice(f"{weight_key}.weight")
        if tuple(matrix.get_shape()) != (total_width, hidden):
            raise ValueError(f"{weight_key}.weight does not match the official V4 Flash shape")
        values = matrix[start:stop].float()
        scale_name = f"{weight_key}.scale"
        if scale_name in checkpoint.keys():
            block = 128
            scales = checkpoint.get_slice(scale_name)
            if tuple(scales.get_shape()) != (total_width // block, hidden // block) or width % block:
                raise ValueError("The checkpoint scale grid does not match the official 128x128 blocks")
            scales = scales[start // block : stop // block].float()
            values = (values.view(width // block, block, hidden // block, block) * scales[:, None, :, None]).view(width, hidden)
    return values.to(device=device, dtype=torch.bfloat16)
