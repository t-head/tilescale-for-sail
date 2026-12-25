"""Unified zero-bloat V5 weight packing for DeepSeek-V4.1-Flash EP64 W4A8 MegaMoE on PPU 1.5.

Packs MXFP4 weights (E2M1 packed uint8 + UE8M0 block-32 scales) into ONE unified
``BN=256, BK=128`` AIU 2D DMA layout (``dim 0 = E_local``, 0% padding, 0% scale bloat,
fixed ``shift=4`` -> ``inv_scale=0.0625``) used by EP64 Decode:

  - ``wp``: ``[E, N // 256, K // 128, 2_kh, 16_n16, 32_lane, 4_u32]`` uint32
      Exact byte size = ``E * N * (K // 2)`` (0% padding!).
      Each ``(e, bn, bk128)`` slice is ``16,384 B`` = one contiguous ``128 x 128 B``
      hardware AIU 2D linear DMA tile (``ppu.cp.async.aiu.bulk.tensor...rt.padz.linear.b8``).
  - ``ws``: ``[E, N // 256, K // 128, 8_nw8, 8_g, 4_u32]`` uint32
      Exact byte size = ``E * N * (K // 32)`` (0% bloat!).
      Each ``(e, bn, bk128, nw8, g)`` slice is ``16 B`` = one coalesced ``ld.global.cs.v4.u32``
      loading all 4 pre-biased UE8M0 scale words (``kh in {0,1}, sn in {0,1}``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

W4A8_V5_FIXED_SHIFT = 4
W4A8_V5_INV_SCALE = math.ldexp(1.0, -W4A8_V5_FIXED_SHIFT)  # 0.0625
MAX_E_PHYS = 512


@dataclass(frozen=True)
class PackedW4A8ExpertWeights:
    w13: torch.Tensor  # [E, 2I // 256, H // 128, 2, 16, 32, 4] uint32
    ws13: torch.Tensor  # [E, 2I // 256, H // 128, 8, 8, 4] uint32
    inv_scale13: float
    w2: torch.Tensor  # [E, H // 256, I // 128, 2, 16, 32, 4] uint32
    ws2: torch.Tensor  # [E, H // 256, I // 128, 8, 8, 4] uint32
    inv_scale2: float
    stripe_n: int = 256


def _scales_to_nk32(scales: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Normalize either ``[E, N, K // 32]`` u8 or WeightStore ``[E, K // 64, N, 2]`` u8 to ``[E, N, K // 32]`` u8."""
    if scales.ndim == 4:
        e, k64, n_dim, two = scales.shape
        assert k64 == k // 64 and n_dim == n and two == 2
        return scales.permute(0, 2, 1, 3).contiguous().reshape(e, n, k // 32)
    assert scales.ndim == 3 and scales.shape[1] == n and scales.shape[2] == k // 32
    return scales.contiguous()


def _interleave_gate_up_1by1(t: torch.Tensor) -> torch.Tensor:
    """Convert ``[E, 2 * I, ...]`` (``[gate; up]``) to 1-by-1 interleaved ``[E, 2 * I, ...]``."""
    e, two_i, cols = t.shape
    return t.reshape(e, 2, two_i // 2, cols).transpose(1, 2).contiguous().reshape(e, two_i, cols)


def pack_mxfp4_v5(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    *,
    fixed_shift: int | None = W4A8_V5_FIXED_SHIFT,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Pack ``[E, N, K // 2]`` u8 + ``[E, N, K // 32]`` u8 into unified V5 ``BN=256, BK=128`` layout.

    Returns ``(wp_u32, ws_u32, inv_scale)`` with zero padding and zero scale bloat.
    """
    assert w_u8.ndim == 3 and s_u8.ndim == 3
    e, n, k2 = w_u8.shape
    k = k2 * 2
    assert n % 256 == 0 and k % 128 == 0, f"V5 W4A8 requires N%256==0 and K%128==0, got ({n}, {k})"

    if fixed_shift is not None:
        shift = int(fixed_shift)
    else:
        min_s = int(s_u8.min().item())
        max_s = int(s_u8.max().item())
        shift = 0
        if min_s < 114:
            shift = 114 - min_s
        elif max_s > 140:
            shift = 140 - max_s
        if min_s + shift < 114 or max_s + shift > 140:
            shift = 127 - (min_s + max_s) // 2

    s_shifted = (s_u8.to(torch.int32) + shift).clamp(114, 140)
    s_bias = ((s_shifted - 114) << 2).to(torch.uint8)
    inv_scale = math.ldexp(1.0, -shift)

    # w_raw: [E, N//256, 16_n16, 2_hn, 8_g, K//128, 2_kh, 2_k32, 2_k16, 4_c4] uint16
    w_raw = w_u8.contiguous().view(torch.uint16).reshape(e, n // 256, 16, 2, 8, k // 128, 2, 2, 2, 4)
    wp = w_raw.permute(0, 1, 5, 6, 2, 4, 9, 7, 3, 8).contiguous().reshape(e, n // 256, k // 128, 2, 16, 32, 8).view(torch.uint32)

    # s_bias: [E, N//256, 8_nw8, 2_sn2, 2_hn, 8_g, K//128, 2_kh, 2_k32] uint8
    sc = s_bias.reshape(e, n // 256, 8, 2, 2, 8, k // 128, 2, 2)
    ws = (
        sc.permute(0, 1, 6, 2, 5, 7, 3, 8, 4)
        .contiguous()
        .reshape(e, n // 256, k // 128, 8, 8, 4, 4)
        .view(torch.uint32)
        .squeeze(-1)
        .contiguous()
    )
    return wp, ws, inv_scale


def pack_mxfp4_v5_to_store_shapes(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    *,
    fixed_shift: int = W4A8_V5_FIXED_SHIFT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack into exact ``WeightStore`` shapes ``(E, N, K // 2)`` u8 and ``(E, K // 64, N, 2)`` u8."""
    e, n, k2 = w_u8.shape
    k = k2 * 2
    wp, ws, _ = pack_mxfp4_v5(w_u8, s_u8, fixed_shift=fixed_shift)
    w_store = wp.view(torch.uint8).reshape(e, n, k2).contiguous()
    s_store = ws.view(torch.uint8).reshape(e, k // 64, n, 2).contiguous()
    return w_store, s_store


def view_v5_from_store_shapes(
    w_store: torch.Tensor,
    s_store: torch.Tensor,
    n: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy view of ``WeightStore`` ``w_store`` & ``s_store`` as V5 kernel inputs ``(B_u8_2d, ws_u32)``."""
    e = w_store.shape[0]
    b_u8 = w_store.reshape(-1).view(torch.uint8).reshape(e * (n // 256) * (k // 128) * 128, 128)
    ws_u32 = s_store.reshape(-1).view(torch.uint32).reshape(e, n // 256, k // 128, 8, 8, 4)
    return b_u8, ws_u32


def pack_expert_weights(
    w13: torch.Tensor,
    p13: torch.Tensor,
    w2: torch.Tensor,
    p2: torch.Tensor,
    *,
    w13_already_interleaved: bool = True,
    fixed_shift: int | None = W4A8_V5_FIXED_SHIFT,
) -> PackedW4A8ExpertWeights:
    """Pack routed expert weights for V5 EP64 W4A8 MegaMoE."""
    e, two_i, h2 = w13.shape
    h = h2 * 2
    inter = two_i // 2
    assert w2.shape == (e, h, inter // 2)

    s13 = _scales_to_nk32(p13, two_i, h)
    s2 = _scales_to_nk32(p2, h, inter)
    if not w13_already_interleaved:
        w13 = _interleave_gate_up_1by1(w13)
        s13 = _interleave_gate_up_1by1(s13)

    wp13, ws13, inv13 = pack_mxfp4_v5(w13, s13, fixed_shift=fixed_shift)
    wp2, ws2, inv2 = pack_mxfp4_v5(w2, s2, fixed_shift=fixed_shift)
    return PackedW4A8ExpertWeights(
        w13=wp13,
        ws13=ws13,
        inv_scale13=inv13,
        w2=wp2,
        ws2=ws2,
        inv_scale2=inv2,
        stripe_n=256,
    )


def build_eplb_rank_eloc_lut(
    experts_per_rank: Sequence[int] | int,
    ep_world: int = 64,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, int]:
    """Build packed uint32 LUT ``[MAX_E_PHYS]`` mapping ``pe -> (dst_rank << 8) | e_loc``.

    Supports both uniform EP64 (``E=384`` -> 6/rank, ``E=448`` -> 7/rank, ``E=512`` -> 8/rank)
    and non-uniform mixed EPLB (e.g. ``E=416`` -> 32 ranks x 7 + 32 ranks x 6), filling unused
    slots with sentinel ``0xFFFFFFFF``.
    """
    if isinstance(experts_per_rank, int):
        counts = [int(experts_per_rank)] * ep_world
    else:
        counts = [int(c) for c in experts_per_rank]
        if len(counts) != ep_world:
            raise ValueError(f"Expected {ep_world} per-rank expert counts, got {len(counts)}")
    e_total = sum(counts)
    if e_total > MAX_E_PHYS:
        raise ValueError(f"Total physical experts {e_total} exceeds MAX_E_PHYS={MAX_E_PHYS}")
    lut = [0xFFFFFFFF] * MAX_E_PHYS
    pe = 0
    for r, cnt in enumerate(counts):
        if not (0 <= cnt <= 255):
            raise ValueError(f"Per-rank expert count must be in [0, 255], got {cnt} on rank {r}")
        for el in range(cnt):
            lut[pe] = (r << 8) | el
            pe += 1
    t = torch.tensor(lut, dtype=torch.int64, device=device).to(torch.uint32)
    return t, e_total


def view_mxfp4_projection(w: torch.Tensor, sf: torch.Tensor, n: int, k: int, device: torch.device):
    """Zero-copy view of RSInfer's seven local MXFP4 experts for scaled T.gemm.

    Weight rows already interleave gate and up. SF uses two adjacent K32
    exponents per uint16 and a physical [expert, K64, row] layout.
    """
    if w.device != device or sf.device != device:
        raise ValueError("MXFP4 tensors must be on the workspace device")
    if w.dtype != torch.uint8 or w.shape != (7, n, k // 2) or not w.is_contiguous():
        raise ValueError(f"Expected packed uint8 weight [7, {n}, {k // 2}]")
    if sf.dtype != torch.uint16 or sf.shape != (7, n, k // 64) or sf.stride() != (n * (k // 64), 1, n):
        raise ValueError(f"Expected uint16 scale [7, {n}, {k // 64}] with row stride 1")
    if w.data_ptr() % 16 or sf.data_ptr() % 16:
        raise ValueError("MXFP4 weights and scales must be 16-byte aligned")
    return w.view(torch.int8).view(-1, k // 2), sf.transpose(1, 2).view(-1, n)
