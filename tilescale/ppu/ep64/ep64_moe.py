"""Unified EP64 W4A8 Decode MegaMoE runtime for DeepSeek-V4.1-Flash (DS 1017) on 64x PPU 1.5.

Wraps ``DecodeEp64W4A8Workspace`` (MNNVL-64 VMM FABRIC symmetric window + V10 TileScale kernels)
with the same lifecycle and pinned-cache contract as ``TileScaleEp8W4A8MegaMoE``:
  - Graph capacity defaults to 512 rows per rank. Main Verify accepts up to 1280.
  - Larger eager calls use lockstep chunks without replacing pinned decode buffers.
  - Philox scheduling is opt-in for E448 Verify. Capture requires a common
    max_tokens_global on every rank.
  - Supports uniform EP64 (``E=384`` [6/rank], ``E=448`` [7/rank], ``E=512`` [8/rank]) AND
    non-uniform mixed EPLB (e.g. ``E=416`` [32 ranks x 7 + 32 ranks x 6]) via the 512-entry LUT.
  - All MNNVL-64 VMM FABRIC handles are released deterministically in ``close()`` / ``destroy()``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist

from .ep64_decode import (
    H,
    HIGH_T_MAX,
    I,
    MAIN_VERIFY_T_MAX,
    MTP_T_MAX,
    R,
    TOPK,
    TWO_I,
    DecodeEp64W4A8Workspace,
)
from . import _check_e448_layout
from .ep64_policy import Ep64RegimePolicy, ep64_e448_schedule, philox_policy, select_ep64_regime

DEFAULT_EP64_DECODE_MAX_TOKENS = HIGH_T_MAX  # 512 (caller may pass up to MAIN_VERIFY_T_MAX=1280 or MTP_T_MAX=1536)


def _env_uniform_batch() -> bool | None:
    raw = os.environ.get("RSINFER_EP64_W4A8_UNIFORM_BATCH", "").strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    return None


class TileScaleEp64W4A8MegaMoE:
    """Process-reusable EP64 W4A8 MegaMoE runtime for DS 1017 (main ``E=384..512, K=6`` & MTP ``E=128, K<=4``)."""

    def __init__(
        self,
        device: torch.device,
        ep_rank: int,
        ep_group: Any = None,
        *,
        experts_per_rank: Sequence[int] | int = 6,
        topk: int = TOPK,
        decode_max_tokens: int = DEFAULT_EP64_DECODE_MAX_TOKENS,
        philox: bool = False,
    ) -> None:
        self.topk = int(topk)
        if not (1 <= self.topk <= TOPK):
            raise ValueError(f"EP64 topk must be in [1, {TOPK}], got {self.topk}")
        max_cap = MTP_T_MAX if self.topk <= 4 else MAIN_VERIFY_T_MAX
        if not (16 <= decode_max_tokens <= max_cap):
            raise ValueError(f"decode_max_tokens must be in [16, {max_cap}] for topk={self.topk}, got {decode_max_tokens}")
        self.device = torch.device(device)
        self.rank = int(ep_rank)
        self.group = ep_group
        self.decode_max_tokens = int(decode_max_tokens)
        # Packed maxima change the descriptor exchanged by peers. Resolve
        # the mode collectively once, before the workspace or any graph.
        layout = (experts_per_rank,) * R if isinstance(experts_per_rank, int) else tuple(experts_per_rank)
        self.philox = philox
        if self.topk == TOPK and layout == (7,) * R:
            _check_e448_layout(self.group, 8, self.philox, self.decode_max_tokens)
        elif philox:
            raise ValueError("Philox Verify requires E448 with seven experts per rank and topk six")
        self._decode_ws = DecodeEp64W4A8Workspace(
            self.device,
            ep_rank=self.rank,
            ep_group=self.group,
            experts_per_rank=experts_per_rank,
            topk=self.topk,
            max_tokens=self.decode_max_tokens,
        )
        self.experts_per_rank = self._decode_ws.experts_per_rank
        self.e_local = self._decode_ws.e_local
        self.e_phys_total = self._decode_ws.e_phys_total
        self._empty_x = torch.empty((0, H), dtype=torch.bfloat16, device=self.device)
        self._empty_idx = torch.empty((0, self.topk), dtype=torch.int64, device=self.device)
        self._empty_w = torch.empty((0, self.topk), dtype=torch.float32, device=self.device)
        self._closed = False

    def _resolve_policy(
        self,
        t_pol: int,
        *,
        uniform_batch: bool,
        policy: Ep64RegimePolicy | None,
    ) -> Ep64RegimePolicy:
        if policy is not None:
            return policy
        if self.philox:
            return philox_policy(t_pol)
        env_u = _env_uniform_batch()
        use_uniform = uniform_batch if env_u is None else env_u
        base = select_ep64_regime(
            t_pol,
            uniform_batch=use_uniform,
            e_local=self.e_local,
            topk=self.topk,
        )

        # Supplying a profile or opting in after EPLB enables the device-side FC1 choice.
        if (
            self.topk == 6
            and self.experts_per_rank == (7,) * R
            and t_pol == 512
            and not use_uniform
            and (
                os.environ.get("RSINFER_EP64_FC1_WAVES") == "1"
                or (os.environ.get("RSINFER_EP64_SPREAD_INITIAL") == "1" and os.environ.get("RSINFER_EP64_SKEW_PROFILE"))
            )
        ):
            return ep64_e448_schedule(
                base,
                t_pol,
                use_uniform,
                profiled=True,
                pipeline=os.environ.get("RSINFER_EP64_PIPELINE") == "1",
                fc2_stream=os.environ.get("RSINFER_EP64_FC2_STREAM") == "1",
                mid_stream=os.environ.get("RSINFER_EP64_MID_STREAM") == "1",
            )
        if self.topk == 6 and self.experts_per_rank == (7,) * R and os.environ.get("RSINFER_EP64_SPREAD_INITIAL") == "1":
            return ep64_e448_schedule(base, t_pol, use_uniform)
        return base

    def __call__(self, x, ids, weights, l1, l2, taken, out, **options):
        """Same packed-projection contract as the other routed plans."""
        if len(l1) != 3 or len(l2) != 3:
            raise ValueError("EP64 W4A8 requires 3 entries per packed projection")
        # Reject incompatible buffers before exposing raw pointers to V5.
        t, e = x.shape[0], self._decode_ws.e_local
        device = self._empty_x.device

        def check(v, shape, dtype):
            if v.device != device or v.dtype != dtype or v.shape != shape or not v.is_contiguous():
                raise ValueError(f"Expected contiguous {dtype} {shape} on {device}")

        check(x, (t, H), torch.bfloat16)
        check(out, (t, H), torch.bfloat16)
        check(ids, (t, self.topk), torch.int64)
        check(weights, (t, self.topk), torch.float32)
        if taken is not None:
            check(taken, (e,), torch.int32)
        for (data, scale, _), n, k in ((l1, TWO_I, H), (l2, H, I)):
            check(data, (e * n * k // 256, 128), torch.uint8)
            check(scale, (e, n // 256, k // 128, 8, 8, 4), torch.uint32)
        return self.forward_routed(x, ids, weights, *l1, *l2, taken=taken, out=out, **options)

    def forward_routed(
        self,
        x: torch.Tensor,
        phys_idx: torch.Tensor,
        weights: torch.Tensor,
        b1_u8: torch.Tensor,
        ws1_u32: torch.Tensor,
        inv_scale13: float,
        b2_u8: torch.Tensor,
        ws2_u32: torch.Tensor,
        inv_scale2: float,
        *,
        shared_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        overlap_shared: bool = True,
        swiglu_limit: float = 10.0,
        taken: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        max_tokens_global: int | None = None,
        uniform_batch: bool = False,
        policy: Ep64RegimePolicy | None = None,
    ) -> torch.Tensor:
        """Routed dispatch entry accepting pre-computed physical expert IDs and weights."""
        if self._closed:
            raise RuntimeError("TileScaleEp64W4A8MegaMoE workspace has been closed")
        t = int(x.shape[0])
        capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if capturing:
            if self.philox and policy is None and (max_tokens_global is None or not t <= max_tokens_global <= self.decode_max_tokens):
                raise ValueError("Philox graph capture requires a common max_tokens_global within capacity")
            if t > self.decode_max_tokens:
                raise RuntimeError(f"EP64 CUDA Graph capture requires T <= {self.decode_max_tokens}, got T={t}")
            max_t = max(t, int(max_tokens_global) if max_tokens_global is not None else t)
            pol = self._resolve_policy(max_t, uniform_batch=uniform_batch, policy=policy)
            return self._decode_ws.forward_routed(
                x,
                phys_idx,
                weights,
                b1_u8,
                ws1_u32,
                inv_scale13,
                b2_u8,
                ws2_u32,
                inv_scale2,
                shared_fn=shared_fn,
                overlap_shared=overlap_shared,
                swiglu_limit=swiglu_limit,
                taken=taken,
                out=out,
                policy=pol,
            )

        if max_tokens_global is not None:
            max_t = max(int(max_tokens_global), t)
        else:
            t_max = torch.tensor([t], dtype=torch.int64, device=self.device)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=self.group)
            max_t = int(t_max.item())

        if max_t == 0:
            if out is None:
                return torch.empty((0, H), dtype=torch.bfloat16, device=self.device)
            return out

        chunk = self.decode_max_tokens
        if max_t <= chunk:
            pol = self._resolve_policy(max_t, uniform_batch=uniform_batch, policy=policy)
            return self._decode_ws.forward_routed(
                x,
                phys_idx,
                weights,
                b1_u8,
                ws1_u32,
                inv_scale13,
                b2_u8,
                ws2_u32,
                inv_scale2,
                shared_fn=shared_fn,
                overlap_shared=overlap_shared,
                swiglu_limit=swiglu_limit,
                taken=taken,
                out=out,
                policy=pol,
            )

        if out is None:
            out = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
        for s in range(0, max_t, chunk):
            chunk_max = min(chunk, max_t - s)
            pol = self._resolve_policy(chunk_max, uniform_batch=uniform_batch, policy=policy)
            e = min(s + chunk, t)
            if s < e:
                out_slice = out[s:e]
                res = self._decode_ws.forward_routed(
                    x[s:e],
                    phys_idx[s:e],
                    weights[s:e],
                    b1_u8,
                    ws1_u32,
                    inv_scale13,
                    b2_u8,
                    ws2_u32,
                    inv_scale2,
                    shared_fn=shared_fn,
                    overlap_shared=overlap_shared,
                    swiglu_limit=swiglu_limit,
                    taken=taken,
                    out=out_slice,
                    policy=pol,
                )
                if res is not out_slice:
                    out_slice.copy_(res)
            else:
                self._decode_ws.forward_routed(
                    self._empty_x,
                    self._empty_idx,
                    self._empty_w,
                    b1_u8,
                    ws1_u32,
                    inv_scale13,
                    b2_u8,
                    ws2_u32,
                    inv_scale2,
                    shared_fn=None,
                    overlap_shared=False,
                    swiglu_limit=swiglu_limit,
                    taken=taken,
                    out=None,
                    policy=pol,
                )
        return out

    def destroy(self) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._decode_ws.close()


__all__ = [
    "DEFAULT_EP64_DECODE_MAX_TOKENS",
    "H",
    "I",
    "R",
    "TOPK",
    "TWO_I",
    "Ep64RegimePolicy",
    "TileScaleEp64W4A8MegaMoE",
    "select_ep64_regime",
]
