"""Pure-Python concurrency policies for EP64 W4A8 and W4A4 Decode MegaMoE.

Kept free of ``tilelang`` imports so CPU unit tests and dispatch inspection can query
EP64 regime selection without loading TileLang/TVM libraries.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache


@dataclass(frozen=True)
class W4A4Policy:
    """The launch choices for a common EP64 token bound."""

    tile_rows: int
    dispatch_blocks: int
    gather_head: int
    unroll_fc1: bool
    unroll_fc2: bool
    projection_schedule: str
    register_fc1: bool


@lru_cache(maxsize=128, typed=True)
def w4a4_policy(tokens: int, *, shared: bool = False, projection_schedule: str = "serial") -> W4A4Policy:
    """Inspect the same W4A4 policy used at launch, without loading a device runtime."""
    if type(tokens) is not int or not 0 <= tokens <= 1536:
        raise ValueError("EP64 W4A4 requires a global token bound of 0..1536")
    if projection_schedule not in ("serial", "split", "overlap", "fold"):
        raise ValueError("Expected serial, split, overlap or fold")
    # Only BM128 has enough work to split the middle projection wave.
    schedule = projection_schedule if tokens >= 512 else "serial"
    bm = 32 if tokens <= 20 else 64 if tokens <= 48 else 128
    rotate = bm == 64 or tokens > 64
    return W4A4Policy(
        tile_rows=bm,
        dispatch_blocks=48 if tokens <= 48 else 16 if tokens <= 64 else 88,
        gather_head=4 if not shared and tokens >= 256 and schedule == "serial" else 0,
        unroll_fc1=rotate and tokens <= 512,
        unroll_fc2=rotate,
        projection_schedule=schedule,
        register_fc1=schedule == "serial" and tokens in (512, 1024),
    )


@dataclass(frozen=True)
class Ep64RegimePolicy:
    """Range-generalized EP64 W4A8 Decode kernel policy."""

    name: str
    big_bm: int
    tail_bm: int
    fc2_big_bm: int
    fc2_tail_bm: int
    fc1_bn: int
    fc2_bn: int
    engine: str
    stages_l1: int
    stages_l2: int
    mb_l1: int
    mb_l2: int
    l2_weights: bool
    combine_fp8: bool
    dispatch_mode: str  # "pull" or "push"
    fc2_pipelined: bool = False  # K-Loop-Interleaved Persistent Scatter in FC2
    fast_flags: bool = False
    disp_lowt: bool = False  # V10: Zero-spin tiny-grid (1/5/9 CTA) SMEM-hist Dispatch for T<=32
    gath_cus: int = 39  # V10: Scaled Gather grid CUs (13 for small local_rows)
    midq_cus: int = 39  # V10: Scaled MidQ grid CUs (8 for small local_rows)
    comb_cus: int = 39  # V10: Scaled Combine grid CUs (8 for T<=8)
    shared_timing: str = "before_disp"  # "before_disp", "after_disp", "after_bar1", "before_bar2", "seq"
    disp_tok_ctas: int = 0  # V11: 0=auto (16 for T<=64, 64 for T<=320, 92/128 for T>320), else explicit
    gath_mb: int = 0  # V11: 0=auto (4 for pull, 8 for push), else explicit min_blocks for Gather
    fc1_tile_limit: int = 0  # Above this many wide tiles, use only the smaller FC1 queue.
    gather_head: int = 0  # Complete FC1 tiles made ready before the second gather.
    fc1_prefetch: bool = False  # Refill the next CTA job during SwiGLU.
    head_mb: int = 0
    fc2_stream: bool = False  # Prefetch the next job and issue prior BF16 rows ahead of MMA.
    mid_stream: bool = False  # Pack the FC1 BF16 intermediate before the lane exchange.
    fc2_short_rows: int = 32  # Limit MMA work on the last valid rows of a streamed FC2 job.
    short_m: int = 0  # Optional FC1 tail height within a full row block.
    compact_fc1: bool = False  # Specialize short expert tails inside FC1.
    route_amax: bool = False  # Send the exact BF16 absolute maximum with each pull descriptor.

    def fc1_flags(self, *, tail: bool, swiglu_limit: float) -> tuple[bool, bool, bool]:
        """Return prefetch, packed intermediate and compact M for this FC1 specialization."""
        bm = self.tail_bm if tail else self.big_bm
        prefetch = (
            self.fc1_prefetch
            and not self.l2_weights
            and self.fc1_bn == 256
            and self.stages_l1 == 3
            and (not tail or (self.mid_stream and bm == 160))
        )
        # The packed epilogue assumes a positive, normal FP32 clip limit.
        pack = prefetch and self.mid_stream and bm in ((160,) if tail else (128, 176)) and swiglu_limit >= 1.1754943508222875e-38
        return prefetch, pack, self.compact_fc1 and pack and self.engine == "prmt"


def _padded_rows(m: int, bm: int) -> int:
    return ((m + bm - 1) // bm) * bm if m > 0 else 0


@lru_cache(maxsize=128, typed=True)
def select_ep64_regime(
    t_tokens: int,
    *,
    dispatch_mode: str = "auto",
    combine_fp8: bool = False,
    fc2_pipelined: bool = True,
    uniform_batch: bool = False,
    shared_timing: str | None = None,
    e_local: int = 6,
    topk: int = 6,
) -> Ep64RegimePolicy:
    """Clean range-based concurrency policy (V11 — verified across 64x ZW-M890P).

    Separates per-rank token-count stages (``disp_lowt`` for ``t <= 32``, ``disp_tok_ctas``
    scaling ``16/64/92/128`` with ``t``, ``comb_cus`` for ``t <= 8``, ``gath_cus``/``midq_cus``
    and ``gath_mb`` scaling ``4/6/8`` with ``local_rows = t * topk``) from per-expert GEMM
    tiling ``m_e = (t * topk) // e_local`` (analytic padding-efficiency selection between
    ``BM=128/144/160`` at high ``m_e`` and ``BM=16/32/48/64`` FP4-MMA at low ``m_e``).
    Covers both 40L Main Verify (``E=384..512, K=6, T<=1280``) and 3L DSpark MTP
    (``E=128, K=4/3, T<=1536``) at PPU 1.5 hardware ceilings (418 TFLOP/s FC1, 254 GB/s MNNVL-64).
    """
    dm = "pull" if dispatch_mode == "auto" else dispatch_mode
    t_act = max(0, int(t_tokens))
    el = max(1, int(e_local))
    tk = max(1, int(topk))
    m_e = t_act if (tk == 6 and el == 6) else (t_act * tk) // el
    local_rows = t_act * tk
    use_disp_lowt = t_act <= 32
    gath_c = 13 if local_rows <= 48 else 39
    midq_c = 8 if local_rows <= 48 else 39
    comb_c = 8 if t_act <= 8 else 39
    disp_tc = 0 if use_disp_lowt else (16 if t_act <= 64 else (64 if t_act <= 256 else (92 if t_act <= 384 else 128)))
    gath_mb = 8 if local_rows >= 3072 else (6 if local_rows >= 1536 else 4)

    if m_e <= 8:
        sh_t = shared_timing if shared_timing is not None else "after_disp"
        return Ep64RegimePolicy(
            name="tiny",
            big_bm=16,
            tail_bm=16,
            fc2_big_bm=16,
            fc2_tail_bm=16,
            fc1_bn=256,
            fc2_bn=256,
            engine="fp4",
            stages_l1=3,
            stages_l2=3,
            mb_l1=4,
            mb_l2=4,
            l2_weights=False,
            combine_fp8=combine_fp8,
            dispatch_mode=dm,
            fc2_pipelined=False,
            disp_lowt=use_disp_lowt,
            gath_cus=gath_c,
            midq_cus=midq_c,
            comb_cus=comb_c,
            shared_timing=sh_t,
            disp_tok_ctas=disp_tc,
            gath_mb=gath_mb,
        )
    if m_e <= 16:
        sh_t = shared_timing if shared_timing is not None else ("after_disp" if t_act <= 8 else "before_disp")
        return Ep64RegimePolicy(
            name="very_low",
            big_bm=16,
            tail_bm=16,
            fc2_big_bm=16,
            fc2_tail_bm=16,
            fc1_bn=256,
            fc2_bn=256,
            engine="fp4",
            stages_l1=3,
            stages_l2=3,
            mb_l1=4,
            mb_l2=4,
            l2_weights=False,
            combine_fp8=combine_fp8,
            dispatch_mode=dm,
            fc2_pipelined=False,
            disp_lowt=use_disp_lowt,
            gath_cus=gath_c,
            midq_cus=midq_c,
            comb_cus=comb_c,
            shared_timing=sh_t,
            disp_tok_ctas=disp_tc,
            gath_mb=gath_mb,
        )
    if m_e <= 32:
        sh_t = shared_timing if shared_timing is not None else "before_disp"
        return Ep64RegimePolicy(
            name="ultra_low",
            big_bm=32,
            tail_bm=32,
            fc2_big_bm=32,
            fc2_tail_bm=32,
            fc1_bn=256,
            fc2_bn=256,
            engine="fp4",
            stages_l1=3,
            stages_l2=3,
            mb_l1=4,
            mb_l2=4,
            l2_weights=False,
            combine_fp8=combine_fp8,
            dispatch_mode=dm,
            fc2_pipelined=False,
            disp_lowt=use_disp_lowt,
            gath_cus=gath_c,
            midq_cus=midq_c,
            comb_cus=comb_c,
            shared_timing=sh_t,
            disp_tok_ctas=disp_tc,
            gath_mb=gath_mb,
        )
    if m_e <= 48:
        tbm = 48 if uniform_batch else 32
        sh_t = shared_timing if shared_timing is not None else "before_disp"
        return Ep64RegimePolicy(
            name="low_mid",
            big_bm=48,
            tail_bm=tbm,
            fc2_big_bm=48,
            fc2_tail_bm=tbm,
            fc1_bn=256,
            fc2_bn=256,
            engine="fp4",
            stages_l1=3,
            stages_l2=3,
            mb_l1=3,
            mb_l2=3,
            l2_weights=False,
            combine_fp8=combine_fp8,
            dispatch_mode=dm,
            fc2_pipelined=False,
            disp_lowt=use_disp_lowt,
            gath_cus=gath_c,
            midq_cus=midq_c,
            comb_cus=comb_c,
            shared_timing=sh_t,
            disp_tok_ctas=disp_tc,
            gath_mb=gath_mb,
        )
    if m_e <= 64:
        tbm = 64 if uniform_batch else 32
        sh_t = shared_timing if shared_timing is not None else "before_disp"
        return Ep64RegimePolicy(
            name="low",
            big_bm=64,
            tail_bm=tbm,
            fc2_big_bm=64,
            fc2_tail_bm=tbm,
            fc1_bn=256,
            fc2_bn=256,
            engine="fp4",
            stages_l1=2,
            stages_l2=2 if fc2_pipelined else 3,
            mb_l1=3,
            mb_l2=2,
            l2_weights=False,
            combine_fp8=combine_fp8,
            dispatch_mode=dm,
            fc2_pipelined=fc2_pipelined,
            disp_lowt=use_disp_lowt,
            gath_cus=gath_c,
            midq_cus=midq_c,
            comb_cus=comb_c,
            shared_timing=sh_t,
            disp_tok_ctas=disp_tc,
            gath_mb=gath_mb,
        )
    if m_e <= 160:
        use_160 = (m_e > 128) and (_padded_rows(m_e, 160) <= _padded_rows(m_e, 128))
        bm1 = 160 if use_160 else 128
        bm2 = 160 if (use_160 and fc2_pipelined) else 128
        tbm1 = bm1 if uniform_batch else 64
        tbm2 = bm2 if uniform_batch else 64
        sh_t = shared_timing if shared_timing is not None else "after_disp"
        return Ep64RegimePolicy(
            name="medium",
            big_bm=bm1,
            tail_bm=tbm1,
            fc2_big_bm=bm2,
            fc2_tail_bm=tbm2,
            fc1_bn=256,
            fc2_bn=256,
            engine="prmt",
            stages_l1=3,
            stages_l2=2 if fc2_pipelined else 3,
            mb_l1=2,
            mb_l2=2,
            l2_weights=False,
            combine_fp8=combine_fp8,
            dispatch_mode=dm,
            fc2_pipelined=fc2_pipelined,
            disp_lowt=use_disp_lowt,
            gath_cus=gath_c,
            midq_cus=midq_c,
            comb_cus=comb_c,
            shared_timing=sh_t,
            disp_tok_ctas=disp_tc,
            gath_mb=gath_mb,
        )
    if m_e <= 320:
        use_160 = _padded_rows(m_e, 160) <= _padded_rows(m_e, 128)
        bm1 = 160 if use_160 else 128
        tbm1 = bm1 if uniform_batch else (128 if use_160 else 64)
        tbm2 = 128 if (uniform_batch or use_160) else 64
        sh_t = shared_timing if shared_timing is not None else "before_disp"
        return Ep64RegimePolicy(
            name="high_mid",
            big_bm=bm1,
            tail_bm=tbm1,
            fc2_big_bm=128,
            fc2_tail_bm=tbm2,
            fc1_bn=256,
            fc2_bn=256,
            engine="prmt",
            stages_l1=3,
            stages_l2=2 if fc2_pipelined else 3,
            mb_l1=2,
            mb_l2=2,
            l2_weights=False,
            combine_fp8=combine_fp8,
            dispatch_mode=dm,
            fc2_pipelined=fc2_pipelined,
            disp_lowt=use_disp_lowt,
            gath_cus=gath_c,
            midq_cus=midq_c,
            comb_cus=comb_c,
            shared_timing=sh_t,
            disp_tok_ctas=disp_tc,
            gath_mb=gath_mb,
        )
    pad160 = _padded_rows(m_e, 160)
    pad128 = _padded_rows(m_e, 128)
    use_fc1_160 = pad160 * 100 <= pad128 * (105 if m_e >= 1200 else 100)
    bm1 = 160 if use_fc1_160 else 128
    if fc2_pipelined:
        if m_e >= 1200:
            bm2 = 144
        elif m_e >= 900 and pad160 <= _padded_rows(m_e, 144):
            bm2 = 160
        else:
            bm2 = 128
    else:
        bm2 = 176
    sh_t = shared_timing if shared_timing is not None else "before_disp"
    return Ep64RegimePolicy(
        name="high",
        big_bm=bm1,
        tail_bm=bm1,
        fc2_big_bm=bm2,
        fc2_tail_bm=bm2,
        fc1_bn=256,
        fc2_bn=256,
        engine="prmt",
        stages_l1=3,
        stages_l2=2,
        mb_l1=2,
        mb_l2=2,
        l2_weights=False,
        combine_fp8=combine_fp8,
        dispatch_mode=dm,
        fc2_pipelined=fc2_pipelined,
        disp_lowt=use_disp_lowt,
        gath_cus=gath_c,
        midq_cus=midq_c,
        comb_cus=comb_c,
        shared_timing=sh_t,
        disp_tok_ctas=disp_tc,
        gath_mb=gath_mb,
    )


@lru_cache(maxsize=128, typed=True)
def philox_policy(tokens: int) -> Ep64RegimePolicy:
    """DS1017 Verify, physical Philox routing, 64 ranks x seven experts.

    Pass the same graph bucket on every rank. Decisions depend only on its
    size, never on a token's gate value or a rank's realized expert counts.
    """
    base = select_ep64_regime(tokens, uniform_batch=True, e_local=7, topk=6)
    if tokens in (32, 64):
        # Overloaded experts otherwise start a second tile in both projections.
        bm, blocks = (48, 3) if tokens == 32 else (80, 2)
        return replace(
            base,
            big_bm=bm,
            tail_bm=bm,
            fc2_big_bm=bm,
            fc2_tail_bm=bm,
            mb_l1=blocks,
            mb_l2=blocks,
            fc2_pipelined=False,
            shared_timing="after_disp" if tokens == 32 else "before_disp",
        )
    if tokens == 128:
        # One tile covers up to 160 arrivals, including the observed 146-row tail.
        return replace(
            base,
            big_bm=160,
            tail_bm=160,
            fc2_big_bm=160,
            fc2_tail_bm=160,
            shared_timing="before_disp",
            route_amax=True,
            gath_mb=3,
        )
    if tokens == 256:
        # Most experts need two tiles at either 128 or 176 rows. A 96-row
        # second pass skips unused A loads and MMA without another launch.
        return replace(
            base,
            fc1_prefetch=True,
            mid_stream=True,
            compact_fc1=True,
            short_m=96,
            fc2_stream=True,
            fc2_short_rows=96,
        )
    if tokens in (512, 1024):
        # Keep the second gather concurrent even on ranks with >39 tiles.
        # Four row tiles x 18 column tiles fill 72 of 78 resident CTAs.
        # FC2 uses an independent grid and short-M register budget.
        fc2_bm, short_rows = (160, 32) if tokens == 512 else (144, 64)
        return replace(
            base,
            big_bm=176,
            tail_bm=176,
            gather_head=4 if tokens == 1024 else 8,
            fc2_big_bm=fc2_bm,
            fc2_tail_bm=fc2_bm,
            fc2_short_rows=short_rows,
            gath_mb=3,
            head_mb=3,
            shared_timing="after_disp",
            fc1_prefetch=True,
            fc2_stream=True,
            mid_stream=True,
            compact_fc1=True,
            route_amax=True,
        )
    return base


def ep64_e448_schedule(
    base: Ep64RegimePolicy,
    t: int,
    uniform_batch: bool,
    *,
    profiled: bool = False,
    pipeline: bool = False,
    fc2_stream: bool = False,
    mid_stream: bool = False,
) -> Ep64RegimePolicy:
    """For the E448 initial placement, full-load slots have T rows, replicated slots T/2."""
    if profiled and not uniform_batch and t == 512:
        # 39 CUs, two CTAs per CU and 18 column tiles per row block.
        limit = (5 * 39 * base.mb_l1) // (4608 // base.fc1_bn)
        plan = replace(base, big_bm=176, tail_bm=160, fc1_tile_limit=limit)
        if pipeline:
            return replace(
                plan,
                gather_head=8,
                gath_mb=3,
                fc1_prefetch=True,
                head_mb=4,
                shared_timing="after_disp",
                fc2_stream=fc2_stream,
                mid_stream=fc2_stream and mid_stream,
            )
        return plan
    if uniform_batch and t == 32:
        return replace(base, shared_timing="after_disp")
    if uniform_batch and t == 512:
        # Both 512 and 256 are exact multiples of 128.
        return replace(base, big_bm=128, tail_bm=128)
    if uniform_batch and t == 128:
        return replace(base, shared_timing="before_disp")
    return base


__all__ = [
    "W4A4Policy",
    "w4a4_policy",
    "Ep64RegimePolicy",
    "select_ep64_regime",
    "philox_policy",
]
