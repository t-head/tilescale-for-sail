"""Compile-time shapes and schedules. No accelerator imports or probing."""

from dataclasses import dataclass
from math import isfinite


# Validated SAIL symmetric-buffer ABI. Larger capacities must never enter
# the staged backend, whose scratch offsets are signed 32-bit indices.
PREFILL_BUCKETS = (140, 280, 1120, 4096, 8192, 32768)
PREFILL_CAPACITY = 32768


def ep64_mxfp4_max_rows(capacity):
    """Worst-case E448 skew, 64 sources, six routes each, seven local experts."""
    return ((64 * capacity * 6 + 127) // 128 + 6) * 128


@dataclass(frozen=True)
class MegaMoEConfig:
    """One collective per process group and graph bucket. Only Qwen4.5 routes logical IDs."""

    ep_size: int
    hidden: int
    intermediate: int
    num_experts: int
    top_k: int
    capacity: int
    mode: str = "routed"
    activation_clamp: float | None = 10.0
    ep64_activation_bits: int = 8
    ep64_philox: bool = False
    activation: str = "swiglu"
    ep32_row12s: bool = False

    def __post_init__(self):
        if type(self.ep64_activation_bits) is not int or self.ep64_activation_bits not in (4, 8):
            raise ValueError("activation_bits must be 4 or 8")
        if self.ep64_activation_bits == 4 and self.ep_size != 64:
            raise ValueError("ep64_activation_bits applies only to EP64")
        if type(self.ep64_philox) is not bool or (self.ep64_philox and (self.ep_size != 64 or self.ep64_activation_bits != 8)):
            raise ValueError("Philox Verify scheduling requires EP64 W4A8")
        dims = (self.ep_size, self.hidden, self.intermediate, self.num_experts, self.top_k, self.capacity)
        if any(type(v) is not int or v <= 0 for v in dims):
            raise ValueError("MegaMoE dimensions must be positive integers")
        if self.num_experts % self.ep_size or self.top_k > self.num_experts:
            raise ValueError("Physical experts must divide evenly across ranks and cover top_k")
        if type(self.ep32_row12s) is not bool or (
            self.ep32_row12s and (self.activation != "situ" or self.ep_size != 32 or self.capacity != 160)
        ):
            raise ValueError("row12s requires Qwen4.5 EP32 with exactly 160 rows on every rank")
        if self.activation == "situ":
            if (
                self.mode != "routed"
                or self.ep_size not in (16, 32)
                or dims[1:5] != (2560, 2560, 640, 10)
                or self.capacity > 512
                or self.activation_clamp is not None
            ):
                raise ValueError("SiTU 4/25 requires EP16/32 H=I=2560 E640 Top10, no clamp and capacity <= 512")
            return
        if self.activation != "swiglu":
            raise ValueError("Unknown MegaMoE activation")
        if self.mode == "full":
            if self.ep_size not in (8, 16) or dims[1:] != (4096, 1024, 512, 10, 4) or self.activation_clamp is not None:
                raise ValueError("Full layer requires the ATREX EP8 or EP16 contract")
            return
        if self.mode != "routed":
            raise ValueError("mode must be full or routed")
        if self.ep_size == 64:
            if (self.hidden, self.intermediate, self.num_experts, self.top_k) != (5120, 2304, 448, 6):
                raise ValueError("EP64 routed factory requires RSInfer E448 H5120 I2304 TopK6")
            max_capacity = 1536 if self.ep64_activation_bits == 4 else (1280 if self.ep64_philox else 512)
            if not 16 <= self.capacity <= max_capacity or self.activation_clamp != 10.0:
                raise ValueError(f"EP64 E448 requires capacity 16..{max_capacity} and SwiGLU clamp 10")
            return
        if self.capacity > 4096 and self.supports_prefill:
            return
        if self.hidden % 128 or self.intermediate % 64:
            raise ValueError("MXFP4 requires hidden aligned to 128 and intermediate aligned to 64")
        if self.ep_size > 16 or self.local_experts > 256 or self.top_k > 32 or self.capacity > 4096:
            raise ValueError("Staged kernel limits: EP <= 16, local experts <= 256, top_k <= 32, capacity <= 4096")
        limit = self.activation_clamp
        if type(limit) not in (float, int) or not isfinite(limit) or not 0 <= limit <= 3.4028234e38:
            raise ValueError("activation_clamp must be a finite, nonnegative float32 threshold")
        # Native pointer offsets (including the padded expert rows) are signed int32.
        h, i, e = self.hidden, self.intermediate, self.local_experts
        if (
            max(self.max_rows * max(h, 2 * i), self.ep_size * self.capacity * self.packet_words, e * (2 * i) * (h // 8), e * h * (i // 8))
            >= 2**31
        ):
            raise ValueError("Shape exceeds native 32-bit element indexing")

    @property
    def supports_prefill(self):
        return (
            self.mode == "routed"
            and self.capacity in PREFILL_BUCKETS
            and (self.ep_size, self.hidden, self.intermediate, self.num_experts, self.top_k) == (8, 5120, 2304, 416, 6)
            and type(self.activation_clamp) in (int, float)
            and self.activation_clamp == 10.0
        )

    @property
    def local_experts(self):
        # Packed EP32 slots include four optional replicas per rank.
        if self.activation == "situ" and self.ep_size == 32:
            return 24
        return self.num_experts // self.ep_size

    @property
    def packet_words(self):
        return self.hidden // 8 + self.hidden // 128 + 2 * self.top_k

    @property
    def max_rows(self):
        if self.activation == "situ":
            # The fixed queue is shared by all token counts up to 512.
            return 2584 * 64 if self.ep_size == 32 else 85760
        if self.ep_size == 64 and self.ep64_activation_bits == 4:
            return ep64_mxfp4_max_rows(self.capacity)
        tokens = self.ep_size * self.capacity
        # Physical IDs are distinct within a token. Each expert pads to 16 rows.
        return 16 * min(self.local_experts * ((tokens + 15) // 16), (tokens * self.top_k + 15) // 16 + self.local_experts - 1)

    @property
    def kernel_dims(self):
        return self.ep_size, self.capacity, self.hidden, self.intermediate, self.local_experts, self.top_k

    @classmethod
    def qwen45(cls, capacity=512, *, ep_size=16, row12s=False):
        """EP16/32 MXFP4, logical IDs, SiTU 4/25 and optional independent shared FP8 MLP."""
        return cls(ep_size, 2560, 2560, 640, 10, capacity, activation_clamp=None, activation="situ", ep32_row12s=row12s)

    @classmethod
    def atrex(cls, ep_size):
        return cls(ep_size, 4096, 1024, 512, 10, 4, "full", None)

    @classmethod
    def rsinfer_ep64(cls, capacity=512, *, activation_bits=8, philox=False):
        """RSInfer main decode, 384 logical experts plus 64 replicas."""
        return cls(64, 5120, 2304, 448, 6, capacity, ep64_activation_bits=activation_bits, ep64_philox=philox)

    @classmethod
    def rsinfer_prefill(cls, max_tokens):
        """Round a group-wide upper bound up to a validated EP8 graph bucket.

        Pass the result to create_megamoe with profile="prefill". The caller
        must use the same bound across the group even when a rank is idle.
        """
        if type(max_tokens) is not int or not 0 <= max_tokens <= PREFILL_CAPACITY:
            raise ValueError("Prefill requires a group-wide maximum of 0..32768 tokens per rank")
        return cls.rsinfer(next(rows for rows in PREFILL_BUCKETS if rows >= max_tokens))

    @classmethod
    def rsinfer(cls, capacity):
        return cls(8, 5120, 2304, 416, 6, capacity)


ATREX_EP8 = MegaMoEConfig.atrex(8)
ATREX_EP16 = MegaMoEConfig.atrex(16)


@dataclass(frozen=True)
class Schedule:
    backend: str
    blocks: int = 0
    min_blocks_per_sm: int = 0
    tile_rows: int = 0

    @property
    def is_prefill(self):
        return self.backend in ("prefill", "prefill_packed", "prefill_cross")

    @property
    def uses_process_group(self):
        """Routed dispatch and reduction are both process-group collectives."""
        return self.backend in ("staged", "m16", "m32")


EP8_LOCAL = Schedule("ep8", 192)
EP16_GENERAL = Schedule("general", 156, 4)
EP16_BALANCED = Schedule("balanced", 117, 3)
STAGED = Schedule("staged")
SINGLE = Schedule("m16", 1024, tile_rows=16)
PAIRED = Schedule("m32", 1024, tile_rows=32)
DECODE = {4: Schedule("tiny"), 64: Schedule("affinity"), 256: Schedule("swap128", 195, 5)}


def _supports_pipeline(config):
    # Two full K256 panels must be safe to prime in both projections.
    # H and 2*I also cover whole N256 stripes. The input packet pitch
    # preserves 16-byte alignment for all asynchronous activation loads.
    return (
        min(config.hidden, config.intermediate) >= 512
        and config.hidden % 256 == 0
        and config.intermediate % 256 == 0
        and config.packet_words % 4 == 0
    )


def _dma_eligible(config):
    # Same-host IPC is opt-in. The BF16 slots share the R*capacity*H float
    # arena. peer_packet_offset returns a signed byte offset including flags.
    return (
        config.ep_size == 8
        and config.capacity <= 256
        and config.top_k <= 2 * config.ep_size
        and _supports_pipeline(config)
        and config.ep_size * config.hidden * (4 * config.capacity + 1) < 2**31
    )


def _expert_dma(config):
    # Planar packets, two warp layout, and a three-stage 1024-column return.
    # The queue stores one uint16 slot and one uint64 destination per row.
    h, i, e, k = config.hidden, config.intermediate, config.local_experts, config.top_k
    if (
        config.capacity not in (4, 16, 32, 64, 128, 256)
        or h < 3072
        or h % 1024
        or i < 768
        or i % 256
        or not 32 <= e <= 64
        or e % 4
        or k % 2
        or k > 12
        or e * (8 * 256 * k + 16) * 10 > 8 * 256 * h * 4
    ):
        return None
    if config.capacity <= 64:
        return Schedule("dma_narrow", 195, tile_rows=16)
    # With nearly 48 assignments per expert, ordinary load variance spills
    # many experts into a second group. A fourth warp pair shares one panel.
    if config.capacity * k >= 44 * e:
        return Schedule("dma_queue", 156, 4, tile_rows=64)
    return Schedule("dma_queue", 195, 5, tile_rows=48)


def select_schedule(config, profile="auto"):
    """Select once before capture. Routing values never participate in dispatch."""
    if config.activation == "situ":
        if profile not in ("auto", "qwen45"):
            raise ValueError("SiTU requires the EP16/32 Qwen4.5 pipeline")
        return Schedule("qwen45", 153 if config.ep_size == 32 else 117, 3, 64)
    if config.ep_size == 64:
        if profile not in ("auto", "ep64"):
            raise ValueError("EP64 requires the MNNVL-64 backend")
        return Schedule("ep64")
    if config == ATREX_EP8:
        if profile in ("auto", "ep8"):
            return EP8_LOCAL
    elif config == ATREX_EP16:
        if profile in ("auto", "general"):
            return EP16_GENERAL
        if profile == "balanced":
            return EP16_BALANCED
    elif config.mode == "routed":
        # Preserve the previous auto policy for all existing buckets (<=4K).
        if profile in ("prefill", "prefill_compat") or config.capacity > 4096:
            if profile not in ("prefill", "prefill_compat", "auto") or not config.supports_prefill:
                raise ValueError(f"Unsupported EP8 prefill configuration or profile: {config}, {profile}")
            rows = config.capacity
            backend = "prefill_cross" if rows == 32768 else "prefill_packed" if rows >= 4096 else "prefill"
            # Keep both projections on the original SDK layout when the private
            # producer/consumer ABI used by the packed kernels is unavailable.
            if profile == "prefill_compat":
                backend = "prefill"
            return Schedule(backend, 39, tile_rows={140: 32, 280: 64}.get(rows, 256))
        if profile == "staged":
            return STAGED
        if config == MegaMoEConfig.rsinfer(config.capacity):
            if profile == "pair8" and config.capacity == 256:
                return Schedule("pair8", 195, 5)
            tuned = DECODE.get(config.capacity)
            if tuned and profile in ("auto", tuned.backend):
                return tuned
        dma = profile in ("dma", "dma_narrow", "dma_queue") and _dma_eligible(config)
        if dma:
            expert = _expert_dma(config)
            if expert and profile in ("dma", expert.backend):
                return expert
            if profile != "dma":
                raise ValueError(f"DMA profile {profile!r} disagrees with {config}")
        if _supports_pipeline(config):
            if profile == "m16":
                return SINGLE
            if profile == "m32":
                return PAIRED
            auto_decode = config.ep_size == 8 and config.capacity <= 256
            if dma or profile == "pipeline" or (profile == "auto" and auto_decode):
                # At ~12 rows/expert, some experts already spill past 16.
                # Only adjacent tiles of the same expert share a weight panel.
                assignments = config.capacity * config.top_k
                # EP8 E416 can have a hot expert even at T16/T32. M32 shares
                # its weights across adjacent tiles and retains the M16 tail.
                short_rsinfer = not dma and config.capacity in (16, 32) and config == MegaMoEConfig.rsinfer(config.capacity)
                plan = PAIRED if short_rsinfer or assignments >= 12 * config.local_experts else SINGLE
                return Schedule("dma", 312, tile_rows=plan.tile_rows) if dma else plan
        if profile == "auto":
            return STAGED
    raise ValueError(f"Unsupported MegaMoE profile {profile!r} for {config}")
