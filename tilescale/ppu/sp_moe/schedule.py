"""Shape constraints and graph-stable scheduling for routed W4A4."""

from dataclasses import dataclass
from math import isfinite

# One packet feeds three M16 accumulator panels on the routed FP8 path.
FP8_TILE_ROWS = 48
FLASH_SHARED_FC2_LEAD = 14


def check_dimensions(h, i):
    if not (1024 <= h <= 8192 and h % 512 == 0 and i >= 128 and i % 128 == 0):
        raise ValueError("H must be 1024..8192 aligned to 512 and I a positive multiple of 128")


def check_clamp(limit):
    if limit is not None and (type(limit) not in (float, int) or not isfinite(limit) or not 0 <= limit <= 3.4028234663852886e38):
        raise ValueError("activation_clamp must be None or a finite nonnegative FP32 threshold")
    return None if limit is None else float(limit)


@dataclass(frozen=True)
class Shape:
    ep: int
    experts: int
    capacity: int
    topk: int
    hidden: int
    intermediate: int

    def __post_init__(self):
        if any(type(x) is not int for x in vars(self).values()):
            raise TypeError("SP dimensions must be integers")
        check_dimensions(self.hidden, self.intermediate)
        if not 1 <= self.ep <= 64 or not self.ep <= self.experts <= 65535 or self.experts % self.ep:
            raise ValueError("Expected 1..64 ranks with evenly distributed physical experts")
        if not 1 <= self.topk <= min(self.experts, 16) or self.capacity < 1:
            raise ValueError("Invalid capacity or top-k")
        if self.slots > 1 << 26 or self.rows >= 2**31 or self.ep * self.slots >= 2**31:
            raise ValueError("Route indexing limit exceeded")
        if self.rows // 16 * max(self.hidden // 256, self.intermediate // 128) >= 2**31:
            raise ValueError("Projection ticket indexing limit exceeded")

    @property
    def flash(self):
        return (self.ep, self.experts, self.topk, self.hidden, self.intermediate) == (16, 384, 6, 5120, 2304) and self.capacity <= 512

    @property
    def situ(self):
        return (self.ep, self.experts, self.topk, self.hidden, self.intermediate) == (16, 640, 10, 2560, 2560) and self.capacity <= 512

    @property
    def local_experts(self):
        return self.experts // self.ep

    @property
    def slots(self):
        return self.capacity * self.topk

    @property
    def rows(self):
        # Bound even repeated destination IDs and round every expert's tail.
        live = self.ep * self.slots
        return (live + 63 * self.local_experts + 63) // 64 * 64

    @property
    def max_tiles(self):
        return self.rows // 16


def partitioned_fp8(shape, dispatch_ces, device_name):
    """Choose the same peer protocol on every rank, before T is known."""
    return shape.flash and shape.capacity >= 160 and 1 <= dispatch_ces <= 4 and "M890P" in device_name


@dataclass(frozen=True)
class Schedule:
    backend: str
    tile_rows: int
    gather_lead: int
    blocks: int
    fc2_lead: int = 0
    comm_ces: int = 0


def flash_hardware_bucket(tokens, capacity):
    """Do not chain the two-stream handshake across many small graph buckets."""
    return 64 <= tokens < 192 and (tokens == capacity or tokens == 160)


def select_schedule(shape, tokens, *, compact=(True, True), activation_clamp=10.0, comm_ces=None, shared=False, activation="swiglu"):
    """Select locally from static graph arguments. Peers can have different T."""
    if comm_ces is not None and (type(comm_ces) is not int or not 1 <= comm_ces <= 9):
        raise ValueError("Expected 1..9 communication CEs")
    if type(tokens) is not int or not 0 <= tokens <= shape.capacity:
        raise ValueError("Token count exceeds workspace")
    limit = check_clamp(activation_clamp)
    if activation == "situ":
        if not shape.situ or limit is not None:
            raise ValueError("SiTU 4/25 requires EP16 H=I=2560 E640 Top10, capacity <= 512 and no clamp")
        if flash_hardware_bucket(tokens, shape.capacity):
            return Schedule("flash_hw", 64, 0, 156, 20, comm_ces or 1)
        return Schedule("flash_wave", 64, 0, 117, 12)
    if activation != "swiglu":
        raise ValueError("Unsupported activation")
    if shape.flash and limit == 10.0:
        if flash_hardware_bucket(tokens, shape.capacity) and all(compact):
            lead = FLASH_SHARED_FC2_LEAD if shared and tokens == 160 and (comm_ces or 1) <= 4 else 22
            return Schedule("flash_hw", 64, 0, 156, lead, comm_ces or 1)
        blocks = 156 if tokens >= 192 else (153 if all(compact) else 117)
        return Schedule("flash_wave", 64, 0, blocks, 12, 8)
    # Tile height follows expected incoming rows and K-block cost.
    # The final 16/32/48/64 projection is selected by actual live rows on device.
    mean = (tokens * shape.topk + shape.local_experts - 1) // shape.local_experts
    height = 16 if mean <= 12 else 32 if mean <= 24 else 64
    up = shape.intermediate // 128
    blocks = 156 if up >= 8 or height >= 32 else 117
    lead = max(1, min(16, (blocks + up + height // 4 - 1) // (up + height // 4)))
    # Very short batches and singleton groups use the ordered wavefront.
    # Otherwise elect a bounded number of resident communication CEs.
    budget = 0 if shape.ep == 1 or mean < 4 else comm_ces or min(6, max(1, (height // 4 * 8 + up - 1) // up))
    return Schedule("fabric", height, lead, blocks, 0, budget)
