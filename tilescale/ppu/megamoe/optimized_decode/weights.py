"""Static weight preparation for the PPU MegaMoE decode kernels.

``prepare_weights`` converts interleaved projections ``[(w, scale), ...]`` once,
before graph capture, into the layout read by the decode kernel tuned for
``(ep, capacity)``. Weight codes are only moved, never recomputed. Exponents are
re-encoded without loss, or the call raises.

Stages, in order:

1. Exponent packing (all layouts). E8M0 exponents become 2-bit offsets from one
   base per projection, ordered by 256-column N panels. Scale buffer bytes:
   ``[0:4]`` base, ``[128:128 + E*N*Kb/64]`` payload, remainder zero.
2. Static expert placement. A block-cyclic permutation of whole experts across
   the EP group that ignores routing. Every expert stays resident exactly once.
3. Panel tiling. Codes become contiguous 128x128-byte tiles ordered
   (N tile, K step). Exponents become contiguous 128-column strips per K step.
4. Vector-scale atoms. Each 256-byte exponent strip step is reordered from
   (K64, warp, lane%4, lane/4) to (warp, lane, K64). Optionally, the 2-bit
   digits inside each 4-byte lane word are transposed as a 4x4 block.
5. Panel groups. ``span`` adjacent N tiles are interleaved per K step. With
   ``inline``, each tile is followed by its 256 exponent bytes in a single
   allocation that both returned views share.
"""

from dataclasses import dataclass
from types import MappingProxyType

import torch
import torch.distributed as dist

__all__ = ["Placement", "Layout", "LAYOUTS", "prepare_weights"]

_HEADER = 128  # bytes in front of the packed exponent payload
_PANEL = 256  # N columns per exponent-packing panel
_TILE = 128  # rows and bytes per code tile
_TILE_BYTES = _TILE * _TILE
_STRIP_BYTES = _TILE_BYTES // 64  # 2-bit exponents belonging to one code tile


@dataclass(frozen=True)
class Placement:
    """Static cyclic placement matching the device's expert_owner calculation."""

    block: int
    linear: int
    shifted: int = 0
    shift: int = 0
    square: int = 0
    offset: int = 0
    divide_shift: int = 0
    additive: bool = True

    def rotation(self, g, ep):
        value = self.linear * g + self.shifted * (g >> self.shift) + self.square * g * g + self.offset
        return (value >> self.divide_shift) % ep


@dataclass(frozen=True)
class Layout:
    """Static weight layout of one tuned decode configuration."""

    placement: Placement | None = None
    tiles: bool = False  # 128x128-byte code tiles
    strips: bool = False  # 128-column exponent strips per K step
    atom: str | None = None  # "lanes" or "bitplanes"
    span: int = 0  # N tiles per panel group; 0 keeps tile order
    inline: bool = False  # exponents stored directly behind each tile

    def __post_init__(self):
        if self.atom not in (None, "lanes", "bitplanes"):
            raise ValueError(f"unknown atom format {self.atom!r}")
        if (self.atom or self.span) and not (self.tiles and self.strips):
            raise ValueError("atoms and panel groups require code tiles and exponent strips")
        if self.inline and not self.span:
            raise ValueError("inline exponents require panel groups")


LAYOUTS = MappingProxyType(
    {
        (4, 1): Layout(Placement(2, 1, shifted=1, shift=2), tiles=True, strips=True),
        (4, 2): Layout(Placement(4, 0, shifted=1, shift=3), tiles=True),
        (4, 4): Layout(Placement(2, 3, shifted=1, shift=1, additive=False), tiles=True, strips=True),
        (4, 8): Layout(Placement(4, 0, shifted=1, shift=3), tiles=True),
        (4, 16): Layout(tiles=True, strips=True),
        (4, 32): Layout(),
        (4, 64): Layout(),
        (4, 128): Layout(),
        (8, 1): Layout(Placement(1, 442, offset=32, divide_shift=7), tiles=True, strips=True),
        (8, 2): Layout(Placement(1, 2, shifted=4, shift=4, square=1), tiles=True, strips=True),
        (8, 4): Layout(
            Placement(1, 3, shifted=7, shift=4, square=3, additive=False), tiles=True, strips=True, atom="bitplanes", span=4, inline=True
        ),
        (8, 8): Layout(Placement(1, 3, shifted=4, shift=4), tiles=True, strips=True, atom="lanes", span=1),
        (8, 16): Layout(
            Placement(1, 335, offset=250, divide_shift=8, additive=False), tiles=True, strips=True, atom="bitplanes", span=4, inline=True
        ),
        (8, 32): Layout(tiles=True, strips=True, atom="bitplanes", span=4, inline=True),
        (8, 64): Layout(strips=True),
        (8, 128): Layout(),
    }
)


def _require(ok, exc, message):
    if not ok:
        raise exc(message)


def _gather(t, ep, group):
    out = torch.empty((ep, *t.shape), dtype=t.dtype, device=t.device)
    dist.all_gather_into_tensor(out.view(-1), t.contiguous().view(-1), group=group)
    return out


def _pack_exponents(scale, E, N, Kb, index):
    """Pack E8M0 exponents into 2-bit offsets in 256-column N panels."""
    total = E * N * Kb // 16
    a = scale.contiguous().view(torch.uint8)
    _require(a.numel() == total, ValueError, f"projection {index}: scale has {a.numel()} bytes, expected {total}")
    a = a.reshape(E, Kb // 32, N // _PANEL, _PANEL, 2).permute(0, 2, 1, 3, 4).reshape(-1, 4)
    base, top = int(a.min()), int(a.max())
    if top - base > 3:
        raise ValueError(f"projection {index}: exponent span {top - base} exceeds 2-bit packing; use the unpacked kernel for this layer")
    x = a - base
    raw = x[:, 0] | (x[:, 1] << 2) | (x[:, 2] << 4) | (x[:, 3] << 6)
    unpacked = torch.stack([(raw >> (2 * i)) & 3 for i in range(4)], 1) + base
    _require(torch.equal(unpacked, a), RuntimeError, f"projection {index}: 2-bit round trip failed")
    _require(_HEADER + raw.numel() <= total, ValueError, f"projection {index}: packed exponents do not fit the scale buffer")
    out = torch.zeros(total, dtype=torch.uint8, device=a.device)
    out[:4] = base
    out[_HEADER : _HEADER + raw.numel()] = raw
    return out


def _placement_index(E, ep, rank, placement, device):
    """Global source rows (``src_rank * E + local``) for this rank's local experts."""
    b = placement.block
    _require(E % b == 0, ValueError, f"{E} local experts are not divisible by placement block {b}")
    g = torch.arange(E // b, device=device)[:, None]
    rot = placement.rotation(g, ep)
    ranks = torch.arange(ep, device=device)[None, :]
    banks = (ranks - rot) % ep if placement.additive else rot ^ ranks
    _require(
        bool(((banks >= 0) & (banks < ep)).all()) and torch.equal(banks.sort(1).values, ranks.expand_as(banks)),
        RuntimeError,
        "expert placement is not a permutation of the EP group",
    )
    return ((g * ep + banks[:, rank : rank + 1]) * b + torch.arange(b, device=device)).flatten()


def _place(t, index, ep, rank, group):
    world = _gather(t, ep, group)
    _require(torch.equal(world[rank], t), RuntimeError, "all_gather order does not match rank")
    return world.flatten(0, 1).index_select(0, index)


def _atoms(payload, mode):
    x = payload.view(-1, 4, 2, 4, 8).permute(0, 2, 4, 3, 1).reshape(-1, 4)
    if mode == "bitplanes":
        planes = []
        for q in range(4):
            d = (x[:, 0] >> (2 * q)) & 3
            for k in range(1, 4):
                d = d | (((x[:, k] >> (2 * q)) & 3) << (2 * k))
            planes.append(d)
        x = torch.stack(planes, 1)
    return x.reshape(-1)


def prepare_weights(weights, ep, capacity, rank, device, group=None):
    """Pack MoE projection weights for the PPU MegaMoE decode kernel.

    Args:
        weights: ``[(w, scale), ...]`` CPU tensors, one pair per projection, after gate/up interleaving.
            ``w`` is ``(E, N, Kb)`` with one-byte elements. ``scale`` holds
            ``E * Kb/32 * N`` uint16 values laid out as ``(E, Kb/32, N)``.
        ep: expert-parallel size.
        capacity: per-rank token capacity that the decode kernel is tuned for.
        rank: rank of this process in ``group``.
        device: target device, also used for collectives.
        group: EP process group. Defaults to the world group.

    Returns:
        ``[(w, scale), ...]`` in the input pair format: ``w`` is ``(E, N, Kb)``
        in the original dtype; ``scale`` is a uint16 ``(E, N, Kb/32)`` view of a
        contiguous ``(E, Kb/32, N)`` buffer.

    Raises:
        ValueError: unsupported configuration, malformed input, or exponents
            that cannot be represented in 2 bits.
        RuntimeError: missing or inconsistent distributed state.
    """
    key = (int(ep), int(capacity))
    _require(key in LAYOUTS, ValueError, f"no tuned layout for (ep, capacity)={key}; supported: {sorted(LAYOUTS)}")
    layout, (ep, capacity) = LAYOUTS[key], key
    _require(0 <= rank < ep, ValueError, f"rank {rank} outside [0, {ep})")
    device = torch.device(device)

    distributed = dist.is_available() and dist.is_initialized()
    if distributed:
        size, me = dist.get_world_size(group), dist.get_rank(group)
        _require(size == ep and me == rank, RuntimeError, f"group has size {size} and rank {me}; expected ep={ep}, rank={rank}")
    else:
        _require(layout.placement is None, RuntimeError, f"layout {key} places experts across ranks and needs an initialized process group")

    k_align = _TILE if layout.tiles or layout.strips else 32
    shapes, dtypes, codes, scales = [], [], [], []
    for i, (w, s) in enumerate(weights):
        _require(
            w.dim() == 3 and w.element_size() == 1,
            ValueError,
            f"projection {i}: expected a 3-D one-byte code tensor, got {tuple(w.shape)} {w.dtype}",
        )
        E, N, Kb = w.shape
        _require(
            E > 0 and N % _PANEL == 0 and Kb % k_align == 0,
            ValueError,
            f"projection {i}: shape {tuple(w.shape)} needs E > 0, N % {_PANEL} == 0, Kb % {k_align} == 0",
        )
        shapes.append((E, N, Kb))
        dtypes.append(w.dtype)
        codes.append(w.to(device).contiguous().view(torch.uint8))
        scales.append(_pack_exponents(s, E, N, Kb, i).to(device))
    _require(shapes, ValueError, "no projections given")

    if distributed:
        meta = torch.tensor([ep, capacity, len(shapes)], dtype=torch.int64, device=device)
        _require(bool((_gather(meta, ep, group) == meta).all()), RuntimeError, "ranks disagree on ep, capacity or projection count")
        meta = torch.tensor(shapes, dtype=torch.int64, device=device)
        _require(bool((_gather(meta, ep, group) == meta).all()), RuntimeError, "ranks disagree on projection shapes")

    if layout.placement is not None:
        index = {}
        for i, (E, N, Kb) in enumerate(shapes):
            bases = _gather(scales[i][:4], ep, group)
            _require(
                bool((bases == scales[i][:4]).all()),
                ValueError,
                f"projection {i}: exponent bases differ across ranks {bases[:, 0].tolist()}; expert placement needs one shared base",
            )
            if E not in index:
                index[E] = _placement_index(E, ep, rank, layout.placement, device)
            codes[i] = _place(codes[i], index[E], ep, rank, group)
            payload = E * N * Kb // 64
            s = scales[i].clone()
            s[_HEADER : _HEADER + payload] = _place(s[_HEADER : _HEADER + payload].view(E, -1), index[E], ep, rank, group).flatten()
            scales[i] = s

    out = []
    for (E, N, Kb), dtype, c, s in zip(shapes, dtypes, codes, scales):
        payload = E * N * Kb // 64
        if layout.tiles:
            c = c.view(E, N // _TILE, _TILE, Kb // _TILE, _TILE).transpose(2, 3).contiguous().view(E, N, Kb)
        if layout.strips:
            s = s.clone()
            p = s[_HEADER : _HEADER + payload]
            p.copy_(p.view(E, N // _PANEL, Kb // _TILE, 4, 2, 64).permute(0, 1, 4, 2, 3, 5).reshape(-1))
            if layout.atom:
                p.copy_(_atoms(p, layout.atom))
        if layout.span:
            cols, steps, span = N // _TILE, Kb // _TILE, layout.span
            _require(
                cols % span == 0 and steps in (4, 16),
                ValueError,
                f"panel groups need N/128 % {span} == 0 and Kb/128 in (4, 16), got {cols}, {steps}",
            )
            grouped = c.view(E, cols // span, span, steps, _TILE_BYTES).transpose(2, 3)
            if layout.inline:
                owner = torch.zeros(c.numel() + s.numel(), dtype=torch.uint8, device=device)
                pieces = owner[: c.numel() + payload].view(E, cols // span, steps, span, _TILE_BYTES + _STRIP_BYTES)
                pieces[..., :_TILE_BYTES] = grouped
                pieces[..., _TILE_BYTES:] = s[_HEADER : _HEADER + payload].view(E, cols // span, span, steps, _STRIP_BYTES).transpose(2, 3)
                c, s = owner[: c.numel()].view(E, N, Kb), owner[c.numel() :]
            elif span > 1:
                c = grouped.contiguous().view(E, N, Kb)
        out.append((c.view(dtype), s.view(torch.uint16).view(E, Kb // 32, N).transpose(1, 2)))
    return out
