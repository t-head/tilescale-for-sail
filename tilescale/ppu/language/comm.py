"""TileLang PPU dialect with rank-indexed access to mapped device memory."""

import builtins as _builtins

from tilelang.ppu.language import copy as _copy
from tilelang.ppu.language import make_tensor
from tvm import tirx


def _peer_view(operand, rank, peer_pointers, *, reading):
    if len(peer_pointers.shape) != 1:
        raise ValueError("peer_pointers must be a one-dimensional rank table")
    static_rank = rank.value if isinstance(rank, tirx.IntImm) else rank
    if isinstance(static_rank, _builtins.int) and (
        static_rank < 0 or isinstance(peer_pointers.shape[0], tirx.IntImm) and static_rank >= peer_pointers.shape[0].value
    ):
        raise ValueError(f"{'src_pe' if reading else 'dst_pe'} is outside the peer pointer table")
    buf = operand.buffer if isinstance(operand, (tirx.BufferLoad, tirx.BufferRegion)) else operand
    if not isinstance(buf, tirx.Buffer) or buf.scope() != "global":
        raise ValueError(f"A PPU peer copy requires a global {'source' if reading else 'destination'} buffer")
    if not isinstance(buf.elem_offset, tirx.IntImm) or buf.elem_offset.value != 0:
        raise ValueError("Use a base buffer with zero element offset for PPU peer copy")
    peer = make_tensor(peer_pointers[rank], buf.shape, buf.dtype, buf.strides or None)
    if isinstance(operand, tirx.BufferLoad):
        return tirx.BufferLoad(peer, operand.indices, operand.predicate)
    if isinstance(operand, tirx.BufferRegion):
        return tirx.BufferRegion(peer, operand.region)
    return peer


def copy(src, dst, *, src_pe=None, dst_pe=None, peer_pointers=None, **kwargs):
    """Copy locally, read from src_pe, or write to dst_pe on the same host.

    peer_pointers maps each rank to the base of the selected operand's
    allocation, with the same layout on every rank. The caller keeps mappings
    live and rank indices in bounds, and orders writes before dependent reads.
    """
    if src_pe is None and dst_pe is None and peer_pointers is None:
        return _copy(src, dst, **kwargs)
    if peer_pointers is None or (src_pe is None) == (dst_pe is None):
        raise ValueError("A PPU peer copy requires peer_pointers and exactly one of src_pe or dst_pe")
    if src_pe is not None:
        src = _peer_view(src, src_pe, peer_pointers, reading=True)
    else:
        dst = _peer_view(dst, dst_pe, peer_pointers, reading=False)
    # Use ordinary global loads/stores for mapped peer addresses.
    annotations = dict(kwargs.pop("annotations", None) or {})
    annotations["prefer_instruction"] = tirx.StringImm("sync")
    return _copy(src, dst, annotations=annotations, **kwargs)


__all__ = ["copy"]
