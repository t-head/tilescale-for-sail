"""FP8 packet MMA, activation quantization and the PTPC shared branch."""

import triton
import triton.language as tl
from triton.language import core

from .schedule import FP8_TILE_ROWS


@core.extern
def _sigmoid(x, _semantic=None):
    return core.extern_elementwise("", "", [x], {(tl.float32,): ("llvm.ppu.sgmd.f32", tl.float32)}, is_pure=True, _semantic=_semantic)


@core.extern
def _reciprocal(x, _semantic=None):
    return core.extern_elementwise("", "", [x], {(tl.float32,): ("llvm.ppu.rcp.f32", tl.float32)}, is_pure=True, _semantic=_semantic)


@triton.jit
def _encode(v, dst, sf, mask, FAST: tl.constexpr, PTPC: tl.constexpr):
    peak = tl.maximum(tl.max(tl.abs(v), axis=0), 1.0e-10)
    divisor = tl.full((), 448.0, tl.float32)
    if FAST:
        scale = peak * _reciprocal(divisor)
        inverse = _reciprocal(scale)
    else:
        if PTPC:
            scale = peak * (1.0 / 448.0)
        else:
            scale = tl.div_rn(peak, divisor)
        inverse = tl.div_rn(tl.full((), 1.0, tl.float32), scale)
    tl.store(sf, scale)
    tl.store(dst, (v * inverse).to(tl.float8e4nv), mask)


@triton.jit
def quantize(X, Y, S, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, B)
    ofs = row.to(tl.int64) * H + c
    x = tl.load(X + ofs, c < H, other=0).to(tl.float32)
    _encode(x, Y + ofs, S + row, c < H, False, False)


@triton.jit
def _activate(
    G, Y, S, Q, ST, T, I: tl.constexpr, B: tl.constexpr, PTPC: tl.constexpr, LIMIT: tl.constexpr, FAST: tl.constexpr, TILE: tl.constexpr
):
    if PTPC:
        rows = T
    else:
        rows = tl.load(ST + 1) * TILE
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        live = True
        if not PTPC:
            live = row % TILE < tl.load(Q + (row // TILE) * 4 + 2)
        if live:
            col = tl.arange(0, B)
            src = G + row.to(tl.int64) * 2 * I + col
            g = tl.load(src, col < I, other=0.0).to(tl.float32)
            u = tl.load(src + I, col < I, other=0.0).to(tl.float32)
            if LIMIT is not None:
                limit = tl.full((), LIMIT, tl.bfloat16).to(tl.float32)
                g = tl.minimum(g, limit)
                u = tl.maximum(-limit, tl.minimum(u, limit))
            silu = g * _sigmoid(g)
            if PTPC:
                silu = tl.where(g <= -89.0, 0.0, silu).to(tl.bfloat16).to(tl.float32)
            z = (silu * u).to(tl.bfloat16).to(tl.float32)
            _encode(z, Y + row.to(tl.int64) * I + col, S + row, col < I, FAST, PTPC)


def projections(inputs, scratch, pairs, clamp, fast, *, tokens=0, queue=None, state=None):
    x, xs = inputs
    gate, mid, ms, out = scratch
    h, i = x.size(1), mid.size(1)
    dense = queue is None

    from .fp8_mma import project

    project(x, xs, pairs[0], gate, 2 * i, h, True, queue, state, tokens)
    block = triton.next_power_of_2(i)
    _activate[(min(tokens, 2048) if dense else 2048,)](
        gate, mid, ms, queue, state, tokens, i, block, dense, clamp, fast, FP8_TILE_ROWS, num_warps=4
    )
    project(mid, ms, pairs[1], out, h, i, False, queue, state, tokens)
