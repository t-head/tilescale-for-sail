# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Independent SiTU expert. FP8 scales cover 1x128 activations and 128x128 weights."""

from functools import lru_cache
import tilelang
from tilelang.ppu import language as T
import torch
import triton
import triton.language as tl

from .flash.hardware import bind, distinct_streams, prepare_driver, masks
from .flash.exchange import RECORD
from .schedule import flash_hardware_bucket
from .packing import _check


@triton.jit
def quant(
    X,
    Y,
    S,
    T: tl.constexpr,
    K: tl.constexpr,
    ACT: tl.constexpr,
    pitch: tl.constexpr,
    BM: tl.constexpr,
):
    t = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1)
    col = j * 128 + tl.arange(0, 128)
    p = t[:, None] * (K * 2 if ACT else K) + col[None, :]
    g = tl.load(X + p, mask=t[:, None] < T, other=0.0).to(tl.float32)
    if ACT:
        u = tl.load(X + p + K, mask=t[:, None] < T, other=0.0).to(tl.float32)
        g = 100.0 * (2.0 * tl.sigmoid(g * 0.5) - 1.0) * tl.sigmoid(g) * (2.0 * tl.sigmoid(u * 0.08) - 1.0)
    scale = tl.maximum(tl.max(tl.abs(g), axis=1), 1e-10) * (1.0 / 448.0)
    tl.store(S + j * pitch + t, scale, mask=t < T)
    tl.store(
        Y + t[:, None] * K + col[None, :],
        tl.minimum(448.0, tl.maximum(-448.0, g / scale[:, None])).to(tl.float8e4nv),
        mask=t[:, None] < T,
    )


@lru_cache(maxsize=32)
def projection(t, n, k, pitch, first, mask, trace):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up this Block FP8 shape before capture")
    rows = 64
    dtype = T.float8_e4m3fn
    result = T.float32 if first else T.bfloat16
    prepare_driver()
    tag = f"// block shared mask {mask}\n" + (RECORD if trace else "")

    # Keep the per-K128 scaled dot products, but move the two FP8 tiles
    # with the AIU instead of per-thread copies in the decode bucket.
    passes = {"tl.disable_aiu_lower": False, "tl.disable_warp_specialized": True} if t == 160 and mask else {}

    @tilelang.jit(target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="hgrtc", pass_configs=passes)
    def build():
        @T.prim_func
        def project_block_fp8(
            x: T.Tensor((t, k), dtype),
            scales: T.Tensor((k // 128, pitch), T.float32),
            w: T.Tensor((n, k), dtype),
            ws: T.Tensor((n // 128, k // 128), T.float32),
            y: T.Tensor((t, n), result),
            placement: T.Tensor((16,), T.int32),
        ):
            with T.Kernel(T.ceildiv(t, rows), n // 128, threads=128) as (m, col):
                T.import_source(tag)
                if trace:
                    T.call_extern("void", "sp_record", T.access_ptr(placement[0], "rw"), 3)
                a = T.alloc_shared((rows, 128), dtype)
                b = T.alloc_shared((128, 128), dtype)
                acc = T.alloc_fragment((rows, 128), T.float32)
                part = T.alloc_fragment((rows, 128), T.float32)
                T.clear(acc)
                for step in T.Pipelined(k // 128, num_stages=2):
                    T.copy(x[m * rows, step * 128], a)
                    T.copy(w[col * 128, step * 128], b)
                    T.clear(part)
                    T.gemm(a, b, part, transpose_B=True)
                    for i, j in T.Parallel(rows, 128):
                        acc[i, j] += part[i, j] * (scales[step, m * rows + i] * ws[col, step])
                T.copy(acc, y[m * rows, col * 128])

        return project_block_fp8

    kernel = build()
    return bind(kernel, mask) if mask else kernel


class BlockFP8:
    def __init__(self, capacity, shape, device, ces, trace):
        if not isinstance(shape, (tuple, list)) or len(shape) != 2 or not all(type(n) is int and n > 0 and n % 128 == 0 for n in shape):
            raise ValueError("Expected positive 128-aligned shared (hidden, intermediate)")
        prepare_driver()
        self.h, self.i = shape
        self.capacity = capacity
        self.ces = ces
        self.trace = trace
        self.placement = torch.zeros(16, device=device, dtype=torch.int32)
        self.device = device
        self.pitch = triton.cdiv(capacity, 128) * 128
        self.hidden = torch.empty((capacity, 2 * self.i), device=device, dtype=torch.float32)
        self.values = torch.empty(capacity * max(shape), device=device, dtype=torch.float8_e4m3fn)
        self.scales = torch.empty((max(shape) // 128, self.pitch), device=device, dtype=torch.float32)
        self.streams = distinct_streams(2)

    def check(self, tokens, x, y, w1, w2):
        for value in (x, y):
            _check(value, self.device, (tokens, self.h), torch.bfloat16, 16)
        for pair, n, k in ((w1, 2 * self.i, self.h), (w2, self.h, self.i)):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("Expected a (Block FP8 weight, scale) pair")
            _check(pair[0], self.device, (1, n, k), torch.float8_e4m3fn, 16)
            _check(pair[1], self.device, (1, n // 128, k // 128), torch.float32)

    def launch(self, x, y, w1, w2):
        t = x.size(0)
        if not t:
            return None
        mask = masks(self.ces)[1] if flash_hardware_bucket(t, self.capacity) else 0
        parent = torch.cuda.current_stream()
        stream = next(s for s in self.streams if s.cuda_stream != parent.cuda_stream)
        # Fork only after the shared input is ready. During graph replay
        # dispatch can otherwise delay this quantization and the first GEMM.
        prepare_on_parent = t == 160 and mask != 0
        if prepare_on_parent:
            quant[(triton.cdiv(t, 4), self.h // 128)](x, self.values, self.scales, t, self.h, False, self.pitch, 4, num_warps=1)
        stream.wait_stream(parent)
        with torch.cuda.stream(stream):
            for act, src, w, dst, k, n in ((False, x, w1, self.hidden, self.h, 2 * self.i), (True, self.hidden, w2, y, self.i, self.h)):
                if not prepare_on_parent or act:
                    quant[(triton.cdiv(t, 4), k // 128)](src, self.values, self.scales, t, k, act, self.pitch, 4, num_warps=1)
                op = projection(t, n, k, self.pitch, not act, mask, self.trace)
                op.adapter._wrap_forward_from_prebuild_lib(
                    self.values[: t * k].view(t, k),
                    self.scales[: k // 128],
                    w[0][0],
                    w[1][0],
                    dst[:t],
                    self.placement,
                    stream=stream.cuda_stream,
                )
        return stream
