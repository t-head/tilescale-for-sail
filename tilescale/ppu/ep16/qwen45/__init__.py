# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in Qwen4.5 MXFP4 routed experts and concurrent block-FP8 shared MLP."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from . import dispatch as d
from . import pipeline
from ...ep64.ep64_mnnvl_shmem import Mnnvl64SymmetricWindow
from ..window import collectively


@triton.jit
def vector(local, state, lw, out, OFF: tl.constexpr, STRIDE: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    base = local.to(tl.pointer_type(tl.bfloat16))
    addr = base + OFF + (tl.load(state) & 1) * STRIDE
    addr = tl.multiple_of(addr, 16)
    total = tl.full([B], 0.0, tl.float32)
    for j in tl.static_range(10):
        w = tl.load(lw + t * 10 + j)
        x = tl.load(addr + (t * 10 + j) * 2560 + col, mask=w != 0.0, other=0.0)
        total += x.to(tl.float32) * w
    tl.store(out + t * 2560 + col, total)


def pack(fc1, fc2, *, group):
    """Pack MXFP4 and stripe the logical expert IDs once before capture."""

    _check_group(group)

    def transform(pair, n):
        w, s = pair
        if (
            w.device != torch.device("cuda", torch.cuda.current_device())
            or s.device != w.device
            or w.shape != (40, n, 1280)
            or w.dtype not in (torch.uint8, torch.int8)
            or s.shape != (40, n, 80)
            or s.dtype != torch.uint8
        ):
            raise ValueError("TileScale expects contiguous expert ownership, MXFP4 K32 and H=I=2560")

        def perm(v):
            v = v.contiguous()
            if n == 5120:
                v = v.view(40, 2, 2560, -1).transpose(1, 2).contiguous()
                v = v.view(40, 80, 4, 8, 2, -1).transpose(2, 3).contiguous().view(40, n, -1)
            return v

        return perm(w).view(torch.int8), perm(s).view(torch.uint16).transpose(1, 2).contiguous()

    def repack(pair):
        w, s = pair
        # Two independent K ranges keep the original tensor footprint.
        lo, hi = w.split([192, 1088], dim=-1)
        return torch.cat([lo.reshape(40, -1), hi.reshape(40, -1)], dim=1).view_as(w), s

    prepared = collectively(group, lambda: (transform(fc1, 5120), transform(fc2, 2560)))
    return tuple(repack(pair) for pair in interleave(prepared, group))


def _validate_shared(a, b, device):
    for (w, s), n, k in ((a, 2560, 5120), (b, 5120, 1280)):
        if (
            w.device != device
            or s.device != device
            or w.shape != (1, n, k)
            or w.dtype != torch.float8_e4m3fn
            or s.shape != (1, n // 128, k // 128)
            or s.dtype != torch.float32
            or not (w.is_contiguous() and s.is_contiguous())
        ):
            raise ValueError("TileScale requires logical block-FP8 shared weights with FP32 scales")


def interleave(weights, group):
    # One-time repack, outside capture. Keep all 640 original expert IDs.
    rank = dist.get_rank(group)

    def convert(z):
        assert z.shape[0] == 40 and z.is_contiguous()
        src = z.view(torch.uint8).view(40, -1)
        dst = torch.empty_like(src)
        tmp = torch.empty((16 * 8, src.shape[1]), dtype=src.dtype, device=src.device)
        for first in range(0, 40, 8):
            dist.all_gather_into_tensor(tmp, src[first : first + 8], group=group)
            for i in range(40):
                owner, slot = divmod(i * 16 + rank, 40)
                if first <= slot < first + 8:
                    dst[i].copy_(tmp[8 * owner + slot - first])
        return dst.view(z.dtype).view_as(z)

    return tuple(tuple(convert(z) for z in pair) for pair in weights)


def _check_group(group):
    if not dist.is_initialized() or dist.get_world_size(group) != 16 or dist.get_rank(group) < 0:
        raise ValueError("Qwen4.5 requires membership in a 16-rank fabric group")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare EP16 weights and workspace before graph capture")


class Qwen45Experts:
    """Logical top-10 routing with an optional independent FP8 shared projection."""

    def __init__(self, config, group, device):
        _check_group(group)
        current = torch.device("cuda", torch.cuda.current_device())
        requested = torch.device(device) if device is not None else current
        if requested.type != "cuda" or requested.index not in (None, current.index):
            raise ValueError("Select the local PPU before constructing the EP16 plan")
        configs = [None] * 16
        dist.all_gather_object(configs, config, group=group)
        if any(c != config for c in configs):
            raise ValueError("EP16 ranks must agree on the plan and capacity")
        self.config, self.device = config, current
        self.rank = r = dist.get_rank(group)
        _, _, _, _, off, _, stride, nb = d.window_layout()
        self.ipc = Mnnvl64SymmetricWindow(
            current,
            nb,
            ep_rank=r,
            ep_world=16,
            ep_group=group,
        )
        peers = self.ipc.peers

        def buf(*shape, dt=torch.int32):
            return torch.zeros(shape, dtype=dt, device="cuda")

        rows = 16 * 512 * 10 + 40 * 96
        nt = rows // 64
        lw = buf(512, 10, dt=torch.float32)
        state = buf(d.ST_TOTAL)
        cnt = buf(40)
        base = buf(41)
        pr = buf(40, 16)
        self.cnt = cnt
        ignored = buf(40)
        queue, ready = buf(nt, 3), buf(nt, 3)
        # ready holds two per-tile counters, reset by the dispatch planner.
        tag = buf(rows, dt=torch.uint64)
        a = buf(rows, 1280, dt=torch.uint8)
        sa = buf(40, rows, dt=torch.uint16)
        m = torch.zeros_like(a)
        sm = torch.zeros_like(sa)
        # All tiles use the same gather / FC1 / FC2 pipeline.
        flow = pipeline.build_pipe()
        self.state = state
        new_disp = d.build_dispatch()
        self.x = buf(1, 2560, dt=torch.bfloat16)
        empty_idx = buf(1, 10, dt=torch.int64)
        empty_w = buf(1, 10, dt=torch.float32)
        self.shared = Shared()
        self.side = torch.cuda.Stream()
        self.start = torch.cuda.Event()
        self.stop = torch.cuda.Event()

        def call(x, ids, score, fc1, fc2, y, stats):
            t = x.size(0)
            if not t:
                x, ids, score = self.x, empty_idx, empty_w
            fc1 = fc1[0].view(-1, 1280), fc1[1].view(-1, 5120)
            fc2 = fc2[0].view(-1, 1280), fc2[1].view(-1, 2560)
            new_disp(
                x.view(torch.uint32),
                ids,
                ids.view(-1),
                score,
                lw,
                peers,
                state,
                t,
                640,
                r,
                cnt,
                base,
                pr,
                queue,
                ready,
                ignored if stats is None else stats,
                int(stats is not None),
            )
            flow(
                a,
                sa,
                *fc1,
                m,
                sm,
                *fc2,
                tag,
                queue,
                ready,
                base,
                pr,
                peers,
                state,
                r,
                24,
                14,
                12,
            )
            # The local mapping stays live until workspace teardown. The epoch
            # still selects the slot at replay time, including after an empty rank.
            if t:
                vector[(t, 10)](
                    self.ipc.local_address,
                    state,
                    lw,
                    y,
                    2 * (d.SYM_HEADER + off),
                    2 * stride,
                    256,
                    num_warps=2,
                )

        self.call = call

    def close(self):
        """Close collectively once the captured graphs are no longer in use."""
        if self.ipc is not None:
            self.ipc.close()
            self.ipc = self.call = self.shared = self.side = None

    def __call__(
        self,
        x,
        ids,
        weights,
        l1,
        l2,
        taken,
        out,
        *,
        shared_input=None,
        shared_output=None,
        shared_weights=None,
    ):
        if self.ipc is None:
            raise RuntimeError("EP16 plan is closed")
        t = x.shape[0]
        if t > self.config.capacity:
            raise ValueError("EP16 input exceeds the configured capacity")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("EP16 plan belongs to another PPU")

        def check(v, shape, dtype, alignment=1):
            if v.shape != shape or v.dtype != dtype or not v.is_contiguous() or v.device != self.device or v.data_ptr() % alignment:
                raise ValueError(f"Expected contiguous {shape} {dtype} on {self.device}, alignment {alignment}")

        check(x, (t, 2560), torch.bfloat16, 16)
        check(out, (t, 2560), torch.bfloat16)
        check(ids, (t, 10), torch.int64)
        check(weights, (t, 10), torch.float32)
        if taken is not None:
            check(taken, (40,), torch.int32)
        for (w, sf), n in ((l1, 5120), (l2, 2560)):
            check(w, (40, n, 1280), torch.int8, 128)
            check(sf, (40, 40, n), torch.uint16, 16)
        if shared_weights is not None:
            if shared_input is None or shared_output is None:
                raise ValueError("Supply both shared_input and shared_output")
            check(shared_input, (t, 5120), torch.bfloat16)
            check(shared_output, (t, 5120), torch.bfloat16)
            _validate_shared(*shared_weights, self.device)
        elif shared_input is not None or shared_output is not None:
            raise ValueError("Missing shared_weights")

        overlap = t and shared_weights is not None
        if overlap:
            cur = torch.cuda.current_stream()
            self.start.record(cur)
            with torch.cuda.stream(self.side):
                self.side.wait_event(self.start)
                self.shared.run(shared_input, shared_output, *shared_weights)
                self.stop.record(self.side)
        self.call(x, ids, weights, l1, l2, out, taken)
        if overlap:
            cur.wait_event(self.stop)
        return out

    forward = __call__


@triton.jit
def quant(
    X,
    Y,
    S,
    T: tl.constexpr,
    K: tl.constexpr,
    ACT: tl.constexpr,
    POW: tl.constexpr,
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
    if POW:
        bits = tl.cast(scale, tl.int32, bitcast=True)
        scale = tl.cast((bits + 0x7FFFFF) & 0x7F800000, tl.float32, bitcast=True)
    tl.store(S + j * 512 + t, scale, mask=t < T)
    tl.store(
        Y + t[:, None] * K + col[None, :],
        tl.minimum(448.0, tl.maximum(-448.0, g / scale[:, None])).to(tl.float8e4nv),
        mask=t[:, None] < T,
    )


@triton.jit
def gemm(
    A,
    AS,
    B,
    BS,
    C,
    T: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    W: tl.constexpr,
):
    t = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.program_id(1) * W + tl.arange(0, W)
    kk = tl.arange(0, 128)
    acc = tl.full((M, W), 0.0, tl.float32)
    for j in range(0, K // 128):
        a = tl.load(A + t[:, None] * K + j * 128 + kk[None, :], mask=t[:, None] < T, other=0.0)
        b = tl.load(B + n[:, None] * K + j * 128 + kk[None, :])
        sa = tl.load(AS + j * 512 + t, mask=t < T, other=0.0)
        sb = tl.load(BS + (tl.program_id(1) * W // 128) * (K // 128) + j)
        dot = tl.dot(a, tl.trans(b), out_dtype=tl.float32)
        acc += dot * (sa * sb)[:, None]
    tl.store(C + t[:, None] * N + n[None, :], acc, mask=t[:, None] < T)


class Shared:
    def __init__(self):
        self.h = torch.empty((512, 2560), device="cuda", dtype=torch.float32)
        self.q = torch.empty((512, 5120), device="cuda", dtype=torch.float8_e4m3fn)
        self.s = torch.empty((40, 512), device="cuda")

    def run(self, x, y, w1, w2, p1=0, p2=0, c1=(64, 128, 4, 3), c2=(64, 128, 4, 3)):
        t = x.size(0)
        for act, dst, src, ws, k, n, pow2, conf in [
            (False, self.h, x, w1, 5120, 2560, p1, c1),
            (True, y, self.h, w2, 1280, 5120, p2, c2),
        ]:
            m, w, warps, stages = conf
            bm, qw = (4, 1) if t == 160 else (8, 4)
            quant[(triton.cdiv(t, bm), k // 128)](src, self.q, self.s, t, k, act, pow2, bm, num_warps=qw)
            gemm[(triton.cdiv(t, m), n // w)](
                self.q,
                self.s,
                *ws,
                dst,
                t,
                n,
                k,
                m,
                w,
                num_warps=warps,
                num_stages=stages,
            )
