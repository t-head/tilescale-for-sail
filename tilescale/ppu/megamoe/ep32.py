# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in Qwen4.5 MXFP4 routed experts and concurrent block-FP8 shared MLP."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from ..ep16.qwen45 import Shared, _validate_shared
from ..ep64.ep64_mnnvl_shmem import Mnnvl64SymmetricWindow
from ..runtime.group import agree, collectively
from . import ep32_dispatch as d
from . import ep32_pipeline as pipeline
from .ep32_device import FC1_WEIGHT_ROWS_PER_TILE
from .placement import expert_layout


@triton.jit
def vector(
    local,
    state,
    lw,
    out,
    OFF: tl.constexpr,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
    PITCH: tl.constexpr,
):
    t = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    base = local.to(tl.pointer_type(tl.bfloat16))
    addr = base + OFF + (tl.load(state) & 1) * STRIDE
    addr = tl.multiple_of(addr, 16)
    total = tl.full([B], 0.0, tl.float32)
    for j in tl.static_range(10):
        w = tl.load(lw + t * 10 + j)
        x = tl.load(addr + (t * 10 + j) * PITCH + col, mask=w != 0.0, other=0.0)
        total += x.to(tl.float32) * w
    tl.store(out + t * 2560 + col, total)


@triton.jit
def vector_q(
    local,
    state,
    lw,
    out,
    q,
    rows,
    s,
    OFF: tl.constexpr,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
):
    t = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    base = local.to(tl.pointer_type(tl.bfloat16))
    addr = base + OFF + (tl.load(state) & 1) * STRIDE
    addr = tl.multiple_of(addr, 16)
    total = tl.full([B], 0.0, tl.float32)
    for j in tl.static_range(10):
        w = tl.load(lw + t * 10 + j)
        x = tl.load(addr + (t * 10 + j) * 2624 + col, mask=w != 0.0, other=0.0)
        total += x.to(tl.float32) * w
    y = total.to(tl.bfloat16)
    tl.store(out + t * 2560 + col, y)
    v = tl.reshape(y.to(tl.float32), (B // 128, 128))
    peak = tl.maximum(tl.max(tl.abs(v), axis=1), 1e-12)
    scale = tl.div_rn(peak, tl.full((B // 128,), 448.0, tl.float32))
    inv = tl.div_rn(tl.full((B // 128,), 1.0, tl.float32), scale)
    tl.store(s + (tl.program_id(1) * (B // 128) + tl.arange(0, B // 128)) * rows + t, scale)
    tl.store(q + t * 2560 + col, tl.reshape((v * inv[:, None]).to(tl.float8e4nv), (B,)))


def pack(fc1, fc2, *, group, placement=None, row12s=False):
    """Pack MXFP4 and stripe logical expert IDs before capture."""
    _check_group(group)
    world = 32
    local = 640 // world

    def transform(pair, n):
        w, s = pair
        if (
            w.device != torch.device("cuda", torch.cuda.current_device())
            or s.device != w.device
            or w.shape != (local, n, 1280)
            or w.dtype not in (torch.uint8, torch.int8)
            or s.shape != (local, n, 80)
            or s.dtype != torch.uint8
        ):
            raise ValueError("TileScale expects contiguous expert ownership, MXFP4 K32 and H=I=2560")

        def perm(v):
            v = v.contiguous()
            if n == 5120:
                v = v.view(local, 2, 2560, -1).transpose(1, 2).contiguous()
                v = v.view(local, 80, 4, 8, 2, -1).transpose(2, 3).contiguous().view(local, n, -1)
            return v

        return perm(w).view(torch.int8), perm(s).view(torch.uint16).transpose(1, 2).contiguous()

    def repack(pair, *, tiled_fc1=False):
        w, s = pair
        if tiled_fc1:
            rows = FC1_WEIGHT_ROWS_PER_TILE
            w = w.view(local, w.size(1) // rows, rows, 20, 64).transpose(2, 3).contiguous().view_as(w)
            return w, s
        # Two independent K ranges keep the original tensor footprint.
        lo, hi = w.split([192, 1088], dim=-1)
        return torch.cat([lo.reshape(local, -1), hi.reshape(local, -1)], dim=1).view_as(w), s

    def prepare():
        slots = None if placement is None else tuple(placement)
        targets, lookup = expert_layout(slots, dist.get_rank(group))
        return slots, targets, lookup, (transform(fc1, 5120), transform(fc2, 2560))

    slots, targets, lookup, prepared = collectively(group, prepare)
    agree((slots, row12s), group)
    lut = torch.tensor(lookup, device="cuda", dtype=torch.int32)
    owned = interleave(prepared, group, targets)
    local = len(targets)
    w1, s1 = repack(owned[0], tiled_fc1=True)
    w2, s2 = repack(owned[1])
    if row12s:
        from .ep32_scales import pack_scales

        s1, s2, origins = pack_scales(s1, s2)
        return (w1, s1, lut, origins), (w2, s2)
    return (w1, s1, lut), (w2, s2)


def interleave(weights, group, targets):
    world, local, chunk = 32, 20, 4

    def convert(z):
        assert z.shape[0] == local and z.is_contiguous()
        src = z.view(torch.uint8).view(local, -1)
        dst = src.new_empty((len(targets), src.size(1)))
        tmp = torch.empty((world * chunk, src.shape[1]), dtype=src.dtype, device=src.device)
        for first in range(0, local, chunk):
            dist.all_gather_into_tensor(tmp, src[first : first + chunk], group=group)
            for i, expert in enumerate(targets):
                owner, slot = divmod(expert, local)
                if first <= slot < first + chunk:
                    dst[i].copy_(tmp[chunk * owner + slot - first])
        return dst.view(z.dtype).view(-1, *z.shape[1:])

    return tuple(tuple(convert(z) for z in pair) for pair in weights)


def _check_group(group):
    if not dist.is_initialized() or dist.get_world_size(group) != 32 or dist.get_rank(group) < 0:
        raise ValueError("EP32 requires membership in a 32-rank fabric group")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare weights and workspace before graph capture")


class EP32Experts:
    """One reusable workspace for layers with independent packed placements."""

    def __init__(self, config, group, device):
        _check_group(group)
        world, local = 32, config.local_experts
        current = torch.device("cuda", torch.cuda.current_device())
        requested = torch.device(device) if device is not None else current
        if requested.type != "cuda" or requested.index not in (None, current.index):
            raise ValueError("Select the local PPU before constructing the plan")
        agree(config, group)
        self.config, self.device = config, current
        self.rank = r = dist.get_rank(group)
        _, _, _, _, off, _, stride, nb = d.window_layout(world)
        self.ipc = Mnnvl64SymmetricWindow(
            current,
            nb,
            ep_rank=r,
            ep_world=world,
            ep_group=group,
        )
        peers = self.ipc.peers

        def buf(*shape, dt=torch.int32):
            return torch.zeros(shape, dtype=dt, device="cuda")

        rows = config.max_rows
        nt = rows // 64
        lw = buf(512, 10, dt=torch.float32)
        state = buf(d.ST_TOTAL)
        cnt = buf(local)
        base = buf(local + 1)
        pr = buf(local, world)
        self.cnt = cnt
        ignored = buf(local)
        queue, ready = buf(nt, 3), buf(nt, 3)
        # ready holds two per-tile counters, reset by the dispatch planner.
        tag = buf(rows, dt=torch.uint64)
        a = buf(rows, 1280, dt=torch.uint8)
        sa = buf(40, rows, dt=torch.uint16)
        m = torch.zeros_like(a)
        sm = torch.zeros_like(sa)
        # All tiles use the same gather / FC1 / FC2 pipeline.
        # EP32 striped keeps enough ready Gather blocks to feed the projections.

        row12s = config.ep32_row12s
        if row12s:
            from .ep32_row12s import build_pack

            pack_routes = build_pack()
            codes = buf(160, 10)
        else:
            default_flow = pipeline.build_pipe(None)
        self.state = state
        new_disp = d.build_dispatch(row12s=row12s)
        no_pad = buf(512, dt=torch.uint8)
        self.x = buf(1, 2560, dt=torch.bfloat16)
        empty_idx = buf(1, 10, dt=torch.int32)
        empty_w = buf(1, 10, dt=torch.float32)
        self.shared = Shared()
        self.side = torch.cuda.Stream()
        self.start = torch.cuda.Event()
        self.stop = torch.cuda.Event()

        # Interleaving reduces the number of tiles on the busiest rank.
        # Keep enough independent FC1 work ahead of FC2 without starving Gather.

        def call(x, ids, score, fc1, fc2, y, stats, padding, quantized):
            t = x.size(0)
            if not t:
                x, ids, score = self.x, empty_idx, empty_w
            lut = fc1[2]
            origins = fc1[3] if row12s else 0
            if row12s:
                # Layer-local specialization by shape only. Never read a scale on replay.
                packed_up = fc1[1].size(1) == 20 if fc2[1].size(1) == 20 else None
                flow = pipeline.build_pipe(packed_up)
            else:
                flow = default_flow
            fc1 = fc1[0].view(-1, 1280), fc1[1].view(-1, 5120)
            fc2 = fc2[0].view(-1, 1280), fc2[1].view(-1, 2560)
            mask = no_pad[: max(t, 1)] if padding is None or not t else padding.view(torch.uint8)
            if row12s:
                pack_routes(x.view(torch.uint32), ids, lut, mask, codes, peers, state, r)
            new_disp(
                x.view(torch.uint32),
                ids,
                codes.view(-1) if row12s else ids.view(-1),
                lut,
                mask,
                score,
                lw,
                peers,
                state,
                t,
                local * world,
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
                origins,
                6,
                20,
            )
            if t and quantized is not None:
                q, scales = quantized
                vector_q[(t, 20)](
                    self.ipc.local_address,
                    state,
                    lw,
                    y,
                    q,
                    t,
                    scales,
                    2 * (2 * world * d.FLAG_STRIDE_U32 + off),
                    2 * stride,
                    128,
                    num_warps=1,
                )
            elif t:
                vector[(t, 10)](
                    self.ipc.local_address,
                    state,
                    lw,
                    y,
                    2 * (2 * world * d.FLAG_STRIDE_U32 + off),
                    2 * stride,
                    256,
                    2624,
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
        padding=None,
        quantized=None,
    ):
        if self.ipc is None:
            raise RuntimeError("EP32 plan is closed")
        t = x.shape[0]
        if self.config.ep32_row12s and t != 160:
            raise ValueError("row12s requires exactly 160 rows on every rank")
        if t > self.config.capacity:
            raise ValueError("EP32 input exceeds the configured capacity")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("EP32 plan belongs to another PPU")

        def check(v, shape, dtype, alignment=1):
            if v.shape != shape or v.dtype != dtype or not v.is_contiguous() or v.device != self.device or v.data_ptr() % alignment:
                raise ValueError(f"Expected contiguous {shape} {dtype} on {self.device}, alignment {alignment}")

        check(x, (t, 2560), torch.bfloat16, 16)
        check(out, (t, 2560), torch.bfloat16)
        check(ids, (t, 10), torch.int32)
        if padding is not None:
            check(padding, (t,), torch.bool)
        if quantized is not None:
            q, scales = quantized
            check(q, (t, 2560), torch.float8_e4m3fn)
            check(scales, (20, t), torch.float32)
        if len(l1) != (4 if self.config.ep32_row12s else 3) or len(l2) != 2:
            raise ValueError("Use pack_experts with the same EP32 configuration as the plan")
        check(l1[2], (640,), torch.int32)
        check(weights, (t, 10), torch.float32)
        if taken is not None:
            check(taken, (24,), torch.int32)
        planes = (l1[1].size(1), l2[1].size(1))
        if self.config.ep32_row12s:
            if planes not in ((40, 40), (40, 20), (20, 20)) or type(l1[3]) is not int or not 0 <= l1[3] <= 65535:
                raise ValueError("Invalid EP32 packed scale layout or origin")
        elif planes != (40, 40):
            raise ValueError("Standard EP32 requires full scale planes")
        for (w, sf), n, p in ((l1[:2], 5120, planes[0]), (l2, 2560, planes[1])):
            check(w, (24, n, 1280), torch.int8, 128)
            check(sf, (24, p, n), torch.uint16, 16)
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
                self.shared.run(shared_input, shared_output, *shared_weights, c1=(32, 128, 4, 3))
                self.stop.record(self.side)
        self.call(x, ids, weights, l1, l2, out, taken, padding, quantized)
        if overlap:
            cur.wait_event(self.stop)
        return out

    forward = __call__
