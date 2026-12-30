# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""EP16 MXFP4 work queue and per-expert packet formats."""

import torch
import triton
import triton.language as tl

from . import dispatch as d
from . import pipeline
from .hardware import HardwareFlow


@triton.jit
def vector(
    local,
    state,
    lw,
    out,
    OFF: tl.constexpr,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    TOP: tl.constexpr,
    EXACT: tl.constexpr = False,
    SHARED=None,
):
    t = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    base = local.to(tl.pointer_type(tl.bfloat16))
    addr = base + OFF + (tl.load(state) & 1) * STRIDE
    addr = tl.multiple_of(addr, 16)
    total = tl.full([B], 0.0, tl.float32)
    for j in tl.static_range(TOP):
        w = tl.load(lw + t * TOP + j)
        x = tl.load(addr + (t * TOP + j) * H + col, mask=w != 0.0, other=0.0)
        if EXACT:
            total = tl.fma(x.to(tl.float32), w, total)
        else:
            total += x.to(tl.float32) * w
    if SHARED is not None:
        residual = SHARED.to(tl.pointer_type(tl.bfloat16))
        dense = tl.load(residual + t * H + col)
        total = total.to(tl.bfloat16).to(tl.float32) + dense.to(tl.float32)
    tl.store(out + t * H + col, total)


def prepare_matrix(pair, local, n, k, first):
    i = n // 2
    w, s = pair

    def perm(v):
        v = v.contiguous()
        if first:
            v = v.view(local, 2, i, -1).transpose(1, 2).contiguous()
            v = v.view(local, i // 32, 4, 8, 2, -1).transpose(2, 3).contiguous().view(local, n, -1)
        return v

    return perm(w).view(torch.int8), perm(s).view(torch.uint16).transpose(1, 2).contiguous()


def repack_matrix(pair):
    local = pair[0].shape[0]
    w, s = pair
    # Two independent K ranges keep the original tensor footprint.
    if w.shape[-1] <= 192:
        return w, s
    lo, hi = w.split([192, w.shape[-1] - 192], dim=-1)
    return torch.cat([lo.reshape(local, -1), hi.reshape(local, -1)], dim=1).view_as(w), s


def compact_matrix(w, sf):
    local, planes, n = sf.shape
    k = w.size(-1) * 2
    # Each K128 x N128 packet contains four K64 x N64 scale panels.
    x = sf.view(torch.uint8).view(local, planes // 2, 2, n // 128, 2, 128)
    origin = x.amin((1, 2, 4, 5))
    if (x.amax((1, 2, 4, 5)) - origin).max().item() > 3:
        return w, sf
    v = x - origin[:, None, None, :, None, None]
    code = v[:, :, 0, :, 0] | (v[:, :, 1, :, 0] << 2) | (v[:, :, 0, :, 1] << 4) | (v[:, :, 1, :, 1] << 6)
    from .packets import pack_panel

    # Interleave one 256-byte scale suffix with each N256 x K128
    # panel. Keep one exponent origin per N128 stripe, in register
    # read order. There are no value or scale conversions on replay.
    panels = pack_panel(w).view(local, n // 256, k // 128, 16384)
    offsets = code.reshape(local, k // 128, n // 256, 256).transpose(1, 2).view(torch.int8)
    packets = torch.cat((panels, offsets), dim=-1).view(local, n, k // 2 + k // 128)
    return packets, origin.to(torch.uint16).view(local, 1, n // 128)


class FlashExperts:
    """Own the fixed-address workspace used by all Flash row buckets."""

    def __init__(self, geometry, rank, window, public_ports, trace):
        self.geometry = geometry
        h, i, local, top = geometry.hidden, geometry.intermediate, geometry.local, geometry.topk
        self.ipc = window
        _, _, _, _, off, _, stride, _ = d.window_layout(geometry)
        peers = window.peers

        def buf(*shape, dt=torch.int32):
            return torch.zeros(shape, dtype=dt, device="cuda")

        rows = geometry.max_rows
        lw = buf(d.MAX_TOKENS, top, dt=torch.float32)
        state = self.state = buf(geometry.state_words)
        state[24:30].view(torch.int64).copy_(torch.tensor(public_ports[:3], dtype=torch.int64, device="cuda"))
        worker = self.hardware_stream = torch.cuda.Stream()
        queue = self.sp_queue = buf(rows // 64, 3)
        cnt = self.cnt = buf(local)
        base = buf(local + 1)
        pr = buf(local, 16)
        ignored = buf(local)
        tag = buf(rows, dt=torch.uint64)
        a = buf(rows, h // 2, dt=torch.uint8)
        sa = buf(h // 64, rows, dt=torch.uint16)
        m = buf(rows, i // 2, dt=torch.uint8)
        sm = buf(i // 64, rows, dt=torch.uint16)
        empty_x = buf(1, h, dt=torch.bfloat16)
        empty_idx = buf(1, top, dt=torch.int64)
        empty_w = buf(1, top, dt=torch.float32)
        kernels = {}

        def call(plan, x, ids, score, fc1, fc2, y, stats, shared_args):
            t = x.size(0)
            compact = fc1[1].size(1) == 1
            hw = plan.backend == "flash_hw"
            blocks = 40 if shared_args is not None else 0
            key = (plan, compact, blocks)
            if key not in kernels:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Warm up the Flash schedule before capture")
                if hw:
                    kernels[key] = HardwareFlow(geometry, compact, trace, plan, worker, blocks)
                else:
                    kernels[key] = (
                        d.build_dispatch(geometry=geometry),
                        pipeline.build_pipe(geometry=geometry, compact=compact, grid=plan.blocks),
                    )
            flow = kernels[key]
            if not t:
                x, ids, score = empty_x, empty_idx, empty_w
            fc1 = fc1[0].flatten(0, 1), fc1[1].flatten(0, 1)
            fc2 = fc2[0].flatten(0, 1), fc2[1].flatten(0, 1)
            dispatch_args = (
                x.view(torch.uint32),
                ids.view(-1),
                score,
                lw,
                peers,
                state,
                t,
                public_ports[3],
                rank,
                cnt,
                base,
                pr,
                queue,
                ignored if stats is None else stats,
                int(stats is not None),
            )
            flow_args = (
                a,
                sa,
                *fc1,
                m,
                sm,
                *fc2,
                tag,
                queue,
                base,
                pr,
                peers,
                state,
                rank,
                plan.fc2_lead,
                x.data_ptr() if hw and x.data_ptr() != public_ports[2] else 0,
                t,
            )
            if hw:
                flow(dispatch_args, *flow_args, shared_args=shared_args)
            else:
                dispatch, project = flow
                dispatch(*dispatch_args)
                project(*flow_args, *((0,) * 12))
            # The local mapping stays live until workspace teardown. The epoch
            # still selects the slot at replay time, including after an empty rank.
            if t:
                vector[(t, h // 256)](
                    self.ipc.local_address,
                    state,
                    lw,
                    y,
                    2 * (d.SYM_HEADER + off),
                    2 * stride,
                    256,
                    h,
                    top,
                    SHARED=shared_args[-2] if shared_args is not None else None,
                    num_warps=2,
                )

        self.call = call
