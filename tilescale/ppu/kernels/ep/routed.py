"""Fixed-route inference over a process group, including cross-host EP."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ...collectives import alltoallv
from ...jit import compile_once
from ...runtime.group import agree, collectively, gather
from ..native.peer import launch, library
from ..tp.projection import pack_fp8, unpack_fp8


class RoutedMLP:
    """Reuse one DispatchPlan for dispatch, two BF16 projections and weighted return.

    Construct collectively. Rebuild for new expert IDs. Inputs and scores may
    change on each call. The CPU implementation is a reference for Gloo.
    """

    def __init__(self, plan, up, down, *, precision="bf16"):
        self.plan, self.up, self.down = plan, up, down
        self.mx = precision == "mxfp8"
        self.device = plan.order.device
        self.native = self.device.type == "cuda"
        agree((precision, tuple(up.shape), tuple(down.shape), up.dtype, self.native), plan.group)

        def validate():
            e, h, i = up.shape
            if precision not in ("bf16", "mxfp8") or min(h, i) < 1 or (self.mx and h % 32):
                raise ValueError("Expected bf16 or mxfp8 with whole 32-channel blocks")
            if e != plan.local_experts or down.shape != (e, i, h):
                raise ValueError("Expected local [E,H,I] and [E,I,H] weights")
            if up.device != self.device or down.device != self.device or up.dtype != down.dtype:
                raise ValueError("Weights must share dtype and routing device")
            if self.native and (up.dtype != torch.bfloat16 or self.device.index != torch.cuda.current_device()):
                raise ValueError("Expected BF16 weights on the current PPU")
            if max(sum(plan.send), sum(plan.recv)) * (h + h // 32) >= 2**31:
                raise ValueError("Routing exceeds 32-bit indexing")
            return h

        self.h = collectively(plan.group, validate, "routed MLP")
        if self.native:
            compile_once(library, plan.group)
        # Exchange in rank order and compute in expert order. Keep duplicate
        # choices distinct even when they refer to the same expert.
        rows = torch.cat(plan.expert_rows)
        self.lengths = [len(part) for part in plan.expert_rows]
        self.send = (plan.order // plan.top_k).int()
        self.receive = rows.int()
        self.reply = rows.argsort().int()
        self.restore = plan.order.argsort().int()

        # For tiny, balanced workloads a pair of gathers has lower startup
        # cost. Exchange the two index maps once instead of permuting data
        # before each gather. Bound each replicated inbox across all ranks.
        sizes = gather((plan.tokens, len(rows)), plan.group)
        row_bytes = self.h + self.h // 32 if self.mx else 2 * self.h
        self.replicate = len(set(sizes)) == 1 and 0 < len(rows) * len(sizes) * row_bytes <= 256 * 1024
        if self.replicate:
            rank = dist.get_rank(plan.group)
            sources = alltoallv(self.send + rank * plan.tokens, plan.send, plan.recv, plan.group)
            destinations = alltoallv(self.reply + rank * len(rows), plan.recv, plan.send, plan.group)
            self.receive = sources.index_select(0, self.receive)
            self.restore = destinations.index_select(0, self.restore)
            self.send = torch.arange(plan.tokens, device=self.device, dtype=torch.int32)
            self.reply = torch.arange(len(rows), device=self.device, dtype=torch.int32)

    def _exchange(self, x, order, send, recv):
        if not self.replicate:
            return alltoallv(self._encode(x, order), send, recv, self.plan.group)
        wire = self._encode(x, order) if self.mx else x
        out = wire.new_empty((len(send) * len(wire), wire.size(1)))
        dist.all_gather_into_tensor(out, wire, group=self.plan.group)
        return out

    def _encode(self, x, order):
        if not self.native:
            data = x.index_select(0, order)
            if not self.mx:
                return data
            payload, scale = pack_fp8(data, mx=True)
            return torch.cat((payload.flatten(1), scale.flatten(1)), 1)
        wire = x.new_empty((len(order), self.h + (self.h // 32 if self.mx else 0)), dtype=torch.uint8 if self.mx else x.dtype)
        if len(order):
            launch("encode_routes", x, order, wire, len(order), self.h, int(self.mx))
        return wire

    def _decode(self, wire, order, scores=None):
        if not self.native:
            data = wire.index_select(0, order)
            if self.mx:
                payload = data[:, : self.h].unflatten(1, (-1, 32))
                data = unpack_fp8(payload, data[:, self.h :, None], self.up.dtype)
            if scores is None:
                return data
            return (data.view(*scores.shape, self.h).float() * scores[..., None]).sum(1).to(data.dtype)
        rows = len(order) if scores is None else self.plan.tokens
        out = self.up.new_empty((rows, self.h))
        if rows:
            launch("decode_routes", wire, order, scores, out, rows, self.plan.top_k, self.h, int(self.mx))
        return out

    def _project(self, x, weights):
        if min(self.lengths) == max(self.lengths):
            return torch.bmm(x.view(len(weights), self.lengths[0], x.size(1)), weights).flatten(0, 1)
        return torch.cat([part @ w for part, w in zip(x.split(self.lengths), weights.unbind(), strict=True)])

    def __call__(self, x, scores):
        p = self.plan
        if x.shape != (p.tokens, self.h) or x.dtype != self.up.dtype or x.device != self.device or not x.is_contiguous():
            raise ValueError("Expected contiguous activations matching the plan")
        if (
            scores.shape != (p.tokens, p.top_k)
            or scores.dtype != torch.float32
            or scores.device != self.device
            or not scores.is_contiguous()
        ):
            raise ValueError("Expected contiguous FP32 scores matching the plan")
        if self.native and torch.cuda.current_device() != self.device.index:
            raise ValueError("Run on the plan's device")
        incoming = self._exchange(x, self.send, p.send, p.recv)
        hidden = self._project(self._decode(incoming, self.receive), self.up)
        result = self._project(F.silu(hidden), self.down)
        returned = self._exchange(result, self.reply, p.recv, p.send)
        return self._decode(returned, self.restore, scores)
