"""Stream-ordered access to mapped symmetric allocations in a process group."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch

from ...jit import compile_once
from ._runtime import PeerPlan, build_library


def device_header():
    """HGGC include file for device-side operations on mapped pointer tables."""
    return Path(__file__).with_name("peer.h")


@lru_cache(None)
def library():
    lib = build_library("routing.hg", "peer.h")
    for name, pointers, integers in (
        ("move_bytes", 3, 5),
        ("decode_local", 6, 5),
        ("decode_combine", 4, 4),
        ("dispatch_rows", 7, 8),
        ("encode_routes", 3, 3),
        ("decode_routes", 4, 4),
        ("prepare_tiles", 6, 6),
        ("scatter_rows", 4, 5),
        ("reduce_routes", 4, 7),
    ):
        getattr(lib, name).argtypes = [ctypes.c_void_p] * (pointers + 1) + [ctypes.c_int] * integers
    return lib


def launch(name, *args):
    stream = torch.cuda.current_stream()
    status = getattr(library(), name)(stream.cuda_stream, *(v.data_ptr() if torch.is_tensor(v) else v for v in args))
    if status:
        raise RuntimeError(f"{name} failed with HGGC status {status}")


class Mailbox(PeerPlan):
    """One symmetric inbox per team member. Only one writer per inbox at a time.

    Operations enqueue on the construction stream. Epochs increase per sender.
    Use team_sync before reusing a slot. quiet orders local completion on the
    consumer stream without blocking the host.
    """

    def __init__(self, ctx, shape, dtype=torch.bfloat16):
        super().__init__(ctx, tuple(shape), str(dtype))
        compile_once(library, ctx.group)
        self.inbox = ctx.empty_symmetric(shape, dtype)
        self.signals = ctx.zeros_symmetric((ctx.world_size,))
        if self.inbox.local.nbytes >= 2**31 - 256:
            raise ValueError("Mailbox exceeds 32-bit indexing")

    def _move(self, op, peer, value, epoch=0):
        self.validate()
        local = self.inbox.local
        if not 0 <= peer < self.ctx.world_size:
            raise ValueError("Invalid team rank")
        if value.device != local.device or value.shape != local.shape or value.dtype != local.dtype or not value.is_contiguous():
            raise ValueError("Expected a contiguous tensor matching the inbox")
        if op in (2, 3) and not 0 < epoch < 2**31:
            raise ValueError("Epoch must be a positive int32")
        launch("move_bytes", self.inbox.peer_ptrs, value, self.signals.peer_ptrs, peer, local.nbytes, op, self.ctx.rank, epoch)

    def put_nbi(self, peer, value):
        self._move(0, peer, value)

    def get_nbi(self, peer, out):
        self._move(1, peer, out)

    def put_signal(self, peer, value, epoch):
        self._move(2, peer, value, epoch)

    def wait_until(self, sender, epoch):
        self._move(3, sender, self.inbox.local, epoch)
        return self.inbox.local

    def quiet(self):
        if self.ctx._stack is not self.owner:
            raise RuntimeError("Mailbox context closed")
        torch.cuda.current_stream(self.ctx.device).wait_stream(self.stream)

    def team_sync(self):
        self.validate()
        launch("move_bytes", None, None, self.flags.peer_ptrs, 0, self.ctx.world_size, 4, self.ctx.rank, 0)
