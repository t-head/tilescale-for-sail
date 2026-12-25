"""Group-local ranks, visible device identities and peer capabilities."""

import ctypes
from dataclasses import dataclass
import os
import socket

import torch
import torch.distributed as dist

from .group import collectively, gather


@dataclass(frozen=True)
class Member:
    rank: int
    host: str
    device: str
    identity: str


def node_id():
    return os.getenv("GROUP_RANK") or socket.gethostname()


def _member(device):
    identity = str(device)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        if getattr(props, "uuid", None):
            identity = str(props.uuid)
        else:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            if visible:
                identity = visible.split(",")[device.index].strip()
    return Member(dist.get_rank(), node_id(), str(device), identity)


def _native_atomics(src, dst):
    from .transport.ipc import load_hggc_runtime

    try:
        query = load_hggc_runtime().hggcDeviceGetP2PAttribute
    except (RuntimeError, AttributeError, OSError):
        return None
    value = ctypes.c_int()
    # HGGC CUDA-compatible native atomic support attribute.
    if query(ctypes.byref(value), 3, src, dst):
        return None
    return bool(value.value)


@dataclass(frozen=True)
class Topology:
    members: tuple
    peer_access: tuple
    native_atomics: tuple

    @property
    def local(self):
        return len({m.host for m in self.members}) == 1

    @classmethod
    def discover(cls, group, device):
        members = tuple(gather(collectively(group, lambda: _member(device)), group))
        if device.type == "cuda" and len({(m.host, m.identity) for m in members}) != len(members):
            raise ValueError("Multiple ranks on one PPU")

        def probe():
            if device.type != "cuda":
                return (None,) * len(members), (None,) * len(members)
            visible = {_member(torch.device("cuda", i)).identity: i for i in range(torch.cuda.device_count())}
            access, atomics = [], []
            for member in members:
                dst = visible.get(member.identity) if member.host == node_id() else None
                if dst is None:
                    access.append(None)
                    atomics.append(None)
                elif device.index == dst:
                    access.append(True)
                    atomics.append(True)
                else:
                    access.append(torch.cuda.can_device_access_peer(device.index, dst))
                    atomics.append(_native_atomics(device.index, dst) if access[-1] else False)
            return tuple(access), tuple(atomics)

        rows = gather(collectively(group, probe), group)
        return cls(members, tuple(r[0] for r in rows), tuple(r[1] for r in rows))
