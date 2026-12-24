"""Collective setup and teardown outside captured graphs."""

from contextlib import ExitStack

import torch
import torch.distributed as dist

from .allocator import allocate
from .group import agree, collectively
from .topology import Topology
from .workspace import Workspace


class DistributedContext:
    def __init__(self, group=None, *, device=None, backend="auto", require_atomics=False):
        self.group = group if group is not None else dist.group.WORLD
        self.rank = dist.get_rank(self.group)
        self.world_size = dist.get_world_size(self.group)
        self.device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)

        def validate():
            if self.device.type != "cuda" or self.device.index != torch.cuda.current_device():
                raise ValueError("Set the current PPU device before creating a context")

        collectively(self.group, validate)
        agree((backend, require_atomics), self.group)
        self.topology = Topology.discover(self.group, self.device)
        if backend == "auto":
            backend = "ipc" if self.topology.local else "fabric"
        if backend not in ("ipc", "sailshmem", "fabric"):
            raise ValueError(f"Unknown transport {backend}")
        if backend != "fabric" and not self.topology.local:
            raise ValueError("Cross-node mappings require fabric")
        if backend != "fabric" and any(False in row for row in self.topology.peer_access):
            raise RuntimeError("The group lacks full peer access")
        if require_atomics and not all(all(row) for row in self.topology.native_atomics):
            raise RuntimeError("Native remote atomic support unavailable or unconfirmed")
        self.backend = backend
        self._stack = None
        self.workspace = Workspace(self)

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("Context already active")
        with ExitStack() as stack:
            if self.backend == "ipc":
                from .transport.ipc import IpcRuntime

                self.transport = collectively(self.group, IpcRuntime)
            elif self.backend == "sailshmem":
                from .transport.sailshmem import SailShmem

                session = collectively(self.group, lambda: SailShmem(self.device, group=self.group))
                self.transport = stack.enter_context(session)
            else:
                from .transport.fabric import FabricWindow

                self.transport = FabricWindow
            self._stack = stack.pop_all()
        return self

    def _allocate(self, shape, dtype, zero):
        if self._stack is None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Allocate inside an active context before graph capture")
        return self._stack.enter_context(allocate(self, shape, dtype, zero))

    def empty_symmetric(self, shape, dtype=torch.bfloat16):
        return self._allocate(shape, dtype, False)

    def zeros_symmetric(self, shape, dtype=torch.int64):
        return self._allocate(shape, dtype, True)

    def close(self):
        if self._stack is not None:
            self.workspace.buffers.clear()
            stack, self._stack = self._stack, None
            stack.close()

    def __exit__(self, *args):
        self.close()
