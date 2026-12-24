"""Collective, named workspaces retain stable addresses across graph replays."""

import torch

from .group import agree


class Workspace:
    def __init__(self, ctx):
        self.context = ctx
        self.buffers = {}

    def reserve(self, name, shape, dtype=torch.uint8):
        agree((name, tuple(shape), str(dtype)), self.context.group)
        if name not in self.buffers:
            self.buffers[name] = self.context.empty_symmetric(shape, dtype)
        buf = self.buffers[name]
        if buf.local.shape != torch.Size(shape) or buf.local.dtype != dtype:
            raise ValueError(f"Cannot resize live workspace {name}")
        return buf
