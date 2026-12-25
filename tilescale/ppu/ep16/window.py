"""Compatibility exports for the shared fabric transport."""

from ..runtime.group import collectively
from ..runtime.transport.fabric import FabricWindow

__all__ = ["FabricWindow", "collectively"]
