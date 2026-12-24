"""Compatibility import for tilescale.ppu.kernels.tp.allreduce_rmsnorm."""

import sys

from .kernels.tp import allreduce_rmsnorm as _implementation

sys.modules[__name__] = _implementation
