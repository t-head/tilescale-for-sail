"""Compatibility import for tilescale.ppu.kernels.tp.ready_gemm."""

import sys

from .kernels.tp import ready_gemm as _implementation

sys.modules[__name__] = _implementation
