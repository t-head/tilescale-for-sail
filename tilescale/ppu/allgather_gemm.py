"""Compatibility import for tilescale.ppu.kernels.tp.allgather_gemm."""

import sys

from .kernels.tp import allgather_gemm as _implementation

sys.modules[__name__] = _implementation
