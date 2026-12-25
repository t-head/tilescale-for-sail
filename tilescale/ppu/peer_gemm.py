"""Compatibility import for tilescale.ppu.kernels.tp.peer_gemm."""

import sys

from .kernels.tp import peer_gemm as _implementation

sys.modules[__name__] = _implementation
