"""Compatibility import for tilescale.ppu.kernels.tp.gemm_reduce_scatter."""

import sys

from .kernels.tp import gemm_reduce_scatter as _implementation

sys.modules[__name__] = _implementation
