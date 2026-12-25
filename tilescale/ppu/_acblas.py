"""Compatibility import for tilescale.ppu.kernels.tp._acblas."""

import sys

from .kernels.tp import _acblas as _implementation

sys.modules[__name__] = _implementation
