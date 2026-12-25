"""Compatibility import for tilescale.ppu.kernels.tp.norm_push."""

import sys

from .kernels.tp import norm_push as _implementation

sys.modules[__name__] = _implementation
