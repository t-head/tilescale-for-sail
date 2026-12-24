"""Compatibility import for tilescale.ppu.kernels.tp.q_projection."""

import sys

from .kernels.tp import q_projection as _implementation

sys.modules[__name__] = _implementation
