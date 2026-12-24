"""Compatibility import for tilescale.ppu.kernels.ep.ep8_routed_experts."""

import sys

from .kernels.ep import ep8_routed_experts as _implementation

sys.modules[__name__] = _implementation
