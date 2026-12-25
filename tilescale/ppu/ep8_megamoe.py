"""Compatibility import for tilescale.ppu.kernels.ep.ep8_megamoe."""

import sys

from .kernels.ep import ep8_megamoe as _implementation

sys.modules[__name__] = _implementation
