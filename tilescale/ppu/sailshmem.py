"""Compatibility import for tilescale.ppu.runtime.transport.sailshmem."""

import sys

from .runtime.transport import sailshmem as _implementation

sys.modules[__name__] = _implementation
