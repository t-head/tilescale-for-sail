"""Compatibility import for tilescale.ppu.runtime.transport.ipc."""

import sys

from .runtime.transport import ipc as _implementation

sys.modules[__name__] = _implementation
