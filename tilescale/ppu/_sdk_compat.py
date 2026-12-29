"""Helpers for locating and embedding the PPU SDK compatibility header."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

INCLUDE_DIR = Path(__file__).resolve().parent / "include"
API_BUILTIN_HEADER = INCLUDE_DIR / "api_builtin.h"


@lru_cache(maxsize=1)
def api_builtin_source() -> str:
    """Return the PPU SDK compatibility header text for inline JIT sources."""
    return API_BUILTIN_HEADER.read_text(encoding="utf-8")
