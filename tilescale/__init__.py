"""Distributed operators for TileLang on SAIL PPU."""


def autotune(*args, **kwargs):
    """Tune a distributed, replayable callable across the participating ranks."""
    from .ppu.autotuner import autotune as distributed_autotune

    return distributed_autotune(*args, **kwargs)
