"""TileScale SP-MoE. Use 'from tilescale.ppu import sp_moe'."""

from .schedule import Schedule, Shape, select_schedule

__all__ = [
    "Shape",
    "Schedule",
    "select_schedule",
    "SPSymmBuffer",
    "fp8_fp4_sp_moe",
    "get_symm_buffer_for_sp_moe",
    "transform_weights_for_sp_moe",
    "FP4SPSymmBuffer",
    "fp4_fp4_sp_moe",
    "get_symm_buffer_for_fp4_sp_moe",
    "transform_weights_for_fp4_sp_moe",
]


def __getattr__(name):
    if name in ("fp4_sp", "sp"):
        from importlib import import_module

        return import_module(f".{name}", __name__)
    if name not in __all__:
        raise AttributeError(name)
    if name == "transform_weights_for_sp_moe":
        from .packing import transform_weights_for_sp_moe

        return transform_weights_for_sp_moe
    from . import api

    return getattr(api, name)
