"""PPU MegaMoE. Bind a callable once, before capturing any graphs."""

from .api import mega_moe, pack_experts
from .config import MegaMoEConfig, select_schedule

__all__ = ["MegaMoEConfig", "create_megamoe", "select_schedule", "mega_moe", "pack_experts"]


def create_megamoe(config, *, group=None, device=None, profile="auto", weights=None, session=None, stack=None, workspace=None):
    """Build a collective plan. See examples/ppu/fusion/megamoe for call contracts.

    EP8 full takes a caller-owned SailShmem session, ExitStack and load-time
    weights. EP16 full takes raw tensors per call. Routed plans take physical
    IDs (logical for Qwen4.5), scores, two packed projections, optional
    cumulative counters and output. Use mega_moe for the output-first API.
    EP8 prefill accepts an optional borrowed DeepGEMM symmetric workspace.
    EP64 exposes forward_routed with V5 (W4A8) or RSInfer MXFP4 (W4A4) tensors.
    """
    schedule = select_schedule(config, profile)
    if workspace is not None and not schedule.is_prefill:
        raise ValueError("Only EP8 prefill accepts a symmetric workspace")
    if schedule.backend == "ep8":
        if weights is None or session is None or stack is None:
            raise ValueError("Full EP8 requires weights, session and stack")
        if session.world != config.ep_size or group is not None or device is not None:
            raise ValueError("EP8 group and device are supplied by the eight-rank SailShmem session")
        from ..ep8_megamoe import DslMegaMoE

        return DslMegaMoE(weights, session, stack)

    if any(x is not None for x in (weights, session, stack)):
        raise ValueError("Only full EP8 accepts load-time weights and a SailShmem session")
    if schedule.is_prefill:
        from .prefill import PrefillExperts

        return PrefillExperts(config, schedule, group, device, workspace)
    if schedule.backend == "qwen45":
        if config.ep_size == 32:
            from .ep32 import EP32Experts

            return EP32Experts(config, group, device)
        from ..ep16.qwen45 import Qwen45Experts

        return Qwen45Experts(config, group, device)
    if schedule.backend == "ep64":
        from ..ep64 import create

        return create(config, group=group, device=device)
    if config.mode == "full":
        from ..ep16 import MegaMoE

        return MegaMoE(group=group, device=device, profile=schedule.backend)

    from .routed import RoutedExperts

    return RoutedExperts.from_config(config, schedule, group, device)
