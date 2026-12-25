"""RSInfer EP64 W4A8 and W4A4 Decode. Importing the planner needs no device or SDK."""

from .ep64_policy import Ep64RegimePolicy, W4A4Policy, ep64_e448_schedule, philox_policy, select_ep64_regime, w4a4_policy
from .placement import balanced_order, ep64_initial_order

__all__ = [
    "Ep64RegimePolicy",
    "W4A4Policy",
    "w4a4_policy",
    "balanced_order",
    "create",
    "e448_policy",
    "ep64_initial_order",
    "philox_policy",
    "select_ep64_regime",
]


def e448_policy(tokens, *, uniform_batch):
    """Select the measured E448 plan using the same global token bound on all ranks.

    Use uniform_batch only for the deterministic balanced routing pattern.
    For skewed batches, place the experts from history or use native EPLB first.
    """
    base = select_ep64_regime(tokens, uniform_batch=uniform_batch, e_local=7, topk=6)
    return ep64_e448_schedule(
        base,
        tokens,
        uniform_batch,
        profiled=True,
        pipeline=True,
        fc2_stream=True,
        mid_stream=True,
    )


def _check_e448_layout(group, activation_bits, philox, capacity):
    """Fail collectively before exchanging incompatible FABRIC handles."""
    import torch.distributed as dist

    settings = (activation_bits, philox, capacity)
    peers = [None] * 64
    dist.all_gather_object(peers, settings, group=group)
    if any(peer != settings for peer in peers):
        raise ValueError("EP64 E448 requires matching activation bits, Philox mode and capacity on all ranks")


def create(config, *, group=None, device=None):
    """Collectively open a 64-rank FABRIC window. The caller owns close()."""
    import torch
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size(group) != 64:
        raise ValueError("EP64 requires an initialized 64-rank process group")
    rank = dist.get_rank(group)
    if rank < 0:
        raise ValueError("Current process is not in the EP64 group")

    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if config.ep64_activation_bits == 4:
        from .w4a4 import TileScaleEp64W4A4MegaMoE

        _check_e448_layout(group, 4, False, config.capacity)
        return TileScaleEp64W4A4MegaMoE(device, rank, group, config.capacity)
    from .ep64_moe import TileScaleEp64W4A8MegaMoE

    return TileScaleEp64W4A8MegaMoE(
        device,
        ep_rank=rank,
        ep_group=group,
        experts_per_rank=config.local_experts,
        topk=config.top_k,
        decode_max_tokens=config.capacity,
        **({"philox": True} if config.ep64_philox else {}),
    )
