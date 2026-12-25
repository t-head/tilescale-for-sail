"""Setup coordination. Every participant must execute the same sequence of stages."""

import torch.distributed as dist


def gather(value, group=None):
    items = [None] * dist.get_world_size(group)
    dist.all_gather_object(items, value, group=group)
    return items


def agree(value, group=None):
    items = gather(value, group)
    if any(item != items[0] for item in items):
        raise ValueError(f"Inconsistent group configuration: {items}")
    return items[0]


def collectively(group, fn, stage="setup"):
    error = None
    try:
        value = fn()
    except Exception as exc:
        error = f"rank {dist.get_rank(group)}: {type(exc).__name__}: {exc}"
    errors = [item for item in gather(error, group) if item]
    if errors:
        raise RuntimeError(f"{stage} failed: " + ", ".join(errors))
    return value
