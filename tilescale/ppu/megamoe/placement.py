# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Host-side routing tables. No dependence on model names or layer indices."""


def expert_layout(placement, rank, *, world=32, experts=640, slots_per_rank=24):
    """Resolve a global slot-major placement into weight IDs and a source LUT.

    Physical slot s lives on rank s % world at local index s // world.
    Replicas rotate across source ranks. Empty slots are packed with a dummy
    copy of expert zero but are never selected by the table.
    """
    if any(type(x) is not int or x < 1 for x in (world, experts, slots_per_rank)):
        raise ValueError("Expected positive integral layout dimensions")
    if type(rank) is not int or not 0 <= rank < world or world * slots_per_rank < experts:
        raise ValueError("Invalid rank or insufficient physical slots")
    count = world * slots_per_rank
    if placement is None:
        placement = tuple(range(experts)) + (-1,) * (count - experts)
    if len(placement) != count:
        raise ValueError(f"Expected {count} physical slots")
    copies = [[] for _ in range(experts)]
    for slot, expert in enumerate(placement):
        if type(expert) is not int or not -1 <= expert < experts:
            raise ValueError(f"Invalid logical ID at slot {slot}")
        if expert >= 0:
            copies[expert].append(slot)
    if not all(copies):
        raise ValueError("Every logical expert must have a physical slot")
    targets = [max(0, e) for e in placement[rank::world]]
    lookup = [ids[(rank + e) % len(ids)] for e, ids in enumerate(copies)]
    return targets, lookup
