def ep64_initial_order() -> list[int]:
    """E448 with 384 masters and 64 replicas. Keep the duplicate owners 32 ranks apart."""
    order: list[int] = []
    for rank in range(64):
        # Each rank handles two half-load slots and five full-load slots under uniform routing.
        order.extend((rank, (rank + 32) % 64))
        order.extend(range(64 + 5 * rank, 69 + 5 * rank))
    return order


def balanced_order(counts):
    """Use one previous histogram, without reading or synchronizing current GPU work."""
    if not isinstance(counts, list) or len(counts) != 384 or any(type(x) is not int or x < 0 for x in counts) or not sum(counts):
        raise ValueError("Expected 384 nonnegative integer expert counts with positive sum")
    priority = sorted(range(384), key=lambda e: (-counts[e], e))
    hot = priority[:64]
    bins = [[hot[r], hot[63 - r]] for r in range(64)]
    # Two half-load copies on different hosts. Track twice the predicted slot load.
    load = [sum(counts[i] for i in b) for b in bins]
    for base in range(64, 384, 64):
        ranks = sorted(range(64), key=lambda r: (load[r], r))
        for r, e in zip(ranks, priority[base : base + 64]):
            bins[r].append(e)
            load[r] += 2 * counts[e]
    return [i for b in bins for i in b]
