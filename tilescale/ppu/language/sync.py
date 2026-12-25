"""Wait on integer generations without inserting an implicit block barrier."""

from tilelang.ppu import language as T


def _pending(observed, expected, relation):
    if relation == "eq":
        return observed != expected
    if relation == "ne":
        return observed == expected
    if relation == "ge":
        return observed < expected
    if relation == "gt":
        return observed <= expected
    if relation == "le":
        return observed > expected
    if relation == "lt":
        return observed >= expected
    raise ValueError(f"Unknown wait relation {relation}")


@T.macro
def wait(signal, expected, relation="eq", scope="system", memory_order="acquire", backoff=0, max_spins=0, rank=-1, slot=-1):
    observed = T.alloc_var(signal.dtype)
    observed = T.atomic_load(signal, memory_order=memory_order, scope=scope)
    spins = T.alloc_var(T.int32, init=0)
    while _pending(observed, expected, relation):
        if max_spins:
            spins += 1
            if spins >= max_spins:
                T.evaluate(T.call_extern("int32", "tl_wait_timeout", rank, slot, expected, observed))
        if backoff:
            T.evaluate(T.call_extern("int32", "__nanosleep", T.uint32(backoff)))
        observed = T.atomic_load(signal, memory_order=memory_order, scope=scope)
    return observed


def consume_token(index, token):
    """Use the returned integer index in the dependent load, e.g. x[consume_token(i, t)]."""
    if isinstance(index, int):
        index = T.int32(index)
    return T.call_extern(str(index.dtype), "tl_consume_token", index, token)


@T.macro
def wait_eq(signal, expected, scope="system", memory_order="acquire", backoff=0):
    return wait(signal, expected, "eq", scope, memory_order, backoff)


@T.macro
def wait_ge(signal, expected, scope="system", memory_order="acquire", backoff=0):
    return wait(signal, expected, "ge", scope, memory_order, backoff)


@T.macro
def wait_ne(signal, expected, scope="system", memory_order="acquire", backoff=0):
    return wait(signal, expected, "ne", scope, memory_order, backoff)


@T.macro
def wait_gt(signal, expected, scope="system", memory_order="acquire", backoff=0):
    return wait(signal, expected, "gt", scope, memory_order, backoff)


@T.macro
def wait_le(signal, expected, scope="system", memory_order="acquire", backoff=0):
    return wait(signal, expected, "le", scope, memory_order, backoff)


@T.macro
def wait_lt(signal, expected, scope="system", memory_order="acquire", backoff=0):
    return wait(signal, expected, "lt", scope, memory_order, backoff)
