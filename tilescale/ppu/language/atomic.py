"""Release publication to a local or mapped peer signal."""

from tilelang.ppu import language as T


def notify(signal, value, *, scope="system", memory_order="release"):
    return T.atomic_store(signal, value, scope=scope, memory_order=memory_order)


def signal_add(signal, delta, *, scope="system", memory_order="acq_rel"):
    return T.atomic_add(signal, delta, scope=scope, memory_order=memory_order)
