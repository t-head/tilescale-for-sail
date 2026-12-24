"""Coordinate cold compilation, leaving kernel launches rank-local."""

import hashlib
from pathlib import Path
import subprocess

import torch.distributed as dist

from ..runtime.group import collectively, gather
from ..runtime.topology import node_id


def fingerprint(compiler, flags, files, *sources):
    digest = hashlib.sha256()
    version = subprocess.check_output([str(compiler), "--version"])
    for part in (version, str(compiler).encode(), repr(tuple(flags)).encode(), *sources):
        digest.update(hashlib.sha256(part).digest())
    for path in files:
        path = Path(path)
        digest.update(hashlib.sha256(path.name.encode()).digest())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def compile_once(build, group=None, *, load=None):
    """Warm a shared node-local disk cache before peers open their own handles."""
    nodes = gather(node_id(), group)
    leader = nodes.index(node_id()) == dist.get_rank(group)
    first = collectively(group, lambda: build() if leader else None, "node compilation")
    return collectively(group, lambda: first if leader else (load or build)(), "cache load")


def precompile(build, configs, group=None):
    """Warm all specializations in the supplied collective order."""
    from ..runtime.group import agree

    configs = agree(list(configs), group)
    return [compile_once(lambda config=config: build(**config), group) for config in configs]
