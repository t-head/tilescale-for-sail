"""Collective search on cold calls. Runtime dispatch needs no coordination on a hit."""

from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist

from ..profiler.distributed_timing import measure
from ..runtime.group import agree, collectively, gather
from ..runtime.topology import Topology


def _key(value):
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), str(value.dtype), tuple(value.stride()))
    return value


def _read(path, count):
    try:
        winner = json.loads(path.read_text())["winner"]
        if type(winner) is int and 0 <= winner < count:
            return winner
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def _publish(path, winner, stats):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump({"winner": winner, "timings": stats}, tmp)
    os.replace(tmp.name, path)


def autotune(
    configs, key, *, group=None, objective="max_rank_p50", warmup=3, samples=10, cache_dir=None, version="1", check=None, runner=None
):
    """Tune a pure, replayable callable. Keys are argument names. Inputs must be rank-compatible.

    For lazy JIT factories, runner(kernel) must execute the compiled kernel.
    All ranks enter the same cold calls. A check callback takes one result and raises on mismatch.
    """
    metrics = {"max_rank_p50": "p50_us", "max_rank_p95": "p95_us"}
    configs = list(configs)
    if not configs or objective not in metrics:
        raise ValueError("Need candidate configurations and a supported objective")
    cache = Path(cache_dir or os.getenv("TILELANG_CACHE_DIR", "~/.tilelang/cache")).expanduser() / "distributed_tune"

    def decorate(fn):
        signature = getattr(fn, "signature", None) or inspect.signature(fn)
        source = getattr(fn, "func_source", None) or inspect.getsource(fn)
        winners = {}

        @wraps(fn)
        def run(*args, **kwargs):
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            params = {k: _key(bound.arguments[k]) for k in key}
            pg = group if group is not None else dist.group.WORLD
            device = next((x.device for x in bound.arguments.values() if isinstance(x, torch.Tensor)), None)
            if device is None:
                # Lazy kernel factories often take only shape parameters. Follow the
                # process group, even when Gloo tests run on a host with visible PPUs.
                device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend(pg) == "nccl" else torch.device("cpu")
            local_key = (pg, device, json.dumps(params, sort_keys=True))
            if local_key not in winners:
                topology = Topology.discover(pg, device)
                hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
                identity = (source, version, torch.__version__, gather(hardware, pg), str(topology), configs, params, objective)
                digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                path = cache / (agree(digest, pg) + ".json")
                hits = gather(_read(path, len(configs)), pg)
                winner = hits[0]
                if winner is None or len(set(hits)) != 1:
                    paths = {i: (lambda config=c: fn(*args, **kwargs, **config)) for i, c in enumerate(configs)}
                    if runner is not None:
                        kernels = {i: collectively(pg, build, "build candidate") for i, build in paths.items()}
                        paths = {i: (lambda kernel=k: runner(kernel)) for i, k in kernels.items()}
                    if check is not None:
                        for candidate in paths.values():
                            collectively(pg, lambda candidate=candidate: check(candidate()), "candidate check")
                    stats = measure(paths, warmup, samples, device, group=pg)
                    winner = min(stats, key=lambda i: stats[i][metrics[objective]])
                    leader = [m.host for m in topology.members].index(topology.members[dist.get_rank(pg)].host)
                    collectively(pg, lambda: _publish(path, winner, stats) if dist.get_rank(pg) == leader else None, "publish tuning cache")
                winners[local_key] = configs[winner]
            return fn(*args, **kwargs, **winners[local_key])

        run.best_configs = winners
        return run

    return decorate
