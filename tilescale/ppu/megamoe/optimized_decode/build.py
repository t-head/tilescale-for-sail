"""Compile the fixed-shape PPU projection and transport kernels on first use."""

import ctypes
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path

BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)


@lru_cache(maxsize=16)
def load_library(ep: int, capacity: int):
    """Build outside graph capture. Peers sharing a cache compile only once."""
    import fcntl

    if ep not in (4, 8) or capacity not in BUCKETS:
        raise ValueError(f"Unsupported decode configuration {(ep, capacity)}")
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    compiler = sdk / "bin/hgcc"
    kernels = Path(__file__).resolve().parent / "kernels"
    source = kernels / "decode.hg"
    include = kernels.parents[2] / "include"
    flags = [
        "-x",
        "hg",
        "-arch=ppu_15",
        "-shared",
        "-Xcompiler=-fPIC",
        "-std=c++17",
        "-O3",
        "-DTS_HIDDEN=4096",
        "-DTS_INTERMEDIATE=1024",
        f"-DTS_LOCAL={512 // ep}",
        f"-DTS_RANKS={ep}",
        "-DTS_TOP=10",
        "-DTS_CLAMP=10.0f",
        "-DTS_STAGED=1",
        "-DTS_TILE_ROWS=16",
        f"-DTS_CAPACITY={capacity}",
    ]
    digest = hashlib.sha256(subprocess.check_output([str(compiler), "--version"]))
    digest.update(repr(flags).encode())
    headers = [include / f for f in ("api_builtin.h", "ppu_cg_helpers.h", "ppu_mxfp4_helpers.h")]
    for path in (source, kernels.parents[1] / "shape.h", *headers, *sorted(kernels.glob("*.h"))):
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    cache = Path(os.environ.get("TILELANG_CACHE_DIR", "~/.tilelang/cache")).expanduser()
    cache = cache / "megamoe" / "optimized_decode" / digest.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / "decode.so"
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            tmp = cache / "decode.tmp.so"
            subprocess.run([str(compiler), *flags, str(source), "-o", str(tmp), f"-L{sdk}/lib", "-lhggc"], check=True)
            tmp.replace(library)
    return ctypes.CDLL(str(library))
