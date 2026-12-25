"""Zero-dependency 64-PPU cross-node MNNVL-64 IMEX symmetric memory manager.

Creates a CUDA-Graph-capturable ``peers`` int64 tensor of shape ``(ep_world,)`` across all 64 GPUs
in an IMEX MNNVL-64 domain using native CUDA/HGGC Driver VMM ``CU_MEM_HANDLE_TYPE_FABRIC``
(zero dependency on ``accl_moe``, ``deep_ep``, ``nvshmem``, or external shmem daemons).
"""

from __future__ import annotations

import ctypes
from contextlib import suppress
import os
import shutil
import subprocess
import tempfile
import fcntl
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from ..runtime.group import collectively

_CU_SRC = Path(__file__).resolve().parent / "ep64_mnnvl_vmm.cu"


def _cache_so_path() -> Path:
    override = os.environ.get("RSINFER_EP64_VMM_CACHE")
    if override:
        return Path(override)
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "tilescale" / "ep64" / "libmnnvl64_vmm.so"


def _find_nvcc() -> str:
    env_cxx = os.environ.get("CUDACXX")
    if env_cxx:
        return env_cxx
    default_ppu = Path("/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc")
    if default_ppu.is_file():
        return str(default_ppu)
    found = shutil.which("nvcc")
    if found:
        return found
    return str(default_ppu)


def _load_vmm_lib(pg: Any) -> ctypes.CDLL:
    from ..jit import compile_once, fingerprint

    flags = ["-O3", "-shared", "--compiler-options", "-fPIC", "-gencode=arch=compute_89,code=sm_89", "-lcuda"]

    def open_library(build=False):
        nvcc = _find_nvcc()
        digest = fingerprint(nvcc, flags, [_CU_SRC])
        path = _cache_so_path()
        if not os.environ.get("RSINFER_EP64_VMM_CACHE"):
            path = path.parent / digest[:24] / path.name
        if build:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists():
                    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                        output = Path(tmp) / path.name
                        subprocess.run([nvcc, *flags[:-1], str(_CU_SRC), flags[-1], "-o", str(output)], check=True)
                        output.replace(path)
        return ctypes.CDLL(str(path))

    lib = compile_once(lambda: open_library(True), pg, load=open_library)
    lib.mnnvl64_vmm_alloc_export.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_char_p,
    ]
    lib.mnnvl64_vmm_alloc_export.restype = ctypes.c_void_p
    lib.mnnvl64_vmm_import_map_all.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mnnvl64_vmm_import_map_all.restype = ctypes.c_int
    lib.mnnvl64_vmm_destroy.argtypes = [ctypes.c_void_p]
    lib.mnnvl64_vmm_destroy.restype = None
    return lib


class Mnnvl64SymmetricWindow:
    """Collective multi-node MNNVL-64 symmetric window across up to 64 PPU ranks."""

    def __init__(
        self,
        device: torch.device,
        nbytes: int,
        *,
        ep_rank: int,
        ep_world: int = 64,
        ep_group: Any = None,
    ) -> None:
        if not dist.is_initialized():
            raise RuntimeError("Mnnvl64SymmetricWindow requires initialized torch.distributed")
        pg = ep_group if ep_group is not None else dist.distributed_c10d._get_default_group()
        world_size = dist.get_world_size(pg)
        group_rank = dist.get_rank(pg)
        if world_size != ep_world or group_rank != ep_rank:
            raise RuntimeError(f"EP group mismatch: world={world_size} (expected {ep_world}), rank={group_rank} (expected {ep_rank})")

        self.device = torch.device(device)
        self.dev_id = self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.rank = int(ep_rank)
        self.world = int(ep_world)
        self.group = pg
        self._lib = _load_vmm_lib(pg)
        self._handle: int | None = None
        self._closed = False
        self.nbytes = 0
        self.local_address = 0
        self.peers: torch.Tensor | None = None

        with torch.cuda.device(self.device):
            try:

                def export():
                    alloc_bytes = ctypes.c_size_t(0)
                    my_fh = ctypes.create_string_buffer(64)
                    h = self._lib.mnnvl64_vmm_alloc_export(
                        self.rank,
                        self.world,
                        self.dev_id,
                        int(nbytes),
                        ctypes.byref(alloc_bytes),
                        my_fh,
                    )
                    if not h:
                        raise RuntimeError(f"rank {self.rank}: mnnvl64_vmm_alloc_export failed")
                    self._handle = int(h)
                    self.nbytes = int(alloc_bytes.value)
                    return my_fh.raw

                handle = collectively(pg, export, "fabric export")

                gathered: list[Any] = [None] * self.world
                dist.all_gather_object(gathered, handle, group=pg)
                all_fh = b"".join(gathered)
                if len(all_fh) != 64 * self.world:
                    raise RuntimeError(f"Expected {64 * self.world} fabric handle bytes, got {len(all_fh)}")

                def map_all():
                    peer_arr = (ctypes.c_uint64 * self.world)()
                    rc = self._lib.mnnvl64_vmm_import_map_all(ctypes.c_void_p(self._handle), all_fh, peer_arr)
                    if rc != 0:
                        raise RuntimeError(f"rank {self.rank}: mnnvl64_vmm_import_map_all failed rc={rc}")

                    peer_addrs = [int(peer_arr[p]) for p in range(self.world)]
                    self.local_address = peer_addrs[self.rank]
                    self.peer_addrs_host = (ctypes.c_uint64 * self.world)(*peer_addrs)
                    peer_i64 = [a - (1 << 64) if a >= (1 << 63) else a for a in peer_addrs]
                    self.peers = torch.tensor(peer_i64, device=self.device, dtype=torch.int64)
                    torch.cuda.synchronize(self.device)

                collectively(pg, map_all, "fabric import")
            except Exception:
                self.close()
                raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with torch.cuda.device(self.device):
            with suppress(Exception):
                torch.cuda.synchronize(self.device)
            if dist.is_initialized():
                with suppress(Exception):
                    dist.barrier(group=self.group)
            if self._handle is not None:
                with suppress(Exception):
                    self._lib.mnnvl64_vmm_destroy(ctypes.c_void_p(self._handle))
                self._handle = None
            self.peers = None
