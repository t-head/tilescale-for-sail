"""Checked HGGC launch boundary shared by the opt-in plans."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import torch

from ..._sdk_compat import API_BUILTIN_HEADER, INCLUDE_DIR
from ...jit import fingerprint
from ...runtime.group import agree


def build_library(filename, *headers):
    import fcntl

    source = Path(__file__).with_name(filename)
    root = Path(os.getenv("PPU_SDK", "/usr/local/PPU_SDK"))
    compiler = root / "bin/hgcc"
    flags = [
        "-x",
        "hg",
        "-arch=ppu_15",
        "-shared",
        "-Xcompiler=-fPIC",
        "-std=c++17",
        "-O3",
        f"-I{INCLUDE_DIR}",
        f"-L{root}/lib",
        "-lhggc",
    ]
    key = fingerprint(compiler, flags, [source, API_BUILTIN_HEADER, *(source.with_name(h) for h in headers)])
    cache = Path(os.getenv("TILELANG_CACHE_DIR", "~/.tilelang/cache")).expanduser() / "tilescale" / key
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "stream.so"
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                output = Path(tmp) / "stream.so"
                subprocess.run([compiler, *flags, source, "-o", output], check=True)
                output.replace(path)
    return ct.CDLL(str(path))


@lru_cache(None)
def library():
    lib = build_library("stream.hg")
    for name, pointers, integers in (
        ("combine", 3, 3),
        ("route8", 3, 6),
        ("sync8", 1, 1),
        ("finish_ar8", 3, 4),
        ("pull_ar8", 3, 3),
        ("pack_e4m3", 3, 3),
        ("peer_sum", 2, 4),
        ("attention_step", 4, 6),
        ("attention_merge", 2, 3),
        ("gated_delta_step", 7, 4),
    ):
        getattr(lib, name).argtypes = [ct.c_void_p] * (pointers + 1) + [ct.c_int] * integers
    lib.sync_peers.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
    return lib


def launch(name, *args):
    stream = torch.cuda.current_stream()
    status = getattr(library(), name)(stream.cuda_stream, *(arg.data_ptr() if torch.is_tensor(arg) else arg for arg in args))
    if status:
        raise RuntimeError(f"{name} failed with HGGC status {status}")


def check(tensor, shape, dtype=torch.bfloat16):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
        or not tensor.is_cuda
        or tensor.device.index != torch.cuda.current_device()
        or tensor.numel() >= 2**31
    ):
        raise ValueError(f"Expected contiguous {dtype} {shape} on the current PPU with 32-bit indexing")


class PeerPlan:
    """Symmetric buffers live until context exit. Use in identical order on all ranks."""

    def __init__(self, ctx, *signature, flag_count=1):
        from ...jit import compile_once

        agree((type(self).__name__, *signature), ctx.group)
        if ctx._stack is None or not 1 <= ctx.world_size <= 32:
            raise ValueError("Requires an active mapped group of 1 to 32 ranks")
        self.ctx, self.owner = ctx, ctx._stack
        self.stream = torch.cuda.current_stream(ctx.device)
        compile_once(library, ctx.group)
        self.flags = ctx.zeros_symmetric((flag_count,))

    def validate(self):
        if self.ctx._stack is not self.owner or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("The plan must run on its owning stream inside its original context")

    def sync(self):
        self.validate()
        launch("sync_peers", self.flags.peer_ptrs, self.ctx.rank, self.ctx.world_size)


def raw_device(stream):
    import tilelang
    import tvm_ffi

    return tilelang.tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), stream.device.index)


def compile_gemm(fn, ctx=None):
    """Use group compilation only when all ranks specialize the same shapes."""
    import tilelang
    from tilelang.transform import PassConfigKey

    options = {} if ctx is None else dict(compile_once=True, compile_group=ctx.group)
    kernel = tilelang.compile(
        fn,
        target="ppu",
        execution_backend="tvm_ffi",
        **options,
        pass_configs={PassConfigKey.TL_DISABLE_AIU_LOWER: False, PassConfigKey.TL_DISABLE_LDMAT_SWZL: False},
    )
    return kernel.adapter.get_exportable_executable().jit().main
