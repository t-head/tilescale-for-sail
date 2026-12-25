"""Build only the stages requested by one bucket, outside graph capture."""

from __future__ import annotations

import ctypes
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from . import stages

_FLAGS = (
    "-std=c++17",
    "-shared",
    "-O3",
    "-DNDEBUG",
    "-DUSE_HGGC",
    "-DUSE_CLANG",
    "-DUSE_ACWRAPPER",
    "-dopt",
    "3",
    "-arch=ppu_15",
    "-Xcompiler",
    "-fPIC",
    "-ftemplate-depth=8192",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-Xllvm",
    "-ppu-patch-fence-ppu=false",
    "-Xllvm",
    "-wno-loop-miss-transform",
    "-Xllvm",
    "-ppu-cg-to-kp1=true",
    "-Xllvm",
    "-ppu-fix-uninit=true",
    "-Xllvm",
    "-ppu-simt-branch=false",
    "-x",
    "hg",
)

# Keep the SAIL MMA reuse and register allocation policy for the projections.
_EP8_L2_EXTRA_FLAGS = (
    "-Xllvm",
    "-ppu-pref-mma-reuse=true",
    "-Xllvm",
    "-ppu-pref-fma-reuse=true",
    "-Xllvm",
    "-ppu-force-warpage=true",
    "-Xllvm",
    "-regalloc=pbqp",
    "-Xllvm",
    "-ppu-reassign-subregs=true",
    "-Xllvm",
    "-ppu-adjust-tsm-valu-war=13",
    "-Xllvm",
    "-ppu-blksync-nb-schedule-boundary=true",
    "-Xllvm",
    "-sort-copy-before-coalesce",
)

_SDK_HEADERS = (
    "impls/sm89_fp4_fp4_mega_moe.cuh",
    "impls/fp4_mega_moe_dispatch.cuh",
    "impls/mega_moe_copy.cuh",
    "impls/expert_preprocess.cuh",
    "epilogue/mega_moe_l2_epilogue.cuh",
    "epilogue/fp4_epilogue_silu_and_mul_post_quant.cuh",
    "comm/barrier.cuh",
    "layout/mega_moe.cuh",
    "scheduler/sm89_mega_moe.cuh",
    "scheduler/mega_moe_common.cuh",
    "impls/mega_moe_pre_dispatch.cuh",
    "layout/dispatch_layout.cuh",
)


def _sdk_paths(dg: Any) -> tuple[Path, Path]:
    root = Path(os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or "/usr/local/PPU_SDK")
    compiler = Path(os.environ.get("DG_JIT_HGCC_COMPILER") or root / "bin/hgcc")
    return compiler, Path(dg.__file__).resolve().parent / "include"


def _find_host_gcc_bits_utility() -> Path | None:
    """Return host GCC's real ``bits/utility.h`` on GCC >= 12.

    PPU ``hgcc`` injects ``hggc_patch/bits/utility.h`` (which uses Clang's ``__make_integer_seq``)
    into both device and host passes; routing only the host ``g++`` pass via ``-Xcompiler -I`` to
    GCC's real ``bits/utility.h`` fixes ``std::make_integer_sequence`` / ``std::_Build_index_tuple``
    on GCC-13+ while leaving device Clang compilation untouched.
    """
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx:
        try:
            proc = subprocess.run([cxx, "-dumpversion"], text=True, capture_output=True, check=False)
            if proc.returncode == 0:
                raw_ver = proc.stdout.strip()
                major_str = raw_ver.split(".")[0]
                if major_str.isdigit() and int(major_str) >= 12:
                    for ver_dir in (raw_ver, major_str):
                        cand = Path("/usr/include/c++") / ver_dir / "bits/utility.h"
                        if cand.is_file():
                            return cand
        except OSError:
            pass
    root = Path("/usr/include/c++")
    if root.is_dir():
        cands: list[tuple[int, Path]] = []
        for entry in root.iterdir():
            ver_part = entry.name.split(".")[0]
            if ver_part.isdigit() and int(ver_part) >= 12:
                util = entry / "bits/utility.h"
                if util.is_file():
                    cands.append((int(ver_part), util))
        if cands:
            cands.sort(key=lambda item: item[0])
            return cands[-1][1]
    return None


def host_gcc_shim_text() -> str:
    """Return deterministic shim header content for GCC >= 12 hosts, or empty string."""
    real_util = _find_host_gcc_bits_utility()
    return f'#include "{real_util}"\n' if real_util is not None else ""


def write_host_gcc_shim(tmp_path: Path, shim_text: str) -> list[str]:
    """Write ``bits/utility.h`` into ``tmp_path/host_shim`` and return host-only ``hgcc`` flags."""
    if not shim_text:
        return []
    host_shim_dir = tmp_path / "host_shim"
    shim_hdr = host_shim_dir / "bits" / "utility.h"
    shim_hdr.parent.mkdir(parents=True, exist_ok=True)
    shim_hdr.write_text(shim_text)
    return ["-Xcompiler", f"-I{host_shim_dir}"]


def compiler_flags(cc: Path) -> tuple[str, ...]:
    """Support the SAIL SDK's CUDA compatibility driver for CUDA-flavoured DeepGEMM headers."""
    if cc.name != "nvcc":
        return _FLAGS
    # This is the SAIL wrapper, not NVIDIA nvcc. Keep the PPU codegen options.
    replacements = {"hg": "cu", "-arch=ppu_15": "-arch=sm_89"}
    aliases = (
        "FuncAttributeMaxDynamicSharedMemorySize",
        "FuncSetAttribute",
        "LaunchKernel",
        "OccupancyMaxActiveBlocksPerMultiprocessor",
        "Stream_t",
        "Success",
        "GetLastError",
    )
    return (
        *(replacements.get(flag, flag) for flag in _FLAGS),
        "-D__ppu_bfloat16=__nv_bfloat16",
        "-D__ppu_bfloat162=__nv_bfloat162",
        *(f"-Dhggc{name}=cuda{name}" for name in aliases),
    )


def compile_module(cc, inc, code, flags):
    flags = [*compiler_flags(cc), f"-I{inc / 'actlize_v1.0.0'}", f"-I{inc}", *flags]
    shim = host_gcc_shim_text()
    from ...jit import fingerprint

    digest = fingerprint(cc, flags, [inc / "deep_gemm" / name for name in _SDK_HEADERS], code.encode(), shim.encode())
    cache = Path(os.environ.get("TILELANG_CACHE_DIR", "~/.tilelang/cache")).expanduser()
    folder = cache / "megamoe" / digest[:24]
    folder.mkdir(parents=True, exist_ok=True)
    so = folder / "prefill.so"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                path = Path(tmp)
                host_flags = write_host_gcc_shim(path, shim)
                cu = path / "kernel.cu"
                cu.write_text(code)
                subprocess.run([cc, *host_flags, *flags, cu, "-o", cu.with_suffix(".so")], check=True)
                cu.with_suffix(".so").replace(so)
    return so


def _scatter_source(inc: Path, source: str) -> str:
    # Compile an isolated translation unit. Reject a changed SDK rather than
    # quietly timing the default store or modifying an installed header.
    kernel = "deep_gemm/impls/sm89_fp4_fp4_mega_moe.cuh"
    scatter = "deep_gemm/epilogue/mega_moe_l2_epilogue.cuh"
    body = (inc / kernel).read_text()
    epi = (inc / scatter).read_text()
    store = "__ppu_remote_store_bulk_volatile_b32x4(\n                                reinterpret_cast<volatile void*>(destination),"
    entry = f"#include <{kernel}>"
    hook = f"#include <{scatter}>"
    if (source.count(entry), body.count(hook), epi.count(store)) != (1, 1, 1):
        raise RuntimeError("EP8 scatter needs compatible DeepGEMM 1.1.0 headers")
    helper = stages.SCATTER
    epi = epi.replace(store, "ts_scatter_bf16x8(destination,")
    return source.replace(entry, body.replace(hook, helper + "\n" + epi))


def compile_stage(dg, schedule, down):
    cc, inc = _sdk_paths(dg)
    bm = schedule.tile_rows
    large = schedule.backend in ("prefill_packed", "prefill_cross")
    cross = schedule.backend == "prefill_cross"
    defs = dict(DOWN=int(down), RANKS=8, G=52, T=32768, COPY=0, STRIPE=0, SPLIT_COMBINE=int(down), SPLITS=1, GROUP=128)
    if down:
        defs.update(BM=128, BN=256, BK=128, WM=64, WN=64, STAGES=3, PIPE=1)
    else:
        defs.update(BM=256, BN=256, BK=128, WM=64, WN=64, STAGES=3, PIPE=0, COPY=3, STRIPE=16)
    if bm in (32, 64):
        defs.update(
            BM=bm,
            BN=256,
            BK=64,
            WM=32,
            WN=64,
            STAGES=3,
            PIPE=0,
            COPY=0 if down else 6,
            STRIPE=0 if down else 16,
        )
    flags = [] if bm < 256 and not down else list(_EP8_L2_EXTRA_FLAGS)
    flags.extend(f"-DW4_{k}={v}" for k, v in defs.items())
    code = Path(__file__).with_name("projection.hg").read_text()
    if down:
        code = _scatter_source(inc, code)
    if large:
        if bm != 256 or (down and not (defs["PIPE"] and defs["SPLIT_COMBINE"])):
            raise RuntimeError("Unexpected large prefill projection")
        if down:
            code = stages.pack_returns(stages.fc2(code, inc))
            # All large buckets share this nonblocking FC2 handoff.
            code = stages.publish_after_store(code)
        else:
            code = stages.interleave(stages.fc1(code, inc), inc)
            code = stages.pair_rows(stages.defer_half_tile(stages.batch_scale_writes(code)))
    if cross:
        if not large or flags.count("-regalloc=pbqp") != 1:
            raise RuntimeError("Unexpected EP8 prefill profile")
        code = stages.release_bf16(code) if down else stages.cross_tile(code)
        flags = [flag.replace("-regalloc=pbqp", "-regalloc=greedy") for flag in flags]
    return _load(compile_module(cc, inc, code, flags), down)


def _load(path: Path, split_combine: bool) -> tuple[ctypes.CDLL, int, tuple[int, ...]]:
    lib = ctypes.CDLL(str(path))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.w4_prepare.argtypes = [ptr, ptr]
    lib.w4_run.argtypes = [ptr, integer, integer, integer, ctypes.c_float, ptr, ptr, ptr, ptr, ptr]
    if split_combine:
        lib.w4_combine.argtypes = [ptr, integer, integer, integer, ptr, ptr]
    limits, offsets = (integer * 3)(), (ctypes.c_int64 * 6)()
    rc = lib.w4_prepare(limits, offsets)
    if rc or limits[2] < 1:
        raise RuntimeError(f"unsupported EP8 SAIL launch resource usage {rc}, {tuple(limits)}")
    return lib, limits[2], tuple(offsets)
