"""HGGC extension and the launch ABI emitted by the PPU TVM-FFI backend."""

from functools import lru_cache
import os
from pathlib import Path
import re
import shlex

ROOT = Path(__file__).resolve().parent
SYMBOL = b"atrex_ppu_ep16_megamoe_persistent_kernel"
ARGUMENTS = (
    "x_v",
    "gate_w",
    "router_w",
    "shared_gu",
    "shared_dn",
    "gu",
    "gs",
    "dn",
    "ds",
    "gb",
    "db",
    "logits",
    "ids",
    "weights",
    "shared_gu_part",
    "act_v",
    "shared_result",
    "routed_out",
    "layer_out",
    "peers",
    "epochs",
    "state",
    "desc",
    "ap_v",
    "asp",
    "dp_v",
    "dbytes",
    "clocks",
)


def include_flags(*headers):
    return " ".join("-include " + shlex.quote(str(ROOT.parent / "include" / h)) for h in headers)


def header_flags():
    return "--dopt=3 " + include_flags("ppu_cg_helpers.h", "warp_router.cuh", "small_bf16_projection.h")


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load

    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    return load(
        name="tilescale_ep16_hggc",
        sources=[str(ROOT / "launch.cpp"), str(ROOT / "fabric.cpp")],
        extra_include_paths=[str(sdk / "include")],
        extra_cflags=["-O2"],
        extra_ldflags=[f"-L{sdk}/lib", "-lhggc", "-lc10_cuda"],
    )


def launch_description(kernel, blocks, min_blocks):
    """Read the host wrapper and device image belonging to this compilation."""
    cached = getattr(kernel, "_tilelang_cache_path", None)
    if cached is None:
        cached = getattr(kernel.adapter, "libpath", None)
        if cached:
            cached = Path(cached).parent
    if not cached:
        raise RuntimeError("EP16 requires the TileLang TVM-FFI disk cache")
    entry = Path(cached)
    host = (entry / "host_kernel.cu").read_text()
    slots = re.findall(r"stack_ffi_any\)\[(\d+)\]\.v_ptr\) = (\w+);", host)
    order = tuple(ARGUMENTS.index(name) for _, name in slots)
    if [int(i) for i, _ in slots] != list(range(len(order))) or len(set(order)) != len(order) or len(order) not in (26, 27):
        raise RuntimeError("Unsupported EP16 tensor argument layout")
    values = dict(re.findall(r"stack_ffi_any\)\[(\d+)\]\.v_int64\) = \(\(int64_t\)(\w+)\);", host))
    index = len(order)
    grid, threads, y, z, shared = [int(values[str(i)]) for i in range(index + 1, index + 6)]
    if values[str(index)] != "rank" or (grid, threads, y, z) != (blocks, 128, 1, 1) or shared > 262144 // min_blocks:
        raise RuntimeError("Unsupported EP16 persistent launch geometry")
    exported = (entry / "executable.so").read_bytes()
    for match in re.finditer(b"\x7fELF", exported):
        pos = match.start()
        if int.from_bytes(exported[pos + 18 : pos + 20], "little") == 270 and SYMBOL in exported[pos:]:
            return exported[pos:], shared, order
    raise RuntimeError("Missing PPU device image in the compiled TVM-FFI module")
