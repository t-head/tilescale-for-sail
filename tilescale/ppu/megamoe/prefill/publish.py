"""TileLang W4A4 publication. Imported only by the EP8 prefill plan."""

# pyright: reportMissingImports=false, reportInvalidTypeForm=false, reportUntypedFunctionDecorator=false
from importlib import import_module
from pathlib import Path
from typing import Any

from tilelang.ppu import language as T

tilelang = import_module("tilelang")


def generate(rows: int, blocks: int, threads: int, width: int) -> str:
    workers = threads - 32
    assert 5120 % (width * workers) == 0 and threads >= 192
    stride = blocks * threads
    count = (32768 - rows) * 6

    @T.prim_func
    def issue(
        A: T.Tensor((rows, 5120), "uint16"),
        B: T.Tensor((rows, 6), "int64"),
        C: T.Tensor((rows, 6), "float32"),
        P: T.Tensor((9,), "int64"),
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding()
            sf = T.alloc_shared((320,), "uint8", scope="shared")
            dest = T.alloc_shared((12,), "int32", scope="shared")
            gen = T.call_extern("uint32", "ts_epoch", P.data)
            block = bx
            # All data CTAs share padding work, avoiding an eight-CTA tail.
            if T.bool(count > 0):
                for i in T.serial(T.ceildiv(count, stride)):
                    j = rows * 6 + i * stride + block * threads + tx
                    if j < 32768 * 6:
                        T.call_extern("void", "ts_pad", P.data, j)
            for i in T.serial(T.ceildiv(rows, blocks)):
                t = block + i * blocks
                b = i % 2
                if t < rows:
                    if tx < workers:
                        for q in T.unroll(5120 // (workers * width)):
                            T.call_extern("void", "ts_quant", P.data, A.data, sf.data, t, b, q * workers * width, width)
                    else:
                        if tx < workers + 6:
                            lane = tx - workers
                            dest[b * 6 + lane] = T.call_extern("int32", "ts_slot", P.data, gen, B.data, C.data, t * 6 + lane)
                    T.sync_threads()
                    if tx < 192:
                        slot = dest[b * 6 + tx // 32]
                        if slot >= 0:
                            T.call_extern("void", "ts_send", P.data, gen, sf.data, t, b, tx // 32, slot)
            T.call_extern("void", "ts_release", P.data, gen)

    return tilelang.lower(issue, target={"kind": "ppu", "arch": "ppu_15"}).kernel_source


def compile_input(dg: Any, rows: int) -> Path:
    from .build import compile_module, _sdk_paths

    cc, inc = _sdk_paths(dg)
    blocks, threads, width = 156, 352, 16
    src = Path(__file__).with_name("publish.h").read_text()
    if tilelang.__file__ is None:
        raise RuntimeError("TileLang PPU headers are required for EP8 prefill")
    root = Path(tilelang.__file__).parent
    generated = generate(rows, blocks, threads, width)
    i = generated.index('extern "C" __global__')
    preamble = generated[:i]
    if cc.name == "nvcc":
        # The issue kernel uses only builtins and the helpers in publish.h.
        # Do not mix native HGGC headers with the SAIL CUDA wrapper's runtime.
        preamble = "#include <cuda_runtime.h>\nusing uchar = unsigned char;\n"
        src = src.removeprefix("#include <hggc_runtime.h>\n")
    code = (
        preamble
        + src
        + "\n"
        + generated[i:]
        + f"""
extern "C" int launch(ushort* a,int64_t* b,float* c,int64_t* p,hggcStream_t stream){{
    issue_kernel<<<{blocks},{threads},0,stream>>>(a,b,c,p);
    return int(hggcGetLastError());
}}
"""
    )
    flags = [
        f"-I{root / 'src'}",
        f"-I{root / '3rdparty' / 'cutlass' / 'include'}",
        "-DINPUT_E_LOCAL=52",
        "-DINPUT_CAPACITY=32768",
        "-DINPUT_RANKS=8",
    ]
    return compile_module(cc, inc, code, flags)
