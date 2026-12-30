"""Per-function CE partitions for TileLang HGRTC kernels on SAIL PPU."""

import ctypes as ct
from functools import cache

import torch


def check(rc, where):
    if rc:
        raise RuntimeError(f"{where} failed with HG status {rc}")


def prepare_driver():
    # The HGRTC backend initializes its library on primary device 0.
    # Restore the caller's HG context before loading any kernel modules.
    from tilelang.jit.adapter.hgrtc.libgen import _get_hg_driver

    lib = ct.CDLL("libhggc.so")
    here = ct.c_void_p()
    check(lib.hgCtxGetCurrent(ct.byref(here)), "read active HG context")
    if not here:
        raise RuntimeError("Initialize the local PPU before preparing SP kernels")
    try:
        _get_hg_driver()
    finally:
        check(lib.hgCtxSetCurrent(here), "restore active HG context")


PROBE = r"""
static __device__ __forceinline__ void seen_cu(int* out) {
    unsigned u;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(u));
    if(threadIdx.x==0 && u<128) atomicOr((unsigned*)out+(u>>5),1u<<(u&31));
    asm volatile("ppu.nanosleep.u32 256;");
}
"""


@cache
def topology(device):
    import tilelang
    from tilelang.ppu import language as T

    @tilelang.jit(target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="hgrtc")
    def build():
        @T.prim_func
        def probe(out: T.Tensor((4,), T.int32)):
            with T.Kernel(128, threads=32) as _bx:
                T.import_source(PROBE)
                T.call_extern("void", "seen_cu", T.access_ptr(out[0], "rw"))

        return probe

    kernel = build()
    result = torch.zeros(4, device=device, dtype=torch.int32)
    lib = ct.CDLL("libhggc.so")
    raw = ct.c_int()
    check(lib.hgDeviceGetAttribute(ct.byref(raw), 202, device.index), "read CE mask")
    units = raw.value & 0xF0000000
    engines = raw.value & 0x3FFFF
    active = []
    for j in range(18):
        if engines & (1 << j):
            result.zero_()
            bind(kernel, units | (1 << j))
            kernel.adapter._wrap_forward_from_prebuild_lib(result, stream=torch.cuda.current_stream().cuda_stream)
            bits = sum((v & 0xFFFFFFFF) << (32 * k) for k, v in enumerate(result.tolist()))
            active.append((bits.bit_count(), 1 << j))
    active.sort()
    if [c for c, _ in active] != [3] + [4] * 9:
        raise RuntimeError(f"unexpected M890P CE layout {active}")
    return units, tuple(b for _, b in active)


def masks(count):
    units, active = topology(torch.device("cuda", torch.cuda.current_device()))
    return units | sum(active[:count]), units | sum(active[count:])


def bind(jit, mask, scratch=64640):
    # Bind once, before graph capture. The mask is part of the JIT key.
    (fn,) = jit.adapter.kernels.values()
    lib = ct.CDLL("libhggc.so")
    check(lib.hgFuncSetAttribute(fn, 130, ct.c_int(mask)), "bind HG_FUNC_ATTRIBUTE_DISPATCH_MASK")
    active = ct.c_int()
    if any(name.startswith("flow") for name in jit.adapter.kernels):
        check(lib.hgFuncSetAttribute(fn, 8, scratch), "set shared")
        check(lib.hgOccupancyMaxActiveBlocksPerMultiprocessor(ct.byref(active), fn, 128, scratch), "hgOccupancy")
        if active.value < 4:
            raise RuntimeError("Hardware SP needs four resident blocks per CU")
    return jit


def distinct_streams(count, first=None):
    """Keep stream pairs distinct even when PyTorch recycles a pool entry."""
    streams = {} if first is None else {first.cuda_stream: first}
    for _ in range(32):
        stream = torch.cuda.Stream()
        streams[stream.cuda_stream] = stream
        if len(streams) == count:
            return tuple(streams.values())
    raise RuntimeError("Not enough independent PPU streams for SP-MoE")


class HardwareFlow:
    """Launch the route, pack/compute and transfer/refill kernels on two streams."""

    def __init__(self, geometry, compact, trace, plan, stream, shared_blocks):
        from .pipeline import build_pipe
        from .dispatch import build_dispatch

        prepare_driver()
        ces = plan.comm_ces
        comm, main = masks(ces)
        scratch = 64640 if compact else 65408
        args = dict(geometry=geometry, grid=plan.blocks, trace=trace, compact=compact, ces=ces, shared_blocks=shared_blocks)
        # Dense work can delay any compute CTA. Publish the input on the
        # route grid first so its completion never waits for a pending CTA.
        self.pack_first = bool(shared_blocks or geometry.situ)
        route_mask = comm | main if self.pack_first else comm
        self.route = bind(build_dispatch(route_mask, self.pack_first, geometry), route_mask)
        # A replay source may itself be one of PyTorch's pooled streams.
        # Keep a second choice so mutually dependent kernels cannot be
        # enqueued on the same stream, even during graph capture.
        self.stream, self.spare = distinct_streams(2, stream)
        self.comm = bind(build_pipe(**args, hw=comm, comm=True), comm, scratch)
        self.main = bind(build_pipe(**args, hw=main, comm=False), main, scratch)
        if self.main is self.comm:
            raise RuntimeError("Expected two distinct HGRTC kernel handles")
        self.masks = comm, main

    def __call__(self, dispatch, *args, shared_args=None):
        cur = torch.cuda.current_stream()
        # The parent stream owns all input/output storage and joins the
        # auxiliary stream before the BF16 reduction. Both edges are captured.
        worker = self.spare if cur.cuda_stream == self.stream.cuda_stream else self.stream
        if not self.pack_first:
            worker.wait_stream(cur)
        self.route.adapter._wrap_forward_from_prebuild_lib(*dispatch, stream=cur.cuda_stream)
        if self.pack_first:
            worker.wait_stream(cur)
        self.main.adapter._wrap_forward_from_prebuild_lib(*args, *(shared_args or (0,) * 12), stream=worker.cuda_stream)
        self.comm.adapter._wrap_forward_from_prebuild_lib(*args, *((0,) * 12), stream=cur.cuda_stream)
        cur.wait_stream(worker)
