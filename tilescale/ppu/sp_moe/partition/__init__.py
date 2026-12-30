"""EP16 Flash partitioned kernels for W4A8 and the PTPC branch."""

from functools import lru_cache
from pathlib import Path
import ctypes as ct
import struct

import tilelang
from tilelang.ppu import language as T
import torch

from ..flash.hardware import bind, check, masks, prepare_driver, distinct_streams
from ..schedule import Schedule


def _bits(v):
    return struct.unpack("i", struct.pack("f", v))[0]


def _ptr(v):
    return 0 if v is None else v.data_ptr()


@lru_cache(maxsize=128)
def compile_stage(role, grid, mask, order=0):
    path = Path(__file__).parent
    source = "#define TS_NATURAL 0\n"
    source += f"// HG dispatch mask {mask}\n"
    source += "\n".join((path / (x + ".cuh")).read_text() for x in ("block", "layout", "epilogue", "routes", "project", "stage", "entry"))
    if role == 8:
        source += "\n" + (path / "inline.cuh").read_text()
    signature = f"ts_stage<{1 if role == 8 else role},{order}>"
    threads = 512 if role == 0 else 320 if role == 2 else 128
    size = 42496 if role in (1, 4, 9) else 49152 if role == 3 else 128
    if role == 8:
        size = 55296
    words = 68 + 2 * 24

    @tilelang.jit(
        target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="hgrtc", pass_configs={"tl.disable_thread_storage_sync": True}
    )
    def build():
        @T.prim_func
        def partition_stage(
            peers: T.Tensor((16,), T.int64),
            state: T.Tensor((words,), T.int32),
            rank: T.int32,
            tokens: T.int32,
            x: T.int64,
            ids: T.int64,
            scores: T.int64,
            y: T.int64,
            stats: T.int64,
            first: T.int64,
            second: T.int64,
            flags: T.int32,
            inv1: T.int32,
            inv2: T.int32,
            limit: T.int32,
            a: T.int64,
            sa: T.int64,
            mid: T.int64,
            sm: T.int64,
            queue: T.int64,
            rows: T.int64,
            credits: T.int64,
            trace: T.int64,
            dx: T.int64,
            ds: T.int64,
            dw1: T.int64,
            ds1: T.int64,
            dw2: T.int64,
            ds2: T.int64,
            act: T.int64,
            dm: T.int64,
            dms: T.int64,
            result: T.int64,
            lut: T.int64,
            lead: T.int32,
            capacity: T.int32,
            scale_offset: T.int32,
            route_offset: T.int32,
            return_offset: T.int32,
            rows_limit: T.int32,
        ):
            with T.Kernel(grid, threads=threads) as _block:
                T.import_source(source)
                scratch = T.alloc_shared((size // 128, 32), T.uint32)
                if role == 8:  # noqa: SIM102 - specialize before lowering the runtime CTA predicate
                    if _block < 40:
                        T.call_extern(
                            "void",
                            "ts_flash::inline_ptpc",
                            T.access_ptr(scratch[0, 0], "rw"),
                            _block,
                            T.access_ptr(state[40], "rw"),
                            trace,
                            dx,
                            ds,
                            dw1,
                            ds1,
                            dw2,
                            ds2,
                            act,
                            dm,
                            dms,
                            result,
                            lut,
                        )
                T.call_extern(
                    "void",
                    signature,
                    T.access_ptr(peers[0], "r"),
                    T.access_ptr(state[0], "rw"),
                    T.access_ptr(scratch[0, 0], "rw"),
                    rank,
                    tokens,
                    x,
                    ids,
                    scores,
                    y,
                    stats,
                    first,
                    second,
                    flags,
                    inv1,
                    inv2,
                    limit,
                    a,
                    sa,
                    mid,
                    sm,
                    queue,
                    rows,
                    credits,
                    trace,
                    dx,
                    ds,
                    dw1,
                    ds1,
                    dw2,
                    ds2,
                    act,
                    dm,
                    dms,
                    result,
                    lut,
                    lead,
                    capacity,
                    scale_offset,
                    route_offset,
                    return_offset,
                    rows_limit,
                )

        return partition_stage

    prepare_driver()
    jit = build()
    if mask:
        bind(jit, mask)
    (fn,) = jit.adapter.kernels.values()
    lib = ct.CDLL("libhggc.so")
    if size >= 42496:
        check(lib.hgFuncSetAttribute(fn, 8, size), "set partition scratch")
    active = ct.c_int()
    check(lib.hgOccupancyMaxActiveBlocksPerMultiprocessor(ct.byref(active), fn, threads, size), "query partition residency")
    return jit, active.value


def run(jit, args, stream):
    jit.adapter._wrap_forward_from_prebuild_lib(*args, stream=stream.cuda_stream)


def args_for_shared(b, dense):
    if dense is None:
        return (0,) * 11
    return tuple(t.data_ptr() for t in (b.shared_x, b.shared_x_sf, *dense[0], *dense[1], *b._shared_scratch, b._lut))


def prepare(b):
    prepare_driver()
    b._lut = None
    if b.num_shared_experts:
        gate = torch.arange(65536, device=b._device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
        b._lut = (gate * gate.sigmoid()).bfloat16().float()
    b._placement = torch.zeros(22, device=b._device, dtype=torch.int32) if b._trace else None
    if b._fp8:
        b._work_streams = distinct_streams(3)
        b._credits = torch.zeros((3, b.shape.rows // 64), dtype=torch.int32, device=b._device)
        b._lead = 20


def _get(b, role, grid, mask, order=0):
    key = (role, grid, mask, order)
    if key not in b._loaded:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up each partition and row bucket before capture")
        b._loaded[key] = compile_stage(*key)
    return b._loaded[key]


def partitioned(b, y, pairs, x, ids, scores, stats, limit, fast, dense):
    t = y.size(0)
    ces = b.dispatch_ces
    comm, main = masks(ces)
    # The fused-off CU belongs to the first CE chosen by masks().
    producers = 4 * ces - 1
    units = 40 - 4 * ces
    use_dense = dense is not None and t > 0
    integrated = use_dense and t == 160 and limit == 10.0
    shared = 0 if integrated else 36 if use_dense else 0
    workers = units * 4 - shared
    # Role 9 handles both the row exchange and routed work in a single
    # launch. Four 128-thread CTAs per communication CU replace one of 512.
    if integrated:
        route, _ = _get(b, 9, 4 * producers, comm, 2)
    else:
        route, _ = _get(b, 0, producers, comm, 2 if use_dense else 0)
    project, occupancy = _get(b, 8 if integrated else 1, workers, main)
    if integrated and occupancy * units < workers:
        raise RuntimeError(f"Not enough resident blocks: {occupancy}")
    if not integrated:
        assist, _ = _get(b, 4, 4 * producers, comm)
    combine, _ = _get(b, 2, 320 if t <= 160 else 512 if t <= 256 else 1024, 0)
    if shared:
        layer, se_occupancy = _get(b, 3, shared, main)
        refill, _ = _get(b, 1, shared, main)
        if min(occupancy, se_occupancy) * units < workers + shared:
            raise RuntimeError("Insufficient residency for concurrent routing and shared projection")
    (w1, i1), (w2, i2) = pairs
    flags = int(w1.ndim == 2) + 2 * int(w2.ndim == 2) + 4 * int(fast)
    a, sa, middle, sm = b._scratch
    args = (
        b._peers,
        b._state,
        b.rank_idx,
        t,
        _ptr(x),
        ids.data_ptr(),
        scores.data_ptr(),
        y.data_ptr(),
        _ptr(stats),
        w1.data_ptr(),
        w2.data_ptr(),
        flags,
        _bits(i1),
        _bits(i2),
        _bits(float("inf") if limit is None else limit),
        *(_ptr(v) for v in (a, sa, middle, sm, b._queue, b._ordered, b._credits, b._placement)),
        *args_for_shared(b, dense if use_dense else None),
        b._lead,
        b.shape.capacity,
        b.layout.x_sf,
        b.layout.routes,
        b.layout.returns,
        b.shape.rows,
    )
    parent = torch.cuda.current_stream()
    worker, se = [s for s in b._work_streams if s.cuda_stream != parent.cuda_stream][:2]
    worker.wait_stream(parent)
    if shared:
        se.wait_stream(parent)
    run(route, args, parent)
    if shared:
        run(layer, args, se)
    run(project, args, worker)
    if not integrated:
        run(assist, args, parent)
    if shared:
        run(refill, args, se)
        parent.wait_stream(se)
    parent.wait_stream(worker)
    run(combine, args, parent)
    b.schedule = Schedule("fp8_hw", 64, 0, workers, b._lead, ces)


def shared_args(b, dense):
    return (_ptr(b._placement), *args_for_shared(b, dense))


def shared_source():
    base = Path(__file__).parent
    return "\n#define TS_NATURAL 1\n" + "\n".join(
        (base / (x + ".cuh")).read_text() for x in ("block", "layout", "epilogue", "routes", "project", "inline")
    )
