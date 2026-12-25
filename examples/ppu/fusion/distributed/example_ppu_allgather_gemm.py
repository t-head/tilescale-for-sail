"""Compare direct peer GEMM, serial AllGather, and chunked AllGather."""

import argparse
import ctypes
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

import torch

import tilelang
import tilelang.ppu.language as T
from tilescale.ppu.ipc import load_hggc_runtime, peer_access


class PCCL:
    def __init__(self, library_path):
        self.lib = ctypes.CDLL(str(library_path))
        self.lib.pcclGetErrorString.argtypes = [ctypes.c_int]
        self.lib.pcclGetErrorString.restype = ctypes.c_char_p
        self.lib.pcclGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.pcclCommInitAll.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.pcclCommDestroy.argtypes = [ctypes.c_void_p]
        self.lib.pcclGroupStart.argtypes = []
        self.lib.pcclGroupEnd.argtypes = []
        self.lib.pcclAllGather.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        version = ctypes.c_int()
        self.check(self.lib.pcclGetVersion(ctypes.byref(version)))
        self.version = version.value
        self.comms = (ctypes.c_void_p * 2)()
        self.check(self.lib.pcclCommInitAll(self.comms, 2, (ctypes.c_int * 2)(0, 1)))

    def check(self, status):
        if status:
            raise RuntimeError(f"PCCL returned {status}: {self.lib.pcclGetErrorString(status)!r}")

    def all_gather(self, inputs, outputs, streams):
        self.check(self.lib.pcclGroupStart())
        try:
            for source, output, stream, comm in zip(inputs, outputs, streams, self.comms, strict=True):
                # pcclBfloat16 is 9 in pccl.h.
                self.check(self.lib.pcclAllGather(source.data_ptr(), output.data_ptr(), source.numel(), 9, comm, stream.cuda_stream))
        finally:
            self.check(self.lib.pcclGroupEnd())

    def close(self):
        for comm in self.comms:
            self.check(self.lib.pcclCommDestroy(comm))


def make_gemm(rows, width, hidden, chunk_rows=None):
    bm, bn, bk = 128, 128, 32
    tile_rows = rows if chunk_rows is None else chunk_rows
    blocks_per_shard = tile_rows // bm

    @T.prim_func
    def allgather_gemm(
        pointers: T.Tensor((2,), T.ptr),
        weight: T.Tensor((hidden, width), T.bfloat16),
        result: T.Tensor((2 * rows, width), T.bfloat16),
        offset: T.int32,
    ):
        with T.Kernel(width // bn, 2 * blocks_per_shard, threads=128) as (bx, by):
            rank = by // blocks_per_shard
            shard = T.make_tensor(pointers[rank], (tile_rows, hidden), T.bfloat16)
            row = by % blocks_per_shard * bm
            a = T.alloc_shared((bm, bk), T.bfloat16)
            b = T.alloc_shared((bk, bn), T.bfloat16)
            acc = T.alloc_fragment((bm, bn), T.float32)
            T.clear(acc)
            for ko in T.Pipelined(hidden // bk, num_stages=2):
                T.copy(shard[row : row + bm, ko * bk : (ko + 1) * bk], a)
                T.copy(weight[ko * bk : (ko + 1) * bk, bx * bn : (bx + 1) * bn], b)
                T.gemm(a, b, acc)
            output_row = rank * rows + offset + row
            T.copy(acc, result[output_row : output_row + bm, bx * bn : (bx + 1) * bn])

    return allgather_gemm


def make_pipeline(rows, width, hidden, chunks, streams, inputs, weights, collective):
    tile_rows = rows // chunks
    target = {"kind": "ppu", "arch": "ppu_15"}
    with torch.cuda.device(0):
        kernel = tilelang.compile(make_gemm(rows, width, hidden, tile_rows), target=target, execution_backend="tvm_ffi")
    ranks = (0, 1)
    comm = [torch.cuda.Stream(device=rank) for rank in ranks]
    output = [torch.empty((2 * rows, width), device=f"cuda:{rank}", dtype=torch.bfloat16) for rank in ranks]
    input_chunks = [list(x.split(tile_rows, dim=0)) for x in inputs]
    slots = []
    for chunk in range(chunks):
        segments = [input_chunks[rank][chunk] for rank in ranks]
        gathered = [torch.empty((2 * tile_rows, hidden), device=x.device, dtype=x.dtype) for x in inputs]
        pointers = [torch.tensor([x.data_ptr(), x[tile_rows].data_ptr()], device=x.device, dtype=torch.int64) for x in gathered]
        ready = [torch.cuda.Event() for _ in ranks]
        consumed = [torch.cuda.Event() for _ in ranks]
        for rank in ranks:
            consumed[rank].record(streams[rank])
        slots.append((segments, gathered, pointers, ready, consumed))

    def launch():
        for chunk, (segments, gathered, pointers, ready, consumed) in enumerate(slots):
            for rank in ranks:
                comm[rank].wait_event(consumed[rank])
            collective.all_gather(segments, gathered, comm)
            for rank in ranks:
                ready[rank].record(comm[rank])
                with torch.cuda.stream(streams[rank]):
                    streams[rank].wait_event(ready[rank])
                    kernel(pointers[rank], weights[rank], output[rank], chunk * tile_rows)
                    consumed[rank].record(streams[rank])

    return launch, output


def compare(rows, width, hidden, chunks, collective):
    devices = (0, 1)
    streams = [torch.cuda.current_stream(rank) for rank in devices]
    generator = torch.Generator().manual_seed(0)

    def make_inputs(shape):
        return [torch.randn(shape, generator=generator).div_(8).to(f"cuda:{rank}", torch.bfloat16) for rank in devices]

    inputs = make_inputs((rows, hidden))
    weights = make_inputs((hidden, width))
    gathered = [torch.empty((2 * rows, hidden), device=f"cuda:{rank}", dtype=torch.bfloat16) for rank in devices]
    fused = [torch.empty((2 * rows, width), device=f"cuda:{rank}", dtype=torch.bfloat16) for rank in devices]
    staged = [torch.empty_like(out) for out in fused]
    peer_pointers = [torch.tensor([x.data_ptr() for x in inputs], device=x.device, dtype=torch.int64) for x in inputs]
    local_pointers = [torch.tensor([x.data_ptr(), x[rows].data_ptr()], device=x.device, dtype=torch.int64) for x in gathered]
    with torch.cuda.device(0):
        kernel = tilelang.compile(make_gemm(rows, width, hidden), target={"kind": "ppu", "arch": "ppu_15"}, execution_backend="tvm_ffi")

    def do_gemm(pointers, output):
        for rank in devices:
            with torch.cuda.device(rank):
                kernel(pointers[rank], weights[rank], output[rank], 0)

    def direct():
        do_gemm(peer_pointers, fused)

    def separate():
        collective.all_gather(inputs, gathered, streams)
        do_gemm(local_pointers, staged)

    def synchronize():
        for stream in streams:
            stream.synchronize()

    pipelines = {
        count: make_pipeline(rows, width, hidden, count, streams, inputs, weights, collective)
        for count in chunks
        if rows % (count * 128) == 0
    }
    cases = {"direct": (direct, fused), "separate": (separate, staged)}
    cases.update({f"pipeline-{count}": case for count, case in pipelines.items()})
    synchronize()
    for _ in range(8):
        for launch, _ in cases.values():
            launch()
    synchronize()
    for rank in devices:
        reference = gathered[rank] @ weights[rank]
        torch.testing.assert_close(staged[rank], reference, rtol=0.015, atol=0.015)
        for _, output in cases.values():
            torch.testing.assert_close(output[rank], staged[rank], rtol=0, atol=0)
    synchronize()

    repetitions = 30
    names = list(cases)
    samples = {name: [] for name in names}
    for trial in range(8):
        for name in names if trial % 2 == 0 else reversed(names):
            launch, _ = cases[name]
            start = time.perf_counter()
            for _ in range(repetitions):
                launch()
            synchronize()
            samples[name].append((time.perf_counter() - start) * 1e6 / repetitions)
    serial_us = statistics.median(samples["separate"])
    for name, timings in samples.items():
        us = statistics.median(timings)
        print(
            f"M={2 * rows} N/rank={width} K={hidden} "
            f"{name}={us:.2f} us speedup={serial_us / us:.3f}x samples={[round(value, 2) for value in timings]}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[128, 512, 2048], help="Input rows per rank")
    parser.add_argument("--width", type=int, default=2048, help="Weight columns per rank")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--chunks", nargs="*", type=int, default=[2, 4], help="Chunk counts to try")
    args = parser.parse_args()
    if any(m <= 0 or m % 128 for m in args.rows) or args.width <= 0 or args.width % 128 or args.hidden <= 0 or args.hidden % 32:
        parser.error("rows and width must be positive multiples of 128 and hidden a positive multiple of 32")
    if any(count < 2 for count in args.chunks):
        parser.error("chunk counts must be at least 2")
    if torch.cuda.device_count() < 2 or not all(torch.cuda.can_device_access_peer(i, 1 - i) for i in (0, 1)):
        parser.error("two PPU 1.5 devices with bidirectional peer access are required")
    if any(torch.cuda.get_device_capability(i) not in ((1, 5), (8, 9)) for i in (0, 1)):
        parser.error("both devices must be PPU 1.5")

    runtime = load_hggc_runtime()
    with ExitStack() as cleanup:
        for reader, owner in ((0, 1), (1, 0)):
            cleanup.enter_context(peer_access(runtime, reader, owner))
        collective = PCCL(Path(runtime._name).with_name("libpccl.so"))
        cleanup.callback(collective.close)
        for rank in (0, 1):
            cleanup.callback(torch.cuda.synchronize, rank)
        print(f"PyTorch {torch.__version__}, PCCL {collective.version}, {torch.cuda.get_device_name(0)}", flush=True)
        for rows in args.rows:
            compare(rows, args.width, args.hidden, args.chunks, collective)


if __name__ == "__main__":
    main()
