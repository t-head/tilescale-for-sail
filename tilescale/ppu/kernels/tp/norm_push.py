"""TP8 V4 projection with normalization and peer publication in one producer kernel."""

from contextlib import ExitStack

import torch
import tilelang
from tilelang.ppu import language as T
from tilelang.transform import PassConfigKey
import tvm_ffi

from ._acblas import AcBlasProjection

_TILE_ROWS = 8


def _compile_norm_push(world, rows, hidden, eps):
    tiles = rows // _TILE_ROWS

    @T.prim_func
    def norm_push(
        source: T.Tensor((rows, hidden), T.bfloat16),
        scale: T.Tensor((hidden,), T.float32),
        buffers: T.Tensor((world,), T.ptr),
        signals: T.Tensor((world,), T.ptr),
        rank: T.int32,
        slot: T.int32,
        generation: T.int64,
    ):
        with T.Kernel(tiles, world, threads=256) as (tile, offset):
            # A CTA owns a complete row tile at one destination, including its marker.
            peer = (rank + offset) % world
            dst = T.make_tensor(buffers[peer], (2, world, rows, hidden), T.bfloat16)
            ready = T.make_tensor(signals[peer], (2, world, tiles), T.int64)
            values = T.alloc_fragment((_TILE_ROWS, hidden), T.float32)
            squares = T.alloc_fragment((_TILE_ROWS, hidden), T.float32)
            totals = T.alloc_fragment((_TILE_ROWS,), T.float32)
            result = T.alloc_fragment((_TILE_ROWS, hidden), T.bfloat16)
            T.copy(source[tile * _TILE_ROWS, 0], values)
            for i, j in T.Parallel(_TILE_ROWS, hidden):
                squares[i, j] = values[i, j] * values[i, j]
            T.reduce_sum(squares, totals, dim=1)
            for i, j in T.Parallel(_TILE_ROWS, hidden):
                result[i, j] = T.cast((values[i, j] * T.rsqrt(totals[i] / hidden + eps)) * scale[j], T.bfloat16)
            T.copy(result, dst[slot, rank, tile * _TILE_ROWS, 0])
            T.sync_threads()
            if T.get_thread_binding() == 0:
                T.atomic_store(ready[slot, rank, tile], generation, memory_order="release", scope="system")

    return tilelang.compile(norm_push, target="ppu", execution_backend="tvm_ffi")


def _compile_wait_tiles(world, tiles):
    @T.prim_func
    def wait_tiles(ready: T.Tensor((world, tiles), T.int64), generation: T.int64):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(world * tiles):
                while T.atomic_load(ready[i // tiles, i % tiles], memory_order="acquire", scope="system") != generation:
                    T.evaluate(T.call_extern("int32", "__nanosleep", T.uint32(128)))

    return tilelang.compile(wait_tiles, target="ppu", execution_backend="tvm_ffi")


def _entry(kernel):
    return kernel.adapter.get_exportable_executable().jit().main


def _compile_ready_gemm(world, rows, width, hidden, *, wait=True):
    block_cols, block_k = (256, 32) if rows == 64 else (128, 64)
    if width % block_cols or hidden % block_k:
        raise ValueError("Packed projection requires complete N and K tiles")
    tiles = rows // _TILE_ROWS

    @T.prim_func
    def small_ready_gemm(
        gathered: T.Tensor((world * rows, hidden), T.bfloat16),
        weight: T.Tensor((hidden, width), T.bfloat16),
        output: T.Tensor((world, rows, width), T.bfloat16),
        ready: T.Tensor((world, tiles), T.int64),
        rank: T.int32,
        generation: T.int64,
    ):
        # Adjacent CTAs consume the same weight panel across different rank rows.
        with T.Kernel(world, width // block_cols, threads=128) as (shard, bx):
            a = T.alloc_shared((rows, block_k), T.bfloat16)
            b = T.alloc_shared((block_k, block_cols), T.bfloat16)
            acc = T.alloc_fragment((rows, block_cols), T.float32)
            if wait and shard != rank:
                lane = T.get_thread_binding()
                if lane < tiles:
                    while T.atomic_load(ready[shard, lane], memory_order="acquire", scope="system") != generation:
                        T.evaluate(T.call_extern("int32", "__nanosleep", T.uint32(128)))
                T.sync_threads()
            T.clear(acc)
            for step in T.Pipelined(hidden // block_k, num_stages=2):
                T.copy(gathered[shard * rows, step * block_k], a)
                T.copy(weight[step * block_k, bx * block_cols], b)
                T.gemm(a, b, acc)
            T.copy(acc, output[shard, 0, bx * block_cols])

    return tilelang.compile(
        small_ready_gemm,
        target="ppu",
        execution_backend="tvm_ffi",
        pass_configs={PassConfigKey.TL_DISABLE_AIU_LOWER: False, PassConfigKey.TL_DISABLE_LDMAT_SWZL: False},
    )


class QNormPushProjection:
    """Publish normalized eight-row tiles directly into each receiver's symmetric memory.

    All ranks enter, call and exit the workspace in the same order. Use fixed
    inference weights and the construction stream. AcBLAS waits for all local
    tiles. The packed-ready TileLang GEMM starts each block when its rows arrive.
    """

    def __init__(self, session, rows, scale, weight, *, gemm="acblas", eps=1e-6):
        self._session = session
        self._device = session.device
        self._rank = session.rank
        self._world = session.world
        self._rows = rows
        if self._world != 8 or rows not in (64, 128):
            raise ValueError("QNormPushProjection is tuned for TP8 with 64 or 128 rows per rank")
        if gemm not in ("acblas", "packed-ready"):
            raise ValueError("gemm must be 'acblas' or 'packed-ready'")
        if weight.ndim != 2 or min(weight.shape) < 1:
            raise ValueError("weight must be a nonempty [N/rank, K] matrix")
        self._width, self._hidden = weight.shape
        self._check(weight, weight.shape, torch.bfloat16)
        self._check(scale, (self._hidden,), torch.float32)
        self._scale = scale
        self._stream = torch.cuda.current_stream(self._device)
        self._work_device = tilelang.tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), self._device.index)
        streaming = gemm == "packed-ready"
        self._push = _entry(_compile_norm_push(self._world, rows, self._hidden, eps))
        self._blas = None
        if streaming:
            self._weight = weight.t().contiguous()
            self._gemm = _entry(_compile_ready_gemm(self._world, rows, self._width, self._hidden))
        else:
            self._blas = AcBlasProjection(weight, self._stream)
            self._wait = _entry(_compile_wait_tiles(self._world, rows // _TILE_ROWS))
        self._stack = None

    def _check(self, tensor, shape, dtype):
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != self._device or not tensor.is_contiguous():
            raise ValueError(f"Expected a contiguous {dtype} tensor of shape {shape} on {self._device}")

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("The projection workspace is already active")
        with ExitStack() as stack, torch.cuda.stream(self._stream):
            buffers, self._peers = stack.enter_context(
                self._session.allocate_tensor((2, self._world, self._rows, self._hidden), torch.bfloat16)
            )
            signals, self._markers = stack.enter_context(
                self._session.allocate_tensor((2, self._world, self._rows // _TILE_ROWS), torch.int64)
            )
            signals.zero_()
            self._slots = [(buf if self._blas else buf.flatten(0, 1), flags) for buf, flags in zip(buffers.unbind(), signals.unbind())]
            self._session.barrier()
            self._stream.synchronize()
            self._generation = 0
            self._stack = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        stack, self._stack = self._stack, None
        with stack, torch.cuda.stream(self._stream):
            self._session.barrier()
            self._stream.synchronize()
            self._slots.clear()

    def __call__(self, source, output):
        if self._stack is None or torch.cuda.current_stream(self._device) != self._stream:
            raise RuntimeError("Call inside the active workspace on its construction stream")
        self._check(source, (self._rows, self._hidden), torch.bfloat16)
        self._check(output, (self._world, self._rows, self._width), torch.bfloat16)
        self._generation += 1
        generation = self._generation
        # Consuming g-1 requires each peer to have finished reading slot g-2.
        slot = (generation - 1) % 2
        buf, flags = self._slots[slot]
        with tvm_ffi.use_raw_stream(self._work_device, self._stream.cuda_stream):
            self._push(source, self._scale, self._peers, self._markers, self._rank, slot, generation)
            if self._blas:
                self._wait(flags, generation)
                self._blas(buf, output, 0)
            else:
                self._gemm(buf, self._weight, output, flags, self._rank, generation)
