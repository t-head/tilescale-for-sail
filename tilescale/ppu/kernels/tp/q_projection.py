"""Same-host PPU query normalization, AllGather, and AcBLAS projection."""

from contextlib import ExitStack
from functools import partial

import torch
import tilelang
from tilelang.ppu import language as T
import tvm_ffi

from ._acblas import AcBlasProjection
from ...runtime.transport.ipc import IpcRuntime
from .ready_gemm import compile_dense_ready_projection, make_ready_projection

_TARGET = {"target": "ppu", "execution_backend": "tvm_ffi"}


def compile_q_norm(rows, hidden, tile_rows, eps, *, publish=False, mark_generation=False):
    """Compile BF16 RMSNorm with an FP32 scale, optionally publishing each tile."""
    tiles = T.ceildiv(rows, tile_rows)

    @T.prim_func
    def q_norm(
        source: T.Tensor((rows, hidden), T.bfloat16),
        scale: T.Tensor((hidden,), T.float32),
        output: T.Tensor((rows, hidden), T.bfloat16),
        ready: T.Tensor((tiles,), T.int64),
        generation: T.int64,
    ):
        with T.Kernel(tiles, threads=128) as tile:
            values = T.alloc_fragment((tile_rows, hidden), T.float32)
            squares = T.alloc_fragment((tile_rows, hidden), T.float32)
            totals = T.alloc_fragment((tile_rows,), T.float32)
            T.copy(source[tile * tile_rows, 0], values)
            for i, j in T.Parallel(tile_rows, hidden):
                squares[i, j] = values[i, j] * values[i, j]
            T.reduce_sum(squares, totals, dim=1)
            for i, j in T.Parallel(tile_rows, hidden):
                row = tile * tile_rows + i
                if row < rows:
                    result = values[i, j] * T.rsqrt(totals[i] / hidden + eps)
                    output[row, j] = T.cast(result * scale[j], T.bfloat16)
            if publish:
                T.sync_threads()
                if T.get_thread_binding() == 0:
                    T.atomic_store(ready[tile], generation, memory_order="release", scope="system")
            if mark_generation and tile == 0 and T.get_thread_binding() == 0:
                ready[0] = generation

    return tilelang.compile(q_norm, **_TARGET)


def _compile_peer_copy(world, rows, hidden, tile_rows, first_rank, last_rank):
    tiles = T.ceildiv(rows, tile_rows)

    @T.prim_func
    def peer_copy(
        activations: T.Tensor((world,), T.ptr),
        signals: T.Tensor((world,), T.ptr),
        output: T.Tensor((world, rows, hidden), T.bfloat16),
        rank: T.int32,
        slot: T.int32,
        generation: T.int64,
    ):
        with T.Kernel(last_rank - first_rank, tiles, threads=128) as (peer_index, tile):
            peer = peer_index + first_rank
            if peer != rank:
                ready = T.make_tensor(signals[peer], (tiles,), T.int64)
                if T.get_thread_binding() == 0:
                    while T.atomic_load(ready[tile], memory_order="acquire", scope="system") < generation:
                        T.evaluate(0)
                T.sync_threads()
                source = T.make_tensor(activations[peer], (2, world, rows, hidden), T.bfloat16)
                T.copy(
                    source[slot, peer, tile * tile_rows : tile * tile_rows + tile_rows, :],
                    output[peer, tile * tile_rows : tile * tile_rows + tile_rows, :],
                    prefer_instruction="sync",
                )

    return tilelang.compile(peer_copy, **_TARGET)


def _compile_dma_wait(world, first_rank, last_rank):
    @T.prim_func
    def dma_wait(ready: T.Tensor((world,), T.int64), rank: T.int32, generation: T.int64):
        with T.Kernel(1, threads=32):
            for peer_index in T.Parallel(last_rank - first_rank):
                peer = peer_index + first_rank
                if peer != rank:
                    while T.atomic_load(ready[peer], memory_order="acquire", scope="system") < generation:
                        T.evaluate(0)

    return tilelang.compile(dma_wait, **_TARGET)


class QNormAllGatherProjection:
    """Workspace for a BF16 query projection with sharded input rows.

    Use as a context manager within an active, same-host SailShmem session.
    Construct and call in the same order on every rank, on each workspace's
    original compute stream. Output rows are in rank order.
    Set transport="dma" to push full normalized shards on independent copy
    streams and publish a signal to each destination after its copy.
    Set gemm="ready" with DMA to launch one GEMM that consumes those signals.
    Set gemm="dense-ready" to use the two-dimensional grid and DMA markers.
    Set gemm="packed-ready" for static projection weights. The workspace takes
    one contiguous [K, N] snapshot on construction and reuses it across calls.
    """

    def __init__(
        self,
        session,
        rows,
        scale,
        weight,
        *,
        first_ranks,
        tile_rows=16,
        eps=1e-6,
        local_first=False,
        transport="tilelang",
        dma_streams=3,
        gemm="acblas",
    ):
        self._session = session
        self.rows = rows
        self.world = session.world
        self.rank = session.rank
        self.device = session.device
        if rows <= 0 or tile_rows <= 0 or rows % tile_rows:
            raise ValueError("Rows must be positive and divisible by tile_rows")
        if first_ranks < 1 or first_ranks > self.world:
            raise ValueError("first_ranks must be between 1 and the group size")
        if transport not in ("tilelang", "dma"):
            raise ValueError("transport must be 'tilelang' or 'dma'")
        if dma_streams < 1:
            raise ValueError("dma_streams must be positive")
        if gemm not in ("acblas", "ready", "dense-ready", "packed-ready") or (
            gemm != "acblas" and (transport != "dma" or first_ranks != self.world)
        ):
            raise ValueError("The ready GEMM requires DMA and one full projection")
        if weight.ndim != 2 or min(weight.shape) < 1:
            raise ValueError("weight must be a nonempty [N/rank, K] matrix")
        self.width, self.hidden = weight.shape
        self._check_tensor(weight, (self.width, self.hidden), torch.bfloat16)
        self._check_tensor(scale, (self.hidden,), torch.float32)
        self._tiles = rows // tile_rows
        self._scale = scale
        self._compute = torch.cuda.current_stream(self.device)
        self._normalized = torch.cuda.Event()
        self._packed_weight = gemm == "packed-ready"
        self._weight = weight.t().contiguous() if self._packed_weight else weight
        self._dense_ready = gemm in ("dense-ready", "packed-ready")
        self._local_shard = 0 if self._dense_ready else self.rank
        self._ready_gemm = None
        if self._dense_ready:
            self._ready_gemm = compile_dense_ready_projection(self.world, rows, self.width, self.hidden, packed_weight=self._packed_weight)
        elif gemm == "ready":
            self._ready_gemm = make_ready_projection(self.world, rows, self.width, self.hidden, self.device)
        self._blas = None if self._ready_gemm else AcBlasProjection(weight, self._compute)
        self._dma = IpcRuntime() if transport == "dma" else None
        self._norm = compile_q_norm(rows, self.hidden, tile_rows, eps, publish=self._dma is None, mark_generation=self._dense_ready)
        if self._dma:
            peers = [(self.rank + offset) % self.world for offset in range(1, self.world)]
            if local_first:
                peers.sort(key=lambda peer: (peer < first_ranks) != (self.rank < first_ranks))
            self._dma_streams = [
                torch.cuda.Stream(device=self.device, priority=-1 if self._ready_gemm else 0) for _ in range(min(dma_streams, len(peers)))
            ]
            self._send_streams = [(peer, self._dma_streams[index % len(self._dma_streams)]) for index, peer in enumerate(peers)]
        else:
            self._communication = torch.cuda.Stream(device=self.device)
        bounds = [(0, first_ranks)]
        if first_ranks < self.world:
            bounds.append((first_ranks, self.world))
        if local_first and self.rank >= first_ranks:
            bounds.reverse()
        self._groups = [
            (
                slice(start, stop),
                None if self._dma else torch.cuda.Event(),
                _compile_dma_wait(self.world, start, stop)
                if self._dma
                else _compile_peer_copy(self.world, rows, self.hidden, tile_rows, start, stop),
            )
            for start, stop in bounds
            if self._ready_gemm is None
        ]
        self._stack = None
        self._generation = 0

    def _check_tensor(self, tensor, shape, dtype):
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != self.device or not tensor.is_contiguous():
            raise ValueError(f"Expected a contiguous {dtype} tensor of shape {shape} on {self.device}")

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("The projection workspace is already active")
        with ExitStack() as stack, torch.cuda.stream(self._compute):
            self._buffers, self._activation_peers = stack.enter_context(
                self._session.allocate_tensor((2, self.world, self.rows, self.hidden), torch.bfloat16)
            )
            signal_count = self.world if self._dma else self._tiles
            signal_shape = (2, signal_count) if self._dense_ready else (signal_count,)
            self._signals, self._signal_peers = stack.enter_context(self._session.allocate_tensor(signal_shape, torch.int64))
            self._signals.zero_()
            if self._dma:
                norm_shape = (2, self._tiles) if self._dense_ready else (self._tiles,)
                self._norm_flags = torch.empty(norm_shape, dtype=torch.int64, device=self.device)
                self._prepare_dma_transfers()
            else:
                self._norm_flags = self._signals
            self._session.barrier()
            # Initialization must reach every rank before any peer polls a flag.
            self._compute.synchronize()
            self._generation = 0
            self._stack = stack.pop_all()
        return self

    def _prepare_dma_transfers(self):
        addresses = self._activation_peers.tolist()
        signal_addresses = self._signal_peers.tolist() if self._dense_ready else None
        self._shard_bytes = self.rows * self.hidden * self._buffers.element_size()
        # The dense grid visits the local rank, then preceding ranks in the
        # same order as the producers queue their outbound DMA transfers.
        peers = [(peer, stream, (peer - self.rank) % self.world if self._dense_ready else self.rank) for peer, stream in self._send_streams]
        if self._packed_weight:
            make_publisher = tvm_ffi.get_global_func("tl.ppu.MakeShardPublisher")
            streams = tvm_ffi.Shape([stream.cuda_stream for stream in self._dma_streams])
            self._packed_slots = []
            # These kernels have fixed shapes and caller-owned outputs. Bind their
            # checked TVM entry points once and share the workspace stream at launch.
            self._run_norm = self._norm.adapter.get_exportable_executable().jit().main
            self._run_projection = self._ready_gemm.adapter.get_exportable_executable().jit().main
            device_type = getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19)
            self._tvm_device = tilelang.tvm.device(device_type, self.device.index)
            for slot, buffer in enumerate(self._buffers):
                positions = [(peer, slot * self.world + shard) for peer, _, shard in peers]
                local, generation = buffer[self._local_shard], self._norm_flags[slot]
                publish = make_publisher(
                    streams,
                    tvm_ffi.Shape([addresses[peer] + index * self._shard_bytes for peer, index in positions]),
                    tvm_ffi.Shape([signal_addresses[peer] + index * self._signals.element_size() for peer, index in positions]),
                    local.data_ptr(),
                    generation.data_ptr(),
                    self._shard_bytes,
                )
                self._packed_slots.append((local, generation, buffer.flatten(0, 1), self._signals[slot], publish))
            return
        self._dma_transfers = [
            [
                (
                    stream,
                    addresses[peer] + (slot * self.world + shard) * self._shard_bytes,
                    buffer[self._local_shard].data_ptr(),
                    self._prepare_peer_publication(peer, stream, slot, shard, signal_addresses),
                )
                for peer, stream, shard in peers
            ]
            for slot, buffer in enumerate(self._buffers)
        ]

    def _prepare_peer_publication(self, peer, stream, slot, shard, signal_addresses):
        if not self._dense_ready:
            return self._session.prepare_signal(self._signals[self.rank].data_ptr(), peer, stream)
        size = self._signals.element_size()
        destination = signal_addresses[peer] + (slot * self.world + shard) * size
        return partial(self._copy_generation, destination, self._norm_flags[slot].data_ptr(), size, stream)

    def _copy_generation(self, destination, source, size, stream, _generation):
        # The marker follows its payload on the same copy stream. Publication
        # must be able to progress even with all CUs occupied by waiting CTAs.
        self._dma.copy_to_peer(destination, source, size, stream)

    def __exit__(self, exc_type, exc_value, traceback):
        stack, self._stack = self._stack, None
        with stack, torch.cuda.stream(self._compute):
            # Every process must finish reading peers before freeing its allocation.
            self._session.barrier()
            self._compute.synchronize()

    def __call__(self, source, output):
        if self._stack is None:
            raise RuntimeError("Use the projection workspace inside its context")
        if torch.cuda.current_stream(self.device) != self._compute:
            raise RuntimeError("Use the compute stream that created the workspace")
        self._check_tensor(source, (self.rows, self.hidden), torch.bfloat16)
        self._check_tensor(output, (self.world, self.rows, self.width), torch.bfloat16)
        self._generation += 1
        generation = self._generation
        slot = (generation - 1) % 2
        if self._packed_weight:
            local, epoch, gathered, signals, publish = self._packed_slots[slot]
            with tvm_ffi.use_raw_stream(self._tvm_device, self._compute.cuda_stream):
                self._run_norm(source, self._scale, local, epoch, generation)
                self._normalized.record(self._compute)
                self._run_projection(gathered, self._weight, output.flatten(0, 1), signals, self.rank, generation)
                publish(self._normalized.cuda_event)
            return
        buffer = self._buffers[slot]

        # Publishing generation g follows consuming every peer tile of g - 1.
        # Completing g - 1 thus proves all peers released the slot for g - 2.
        norm_flags = self._norm_flags[slot] if self._dense_ready else self._norm_flags
        self._norm(source, self._scale, buffer[self._local_shard], norm_flags, generation)
        self._normalized.record(self._compute)
        if self._dense_ready:
            # Let the first wave compute locally while the host queues DMA.
            self._ready_gemm(buffer.flatten(0, 1), self._weight, output.flatten(0, 1), self._signals[slot], self.rank, generation)
        if self._dma:
            for index, (stream, destination, origin, signal) in enumerate(self._dma_transfers[slot]):
                # Peers are assigned round-robin. Start the first transfer on
                # each stream as soon as that stream has its dependency.
                if index < len(self._dma_streams):
                    stream.wait_event(self._normalized)
                self._dma.copy_to_peer(destination, origin, self._shard_bytes, stream)
                signal(generation)
            if self._dense_ready:
                return
            if self._ready_gemm:
                self._ready_gemm(buffer, self._weight, output, self._signals, self.rank, generation)
            else:
                for ranks, _, wait in self._groups:
                    wait(self._signals, self.rank, generation)
                    self._blas(buffer[ranks], output[ranks], 0)
            return
        with torch.cuda.stream(self._communication):
            # A rank must finish its own producer before launching CTAs that
            # can occupy its device while waiting for remote producers.
            self._communication.wait_event(self._normalized)
            for _, ready, gather in self._groups:
                gather(self._activation_peers, self._signal_peers, buffer, self.rank, slot, generation)
                ready.record(self._communication)
        for ranks, ready, _ in self._groups:
            self._compute.wait_event(ready)
            self._blas(buffer[ranks], output[ranks], 0)
