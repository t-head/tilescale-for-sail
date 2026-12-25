"""Row-parallel BF16 GEMM with tile-wise ReduceScatter on eight local PPUs."""

from contextlib import ExitStack
import math

import torch
import tvm_ffi
import tilelang
from tilelang.transform import PassConfigKey

from ... import language as T


def _compile_projection(rows, width, hidden, bm, bn, bk, *, scatter, store_bytes=4, peer_stripe=0):
    if store_bytes not in (4, 8, 16):
        raise ValueError("store_bytes must be 4, 8 or 16")
    if peer_stripe < 0:
        raise ValueError("peer_stripe must be nonnegative")
    threads = 256 if bm == 256 else 128
    world = 8
    m_tiles, n_tiles = rows // bm, width // bn

    # For large token shards, scheduling adjacent output columns together
    # reuses the activation tile. Small shards benefit from spreading peers.
    columns_first = rows >= 256
    grid_x, grid_y = (n_tiles, world * m_tiles) if columns_first else (world, n_tiles * m_tiles)

    @T.macro
    def store_peer_vectors(accum, dst, slot, tile, source_rank, dest_rank, peers):
        words_per_store = store_bytes // 4
        # The square MMA policy uses two warp columns for all three TP8 tiles
        # (64x128, 128x128 and 256x128), numbering row warps first.
        warp_rows = threads // (2 * 32)
        warp_m = bm // warp_rows
        warp_n = bn // 2
        warp = T.get_thread_binding() // 32
        lane = T.get_thread_binding() % 32
        # Each MMA lane owns one BF16 pair in every 8-column group.
        # Index the registers by the row and column group within its warp tile.
        bf16 = T.alloc_local((warp_m // 8, warp_n // 8, 2), T.bfloat16)
        for i, j in T.Parallel(bm, bn):
            r = T.bind(i % warp_m // 8)
            c = T.bind(j % warp_n // 8)
            h = T.bind(j % 2)
            bf16[r, c, h] = T.cast(accum[i, j], T.bfloat16)
        registers = T.view(bf16, (warp_m // 8, warp_n // 8), T.uint32)
        for it in T.unroll(warp_m // 8 * (warp_n // (8 * words_per_store))):
            row_group = it // (warp_n // (8 * words_per_store))
            col_group = it % (warp_n // (8 * words_per_store))
            words = T.alloc_local((words_per_store,), T.uint32)
            for s in T.unroll(words_per_store):
                words[s] = registers[row_group, col_group * words_per_store + s]
            # Transpose a 2x2 or 4x4 group of 32-bit words across adjacent lanes.
            # At each step a lane swaps one register-index bit with one lane-index bit.
            for stage in T.unroll(1 if store_bytes == 8 else 2):
                for pair in T.unroll(words_per_store // 2):
                    bit = 1 << stage
                    lo = pair // bit * (2 * bit) + pair % bit
                    hi = lo + bit
                    low_lane = (lane & bit) == 0
                    other = T.shfl_xor(T.if_then_else(low_lane, words[hi], words[lo]), bit)
                    words[lo] = T.if_then_else(low_lane, words[lo], other)
                    words[hi] = T.if_then_else(low_lane, other, words[hi])
            row = warp % warp_rows * warp_m + row_group * 8 + lane // 4
            col_base = warp // warp_rows * warp_n + col_group * (8 * words_per_store)
            col = col_base + lane % words_per_store * 8 + lane % 4 // words_per_store * (2 * words_per_store)
            values = T.view(words, (words_per_store * 2,), T.bfloat16)
            T.copy(
                values, dst[slot, tile, source_rank, row, col], dst_pe=dest_rank, peer_pointers=peers, coalesced_width=words_per_store * 2
            )

    @T.prim_func
    def project(
        x: T.Tensor((world * rows, hidden), T.bfloat16),
        w: T.Tensor((hidden, width), T.bfloat16),
        peers: T.Tensor((world,), T.ptr),
        rank: T.int32,
        epochs: T.Tensor((2,), T.int64),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (ix, iy):
            bx = ix if columns_first else iy % n_tiles
            offset = iy % world if columns_first else ix
            by = iy // world if columns_first else iy // n_tiles
            # Rotate peer order across column groups without changing output ownership.
            rotation = bx // peer_stripe if peer_stripe else 0
            owner = (rank + offset + rotation) % world
            tile = by * n_tiles + bx
            a = T.alloc_shared((bm, bk), T.bfloat16)
            b = T.alloc_shared((bk, bn), T.bfloat16)
            accum = T.alloc_fragment((bm, bn), T.float32)
            T.clear(accum)
            for k in T.Pipelined(hidden // bk, num_stages=2):
                T.copy(x[owner * rows + by * bm, k * bk], a)
                T.copy(w[k * bk, bx * bn], b)
                T.gemm(a, b, accum)
            dst = T.make_tensor(peers[rank], (2, m_tiles * n_tiles, world, bm, bn), T.bfloat16)
            if scatter:
                generation = epochs[0] + 1
                slot = T.cast(generation % 2, T.int32)
                if ix == 0 and iy == 0 and T.get_thread_binding() == 0:
                    epochs[1] = generation
                if store_bytes == 4:
                    T.copy(accum, dst[slot, tile, rank, 0, 0], dst_pe=owner, peer_pointers=peers)
                else:
                    store_peer_vectors(accum, dst, slot, tile, rank, owner, peers)
            else:
                # Matched local-store control for measuring the GEMM alone.
                if store_bytes == 4:
                    T.copy(accum, dst[0, tile, owner, 0, 0])
                else:
                    store_peer_vectors(accum, dst, 0, tile, owner, rank, peers)

    return tilelang.compile(
        project,
        target="ppu",
        execution_backend="tvm_ffi",
        pass_configs={PassConfigKey.TL_DISABLE_AIU_LOWER: False, PassConfigKey.TL_DISABLE_LDMAT_SWZL: False},
    )


def _compile_publish():
    @T.prim_func
    def publish(peers: T.Tensor((8,), T.ptr), epochs: T.Tensor((2,), T.int64)):
        with T.Kernel(1, threads=32):
            peer = T.get_thread_binding()
            if peer < 8:
                counts = T.make_tensor(peers[peer], (2,), T.int64)
                slot = T.cast(epochs[1] % 2, T.int32)
                # The eight acq_rel updates form a release sequence for this slot.
                T.atomic_add(counts[slot], T.int64(1), memory_order="acq_rel", scope="system")

    return tilelang.compile(publish, target="ppu", execution_backend="tvm_ffi")


def _compile_reduction(rows, width, bm, bn, *, wait, add_residual=False, threads=256, vector=None):
    world = 8
    if vector is None:
        vector = 16 if rows <= 128 else 8
    if (
        threads not in (128, 256, 512, 1024)
        or vector not in (8, 16)
        or bn % vector
        or threads * vector % bn
        or bm * bn % (threads * vector)
    ):
        raise ValueError("Reduction vectors must cover whole rows and partition the tile exactly")
    tiles = rows // bm * (width // bn)
    stripe = threads * vector // bn
    stripes = bm // stripe

    @T.macro
    def reduce_mailbox(mailbox, out, epochs, counts, residual):
        with T.Kernel(tiles * stripes, threads=threads) as job:
            generation = epochs[1]
            slot = T.cast(generation % 2, T.int32)
            tx = T.get_thread_binding()
            if job == 0 and tx == 0:
                epochs[0] = generation
            if wait:
                # Each reader acquires all eight publications before its vector loads.
                expected = ((generation + 1) // 2) * world
                while T.atomic_load(counts[slot], memory_order="acquire", scope="system") != expected:
                    T.evaluate(T.call_extern("int32", "__nanosleep", T.uint32(64)))
            tile = job // stripes
            row = job % stripes * stripe + tx // (bn // vector)
            col = (tx % (bn // vector)) * vector
            accum = T.alloc_local((vector,), T.float32)
            values = T.alloc_local((vector,), T.bfloat16)
            T.clear(accum)
            for peer in T.unroll(world):
                for j in T.vectorized(vector):
                    values[j] = mailbox[slot, tile, peer, row, col + j]
                for j in T.unroll(vector):
                    accum[j] += T.cast(values[j], T.float32)
            out_row = tile // (width // bn) * bm + row
            out_col = tile % (width // bn) * bn + col
            if add_residual:
                # Match a BF16 ReduceScatter followed by a BF16 residual add.
                skip = T.alloc_local((vector,), T.bfloat16)
                for j in T.vectorized(vector):
                    skip[j] = residual[out_row, out_col + j]
                for j in T.unroll(vector):
                    reduced = T.cast(T.cast(accum[j], T.bfloat16), T.float32)
                    values[j] = T.cast(reduced + T.cast(skip[j], T.float32), T.bfloat16)
                for j in T.vectorized(vector):
                    out[out_row, out_col + j] = values[j]
            else:
                for j in T.vectorized(vector):
                    out[out_row, out_col + j] = T.cast(accum[j], T.bfloat16)

    if add_residual:

        @T.prim_func
        def reduce_tiles(
            mailbox: T.Tensor((2, tiles, world, bm, bn), T.bfloat16),
            out: T.Tensor((rows, width), T.bfloat16),
            epochs: T.Tensor((2,), T.int64),
            counts: T.Tensor((2,), T.int64),
            residual: T.Tensor((rows, width), T.bfloat16),
        ):
            reduce_mailbox(mailbox, out, epochs, counts, residual)

    else:

        @T.prim_func
        def reduce_tiles(
            mailbox: T.Tensor((2, tiles, world, bm, bn), T.bfloat16),
            out: T.Tensor((rows, width), T.bfloat16),
            epochs: T.Tensor((2,), T.int64),
            counts: T.Tensor((2,), T.int64),
        ):
            reduce_mailbox(mailbox, out, epochs, counts, out)

    return tilelang.compile(reduce_tiles, target="ppu", execution_backend="tvm_ffi")


def _compile_rmsnorm(rows, width, eps, *, add_residual, threads=128, raw=True):
    @T.macro
    def normalize(source, residual, weight, updated, out):
        with T.Kernel(rows, threads=threads) as row:
            values = T.alloc_fragment((1, width), T.bfloat16)
            scales = T.alloc_fragment((width,), T.bfloat16)
            squares = T.alloc_fragment((1, width), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            T.copy(source[row, 0], values)
            if add_residual:
                skip = T.alloc_fragment((1, width), T.bfloat16)
                T.copy(residual[row, 0], skip)
                for i, j in T.Parallel(1, width):
                    values[i, j] = T.cast(T.cast(values[i, j], T.float32) + T.cast(skip[i, j], T.float32), T.bfloat16)
                T.copy(values, updated[row, 0])
            for i, j in T.Parallel(1, width):
                value = T.cast(values[i, j], T.float32)
                squares[i, j] = value * value
            T.reduce_sum(squares, total, dim=1)
            T.copy(weight, scales)
            inv_rms = T.rsqrt(total[0] / width + eps)
            for i, j in T.Parallel(1, width):
                values[i, j] = T.cast(T.cast(values[i, j], T.float32) * inv_rms * T.cast(scales[j], T.float32), T.bfloat16)
            T.copy(values, out[row, 0])

    if add_residual:

        @T.prim_func
        def rmsnorm(
            source: T.Tensor((rows, width), T.bfloat16),
            residual: T.Tensor((rows, width), T.bfloat16),
            weight: T.Tensor((width,), T.bfloat16),
            updated: T.Tensor((rows, width), T.bfloat16),
            out: T.Tensor((rows, width), T.bfloat16),
        ):
            normalize(source, residual, weight, updated, out)

    else:

        @T.prim_func
        def rmsnorm(
            source: T.Tensor((rows, width), T.bfloat16),
            weight: T.Tensor((width,), T.bfloat16),
            out: T.Tensor((rows, width), T.bfloat16),
        ):
            normalize(source, source, weight, source, out)

    kernel = tilelang.compile(rmsnorm, target="ppu", execution_backend="tvm_ffi")
    return _entry(kernel) if raw else kernel


def _entry(kernel):
    return kernel.adapter.get_exportable_executable().jit().main


class GemmReduceScatter:
    """Collective TP8 workspace for X[M,K/8] @ W[N,K/8].T -> Y[M/8,N].

    Construct on each rank with a fixed local BF16 weight. Enter, submit and
    exit in the same order on all ranks, on the construction stream. Rows of
    the global input are in destination-rank order. Replay captured graphs
    only while this workspace and its input/output tensors are alive.
    store_bytes selects 4-byte direct stores or 8/16-byte warp-packed stores.
    With norm_weight, supply the local residual shard and a separate updated
    residual buffer at each call. The main output then holds the normalized
    shard. Both the rank reduction and the residual add round to BF16 before
    RMSNorm, which accumulates statistics in FP32.
    """

    def __init__(self, session, rows_per_rank, weight, *, store_bytes=4, norm_weight=None, eps=1e-6):
        if session.world != 8 or weight.ndim != 2 or weight.device != session.device or weight.dtype != torch.bfloat16:
            raise ValueError("Expected eight local ranks and a BF16 [N,K/8] weight on the session device")
        self.rows = rows_per_rank
        self.width, self.hidden = weight.shape
        self.bm = 256 if self.rows % 256 == 0 else 128 if self.rows % 128 == 0 else 64
        self.bn = 128
        self.bk = 32 if self.bm == 64 else 64
        if min(self.rows, self.width, self.hidden) <= 0 or self.rows % self.bm or self.width % self.bn or self.hidden % self.bk:
            raise ValueError(f"Rows per rank, N and local K must be positive multiples of 64, {self.bn} and {self.bk}")
        if norm_weight is not None:
            if norm_weight.shape != (self.width,) or norm_weight.dtype != torch.bfloat16 or norm_weight.device != session.device:
                raise ValueError(f"Expected a BF16 norm weight of shape {(self.width,)} on {session.device}")
            if not math.isfinite(eps) or eps <= 0:
                raise ValueError("RMSNorm epsilon must be positive and finite")
            norm_weight = norm_weight.clone(memory_format=torch.contiguous_format)
        self._session = session
        self._stream = torch.cuda.current_stream(session.device)
        self._work_device = tilelang.tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), session.device.index)
        self._weight = weight.t().contiguous()
        self._tiles = self.rows // self.bm * (self.width // self.bn)
        self._project = _entry(
            _compile_projection(self.rows, self.width, self.hidden, self.bm, self.bn, self.bk, scatter=True, store_bytes=store_bytes)
        )
        self._publish = _entry(_compile_publish()) if self.rows <= 128 else None
        self._norm_weight = norm_weight
        self._reduce = _entry(
            _compile_reduction(
                self.rows, self.width, self.bm, self.bn, wait=self._publish is not None, add_residual=norm_weight is not None
            )
        )
        self._norm = _compile_rmsnorm(self.rows, self.width, eps, add_residual=False) if norm_weight is not None else None
        self._stack = None

    def __enter__(self):
        if self._stack is not None or torch.cuda.current_stream(self._session.device) != self._stream:
            raise RuntimeError("Enter the inactive workspace on its construction stream")
        with ExitStack() as stack:
            self._mailbox, self._peers = stack.enter_context(
                self._session.allocate_tensor((2, self._tiles, 8, self.bm, self.bn), torch.bfloat16)
            )
            self._epochs = torch.zeros(2, dtype=torch.int64, device=self._session.device)
            self._counts, self._counter_peers = stack.enter_context(self._session.allocate_tensor((2,), torch.int64))
            self._counts.zero_()
            self._session.barrier()
            self._stream.synchronize()
            self._stack = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        with self._stack, torch.cuda.stream(self._stream):
            self._session.barrier()
            self._stream.synchronize()
            self._mailbox = self._peers = self._counts = self._counter_peers = self._epochs = None
        self._stack = None

    def __call__(self, x, out, *, residual=None, updated=None):
        session = self._session
        if self._stack is None or torch.cuda.current_stream(session.device) != self._stream:
            raise RuntimeError("Submit inside the active workspace on its construction stream")
        local_shape = (self.rows, self.width)
        buffers = ((x, (8 * self.rows, self.hidden)), (out, local_shape))
        if self._norm is not None:
            buffers += ((residual, local_shape), (updated, local_shape))
        elif residual is not None or updated is not None:
            raise ValueError("Residual buffers require a norm weight at construction")
        for tensor, shape in buffers:
            if (
                tensor is None
                or tensor.shape != shape
                or tensor.dtype != torch.bfloat16
                or tensor.device != session.device
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"Expected contiguous BF16 {shape} on {session.device}")
        if self._norm is not None:
            for dst, others in ((updated, (residual, out)), (out, (residual,))):
                start, end = dst.data_ptr(), dst.data_ptr() + dst.nbytes
                if any(start < other.data_ptr() + other.nbytes and other.data_ptr() < end for other in others):
                    raise ValueError("Residual, updated residual and normalized output require disjoint storage")
            if any(tensor.data_ptr() % 32 for tensor in (residual, updated, out)):
                raise ValueError("RMSNorm buffers must be aligned to 32 bytes")
        # Finishing step g requires a publication from every rank. Each sender
        # retired its reads of g-1 before publishing g, so g+1 can reuse that slot.
        with tvm_ffi.use_raw_stream(self._work_device, self._stream.cuda_stream):
            self._project(x, self._weight, self._peers, session.rank, self._epochs)
            if self._publish is None:
                self._session.barrier()
            else:
                # Publishing on the GEMM stream orders all CTAs' peer stores.
                self._publish(self._counter_peers, self._epochs)
            if self._norm is None:
                self._reduce(self._mailbox, out, self._epochs, self._counts)
            else:
                self._reduce(self._mailbox, updated, self._epochs, self._counts, residual)
                self._norm(updated, self._norm_weight, out)
