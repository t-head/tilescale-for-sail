"""TP8 BF16 AllReduce, residual add and RMSNorm for decode on peer-accessible PPUs."""

from contextlib import ExitStack
import math

import torch
import tvm_ffi
import tilelang
from tilelang.ppu import language as T


_WORLD = 8
_HIDDEN = 4096
_ALIGNMENT = 64


@T.macro
def _packet(generation, low, high):
    a = T.cast(T.reinterpret("uint16", low), T.uint32)
    b = T.cast(T.reinterpret("uint16", high), T.uint32)
    return (T.cast(generation, T.uint64) << 32) | T.cast(a | (b << 16), T.uint64)


@T.macro
def _wait_packet(mailbox, slot, offset, generation, order="relaxed", scope="system"):
    bits = T.alloc_var(T.uint64)
    bits = T.cast(T.atomic_load(mailbox[slot, offset], memory_order=order, scope=scope), T.uint64)
    while T.cast(bits >> 32, T.uint32) != generation:
        bits = T.cast(T.atomic_load(mailbox[slot, offset], memory_order=order, scope=scope), T.uint64)
    return T.cast(bits, T.uint32)


@T.macro
def _add_residual(bits, residual):
    return T.cast(T.cast(T.reinterpret("bfloat16", T.cast(bits, T.uint16)), T.float32) + T.cast(residual, T.float32), T.bfloat16)


@T.macro
def _sum_pair(parts, group, lane, generation):
    low = T.alloc_var(T.float32, init=0)
    high = T.alloc_var(T.float32, init=0)
    for src in T.unroll(_WORLD):
        bits = parts[group, src, lane]
        low += T.cast(T.reinterpret("bfloat16", T.cast(bits, T.uint16)), T.float32)
        high += T.cast(T.reinterpret("bfloat16", T.cast(bits >> 16, T.uint16)), T.float32)
    return _packet(generation, T.cast(low, T.bfloat16), T.cast(high, T.bfloat16))


@T.macro
def _finish_row(source, residual, weight, updated, output, row, generation, eps, threads, packets):
    if packets:
        slot = T.cast(generation % 2, T.int32)
        unpacked = T.alloc_shared((_HIDDEN,), T.bfloat16)
        for step in T.unroll(_HIDDEN // (2 * threads)):
            j = step * threads + T.get_thread_binding()
            bits = _wait_packet(source, slot, row * (_HIDDEN // 2) + j, generation)
            unpacked[2 * j] = T.reinterpret("bfloat16", T.cast(bits, T.uint16))
            unpacked[2 * j + 1] = T.reinterpret("bfloat16", T.cast(bits >> 16, T.uint16))
        T.sync_threads()
    values = T.alloc_fragment((1, _HIDDEN), T.float32)
    squares = T.alloc_fragment((1, _HIDDEN), T.float32)
    total = T.alloc_fragment((1,), T.float32)
    for j in T.Parallel(_HIDDEN):
        reduced = unpacked[j] if packets else source[row, j]
        value = T.cast(T.cast(reduced, T.float32) + T.cast(residual[row, j], T.float32), T.bfloat16)
        updated[row, j] = value
        fp = T.cast(value, T.float32)
        values[0, j] = fp
        squares[0, j] = fp * fp
    T.reduce_sum(squares, total, dim=1)
    for j in T.Parallel(_HIDDEN):
        output[row, j] = T.cast(values[0, j] * T.rsqrt(total[0] / _HIDDEN + eps) * T.cast(weight[j], T.float32), T.bfloat16)


@T.macro
def _finish_one_token(sums, weight, updated, output, part, generation, stripes, groups, eps):
    tiles = T.alloc_fragment((1, stripes), T.float32)
    total = T.alloc_fragment((1,), T.float32)
    for j in T.Parallel(stripes):
        bits = _wait_packet(sums, 0, j, generation, "acquire", "device")
        tiles[0, j] = T.reinterpret("float32", bits)
    T.reduce_sum(tiles, total, dim=1)
    T.sync_threads()
    for j in T.Parallel(_HIDDEN // groups):
        i = part * (_HIDDEN // groups) + j
        output[0, i] = T.cast(
            T.cast(updated[0, i], T.float32) * T.rsqrt(total[0] / _HIDDEN + eps) * T.cast(weight[i], T.float32), T.bfloat16
        )


def _compile_exchange(tokens, eps):
    one_shot = tokens == 1
    # One token uses one peer exchange. Larger inputs partition the reduction
    # over the eight ranks, so each sender transmits each input pair just once.
    columns = 32 if one_shot else 16
    lanes = columns // 2
    stripes = _HIDDEN // columns if one_shot else _HIDDEN // (_WORLD * columns)
    inline_norm = 2 <= tokens <= 16
    # A 1,024-thread CTA normalizes the full row. Only its active exchange
    # warps send packets, with one independent stripe per group of eight peers.
    exchange_threads = (256 if tokens <= 4 else 512) if inline_norm else _WORLD * lanes
    threads = 1024 if inline_norm else exchange_threads
    stripes_per_block = exchange_threads // (_WORLD * lanes)
    blocks_per_row = stripes // stripes_per_block
    finish_blocks = 4 if one_shot else 0
    tasks = tokens * blocks_per_row + finish_blocks
    words = tokens * stripes * _WORLD * lanes

    @T.prim_func
    def exchange(
        partial: T.Tensor((tokens, _HIDDEN), T.bfloat16),
        input_peers: T.Tensor((_WORLD,), T.ptr),
        result_peers: T.Tensor((_WORLD,), T.ptr),
        residual: T.Tensor((tokens, _HIDDEN), T.bfloat16),
        weight: T.Tensor((_HIDDEN,), T.bfloat16),
        updated: T.Tensor((tokens, _HIDDEN), T.bfloat16),
        output: T.Tensor((tokens, _HIDDEN), T.bfloat16),
        sums: T.Tensor((tokens, stripes), T.uint64),
        rank: T.int32,
        cursor: T.Tensor((1,), T.uint64),
    ):
        with T.Kernel(tasks, threads=threads):
            tx = T.get_thread_binding()
            ticket = T.alloc_shared((1,), T.uint64)
            if tx == 0:
                ticket[0] = T.atomic_add(cursor[0], T.uint64(1), return_prev=True)
            T.sync_threads()
            # Resident blocks take tickets in order on each rank. A block
            # waiting for its stripe cannot starve an unscheduled earlier stripe.
            task = T.cast(ticket[0] % tasks, T.int32)
            generation = T.cast(ticket[0] // tasks + 1, T.uint32)
            slot = T.cast(generation % 2, T.int32)
            if one_shot and task >= blocks_per_row:
                # The four output blocks receive tickets after all producers.
                _finish_one_token(sums, weight, updated, output, task - blocks_per_row, generation, stripes, 4, eps)
            else:
                row, block = task // blocks_per_row, task % blocks_per_row
                group = tx // (_WORLD * lanes)
                stripe = block * stripes_per_block + group
                stripe_id = row * stripes + stripe
                peer, lane = (tx // lanes) % _WORLD, tx % lanes
                parts = T.alloc_shared((stripes_per_block, _WORLD, lanes), T.uint32)
                if tx < exchange_threads:
                    base = stripe if one_shot else peer * stripes + stripe
                    col = (base * lanes + lane) * 2
                    remote = T.make_tensor(input_peers[peer], (2, words), T.uint64)
                    local = T.make_tensor(input_peers[rank], (2, words), T.uint64)
                    packet = _packet(generation, partial[row, col], partial[row, col + 1])
                    # Tag and data travel in one aligned 64-bit system atomic.
                    if one_shot and peer == rank:
                        parts[group, peer, lane] = T.cast(packet, T.uint32)
                    else:
                        T.atomic_store(
                            remote[slot, (stripe_id * _WORLD + rank) * lanes + lane], packet, memory_order="relaxed", scope="system"
                        )
                        parts[group, peer, lane] = _wait_packet(local, slot, (stripe_id * _WORLD + peer) * lanes + lane, generation)
                T.sync_threads()

                if one_shot:
                    squares = T.alloc_fragment((1, lanes), T.float32)
                    total = T.alloc_fragment((1,), T.float32)
                    for j in T.Parallel(lanes):
                        pair = _sum_pair(parts, 0, j, generation)
                        i = stripe * columns + 2 * j
                        low = _add_residual(pair, residual[row, i])
                        high = _add_residual(pair >> 16, residual[row, i + 1])
                        updated[row, i] = low
                        updated[row, i + 1] = high
                        x, y = T.cast(low, T.float32), T.cast(high, T.float32)
                        squares[0, j] = x * x + y * y
                    T.reduce_sum(squares, total, dim=1)
                    T.sync_threads()
                    if tx == 0:
                        bits = T.reinterpret("uint32", total[0])
                        stamp = (T.cast(generation, T.uint64) << 32) | T.cast(bits, T.uint64)
                        T.atomic_store(sums[row, stripe], stamp, memory_order="release")
                else:
                    if tx < exchange_threads:
                        reduced = _sum_pair(parts, group, lane, generation)
                        target = T.make_tensor(result_peers[peer], (2, tokens * _HIDDEN // 2), T.uint64)
                        pos = row * (_HIDDEN // 2) + (rank * stripes + stripe) * lanes + lane
                        T.atomic_store(target[slot, pos], reduced, memory_order="relaxed", scope="system")
                    if inline_norm and block == blocks_per_row - 1:
                        # Tickets for all earlier stripes of this row have already
                        # been claimed. Their producers can progress while we wait.
                        T.sync_threads()
                        source = T.make_tensor(result_peers[rank], (2, tokens * _HIDDEN // 2), T.uint64)
                        _finish_row(source, residual, weight, updated, output, row, generation, eps, threads, True)

    return _compile(exchange)


def _compile_norm(tokens, eps, threads, *, packets):
    shape = (2, tokens * _HIDDEN // 2) if packets else (tokens, _HIDDEN)
    dtype = T.int64 if packets else T.bfloat16
    stripes = _HIDDEN // (_WORLD * 16)

    @T.prim_func
    def add_rmsnorm(
        source: T.Tensor(shape, dtype),
        residual: T.Tensor((tokens, _HIDDEN), T.bfloat16),
        weight: T.Tensor((_HIDDEN,), T.bfloat16),
        updated: T.Tensor((tokens, _HIDDEN), T.bfloat16),
        output: T.Tensor((tokens, _HIDDEN), T.bfloat16),
        cursor: T.Tensor((1,), T.uint64),
    ):
        with T.Kernel(tokens, threads=threads) as row:
            generation = T.cast(cursor[0] // (tokens * stripes), T.uint32) if packets else T.uint32(0)
            _finish_row(source, residual, weight, updated, output, row, generation, eps, threads, packets)

    return _compile(add_rmsnorm)


def _compile(func):
    return tilelang.compile(func, target="ppu", execution_backend="tvm_ffi").adapter.get_exportable_executable().jit().main


class AllReduceResidualRMSNorm:
    """Collective inference workspace on eight local PPUs. Submit in the same order on every rank.

    Residual and weight are replicated. Both outputs are contiguous BF16 tensors in ordinary
    device memory. The construction stream orders calls, graph replay and workspace teardown.
    """

    def __init__(self, session, tokens, weight, *, eps=1e-6):
        if session.world != _WORLD or weight.device != session.device or weight.dtype != torch.bfloat16 or weight.shape != (_HIDDEN,):
            raise ValueError("Expected TP8 and a BF16 norm weight of shape [4096] on the session device")
        if type(tokens) is not int or not 1 <= tokens <= 32 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected 1 to 32 decode tokens and a positive finite epsilon")
        self._session = session
        self._shape = (tokens, _HIDDEN)
        self._weight = weight.contiguous()
        if self._weight.data_ptr() % _ALIGNMENT:
            self._weight = self._weight.clone()
        self._stream = torch.cuda.current_stream(session.device)
        self._work_device = tilelang.tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), session.device.index)
        self._exchange = _compile_exchange(tokens, eps)
        self._norm = _compile_norm(tokens, eps, 512, packets=True) if tokens > 16 else None
        self._stack = None

    def __enter__(self):
        if self._stack is not None or torch.cuda.current_stream(self._session.device) != self._stream:
            raise RuntimeError("Enter the inactive workspace on its construction stream")
        tokens, hidden = self._shape
        single = tokens == 1
        with ExitStack() as stack:
            # A rank can only reach generation g + 2 after every peer has
            # contributed to g + 1 and therefore finished consuming g.
            words = tokens * hidden // 2
            local, self._input_peers = stack.enter_context(
                self._session.allocate_tensor((2, words * (_WORLD if single else 1)), torch.int64)
            )
            local.zero_()
            if single:
                self._results, self._result_peers = local, self._input_peers
            else:
                self._results, self._result_peers = stack.enter_context(self._session.allocate_tensor((2, words), torch.int64))
                self._results.zero_()
            stripes = hidden // 32 if single else hidden // (_WORLD * 16)
            self._sums = torch.zeros((tokens, stripes), device=self._session.device, dtype=torch.uint64)
            self._cursor = torch.zeros(1, device=self._session.device, dtype=torch.uint64)
            self._session.barrier()
            self._stream.synchronize()
            self._stack = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        stack, self._stack = self._stack, None
        with stack, torch.cuda.stream(self._stream):
            self._session.barrier()
            self._stream.synchronize()
            self._results = self._input_peers = self._result_peers = self._cursor = self._sums = None

    def bind(self, partial, residual, updated, output):
        """Prepare a repeatable call on these buffers and the construction stream, including for graph capture."""
        if self._stack is None or torch.cuda.current_stream(self._session.device) != self._stream:
            raise RuntimeError("Bind inside the active workspace on its construction stream")
        for tensor in (partial, residual, updated, output):
            if (
                tensor.shape != self._shape
                or tensor.device != self._session.device
                or tensor.dtype != torch.bfloat16
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"Expected contiguous BF16 {self._shape} on {self._session.device}")
        live = [partial, residual, self._weight]
        for dst in (updated, output):
            start, end = dst.data_ptr(), dst.data_ptr() + dst.nbytes
            if any(start < src.data_ptr() + src.nbytes and src.data_ptr() < end for src in live):
                raise ValueError("Outputs require separate storage ranges from the inputs and each other")
            live.append(dst)
        # Contiguous BF16 slices can start on an odd halfword. Vectorized PPU
        # loads and stores require aligned addresses even for contiguous tensors.
        input_copies, output_copies = [], []
        aligned = []
        for source, reading in ((partial, True), (residual, True), (updated, False), (output, False)):
            buffer = source
            if source.data_ptr() % _ALIGNMENT:
                buffer = torch.empty_like(source)
                if reading:
                    input_copies.append((buffer, source))
                else:
                    output_copies.append((source, buffer))
            aligned.append(buffer)
        partial, residual, updated, output = aligned
        lifetime = self._stack
        exchange_args = (
            partial,
            self._input_peers,
            self._result_peers,
            residual,
            self._weight,
            updated,
            output,
            self._sums,
            self._session.rank,
            self._cursor,
        )
        norm_args = (self._results, residual, self._weight, updated, output, self._cursor)

        # Bind zero-copy DLPack views once for repeated FFI calls on these buffers.
        exchange_args = tuple(tvm_ffi.from_dlpack(arg.detach()) if isinstance(arg, torch.Tensor) else arg for arg in exchange_args)
        if self._norm is not None:
            norm_args = tuple(tvm_ffi.from_dlpack(arg.detach()) for arg in norm_args)

        def run():
            if self._stack is not lifetime:
                raise RuntimeError("The bound workspace has expired")
            with tvm_ffi.use_raw_stream(self._work_device, self._stream.cuda_stream):
                self._exchange(*exchange_args)
                if self._norm is not None:
                    self._norm(*norm_args)

        if input_copies or output_copies:

            def run_views():
                if self._stack is not lifetime:
                    raise RuntimeError("The bound workspace has expired")
                with torch.cuda.stream(self._stream):
                    for dst, src in input_copies:
                        dst.copy_(src)
                    run()
                    for dst, src in output_copies:
                        dst.copy_(src)

            return run_views
        return run

    def __call__(self, partial, residual, updated, output):
        self.bind(partial, residual, updated, output)()
