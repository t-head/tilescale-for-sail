"""PPU GEMM that consumes local activation shards as they become ready."""

import torch
import tilelang
from tilelang.ppu import language as T
from tilelang.transform import PassConfigKey


def compile_dense_ready_projection(world, rows, width, hidden, *, wait_for_shards=True, packed_weight=False):
    """Use the dense two-dimensional GEMM grid with a per-shard acquire."""
    block_rows = 256 if rows % 256 == 0 else 128 if rows % 128 == 0 else 64
    block_cols = 128
    block_k = 32 if packed_weight and block_rows == 64 else 64
    if world < 1 or min(rows, width, hidden) < 1 or rows % block_rows or width % block_cols or hidden % block_k:
        raise ValueError("Dense ready GEMM requires whole tiles in each shard and in N and K")
    row_tiles = rows // block_rows
    total_rows = world * rows
    weight_shape = (hidden, width) if packed_weight else (width, hidden)
    shared_shape = (block_k, block_cols) if packed_weight else (block_cols, block_k)

    @T.prim_func
    def dense_ready_gemm(
        gathered: T.Tensor((total_rows, hidden), T.bfloat16),
        weight: T.Tensor(weight_shape, T.bfloat16),
        output: T.Tensor((total_rows, width), T.bfloat16),
        ready: T.Tensor((world,), T.int64),
        rank: T.int32,
        generation: T.int64,
    ):
        with T.Kernel(width // block_cols, world * row_tiles, threads=256 if block_rows == 256 else 128) as (bx, by):
            a = T.alloc_shared((block_rows, block_k), T.bfloat16)
            b = T.alloc_shared(shared_shape, T.bfloat16)
            accum = T.alloc_fragment((block_rows, block_cols), T.float32)
            row = by * block_rows
            col = bx * block_cols
            if wait_for_shards:
                shard = by // row_tiles
                if shard != 0:
                    # Each reader acquires the publication before loading A.
                    # This keeps a separate block barrier out of the prologue.
                    while T.atomic_load(ready[shard], memory_order="acquire", scope="system") != generation:
                        # Leave bandwidth for the DMA that publishes the marker.
                        T.evaluate(T.call_extern("int32", "__nanosleep", T.uint32(2048)))
            T.clear(accum)
            for step in T.Pipelined(hidden // block_k, num_stages=2):
                T.copy(gathered[row, step * block_k], a)
                if packed_weight:
                    T.copy(weight[step * block_k, col], b)
                else:
                    T.copy(weight[col, step * block_k], b)
                T.gemm(a, b, accum, transpose_B=not packed_weight)
            if wait_for_shards:
                # DMA places activations in consumption order. Only the store
                # converts the row back to the public rank order.
                peer = (rank + world - by // row_tiles) % world
                T.copy(accum, output[peer * rows + by % row_tiles * block_rows, col])
            else:
                T.copy(accum, output[row, col])

    return tilelang.compile(
        dense_ready_gemm,
        target="ppu",
        execution_backend="tvm_ffi",
        pass_configs={PassConfigKey.TL_DISABLE_AIU_LOWER: False, PassConfigKey.TL_DISABLE_LDMAT_SWZL: False},
    )


def make_ready_projection(world, rows, width, hidden, device):
    """Choose the launch geometry for the supported BF16 projection shapes."""
    tall = rows % 256 == 0
    block_rows = 256 if tall else 128 if rows % 128 == 0 else 64
    block_cols = 128
    cu_count = torch.cuda.get_device_properties(device).multi_processor_count
    if cu_count < 5:
        raise ValueError("The ready GEMM requires compute units for both GEMM and signal publication")
    # Resident waiting CTAs leave space for the peer signal kernels.
    workers = min(32, cu_count - 4, rows // block_rows * (width // block_cols))
    return compile_ready_gemm(
        world,
        rows,
        width,
        hidden,
        workers,
        block_rows=block_rows,
        block_cols=block_cols,
        block_k=64,
        threads=256 if tall else 128,
        stages=2,
    )


def compile_ready_gemm(world, rows, width, hidden, workers, *, block_rows, block_cols, block_k, threads, stages):
    """Compile one BF16 GEMM launch over rank-ordered rows with FP32 accumulation."""
    if not 1 <= world <= 32:
        raise ValueError("The GEMM scheduler supports up to 32 ranks")
    if min(rows, width, hidden, workers, block_rows, block_cols, block_k, threads) <= 0 or stages < 0:
        raise ValueError("Dimensions, worker count and tile sizes must be positive")
    if rows % block_rows or width % block_cols or hidden % block_k:
        raise ValueError("GEMM dimensions must be divisible by the block sizes")

    row_tiles, col_tiles = rows // block_rows, width // block_cols
    tiles = row_tiles * col_tiles
    waves = T.ceildiv(tiles, workers)

    @T.prim_func
    def ready_gemm(
        gathered: T.Tensor((world, rows, hidden), T.bfloat16),
        weight: T.Tensor((width, hidden), T.bfloat16),
        output: T.Tensor((world, rows, width), T.bfloat16),
        ready: T.Tensor((world,), T.int64),
        rank: T.int32,
        generation: T.int64,
    ):
        with T.Kernel(workers, threads=threads) as worker:
            selected = T.alloc_shared((1,), T.int32)
            visited = T.alloc_var(T.uint32, 0)
            probe = T.alloc_var(T.int32, rank)
            a = T.alloc_shared((block_rows, block_k), T.bfloat16)
            b = T.alloc_shared((block_cols, block_k), T.bfloat16)
            accum = T.alloc_fragment((block_rows, block_cols), T.float32)
            result = T.alloc_shared((block_rows, block_cols), T.bfloat16)

            for _ in T.serial(world):
                if T.get_thread_binding() == 0:
                    selected[0] = -1
                    while selected[0] < 0:
                        if (visited & (T.uint32(1) << probe)) == 0:  # noqa: SIM102
                            if probe == rank or T.atomic_load(ready[probe], memory_order="acquire", scope="system") >= generation:
                                selected[0] = probe
                        probe = (probe + 1) % world
                    visited = visited | (T.uint32(1) << selected[0])
                T.sync_threads()
                peer = selected[0]
                for wave in T.serial(waves):
                    tile = wave * workers + worker
                    if tile < tiles:
                        row = tile // col_tiles * block_rows
                        col = tile % col_tiles * block_cols
                        T.clear(accum)
                        for step in T.Pipelined(hidden // block_k, num_stages=stages):
                            start = step * block_k
                            T.copy(gathered[peer, row : row + block_rows, start : start + block_k], a)
                            T.copy(weight[col : col + block_cols, start : start + block_k], b)
                            T.gemm(a, b, accum, transpose_B=True)
                        T.copy(accum, result)
                        T.copy(result, output[peer, row, col])
                T.sync_threads()

    return tilelang.compile(
        ready_gemm,
        target="ppu",
        execution_backend="tvm_ffi",
        pass_configs={PassConfigKey.TL_DISABLE_AIU_LOWER: False, PassConfigKey.TL_DISABLE_LDMAT_SWZL: False},
    )
