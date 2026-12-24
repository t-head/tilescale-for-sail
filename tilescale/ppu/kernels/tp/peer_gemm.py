"""TileLang GEMM with peer activations retained in CTA shared memory."""

import tilelang.ppu.language as T


def make_resident_peer_gemm(
    rows, width, hidden, *, block_rows, block_cols, block_k, threads, column_tiles=None, pipeline_across_columns=False, source_rank=None
):
    """Build a two-rank GEMM over mapped activation pointers and [N, K] weights.

    Each CTA fetches its [block_rows, K] activation once, then reuses it for
    every column tile assigned to the CTA. The default assigns all output
    columns to that CTA. A smaller column_tiles value adds parallel CTAs.
    The caller must publish the peer activations before launching the kernel.
    pipeline_across_columns keeps the weight prefetch pipeline active across
    output tiles. Set source_rank to project just one shard into a [rows, N]
    output. The default output is [2 * rows, N], in rank order.
    """
    if min(rows, width, hidden, block_rows, block_cols, block_k, threads) <= 0:
        raise ValueError("GEMM dimensions, tile sizes, and threads must be positive")
    if rows % block_rows or hidden % block_k:
        raise ValueError("Rows and hidden size must be divisible by their tile sizes")
    row_tiles = rows // block_rows
    output_tiles = (width + block_cols - 1) // block_cols
    k_tiles = hidden // block_k
    if source_rank not in (None, 0, 1):
        raise ValueError("source_rank must be 0 or 1 when specified")
    output_rows = 2 * rows if source_rank is None else rows
    if column_tiles is None:
        column_tiles = output_tiles
    if not 0 < column_tiles <= output_tiles:
        raise ValueError("column_tiles must fit within the number of output tiles")

    @T.prim_func
    def resident_peer_gemm(
        pointers: T.Tensor((2,), T.ptr),
        weight: T.Tensor((width, hidden), T.bfloat16),
        output: T.Tensor((output_rows, width), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(output_tiles, column_tiles), output_rows // block_rows, threads=threads) as (bx, by):
            rank = by // row_tiles if source_rank is None else source_rank
            row = by % row_tiles * block_rows
            out_row = by * block_rows
            shard = T.make_tensor(pointers[rank], (rows, hidden), T.bfloat16)
            activation = T.alloc_shared((block_rows, hidden), T.bfloat16)
            weight_tile = T.alloc_shared((block_cols, block_k), T.bfloat16)
            accum = T.alloc_fragment((block_rows, block_cols), T.float32)

            # Only this copy touches the peer allocation.
            T.copy(shard[row : row + block_rows, :], activation, prefer_instruction="sync")
            tiles = T.min(column_tiles, output_tiles - bx * column_tiles)
            if pipeline_across_columns:
                # Refill the next weight tile even at an output-column boundary.
                for step in T.Pipelined(tiles * k_tiles, num_stages=2):
                    col = (bx * column_tiles + step // k_tiles) * block_cols
                    ko = step % k_tiles
                    start = ko * block_k
                    T.copy(weight[col : col + block_cols, start : start + block_k], weight_tile)
                    if ko == 0:
                        T.clear(accum)
                    T.gemm(
                        activation[:, start : start + block_k],
                        weight_tile,
                        accum,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    if ko == k_tiles - 1:
                        T.copy(accum, output[out_row : out_row + block_rows, col : col + block_cols])
            else:
                for tile in T.serial(tiles):
                    col = (bx * column_tiles + tile) * block_cols
                    T.clear(accum)
                    for ko in T.Pipelined(k_tiles, num_stages=2):
                        start = ko * block_k
                        T.copy(weight[col : col + block_cols, start : start + block_k], weight_tile)
                        T.gemm(
                            activation[:, start : start + block_k],
                            weight_tile,
                            accum,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                    T.copy(accum, output[out_row : out_row + block_rows, col : col + block_cols])

    return resident_peer_gemm
