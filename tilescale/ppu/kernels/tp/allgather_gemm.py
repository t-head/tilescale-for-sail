"""Sequence-parallel AllGather followed by a TP column-parallel GEMM."""

import torch
import torch.distributed as dist
import tilelang
from tilelang.ppu import language as T

from ._acblas import AcBlasProjection


def _supports_tilelang(tile_rows, width, hidden, config):
    bm, bn, bk, stages = config
    return min(bm, bn, bk) > 0 and stages >= 0 and not (tile_rows % bm or width % bn or hidden % bk)


def _make_gemm(ranks, rows, tile_rows, hidden, width, config):
    bm, bn, bk, stages = config
    blocks_per_rank = tile_rows // bm

    @T.prim_func
    def gemm(
        gathered: T.Tensor((ranks, tile_rows, hidden), T.bfloat16),
        weight: T.Tensor((width, hidden), T.bfloat16),
        out: T.Tensor((ranks, rows, width), T.bfloat16),
        offset: T.int32,
    ):
        with T.Kernel(width // bn, ranks * blocks_per_rank, threads=128) as (bx, by):
            rank = by // blocks_per_rank
            row = by % blocks_per_rank * bm
            a = T.alloc_shared((bm, bk), T.bfloat16)
            b = T.alloc_shared((bn, bk), T.bfloat16)
            acc = T.alloc_fragment((bm, bn), T.float32)
            T.clear(acc)
            for ko in T.Pipelined(hidden // bk, num_stages=stages):
                T.copy(gathered[rank, row : row + bm, ko * bk : (ko + 1) * bk], a)
                T.copy(weight[bx * bn : (bx + 1) * bn, ko * bk : (ko + 1) * bk], b)
                T.gemm(a, b, acc, transpose_B=True)
            T.copy(acc, out[rank, offset + row : offset + row + bm, bx * bn : (bx + 1) * bn])

    return gemm


class AllGatherGemm:
    """Fixed-shape workspace for an AllGather-GEMM projection within a PCCL group.

    Construct one workspace per rank and issue calls on its owning stream.
    Every rank must choose the same chunk count and call order. Input rows
    and output columns are sharded equally. Output rows are in rank order.
    Set `gemm="acblas"` to call the SAIL library directly. With multiple
    chunks, set `overlap=False` to keep identical GEMM and collective calls
    on the owning stream for an otherwise matched serial comparison.
    """

    def __init__(self, rows, weight, *, chunks=1, gemm="torch", group=None, overlap=True, tilelang_config=None):
        if not dist.is_initialized():
            raise RuntimeError("Initialize the SAIL PyTorch process group before constructing AllGatherGemm")
        if not torch.is_tensor(weight) or weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("weight must be a contiguous [N/rank, K] BF16 tensor")
        if weight.device.type != "cuda":
            raise ValueError("weight must be on a SAIL PPU device")
        if rows <= 0 or chunks < 1 or rows % chunks:
            raise ValueError("rows and chunks must be positive and rows must be divisible by chunks")
        if gemm not in ("torch", "acblas", "tilelang"):
            raise ValueError("gemm must be 'torch', 'acblas', or 'tilelang'")

        self.weight = weight
        self.device = weight.device
        self.group = group
        self.ranks = dist.get_world_size(group)
        self.rows = rows
        self.width, self.hidden = weight.shape
        self.chunks = chunks
        self.tile_rows = rows // chunks
        if self.hidden <= 0 or self.width <= 0:
            raise ValueError("weight dimensions must be positive")
        if tilelang_config is None:
            tilelang_config = (128, 128, 32, 2)
        if gemm == "tilelang" and not _supports_tilelang(self.tile_rows, self.width, self.hidden, tilelang_config):
            raise ValueError("TileLang GEMM requires positive, aligned tile sizes and a nonnegative stage count")
        self._overlap = overlap and chunks > 1
        self._gemm = None

        with torch.cuda.device(self.device):
            self._compute = torch.cuda.current_stream()
            self._communication = torch.cuda.Stream() if self._overlap else self._compute
            self._inputs_ready = torch.cuda.Event() if self._overlap else None
            self._gathered = [
                torch.empty((self.ranks, self.tile_rows, self.hidden), dtype=weight.dtype, device=self.device) for _ in range(chunks)
            ]
            self._ready = [torch.cuda.Event() for _ in range(chunks)] if self._overlap else []
            self._consumed = [torch.cuda.Event() for _ in range(chunks)] if self._overlap else []
            for event in self._consumed:
                event.record(self._compute)
            if gemm == "tilelang":
                kernel = tilelang.compile(
                    _make_gemm(self.ranks, rows, self.tile_rows, self.hidden, self.width, tilelang_config),
                    target="ppu",
                    execution_backend="tvm_ffi",
                )
                self._gemm = lambda gathered, out, offset: kernel(gathered, weight, out, offset)
            elif gemm == "acblas":
                self._gemm = AcBlasProjection(weight, self._compute)

    @property
    def output_shape(self):
        return (self.ranks, self.rows, self.width)

    def _gather(self, shard, gathered):
        work = dist.all_gather_into_tensor(gathered.view(-1, self.hidden), shard, group=self.group, async_op=True)
        # PCCL runs on the process group's stream. wait() orders the currently
        # selected stream after collective completion.
        work.wait()

    def _project(self, gathered, out, offset):
        if self._gemm is not None:
            self._gemm(gathered, out, offset)
            return
        if self.chunks == 1:
            torch.mm(gathered.view(-1, self.hidden), self.weight.t(), out=out.view(-1, self.width))
        else:
            torch.bmm(
                gathered,
                self.weight.t().expand(self.ranks, -1, -1),
                out=out[:, offset : offset + self.tile_rows],
            )

    def __call__(self, shard, out):
        """Write the local projection for all ranks' input rows into out."""
        for tensor, shape in ((shard, (self.rows, self.hidden)), (out, self.output_shape)):
            if tensor.shape != shape or tensor.device != self.device or tensor.dtype != self.weight.dtype or not tensor.is_contiguous():
                raise ValueError(f"Expected a contiguous BF16 tensor of shape {shape} on {self.device}")
        if torch.cuda.current_stream(self.device) != self._compute:
            raise RuntimeError("AllGatherGemm must run on the stream that owns its workspace")

        if not self._overlap:
            for index, part in enumerate(shard.split(self.tile_rows)):
                self._gather(part, self._gathered[index])
                self._project(self._gathered[index], out, index * self.tile_rows)
            return

        self._inputs_ready.record(self._compute)
        self._communication.wait_event(self._inputs_ready)
        for index, part in enumerate(shard.split(self.tile_rows)):
            with torch.cuda.stream(self._communication):
                self._communication.wait_event(self._consumed[index])
                self._gather(part, self._gathered[index])
                self._ready[index].record(self._communication)
            self._compute.wait_event(self._ready[index])
            self._project(self._gathered[index], out, index * self.tile_rows)
            self._consumed[index].record(self._compute)
