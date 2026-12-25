"""Exercise rank selection and destination addressing independently of a collective."""

import pytest
import torch
import tilelang
import tilelang.testing
from tvm import tirx
from tilescale.ppu import language as T


@tilelang.testing.requires_ppu
def test_dst_pe_preserves_strided_region():
    @T.prim_func
    def write(src: T.Tensor((2, 8), T.float32), peers: T.Tensor((2,), T.ptr), rank: T.int32):
        with T.Kernel(1, threads=32):
            layout = T.make_tensor(peers[0], (4, 16), T.float32, strides=(32, 1))
            tile = T.alloc_shared((2, 8), T.float32)
            T.copy(src, tile)
            T.copy(tile, layout[1:3, 4:12], dst_pe=rank, peer_pointers=peers)

    kernel = tilelang.compile(write, target="ppu", execution_backend="tvm_ffi")
    src = torch.arange(16, dtype=torch.float32, device="cuda").reshape(2, 8)
    buffers = [torch.empty((4, 32), dtype=src.dtype, device=src.device) for _ in range(2)]
    pointers = torch.tensor([b.data_ptr() for b in buffers], dtype=torch.int64, device=src.device)
    for rank in range(2):
        for buf in buffers:
            buf.fill_(-1)
        kernel(src, pointers, rank)
        for i, buf in enumerate(buffers):
            expected = torch.full_like(buf, -1)
            if i == rank:
                expected[1:3, 4:12] = src
            torch.testing.assert_close(buf, expected, atol=0, rtol=0)


def test_dst_pe_rejects_invalid_mappings():
    buf = tirx.decl_buffer((32,), "float32")
    table = tirx.decl_buffer((2,), "handle")
    for rank in (-1, tirx.IntImm("int32", 2)):
        with pytest.raises(ValueError, match="dst_pe is outside"):
            T.copy(buf, buf, dst_pe=rank, peer_pointers=table)
    with pytest.raises(ValueError, match="one-dimensional"):
        T.copy(buf, buf, dst_pe=0, peer_pointers=tirx.decl_buffer((2, 1), "handle"))
    with pytest.raises(ValueError, match="global destination"):
        T.copy(buf, tirx.decl_buffer((32,), scope="shared"), dst_pe=0, peer_pointers=table)
    with pytest.raises(ValueError, match="zero element offset"):
        T.copy(buf, tirx.decl_buffer((32,), elem_offset=1), dst_pe=0, peer_pointers=table)
    for kwargs in ({"dst_pe": 0}, {"peer_pointers": table}, {"src_pe": 0, "dst_pe": 1, "peer_pointers": table}):
        with pytest.raises(ValueError, match="peer_pointers and exactly one"):
            T.copy(buf, buf, **kwargs)
