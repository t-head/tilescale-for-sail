"""Check lane packing and mailbox addressing with one PPU and eight addressable buffers."""

import pytest
import torch
import tilelang.testing

from tilescale.ppu.gemm_reduce_scatter import _compile_projection


@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("store_bytes", [8, 16])
@pytest.mark.parametrize(("rows", "bm", "bk"), [(64, 64, 32), (128, 128, 64), (512, 256, 64)])
def test_tp8_packed_projection(rows, bm, bk, store_bytes):
    world, rank, width, bn, hidden = 8, 3, 256, 128, 128
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(317)
    x = torch.randint(-3, 4, (world * rows, hidden), device=device, generator=generator).bfloat16()
    w = torch.randint(-3, 4, (hidden, width), device=device, generator=generator).bfloat16()
    # Integer-valued operands give an exact FP32 reference for every accumulator.
    partials = (x.float() @ w.float()).bfloat16().reshape(world, rows // bm, bm, width // bn, bn)
    tiles = rows // bm * (width // bn)
    partials = partials.transpose(2, 3).reshape(world, tiles, bm, bn)
    mailbox = torch.empty((world, 2, tiles, world, bm, bn), dtype=x.dtype, device=device)
    peers = torch.tensor([buf.data_ptr() for buf in mailbox], dtype=torch.int64, device=device)
    epochs = torch.zeros(2, dtype=torch.int64, device=device)
    for scatter in (True, False):
        project = _compile_projection(rows, width, hidden, bm, bn, bk, scatter=scatter, store_bytes=store_bytes)
        mailbox.fill_(float("nan"))
        expected = torch.full_like(mailbox, float("nan"))
        if scatter:
            expected[:, 1, :, rank] = partials
        else:
            expected[rank, 0] = partials.transpose(0, 1)
        project(x, w, peers, rank, epochs)
        torch.testing.assert_close(mailbox, expected, atol=0, rtol=0, equal_nan=True)
