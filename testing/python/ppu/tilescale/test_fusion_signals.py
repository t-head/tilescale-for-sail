"""Compile and execute device waits with a finite debug budget."""

import pytest
import torch
import tilelang
import tilelang.testing
from tilescale.ppu import language as T


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_signal_generation(dtype):
    @T.prim_func
    def signal(flags: T.Tensor((1,), dtype), data: T.Tensor((32,), T.int32), out: T.Tensor((32,), T.int32)):
        with T.Kernel(1, threads=32):
            lane = T.get_thread_binding()
            if lane == 0:
                T.notify(flags[0], T.cast(1, dtype))
                T.signal_add(flags[0], T.cast(1, dtype))
            T.sync_threads()
            token = T.wait(flags[0], T.cast(2, dtype), rank=0, slot=0, max_spins=10000)
            out[lane] = data[T.consume_token(lane, token)]

    kernel = tilelang.compile(signal, target="ppu", execution_backend="tvm_ffi")
    source = kernel.get_kernel_source()
    assert "tl_wait_timeout" in source and "tl_consume_token" in source
    flags = torch.zeros(1, device="cuda", dtype=getattr(torch, dtype))
    data = torch.arange(32, device="cuda", dtype=torch.int32)
    out = torch.empty_like(data)
    kernel(flags, data, out)
    torch.testing.assert_close(out, data)
    assert flags.item() == 2
