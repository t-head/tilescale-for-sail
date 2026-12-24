"""Read from a peer PPU and compute a residual in the same TileScale kernel."""

import argparse

import torch

import tilelang
import tilelang.ppu.language as T
from tilescale.ppu.ipc import load_hggc_runtime, peer_access


def make_peer_read_residual(size):
    threads = 128

    @T.prim_func
    def peer_read_residual(
        peer_pointer: T.Tensor((1,), T.ptr),
        local: T.Tensor((size,), T.float32),
        output: T.Tensor((size,), T.float32),
    ):
        with T.Kernel(T.ceildiv(size, threads), threads=threads) as block:
            peer = T.make_tensor(peer_pointer[0], (size,), T.float32)
            i = block * threads + T.get_thread_binding()
            if i < size:
                output[i] = local[i] + 2.0 * peer[i]

    return peer_read_residual


def run(size, owner, reader):
    device_count = torch.cuda.device_count()
    if owner == reader or not (0 <= owner < device_count and 0 <= reader < device_count):
        raise ValueError(f"Choose two distinct PPU device indices from the {device_count} visible devices")
    if not torch.cuda.can_device_access_peer(reader, owner):
        raise RuntimeError(f"PPU {reader} cannot read memory on PPU {owner} through HGGC peer access")

    capability = torch.cuda.get_device_capability(reader)
    arch = {(1, 0): "ppu_10", (1, 5): "ppu_15", (8, 0): "ppu_10", (8, 9): "ppu_15"}.get(capability)
    if arch is None:
        raise RuntimeError(f"Unsupported compute capability on PPU {reader}: {capability}")

    runtime = load_hggc_runtime()
    generator = torch.Generator().manual_seed(0)
    peer_input = torch.randn(size, generator=generator)
    local_input = torch.randn(size, generator=generator)
    owner_device = torch.device("cuda", owner)
    reader_device = torch.device("cuda", reader)

    with torch.cuda.device(reader):
        kernel = tilelang.compile(
            make_peer_read_residual(size),
            target={"kind": "ppu", "arch": arch},
            execution_backend="tvm_ffi",
        )
        with peer_access(runtime, reader, owner):
            remote = peer_input.to(owner_device)
            local = local_input.to(reader_device)
            output = torch.empty_like(local)
            # The reader's pointer table is local. Its value addresses the owner's allocation.
            pointer = torch.tensor([remote.data_ptr()], dtype=torch.int64, device=reader_device)
            torch.cuda.synchronize(owner)
            kernel(pointer, local, output)

    torch.testing.assert_close(output.cpu(), local_input + 2.0 * peer_input)
    print(f"Verified {size} elements on PPU {reader} with direct reads from PPU {owner}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65539)
    parser.add_argument("--owner", type=int, default=0, help="PPU that stores the remote operand")
    parser.add_argument("--reader", type=int, default=1, help="PPU that runs the fused kernel")
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("--size must be positive")
    run(args.size, args.owner, args.reader)


if __name__ == "__main__":
    main()
