"""Run a rank-indexed peer read and residual across two PPU processes."""

import argparse
import multiprocessing
from multiprocessing.connection import wait
import time

import torch
import tilelang

from tilescale.ppu import language as T
from tilescale.ppu.ipc import IpcRuntime


def make_residual(size):
    tile = 128

    @T.prim_func
    def residual(
        pointers: T.Tensor((2,), T.ptr),
        local: T.Tensor((size,), T.float32),
        result: T.Tensor((size,), T.float32),
        src_rank: T.int32,
    ):
        with T.Kernel(T.ceildiv(size, tile), threads=tile) as block:
            peer = T.alloc_shared((tile,), T.float32)
            T.copy(local[block * tile], peer, src_pe=src_rank, peer_pointers=pointers)
            for lane in T.Parallel(tile):
                i = block * tile + lane
                if i < size:
                    result[i] = local[i] + 2.0 * peer[lane]

    return residual


def _produce(device, size, rounds, connection):
    runtime = IpcRuntime()
    with connection, torch.cuda.device(device):
        samples = torch.arange(size, device=f"cuda:{device}", dtype=torch.float32).remainder_(17)
        nbytes = samples.numel() * samples.element_size()
        with runtime.allocate(device, nbytes) as (address, handle):
            connection.send(handle)
            for step in range(rounds):
                payload = samples + step
                runtime.copy_from_tensor(address, payload, device=device, capacity=nbytes)
                torch.cuda.current_stream().synchronize()
                connection.send(step)
                if connection.recv() != step:
                    raise RuntimeError("The reader acknowledged the wrong producer epoch")
            if connection.recv() != "closed":
                raise RuntimeError("The reader did not close the IPC mapping")


def _consume(device, size, rounds, connection):
    runtime = IpcRuntime()
    with connection, torch.cuda.device(device):
        kernel = tilelang.compile(make_residual(size), target="ppu", execution_backend="tvm_ffi")
        local = torch.arange(size, device=f"cuda:{device}", dtype=torch.float32).remainder_(7)
        expected_peer = torch.arange(size, dtype=torch.float32).remainder_(17)
        result = torch.empty_like(local)
        host_local = local.cpu()
        compute = torch.cuda.Stream()
        handle = connection.recv()
        with runtime.open(device, handle) as address:
            pointers = torch.tensor([address, local.data_ptr()], device=local.device, dtype=torch.int64)
            for step in range(rounds):
                if connection.recv() != step:
                    raise RuntimeError("The producer published the wrong epoch")
                compute.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(compute):
                    kernel(pointers, local, result, 0)
                compute.synchronize()
                torch.testing.assert_close(result.cpu(), host_local + 2 * (expected_peer + step), rtol=0, atol=0)
                connection.send(step)
            with torch.cuda.stream(compute):
                kernel(pointers, local, result, 1)
            compute.synchronize()
            torch.testing.assert_close(result.cpu(), 3 * host_local, rtol=0, atol=0)
        connection.send("closed")


def run(owner, reader, size, rounds, timeout):
    count = torch.cuda.device_count()
    if owner == reader or not (0 <= owner < count and 0 <= reader < count):
        raise ValueError(f"Choose two distinct PPU device indices from the {count} visible devices")
    if min(size, rounds, timeout) <= 0:
        raise ValueError("size, rounds and timeout must be positive")
    if not torch.cuda.can_device_access_peer(reader, owner):
        raise RuntimeError(f"PPU {reader} cannot read memory on PPU {owner}")

    spawn = multiprocessing.get_context("spawn")
    owner_end, reader_end = spawn.Pipe()
    workers = [
        spawn.Process(target=_produce, args=(owner, size, rounds, owner_end), name="PPU owner"),
        spawn.Process(target=_consume, args=(reader, size, rounds, reader_end), name="PPU reader"),
    ]
    try:
        for worker in workers:
            worker.start()
        owner_end.close()
        reader_end.close()
        pending = {worker.sentinel: worker for worker in workers}
        deadline = time.monotonic() + timeout
        while pending:
            ready = wait(pending, max(0, deadline - time.monotonic()))
            if not ready:
                raise TimeoutError("Timed out waiting for the PPU IPC workers")
            for sentinel in ready:
                worker = pending.pop(sentinel)
                worker.join()
                if worker.exitcode:
                    raise RuntimeError(f"{worker.name} failed with exit code {worker.exitcode}")
    finally:
        owner_end.close()
        reader_end.close()
        for worker in reversed(workers):
            if worker.pid is not None:
                if worker.is_alive():
                    worker.terminate()
                worker.join()
    print(f"Verified {size} elements for {rounds} epochs across PPU processes {owner} and {reader}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", type=int, default=0)
    parser.add_argument("--reader", type=int, default=1)
    parser.add_argument("--size", type=int, default=65539)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    run(args.owner, args.reader, args.size, args.rounds, args.timeout)


if __name__ == "__main__":
    main()
