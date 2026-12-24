"""TP8 M890P test. Run from the TileScale checkout. See tp8_packets.md for build instructions."""

import contextlib
import ctypes as C
import os
from pathlib import Path
import torch
import torch.distributed as dist
import tilelang
import tvm_ffi
from tilescale.ppu.kernels.tp._acblas import AcBlasProjection, _load_acblas
from tilescale.ppu.kernels.tp.allreduce_rmsnorm import _compile_norm, AllReduceResidualRMSNorm
from tilescale.ppu.profiler.distributed_timing import measure, capture
from tilescale.ppu.ep64.ep64_mnnvl_shmem import Mnnvl64SymmetricWindow
from tilescale.ppu.runtime.transport.sailshmem import _SymmetricTensor


def rand(*shape):
    return torch.randn(*shape, device=device, dtype=torch.bfloat16)


def say(*args):
    if rank == 0:
        print(*args, flush=True)


def pc(name, a, b, count):
    fn = getattr(api, "pccl" + name)
    params = (C.c_void_p(a.data_ptr()), C.c_void_p(b.data_ptr()), C.c_size_t(count), 9)
    params += (() if name == "AllGather" else (0,)) + (C.c_void_p(comm), C.c_void_p(stream.cuda_stream))

    def call():
        if fn(*params):
            raise RuntimeError(name)

    return call


class Session:
    world = 8

    def __init__(self):
        self.rank, self.device, self.flag = rank, device, rand(1).zero_()

    def barrier(self):
        dist.all_reduce(self.flag)

    @contextlib.contextmanager
    def allocate_tensor(self, shape, dtype):
        shape = torch.Size(shape)
        w = Mnnvl64SymmetricWindow(device, shape.numel() * dtype.itemsize, ep_rank=rank, ep_world=8)
        try:
            storage = _SymmetricTensor(shape, w.local_address, "<i2" if dtype == torch.bfloat16 else "<i8")
            local = torch.as_tensor(storage, device=device).view(dtype)
            assert local.data_ptr() == w.local_address
            yield local, w.peers
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            w.close()


def chain(*fs):
    def call():
        for f in fs:
            f()

    return call


def normfn(src, residual, gamma, updated, out, threads):
    fn = _compile_norm(len(src), 1e-6, threads, packets=False)
    scratch = torch.zeros(1, dtype=torch.uint64, device=device)
    args = tuple(tvm_ffi.from_dlpack(t) for t in (src, residual, gamma, updated, out, scratch))
    dev = tilelang.tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), rank)

    def call():
        with tvm_ffi.use_raw_stream(dev, stream.cuda_stream):
            fn(*args)

    return call


def bench(name, paths, x, observe=None):
    for f in paths.values():
        f()
        stream.synchronize()
    graphs = {k: capture(f, stream) for k, f in paths.items()}
    if observe:
        for factor in (1.0, -0.375, 0.75):
            x.copy_(rand(*x.shape) * factor)
            stream.synchronize()
            dist.barrier()
            ref = None
            for key, fn in graphs.items():
                fn()
                stream.synchronize()
                cur = observe(key).float().clone()
                if ref is None:
                    ref = cur
                else:
                    err = (cur - ref).norm() / ref.norm()
                    dist.all_reduce(err, op=dist.ReduceOp.MAX)
                    if not err.item() < 0.02:
                        raise AssertionError((key, err.item()))
                    say("ERR", name, key, err.item())
    for j in range(5 if observe else 3):
        data = measure(graphs, 15, 400 if observe else 200, device)
        say("RES", name, j, *[f"{k}={v['p50_us']}/{v['p95_us']}" for k, v in data.items()])
        graphs = dict(reversed(list(graphs.items())))
    if observe:
        # Check fresh data again after the long run, with all generation slots reused.
        x.copy_(rand(*x.shape))
        stream.synchronize()
        dist.barrier()
        control = "P" if "P" in graphs else "P256"
        graphs[control]()
        ref = observe(control).float().clone()
        graphs["T"]()
        cur = observe("T").float()
        err = (cur - ref).norm() / ref.norm()
        dist.all_reduce(err, op=dist.ReduceOp.MAX)
        if not err.item() < 0.02:
            raise AssertionError((name, "post-replay", err.item()))
        say("ERR", name, "post", err.item())


def run(op, m, mode):
    ag, rs = op == "AG", op == "RS"
    k, n = (4096, 1536) if ag else (1536, 4096)
    rows = 8 * m if ag else m
    weight = rand(n, k) / k**0.5
    ac = AcBlasProjection(weight, stream)
    with contextlib.ExitStack() as stack:
        a = rand(m, k if ag else n)
        b = rand(rows, k) if ag else rand(m // 8 if rs else m, n)
        x = a if ag else rand(m, k)
        y = rand(rows, n) if ag else b
        _scratch = rand(*y.shape)  # Preserve the profiling fixture RNG sequence.
        inp, dst = (b, y) if ag else (x, a)

        def mm():
            ac(inp[None], dst[None], 0)

        co = pc("AllGather" if ag else "ReduceScatter" if rs else "AllReduce", a, b, a.numel() if ag else b.numel())
        base = chain(co, mm) if ag else chain(mm, co)
        size = (a.numel() if ag else b.numel()) // 2
        sharded = op == "AR" and m in (8, 16)
        code = 3 if sharded else 0 if ag else 2 if rs else 1
        threads = 256 if sharded and m == 16 else 128
        if sharded:
            size //= 8
        words = (32 if sharded else 16) * size
        buf, peers = stack.enter_context(session.allocate_tensor((words,), torch.int64))
        buf.zero_()
        addr = (C.c_void_p * 8)(*peers.tolist())
        cursor = torch.zeros(1, dtype=torch.int64, device=device)
        stream.synchronize()
        dist.barrier()

        def packet():
            if lib.pkt(
                stream.cuda_stream, a.data_ptr(), b.data_ptr(), addr, rank, size, code, threads, cursor.data_ptr()
            ):
                raise RuntimeError("packet")

        paths = {"P": base}
        if op == "AR":
            paths["I"] = chain(mm, pc("AllReduce", a, a, a.numel()))
        paths["T"] = chain(packet, mm) if ag else chain(mm, packet)
        if mode == "formal":
            bench(op + str(m), paths, x, lambda key: a if key == "I" else y)
        else:
            mm()
            co()
            stream.synchronize()
        parts = {"mm": mm, "pccl": co, "pkt": packet}
        if op == "AR":
            residual, gamma, updated, out = rand(m, n), rand(n), rand(m, n), rand(m, n)
            plan = stack.enter_context(AllReduceResidualRMSNorm(session, m, gamma))
            fused = plan.bind(a, residual, updated, out)
            if mode == "profile":
                parts.update(norm=normfn(b, residual, gamma, updated, out, 512), fused=fused)
            else:
                threads = [64, 128, 256, 512, 1024] if mode == "extra" else [256, 512, 1024]
                norms = {
                    key + str(t): chain(paths[key], normfn(a if key == "I" else b, residual, gamma, updated, out, t))
                    for key in ["P", "I"]
                    for t in threads
                }
                norms["T"] = chain(mm, fused)
                bench("RN" + str(m), norms, x, lambda key: torch.cat([updated, out]))
        if mode == "profile":
            bench(op + str(m), parts, x)


cases = {
    "formal": [
        ("AG", 1),
        ("AG", 8),
        ("AG", 2),
        ("AG", 4),
        ("AG", 16),
        ("AR", 1),
        ("AR", 4),
        ("AR", 16),
        ("AR", 8),
        ("RS", 8),
        ("RS", 16),
        ("RS", 32),
        ("RS", 64),
        ("AR", 2),
    ],
    "profile": [("AG", 1), ("AG", 2), ("AG", 8), ("AR", 4), ("AR", 8), ("AR", 16), ("RS", 8), ("RS", 16), ("RS", 32), ("RS", 64)],
    "extra": [("AR", 4), ("AR", 8), ("AR", 16)],
}


def large_rs(m):
    from tilescale.ppu.kernels.tp import gemm_reduce_scatter as rs

    rows = m // 8
    w = rand(4096, 1536) / 1536**0.5
    x, a, b, y = rand(m, 1536), rand(m, 4096), rand(rows, 4096), rand(rows, 4096)
    ac = AcBlasProjection(w, stream)
    baseline = chain(lambda: ac(x[None], a[None], 0), pc("ReduceScatter", a, b, b.numel()))
    # Store width, column tiles per peer rotation, reduction threads and BF16 vector length.
    store, stripe, threads, vector = {
        512: (8, 4, 256, 16),
        1024: (8, 8, 256, 16),
        2048: (16, 0, 256, 16),
        4096: (4, 0, 512, 8),
    }[m]
    with rs.GemmReduceScatter(session, rows, w, store_bytes=store) as plan, session.allocate_tensor((8,), torch.int64) as (flags, peers):
        flags.zero_()
        addr = (C.c_void_p * 8)(*peers.tolist())
        project = rs._entry(
            rs._compile_projection(rows, 4096, 1536, plan.bm, 128, plan.bk, scatter=True, store_bytes=store, peer_stripe=stripe)
        )
        reduce_tiles = rs._entry(rs._compile_reduction(rows, 4096, plan.bm, 128, wait=False, threads=threads, vector=vector))
        stream.synchronize()
        dist.barrier()

        def candidate():
            with tvm_ffi.use_raw_stream(plan._work_device, stream.cuda_stream):
                project(x, plan._weight, plan._peers, rank, plan._epochs)
                if lib.publish8(stream.cuda_stream, addr, rank, plan._epochs.data_ptr()):
                    raise RuntimeError("publish8")
                reduce_tiles(plan._mailbox, y, plan._epochs, plan._counts)

        bench("RS" + str(m), {"P": baseline, "T": candidate}, x, lambda key: b if key == "P" else y)


def main():
    global rank, device, stream, comm, api, lib, session
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == int(os.environ["LOCAL_WORLD_SIZE"]) == 8
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    group = dist.new_group(backend="nccl")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    torch.manual_seed(238 + rank)

    session = Session()
    dist.all_reduce(rand(8), group=group)
    stream.synchronize()
    comm = group._get_backend(device)._comm_ptr()
    assert comm
    sdk = os.environ.pop("PPU_SDK", None)
    _load_acblas()
    os.environ["PPU_SDK"] = sdk or "/usr/local/PPU_SDK"
    api = C.CDLL("libpccl.so")
    lib = C.CDLL(os.environ["TILESCALE_PACKET_LIB"])
    lib.pkt.argtypes = [C.c_void_p] * 4 + [C.c_int] * 4 + [C.c_void_p]
    say(
        "LIB", sorted({l.split()[-1] for l in Path("/proc/self/maps").read_text().splitlines() if "libpccl.so" in l or "libacblas.so" in l})
    )

    mode = os.environ.get("MODE", "formal")
    if mode == "large":
        lib.publish8.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
        for m in (512, 1024, 2048, 4096):
            large_rs(m)
    else:
        for op, m in cases[mode]:
            run(op, m, mode)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
