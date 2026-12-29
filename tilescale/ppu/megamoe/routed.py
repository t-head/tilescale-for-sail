from contextlib import ExitStack
import ctypes
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import torch
import torch.distributed as dist

from .contract import validate_inputs
from .config import MegaMoEConfig, Schedule, select_schedule


class _Args(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "x",
            "ids",
            "weights",
            "w1",
            "w2",
            "s1",
            "s2",
            "taken",
            "send",
            "recv",
            "counts",
            "offset",
            "tiles",
            "ordinal",
            "row_token",
            "row_slot",
            "fc1",
            "act",
            "asc",
            "fc2",
            "partial",
            "peers",
            "out",
            "source_slot",
            "decode_state",
        )
    ] + [(name, ctypes.c_int) for name in ("capacity", "tokens", "rank", "peer_dispatch", "direct_fc2", "dma_dispatch")]


@lru_cache(None)
def _library(config, schedule):
    backend = schedule.backend
    row_dma = backend == "dma"
    staged = schedule.uses_process_group or row_dma
    tiny = backend == "tiny"
    source = Path(__file__).with_name("staged.hg" if staged else "tiny.hg" if tiny else "decode.hg")
    macros = {
        "HIDDEN": config.hidden,
        "INTERMEDIATE": config.intermediate,
        "LOCAL": config.local_experts,
        "RANKS": config.ep_size,
        "TOP": config.top_k,
        "CLAMP": float(config.activation_clamp).hex() + "f",
        "LARGE": int(backend in ("swap128", "pair8", "dma_queue")),
        "PAIR8": int(backend == "pair8"),
        "STAGED": int(staged),
    }
    if schedule.tile_rows:
        macros.update(TILE_ROWS=schedule.tile_rows, GRID=schedule.blocks)
    if backend in ("dma_narrow", "dma_queue"):
        macros["DMA_CAPACITY"] = config.capacity
    if row_dma:
        macros["PEER_DMA"] = 1
    flags = [f"-DTS_{key}={val}" for key, val in macros.items()]
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    compiler = sdk / "bin/hgcc"
    headers = sorted(source.parent.glob("*.h")) + [
        source.parent.parent / "include" / name for name in ("api_builtin.h", "ppu_cg_helpers.h", "ppu_mxfp4_helpers.h")
    ]
    from ..jit import fingerprint

    digest = fingerprint(
        compiler,
        ["-x", "hg", "-arch=ppu_15", "-shared", "-Xcompiler=-fPIC", "-std=c++17", "-O3", *flags, f"-L{sdk}/lib", "-lhggc"],
        [source, *headers],
    )[:20]
    cache = Path(os.environ.get("TILELANG_CACHE_DIR", "~/.tilelang/cache")).expanduser() / "megamoe" / digest
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / "routed.so"
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.exists():
            tmp = cache / "routed.tmp.so"
            subprocess.run(
                [
                    str(compiler),
                    "-x",
                    "hg",
                    "-arch=ppu_15",
                    "-shared",
                    "-Xcompiler=-fPIC",
                    "-std=c++17",
                    "-O3",
                    *flags,
                    str(source),
                    "-o",
                    str(tmp),
                    f"-L{sdk}/lib",
                    "-lhggc",
                ],
                check=True,
            )
            tmp.replace(lib)
    mod = ctypes.CDLL(str(lib))
    functions = (mod.ep8_prepare, mod.ep8_compute)
    if not staged:
        functions += (mod.ep8_gather,)
    if row_dma:
        functions += (mod.ep8_route_pipelined,)
    if not tiny and not staged:
        functions += (mod.ep8_dispatch_dma_begin, mod.ep8_dispatch_dma_end, mod.ep8_route_pipelined)
    for fn in functions:
        fn.argtypes = [ctypes.POINTER(_Args), ctypes.c_void_p]
        fn.restype = ctypes.c_int
    mod.ep8_compute.argtypes.append(ctypes.c_int)
    if schedule.uses_process_group:
        return mod
    if not tiny and not row_dma:
        mod.ep8_publish_destination_dma.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        mod.ep8_publish_destination_dma.restype = ctypes.c_int
    mod.ep8_init_peer_return.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    mod.ep8_init_peer_return.restype = ctypes.c_int
    return mod


class RoutedExperts:
    """One fixed-capacity collective workspace per rank group and graph bucket.

    All ranks construct the same capacity before capture and call forward in the
    same order. Each rank may supply 0..capacity tokens. Use one stream per
    workspace. Weights and expert statistics are read from each call's tensors.
    """

    @classmethod
    def from_config(cls, config, schedule, group, device):
        peer = not schedule.uses_process_group
        return cls(
            group,
            config.capacity,
            device,
            config=config,
            profile=schedule.backend,
            decode_pipeline=peer,
            peer_return=peer,
            peer_dispatch=schedule.backend == "tiny",
            direct_fc2=peer,
        )

    def __init__(
        self,
        group,
        capacity,
        device,
        *,
        decode_pipeline=None,
        peer_return=False,
        peer_dispatch=False,
        direct_fc2=False,
        config=None,
        profile="auto",
    ):
        # The original RSInfer entry accepts explicit launch flags. New callers
        # get the matching set from create_megamoe before capture.
        legacy = config is None
        self.config = config = MegaMoEConfig.rsinfer(capacity) if legacy else config
        if capacity > 4096 or profile == "prefill":
            raise ValueError("Select EP8 prefill through create_megamoe")
        if config.mode != "routed" or config.capacity != capacity:
            raise ValueError("Routed expert configuration and bucket disagree")
        group = dist.group.WORLD if group is None else group
        if dist.get_world_size(group) != config.ep_size:
            raise ValueError("Process group size must match ep_size")
        if legacy:
            if profile != "auto":
                raise ValueError("Select profiles through create_megamoe")
            backend = (
                "tiny"
                if capacity == 4 and peer_dispatch and direct_fc2
                else "swap128"
                if capacity == 256 and direct_fc2 and not peer_dispatch
                else "affinity"
            )
            schedule = Schedule(backend)
        else:
            schedule = select_schedule(config, profile)
            backend = schedule.backend
            if schedule.uses_process_group:
                if any((peer_dispatch, peer_return, direct_fc2, decode_pipeline)):
                    raise ValueError("Process-group transport cannot use peer or IPC pipeline flags")
                decode_pipeline = False
            elif not (peer_return and direct_fc2 and decode_pipeline and peer_dispatch == (backend == "tiny")):
                raise ValueError("Schedule and communication flags disagree")
        self.schedule = schedule
        self.backend = backend
        RANKS, _, HIDDEN, INTERMEDIATE, EXPERTS, TOPK = config.kernel_dims
        WORDS = config.packet_words
        peer_limit = (8 if peer_dispatch else 256) if direct_fc2 else 4
        if peer_return and capacity > peer_limit:
            raise ValueError(f"Peer return supports buckets up to {peer_limit} tokens in this mode")
        if peer_dispatch and not peer_return:
            raise ValueError("Peer dispatch requires peer return for packet lifetime")
        self.peer_dispatch = peer_dispatch
        self.dma_dispatch = backend in ("dma", "dma_narrow", "dma_queue") or (capacity in (64, 256) and direct_fc2 and not peer_dispatch)
        self.peer_return = peer_return
        self.peer_stacks = None
        self.decode_pipeline = capacity <= 256 if decode_pipeline is None else decode_pipeline
        if direct_fc2 and not (peer_return and self.decode_pipeline):
            raise ValueError("Direct FC2 requires peer return and the Decode pipeline")
        if direct_fc2 and not peer_dispatch and capacity <= 8 and not self.dma_dispatch:
            raise ValueError("Use peer dispatch for direct FC2 buckets up to eight tokens")
        if self.decode_pipeline and capacity > 256:
            raise ValueError("The decode pipeline supports buckets up to 256 tokens")
        self.device = torch.device("cuda" if device is None else device)
        if self.device.type != "cuda":
            raise ValueError("MegaMoE requires a PPU exposed through torch.cuda")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.capacity, self.group = capacity, group
        self._tiny_library = capacity == 4 and peer_dispatch and direct_fc2
        if not legacy:
            plans = [None] * RANKS
            dist.all_gather_object(plans, (config, schedule), group=group)
            if len(set(plans)) != 1:
                raise ValueError("All ranks must choose the same MegaMoE model, bucket and profile")
        self.lib = _library(config, schedule)
        dma_mode = int(self.dma_dispatch)
        if backend == "dma":
            dma_mode = 3  # local routing in parallel with row packet copies
        elif backend == "dma_queue" or (self.dma_dispatch and capacity == 256):
            dma_mode = 2  # planar packet with concurrent peer route reads
        self.args = _Args(
            capacity=capacity, rank=dist.get_rank(group), peer_dispatch=peer_dispatch, direct_fc2=direct_fc2, dma_dispatch=dma_mode
        )
        self.buffers = {}
        tokens = RANKS * capacity
        rows = config.max_rows
        tiles = rows // 16
        # Narrow scheduling reuses row_slot as PairWork even for tiny buckets.
        work_tokens = RANKS * 64 if backend == "dma_narrow" else tokens
        for name, shape, dtype in (
            ("send", (0,) if backend == "dma" else (capacity, WORDS), torch.int32),
            ("recv", (0,) if self.dma_dispatch else (tokens, WORDS), torch.int32),
            ("counts", (EXPERTS,), torch.int32),
            ("offset", (EXPERTS + 1,), torch.int32),
            ("tiles", (tiles,), torch.int32),
            ("ordinal", (tokens * TOPK,), torch.int32),
            ("row_token", (rows,), torch.int32),
            ("row_slot", (work_tokens * TOPK,), torch.int32),
            ("fc1", (0,) if self.decode_pipeline or schedule.tile_rows else (rows, 2 * INTERMEDIATE), torch.float32),
            ("act", (rows, INTERMEDIATE // 8), torch.int32),
            ("asc", (rows, INTERMEDIATE // 64), torch.uint16),
            ("fc2", (0,) if direct_fc2 else (rows, HIDDEN), torch.bfloat16),
            ("partial", (0,) if backend == "dma" else (tokens, HIDDEN), torch.float32),
        ):
            buf = torch.empty(shape, device=self.device, dtype=dtype)
            self.buffers[name] = buf
            setattr(self.args, name, buf.data_ptr())
        if direct_fc2:
            self.source_slot = torch.empty((rows,), device=self.device, dtype=torch.int32)
            self.args.source_slot = self.source_slot.data_ptr()
            if peer_dispatch and (capacity == 1 or capacity >= 4):
                self.decode_state = torch.zeros(6, device=self.device, dtype=torch.int32)
                self.args.decode_state = self.decode_state.data_ptr()
        if peer_return:
            self._init_peer_return(tokens)
        else:
            self.reduced = torch.empty((capacity, HIDDEN), device=self.device, dtype=torch.float32)

    def _init_peer_return(self, tokens):
        from ..ipc import IpcRuntime

        sdk = os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")
        RANKS, _, HIDDEN, _, _, TOPK = self.config.kernel_dims
        WORDS = self.config.packet_words
        # The planar packet omits routing weights. Round to a DMA page.
        payload = self.capacity * (HIDDEN // 8 + HIDDEN // 128 + TOPK // 2) * 4
        packet_bytes = (payload + 4095) // 4096 * 4096
        runtime = IpcRuntime(sdk)
        rank = self.args.rank
        packet_offset = 2 * RANKS * (HIDDEN // 128) * 8 + tokens * HIDDEN * 4
        banks = 2 if self.args.direct_fc2 and (self.capacity == 1 or self.capacity >= 4) else 1
        epoch_bytes = 128 if self.args.dma_dispatch == 2 else (16 if self.peer_dispatch or self.args.direct_fc2 else 0)
        send_bytes = banks * self.capacity * WORDS * 4 if self.peer_dispatch else 0
        dma_bytes = packet_bytes if self.args.dma_dispatch == 2 else self.capacity * WORDS * 4
        recv_bytes = RANKS * dma_bytes if self.dma_dispatch else 0
        size = packet_offset + epoch_bytes + send_bytes + recv_bytes

        def checked(operation):
            error = None
            try:
                result = operation()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            errors = [None] * RANKS
            dist.all_gather_object(errors, error, group=self.group)
            if any(errors):
                raise RuntimeError(f"EP8 peer setup failed: {errors}")
            return result

        with ExitStack() as owner, ExitStack() as imports:

            def allocate():
                local, handle = owner.enter_context(runtime.allocate(self.device, size))
                stream = torch.cuda.current_stream(self.device).cuda_stream
                init_argument = bool(epoch_bytes) if self._tiny_library else epoch_bytes
                if self.lib.ep8_init_peer_return(local, self.capacity, init_argument, stream):
                    raise RuntimeError("Failed to initialize the peer return window")
                torch.cuda.synchronize(self.device)
                return local, handle

            local, handle = checked(allocate)
            handles = [None] * RANKS
            dist.all_gather_object(handles, handle, group=self.group)

            def map_peers():
                addresses = [
                    local if peer == rank else imports.enter_context(runtime.open(self.device, descriptor))
                    for peer, descriptor in enumerate(handles)
                ]
                if self.dma_dispatch:
                    self.dma_runtime = runtime
                    self.dma_bytes = dma_bytes
                    # Each issue round sends to a different peer on every rank.
                    self.dma_destinations = [
                        addresses[(rank + shift) % RANKS] + packet_offset + epoch_bytes + rank * self.dma_bytes for shift in range(1, RANKS)
                    ]
                    if self.args.dma_dispatch == 2:
                        self.dma_publish_epoch = local
                        self.dma_publish_flags = [
                            addresses[(rank + shift) % RANKS] + packet_offset + (2 + rank) * 8 for shift in range(1, RANKS)
                        ]
                    self.dma_streams = [torch.cuda.Stream(device=self.device) for _ in self.dma_destinations]
                    self.dma_input_ready = torch.cuda.Event()
                    self.dma_ends = [torch.cuda.Event() for _ in self.dma_destinations]
                return torch.tensor(addresses, device=self.device, dtype=torch.uint64)

            self.peer_addresses = checked(map_peers)
            self.args.peers = self.peer_addresses.data_ptr()
            if self.peer_dispatch:
                self.args.send = local + packet_offset + 16
            if self.dma_dispatch:
                self.args.recv = local + packet_offset + epoch_bytes
                self.args.send = self.args.recv + rank * self.dma_bytes
            self.peer_stacks = (imports.pop_all(), owner.pop_all())

    def close(self):
        """Collectively close the peer workspace after destroying its graphs."""
        if self.peer_stacks is not None:
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            imports, owner = self.peer_stacks
            imports.close()
            dist.barrier(group=self.group)
            owner.close()
            self.peer_stacks = None

    def forward(self, x, ids, weights, l1, l2, taken, out):
        if self.peer_return and self.peer_stacks is None:
            raise RuntimeError("The peer workspace is closed")
        t = validate_inputs(self.config, self.device, x, ids, weights, l1, l2, taken, out, aligned=bool(self.schedule.tile_rows))
        args = self.args
        args.x, args.ids, args.weights, args.out = x.data_ptr(), ids.data_ptr(), weights.data_ptr(), out.data_ptr()
        args.w1, args.s1 = l1[0].data_ptr(), l1[1].data_ptr()
        args.w2, args.s2 = l2[0].data_ptr(), l2[1].data_ptr()
        args.taken, args.tokens = None if taken is None else taken.data_ptr(), t
        compute_stream = torch.cuda.current_stream(self.device)
        stream = compute_stream.cuda_stream
        if self.lib.ep8_prepare(ctypes.byref(args), stream):
            raise RuntimeError("Failed to launch the MegaMoE input encoder")
        if self.dma_dispatch:
            self.dma_input_ready.record(compute_stream)
            if args.dma_dispatch in (2, 3) and self.lib.ep8_route_pipelined(ctypes.byref(args), stream):
                raise RuntimeError("Failed to launch the MegaMoE pipelined histogram")
            for address, copy_stream, end in zip(self.dma_destinations, self.dma_streams, self.dma_ends, strict=True):
                copy_stream.wait_event(self.dma_input_ready)
                self.dma_runtime.copy_to_peer(address, args.send, self.dma_bytes, copy_stream)
                # With planar packets FC1 publishes after all seven waits.
                end.record(copy_stream)
            for end in self.dma_ends:
                compute_stream.wait_event(end)
            if args.dma_dispatch == 1 and self.lib.ep8_dispatch_dma_end(ctypes.byref(args), stream):
                raise RuntimeError("Failed to complete the MegaMoE DMA rendezvous")
        else:
            b = self.buffers
            if self.peer_dispatch:
                if self.lib.ep8_gather(ctypes.byref(args), stream):
                    raise RuntimeError("Failed to launch peer dispatch")
            else:
                dist.all_gather_into_tensor(b["recv"], b["send"], group=self.group)
        if self.lib.ep8_compute(ctypes.byref(args), stream, self.decode_pipeline):
            raise RuntimeError("Failed to launch MegaMoE expert kernels")
        if not self.peer_return:
            dist.reduce_scatter_tensor(self.reduced, b["partial"], group=self.group)
            out.copy_(self.reduced[:t])
        return out

    __call__ = forward
