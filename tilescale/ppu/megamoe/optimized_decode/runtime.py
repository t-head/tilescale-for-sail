"""Standalone decode runtime for the optimized MegaMoE routed-expert path.

One runtime serves all 16 supported configurations: ep in {4, 8} and
capacity in {1, 2, 4, 8, 16, 32, 64, 128}, with H=4096, I=1024, TOP=10 and
E=512//ep local experts per rank.

Every rank in the group must build the same capacity, call forward in the same
order, and close the runtime collectively, either with close() or by leaving a
``with`` block.
"""

from contextlib import ExitStack
import ctypes
import os

import torch
import torch.distributed as dist

from ...runtime.transport.ipc import IpcRuntime
from ..api import pack_experts
from ..config import MegaMoEConfig
from .build import BUCKETS, load_library
from .weights import prepare_weights

HIDDEN = 4096
INTERMEDIATE = 1024
TOP = 10
TOTAL_EXPERTS = 512
PACKET_WORDS = 564
EPOCH_BYTES = 16
SUPPORTED_EP = (4, 8)
SUPPORTED_CAPACITY = BUCKETS
MIN_INDEX_WORDS = 512

# Fixed launch flags shared by every configuration.
PEER_DISPATCH = 0
DIRECT_FC2 = 1
DMA_DISPATCH = 5
DECODE_PIPELINE = 1

_POINTER_FIELDS = (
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
_INT_FIELDS = ("capacity", "tokens", "rank", "peer_dispatch", "direct_fc2", "dma_dispatch")


def _fields(inline_peers):
    fields = [(name, ctypes.c_void_p) for name in _POINTER_FIELDS]
    fields += [(name, ctypes.c_int) for name in _INT_FIELDS]
    fields += [("base1", ctypes.c_uint32), ("base2", ctypes.c_uint32)]
    if inline_peers:
        fields.append(("inline_peers", ctypes.c_uint64 * 8))
    return fields


class _Args(ctypes.Structure):
    """Kernel argument block without the inline_peers peer table."""

    _fields_ = _fields(False)


class _ArgsWithInlinePeers(ctypes.Structure):
    """Kernel argument block with the inline_peers peer table (EP8, capacity 8 only)."""

    _fields_ = _fields(True)


def _uses_inline_peers(ep, capacity):
    return ep == 8 and capacity == 8


def _row_height(ep, capacity):
    if capacity <= 8:
        return 8
    if capacity <= 32:
        return 12
    if capacity == 64:
        return 14 if ep == 4 else 24
    return 32


def _packet_factor(ep, capacity):
    if capacity in (1, 2) or (ep == 8 and capacity == 4):
        return 40
    if (ep, capacity) in ((4, 4), (8, 8)):
        return 30
    return 2 * max(2 * ep, 10)


def _bind_library(lib, args_type):
    pointer = ctypes.POINTER(args_type)
    lib.ep8_init_peer_return.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.ep8_init_peer_return.restype = ctypes.c_int
    lib.ep8_prepare.argtypes = [pointer, ctypes.c_void_p]
    lib.ep8_prepare.restype = ctypes.c_int
    lib.ep8_compute.argtypes = [pointer, ctypes.c_void_p, ctypes.c_int]
    lib.ep8_compute.restype = ctypes.c_int
    return lib


class Decode:
    """Fixed-capacity decode workspace for one rank group and one graph bucket.

    ``weights`` holds raw CPU checkpoints (gate rows followed by up rows) ``[(w1, s1), (w2, s2)]``. The
    device copies are prepared and bound once, at construction. Each rank may
    pass between 0 and ``capacity`` tokens per call. Use one stream per
    instance.
    """

    def __init__(self, weights, capacity, *, group=None, device=None):
        self._stacks = None
        self.group = dist.group.WORLD if group is None else group
        self.ep = dist.get_world_size(self.group)
        if self.ep not in SUPPORTED_EP:
            raise ValueError(f"Process group size must be one of {SUPPORTED_EP}, got {self.ep}")
        self.rank = dist.get_rank(self.group)
        self.experts = TOTAL_EXPERTS // self.ep

        weights = self._checked(lambda: self._validate(weights, capacity, device))
        plans = [None] * self.ep
        dist.all_gather_object(plans, self.capacity, group=self.group)
        if len(set(plans)) != 1:
            raise ValueError(f"All ranks must use the same capacity, got {plans}")

        self.inline_peers = _uses_inline_peers(self.ep, self.capacity)
        self._args_type = _ArgsWithInlinePeers if self.inline_peers else _Args
        self.lib = self._checked(lambda: _bind_library(load_library(self.ep, self.capacity), self._args_type))
        self.args = self._args_type(
            capacity=self.capacity,
            rank=self.rank,
            peer_dispatch=PEER_DISPATCH,
            direct_fc2=DIRECT_FC2,
            dma_dispatch=DMA_DISPATCH,
            base1=self._base1,
            base2=self._base2,
        )

        self.pairs = prepare_weights(weights, self.ep, self.capacity, self.rank, self.device, self.group)
        self._checked(self._bind_weights)
        self._checked(self._allocate_buffers)
        self._init_peer_return()

    def _checked(self, operation):
        """Run a local step on every rank and raise everywhere if any rank fails."""
        error = None
        result = None
        try:
            result = operation()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = [None] * self.ep
        dist.all_gather_object(errors, error, group=self.group)
        if any(errors):
            raise RuntimeError(f"Decode setup failed on at least one rank: {errors}")
        return result

    def _validate(self, weights, capacity, device):
        if type(capacity) is not int or capacity not in SUPPORTED_CAPACITY:
            raise ValueError(f"Capacity must be one of {SUPPORTED_CAPACITY}, got {capacity!r}")
        self.capacity = int(capacity)
        device = torch.device("cuda" if device is None else device)
        if device.type != "cuda":
            raise ValueError("MegaMoE requires a PPU exposed through torch.cuda")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.index != torch.cuda.current_device():
            raise ValueError("Set the rank's current device before constructing Decode")
        self.device = device
        if len(weights) != 2 or any(len(pair) != 2 for pair in weights):
            raise ValueError("Weights must be [(w1, s1), (w2, s2)]")
        if any(w.device.type != "cpu" or s.device.type != "cpu" for w, s in weights):
            raise ValueError("Pass both projections as CPU checkpoint tensors")
        config = MegaMoEConfig(self.ep, HIDDEN, INTERMEDIATE, TOTAL_EXPERTS, TOP, capacity)
        raw = pack_experts(config, *weights)
        for _, scale in weights:
            if int(scale.max()) - int(scale.min()) > 3:
                raise ValueError("Scale span exceeds two-bit offsets. Select the standard routed plan for this layer.")
        self._base1 = int(weights[0][1].min()) * 0x01010101
        self._base2 = int(weights[1][1].min()) * 0x01010101
        return [(w, s.transpose(1, 2)) for w, s in raw]

    def _bind_weights(self):
        if len(self.pairs) != 2 or any(len(pair) != 2 for pair in self.pairs):
            raise ValueError("prepare_weights must return ((w1, s1), (w2, s2))")
        args, experts = self.args, self.experts
        for name, pair, n, k in (("1", self.pairs[0], 2 * INTERMEDIATE, HIDDEN), ("2", self.pairs[1], HIDDEN, INTERMEDIATE)):
            w, s = pair
            if (
                w.shape != (experts, n, k // 2)
                or w.dtype != torch.uint8
                or not w.is_contiguous()
                or s.shape != (experts, n, k // 64)
                or s.stride() != (n * k // 64, 1, n)
                or s.dtype != torch.uint16
                or w.device != self.device
                or s.device != self.device
            ):
                raise ValueError(f"Invalid RSInfer MXFP4 weight/scale layout for FC{name}")
            if w.data_ptr() % 128 or s.data_ptr() % 16:
                raise ValueError(f"Invalid hardware alignment for FC{name}")
            setattr(args, "w" + name, w.data_ptr())
            setattr(args, "s" + name, s.data_ptr())

    def _allocate_buffers(self):
        tokens = self.ep * self.capacity
        slots = tokens * TOP
        first = min(self.experts, slots)
        height = _row_height(self.ep, self.capacity)
        pitch = 16 if height <= 16 else 32
        tiles = first + (slots - first) // height
        rows = tiles * pitch
        index_words = max(slots, MIN_INDEX_WORDS)
        self.buffers = {}
        for name, shape, dtype, zero in (
            ("counts", (self.experts,), torch.int32, False),
            ("offset", (self.experts + 1,), torch.int32, False),
            ("tiles", (tiles,), torch.int32, False),
            ("ordinal", (index_words,), torch.int32, True),
            ("row_token", (rows,), torch.int32, False),
            ("row_slot", (index_words,), torch.int32, True),
            ("act", (rows, INTERMEDIATE // 8), torch.int32, False),
            ("asc", (rows, INTERMEDIATE // 64), torch.uint16, False),
            ("source_slot", (rows,), torch.int64, False),
        ):
            make = torch.zeros if zero else torch.empty
            buf = make(shape, device=self.device, dtype=dtype)
            self.buffers[name] = buf
            setattr(self.args, name, buf.data_ptr())
        # A valid, aligned address for empty batches, so the kernels never see null
        # input or output pointers.
        self._scratch = torch.zeros(HIDDEN, device=self.device, dtype=torch.float32)

    def _init_peer_return(self):
        ep, rank, capacity, args = self.ep, self.rank, self.capacity, self.args
        factor = _packet_factor(ep, capacity)
        packet_offset = 2 * ep * (HIDDEN // 128) * 8 + capacity * HIDDEN * factor
        dma_bytes = capacity * PACKET_WORDS * 4
        recv_bytes = ep * dma_bytes * (2 if factor in (30, 40) else 1)
        size = packet_offset + EPOCH_BYTES + recv_bytes
        self.workspace_bytes = size

        with ExitStack() as owner, ExitStack() as imports:

            def allocate():
                runtime = IpcRuntime(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
                local, handle = owner.enter_context(runtime.allocate(self.device, self.workspace_bytes))
                stream = torch.cuda.current_stream(self.device).cuda_stream
                if self.lib.ep8_init_peer_return(local, capacity, EPOCH_BYTES, stream):
                    raise RuntimeError("Failed to initialize the peer return window")
                torch.cuda.synchronize(self.device)
                return runtime, local, handle

            runtime, local, handle = self._checked(allocate)
            handles = [None] * ep
            dist.all_gather_object(handles, handle, group=self.group)

            def map_peers():
                addresses = [
                    local if peer == rank else imports.enter_context(runtime.open(self.device, descriptor))
                    for peer, descriptor in enumerate(handles)
                ]
                return addresses, torch.tensor(addresses, device=self.device, dtype=torch.uint64)

            addresses, self.peer_addresses = self._checked(map_peers)
            args.peers = self.peer_addresses.data_ptr()
            if self.inline_peers:
                for index, address in enumerate(addresses):
                    args.inline_peers[index] = address
            args.recv = local + packet_offset + EPOCH_BYTES
            args.send = args.recv + rank * dma_bytes
            self._stacks = (imports.pop_all(), owner.pop_all())

    @property
    def closed(self):
        return self._stacks is None

    def close(self):
        """Close the peer workspace on all ranks together, after its graphs are destroyed."""
        if self._stacks is None:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        imports, owner = self._stacks
        self._stacks = None
        args = self.args
        args.peers = args.send = args.recv = None
        if self.inline_peers:
            for index in range(8):
                args.inline_peers[index] = 0
        try:
            imports.close()
        finally:
            dist.barrier(group=self.group)
            owner.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def forward(self, x, ids, scores, taken, out):
        if self._stacks is None:
            raise RuntimeError("The peer workspace is closed")
        if x.dim() != 2:
            raise ValueError(f"Invalid x, expected a 2-D tensor, got {tuple(x.shape)}")
        t = x.shape[0]
        if t > self.capacity:
            raise ValueError("Input exceeds the collective bucket capacity")
        args = self.args
        for key, buf, shape, dtype in (
            ("x", x, (t, HIDDEN), torch.bfloat16),
            ("ids", ids, (t, TOP), torch.int64),
            ("weights", scores, (t, TOP), torch.float32),
            ("out", out, (t, HIDDEN), torch.bfloat16),
        ):
            if buf.shape != shape or buf.dtype != dtype or buf.device != self.device or not buf.is_contiguous():
                name = "scores" if key == "weights" else key
                raise ValueError(f"Invalid {name}, expected contiguous {shape} {dtype} on {self.device}")
            setattr(args, key, buf.data_ptr() if t else self._scratch.data_ptr())
        if t and (not args.x or args.x % 16 or args.out % 16):
            raise ValueError("Input and output must be 16-byte aligned")
        if taken is not None and (
            taken.shape != (self.experts,) or taken.dtype != torch.int32 or taken.device != self.device or not taken.is_contiguous()
        ):
            raise ValueError("Invalid EPLB counter tensor")
        args.taken = None if taken is None else taken.data_ptr()
        args.tokens = t
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if self.lib.ep8_prepare(ctypes.byref(args), stream):
            raise RuntimeError("Failed to launch the MegaMoE input encoder")
        if self.lib.ep8_compute(ctypes.byref(args), stream, DECODE_PIPELINE):
            raise RuntimeError("Failed to launch MegaMoE expert kernels")
        return out

    __call__ = forward
