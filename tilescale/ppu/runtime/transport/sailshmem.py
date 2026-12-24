"""Optional same-host symmetric memory backed by the SAIL NVSHMEM API."""

import ctypes
import os
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

_NVSHMEMX_INIT_WITH_UNIQUEID = 1 << 3


# Version 1 structures from nvshmem_uniqueid.h and nvshmem_types.h.
class _UniqueId(ctypes.Structure):
    _fields_ = [("version", ctypes.c_int), ("internal", ctypes.c_char * 124)]


class _UniqueIdArgs(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_int),
        ("id", ctypes.POINTER(_UniqueId)),
        ("myrank", ctypes.c_int),
        ("nranks", ctypes.c_int),
    ]


class _InitArgs(ctypes.Structure):
    _fields_ = [("version", ctypes.c_int), ("uid_args", _UniqueIdArgs), ("content", ctypes.c_char * 96)]


class _InitAttr(ctypes.Structure):
    _fields_ = [("version", ctypes.c_int), ("mpi_comm", ctypes.c_void_p), ("args", _InitArgs)]


def _version(struct):
    return (1 << 16) + ctypes.sizeof(struct)


def _load(library_dir):
    prefix = library_dir or os.environ.get("NVSHMEM_DIR")
    if prefix is None:
        sdk_path = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")) / "sailSHMEM"
        prefix = sdk_path if (sdk_path / "lib/libnvshmem_host.so").is_file() else None
    name = str(Path(prefix).resolve() / "lib/libnvshmem_host.so") if prefix is not None else "libnvshmem_host.so"
    try:
        return ctypes.CDLL(name)
    except OSError as error:
        raise RuntimeError(f"Load the PPU sailSHMEM package via NVSHMEM_DIR or LD_LIBRARY_PATH: {error}") from error


class _SymmetricTensor:
    """Expose a non-owning view while the sailSHMEM allocation stays alive."""

    def __init__(self, shape, address, typestr):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": (address, False),
            "version": 2,
        }


class SailShmem:
    """Collective sailSHMEM session for a same-host, one-rank-per-device group."""

    def __init__(self, device, *, library_dir=None, group=None):
        if not dist.is_initialized():
            raise RuntimeError("Initialize the default process group before sailSHMEM")
        self.device = torch.device(device)
        self.group = dist.group.WORLD if group is None else group
        self.rank = dist.get_rank(self.group)
        self.world = dist.get_world_size(self.group)
        if not 1 < self.world <= int(os.environ.get("LOCAL_WORLD_SIZE", self.world)):
            raise ValueError("sailSHMEM peer pointers require a same-host process group")
        self._api = _load(library_dir)
        self._active = False

        pointer = ctypes.c_void_p
        signatures = {
            "nvshmemx_get_uniqueid": ([ctypes.POINTER(_UniqueId)], ctypes.c_int),
            "nvshmemx_set_attr_uniqueid_args": (
                [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_UniqueId), ctypes.POINTER(_InitAttr)],
                ctypes.c_int,
            ),
            "nvshmemx_hostlib_init_attr": ([ctypes.c_uint, ctypes.POINTER(_InitAttr)], ctypes.c_int),
            "nvshmemx_hostlib_finalize": ([], None),
            "nvshmem_malloc": ([ctypes.c_size_t], pointer),
            "nvshmem_ptr": ([pointer, ctypes.c_int], pointer),
            "nvshmem_free": ([pointer], None),
            "nvshmemx_barrier_all_on_stream": ([pointer], None),
            "nvshmemx_buffer_register": ([pointer, ctypes.c_size_t], ctypes.c_int),
            "nvshmemx_buffer_unregister": ([pointer], ctypes.c_int),
            "nvshmemx_getmem_on_stream": ([pointer, pointer, ctypes.c_size_t, ctypes.c_int, pointer], None),
        }
        for name, (argtypes, restype) in signatures.items():
            function = getattr(self._api, name)
            function.argtypes = argtypes
            function.restype = restype

    @staticmethod
    def _check(status, operation):
        if status:
            raise RuntimeError(f"sailSHMEM {operation} returned {status}")

    def __enter__(self):
        if self._active:
            raise RuntimeError("sailSHMEM is already initialized")
        unique_id = _UniqueId(version=_version(_UniqueId))
        with torch.cuda.device(self.device):
            torch.cuda.init()
            from ..group import collectively, agree
            from ..topology import node_id

            agree(node_id(), self.group)

            def prepare():
                if self.rank == 0:
                    self._check(self._api.nvshmemx_get_uniqueid(ctypes.byref(unique_id)), "get unique ID")
                return bytes(unique_id)

            payload = [collectively(self.group, prepare, "sailSHMEM bootstrap")]
            root = dist.get_global_rank(self.group, 0)
            dist.broadcast_object_list(payload, src=root, group=self.group, device=self.device)
            unique_id = _UniqueId.from_buffer_copy(payload[0])
            args = _InitArgs(version=_version(_InitArgs), uid_args=_UniqueIdArgs(version=_version(_UniqueIdArgs), myrank=-1, nranks=-1))
            attrs = _InitAttr(version=_version(_InitAttr), args=args)
            self._check(
                self._api.nvshmemx_set_attr_uniqueid_args(self.rank, self.world, ctypes.byref(unique_id), ctypes.byref(attrs)),
                "set unique ID arguments",
            )
            self._check(self._api.nvshmemx_hostlib_init_attr(_NVSHMEMX_INIT_WITH_UNIQUEID, ctypes.byref(attrs)), "initialize")
            self._active = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            self._api.nvshmemx_hostlib_finalize()
        self._active = False

    def barrier(self):
        """Order each rank's current device stream against its peers' streams."""
        if not self._active:
            raise RuntimeError("sailSHMEM is not initialized")
        with torch.cuda.device(self.device):
            self._api.nvshmemx_barrier_all_on_stream(torch.cuda.current_stream(self.device).cuda_stream)

    @contextmanager
    def register(self, tensor):
        """Register a contiguous, rank-local destination for bulk reads."""
        if not self._active or tensor.device != self.device or not tensor.is_contiguous() or tensor.numel() == 0:
            raise ValueError("sailSHMEM registration requires a nonempty, contiguous tensor on the active rank's device")
        address = tensor.data_ptr()
        with torch.cuda.device(self.device):
            self._check(self._api.nvshmemx_buffer_register(address, tensor.numel() * tensor.element_size()), "register buffer")
            try:
                yield
            finally:
                torch.cuda.synchronize(self.device)
                self._check(self._api.nvshmemx_buffer_unregister(address), "unregister buffer")

    def get(self, destination, symmetric_address, rank):
        """Enqueue a bulk read into a registered destination or its slice."""
        if not self._active or destination.device != self.device or not destination.is_contiguous() or not 0 <= rank < self.world:
            raise ValueError("sailSHMEM get requires an active session, a contiguous local destination and a valid rank")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            self._api.nvshmemx_getmem_on_stream(
                destination.data_ptr(), symmetric_address, destination.numel() * destination.element_size(), rank, stream.cuda_stream
            )

    def prepare_signal(self, symmetric_address, rank, stream):
        """Bind a stream-ordered signal SET on a peer's symmetric uint64."""
        if not self._active or not 0 <= rank < self.world:
            raise ValueError("sailSHMEM signal requires an active session and a valid rank")
        signal = self._api.nvshmemx_signal_op_on_stream
        signal.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        signal.restype = None
        stream_handle = stream.cuda_stream

        def set_signal(value):
            # NVSHMEM_SIGNAL_SET
            signal(symmetric_address, value, 9, rank, stream_handle)

        return set_signal

    @contextmanager
    def allocate(self, nbytes):
        """Yield the local address and a device table of mapped rank addresses.

        All ranks must allocate the same size in the same order. The caller
        orders publication and consumption of the contents with device barriers.
        """
        if not self._active or nbytes <= 0:
            raise ValueError("sailSHMEM allocation requires an active session and a positive size")
        with torch.cuda.device(self.device):
            address = self._api.nvshmem_malloc(nbytes)
            if address is None:
                raise RuntimeError(f"sailSHMEM could not allocate {nbytes} bytes")
            try:
                pointers = [self._api.nvshmem_ptr(address, rank) for rank in range(self.world)]
                if any(pointer is None for pointer in pointers):
                    raise RuntimeError("sailSHMEM could not directly map all peer allocations")
                yield address, torch.tensor(pointers, device=self.device, dtype=torch.int64)
            finally:
                torch.cuda.synchronize(self.device)
                self._api.nvshmem_free(address)

    @contextmanager
    def allocate_tensor(self, shape, dtype):
        """Yield a zero-copy local tensor and its peer addresses for the allocation's lifetime.

        All ranks must request the same shape and dtype in the same order.
        """
        shape = torch.Size(shape)
        if any(dim <= 0 for dim in shape):
            raise ValueError("sailSHMEM tensor dimensions must be positive")
        typestr = {torch.bfloat16: "<i2", torch.int64: "<i8"}.get(dtype)
        if typestr is None:
            raise ValueError("sailSHMEM tensor views support bfloat16 and int64")
        with self.allocate(shape.numel() * dtype.itemsize) as (address, peers):
            storage = _SymmetricTensor(shape, address, typestr)
            local = torch.as_tensor(storage, device=self.device).view(dtype)
            if local.data_ptr() != address:
                raise RuntimeError("Expected a zero-copy tensor view of sailSHMEM storage")
            yield local, peers
