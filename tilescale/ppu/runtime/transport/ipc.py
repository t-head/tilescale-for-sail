"""Same-host PPU IPC allocations and imported mappings."""

import ctypes
from contextlib import contextmanager
from pathlib import Path

import torch


class _Handle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * 64)]


def load_hggc_runtime(sdk=None):
    if sdk is None:
        from tilelang.contrib.hgcc import get_hgcc_compiler

        sdk = Path(get_hgcc_compiler()).parent.parent
    else:
        sdk = Path(sdk)
    for directory in (sdk / "targets/x86_64-linux/lib", sdk / "lib"):
        path = directory / "libhggcrt1.so"
        if path.is_file():
            runtime = ctypes.CDLL(str(path))
            runtime.hggcDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
            runtime.hggcDeviceDisablePeerAccess.argtypes = [ctypes.c_int]
            runtime.hggcGetLastError.argtypes = []
            runtime.hggcGetErrorName.argtypes = [ctypes.c_int]
            runtime.hggcGetErrorName.restype = ctypes.c_char_p
            return runtime
    raise RuntimeError(f"Could not find libhggcrt1.so under {sdk}")


@contextmanager
def peer_access(runtime, reader, owner):
    """Keep the owner's allocation accessible until work on the reader has finished."""
    with torch.cuda.device(reader):
        status = runtime.hggcDeviceEnablePeerAccess(owner, 0)
        if status:
            error = runtime.hggcGetErrorName(status)
            if error != b"hggcErrorPeerAccessAlreadyEnabled":
                raise RuntimeError(f"hggcDeviceEnablePeerAccess failed: {error!r} ({status})")
            runtime.hggcGetLastError()
    try:
        yield
    finally:
        with torch.cuda.device(reader):
            torch.cuda.synchronize(reader)
            if status == 0:
                result = runtime.hggcDeviceDisablePeerAccess(owner)
                if result:
                    error = runtime.hggcGetErrorName(result)
                    raise RuntimeError(f"hggcDeviceDisablePeerAccess failed: {error!r} ({result})")


class IpcRuntime:
    """Bind the IPC and allocation functions from the HGGC runtime."""

    def __init__(self, sdk=None):
        self._runtime = load_hggc_runtime(sdk)
        pointer = ctypes.c_void_p
        self._runtime.hggcMalloc.argtypes = [ctypes.POINTER(pointer), ctypes.c_size_t]
        self._runtime.hggcFree.argtypes = [pointer]
        self._runtime.hggcIpcGetMemHandle.argtypes = [ctypes.POINTER(_Handle), pointer]
        self._runtime.hggcIpcOpenMemHandle.argtypes = [ctypes.POINTER(pointer), _Handle, ctypes.c_uint]
        self._runtime.hggcIpcCloseMemHandle.argtypes = [pointer]
        self._runtime.hggcMemcpyAsync.argtypes = [pointer, pointer, ctypes.c_size_t, ctypes.c_int, pointer]

    def _call(self, name, *args):
        status = getattr(self._runtime, name)(*args)
        if status:
            detail = self._runtime.hggcGetErrorName(status)
            raise RuntimeError(f"{name} failed with HGGC status {status} ({detail!r})")

    @contextmanager
    def allocate(self, device, nbytes):
        """Export a dedicated allocation. Importers must close it before exit."""
        if nbytes <= 0:
            raise ValueError("An IPC allocation requires a positive size")
        address = ctypes.c_void_p()
        with torch.cuda.device(device):
            self._call("hggcMalloc", ctypes.byref(address), nbytes)
        try:
            handle = _Handle()
            with torch.cuda.device(device):
                self._call("hggcIpcGetMemHandle", ctypes.byref(handle), address)
            yield address.value, bytes(handle)
        finally:
            with torch.cuda.device(device):
                torch.cuda.synchronize(device)
                self._call("hggcFree", address)

    @contextmanager
    def open(self, device, handle):
        """Import a handle into this process and yield its local device address."""
        if len(handle) != ctypes.sizeof(_Handle):
            raise ValueError("An HGGC IPC memory handle must be 64 bytes")
        address = ctypes.c_void_p()
        with torch.cuda.device(device):
            # hggcIpcMemLazyEnablePeerAccess
            self._call("hggcIpcOpenMemHandle", ctypes.byref(address), _Handle.from_buffer_copy(handle), 1)
        try:
            yield address.value
        finally:
            with torch.cuda.device(device):
                torch.cuda.synchronize(device)
                self._call("hggcIpcCloseMemHandle", address)

    def copy_to_peer(self, destination, source, nbytes, stream):
        """Enqueue a copy from a local address to a mapped peer address."""
        # hggcMemcpyDefault infers the direction from the mapped addresses.
        self._call("hggcMemcpyAsync", destination, source, nbytes, 4, stream.cuda_stream)

    def copy_from_tensor(self, address, source, *, device, capacity):
        """Enqueue a copy into an owned allocation on the current local stream."""
        nbytes = source.numel() * source.element_size()
        if source.device != torch.device("cuda", device) or not source.is_contiguous() or not 0 < nbytes <= capacity:
            raise ValueError("IPC copy requires a nonempty, contiguous tensor on the allocation's PPU that fits in the allocation")
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            # hggcMemcpyDeviceToDevice
            self._call("hggcMemcpyAsync", address, source.data_ptr(), nbytes, 3, stream.cuda_stream)
