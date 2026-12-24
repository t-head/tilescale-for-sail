"""BF16 projection through SAIL AcBLAS on an existing compute stream."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

_i, _p, _stride = ct.c_int, ct.c_void_p, ct.c_longlong
_OP_N, _OP_T = 0, 1
_BF16, _COMPUTE_FP32, _DEFAULT_ALGO = 14, 68, -1


@lru_cache(maxsize=1)
def _load_acblas():
    sdk = os.environ.get("PPU_SDK")
    lib = Path(sdk) / "targets/x86_64-linux/lib/libacblas.so" if sdk else None
    api = ct.CDLL(str(lib) if lib is not None and lib.is_file() else "libacblas.so")
    api.acblasCreate_v2.argtypes = [ct.POINTER(_p)]
    api.acblasDestroy_v2.argtypes = [_p]
    api.acblasSetStream_v2.argtypes = [_p, _p]
    api.acblasGetStatusString.argtypes = [_i]
    api.acblasGetStatusString.restype = ct.c_char_p
    api.acblasGemmEx.argtypes = [_p, _i, _i, _i, _i, _i, _p, _p, _i, _i, _p, _i, _i, _p, _p, _i, _i, _i, _i]
    api.acblasGemmStridedBatchedEx.argtypes = [
        _p,
        _i,
        _i,
        _i,
        _i,
        _i,
        _p,
        _p,
        _i,
        _i,
        _stride,
        _p,
        _i,
        _i,
        _stride,
        _p,
        _p,
        _i,
        _i,
        _stride,
        _i,
        _i,
        _i,
    ]
    return api


class AcBlasProjection:
    """Multiply row-major activations by a transposed row-major weight."""

    def __init__(self, weight, stream):
        self._api = _load_acblas()
        self._handle = _p()
        self._weight = weight
        self._alpha = ct.c_float(1.0)
        self._beta = ct.c_float(0.0)
        self._check(self._api.acblasCreate_v2(ct.byref(self._handle)), "create handle")
        self._check(self._api.acblasSetStream_v2(self._handle, stream.cuda_stream), "bind stream")

    def _check(self, status, operation):
        if status:
            message = self._api.acblasGetStatusString(status)
            detail = message.decode(errors="replace") if message else str(status)
            raise RuntimeError(f"AcBLAS could not {operation}: {detail}")

    def __del__(self):
        if getattr(self, "_handle", None):
            self._api.acblasDestroy_v2(self._handle)

    def __call__(self, gathered, out, offset):
        ranks, tile_rows, hidden = gathered.shape
        width, _ = self._weight.shape
        rows = out.shape[1]
        # Column-major AcBLAS computes C^T = W A^T into the row-major output.
        # Batched chunks share W and have gaps between ranks in the destination.
        head = (self._handle, _OP_T, _OP_N, width)
        alpha = ct.byref(self._alpha)
        beta = ct.byref(self._beta)
        weight = self._weight.data_ptr()
        input_ptr = gathered.data_ptr()
        output_ptr = out.data_ptr() + offset * width * out.element_size()
        if tile_rows == rows and gathered.is_contiguous():
            status = self._api.acblasGemmEx(
                *head,
                ranks * rows,
                hidden,
                alpha,
                weight,
                _BF16,
                hidden,
                input_ptr,
                _BF16,
                hidden,
                beta,
                output_ptr,
                _BF16,
                width,
                _COMPUTE_FP32,
                _DEFAULT_ALGO,
            )
        else:
            status = self._api.acblasGemmStridedBatchedEx(
                *head,
                tile_rows,
                hidden,
                alpha,
                weight,
                _BF16,
                hidden,
                0,
                input_ptr,
                _BF16,
                hidden,
                gathered.stride(0),
                beta,
                output_ptr,
                _BF16,
                width,
                rows * width,
                ranks,
                _COMPUTE_FP32,
                _DEFAULT_ALGO,
            )
        self._check(status, "run BF16 projection")
