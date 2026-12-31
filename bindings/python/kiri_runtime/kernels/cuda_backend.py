"""Pure CUDA C++20/C++17 fused zero-materialization kernel backend for `kiri_runtime`.

Compiles `kiri_cuda_kernels.cu` via `nvcc` (zero PyTorch C++ extension ABI coupling)
into a SHA-256 + SM-architecture cached shared library under `~/.cache/kiri_runtime_kernels/`,
and executes directly on `torch.cuda.current_stream()` via `ctypes` (fully compatible
with `torch.cuda.CUDAGraph` capture and replay).
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
import os
import subprocess
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from kiri_runtime.kernels import _build

_DT_F32 = 0
_DT_F16 = 1
_DT_BF16 = 2
_DT_I8 = 3

_FWHT_FUSED_BLOCK_SIZES = (32, 64, 128, 256)
_FWHT_FUSED_MAX_K = 8192
_FWHT_FUSED_MAX_M = 4
_FWHT_FUSED_MAX_R = 512

_X_DTYPE_MAP = {
    torch.float32: _DT_F32,
    torch.float16: _DT_F16,
    torch.bfloat16: _DT_BF16,
}

_SCALE_DTYPE_MAP = {
    torch.float32: _DT_F32,
    torch.float16: _DT_F16,
}

_ZERO_DTYPE_MAP = {
    torch.float32: _DT_F32,
    torch.float16: _DT_F16,
    torch.int8: _DT_I8,
}

_LOCK = threading.RLock()
_LOADED_LIBS: Dict[int, ctypes.CDLL] = {}
_LIB_PATHS: Dict[int, Path] = {}
_FAILED_CCS: Dict[int, str] = {}
_CPP_STD: str = ""
_SCRATCH_TLS = threading.local()
_SINGLE_GPU: Optional[bool] = None
_DEFAULT_LIB: Optional[ctypes.CDLL] = None
_DEFAULT_CC: Optional[int] = None


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.kiri_e8_init_tables.argtypes = [ctypes.c_void_p]
    lib.kiri_e8_init_tables.restype = ctypes.c_int

    _w_args = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # w
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # zeros
        ctypes.c_void_p,  # bias
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # group_size
        ctypes.c_int,     # symmetric
        ctypes.c_int,     # x_dtype
        ctypes.c_int,     # s_dtype
        ctypes.c_int,     # z_dtype
        ctypes.c_int,     # b_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_w4_linear.argtypes = _w_args
    lib.kiri_w4_linear.restype = ctypes.c_int
    lib.kiri_w8_linear.argtypes = _w_args
    lib.kiri_w8_linear.restype = ctypes.c_int

    lib.kiri_e8_linear.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # codes
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # bias
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # k_level
        ctypes.c_int,     # group_blocks
        ctypes.c_int,     # x_dtype
        ctypes.c_int,     # s_dtype
        ctypes.c_int,     # b_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_e8_linear.restype = ctypes.c_int

    _w_deq_args = [
        ctypes.c_void_p,  # w
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # zeros
        ctypes.c_void_p,  # dst
        ctypes.c_int,     # n_start
        ctypes.c_int,     # chunk_n
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # group_size
        ctypes.c_int,     # symmetric
        ctypes.c_int,     # dst_dtype
        ctypes.c_int,     # s_dtype
        ctypes.c_int,     # z_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_w4_dequant_rows.argtypes = _w_deq_args
    lib.kiri_w4_dequant_rows.restype = ctypes.c_int
    lib.kiri_w8_dequant_rows.argtypes = _w_deq_args
    lib.kiri_w8_dequant_rows.restype = ctypes.c_int

    lib.kiri_e8_dequant_rows.argtypes = [
        ctypes.c_void_p,  # codes
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # dst
        ctypes.c_int,     # n_start
        ctypes.c_int,     # chunk_n
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # k_level
        ctypes.c_int,     # group_blocks
        ctypes.c_int,     # dst_dtype
        ctypes.c_int,     # s_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_e8_dequant_rows.restype = ctypes.c_int

    lib.kiri_fwht_block.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # signs (int8)
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # stride_in
        ctypes.c_int,     # stride_out
        ctypes.c_int,     # n_head
        ctypes.c_int,     # block_size
        ctypes.c_int,     # inverse
        ctypes.c_int,     # x_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_fwht_block.restype = ctypes.c_int

    lib.kiri_lrq_u_add.argtypes = [
        ctypes.c_void_p,  # h
        ctypes.c_void_p,  # u_weight
        ctypes.c_void_p,  # u_scales
        ctypes.c_void_p,  # u_zeros
        ctypes.c_void_p,  # bias
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # n_start
        ctypes.c_int,     # chunk_n
        ctypes.c_int,     # N
        ctypes.c_int,     # y_stride
        ctypes.c_int,     # R
        ctypes.c_int,     # u_mode
        ctypes.c_int,     # u_group_size
        ctypes.c_int,     # u_symmetric
        ctypes.c_int,     # x_dtype
        ctypes.c_int,     # u_s_dtype
        ctypes.c_int,     # u_z_dtype
        ctypes.c_int,     # b_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_lrq_u_add.restype = ctypes.c_int

    lib.kiri_e8_lrq_m1.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # h
        ctypes.c_void_p,  # codes
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # bias
        ctypes.c_void_p,  # u_weight
        ctypes.c_void_p,  # u_scales
        ctypes.c_void_p,  # u_zeros
        ctypes.c_void_p,  # y
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # k_level
        ctypes.c_int,     # group_blocks
        ctypes.c_int,     # R
        ctypes.c_int,     # u_mode
        ctypes.c_int,     # u_group_size
        ctypes.c_int,     # u_symmetric
        ctypes.c_int,     # x_dtype
        ctypes.c_int,     # s_dtype
        ctypes.c_int,     # u_s_dtype
        ctypes.c_int,     # u_z_dtype
        ctypes.c_int,     # b_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_e8_lrq_m1.restype = ctypes.c_int

    lib.kiri_fwht_e8_linear.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # signs
        ctypes.c_void_p,  # codes
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # bias
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # k_level
        ctypes.c_int,     # group_blocks
        ctypes.c_int,     # block_size
        ctypes.c_int,     # x_dtype
        ctypes.c_int,     # s_dtype
        ctypes.c_int,     # b_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_fwht_e8_linear.restype = ctypes.c_int

    lib.kiri_fwht_e8_lrq_linear.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # signs
        ctypes.c_void_p,  # codes
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # h
        ctypes.c_void_p,  # u_weight
        ctypes.c_void_p,  # u_scales
        ctypes.c_void_p,  # u_zeros
        ctypes.c_void_p,  # bias
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # R
        ctypes.c_int,     # k_level
        ctypes.c_int,     # group_blocks
        ctypes.c_int,     # block_size
        ctypes.c_int,     # u_mode
        ctypes.c_int,     # u_group_size
        ctypes.c_int,     # u_symmetric
        ctypes.c_int,     # x_dtype
        ctypes.c_int,     # s_dtype
        ctypes.c_int,     # u_s_dtype
        ctypes.c_int,     # u_z_dtype
        ctypes.c_int,     # b_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_fwht_e8_lrq_linear.restype = ctypes.c_int

    _fwht_w_args = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # signs
        ctypes.c_void_p,  # qweight
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # zeros
        ctypes.c_void_p,  # bias
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # group_size
        ctypes.c_int,     # symmetric
        ctypes.c_int,     # block_size
        ctypes.c_int,     # x_dtype
        ctypes.c_int,     # s_dtype
        ctypes.c_int,     # z_dtype
        ctypes.c_int,     # b_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_fwht_w4_linear.argtypes = _fwht_w_args
    lib.kiri_fwht_w4_linear.restype = ctypes.c_int
    lib.kiri_fwht_w8_linear.argtypes = _fwht_w_args
    lib.kiri_fwht_w8_linear.restype = ctypes.c_int
    return lib


def _device_cc(device: Optional[torch.device | int] = None) -> int:
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def _candidate_gencode_flags(cc: int) -> List[str]:
    """Return preferred `-gencode` flags with PTX forward-compatibility fallbacks."""
    cands = [f"-gencode=arch=compute_{cc},code=sm_{cc}"]
    if cc >= 100:
        cands.append("-gencode=arch=compute_90,code=compute_90")
    if cc >= 90:
        cands.append("-gencode=arch=compute_89,code=compute_89")
    cands.append("-gencode=arch=compute_80,code=compute_80")
    return cands


def _compile_and_load(cc: int) -> ctypes.CDLL:
    global _CPP_STD
    lib = _LOADED_LIBS.get(cc)
    if lib is not None:
        return lib
    with _LOCK:
        lib = _LOADED_LIBS.get(cc)
        if lib is not None:
            return lib
        if cc in _FAILED_CCS:
            raise RuntimeError(f"kiri_runtime CUDA compilation previously failed for sm_{cc}: {_FAILED_CCS[cc]}")

        cu_path = _build.find_cuda_source()
        hdr_path = _build.find_common_header()
        if cu_path is None or not cu_path.is_file():
            msg = "CUDA kernel source kiri_cuda_kernels.cu not found"
            _FAILED_CCS[cc] = msg
            raise RuntimeError(msg)

        nvcc = _build.find_nvcc()
        if nvcc is None:
            msg = "nvcc not found in PATH or CUDA_HOME"
            _FAILED_CCS[cc] = msg
            raise RuntimeError(msg)

        cxx = _build.find_cxx()
        std = _build.detect_cpp_std(cxx, nvcc)
        cache = _build.cache_dir()
        hash_inputs = [cu_path]
        if hdr_path is not None and hdr_path.is_file():
            hash_inputs.insert(0, hdr_path)

        last_err = ""
        for gencode in _candidate_gencode_flags(cc):
            flags = [
                "-O3",
                f"-std={std}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                gencode,
            ]
            if hdr_path is not None and hdr_path.is_file():
                flags.append(f"-I{hdr_path.parent}")
            extra = [
                " ".join(flags),
                _build.compiler_id(nvcc),
                f"std={std}",
            ]
            digest = _build.hash_files(hash_inputs, extra)
            so_path = cache / f"libkiri_cuda_{digest}_sm{cc}.so"

            if not so_path.is_file():
                fd, tmp_name = tempfile.mkstemp(prefix=f".kiri_cuda_sm{cc}_", suffix=".so", dir=str(cache))
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    cmd = [nvcc, *flags, str(cu_path), "-o", str(tmp_path)]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    if proc.returncode != 0:
                        last_err = (proc.stderr or proc.stdout or "").strip()[-2000:]
                        continue
                    os.replace(str(tmp_path), str(so_path))
                finally:
                    if tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass

            try:
                lib = ctypes.CDLL(str(so_path))
                _configure_lib_signatures(lib)
            except OSError as exc:
                last_err = f"Failed to load {so_path}: {exc}"
                continue

            _LOADED_LIBS[cc] = lib
            _LIB_PATHS[cc] = so_path
            _CPP_STD = std
            return lib

        msg = last_err or f"nvcc failed to compile {cu_path} for sm_{cc}"
        _FAILED_CCS[cc] = msg
        raise RuntimeError(msg)


def cpp_std() -> str:
    if _CPP_STD:
        return _CPP_STD
    return _build.detect_cpp_std(_build.find_cxx(), _build.find_nvcc())


def get_library_path(cc: Optional[int] = None) -> Optional[Path]:
    if not torch.cuda.is_available():
        return None
    if _build.find_nvcc() is None:
        return None
    target_cc = _device_cc() if cc is None else int(cc)
    try:
        _compile_and_load(target_cc)
    except Exception:
        return None
    return _LIB_PATHS.get(target_cc)


def _get_lib_and_single_gpu(dev: torch.device) -> Tuple[ctypes.CDLL, bool]:
    global _SINGLE_GPU, _DEFAULT_LIB, _DEFAULT_CC
    if _SINGLE_GPU is None:
        _SINGLE_GPU = torch.cuda.device_count() == 1
    if _SINGLE_GPU:
        if _DEFAULT_LIB is None:
            _DEFAULT_CC = _device_cc(dev)
            _DEFAULT_LIB = _compile_and_load(_DEFAULT_CC)
        return _DEFAULT_LIB, True
    return _compile_and_load(_device_cc(dev)), False


def is_available() -> bool:
    """Return True iff CUDA is available, `nvcc` is found, and the compiled library loads."""
    global _SINGLE_GPU, _DEFAULT_LIB, _DEFAULT_CC
    if not torch.cuda.is_available():
        return False
    if _build.find_nvcc() is None or _build.find_cuda_source() is None:
        return False
    try:
        cc = _device_cc()
        lib = _compile_and_load(cc)
        if torch.cuda.device_count() == 1:
            _SINGLE_GPU = True
            _DEFAULT_CC = cc
            _DEFAULT_LIB = lib
        return True
    except Exception as exc:
        warnings.warn(f"kiri_runtime CUDA backend unavailable: {exc}", RuntimeWarning, stacklevel=2)
        return False


def init_e8_tables(device: Optional[torch.device] = None) -> None:
    """Idempotently initialize E8 device tables (safe to call before CUDA Graph capture)."""
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    lib, single_gpu = _get_lib_and_single_gpu(dev)
    if single_gpu:
        rc = lib.kiri_e8_init_tables(torch.cuda.current_stream().cuda_stream)
    else:
        with torch.cuda.device(dev):
            rc = lib.kiri_e8_init_tables(torch.cuda.current_stream(dev).cuda_stream)
    _check_err(rc, "kiri_e8_init_tables")


def _prep_x(x: torch.Tensor, in_features: int) -> Tuple[torch.Tensor, Optional[Tuple[int, ...]], torch.dtype, int]:
    if not x.is_cuda:
        raise ValueError("kiri_runtime.kernels.cuda_backend expects CUDA tensors")
    dt = _X_DTYPE_MAP.get(x.dtype)
    if dt is None:
        raise ValueError(f"Unsupported input dtype {x.dtype}; expected float16, bfloat16, or float32")
    shape = x.shape
    if x.ndim == 2:
        if shape[1] != in_features:
            raise ValueError(f"Expected x.shape[-1] == {in_features}, got {tuple(shape)}")
        x2d = x if x.is_contiguous() else x.contiguous()
        return x2d, None, x.dtype, dt
    if x.ndim < 1 or shape[-1] != in_features:
        raise ValueError(f"Expected x.shape[-1] == {in_features}, got {tuple(shape)}")
    return x.reshape(-1, in_features).contiguous(), tuple(shape), x.dtype, dt


def _prep_scales(scales: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, int]:
    s = scales if (scales.device == device and scales.is_contiguous()) else scales.to(device=device).contiguous()
    dt = _SCALE_DTYPE_MAP.get(s.dtype)
    if dt is not None:
        return s, dt
    if s.dtype == torch.bfloat16:
        return s.to(torch.float32).contiguous(), _DT_F32
    raise ValueError(f"Unsupported scales dtype {scales.dtype}; expected float16 or float32")


def _prep_zeros(zeros: Optional[torch.Tensor], device: torch.device, symmetric: bool) -> Tuple[Optional[torch.Tensor], int]:
    if symmetric or zeros is None:
        return None, _DT_F32
    z = zeros if (zeros.device == device and zeros.is_contiguous()) else zeros.to(device=device).contiguous()
    dt = _ZERO_DTYPE_MAP.get(z.dtype)
    if dt is None:
        raise ValueError(f"Unsupported zeros dtype {zeros.dtype}; expected int8, float16, or float32")
    return z, dt


def _prep_bias(bias: Optional[torch.Tensor], device: torch.device) -> Tuple[Optional[torch.Tensor], int]:
    if bias is None:
        return None, _DT_F32
    b = bias if (bias.device == device and bias.is_contiguous()) else bias.to(device=device).contiguous()
    dt = _X_DTYPE_MAP.get(b.dtype)
    if dt is None:
        raise ValueError(f"Unsupported bias dtype {bias.dtype}; expected float16, bfloat16, or float32")
    return b, dt


def _check_err(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"kiri_runtime CUDA kernel `{op}` failed with error code {rc}")


def _compute_chunk_n(n_dim: int, k_dim: int, elem_size: int, max_bytes: int = 8 * 1024 * 1024) -> int:
    if n_dim <= 0 or k_dim <= 0:
        return 0
    row_bytes = k_dim * max(elem_size, 1)
    max_rows = max_bytes // row_bytes
    if max_rows >= 64:
        max_rows = (max_rows // 64) * 64
    else:
        max_rows = max(1, min(n_dim, 64))
    return min(n_dim, max_rows)


def _chunk_m_threshold(dtype: torch.dtype) -> int:
    env = os.environ.get("KIRI_CUDA_CHUNK_M_THRESH")
    if env is not None:
        try:
            return int(env)
        except ValueError:
            pass
    if dtype in (torch.float16, torch.bfloat16):
        return 16
    return 32


@contextmanager
def _capture_scratch():
    """Keep every address used by a graph alive, even if a later op grows a buffer."""
    previous = getattr(_SCRATCH_TLS, "capture", None)
    retained = []
    _SCRATCH_TLS.capture = ({}, retained)
    try:
        yield retained
    finally:
        _SCRATCH_TLS.capture = previous


def _get_chunk_scratch(device: torch.device, dtype: torch.dtype, chunk_n: int, k_dim: int) -> torch.Tensor:
    stream = torch.cuda.current_stream(device)
    key = (stream.device, stream.cuda_stream, dtype)
    scope = getattr(_SCRATCH_TLS, "capture", None)
    if scope is not None:
        cache, retained = scope
    elif torch.cuda.is_current_stream_capturing():
        # External captures use the graph-private PyTorch allocator.
        return torch.empty((chunk_n, k_dim), device=device, dtype=dtype)
    else:
        if not hasattr(_SCRATCH_TLS, "cache"):
            _SCRATCH_TLS.cache = {}
        cache, retained = _SCRATCH_TLS.cache, None
    needed = chunk_n * k_dim
    buf = cache.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty((needed,), device=device, dtype=dtype)
        if retained is not None:
            retained.append(buf)
        elif len(cache) >= 16 and key not in cache:
            cache.pop(next(iter(cache)))
        cache[key] = buf
    return buf[:needed].view(chunk_n, k_dim)


def w4_linear(
    x: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
) -> torch.Tensor:
    """Zero-materialization fused INT4 linear (`uint8[N, ceil(K/2)]`)."""
    k_dim = int(in_features)
    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x, k_dim)
    m_dim = x2d.shape[0]
    n_dim = qweight_packed.shape[0]
    if qweight_packed.ndim != 2 or qweight_packed.dtype != torch.uint8:
        raise ValueError(f"qweight_packed must be uint8[N, ceil(K/2)], got {qweight_packed.dtype}{tuple(qweight_packed.shape)}")
    expected_bytes = (k_dim + 1) >> 1
    if qweight_packed.shape[1] != expected_bytes:
        raise ValueError(f"qweight_packed width {qweight_packed.shape[1]} != ceil({k_dim}/2)={expected_bytes}")

    g_eff = k_dim if (group_size <= 0 or group_size >= k_dim) else int(group_size)
    n_g = 0 if k_dim == 0 else (k_dim + g_eff - 1) // g_eff
    if scales.shape != (n_dim, n_g):
        raise ValueError(f"scales shape {tuple(scales.shape)} != ({n_dim}, {n_g})")

    dev = x2d.device
    qw = qweight_packed if (qweight_packed.device == dev and qweight_packed.is_contiguous()) else qweight_packed.to(device=dev).contiguous()
    sc, s_dt = _prep_scales(scales, dev)
    zp, z_dt = _prep_zeros(zeros, dev, bool(symmetric))
    if zp is not None and zp.shape != (n_dim, n_g):
        raise ValueError(f"zeros shape {tuple(zp.shape)} != ({n_dim}, {n_g})")
    bi, b_dt = _prep_bias(bias, dev)
    if bi is not None and bi.shape != (n_dim,):
        raise ValueError(f"bias shape {tuple(bi.shape)} != ({n_dim},)")

    out = torch.empty((m_dim, n_dim), device=dev, dtype=orig_dtype)
    if m_dim == 0 or n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)

    lib, single_gpu = _get_lib_and_single_gpu(dev)
    zp_ptr = zp.data_ptr() if zp is not None else 0
    bi_ptr = bi.data_ptr() if bi is not None else 0
    sym_i = 1 if symmetric else 0
    thresh = _chunk_m_threshold(orig_dtype)

    def _run(stream: int) -> None:
        if thresh > 0 and m_dim >= thresh and k_dim > 0:
            chunk_n = _compute_chunk_n(n_dim, k_dim, out.element_size())
            if chunk_n > 0:
                w_buf = _get_chunk_scratch(dev, orig_dtype, chunk_n, k_dim)
                for n0 in range(0, n_dim, chunk_n):
                    cn = min(chunk_n, n_dim - n0)
                    w_slice = w_buf[:cn]
                    rc = lib.kiri_w4_dequant_rows(
                        qw.data_ptr(), sc.data_ptr(), zp_ptr, w_slice.data_ptr(),
                        n0, cn, n_dim, k_dim, g_eff, sym_i, x_dt, s_dt, z_dt, stream,
                    )
                    _check_err(rc, "kiri_w4_dequant_rows")
                    out_slice = out[:, n0:n0 + cn]
                    if out_slice.stride(1) == 1:
                        torch.mm(x2d, w_slice.t(), out=out_slice)
                    else:
                        out_slice.copy_(torch.mm(x2d, w_slice.t()))
                    if bi is not None:
                        out_slice.add_(bi[n0:n0 + cn].to(orig_dtype))
                return
        rc = lib.kiri_w4_linear(
            x2d.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp_ptr, bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, g_eff, sym_i, x_dt, s_dt, z_dt, b_dt, stream,
        )
        _check_err(rc, "kiri_w4_linear")

    if single_gpu:
        _run(torch.cuda.current_stream().cuda_stream)
    else:
        with torch.cuda.device(dev):
            _run(torch.cuda.current_stream(dev).cuda_stream)
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


def w8_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
) -> torch.Tensor:
    """Zero-materialization fused INT8 linear (`int8[N, K]`)."""
    k_dim = int(in_features)
    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x, k_dim)
    m_dim = x2d.shape[0]
    n_dim = qweight.shape[0]
    if qweight.ndim != 2 or qweight.dtype != torch.int8 or qweight.shape[1] != k_dim:
        raise ValueError(f"qweight must be int8[N, {k_dim}], got {qweight.dtype}{tuple(qweight.shape)}")

    g_eff = k_dim if (group_size <= 0 or group_size >= k_dim) else int(group_size)
    n_g = 0 if k_dim == 0 else (k_dim + g_eff - 1) // g_eff
    if scales.shape != (n_dim, n_g):
        raise ValueError(f"scales shape {tuple(scales.shape)} != ({n_dim}, {n_g})")

    dev = x2d.device
    qw = qweight if (qweight.device == dev and qweight.is_contiguous()) else qweight.to(device=dev).contiguous()
    sc, s_dt = _prep_scales(scales, dev)
    zp, z_dt = _prep_zeros(zeros, dev, bool(symmetric))
    if zp is not None and zp.shape != (n_dim, n_g):
        raise ValueError(f"zeros shape {tuple(zp.shape)} != ({n_dim}, {n_g})")
    bi, b_dt = _prep_bias(bias, dev)
    if bi is not None and bi.shape != (n_dim,):
        raise ValueError(f"bias shape {tuple(bi.shape)} != ({n_dim},)")

    out = torch.empty((m_dim, n_dim), device=dev, dtype=orig_dtype)
    if m_dim == 0 or n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)

    lib, single_gpu = _get_lib_and_single_gpu(dev)
    zp_ptr = zp.data_ptr() if zp is not None else 0
    bi_ptr = bi.data_ptr() if bi is not None else 0
    sym_i = 1 if symmetric else 0
    thresh = _chunk_m_threshold(orig_dtype)

    def _run(stream: int) -> None:
        if thresh > 0 and m_dim >= thresh and k_dim > 0:
            chunk_n = _compute_chunk_n(n_dim, k_dim, out.element_size())
            if chunk_n > 0:
                w_buf = _get_chunk_scratch(dev, orig_dtype, chunk_n, k_dim)
                for n0 in range(0, n_dim, chunk_n):
                    cn = min(chunk_n, n_dim - n0)
                    w_slice = w_buf[:cn]
                    rc = lib.kiri_w8_dequant_rows(
                        qw.data_ptr(), sc.data_ptr(), zp_ptr, w_slice.data_ptr(),
                        n0, cn, n_dim, k_dim, g_eff, sym_i, x_dt, s_dt, z_dt, stream,
                    )
                    _check_err(rc, "kiri_w8_dequant_rows")
                    out_slice = out[:, n0:n0 + cn]
                    if out_slice.stride(1) == 1:
                        torch.mm(x2d, w_slice.t(), out=out_slice)
                    else:
                        out_slice.copy_(torch.mm(x2d, w_slice.t()))
                    if bi is not None:
                        out_slice.add_(bi[n0:n0 + cn].to(orig_dtype))
                return
        rc = lib.kiri_w8_linear(
            x2d.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp_ptr, bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, g_eff, sym_i, x_dt, s_dt, z_dt, b_dt, stream,
        )
        _check_err(rc, "kiri_w8_linear")

    if single_gpu:
        _run(torch.cuda.current_stream().cuda_stream)
    else:
        with torch.cuda.device(dev):
            _run(torch.cuda.current_stream(dev).cuda_stream)
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


def e8_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
) -> torch.Tensor:
    """Zero-materialization fused E8 ladder / root-shell linear (`k in {2, 3, 4, 5, 6}`)."""
    k_dim = int(in_features)
    k_level = int(k)
    if k_level not in (2, 3, 4, 5, 6):
        raise ValueError(f"E8 ladder level k must be in {{2, 3, 4, 5, 6}}, got {k_level}")

    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x, k_dim)
    m_dim = x2d.shape[0]
    n_dim = codes.shape[0]
    if codes.ndim != 2 or codes.dtype != torch.uint8:
        raise ValueError(f"codes must be uint8[N, row_bytes], got {codes.dtype}{tuple(codes.shape)}")

    b_tot = (k_dim + 7) >> 3
    expected_bytes = (b_tot * (4 * k_level) + 7) >> 3
    if codes.shape[1] != expected_bytes:
        raise ValueError(f"codes width {codes.shape[1]} != ceil({b_tot}*{4*k_level}/8)={expected_bytes}")

    gb_eff = b_tot if (group_blocks <= 0 or group_blocks >= b_tot) else int(group_blocks)
    n_g = 0 if b_tot == 0 else (b_tot + gb_eff - 1) // gb_eff
    if scales.shape != (n_dim, n_g):
        raise ValueError(f"scales shape {tuple(scales.shape)} != ({n_dim}, {n_g})")

    dev = x2d.device
    cd = codes if (codes.device == dev and codes.is_contiguous()) else codes.to(device=dev).contiguous()
    sc, s_dt = _prep_scales(scales, dev)
    bi, b_dt = _prep_bias(bias, dev)
    if bi is not None and bi.shape != (n_dim,):
        raise ValueError(f"bias shape {tuple(bi.shape)} != ({n_dim},)")

    out = torch.empty((m_dim, n_dim), device=dev, dtype=orig_dtype)
    if m_dim == 0 or n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)

    lib, single_gpu = _get_lib_and_single_gpu(dev)
    bi_ptr = bi.data_ptr() if bi is not None else 0
    thresh = _chunk_m_threshold(orig_dtype)

    def _run(stream: int) -> None:
        if thresh > 0 and m_dim >= thresh and k_dim > 0:
            chunk_n = _compute_chunk_n(n_dim, k_dim, out.element_size())
            if chunk_n > 0:
                w_buf = _get_chunk_scratch(dev, orig_dtype, chunk_n, k_dim)
                for n0 in range(0, n_dim, chunk_n):
                    cn = min(chunk_n, n_dim - n0)
                    w_slice = w_buf[:cn]
                    rc = lib.kiri_e8_dequant_rows(
                        cd.data_ptr(), sc.data_ptr(), w_slice.data_ptr(),
                        n0, cn, n_dim, k_dim, k_level, gb_eff, x_dt, s_dt, stream,
                    )
                    _check_err(rc, "kiri_e8_dequant_rows")
                    out_slice = out[:, n0:n0 + cn]
                    if out_slice.stride(1) == 1:
                        torch.mm(x2d, w_slice.t(), out=out_slice)
                    else:
                        out_slice.copy_(torch.mm(x2d, w_slice.t()))
                    if bi is not None:
                        out_slice.add_(bi[n0:n0 + cn].to(orig_dtype))
                return
        rc = lib.kiri_e8_linear(
            x2d.data_ptr(), cd.data_ptr(), sc.data_ptr(), bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, k_level, gb_eff, x_dt, s_dt, b_dt, stream,
        )
        _check_err(rc, "kiri_e8_linear")

    if single_gpu:
        _run(torch.cuda.current_stream().cuda_stream)
    else:
        with torch.cuda.device(dev):
            _run(torch.cuda.current_stream(dev).cuda_stream)
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


def _prep_lrq_u(
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    device: torch.device,
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], int, int, int, int]:
    uw = u_weight if (u_weight.device == device and u_weight.is_contiguous()) else u_weight.to(device=device).contiguous()
    if u_mode == 2:
        us_dt = _X_DTYPE_MAP.get(uw.dtype)
        if us_dt is None:
            uw = uw.to(torch.float32).contiguous()
            us_dt = _DT_F32
        return uw, None, None, us_dt, _DT_F32, 1, rank
    if u_scales is None:
        raise ValueError("u_scales must be provided for quantized LRQ-U (u_mode in {0, 1})")
    us, us_dt = _prep_scales(u_scales, device)
    uz, uz_dt = _prep_zeros(u_zeros, device, bool(u_symmetric))
    sym_i = 1 if (u_symmetric or uz is None) else 0
    ug = rank if (u_group_size <= 0 or u_group_size >= rank) else int(u_group_size)
    return uw, us, uz, us_dt, uz_dt, sym_i, ug


def fwht_block(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    block_size: int,
    inverse: bool = False,
    n_head: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused zero-smem warp-shuffle block-FWHT on CUDA (`block_size in {16,32,64,128,256,512,1024}`)."""
    if not x.is_cuda:
        raise ValueError("cuda_backend.fwht_block expects CUDA tensor")
    x_dt = _X_DTYPE_MAP.get(x.dtype)
    if x_dt is None:
        raise ValueError(f"Unsupported dtype {x.dtype} for fwht_block")
    orig_shape = x.shape
    x2d = (x if x.is_contiguous() else x.contiguous()) if x.ndim == 2 else x.reshape(-1, orig_shape[-1]).contiguous()
    m_dim, k_in = x2d.shape
    eff_head = k_in if n_head is None else int(n_head)
    dev = x2d.device
    sg = (
        signs_i8
        if (signs_i8.device == dev and signs_i8.dtype == torch.int8 and signs_i8.is_contiguous())
        else signs_i8.to(device=dev, dtype=torch.int8).contiguous()
    )

    if out is None:
        y2d = torch.empty((m_dim, eff_head), device=dev, dtype=x2d.dtype)
        stride_out = eff_head
    else:
        if not out.is_cuda or out.dtype != x2d.dtype or out.ndim != 2 or out.shape[0] != m_dim or out.shape[1] < eff_head:
            raise ValueError("out must be a contiguous CUDA 2D tensor with shape (M, >=n_head) matching x dtype")
        if out.stride(1) != 1:
            raise ValueError("out must have stride(1) == 1")
        y2d = out
        stride_out = int(out.stride(0))

    if m_dim == 0 or eff_head == 0:
        return y2d if (out is not None or x.ndim == 2) else y2d.reshape(*orig_shape[:-1], eff_head)

    lib, single_gpu = _get_lib_and_single_gpu(dev)
    inv_i = 1 if inverse else 0
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_fwht_block(
            x2d.data_ptr(), sg.data_ptr(), y2d.data_ptr(),
            m_dim, k_in, stride_out, eff_head, int(block_size), inv_i, x_dt, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_fwht_block(
                x2d.data_ptr(), sg.data_ptr(), y2d.data_ptr(),
                m_dim, k_in, stride_out, eff_head, int(block_size), inv_i, x_dt, stream,
            )
    _check_err(rc, "kiri_fwht_block")
    if out is not None or x.ndim == 2:
        return y2d
    return y2d.reshape(*orig_shape[:-1], eff_head)


def lrq_u_add(
    y: torch.Tensor,
    h: torch.Tensor,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
    n_start: int = 0,
    chunk_n: Optional[int] = None,
) -> None:
    """In-place `y[:, n_start:n_start+chunk_n] += U(h) (+ bias)` on CUDA."""
    if not y.is_cuda or y.ndim != 2 or y.stride(1) != 1:
        raise ValueError("lrq_u_add expects a 2D CUDA tensor y with stride(1) == 1")
    m_dim, n_dim = y.shape
    cn = (n_dim - n_start) if chunk_n is None else int(chunk_n)
    if m_dim == 0 or cn <= 0:
        return
    dev = y.device
    x_dt = _X_DTYPE_MAP.get(y.dtype)
    if x_dt is None:
        raise ValueError(f"Unsupported y dtype {y.dtype}")
    h2d = h if (h.device == dev and h.dtype == y.dtype and h.is_contiguous()) else h.to(device=dev, dtype=y.dtype).contiguous()
    uw, us, uz, us_dt, uz_dt, sym_i, ug = _prep_lrq_u(
        u_weight, u_scales, u_zeros, dev, int(rank), int(u_mode), int(u_group_size), bool(u_symmetric)
    )
    bi, b_dt = _prep_bias(bias, dev)
    lib, single_gpu = _get_lib_and_single_gpu(dev)
    us_ptr = us.data_ptr() if us is not None else 0
    uz_ptr = uz.data_ptr() if uz is not None else 0
    bi_ptr = bi.data_ptr() if bi is not None else 0
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_lrq_u_add(
            h2d.data_ptr(), uw.data_ptr(), us_ptr, uz_ptr, bi_ptr, y.data_ptr(),
            m_dim, int(n_start), cn, n_dim, int(y.stride(0)), int(rank),
            int(u_mode), ug, sym_i, x_dt, us_dt, uz_dt, b_dt, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_lrq_u_add(
                h2d.data_ptr(), uw.data_ptr(), us_ptr, uz_ptr, bi_ptr, y.data_ptr(),
                m_dim, int(n_start), cn, n_dim, int(y.stride(0)), int(rank),
                int(u_mode), ug, sym_i, x_dt, us_dt, uz_dt, b_dt, stream,
            )
    _check_err(rc, "kiri_lrq_u_add")


def e8_lrq_linear(
    x_e8: torch.Tensor,
    h: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> torch.Tensor:
    """Fused E8 + LRQ-U + Bias linear on CUDA (single-pass M==1, L2-hot chunked large-M)."""
    k_dim = int(in_features)
    k_level = int(k)
    if k_level not in (2, 3, 4, 5, 6):
        raise ValueError(f"E8 ladder level k must be in {{2, 3, 4, 5, 6}}, got {k_level}")
    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x_e8, k_dim)
    m_dim = x2d.shape[0]
    n_dim = codes.shape[0]
    out = torch.empty((m_dim, n_dim), device=x2d.device, dtype=orig_dtype)
    if m_dim == 0 or n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)

    dev = x2d.device
    h2d = h if (h.device == dev and h.dtype == orig_dtype and h.is_contiguous()) else h.to(device=dev, dtype=orig_dtype).contiguous()
    cd = codes if (codes.device == dev and codes.is_contiguous()) else codes.to(device=dev).contiguous()
    sc, s_dt = _prep_scales(scales, dev)
    bi, b_dt = _prep_bias(bias, dev)
    uw, us, uz, us_dt, uz_dt, sym_i, ug = _prep_lrq_u(
        u_weight, u_scales, u_zeros, dev, int(rank), int(u_mode), int(u_group_size), bool(u_symmetric)
    )
    lib, single_gpu = _get_lib_and_single_gpu(dev)
    bi_ptr = bi.data_ptr() if bi is not None else 0
    us_ptr = us.data_ptr() if us is not None else 0
    uz_ptr = uz.data_ptr() if uz is not None else 0

    def _run_on_stream(stream: int) -> None:
        if m_dim == 1:
            rc = lib.kiri_e8_lrq_m1(
                x2d.data_ptr(), h2d.data_ptr(), cd.data_ptr(), sc.data_ptr(), bi_ptr,
                uw.data_ptr(), us_ptr, uz_ptr, out.data_ptr(),
                n_dim, k_dim, k_level, int(group_blocks),
                int(rank), int(u_mode), ug, sym_i,
                x_dt, s_dt, us_dt, uz_dt, b_dt, stream,
            )
            _check_err(rc, "kiri_e8_lrq_m1")
            return
        thresh = _chunk_m_threshold(orig_dtype)
        if thresh > 0 and m_dim >= thresh and k_dim > 0:
            chunk_n = _compute_chunk_n(n_dim, k_dim, out.element_size())
            if chunk_n > 0:
                w_buf = _get_chunk_scratch(dev, orig_dtype, chunk_n, k_dim)
                for n0 in range(0, n_dim, chunk_n):
                    cn = min(chunk_n, n_dim - n0)
                    w_slice = w_buf[:cn]
                    rc = lib.kiri_e8_dequant_rows(
                        cd.data_ptr(), sc.data_ptr(), w_slice.data_ptr(),
                        n0, cn, n_dim, k_dim, k_level, int(group_blocks), x_dt, s_dt, stream,
                    )
                    _check_err(rc, "kiri_e8_dequant_rows")
                    out_slice = out[:, n0:n0 + cn]
                    torch.mm(x2d, w_slice.t(), out=out_slice)
                    rc = lib.kiri_lrq_u_add(
                        h2d.data_ptr(), uw.data_ptr(), us_ptr, uz_ptr, bi_ptr, out.data_ptr(),
                        m_dim, n0, cn, n_dim, n_dim, int(rank),
                        int(u_mode), ug, sym_i, x_dt, us_dt, uz_dt, b_dt, stream,
                    )
                    _check_err(rc, "kiri_lrq_u_add")
                return
        rc = lib.kiri_e8_linear(
            x2d.data_ptr(), cd.data_ptr(), sc.data_ptr(), bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, k_level, int(group_blocks), x_dt, s_dt, b_dt, stream,
        )
        _check_err(rc, "kiri_e8_linear")
        rc = lib.kiri_lrq_u_add(
            h2d.data_ptr(), uw.data_ptr(), us_ptr, uz_ptr, 0, out.data_ptr(),
            m_dim, 0, n_dim, n_dim, n_dim, int(rank),
            int(u_mode), ug, sym_i, x_dt, us_dt, uz_dt, _DT_F32, stream,
        )
        _check_err(rc, "kiri_lrq_u_add")

    if single_gpu:
        _run_on_stream(torch.cuda.current_stream().cuda_stream)
    else:
        with torch.cuda.device(dev):
            _run_on_stream(torch.cuda.current_stream(dev).cuda_stream)
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


def _wx_lrq_linear(
    is_w4: bool,
    x_base: torch.Tensor,
    h: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> torch.Tensor:
    k_dim = int(in_features)
    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x_base, k_dim)
    m_dim = x2d.shape[0]
    n_dim = qweight.shape[0]
    out = torch.empty((m_dim, n_dim), device=x2d.device, dtype=orig_dtype)
    if m_dim == 0 or n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)

    dev = x2d.device
    h2d = h if (h.device == dev and h.dtype == orig_dtype and h.is_contiguous()) else h.to(device=dev, dtype=orig_dtype).contiguous()
    qw = qweight if (qweight.device == dev and qweight.is_contiguous()) else qweight.to(device=dev).contiguous()
    sc, s_dt = _prep_scales(scales, dev)
    zp, z_dt = _prep_zeros(zeros, dev, bool(symmetric))
    bi, b_dt = _prep_bias(bias, dev)
    uw, us, uz, us_dt, uz_dt, u_sym_i, ug = _prep_lrq_u(
        u_weight, u_scales, u_zeros, dev, int(rank), int(u_mode), int(u_group_size), bool(u_symmetric)
    )
    lib, single_gpu = _get_lib_and_single_gpu(dev)
    zp_ptr = zp.data_ptr() if zp is not None else 0
    bi_ptr = bi.data_ptr() if bi is not None else 0
    us_ptr = us.data_ptr() if us is not None else 0
    uz_ptr = uz.data_ptr() if uz is not None else 0
    sym_i = 1 if symmetric else 0
    deq_fn = lib.kiri_w4_dequant_rows if is_w4 else lib.kiri_w8_dequant_rows
    lin_fn = lib.kiri_w4_linear if is_w4 else lib.kiri_w8_linear
    deq_name = "kiri_w4_dequant_rows" if is_w4 else "kiri_w8_dequant_rows"
    lin_name = "kiri_w4_linear" if is_w4 else "kiri_w8_linear"

    def _run_on_stream(stream: int) -> None:
        thresh = _chunk_m_threshold(orig_dtype)
        if thresh > 0 and m_dim >= thresh and k_dim > 0:
            chunk_n = _compute_chunk_n(n_dim, k_dim, out.element_size())
            if chunk_n > 0:
                w_buf = _get_chunk_scratch(dev, orig_dtype, chunk_n, k_dim)
                for n0 in range(0, n_dim, chunk_n):
                    cn = min(chunk_n, n_dim - n0)
                    w_slice = w_buf[:cn]
                    rc = deq_fn(
                        qw.data_ptr(), sc.data_ptr(), zp_ptr, w_slice.data_ptr(),
                        n0, cn, n_dim, k_dim, int(group_size), sym_i, x_dt, s_dt, z_dt, stream,
                    )
                    _check_err(rc, deq_name)
                    out_slice = out[:, n0:n0 + cn]
                    torch.mm(x2d, w_slice.t(), out=out_slice)
                    rc = lib.kiri_lrq_u_add(
                        h2d.data_ptr(), uw.data_ptr(), us_ptr, uz_ptr, bi_ptr, out.data_ptr(),
                        m_dim, n0, cn, n_dim, n_dim, int(rank),
                        int(u_mode), ug, u_sym_i, x_dt, us_dt, uz_dt, b_dt, stream,
                    )
                    _check_err(rc, "kiri_lrq_u_add")
                return
        rc = lin_fn(
            x2d.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp_ptr, bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, int(group_size), sym_i, x_dt, s_dt, z_dt, b_dt, stream,
        )
        _check_err(rc, lin_name)
        rc = lib.kiri_lrq_u_add(
            h2d.data_ptr(), uw.data_ptr(), us_ptr, uz_ptr, 0, out.data_ptr(),
            m_dim, 0, n_dim, n_dim, n_dim, int(rank),
            int(u_mode), ug, u_sym_i, x_dt, us_dt, uz_dt, _DT_F32, stream,
        )
        _check_err(rc, "kiri_lrq_u_add")

    if single_gpu:
        _run_on_stream(torch.cuda.current_stream().cuda_stream)
    else:
        with torch.cuda.device(dev):
            _run_on_stream(torch.cuda.current_stream(dev).cuda_stream)
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


def w4_lrq_linear(
    x_base: torch.Tensor,
    h: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> torch.Tensor:
    return _wx_lrq_linear(
        True, x_base, h, qweight_packed, scales, zeros, bias, in_features, group_size, symmetric,
        u_weight, u_scales, u_zeros, rank, u_mode, u_group_size, u_symmetric,
    )


def w8_lrq_linear(
    x_base: torch.Tensor,
    h: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> torch.Tensor:
    return _wx_lrq_linear(
        False, x_base, h, qweight, scales, zeros, bias, in_features, group_size, symmetric,
        u_weight, u_scales, u_zeros, rank, u_mode, u_group_size, u_symmetric,
    )


def _fwht_fused_eligible(
    x: torch.Tensor,
    in_features: int,
    block_size: int,
    signs_i8: torch.Tensor,
) -> bool:
    if not x.is_cuda or x.dtype not in _X_DTYPE_MAP:
        return False
    if in_features <= 0 or in_features > _FWHT_FUSED_MAX_K:
        return False
    if block_size not in _FWHT_FUSED_BLOCK_SIZES or (in_features % block_size) != 0:
        return False
    if x.ndim < 1 or x.shape[-1] != in_features:
        return False
    m_dim = x.shape[0] if x.ndim == 2 else (x.numel() // in_features)
    if m_dim < 1 or m_dim > _FWHT_FUSED_MAX_M:
        return False
    if signs_i8.dtype != torch.int8 or signs_i8.numel() < in_features:
        return False
    return True


def fwht_e8_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
    block_size: int,
) -> Optional[torch.Tensor]:
    """Single-kernel fused FWHT -> E8 Voronoi ladder linear (`M in [1..4]`, `K <= 8192`)."""
    k_dim = int(in_features)
    bs = int(block_size)
    k_level = int(k)
    if k_level not in (2, 3, 4, 5, 6) or not _fwht_fused_eligible(x, k_dim, bs, signs_i8):
        return None

    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x, k_dim)
    m_dim = x2d.shape[0]
    n_dim = codes.shape[0]
    dev = x2d.device
    out = torch.empty((m_dim, n_dim), device=dev, dtype=orig_dtype)
    if n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)
    sg = signs_i8 if (signs_i8.device == dev and signs_i8.is_contiguous()) else signs_i8.to(device=dev).contiguous()
    cd = codes if (codes.device == dev and codes.is_contiguous()) else codes.to(device=dev).contiguous()
    sc, s_dt = _prep_scales(scales, dev)
    bi, b_dt = _prep_bias(bias, dev)
    bi_ptr = bi.data_ptr() if bi is not None else 0
    lib, single_gpu = _get_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_fwht_e8_linear(
            x2d.data_ptr(), sg.data_ptr(), cd.data_ptr(), sc.data_ptr(), bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, k_level, int(group_blocks), bs, x_dt, s_dt, b_dt, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_fwht_e8_linear(
                x2d.data_ptr(), sg.data_ptr(), cd.data_ptr(), sc.data_ptr(), bi_ptr, out.data_ptr(),
                m_dim, n_dim, k_dim, k_level, int(group_blocks), bs, x_dt, s_dt, b_dt, stream,
            )
    if rc == -3:
        return None
    _check_err(rc, "kiri_fwht_e8_linear")
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


def fwht_e8_lrq_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    h: torch.Tensor,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
    block_size: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> Optional[torch.Tensor]:
    """Single-kernel fused FWHT -> E8 + LRQ-U + Bias linear (`M in [1..4]`, `K <= 8192`, `R <= 512`)."""
    k_dim = int(in_features)
    bs = int(block_size)
    k_level = int(k)
    um = int(u_mode)
    if k_level not in (2, 3, 4, 5, 6) or um not in (0, 1, 2):
        return None
    if not _fwht_fused_eligible(x, k_dim, bs, signs_i8):
        return None
    if h.ndim < 1:
        return None
    rank = int(h.shape[-1])
    if rank < 1 or rank > _FWHT_FUSED_MAX_R:
        return None

    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x, k_dim)
    m_dim = x2d.shape[0]
    n_dim = codes.shape[0]
    if h.numel() != m_dim * rank:
        return None
    dev = x2d.device
    out = torch.empty((m_dim, n_dim), device=dev, dtype=orig_dtype)
    if n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)
    sg = signs_i8 if (signs_i8.device == dev and signs_i8.is_contiguous()) else signs_i8.to(device=dev).contiguous()
    cd = codes if (codes.device == dev and codes.is_contiguous()) else codes.to(device=dev).contiguous()
    h2d = (
        h
        if (h.device == dev and h.dtype == orig_dtype and h.is_contiguous())
        else h.to(device=dev, dtype=orig_dtype).reshape(m_dim, rank).contiguous()
    )
    sc, s_dt = _prep_scales(scales, dev)
    bi, b_dt = _prep_bias(bias, dev)
    uw, us, uz, us_dt, uz_dt, sym_i, ug = _prep_lrq_u(
        u_weight, u_scales, u_zeros, dev, rank, um, int(u_group_size), bool(u_symmetric)
    )
    us_ptr = us.data_ptr() if us is not None else 0
    uz_ptr = uz.data_ptr() if uz is not None else 0
    bi_ptr = bi.data_ptr() if bi is not None else 0
    lib, single_gpu = _get_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_fwht_e8_lrq_linear(
            x2d.data_ptr(), sg.data_ptr(), cd.data_ptr(), sc.data_ptr(),
            h2d.data_ptr(), uw.data_ptr(), us_ptr, uz_ptr, bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, rank, k_level, int(group_blocks), bs, um, ug, sym_i,
            x_dt, s_dt, us_dt, uz_dt, b_dt, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_fwht_e8_lrq_linear(
                x2d.data_ptr(), sg.data_ptr(), cd.data_ptr(), sc.data_ptr(),
                h2d.data_ptr(), uw.data_ptr(), us_ptr, uz_ptr, bi_ptr, out.data_ptr(),
                m_dim, n_dim, k_dim, rank, k_level, int(group_blocks), bs, um, ug, sym_i,
                x_dt, s_dt, us_dt, uz_dt, b_dt, stream,
            )
    if rc == -3:
        return None
    _check_err(rc, "kiri_fwht_e8_lrq_linear")
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


def fwht_w4_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    block_size: int,
) -> Optional[torch.Tensor]:
    """Single-kernel fused FWHT -> INT4 linear (`M in [1..4]`, `K <= 8192`)."""
    k_dim = int(in_features)
    bs = int(block_size)
    if not _fwht_fused_eligible(x, k_dim, bs, signs_i8):
        return None
    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x, k_dim)
    m_dim = x2d.shape[0]
    n_dim = qweight_packed.shape[0]
    if qweight_packed.ndim != 2 or qweight_packed.dtype != torch.uint8 or qweight_packed.shape[1] != ((k_dim + 1) >> 1):
        return None
    dev = x2d.device
    out = torch.empty((m_dim, n_dim), device=dev, dtype=orig_dtype)
    if n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)
    sg = signs_i8 if (signs_i8.device == dev and signs_i8.is_contiguous()) else signs_i8.to(device=dev).contiguous()
    qw = qweight_packed if (qweight_packed.device == dev and qweight_packed.is_contiguous()) else qweight_packed.to(device=dev).contiguous()
    sc, s_dt = _prep_scales(scales, dev)
    zp, z_dt = _prep_zeros(zeros, dev, bool(symmetric))
    bi, b_dt = _prep_bias(bias, dev)
    zp_ptr = zp.data_ptr() if zp is not None else 0
    bi_ptr = bi.data_ptr() if bi is not None else 0
    sym_i = 1 if symmetric else 0
    lib, single_gpu = _get_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_fwht_w4_linear(
            x2d.data_ptr(), sg.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp_ptr, bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, int(group_size), sym_i, bs, x_dt, s_dt, z_dt, b_dt, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_fwht_w4_linear(
                x2d.data_ptr(), sg.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp_ptr, bi_ptr, out.data_ptr(),
                m_dim, n_dim, k_dim, int(group_size), sym_i, bs, x_dt, s_dt, z_dt, b_dt, stream,
            )
    if rc == -3:
        return None
    _check_err(rc, "kiri_fwht_w4_linear")
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


def fwht_w8_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    block_size: int,
) -> Optional[torch.Tensor]:
    """Single-kernel fused FWHT -> INT8 linear (`M in [1..4]`, `K <= 8192`)."""
    k_dim = int(in_features)
    bs = int(block_size)
    if not _fwht_fused_eligible(x, k_dim, bs, signs_i8):
        return None
    x2d, orig_shape, orig_dtype, x_dt = _prep_x(x, k_dim)
    m_dim = x2d.shape[0]
    n_dim = qweight.shape[0]
    if qweight.ndim != 2 or qweight.dtype != torch.int8 or qweight.shape[1] != k_dim:
        return None
    dev = x2d.device
    out = torch.empty((m_dim, n_dim), device=dev, dtype=orig_dtype)
    if n_dim == 0:
        return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)
    sg = signs_i8 if (signs_i8.device == dev and signs_i8.is_contiguous()) else signs_i8.to(device=dev).contiguous()
    qw = qweight if (qweight.device == dev and qweight.is_contiguous()) else qweight.to(device=dev).contiguous()
    sc, s_dt = _prep_scales(scales, dev)
    zp, z_dt = _prep_zeros(zeros, dev, bool(symmetric))
    bi, b_dt = _prep_bias(bias, dev)
    zp_ptr = zp.data_ptr() if zp is not None else 0
    bi_ptr = bi.data_ptr() if bi is not None else 0
    sym_i = 1 if symmetric else 0
    lib, single_gpu = _get_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_fwht_w8_linear(
            x2d.data_ptr(), sg.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp_ptr, bi_ptr, out.data_ptr(),
            m_dim, n_dim, k_dim, int(group_size), sym_i, bs, x_dt, s_dt, z_dt, b_dt, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_fwht_w8_linear(
                x2d.data_ptr(), sg.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp_ptr, bi_ptr, out.data_ptr(),
                m_dim, n_dim, k_dim, int(group_size), sym_i, bs, x_dt, s_dt, z_dt, b_dt, stream,
            )
    if rc == -3:
        return None
    _check_err(rc, "kiri_fwht_w8_linear")
    return out if orig_shape is None else out.reshape(*orig_shape[:-1], n_dim)


__all__ = [
    "is_available",
    "cpp_std",
    "get_library_path",
    "init_e8_tables",
    "w4_linear",
    "w8_linear",
    "e8_linear",
    "fwht_block",
    "lrq_u_add",
    "e8_lrq_linear",
    "w4_lrq_linear",
    "w8_lrq_linear",
    "fwht_e8_linear",
    "fwht_e8_lrq_linear",
    "fwht_w4_linear",
    "fwht_w8_linear",
]
