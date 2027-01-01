"""C++20/C++17 SIMD CPU Backend for `kiri_runtime` fused zero-materialization kernels.

Loads the prebuilt `libkiri_runtime.{dylib,so,dll}` when present, or falls back to
compiling `core/kiri_cpu_kernels.cpp` into a SHA256-cached shared library under
`~/.cache/kiri_runtime_kernels/`.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import tempfile
import threading
from operator import index
from pathlib import Path
from typing import Optional

import torch

from kiri_runtime.kernels import _build

_DT_NONE = -1
_DT_F32 = 0
_DT_F16 = 1
_DT_BF16 = 2
_DT_I8 = 3

_TORCH_TO_DT = {
    torch.float32: _DT_F32,
    torch.float16: _DT_F16,
    torch.bfloat16: _DT_BF16,
    torch.int8: _DT_I8,
}

_VALID_FWHT_BLOCK_SIZES = (16, 32, 64, 128, 256, 512, 1024)

_CORE_DIR = _build.core_dir()
_COMMON_HDR = _CORE_DIR / "kiri_common.hpp"
_RUNTIME_HDR = _CORE_DIR.parent / "include" / "kiri_runtime.h"
_SRC_PATH = _CORE_DIR / "kiri_cpu_kernels.cpp"

_LOAD_LOCK = threading.Lock()
_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None
_CPP_STD: Optional[str] = None
_LOAD_ATTEMPTED: bool = False
_LOAD_ERROR: Optional[str] = None


def _cpu_features() -> frozenset[str]:
    """OS-enabled features detected by NumPy. Unknown platforms use the baseline."""
    try:
        try:
            from numpy._core._multiarray_umath import __cpu_features__
        except ImportError:  # NumPy 1.x
            from numpy.core._multiarray_umath import __cpu_features__
    except ImportError:
        return frozenset()
    return frozenset(key for key, enabled in __cpu_features__.items() if enabled)


def _candidate_flag_sets(std: str, features: Optional[frozenset[str]] = None) -> list[list[str]]:
    base = ["-O3", f"-std={std}", "-shared", "-fPIC", "-pthread", "-DKIRI_RUNTIME_BUILD_SHARED=1",
            f"-I{_CORE_DIR}", f"-I{_RUNTIME_HDR.parent}"]
    # Never let a shared cache inherit implicit native architecture flags.
    # AArch64 already has NEON. FP16 arithmetic is not universally available.
    if features is None:
        features = _cpu_features()
    if (platform.machine().lower() in ("x86_64", "amd64")
            and os.environ.get("KIRI_ENABLE_AVX2", "").strip().lower() not in ("0", "false", "no", "off")
            and {"AVX", "AVX2", "FMA3", "F16C"} <= features):
        return [base + ["-mavx2", "-mfma", "-mf16c"], base]
    return [base]


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.kiri_cpu_init.argtypes = []
    lib.kiri_cpu_init.restype = None

    lib.kiri_cpu_num_threads.argtypes = []
    lib.kiri_cpu_num_threads.restype = ctypes.c_int

    lib.kiri_cpu_set_num_threads.argtypes = [ctypes.c_int]
    lib.kiri_cpu_set_num_threads.restype = None

    lib.kiri_cpu_w4_linear.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        ctypes.c_void_p, ctypes.c_int,             # x, x_dtype
        ctypes.c_void_p,                           # qweight_packed
        ctypes.c_void_p, ctypes.c_int,             # scales, s_dtype
        ctypes.c_void_p, ctypes.c_int,             # zeros, z_dtype
        ctypes.c_void_p, ctypes.c_int,             # bias, b_dtype
        ctypes.c_void_p,                           # out
        ctypes.c_int, ctypes.c_int,                # group_size, symmetric
    ]
    lib.kiri_cpu_w4_linear.restype = ctypes.c_int

    lib.kiri_cpu_w8_linear.argtypes = lib.kiri_cpu_w4_linear.argtypes
    lib.kiri_cpu_w8_linear.restype = ctypes.c_int

    lib.kiri_cpu_e8_linear.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        ctypes.c_void_p, ctypes.c_int,             # x, x_dtype
        ctypes.c_void_p,                           # codes
        ctypes.c_void_p, ctypes.c_int,             # scales, s_dtype
        ctypes.c_void_p, ctypes.c_int,             # bias, b_dtype
        ctypes.c_void_p,                           # out
        ctypes.c_int, ctypes.c_int,                # k, group_blocks
    ]
    lib.kiri_cpu_e8_linear.restype = ctypes.c_int

    lib.kiri_cpu_e8_dequant_rows.argtypes = [
        ctypes.c_void_p,                           # codes
        ctypes.c_void_p, ctypes.c_int,             # scales, s_dtype
        ctypes.c_void_p,                           # dst_f32
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n_start, chunk_n, N, K
        ctypes.c_int, ctypes.c_int,                # k_level, group_blocks
    ]
    lib.kiri_cpu_e8_dequant_rows.restype = ctypes.c_int

    lib.kiri_cpu_fwht_block.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # x, signs, y
        ctypes.c_int, ctypes.c_int, ctypes.c_int,           # M, stride_in, stride_out
        ctypes.c_int, ctypes.c_int, ctypes.c_int,           # n_head, block_size, inverse
        ctypes.c_int,                                       # x_dtype
    ]
    lib.kiri_cpu_fwht_block.restype = ctypes.c_int

    if hasattr(lib, "kiri_cpu_fwht_e8_linear"):
        lib.kiri_cpu_fwht_e8_linear.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
            ctypes.c_void_p, ctypes.c_int,             # x, x_dtype
            ctypes.c_void_p, ctypes.c_int,             # fwht_signs, fwht_block_size
            ctypes.c_void_p,                           # codes
            ctypes.c_void_p, ctypes.c_int,             # scales, s_dtype
            ctypes.c_void_p, ctypes.c_int,             # bias, b_dtype
            ctypes.c_void_p,                           # out
            ctypes.c_int, ctypes.c_int,                # k_level, group_blocks
        ]
        lib.kiri_cpu_fwht_e8_linear.restype = ctypes.c_int

    if hasattr(lib, "kiri_cpu_trellis_dequant_rows"):
        lib.kiri_cpu_trellis_dequant_rows.argtypes = [
            ctypes.c_void_p,                           # codes
            ctypes.c_void_p, ctypes.c_int,             # scales, s_dtype
            ctypes.c_void_p, ctypes.c_int,             # scale_row, sr_dtype
            ctypes.c_void_p,                           # dst_f32
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # n_start, chunk_n, N, K
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # L, k_bits, tile_n, group_size
            ctypes.c_int, ctypes.c_uint32,             # codebook_mode, seed
        ]
        lib.kiri_cpu_trellis_dequant_rows.restype = ctypes.c_int

    if hasattr(lib, "kiri_cpu_trellis_linear"):
        lib.kiri_cpu_trellis_linear.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
            ctypes.c_void_p, ctypes.c_int,             # x, x_dtype
            ctypes.c_void_p,                           # codes
            ctypes.c_void_p, ctypes.c_int,             # scales, s_dtype
            ctypes.c_void_p, ctypes.c_int,             # scale_row, sr_dtype
            ctypes.c_void_p, ctypes.c_int,             # bias, b_dtype
            ctypes.c_void_p,                           # out
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # L, k_bits, tile_n, group_size
            ctypes.c_int, ctypes.c_uint32,             # codebook_mode, seed
        ]
        lib.kiri_cpu_trellis_linear.restype = ctypes.c_int

    if hasattr(lib, "kiri_cpu_fwht_trellis_linear"):
        lib.kiri_cpu_fwht_trellis_linear.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
            ctypes.c_void_p, ctypes.c_int,             # x, x_dtype
            ctypes.c_void_p, ctypes.c_int,             # fwht_signs, fwht_block_size
            ctypes.c_void_p,                           # codes
            ctypes.c_void_p, ctypes.c_int,             # scales, s_dtype
            ctypes.c_void_p, ctypes.c_int,             # scale_row, sr_dtype
            ctypes.c_void_p, ctypes.c_int,             # bias, b_dtype
            ctypes.c_void_p,                           # out
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # L, k_bits, tile_n, group_size
            ctypes.c_int, ctypes.c_uint32,             # codebook_mode, seed
        ]
        lib.kiri_cpu_fwht_trellis_linear.restype = ctypes.c_int


def _build_and_load() -> Optional[ctypes.CDLL]:
    global _LIB, _LIB_PATH, _CPP_STD, _LOAD_ATTEMPTED, _LOAD_ERROR
    with _LOAD_LOCK:
        if _LOAD_ATTEMPTED:
            return _LIB
        _LOAD_ATTEMPTED = True

        # 1. Prefer prebuilt libkiri_runtime.{dylib,so} if available
        prebuilt = _build.find_native_runtime_lib()
        if prebuilt is not None:
            try:
                lib = ctypes.CDLL(str(prebuilt))
                _bind_signatures(lib)
                _LIB = lib
                _LIB_PATH = prebuilt
                _CPP_STD = "c++20"
                _LOAD_ERROR = None
                return _LIB
            except Exception as exc:
                _LOAD_ERROR = f"Failed to load prebuilt {prebuilt}: {exc}"

        # 2. Fall back to JIT-compiling core/kiri_cpu_kernels.cpp
        hash_inputs = [_COMMON_HDR, _RUNTIME_HDR, _CORE_DIR / "kiri_e8_decode.hpp", _CORE_DIR / "kiri_trellis_decode.hpp", _SRC_PATH]
        if not all(p.is_file() for p in hash_inputs):
            _LOAD_ERROR = f"Missing C++ core sources in {_CORE_DIR}"
            return None
        cxx = _build.find_cxx()
        if not cxx:
            _LOAD_ERROR = "No C++ compiler found (clang++/g++)"
            return None

        std = _build.detect_cpp_std(cxx)
        cid = _build.compiler_id(cxx)
        cache_dir = _build.cache_dir()
        ext = {"Darwin": ".dylib", "Windows": ".dll"}.get(platform.system(), ".so")
        features = _cpu_features()
        target = [platform.system(), platform.machine().lower(), *sorted(features)]

        last_err = ""
        for flags in _candidate_flag_sets(std, features):
            digest = _build.hash_files(hash_inputs, [cxx, cid, *target, *flags])
            so_path = cache_dir / f"kiri_cpu_{digest}{ext}"
            if not so_path.is_file():
                fd, tmp_name = tempfile.mkstemp(
                    prefix="kiri_cpu_tmp_", suffix=ext, dir=str(cache_dir)
                )
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    cmd = [cxx, *flags, str(_SRC_PATH), "-o", str(tmp_path)]
                    proc = subprocess.run(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=60,
                    )
                    if proc.returncode != 0:
                        last_err = proc.stderr.strip() or proc.stdout.strip()
                        tmp_path.unlink(missing_ok=True)
                        continue
                    os.replace(tmp_path, so_path)
                except Exception as exc:
                    tmp_path.unlink(missing_ok=True)
                    last_err = str(exc)
                    continue

            try:
                lib = ctypes.CDLL(str(so_path))
                _bind_signatures(lib)
                _LIB = lib
                _LIB_PATH = so_path
                _CPP_STD = std
                _LOAD_ERROR = None
                return _LIB
            except Exception as exc:
                last_err = str(exc)
                continue

        _CPP_STD = std
        _LOAD_ERROR = last_err or "Failed to compile/load kiri_cpu_kernels"
        return None


def _get_lib() -> ctypes.CDLL:
    lib = _LIB
    if lib is None:
        lib = _build_and_load()
    if lib is None:
        raise RuntimeError(f"kiri_runtime CPU SIMD backend unavailable: {_LOAD_ERROR}")
    return lib


def is_available() -> bool:
    return (_LIB if _LIB is not None else _build_and_load()) is not None


def cpp_std() -> str:
    if _CPP_STD is not None:
        return _CPP_STD
    if not _LOAD_ATTEMPTED:
        _build_and_load()
        if _CPP_STD is not None:
            return _CPP_STD
    return _build.detect_cpp_std(_build.find_cxx())


def get_library_path() -> Optional[Path]:
    if _LIB is None:
        _build_and_load()
    return _LIB_PATH


def _ensure_cpu_contig(t: torch.Tensor) -> torch.Tensor:
    if t.device.type != "cpu":
        raise ValueError(f"Expected CPU tensor, got device={t.device}")
    return t if t.is_contiguous() else t.contiguous()


def _dtype_code(dt: torch.dtype, allow_i8: bool = False) -> int:
    code = _TORCH_TO_DT.get(dt)
    if code is None or (code == _DT_I8 and not allow_i8):
        raise TypeError(f"Unsupported tensor dtype for CPU kernel: {dt}")
    return code


def _check_linear_buffers(
    x, packed, scales, bias, width, group, *, bits=None, zeros=None, level=None,
):
    if x.ndim < 1 or not 0 < width <= 0x1FFFFFFF or x.shape[-1] != width:
        raise ValueError("Invalid kernel input width")
    if packed.ndim != 2 or not 0 <= group <= 0x7FFFFFFF:
        raise ValueError("Expected a weight matrix and a nonnegative int group size")
    n = packed.shape[0]
    if max(x.numel(), n * (x.numel() // width), n * width) > 0x7FFFFFFF:
        raise ValueError("Matrix size exceeds the C kernel index range")
    if level is not None:
        if not 2 <= level <= 6:
            raise ValueError("E8 level must be in [2, 6]")
        units = (width + 7) // 8
        row_bytes = (units * 4 * level + 7) // 8
        expected_dtype = torch.uint8
    else:
        units = width
        row_bytes = (width + 1) // 2 if bits == 4 else width
        expected_dtype = torch.uint8 if bits == 4 else torch.int8
    if packed.dtype != expected_dtype or packed.shape[1] != row_bytes:
        raise ValueError(f"Expected {expected_dtype} packed rows of width {row_bytes}")
    groups = (units + group - 1) // group if group else 1
    for label, value in (("scales", scales), ("zeros", zeros)):
        if label == "zeros" and value is None:
            continue
        if value is None or not (value.shape == (n, groups) or (groups == 1 and value.shape == (n,))):
            raise ValueError(f"{label} must have shape ({n}, {groups})")
        if value.device.type != "cpu":
            raise ValueError(f"{label} must reside on CPU")
        _dtype_code(value.dtype, allow_i8=label == "zeros")
    if bias is not None and (bias.shape != (n,) or bias.device.type != "cpu"):
        raise ValueError(f"bias must be a CPU vector of length {n}")
    if bias is not None:
        _dtype_code(bias.dtype)


def _check_fwht(x, signs, block_size, head):
    if (x.ndim < 1 or not 0 < head <= x.shape[-1] <= 0x7FFFFFFF or x.numel() > 0x7FFFFFFF
            or block_size not in _VALID_FWHT_BLOCK_SIZES or head % block_size):
        raise ValueError("Invalid FWHT input, head width, or block size")
    if signs.dtype != torch.int8 or signs.device.type != "cpu" or signs.numel() < head:
        raise ValueError("FWHT requires one int8 CPU sign per transformed column")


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
    in_features, group_size = index(in_features), index(group_size)
    _check_linear_buffers(x, qweight_packed, scales, bias, in_features, group_size, bits=4, zeros=zeros)
    lib = _get_lib()
    x_c = _ensure_cpu_contig(x)
    qp_c = _ensure_cpu_contig(qweight_packed)
    sc_c = _ensure_cpu_contig(scales)
    x_dt = _dtype_code(x_c.dtype, allow_i8=False)
    s_dt = _dtype_code(sc_c.dtype, allow_i8=False)

    orig_shape = x_c.shape
    K = in_features
    if orig_shape[-1] != K:
        raise ValueError(f"x last dim {orig_shape[-1]} != in_features {K}")
    N = int(qp_c.shape[0])
    x_2d = x_c.reshape(-1, K)
    M = int(x_2d.shape[0])
    out = torch.empty((*orig_shape[:-1], N), dtype=x_c.dtype, device="cpu")
    if M == 0 or N == 0:
        return out

    use_sym = bool(symmetric) or (zeros is None)
    if use_sym:
        zp_ptr, z_dt = None, _DT_NONE
    else:
        zp_c = _ensure_cpu_contig(zeros)
        zp_ptr, z_dt = zp_c.data_ptr(), _dtype_code(zp_c.dtype, allow_i8=True)

    if bias is None:
        b_ptr, b_dt = None, _DT_NONE
    else:
        b_c = _ensure_cpu_contig(bias)
        b_ptr, b_dt = b_c.data_ptr(), _dtype_code(b_c.dtype, allow_i8=False)

    rc = lib.kiri_cpu_w4_linear(
        M, N, K,
        x_2d.data_ptr(), x_dt,
        qp_c.data_ptr(),
        sc_c.data_ptr(), s_dt,
        zp_ptr, z_dt,
        b_ptr, b_dt,
        out.data_ptr(),
        group_size, 1 if use_sym else 0,
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_w4_linear failed with error code {rc}")
    return out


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
    in_features, group_size = index(in_features), index(group_size)
    _check_linear_buffers(x, qweight, scales, bias, in_features, group_size, bits=8, zeros=zeros)
    lib = _get_lib()
    x_c = _ensure_cpu_contig(x)
    qw_c = _ensure_cpu_contig(qweight)
    sc_c = _ensure_cpu_contig(scales)
    x_dt = _dtype_code(x_c.dtype, allow_i8=False)
    s_dt = _dtype_code(sc_c.dtype, allow_i8=False)

    orig_shape = x_c.shape
    K = in_features
    if orig_shape[-1] != K:
        raise ValueError(f"x last dim {orig_shape[-1]} != in_features {K}")
    N = int(qw_c.shape[0])
    x_2d = x_c.reshape(-1, K)
    M = int(x_2d.shape[0])
    out = torch.empty((*orig_shape[:-1], N), dtype=x_c.dtype, device="cpu")
    if M == 0 or N == 0:
        return out

    use_sym = bool(symmetric) or (zeros is None)
    if bias is None:
        b_ptr, b_dt = None, _DT_NONE
    else:
        b_c = _ensure_cpu_contig(bias)
        b_ptr, b_dt = b_c.data_ptr(), _dtype_code(b_c.dtype, allow_i8=False)

    if use_sym:
        z_ptr, z_dt = None, _DT_NONE
    else:
        zp = _ensure_cpu_contig(zeros)
        z_ptr, z_dt = zp.data_ptr(), _dtype_code(zp.dtype, allow_i8=True)

    rc = lib.kiri_cpu_w8_linear(
        M, N, K, x_2d.data_ptr(), x_dt, qw_c.data_ptr(), sc_c.data_ptr(), s_dt,
        z_ptr, z_dt, b_ptr, b_dt, out.data_ptr(), group_size, 1 if use_sym else 0,
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_w8_linear failed with error code {rc}")
    return out


_E8_SCRATCH_TLS = threading.local()


def _get_e8_chunk_scratch(chunk_n: int, k_dim: int) -> torch.Tensor:
    need = int(chunk_n) * int(k_dim)
    buf = getattr(_E8_SCRATCH_TLS, "buf", None)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=torch.float32, device="cpu")
        _E8_SCRATCH_TLS.buf = buf
    return buf[:need].view(chunk_n, k_dim)


def e8_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
) -> torch.Tensor:
    in_features, group_blocks, k = index(in_features), index(group_blocks), index(k)
    _check_linear_buffers(x, codes, scales, bias, in_features, group_blocks, level=k)
    lib = _get_lib()
    x_c = _ensure_cpu_contig(x)
    c_c = _ensure_cpu_contig(codes)
    sc_c = _ensure_cpu_contig(scales)
    x_dt = _dtype_code(x_c.dtype, allow_i8=False)
    s_dt = _dtype_code(sc_c.dtype, allow_i8=False)

    orig_shape = x_c.shape
    K = in_features
    if orig_shape[-1] != K:
        raise ValueError(f"x last dim {orig_shape[-1]} != in_features {K}")
    N = int(c_c.shape[0])
    x_2d = x_c.reshape(-1, K)
    M = int(x_2d.shape[0])
    out = torch.empty((*orig_shape[:-1], N), dtype=x_c.dtype, device="cpu")
    if M == 0 or N == 0:
        return out

    # Large-M BLAS-3 hybrid path: L2-hot chunked SIMD dequant -> AMX/MKL/OpenBLAS GEMM
    if M >= 16 and N >= 32 and K >= 64:
        with torch.no_grad():
            target_rows = max(32, ((524288 // K) // 16) * 16)
            chunk_n = min(N, target_rows)
            w_chunk = _get_e8_chunk_scratch(chunk_n, K)
            x_d = x_2d.detach()
            x_f32 = x_d if x_d.dtype == torch.float32 else x_d.float().contiguous()
            out_f32 = out.reshape(M, N) if x_d.dtype == torch.float32 else torch.empty((M, N), dtype=torch.float32)
            b_f32 = None
            if bias is not None:
                b_c = _ensure_cpu_contig(bias.detach())
                b_f32 = b_c if b_c.dtype == torch.float32 else b_c.float()
            for n0 in range(0, N, chunk_n):
                cn = min(chunk_n, N - n0)
                w_slice = w_chunk[:cn]
                rc = lib.kiri_cpu_e8_dequant_rows(
                    c_c.data_ptr(),
                    sc_c.data_ptr(), s_dt,
                    w_slice.data_ptr(),
                    n0, cn, N, K,
                    k, group_blocks,
                )
                if rc != 0:
                    raise RuntimeError(f"kiri_cpu_e8_dequant_rows failed with error code {rc}")
                out_slice = out_f32 if (n0 == 0 and cn == N) else out_f32[:, n0:n0 + cn]
                if b_f32 is not None:
                    b_slice = b_f32 if (n0 == 0 and cn == N) else b_f32[n0:n0 + cn]
                    torch.addmm(b_slice, x_f32, w_slice.t(), out=out_slice)
                else:
                    torch.mm(x_f32, w_slice.t(), out=out_slice)
            if x_d.dtype != torch.float32:
                out.reshape(M, N).copy_(out_f32)
        return out

    if bias is None:
        b_ptr, b_dt = None, _DT_NONE
    else:
        b_c = _ensure_cpu_contig(bias)
        b_ptr, b_dt = b_c.data_ptr(), _dtype_code(b_c.dtype, allow_i8=False)

    rc = lib.kiri_cpu_e8_linear(
        M, N, K,
        x_2d.data_ptr(), x_dt,
        c_c.data_ptr(),
        sc_c.data_ptr(), s_dt,
        b_ptr, b_dt,
        out.data_ptr(),
        k, group_blocks,
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_e8_linear failed with error code {rc}")
    return out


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
    in_features, group_blocks, k = index(in_features), index(group_blocks), index(k)
    _check_linear_buffers(x, codes, scales, bias, in_features, group_blocks, level=k)
    block_size = index(block_size)
    _check_fwht(x, signs_i8, block_size, in_features)
    lib = _get_lib()
    if not hasattr(lib, "kiri_cpu_fwht_e8_linear"):
        return None
    x_c = _ensure_cpu_contig(x)
    sg_c = signs_i8 if (signs_i8.device.type == "cpu" and signs_i8.dtype == torch.int8 and signs_i8.is_contiguous()) else signs_i8.to(device="cpu", dtype=torch.int8).contiguous()
    c_c = _ensure_cpu_contig(codes)
    sc_c = _ensure_cpu_contig(scales)
    x_dt = _dtype_code(x_c.dtype, allow_i8=False)
    s_dt = _dtype_code(sc_c.dtype, allow_i8=False)

    orig_shape = x_c.shape
    K = in_features
    N = int(c_c.shape[0])
    x_2d = x_c.reshape(-1, K)
    M = int(x_2d.shape[0])
    out = torch.empty((*orig_shape[:-1], N), dtype=x_c.dtype, device="cpu")
    if M == 0 or N == 0:
        return out

    if bias is None:
        b_ptr, b_dt = None, _DT_NONE
    else:
        b_c = _ensure_cpu_contig(bias)
        b_ptr, b_dt = b_c.data_ptr(), _dtype_code(b_c.dtype, allow_i8=False)

    rc = lib.kiri_cpu_fwht_e8_linear(
        M, N, K,
        x_2d.data_ptr(), x_dt,
        sg_c.data_ptr(), block_size,
        c_c.data_ptr(),
        sc_c.data_ptr(), s_dt,
        b_ptr, b_dt,
        out.data_ptr(),
        k, group_blocks,
    )
    if rc != 0:
        return None
    return out


def fwht_block(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    block_size: int,
    inverse: bool = False,
    n_head: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    bs = index(block_size)
    if n_head is not None:
        n_head = index(n_head)
    if bs not in _VALID_FWHT_BLOCK_SIZES:
        raise ValueError(f"Unsupported block_size={bs} for cpu_backend.fwht_block")

    _check_fwht(x, signs_i8, bs, n_head if n_head is not None else (x.shape[-1] if x.ndim else 0))
    lib = _get_lib()
    x_c = _ensure_cpu_contig(x)
    if signs_i8.device.type == "cpu" and signs_i8.dtype == torch.int8 and signs_i8.is_contiguous():
        sg_c = signs_i8
    else:
        sg_c = signs_i8.to(device="cpu", dtype=torch.int8).contiguous()
    x_dt = _dtype_code(x_c.dtype, allow_i8=False)

    orig_shape = x_c.shape
    x2d = x_c if x_c.ndim == 2 else x_c.reshape(-1, orig_shape[-1]).contiguous()
    M, k_in = int(x2d.shape[0]), int(x2d.shape[1])
    eff_head = k_in if n_head is None else n_head

    if out is None:
        y2d = torch.empty((M, eff_head), dtype=x2d.dtype, device="cpu")
        stride_out = eff_head
    else:
        if (
            out.device.type != "cpu"
            or out.dtype != x2d.dtype
            or out.ndim != 2
            or out.shape[0] != M
            or out.shape[1] < eff_head
            or out.stride(1) != 1
            or not eff_head <= out.stride(0) <= 0x7FFFFFFF
        ):
            raise ValueError("out must be a CPU 2D tensor with shape (M, >=n_head) and stride(1) == 1")
        y2d = out
        stride_out = int(out.stride(0))

    if M == 0 or eff_head == 0:
        return y2d if (out is not None or x.ndim == 2) else y2d.reshape(*orig_shape[:-1], eff_head)

    rc = lib.kiri_cpu_fwht_block(
        x2d.data_ptr(),
        sg_c.data_ptr(),
        y2d.data_ptr(),
        M,
        k_in,
        stride_out,
        eff_head,
        bs,
        1 if inverse else 0,
        x_dt,
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_fwht_block failed with error code {rc}")
    if out is not None or x.ndim == 2:
        return y2d
    return y2d.reshape(*orig_shape[:-1], eff_head)


def trellis_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    scale_row: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    L: int = 12,
    k_bits: int = 3,
    tile_n: int = 256,
    group_size: int = 64,
    codebook_mode: str = "ih4",
    seed: int = 0x5452454C,
) -> torch.Tensor:
    lib = _get_lib()
    if lib is None or not hasattr(lib, "kiri_cpu_trellis_linear"):
        raise RuntimeError("kiri_cpu_trellis_linear is not available in loaded kiri-runtime library")
    orig_shape = x.shape
    x2d = x.reshape(-1, in_features).contiguous()
    M, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(scales.shape[0])
    out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
    codes_c = codes.contiguous()
    sc_c = scales.contiguous()
    sr_c = scale_row.contiguous() if scale_row is not None else None
    b_c = bias.contiguous() if bias is not None else None
    cb_id = 1 if codebook_mode == "ih4" else 0
    rc = lib.kiri_cpu_trellis_linear(
        M, N, K,
        x2d.data_ptr(), _dtype_code(x2d.dtype),
        codes_c.data_ptr(),
        sc_c.data_ptr(), 4 if sc_c.dtype == torch.uint8 else _dtype_code(sc_c.dtype),
        sr_c.data_ptr() if sr_c is not None else 0, _dtype_code(sr_c.dtype) if sr_c is not None else -1,
        b_c.data_ptr() if b_c is not None else 0, _dtype_code(b_c.dtype) if b_c is not None else -1,
        out.data_ptr(),
        int(L), int(k_bits), int(tile_n), int(group_size), cb_id, int(seed) & 0xFFFFFFFF,
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_trellis_linear failed with error code {rc}")
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], N)


def fwht_trellis_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    fwht_block_size: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    scale_row: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    L: int = 12,
    k_bits: int = 3,
    tile_n: int = 256,
    group_size: int = 64,
    codebook_mode: str = "ih4",
    seed: int = 0x5452454C,
) -> torch.Tensor:
    lib = _get_lib()
    if lib is None or not hasattr(lib, "kiri_cpu_fwht_trellis_linear"):
        raise RuntimeError("kiri_cpu_fwht_trellis_linear is not available in loaded kiri-runtime library")
    orig_shape = x.shape
    x2d = x.reshape(-1, in_features).contiguous()
    M, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(scales.shape[0])
    out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
    sg_c = signs_i8.contiguous()
    codes_c = codes.contiguous()
    sc_c = scales.contiguous()
    sr_c = scale_row.contiguous() if scale_row is not None else None
    b_c = bias.contiguous() if bias is not None else None
    cb_id = 1 if codebook_mode == "ih4" else 0
    rc = lib.kiri_cpu_fwht_trellis_linear(
        M, N, K,
        x2d.data_ptr(), _dtype_code(x2d.dtype),
        sg_c.data_ptr(), int(fwht_block_size),
        codes_c.data_ptr(),
        sc_c.data_ptr(), 4 if sc_c.dtype == torch.uint8 else _dtype_code(sc_c.dtype),
        sr_c.data_ptr() if sr_c is not None else 0, _dtype_code(sr_c.dtype) if sr_c is not None else -1,
        b_c.data_ptr() if b_c is not None else 0, _dtype_code(b_c.dtype) if b_c is not None else -1,
        out.data_ptr(),
        int(L), int(k_bits), int(tile_n), int(group_size), cb_id, int(seed) & 0xFFFFFFFF,
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_fwht_trellis_linear failed with error code {rc}")
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], N)


__all__ = [
    "is_available",
    "cpp_std",
    "get_library_path",
    "w4_linear",
    "w8_linear",
    "e8_linear",
    "fwht_e8_linear",
    "trellis_linear",
    "fwht_trellis_linear",
    "fwht_block",
]
