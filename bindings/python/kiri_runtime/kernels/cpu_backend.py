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
_SRC_PATH = _CORE_DIR / "kiri_cpu_kernels.cpp"

_LOAD_LOCK = threading.Lock()
_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None
_CPP_STD: Optional[str] = None
_LOAD_ATTEMPTED: bool = False
_LOAD_ERROR: Optional[str] = None


def _candidate_flag_sets(std: str) -> list[list[str]]:
    inc_dir = _CORE_DIR.parent / "include"
    base = ["-O3", f"-std={std}", "-shared", "-fPIC", "-pthread", f"-I{_CORE_DIR}", f"-I{inc_dir}"]
    mach = platform.machine().lower()
    if mach in ("arm64", "aarch64"):
        return [
            base + ["-mcpu=native"],
            base + ["-march=armv8.2-a+fp16"],
            base,
        ]
    if mach in ("x86_64", "amd64"):
        return [
            base + ["-march=native", "-mavx2", "-mfma", "-mf16c"],
            base + ["-march=native", "-mavx2", "-mfma"],
            base + ["-march=native"],
            base,
        ]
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

    lib.kiri_cpu_w8_linear.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        ctypes.c_void_p, ctypes.c_int,             # x, x_dtype
        ctypes.c_void_p,                           # qweight
        ctypes.c_void_p, ctypes.c_int,             # scales, s_dtype
        ctypes.c_void_p, ctypes.c_int,             # bias, b_dtype
        ctypes.c_void_p,                           # out
        ctypes.c_int,                              # group_size
    ]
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
        if not _SRC_PATH.is_file() or not _COMMON_HDR.is_file():
            _LOAD_ERROR = f"Missing C++ core sources in {_CORE_DIR}"
            return None
        cxx = _build.find_cxx()
        if not cxx:
            _LOAD_ERROR = "No C++ compiler found (clang++/g++)"
            return None

        std = _build.detect_cpp_std(cxx)
        cid = _build.compiler_id(cxx)
        cache_dir = _build.cache_dir()
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        hash_inputs = [_COMMON_HDR, _SRC_PATH]

        last_err = ""
        for flags in _candidate_flag_sets(std):
            digest = _build.hash_files(hash_inputs, [cid, " ".join(flags)])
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
    lib = _get_lib()
    x_c = _ensure_cpu_contig(x)
    qp_c = _ensure_cpu_contig(qweight_packed)
    sc_c = _ensure_cpu_contig(scales)
    x_dt = _dtype_code(x_c.dtype, allow_i8=False)
    s_dt = _dtype_code(sc_c.dtype, allow_i8=False)

    orig_shape = x_c.shape
    K = int(in_features)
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
        int(group_size), 1 if use_sym else 0,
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
    lib = _get_lib()
    x_c = _ensure_cpu_contig(x)
    qw_c = _ensure_cpu_contig(qweight)
    sc_c = _ensure_cpu_contig(scales)
    x_dt = _dtype_code(x_c.dtype, allow_i8=False)
    s_dt = _dtype_code(sc_c.dtype, allow_i8=False)

    orig_shape = x_c.shape
    K = int(in_features)
    if orig_shape[-1] != K:
        raise ValueError(f"x last dim {orig_shape[-1]} != in_features {K}")
    N = int(qw_c.shape[0])
    x_2d = x_c.reshape(-1, K)
    M = int(x_2d.shape[0])
    out = torch.empty((*orig_shape[:-1], N), dtype=x_c.dtype, device="cpu")
    if M == 0 or N == 0:
        return out

    use_sym = bool(symmetric) or (zeros is None)
    if not use_sym:
        # Native C ABI kiri_cpu_w8_linear is symmetric INT8; fall back to PyTorch for asymmetric W8.
        return None  # type: ignore[return-value]

    if bias is None:
        b_ptr, b_dt = None, _DT_NONE
    else:
        b_c = _ensure_cpu_contig(bias)
        b_ptr, b_dt = b_c.data_ptr(), _dtype_code(b_c.dtype, allow_i8=False)

    rc = lib.kiri_cpu_w8_linear(
        M, N, K,
        x_2d.data_ptr(), x_dt,
        qw_c.data_ptr(),
        sc_c.data_ptr(), s_dt,
        b_ptr, b_dt,
        out.data_ptr(),
        int(group_size),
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
    lib = _get_lib()
    x_c = _ensure_cpu_contig(x)
    c_c = _ensure_cpu_contig(codes)
    sc_c = _ensure_cpu_contig(scales)
    x_dt = _dtype_code(x_c.dtype, allow_i8=False)
    s_dt = _dtype_code(sc_c.dtype, allow_i8=False)

    orig_shape = x_c.shape
    K = int(in_features)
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
                    int(k), int(group_blocks),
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
        int(k), int(group_blocks),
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
    K = int(in_features)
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
        sg_c.data_ptr(), int(block_size),
        c_c.data_ptr(),
        sc_c.data_ptr(), s_dt,
        b_ptr, b_dt,
        out.data_ptr(),
        int(k), int(group_blocks),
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
    bs = int(block_size)
    if bs not in _VALID_FWHT_BLOCK_SIZES:
        raise ValueError(f"Unsupported block_size={bs} for cpu_backend.fwht_block")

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
    eff_head = k_in if n_head is None else int(n_head)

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


__all__ = [
    "is_available",
    "cpp_std",
    "get_library_path",
    "w4_linear",
    "w8_linear",
    "e8_linear",
    "fwht_e8_linear",
    "fwht_block",
]
