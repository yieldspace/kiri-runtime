"""C++20/C++17 toolchain, CUDA/Metal source, and native library discovery for `kiri_runtime`."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

_CACHE_DIR = Path.home() / ".cache" / "kiri_runtime_kernels"
_PROBE_LOCK = threading.Lock()
_STD_CACHE: Dict[tuple[str, str, str], str] = {}
_COMPILER_ID_CACHE: Dict[str, str] = {}


def package_dir() -> Path:
    """Return the installed `kiri_runtime` package root directory."""
    return Path(__file__).resolve().parents[1]


def _repo_root() -> Path:
    """Walk up parents from this file to locate the kiri-runtime repository root."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "CMakeLists.txt").is_file() and (parent / "core" / "kiri_cpu_kernels.cpp").is_file():
            return parent
    return package_dir()


def repo_root() -> Path:
    """Return the kiri-runtime repository root when running from a source checkout."""
    return _repo_root()


def core_dir() -> Path:
    return repo_root() / "core"


def native_dir() -> Path:
    return package_dir() / "_native"


def lib_dir() -> Path:
    return package_dir() / "_lib"


def cache_dir() -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return _CACHE_DIR


def find_native_runtime_lib() -> Optional[Path]:
    """Locate prebuilt `libkiri_runtime.{dylib,so,dll}` if available.

    Search order:
      1. `KIRI_RUNTIME_LIB` environment variable
      2. Package directory `kiri_runtime/_lib/` (built automatically on `pip install`)
      3. `<repo_root>/build/` (and `Release`, `Debug`, `lib` subdirs)
      4. Package directory `kiri_runtime/_native/` and `kiri_runtime/`
    """
    env_lib = os.environ.get("KIRI_RUNTIME_LIB", "").strip()
    if env_lib:
        p = Path(env_lib).expanduser()
        if p.is_file():
            return p.resolve()

    sys_name = platform.system()
    if sys_name == "Darwin":
        names = ("libkiri_runtime.dylib",)
    elif sys_name == "Windows":
        names = ("kiri_runtime.dll", "libkiri_runtime.dll")
    else:
        names = ("libkiri_runtime.so",)

    pkg_dir = package_dir()
    root = repo_root()
    search_dirs = [
        pkg_dir / "_lib",
        root / "build",
        root / "build" / "Release",
        root / "build" / "Debug",
        root / "build" / "lib",
        pkg_dir / "_native",
        pkg_dir,
    ]
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand.resolve()
    return None


def find_metal_shader() -> Optional[Path]:
    """Locate `kiri_metal_kernels.metal` from bundled package data or repo `core/metal/`."""
    candidates = [
        native_dir() / "metal" / "kiri_metal_kernels.metal",
        core_dir() / "metal" / "kiri_metal_kernels.metal",
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def find_cuda_source() -> Optional[Path]:
    """Locate `kiri_cuda_kernels.cu` from bundled package data (with sibling `csrc/`) or repo `core/cuda/`."""
    # Prefer bundled `_native/cuda/` where `../csrc/kiri_common.hpp` is guaranteed present.
    candidates = [
        native_dir() / "cuda" / "kiri_cuda_kernels.cu",
        core_dir() / "cuda" / "kiri_cuda_kernels.cu",
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def find_common_header() -> Optional[Path]:
    """Locate `kiri_common.hpp` from bundled package data or repo `core/`."""
    candidates = [
        native_dir() / "csrc" / "kiri_common.hpp",
        core_dir() / "kiri_common.hpp",
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def native_cpu_features(path: Optional[Path] = None) -> tuple[str, ...]:
    """Read the active backends of the native library, including without Torch."""
    import ctypes

    path = path or find_native_runtime_lib()
    if path is None:
        return ()
    try:
        query = ctypes.CDLL(str(path)).kiri_cpu_features
    except (OSError, AttributeError):  # Older v1 runtimes lack this optional query.
        return ()
    query.argtypes = []
    query.restype = ctypes.c_uint32
    bits = query()
    names = ("cblas", "accelerate", "avx2_fma", "neon", "wasm_simd128", "runtime_avx2")
    return tuple(name for i, name in enumerate(names) if bits & (1 << i))


def has_blas() -> bool:
    """Whether the native runtime reports BLAS support."""
    return "cblas" in native_cpu_features()


def find_cxx() -> Optional[str]:
    env_cxx = os.environ.get("KIRI_CXX")
    if env_cxx:
        p = shutil.which(env_cxx)
        if p:
            return p
    for cand in ("clang++", "g++", "c++"):
        p = shutil.which(cand)
        if p:
            return p
    for abs_cand in (
        "/opt/homebrew/opt/llvm/bin/clang++",
        "/usr/bin/clang++",
        "/usr/bin/g++",
    ):
        if os.path.isfile(abs_cand) and os.access(abs_cand, os.X_OK):
            return abs_cand
    return None


def find_nvcc() -> Optional[str]:
    env_nvcc = os.environ.get("KIRI_NVCC")
    if env_nvcc:
        p = shutil.which(env_nvcc)
        if p:
            return p
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base:
            cand = os.path.join(base, "bin", "nvcc")
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    for cand in ("/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def find_cuda_home(nvcc: Optional[str] = None) -> Optional[str]:
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base and os.path.isdir(base):
            return base
    nvcc_bin = nvcc or find_nvcc()
    if nvcc_bin:
        parent = os.path.dirname(os.path.dirname(os.path.abspath(nvcc_bin)))
        if os.path.isdir(parent):
            return parent
    for cand in ("/usr/local/cuda", "/opt/cuda"):
        if os.path.isdir(cand):
            return cand
    return None


def compiler_id(path: str) -> str:
    with _PROBE_LOCK:
        cached = _COMPILER_ID_CACHE.get(path)
        if cached is not None:
            return cached
        try:
            out = subprocess.check_output(
                [path, "--version"], stderr=subprocess.STDOUT, text=True, timeout=5
            )
            cid = out.splitlines()[0].strip()
        except Exception:
            cid = path
        _COMPILER_ID_CACHE[path] = cid
        return cid


def _probe_cxx_std(cxx: str, std: str) -> bool:
    code = (
        "#include <version>\n#if __cplusplus < "
        + ("202002L" if std == "c++20" else "201703L")
        + "\n#error old\n#endif\nint kiri_probe() { return 0; }\n"
    )
    try:
        with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", delete=True) as f:
            f.write(code)
            f.flush()
            proc = subprocess.run(
                [cxx, f"-std={std}", "-fsyntax-only", f.name],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return proc.returncode == 0
    except Exception:
        return False


def _probe_nvcc_std(nvcc: str, std: str) -> bool:
    code = "__global__ void kiri_nvcc_probe() {}\n"
    try:
        with tempfile.NamedTemporaryFile(suffix=".cu", mode="w", delete=True) as f:
            f.write(code)
            f.flush()
            proc = subprocess.run(
                [nvcc, f"-std={std}", "-c", "-o", os.devnull, f.name],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.returncode == 0
    except Exception:
        return False


def detect_cpp_std(cxx: Optional[str] = None, nvcc: Optional[str] = None) -> str:
    env_std = os.environ.get("KIRI_CPP_STD", "").strip().lower().lstrip("-")
    if env_std.startswith("std="):
        env_std = env_std[4:]
    if env_std in ("c++20", "c++17"):
        return env_std
    eff_cxx = cxx or find_cxx() or ""
    eff_nvcc = nvcc or ""
    key = (eff_cxx, eff_nvcc, env_std)
    with _PROBE_LOCK:
        cached = _STD_CACHE.get(key)
        if cached is not None:
            return cached
    chosen = "c++20"
    if eff_cxx and not _probe_cxx_std(eff_cxx, "c++20"):
        chosen = "c++17"
    elif eff_nvcc and not _probe_nvcc_std(eff_nvcc, "c++20"):
        chosen = "c++17"
    with _PROBE_LOCK:
        _STD_CACHE[key] = chosen
    return chosen


def hash_files(paths: List[Path], extra: List[str]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p.name).encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    for item in extra:
        h.update(item.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def torch_cpp_build_info(with_cuda: bool = False) -> Dict[str, Any]:
    """Gather PyTorch C++ extension include/library paths and ABI flags."""
    import torch
    from torch.utils import cpp_extension

    def _safe_paths(fn, use_cuda: bool) -> List[str]:
        try:
            return list(fn(device_type="cuda" if use_cuda else "cpu"))
        except TypeError:
            try:
                return list(fn(cuda=use_cuda))
            except TypeError:
                return list(fn())

    inc_paths = _safe_paths(cpp_extension.include_paths, with_cuda)
    lib_paths = _safe_paths(cpp_extension.library_paths, with_cuda)
    abi = int(bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False)))
    cuda_home = find_cuda_home() if with_cuda else None
    return {
        "torch_version": str(torch.__version__),
        "include_paths": inc_paths,
        "library_paths": lib_paths,
        "cxx11_abi": abi,
        "cuda_home": cuda_home,
    }


__all__ = [
    "package_dir",
    "repo_root",
    "core_dir",
    "native_dir",
    "lib_dir",
    "cache_dir",
    "find_native_runtime_lib",
    "find_metal_shader",
    "find_cuda_source",
    "find_common_header",
    "native_cpu_features",
    "has_blas",
    "find_cxx",
    "find_nvcc",
    "find_cuda_home",
    "compiler_id",
    "detect_cpp_std",
    "hash_files",
    "torch_cpp_build_info",
]
