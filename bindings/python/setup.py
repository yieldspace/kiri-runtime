"""Build configuration for `kiri-runtime`.

Automatically builds `libkiri_runtime.{dylib,so,dll}` into `kiri_runtime/_lib/`
and bundles Metal/CUDA kernel sources into `kiri_runtime/_native/` during
`pip install` / `pip install -e .` / wheel builds, without requiring a manual
CMake step.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
except ImportError:  # pragma: no cover - older setuptools
    _editable_wheel = None

try:
    from setuptools.command.develop import develop as _develop
except ImportError:  # pragma: no cover
    _develop = None

BINDING_ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_SRC = BINDING_ROOT / "kiri_runtime"


def _shared_lib_name() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "libkiri_runtime.dylib"
    if sys_name == "Windows":
        return "kiri_runtime.dll"
    return "libkiri_runtime.so"


def _find_cxx() -> Optional[str]:
    env_cxx = os.environ.get("KIRI_CXX")
    if env_cxx:
        p = shutil.which(env_cxx)
        if p:
            return p
    for cand in ("clang++", "g++", "c++"):
        p = shutil.which(cand)
        if p:
            return p
    return None


def _sync_native_sources(pkg_dir: Path) -> None:
    """Copy Metal/CUDA/header sources from `core/` into `kiri_runtime/_native/`."""
    pairs = [
        (REPO_ROOT / "core" / "metal" / "kiri_metal_kernels.metal", pkg_dir / "_native" / "metal" / "kiri_metal_kernels.metal"),
        (REPO_ROOT / "core" / "cuda" / "kiri_cuda_kernels.cu", pkg_dir / "_native" / "cuda" / "kiri_cuda_kernels.cu"),
        (REPO_ROOT / "core" / "kiri_common.hpp", pkg_dir / "_native" / "csrc" / "kiri_common.hpp"),
    ]
    for src, dst in pairs:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _needs_rebuild(out_lib: Path) -> bool:
    if os.environ.get("KIRI_FORCE_NATIVE_REBUILD") == "1":
        return True
    if not out_lib.is_file():
        return True
    lib_mtime = out_lib.stat().st_mtime
    watched = [
        REPO_ROOT / "CMakeLists.txt",
        REPO_ROOT / "include" / "kiri_runtime.h",
        REPO_ROOT / "core" / "kiri_common.hpp",
        REPO_ROOT / "core" / "kiri_safetensors.hpp",
        REPO_ROOT / "core" / "kiri_graph_ir.hpp",
        REPO_ROOT / "core" / "kiri_cpu_kernels.cpp",
        REPO_ROOT / "core" / "kiri_graph_executor.cpp",
    ]
    for p in watched:
        if p.is_file() and p.stat().st_mtime > lib_mtime:
            return True
    return False


def _build_with_cmake(out_lib: Path) -> bool:
    cmake = shutil.which("cmake")
    if not cmake or not (REPO_ROOT / "CMakeLists.txt").is_file():
        return False
    lib_name = out_lib.name
    with tempfile.TemporaryDirectory(prefix="kiri_cmake_build_") as td:
        build_dir = Path(td)
        cfg_cmd: List[str] = [
            cmake,
            "-S",
            str(REPO_ROOT),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DKIRI_BUILD_SHARED=ON",
            "-DKIRI_BUILD_STATIC=OFF",
            "-DKIRI_BUILD_TESTS=OFF",
        ]
        proc = subprocess.run(cfg_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return False
        jobs = str(max(1, os.cpu_count() or 1))
        bld_cmd = [
            cmake,
            "--build",
            str(build_dir),
            "--target",
            "kiri_runtime",
            "--config",
            "Release",
            "-j",
            jobs,
        ]
        proc2 = subprocess.run(bld_cmd, capture_output=True, text=True)
        if proc2.returncode != 0:
            return False
        candidates = [
            build_dir / lib_name,
            build_dir / "Release" / lib_name,
            build_dir / "lib" / lib_name,
        ]
        for cand in candidates:
            if cand.is_file():
                out_lib.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, out_lib)
                return True
    return False


def _build_with_cxx(out_lib: Path) -> bool:
    cxx = _find_cxx()
    src_cpu = REPO_ROOT / "core" / "kiri_cpu_kernels.cpp"
    src_graph = REPO_ROOT / "core" / "kiri_graph_executor.cpp"
    if not cxx or not src_cpu.is_file() or not src_graph.is_file():
        return False

    out_lib.parent.mkdir(parents=True, exist_ok=True)
    is_darwin = platform.system() == "Darwin"
    mach = platform.machine().lower()

    def _run_compile(std: str) -> bool:
        cmd: List[str] = [
            cxx,
            f"-std={std}",
            "-O3",
            "-fno-math-errno",
            "-shared",
            "-fPIC",
            "-pthread",
            "-DKIRI_RUNTIME_BUILD_SHARED=1",
            f"-I{REPO_ROOT / 'include'}",
            f"-I{REPO_ROOT / 'core'}",
        ]
        if mach in ("x86_64", "amd64"):
            cmd.extend(["-mavx2", "-mfma", "-mf16c"])
        if is_darwin and Path("/System/Library/Frameworks/Accelerate.framework").exists():
            cmd.extend(["-DKIRI_USE_ACCELERATE=1", "-DACCELERATE_NEW_LAPACK=1"])
        cmd.extend([str(src_cpu), str(src_graph), "-o", str(out_lib)])
        if is_darwin and Path("/System/Library/Frameworks/Accelerate.framework").exists():
            cmd.extend(["-framework", "Accelerate"])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return proc.returncode == 0 and out_lib.is_file()

    if _run_compile("c++20"):
        return True
    return _run_compile("c++17")


def _build_native_runtime(build_lib_dir: Optional[Path] = None) -> None:
    if os.environ.get("KIRI_SKIP_NATIVE_BUILD") == "1":
        return
    if not PKG_SRC.is_dir():
        return

    _sync_native_sources(PKG_SRC)

    out_lib = PKG_SRC / "_lib" / _shared_lib_name()
    if _needs_rebuild(out_lib):
        ok = _build_with_cmake(out_lib)
        if not ok:
            ok = _build_with_cxx(out_lib)
        if not ok:
            # Non-fatal fallback: runtime can still JIT-compile CPU kernels or use prebuilt lib.
            print("[kiri-runtime] Warning: could not prebuild libkiri_runtime; falling back to JIT at runtime.")

    if build_lib_dir is not None:
        dst_pkg = build_lib_dir / "kiri_runtime"
        if out_lib.is_file():
            dst_lib = dst_pkg / "_lib" / out_lib.name
            dst_lib.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_lib, dst_lib)
        native_src = PKG_SRC / "_native"
        if native_src.is_dir():
            for f in native_src.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(PKG_SRC)
                    dst = dst_pkg / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)


class BuildPy(_build_py):
    def run(self) -> None:
        _build_native_runtime(None)
        super().run()
        if self.build_lib:
            _build_native_runtime(Path(self.build_lib))


cmdclass = {"build_py": BuildPy}

if _editable_wheel is not None:

    class EditableWheel(_editable_wheel):
        def run(self) -> None:
            _build_native_runtime(None)
            super().run()

    cmdclass["editable_wheel"] = EditableWheel

if _develop is not None:

    class Develop(_develop):
        def run(self) -> None:
            _build_native_runtime(None)
            super().run()

    cmdclass["develop"] = Develop


setup(cmdclass=cmdclass)
