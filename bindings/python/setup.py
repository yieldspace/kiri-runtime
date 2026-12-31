"""Build configuration for `kiri-runtime`.

Automatically builds `libkiri_runtime.{dylib,so,dll}` into `kiri_runtime/_lib/`
and bundles Metal/CUDA kernel sources into `kiri_runtime/_native/` during
`pip install` / `pip install -e .` / platform wheel builds, without requiring a
manual CMake step.

Supports both in-monorepo builds (`../../CMakeLists.txt`) and standalone `sdist`
builds (`./_cmake_src/CMakeLists.txt`). Always produces a platform-tagged wheel
(`py3-none-<platform>`) because it ships native `libkiri_runtime`.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.sdist import sdist as _sdist

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - setuptools < 70.1
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:  # pragma: no cover
        _bdist_wheel = None

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
except ImportError:  # pragma: no cover - older setuptools
    _editable_wheel = None

try:
    from setuptools.command.develop import develop as _develop
except ImportError:  # pragma: no cover
    _develop = None

BINDING_ROOT = Path(__file__).resolve().parent
PKG_SRC = BINDING_ROOT / "kiri_runtime"

_SDIST_CORE_FILES: Tuple[str, ...] = (
    "CMakeLists.txt",
    "cmake/kiri_runtimeConfig.cmake.in",
    "include/kiri_runtime.h",
    "core/kiri_common.hpp",
    "core/kiri_wasm_compat.hpp",
    "core/kiri_graph_ir.hpp",
    "core/kiri_safetensors.hpp",
    "core/kiri_session_internal.hpp",
    "core/hal/kiri_device.hpp",
    "core/graph/kiri_runtime_fusion.hpp",
    "core/kiri_cpu_kernels.cpp",
    "core/kiri_graph_executor.cpp",
    "core/backends/metal/kiri_metal_backend.hpp",
    "core/backends/metal/kiri_metal_kernels_src.hpp",
    "core/backends/metal/kiri_metal_executor.mm",
    "core/backends/cuda/kiri_cuda_backend.hpp",
    "core/backends/cuda/kiri_cuda_kernels_graph.cuh",
    "core/backends/cuda/kiri_cuda_executor.cu",
    "core/metal/kiri_metal_kernels.metal",
    "core/cuda/kiri_cuda_kernels.cu",
)


def _locate_cmake_source_root() -> Optional[Path]:
    """Locate C++ core root: monorepo root first, then bundled sdist `_cmake_src/`."""
    candidates: List[Path] = []
    if len(BINDING_ROOT.parents) >= 2:
        candidates.append(BINDING_ROOT.parents[1])
    candidates.append(BINDING_ROOT / "_cmake_src")
    for root in candidates:
        if (
            (root / "CMakeLists.txt").is_file()
            and (root / "include" / "kiri_runtime.h").is_file()
            and (root / "core" / "kiri_cpu_kernels.cpp").is_file()
        ):
            return root
    return None


def _shared_lib_name() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "libkiri_runtime.dylib"
    if sys_name == "Windows":
        return "kiri_runtime.dll"
    return "libkiri_runtime.so"


def _avx2_mode() -> str:
    mode = os.environ.get("KIRI_ENABLE_AVX2", "").strip().lower()
    if mode in ("", "auto"):
        return "AUTO"
    return "ON" if mode in ("1", "true", "on", "yes") else "OFF"


def _find_cxx() -> Optional[str]:
    env_cxx = os.environ.get("KIRI_CXX") or os.environ.get("CXX")
    if env_cxx:
        p = shutil.which(env_cxx)
        if p:
            return p
    for cand in ("clang++", "g++", "c++"):
        p = shutil.which(cand)
        if p:
            return p
    return None


def _sync_native_sources(src_root: Path, pkg_dir: Path) -> None:
    """Copy Metal/CUDA/header sources from `core/` into `kiri_runtime/_native/`."""
    pairs = [
        (
            src_root / "core" / "metal" / "kiri_metal_kernels.metal",
            pkg_dir / "_native" / "metal" / "kiri_metal_kernels.metal",
        ),
        (
            src_root / "core" / "cuda" / "kiri_cuda_kernels.cu",
            pkg_dir / "_native" / "cuda" / "kiri_cuda_kernels.cu",
        ),
        (
            src_root / "core" / "kiri_common.hpp",
            pkg_dir / "_native" / "csrc" / "kiri_common.hpp",
        ),
    ]
    for src, dst in pairs:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _needs_rebuild(src_root: Path, out_lib: Path) -> bool:
    if os.environ.get("KIRI_FORCE_NATIVE_REBUILD") == "1":
        return True
    if not out_lib.is_file():
        return True
    lib_mtime = out_lib.stat().st_mtime
    watched = [
        src_root / "CMakeLists.txt",
        src_root / "include" / "kiri_runtime.h",
        src_root / "core" / "kiri_common.hpp",
        src_root / "core" / "kiri_wasm_compat.hpp",
        src_root / "core" / "kiri_safetensors.hpp",
        src_root / "core" / "kiri_graph_ir.hpp",
        src_root / "core" / "kiri_session_internal.hpp",
        src_root / "core" / "hal" / "kiri_device.hpp",
        src_root / "core" / "graph" / "kiri_runtime_fusion.hpp",
        src_root / "core" / "kiri_cpu_kernels.cpp",
        src_root / "core" / "kiri_graph_executor.cpp",
        src_root / "core" / "backends" / "metal" / "kiri_metal_backend.hpp",
        src_root / "core" / "backends" / "metal" / "kiri_metal_kernels_src.hpp",
        src_root / "core" / "backends" / "metal" / "kiri_metal_executor.mm",
        src_root / "core" / "backends" / "cuda" / "kiri_cuda_backend.hpp",
        src_root / "core" / "backends" / "cuda" / "kiri_cuda_kernels_graph.cuh",
        src_root / "core" / "backends" / "cuda" / "kiri_cuda_executor.cu",
    ]
    for p in watched:
        if p.is_file() and p.stat().st_mtime > lib_mtime:
            return True
    return False


def _build_with_cmake(src_root: Path, out_lib: Path) -> bool:
    cmake = shutil.which("cmake")
    if not cmake or not (src_root / "CMakeLists.txt").is_file():
        return False
    lib_name = out_lib.name
    avx2_flag = _avx2_mode()
    with tempfile.TemporaryDirectory(prefix="kiri_cmake_build_") as td:
        build_dir = Path(td)
        enable_metal = "ON" if platform.system() == "Darwin" else "OFF"
        enable_cuda = "ON" if os.environ.get("KIRI_ENABLE_CUDA", "").strip().lower() in ("1", "on", "true", "yes") else "OFF"
        cfg_cmd: List[str] = [
            cmake,
            "-S",
            str(src_root),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DKIRI_BUILD_SHARED=ON",
            "-DKIRI_BUILD_STATIC=OFF",
            "-DKIRI_BUILD_TESTS=OFF",
            f"-DKIRI_ENABLE_METAL={enable_metal}",
            f"-DKIRI_ENABLE_CUDA={enable_cuda}",
            f"-DKIRI_ENABLE_AVX2={avx2_flag}",
        ]
        # Respect macOS deployment target & arch when set (e.g., cibuildwheel)
        osx_arch = os.environ.get("CMAKE_OSX_ARCHITECTURES")
        if osx_arch:
            cfg_cmd.append(f"-DCMAKE_OSX_ARCHITECTURES={osx_arch}")
        osx_dep = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
        if osx_dep:
            cfg_cmd.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={osx_dep}")

        proc = subprocess.run(cfg_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[kiri-runtime] CMake configure failed:\n{proc.stderr}")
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
            print(f"[kiri-runtime] CMake build failed:\n{proc2.stderr}")
            return False
        candidates = [
            build_dir / lib_name,
            build_dir / "Release" / lib_name,
            build_dir / "lib" / lib_name,
            build_dir / "bin" / lib_name,
        ]
        for cand in candidates:
            if cand.is_file():
                out_lib.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, out_lib)
                return True
    return False


def _build_with_cxx(src_root: Path, out_lib: Path) -> bool:
    cxx = _find_cxx()
    src_cpu = src_root / "core" / "kiri_cpu_kernels.cpp"
    src_graph = src_root / "core" / "kiri_graph_executor.cpp"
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
            f"-I{src_root / 'include'}",
            f"-I{src_root / 'core'}",
        ]
        if _avx2_mode() == "AUTO":
            cmd.append("-DKIRI_RUNTIME_AVX2=1")
        elif _avx2_mode() == "ON" and mach in ("x86_64", "amd64"):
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


def _build_native_runtime(
    build_lib_dir: Optional[Path] = None,
    *,
    require_lib: bool = False,
) -> None:
    if os.environ.get("KIRI_SKIP_NATIVE_BUILD") == "1":
        return
    if not PKG_SRC.is_dir():
        return

    src_root = _locate_cmake_source_root()
    out_lib = PKG_SRC / "_lib" / _shared_lib_name()

    if src_root is not None:
        _sync_native_sources(src_root, PKG_SRC)
        # Keep the stamp outside the package. Never reuse a machine-specific
        # library when switching back to a portable wheel in the same tree.
        stamp = BINDING_ROOT / "build" / f".{out_lib.name}.cpu"
        arch = os.environ.get("CMAKE_OSX_ARCHITECTURES") or platform.machine()
        deployment = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "")
        target = f"{arch} {_avx2_mode()} {deployment}".rstrip().encode()
        if _needs_rebuild(src_root, out_lib) or not stamp.is_file() or stamp.read_bytes() != target:
            ok = _build_with_cmake(src_root, out_lib)
            if not ok:
                ok = _build_with_cxx(src_root, out_lib)
            if ok:
                stamp.parent.mkdir(parents=True, exist_ok=True)
                stamp.write_bytes(target)
            elif require_lib:
                raise RuntimeError(
                    f"Failed to build native library {out_lib.name} from {src_root}"
                )
    elif require_lib and not out_lib.is_file():
        raise RuntimeError(
            "Could not locate KIRI C++ core sources (monorepo root or _cmake_src/) "
            f"and prebuilt {out_lib.name} is missing."
        )

    if build_lib_dir is not None:
        dst_pkg = build_lib_dir / "kiri_runtime"
        if out_lib.is_file():
            dst_lib = dst_pkg / "_lib" / out_lib.name
            dst_lib.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_lib, dst_lib)
        elif require_lib:
            raise RuntimeError(f"Expected native library missing at {out_lib}")
        native_src = PKG_SRC / "_native"
        if native_src.is_dir():
            for f in native_src.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(PKG_SRC)
                    dst = dst_pkg / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)


class BinaryDistribution(Distribution):
    """Mark distribution as non-pure so wheels receive OS/arch platform tags."""

    def has_ext_modules(self) -> bool:
        return True


class BuildPy(_build_py):
    def run(self) -> None:
        _build_native_runtime(None, require_lib=True)
        super().run()
        if self.build_lib:
            _build_native_runtime(Path(self.build_lib), require_lib=True)


class SDist(_sdist):
    """Stage minimal C++ core + CMakeLists into `_cmake_src/` for self-contained sdists."""

    def make_release_tree(self, base_dir: str, files: List[str]) -> None:
        super().make_release_tree(base_dir, files)
        # Never ship host platform shared libraries inside a source distribution.
        stale_lib_dir = Path(base_dir) / "kiri_runtime" / "_lib"
        if stale_lib_dir.is_dir():
            shutil.rmtree(stale_lib_dir)
        src_root = _locate_cmake_source_root()
        if src_root is None:
            return
        dst_cmake_src = Path(base_dir) / "_cmake_src"
        for rel in _SDIST_CORE_FILES:
            src = src_root / rel
            if src.is_file():
                dst = dst_cmake_src / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        # Ensure LICENSE is always in sdist root
        lic = BINDING_ROOT / "LICENSE"
        if lic.is_file():
            shutil.copy2(lic, Path(base_dir) / "LICENSE")


cmdclass = {
    "build_py": BuildPy,
    "sdist": SDist,
}

if _bdist_wheel is not None:

    class BdistWheel(_bdist_wheel):
        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> Tuple[str, str, str]:
            _python, _abi, plat = super().get_tag()
            # A universal2 interpreter may build a single-architecture dylib.
            if plat.endswith("_universal2"):
                lib = Path(self.bdist_dir) / "kiri_runtime" / "_lib" / "libkiri_runtime.dylib"
                if lib.is_file():
                    archs = subprocess.check_output(["lipo", "-archs", str(lib)], text=True).split()
                    if len(archs) == 1 and archs[0] in ("arm64", "x86_64"):
                        plat = plat.removesuffix("universal2") + archs[0]
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = BdistWheel

if _editable_wheel is not None:

    class EditableWheel(_editable_wheel):
        def run(self) -> None:
            _build_native_runtime(None, require_lib=False)
            super().run()

    cmdclass["editable_wheel"] = EditableWheel

if _develop is not None:

    class Develop(_develop):
        def run(self) -> None:
            _build_native_runtime(None, require_lib=False)
            super().run()

    cmdclass["develop"] = Develop


setup(distclass=BinaryDistribution, cmdclass=cmdclass)
