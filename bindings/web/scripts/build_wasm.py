#!/usr/bin/env python3
"""Build freestanding zero-import WASM32+SIMD128 KIRI runtime binary (`bindings/web/dist/kiri_runtime.wasm`).

Compiles `core/kiri_cpu_kernels.cpp` and `core/kiri_graph_executor.cpp` using clang++ with
`--target=wasm32 -msimd128 -std=c++20 -O3 -nostdlib` and verifies zero host imports and all
expected kernel and 57-op Graph IR session C ABI exports.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple


# Keep the initial mapping small. Weights, activation buffers and the KV cache
# can exceed 512 MiB together, even when a model's weights alone fit.
_DEFAULT_MAX_MEMORY_MB = 2048


_EXPECTED_EXPORTS = (
    # Memory & runtime metadata
    "kiri_wasm_alloc",
    "kiri_wasm_free",
    "kiri_wasm_heap_bytes",
    "kiri_wasm_alloc_count",
    "kiri_wasm_has_simd128",
    "kiri_wasm_abi_version",
    "kiri_runtime_abi_version",
    "kiri_available_backends",
    "kiri_backend_device_name",
    # Direct fused SIMD kernels
    "kiri_cpu_features",
    "kiri_cpu_init",
    "kiri_cpu_num_threads",
    "kiri_cpu_set_num_threads",
    "kiri_cpu_w4_linear",
    "kiri_cpu_w8_linear",
    "kiri_cpu_e8_linear",
    "kiri_cpu_e8_dequant_rows",
    "kiri_cpu_w4_dequant_rows",
    "kiri_cpu_w8_dequant_rows",
    "kiri_cpu_fwht_block",
    "kiri_cpu_lrq_u_add",
    "kiri_cpu_fwht_e8_linear",
    # Full Graph IR v2 Session C ABI
    "kiri_session_options_default",
    "kiri_generate_config_default",
    "kiri_session_load_memory",
    "kiri_session_free",
    "kiri_session_backend",
    "kiri_session_stats",
    "kiri_wasm_session_naive_bytes",
    "kiri_session_kv_cache_stats",
    "kiri_session_num_inputs",
    "kiri_session_num_outputs",
    "kiri_session_input_info",
    "kiri_session_output_info",
    "kiri_session_set_input",
    "kiri_session_get_output",
    "kiri_session_copy_output",
    "kiri_session_run",
    "kiri_session_reset_state",
    "kiri_session_kv_truncate",
    "kiri_speculative_config_default",
    "kiri_session_generate_speculative",
    "kiri_session_generate",
    "kiri_session_last_error",
)


def _find_clang() -> str:
    env_clang = os.environ.get("KIRI_WASM_CLANG")
    candidates: List[str] = []
    if env_clang:
        candidates.append(env_clang)
    candidates.extend([
        "/opt/homebrew/opt/llvm/bin/clang++",
        "/usr/local/opt/llvm/bin/clang++",
    ])
    path_clang = shutil.which("clang++")
    if path_clang:
        candidates.append(path_clang)

    for cand in candidates:
        if not cand or not Path(cand).is_file():
            continue
        probe = subprocess.run(
            [cand, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if probe.returncode == 0:
            return cand

    raise RuntimeError(
        "Could not find clang++ with wasm32 support. "
        "Install Homebrew LLVM (`brew install llvm lld`) or set KIRI_WASM_CLANG."
    )


def _read_uleb128(data: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return result, pos
        shift += 7


def _inspect_wasm_binary(wasm_path: Path) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Parse WASM import (section 2) and export (section 7) tables with zero dependencies."""
    data = wasm_path.read_bytes()
    if len(data) < 8 or data[:4] != b"\x00asm":
        raise ValueError(f"Not a valid WASM binary: {wasm_path}")

    imports: List[Tuple[str, str]] = []
    exports: List[str] = []
    pos = 8
    n = len(data)
    while pos < n:
        sec_id = data[pos]
        pos += 1
        sec_len, pos = _read_uleb128(data, pos)
        sec_end = pos + sec_len
        if sec_id == 2:  # Import section
            cnt, p = _read_uleb128(data, pos)
            for _ in range(cnt):
                mlen, p = _read_uleb128(data, p)
                mod = data[p : p + mlen].decode("utf-8", errors="replace")
                p += mlen
                nlen, p = _read_uleb128(data, p)
                name = data[p : p + nlen].decode("utf-8", errors="replace")
                p += nlen
                imports.append((mod, name))
                kind = data[p]
                p += 1
                if kind == 0:  # func
                    _, p = _read_uleb128(data, p)
                elif kind == 1:  # table
                    p += 1
                    lim_flags = data[p]
                    p += 1
                    _, p = _read_uleb128(data, p)
                    if lim_flags & 1:
                        _, p = _read_uleb128(data, p)
                elif kind == 2:  # mem
                    lim_flags = data[p]
                    p += 1
                    _, p = _read_uleb128(data, p)
                    if lim_flags & 1:
                        _, p = _read_uleb128(data, p)
                elif kind == 3:  # global
                    p += 2
        elif sec_id == 7:  # Export section
            cnt, p = _read_uleb128(data, pos)
            for _ in range(cnt):
                nlen, p = _read_uleb128(data, p)
                name = data[p : p + nlen].decode("utf-8", errors="replace")
                p += nlen
                p += 1  # kind
                _, p = _read_uleb128(data, p)  # index
                exports.append(name)
        pos = sec_end
    return imports, exports


def build_wasm(
    out_path: Path,
    simd128: bool = True,
    max_memory_mb: int = _DEFAULT_MAX_MEMORY_MB,
    cpp_std: str = "c++20",
) -> Path:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent.parent
    core_dir = repo_root / "core"
    include_dir = repo_root / "include"
    kernels_src = core_dir / "kiri_cpu_kernels.cpp"
    executor_src = core_dir / "kiri_graph_executor.cpp"
    for src in (kernels_src, executor_src):
        if not src.is_file():
            raise FileNotFoundError(f"Missing C++ source: {src}")

    clang = _find_clang()
    max_mem_bytes = max(32, int(max_memory_mb)) * 1024 * 1024

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".wasm.tmp")

    cmd = [
        clang,
        "--target=wasm32",
        "-O3",
        f"-std={cpp_std}",
        "-msimd128" if simd128 else "-mno-simd128",
        "-mbulk-memory",
        "-nostdlib",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-threadsafe-statics",
        f"-I{core_dir}",
        f"-I{include_dir}",
        "-Wl,--no-entry",
        # Omit debug names (including the output filename) and compact padded
        # relocation operands without changing the optimized SIMD instructions.
        "-Wl,--strip-all,--compress-relocations",
        "-Wl,--export-dynamic",
        "-Wl,--export=__stack_pointer",
        "-Wl,--initial-memory=2097152",
        f"-Wl,--max-memory={max_mem_bytes}",
        "-o",
        str(tmp_path),
        str(kernels_src),
        str(executor_src),
    ]

    # Ensure wasm-ld next to clang++ and Homebrew bin are discoverable on PATH
    env = os.environ.copy()
    clang_bin_dir = str(Path(clang).resolve().parent)
    extra_paths = [clang_bin_dir, "/opt/homebrew/bin", "/usr/local/bin"]
    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")

    print(f"[build_wasm] Compiler: {clang}")
    print(f"[build_wasm] Target:   wasm32 ({'simd128' if simd128 else 'scalar'}, {cpp_std}, max_mem={max_memory_mb}MB)")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    if proc.returncode != 0:
        tmp_path.unlink(missing_ok=True)
        err = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"WASM compilation failed:\n{err}")

    os.replace(tmp_path, out_path)

    imports, exports = _inspect_wasm_binary(out_path)
    size_bytes = out_path.stat().st_size
    print(f"[build_wasm] Output:   {out_path} ({size_bytes:,} bytes / {size_bytes / 1024:.1f} KiB)")
    print(f"[build_wasm] Imports:  {len(imports)}")
    if imports:
        raise RuntimeError(f"Expected 0 WASM host imports, found {len(imports)}: {imports}")

    missing = [e for e in _EXPECTED_EXPORTS if e not in exports]
    if missing:
        raise RuntimeError(f"Missing expected WASM exports: {missing}")
    print(f"[build_wasm] Exports:  {len(exports)} verified (all {len(_EXPECTED_EXPORTS)} ABI exports present)")
    return out_path


def main(argv: Optional[List[str]] = None) -> int:
    default_out = Path(__file__).resolve().parent.parent / "dist" / "kiri_runtime.wasm"
    parser = argparse.ArgumentParser(
        description="Compile KIRI freestanding WASM32+SIMD128 kernel + 57-op Graph IR runtime."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_out,
        help=f"Output .wasm file path (default: {default_out})",
    )
    parser.add_argument(
        "--no-simd128",
        action="store_true",
        help="Disable WASM SIMD128 instructions (compile scalar fallback)",
    )
    parser.add_argument(
        "--max-memory-mb",
        type=int,
        default=_DEFAULT_MAX_MEMORY_MB,
        help=f"Maximum WASM linear memory in MiB (default: {_DEFAULT_MAX_MEMORY_MB})",
    )
    parser.add_argument(
        "--std",
        default="c++20",
        help="C++ standard flag (default: c++20)",
    )
    args = parser.parse_args(argv)
    build_wasm(
        out_path=args.output,
        simd128=not args.no_simd128,
        max_memory_mb=args.max_memory_mb,
        cpp_std=args.std,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
