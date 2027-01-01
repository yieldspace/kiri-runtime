#!/usr/bin/env python3
"""Synchronize vendored C++ core sources and Apache 2.0 LICENSE files across bindings.

Usage:
    python3 scripts/sync_vendor.py          # Copy canonical files into binding packages
    python3 scripts/sync_vendor.py --check  # Verify all copies match canonical sources (CI)
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

RUST_VENDOR_ROOT = REPO_ROOT / "bindings" / "rust" / "kiri-runtime-sys" / "vendor"

CORE_FILES: Tuple[str, ...] = (
    "include/kiri_runtime.h",
    "core/kiri_common.hpp",
    "core/kiri_wasm_compat.hpp",
    "core/kiri_e8_decode.hpp",
    "core/kiri_trellis_decode.hpp",
    "core/kiri_wasm_simd.hpp",
    "core/kiri_graph_ir.hpp",
    "core/kiri_safetensors.hpp",
    "core/kiri_cpu_kernels.cpp",
    "core/kiri_graph_executor.cpp",
    "core/kiri_session_internal.hpp",
    "core/hal/kiri_device.hpp",
    "core/graph/kiri_runtime_fusion.hpp",
    "core/backends/metal/kiri_metal_backend.hpp",
    "core/backends/metal/kiri_metal_kernels_src.hpp",
    "core/backends/metal/kiri_metal_executor.mm",
)

LICENSE_TARGETS: Tuple[str, ...] = (
    "bindings/python/LICENSE",
    "bindings/web/LICENSE",
    "bindings/rust/kiri-runtime-sys/LICENSE",
    "bindings/rust/kiri-runtime/LICENSE",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sync_pairs() -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for rel in CORE_FILES:
        pairs.append((REPO_ROOT / rel, RUST_VENDOR_ROOT / rel))
    root_license = REPO_ROOT / "LICENSE"
    for rel in LICENSE_TARGETS:
        pairs.append((root_license, REPO_ROOT / rel))
    return pairs


def sync_all(check: bool = False) -> int:
    pairs = _sync_pairs()
    mismatches: List[str] = []
    updated = 0

    for src, dst in pairs:
        if not src.is_file():
            print(f"ERROR: canonical source missing: {src}", file=sys.stderr)
            return 2

        in_sync = dst.is_file() and _sha256(src) == _sha256(dst)
        if check:
            if not in_sync:
                rel_src = src.relative_to(REPO_ROOT)
                rel_dst = dst.relative_to(REPO_ROOT)
                status = "missing" if not dst.is_file() else "out of date"
                mismatches.append(f"  {rel_dst} ({status}; source: {rel_src})")
        else:
            if not in_sync:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                updated += 1

    # Also verify no unexpected stale files linger inside RUST_VENDOR_ROOT
    expected_vendor = {RUST_VENDOR_ROOT / rel for rel in CORE_FILES}
    if RUST_VENDOR_ROOT.is_dir():
        for existing in sorted(RUST_VENDOR_ROOT.rglob("*")):
            if existing.is_file() and existing not in expected_vendor:
                if check:
                    mismatches.append(
                        f"  {existing.relative_to(REPO_ROOT)} (unexpected extra file in vendor/)"
                    )
                else:
                    existing.unlink()
                    updated += 1

    if check:
        if mismatches:
            print("Vendor/license sync check FAILED:", file=sys.stderr)
            for line in mismatches:
                print(line, file=sys.stderr)
            print("Run `python3 scripts/sync_vendor.py` to fix.", file=sys.stderr)
            return 1
        print(f"OK: {len(pairs)} vendored source & LICENSE files are in sync.")
        return 0

    print(f"Synced {len(pairs)} files ({updated} updated).")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync canonical C++ core sources and LICENSE files into language bindings."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify files are in sync without modifying anything (exit non-zero on drift).",
    )
    args = parser.parse_args(argv)
    return sync_all(check=args.check)


if __name__ == "__main__":
    sys.exit(main())
