#!/usr/bin/env python3
"""Run the tiny 2-layer MLP example using `kiri_runtime.NativeSession` (NumPy only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import kiri_runtime as kr


def main() -> None:
    default_dir = Path(__file__).resolve().parent.parent / "tiny_model"
    parser = argparse.ArgumentParser(description="Run tiny_model with kiri_runtime.NativeSession.")
    parser.add_argument(
        "model_dir",
        nargs="?",
        type=Path,
        default=default_dir,
        help=f"Directory containing kiri_graph.json, model.safetensors, expected_output.json (default: {default_dir})",
    )
    args = parser.parse_args()
    model_dir: Path = args.model_dir

    expected_path = model_dir / "expected_output.json"
    expected_doc = json.loads(expected_path.read_text(encoding="utf-8"))
    x = np.array(expected_doc["input"], dtype=np.float32).reshape(expected_doc["input_shape"])
    expected_y = np.array(expected_doc["expected_output"], dtype=np.float32).reshape(
        expected_doc["output_shape"]
    )

    with kr.NativeSession.load(
        model_dir / "kiri_graph.json",
        model_dir / "model.safetensors",
    ) as sess:
        outputs = sess.run({expected_doc["input_name"]: x})
        y = outputs[expected_doc["output_name"]]
        stats = sess.arena_stats()

    max_diff = float(np.max(np.abs(y - expected_y)))
    formatted = ", ".join(f"{float(v):.6f}" for v in y.ravel())
    print(f"y = [{formatted}]")
    print(
        f"arena_bytes={stats['arena_bytes']} run_alloc_count={stats['run_alloc_count']} "
        f"max_abs_diff={max_diff:.2e}"
    )

    if stats["run_alloc_count"] != 0:
        raise AssertionError(f"Expected 0 run allocations, got {stats['run_alloc_count']}")
    if max_diff >= 1e-5:
        raise AssertionError(f"Output mismatch: max_abs_diff={max_diff}")


if __name__ == "__main__":
    main()
