#!/usr/bin/env python3
"""Generate a deterministic tiny 2-layer MLP model in KIRI Graph IR format.

Uses only Python standard library + NumPy (zero PyTorch required).

Outputs into `--out-dir` (default: `examples/tiny_model`):
  - `kiri_graph.json`: KIRI Graph IR v1 manifest (`linear -> silu -> linear`)
  - `model.safetensors`: FP32 weights serialized in safetensors format
  - `expected_output.json`: deterministic input tensor and NumPy reference output
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict

import numpy as np


def pack_safetensors(tensors: Dict[str, np.ndarray]) -> bytes:
    """Serialize float32 NumPy arrays into a valid binary safetensors buffer."""
    header = {}
    chunks = []
    offset = 0
    for name, arr in tensors.items():
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr_c.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": [int(d) for d in arr_c.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def generate_tiny_model(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    in_dim = 4
    hidden_dim = 8
    out_dim = 4

    w1 = (rng.standard_normal((hidden_dim, in_dim)) * 0.5).astype(np.float32)
    b1 = (rng.standard_normal((hidden_dim,)) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((out_dim, hidden_dim)) * 0.5).astype(np.float32)
    b2 = (rng.standard_normal((out_dim,)) * 0.1).astype(np.float32)

    weights_bytes = pack_safetensors(
        {
            "fc1.weight": w1,
            "fc1.bias": b1,
            "fc2.weight": w2,
            "fc2.bias": b2,
        }
    )

    graph_doc = {
        "format": "kiri_graph_ir",
        "version": 2,
        "name": "tiny_mlp_2layer",
        "default_function": "main",
        "functions": {
            "main": {
                "name": "main",
                "activation_dtype": "f32",
                "inputs": [0],
                "outputs": [3],
                "tensors": [
                    {"id": 0, "name": "x", "dtype": "f32", "shape": [1, in_dim]},
                    {"id": 1, "name": "h1", "dtype": "f32", "shape": [1, hidden_dim]},
                    {"id": 2, "name": "a1", "dtype": "f32", "shape": [1, hidden_dim]},
                    {"id": 3, "name": "y", "dtype": "f32", "shape": [1, out_dim]},
                ],
                "ops": [
                    {
                        "op": "linear",
                        "inputs": [0],
                        "outputs": [1],
                        "weights": {"weight": "fc1.weight", "bias": "fc1.bias"},
                    },
                    {
                        "op": "silu",
                        "inputs": [1],
                        "outputs": [2],
                    },
                    {
                        "op": "linear",
                        "inputs": [2],
                        "outputs": [3],
                        "weights": {"weight": "fc2.weight", "bias": "fc2.bias"},
                    },
                ],
            }
        },
        "pipeline": {"type": "single", "function": "main"},
        "metadata": {},
    }

    # Deterministic input & FP32 reference output
    x = np.array([[0.5, -0.25, 1.0, -0.75]], dtype=np.float32)
    h1 = x @ w1.T + b1
    a1 = h1 / (1.0 + np.exp(-h1))
    y = (a1 @ w2.T + b2).astype(np.float32)

    expected_doc = {
        "input_name": "x",
        "input_shape": [1, in_dim],
        "input": [float(v) for v in x.ravel()],
        "output_name": "y",
        "output_shape": [1, out_dim],
        "expected_output": [float(v) for v in y.ravel()],
    }

    (out_dir / "kiri_graph.json").write_text(
        json.dumps(graph_doc, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "model.safetensors").write_bytes(weights_bytes)
    (out_dir / "expected_output.json").write_text(
        json.dumps(expected_doc, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Generated tiny MLP model in {out_dir}")
    print(f"  input  x = {[round(v, 6) for v in expected_doc['input']]}")
    print(f"  expect y = {[round(v, 6) for v in expected_doc['expected_output']]}")
    return out_dir


def main() -> None:
    default_out = Path(__file__).resolve().parent / "tiny_model"
    parser = argparse.ArgumentParser(
        description="Generate a tiny deterministic 2-layer MLP for kiri-runtime examples."
    )
    parser.add_argument(
        "out_dir",
        nargs="?",
        type=Path,
        default=default_out,
        help=f"Output directory (default: {default_out})",
    )
    args = parser.parse_args()
    generate_tiny_model(args.out_dir)


if __name__ == "__main__":
    main()
