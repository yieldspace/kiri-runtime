"""Zero-PyTorch verification tests for `kiri-runtime`.

Verifies that `kiri_runtime` imports and executes `Session` + `plan_static_arena`
using only NumPy when PyTorch (`torch`) and `safetensors` are hard-blocked via
`sys.modules["torch"] = None`.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]  # .../kiri-runtime/bindings/python
REPO_ROOT = Path(__file__).resolve().parents[3]  # .../kiri-runtime


def _resolve_target_pkg_dir() -> Path:
    """Return the `kiri_runtime` directory to inspect: installed package if importable outside repo, else source."""
    try:
        import importlib.util

        spec = importlib.util.find_spec("kiri_runtime")
        if spec and spec.origin:
            return Path(spec.origin).resolve().parent
    except Exception:
        pass
    return PKG_ROOT / "kiri_runtime"


def test_core_modules_have_no_top_level_torch_import() -> None:
    """Static AST check: core runtime modules must never import `torch` at top level."""
    pkg_dir = _resolve_target_pkg_dir()
    core_files = [
        pkg_dir / "__init__.py",
        pkg_dir / "ir" / "__init__.py",
        pkg_dir / "ir" / "arena.py",
        pkg_dir / "ir" / "session.py",
        pkg_dir / "ir" / "_native.py",
        pkg_dir / "kernels" / "__init__.py",
        pkg_dir / "kernels" / "_build.py",
    ]
    for py_file in core_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), (
                        f"Top-level `import {alias.name}` found in {py_file}"
                    )
                    assert alias.name != "safetensors" and not alias.name.startswith("safetensors."), (
                        f"Top-level `import {alias.name}` found in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "torch" and not node.module.startswith("torch."), (
                    f"Top-level `from {node.module} import ...` found in {py_file}"
                )
                assert node.module != "safetensors" and not node.module.startswith("safetensors."), (
                    f"Top-level `from {node.module} import ...` found in {py_file}"
                )


def test_no_torch_subprocess_end_to_end() -> None:
    """Run full pure-NumPy `Session` + `plan_static_arena` flow with `torch` blocked."""
    script = r'''
import json
import struct
import sys
import tempfile
from pathlib import Path

# Hard-block PyTorch and safetensors before importing kiri_runtime.
sys.modules["torch"] = None
sys.modules["safetensors"] = None
sys.modules["safetensors.torch"] = None

pkg_root = sys.argv[1]
repo_root = Path(sys.argv[2]).resolve()
use_installed = sys.argv[3] == "1"
if not use_installed and pkg_root not in sys.path:
    sys.path.insert(0, pkg_root)

import numpy as np
import kiri_runtime as kr
from kiri_runtime.kernels import _build

# 1. Verify import succeeded without touching torch.
assert sys.modules.get("torch") is None
assert isinstance(kr.__version__, str) and len(kr.__version__) > 0
assert hasattr(kr, "Session")
assert not hasattr(kr, "NativeSession")
assert not hasattr(kr, "BundleSession")
assert hasattr(kr, "plan_static_arena")

# 2. Verify discovery works in both source checkout and installed wheel.
kr_pkg_dir = Path(kr.__file__).resolve().parent
if use_installed:
    assert not str(kr_pkg_dir).startswith(str(Path(pkg_root).resolve())), (
        f"Expected installed wheel import, got source checkout at {kr_pkg_dir}"
    )
    native_lib = _build.find_native_runtime_lib()
    assert native_lib is not None and native_lib.is_file(), f"Bundled lib missing: {native_lib}"
else:
    assert _build.repo_root() == repo_root, f"{_build.repo_root()} != {repo_root}"
    assert (_build.core_dir() / "kiri_cpu_kernels.cpp").is_file()
assert _build.find_metal_shader() is not None
assert _build.find_cuda_source() is not None
assert _build.find_common_header() is not None

# 3. Verify torch-only exports raise a clear ImportError mentioning kiri-runtime[torch].
for sym in ("SeedVQLinear", "QuantizedLinear", "LRQLinear", "RoPE", "RelShift", "STFT", "ISTFT",
            "LengthRegulate", "KVCacheUpdate",
            "export_kiri_bundle", "set_fused_kernels", "kernel_status"):
    try:
        getattr(kr, sym)
    except ImportError as exc:
        msg = str(exc)
        assert "kiri-runtime[torch]" in msg, f"Expected install hint for {sym}, got: {msg}"
    else:
        raise AssertionError(f"Expected ImportError accessing kiri_runtime.{sym} without torch")

# 4. Build a pure-NumPy binary safetensors buffer (zero torch, zero safetensors package).
def pack_safetensors_numpy(tensors: dict[str, np.ndarray]) -> bytes:
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int8): "I8",
        np.dtype(np.uint8): "U8",
        np.dtype(np.int32): "I32",
        np.dtype(np.int64): "I64",
    }
    header = {}
    chunks = []
    offset = 0
    for name, arr in tensors.items():
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_map[arr_c.dtype],
            "shape": [int(d) for d in arr_c.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)

rng = np.random.default_rng(2026)
D = 16
H = 32
w1 = (rng.standard_normal((H, D)) * 0.25).astype(np.float32)
b1 = (rng.standard_normal((H,)) * 0.05).astype(np.float32)
w2 = (rng.standard_normal((H, H)) * 0.25).astype(np.float32)
b2 = (rng.standard_normal((H,)) * 0.05).astype(np.float32)
w3 = (rng.standard_normal((D, H)) * 0.25).astype(np.float32)
b3 = (rng.standard_normal((D,)) * 0.05).astype(np.float32)

weights_bytes = pack_safetensors_numpy({
    "fc1.weight": w1, "fc1.bias": b1,
    "fc2.weight": w2, "fc2.bias": b2,
    "fc3.weight": w3, "fc3.bias": b3,
})

# 5. Build dynamic-T residual MLP graph IR (T <= 8) and plan static arena.
max_dims = {"T": 8}
tensors_ir = [
    {"id": 0, "name": "x",   "dtype": "f32", "shape": [1, 8, D], "sym_shape": [1, "T", D]},
    {"id": 1, "name": "h1",  "dtype": "f32", "shape": [1, 8, H], "sym_shape": [1, "T", H]},
    {"id": 2, "name": "a1",  "dtype": "f32", "shape": [1, 8, H], "sym_shape": [1, "T", H]},
    {"id": 3, "name": "h2",  "dtype": "f32", "shape": [1, 8, H], "sym_shape": [1, "T", H]},
    {"id": 4, "name": "a2",  "dtype": "f32", "shape": [1, 8, H], "sym_shape": [1, "T", H]},
    {"id": 5, "name": "h3",  "dtype": "f32", "shape": [1, 8, D], "sym_shape": [1, "T", D]},
    {"id": 6, "name": "out", "dtype": "f32", "shape": [1, 8, D], "sym_shape": [1, "T", D]},
]
ops_ir = [
    {"op": "linear", "inputs": [0], "outputs": [1], "weights": {"weight": "fc1.weight", "bias": "fc1.bias"}},
    {"op": "silu",   "inputs": [1], "outputs": [2]},
    {"op": "linear", "inputs": [2], "outputs": [3], "weights": {"weight": "fc2.weight", "bias": "fc2.bias"}},
    {"op": "relu",   "inputs": [3], "outputs": [4]},
    {"op": "linear", "inputs": [4], "outputs": [5], "weights": {"weight": "fc3.weight", "bias": "fc3.bias"}},
    {"op": "add",    "inputs": [0, 5], "outputs": [6]},
]
plan = kr.plan_static_arena(tensors_ir, ops_ir, inputs=[0], outputs=[6], align=64, max_dims=max_dims)
assert plan["arena_bytes"] > 0
assert plan["arena_bytes"] < plan["naive_bytes"], (
    f"Expected arena reuse: arena={plan['arena_bytes']} vs naive={plan['naive_bytes']}"
)

fn_doc = {
    "name": "main",
    "activation_dtype": "f32",
    "arena_bytes": int(plan["arena_bytes"]),
    "naive_bytes": int(plan["naive_bytes"]),
    "num_slots": int(plan["num_slots"]),
    "max_dims": max_dims,
    "inputs": [0],
    "outputs": [6],
    "tensors": tensors_ir,
    "ops": ops_ir,
}
graph_doc = {
    "format": "kiri_graph_ir",
    "version": 2,
    "name": "pure_numpy_dynamic_mlp",
    "default_function": "main",
    "functions": {"main": fn_doc},
    "pipeline": {"type": "single", "function": "main"},
    "metadata": {},
}
graph_bytes = json.dumps(graph_doc).encode("utf-8")

def ref_numpy(x: np.ndarray) -> np.ndarray:
    h1 = x @ w1.T + b1
    a1 = h1 / (1.0 + np.exp(-h1))
    h2 = a1 @ w2.T + b2
    a2 = np.maximum(h2, 0.0)
    h3 = a2 @ w3.T + b3
    return (x + h3).astype(np.float32)

# 6. Execute via NativeSession.load_memory dynamically at T=4 and T=8.
assert kr.Session.is_available(), "Native libkiri_runtime must be available"

with kr.Session.load_memory(graph_bytes, weights_bytes) as sess:
    assert sess.abi_version == 2
    assert sess.input_names == ["x"]
    assert sess.output_names == ["out"]

    for t_len in (4, 8):
        x_in = rng.standard_normal((1, t_len, D)).astype(np.float32)
        expected = ref_numpy(x_in)
        res = sess.run({"x": x_in})
        y_out = res["out"]
        assert isinstance(y_out, np.ndarray)
        assert y_out.shape == (1, t_len, D), f"T={t_len}: unexpected shape {y_out.shape}"
        max_diff = float(np.max(np.abs(y_out - expected)))
        assert max_diff < 1e-5, f"T={t_len}: max_diff={max_diff}"

        stats = sess.arena_stats()
        assert stats["arena_bytes"] < stats["naive_bytes"], f"Unexpected arena stats: {stats}"
        assert stats["run_alloc_count"] == 0, f"Expected zero run allocs, got {stats}"

    # Verify as_torch=True without torch raises clear ImportError.
    try:
        sess.run({"x": np.zeros((1, 4, D), dtype=np.float32)}, as_torch=True)
    except ImportError as exc:
        assert "kiri-runtime[torch]" in str(exc)
    else:
        raise AssertionError("Expected ImportError when as_torch=True without torch")

# 7. Also verify NativeSession.load() from disk works with zero torch.
with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    (td_path / "kiri_graph.json").write_bytes(graph_bytes)
    (td_path / "model.safetensors").write_bytes(weights_bytes)
    with kr.Session.load(td_path) as sess_disk:
        x_in = rng.standard_normal((1, 4, D)).astype(np.float32)
        y_out = sess_disk.run({"x": x_in})["out"]
        assert np.allclose(y_out, ref_numpy(x_in), atol=1e-5)
        st = sess_disk.arena_stats()
        assert st["arena_bytes"] < st["naive_bytes"]
        assert st["run_alloc_count"] == 0

    # 8. Verify Session loads multi-function Graph IR via single shared mmap with zero torch.
    with kr.Session.load(td_path) as bs_single:
        assert bs_single.function_names == ["main"]
        x_in = rng.standard_normal((1, 5, D)).astype(np.float32)
        y_single = bs_single.run_pipeline({"x": x_in})["out"]
        assert np.allclose(y_single, ref_numpy(x_in), atol=1e-5)

    bundle_doc = {
        "format": "kiri_graph_ir",
        "version": 2,
        "name": "pure_numpy_bundle",
        "default_function": "mlp_a",
        "functions": {
            "mlp_a": {**fn_doc, "preferred_backend": "cpu"},
            "mlp_b": {**fn_doc, "preferred_backend": "webgpu"},
        },
        "pipeline": {"type": "single", "function": "mlp_a"},
        "metadata": {"zero_torch": True},
    }
    (td_path / "kiri_graph.json").write_text(json.dumps(bundle_doc), encoding="utf-8")
    with kr.Session.load(td_path) as bs:
        assert bs.function_names == ["mlp_a", "mlp_b"]
        assert bs.metadata == {"zero_torch": True}
        x_in = rng.standard_normal((1, 6, D)).astype(np.float32)
        expected = ref_numpy(x_in)
        assert np.allclose(bs.run_pipeline({"x": x_in})["out"], expected, atol=1e-5)
        assert np.allclose(bs.call("mlp_b", {"x": x_in})["out"], expected, atol=1e-5)
        bs.reset_state()
        bst = bs.arena_stats()
        assert bst["total_run_alloc_count"] == 0

assert sys.modules.get("torch") is None
assert sys.modules.get("safetensors") is None
print(
    f"NO_TORCH_VERIFIED: arena_bytes={plan['arena_bytes']} naive_bytes={plan['naive_bytes']} "
    f"run_alloc_count=0"
)
'''
    env = os.environ.copy()
    target_pkg_dir = _resolve_target_pkg_dir()
    use_installed = not str(target_pkg_dir).startswith(str(PKG_ROOT.resolve()))
    if not use_installed:
        env["PYTHONPATH"] = str(PKG_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script, str(PKG_ROOT), str(REPO_ROOT), "1" if use_installed else "0"],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Zero-torch subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    assert "NO_TORCH_VERIFIED:" in proc.stdout, proc.stdout


if __name__ == "__main__":
    tests = [
        test_core_modules_have_no_top_level_torch_import,
        test_no_torch_subprocess_end_to_end,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} ZERO-TORCH TESTS PASSED")
