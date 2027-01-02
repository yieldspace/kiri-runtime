#!/usr/bin/env python3
"""Fixed LLM kernel optimization & end-to-end benchmark harness for kiri-runtime v2.

Zero PyTorch / safetensors dependency (requires only NumPy + stdlib + kiri_runtime).

Suites:
  micro  — Isolated Qwen3-0.6B-shaped ops (W4/W8 GEMV & GEMM, Res+RMS, SwiGLU, GQA SDPA).
  llm    — Synthetic 4-layer Qwen3-geometry W4 decoder block (step_loop + generate).
  model  — Real exported Graph IR bundle via --model-dir (e.g. Qwen3-0.6B bundle).

Examples:
  python3 benchmarks/bench_llm_kernels.py --device metal --suite all
  KIRI_RUNTIME_LIB=build-cuda/libkiri_runtime.so \\
    python3 benchmarks/bench_llm_kernels.py --device cuda --suite all --model-dir /models/qwen3
"""

from __future__ import annotations

import argparse
import json
import mmap
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Allow running directly from a source checkout without pip install.
_REPO_PY = Path(__file__).resolve().parents[1] / "bindings" / "python"
if _REPO_PY.is_dir() and str(_REPO_PY) not in sys.path:
    sys.path.insert(0, str(_REPO_PY))

from kiri_runtime import Session  # noqa: E402


# ---------------------------------------------------------------------------
# Self-contained in-memory safetensors builder (zero external dependencies)
# ---------------------------------------------------------------------------

_NP_TO_ST_DTYPE = {
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("int8"): "I8",
    np.dtype("uint8"): "U8",
    np.dtype("int32"): "I32",
    np.dtype("int64"): "I64",
}


def build_safetensors_bytes(tensors: Dict[str, np.ndarray]) -> bytes:
    header: Dict[str, Any] = {}
    chunks: List[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        c = np.ascontiguousarray(arr)
        st_dt = _NP_TO_ST_DTYPE.get(c.dtype)
        if st_dt is None:
            raise TypeError(f"Unsupported tensor dtype {c.dtype} for '{name}'")
        raw = c.tobytes()
        header[name] = {
            "dtype": st_dt,
            "shape": [int(d) for d in c.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - ((8 + len(hdr_bytes)) % 8)) % 8
    # Note: safetensors header itself starts at byte 8; keep data_base 16-byte aligned.
    total_pad = (16 - ((8 + len(hdr_bytes)) % 16)) % 16
    hdr_padded = hdr_bytes + (b" " * total_pad)
    prefix = len(hdr_padded).to_bytes(8, "little", signed=False)
    del pad
    return b"".join([prefix, hdr_padded, *chunks])


def _ir_and_np_dtype(dtype: str) -> Tuple[str, Any]:
    if dtype == "f16":
        return "f16", np.float16
    return "f32", np.float32


def _make_w4_weights(
    rng: np.random.Generator, prefix: str, N: int, K: int, gs: int, scale_std: float = 0.03
) -> Dict[str, np.ndarray]:
    n_g = (K + gs - 1) // gs
    q = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    s = (rng.uniform(0.5, 1.5, size=(N, n_g)) * scale_std).astype(np.float32)
    return {f"{prefix}.q": q, f"{prefix}.s": s}


def _make_w8_weights(
    rng: np.random.Generator, prefix: str, N: int, K: int, gs: int, scale_std: float = 0.01
) -> Dict[str, np.ndarray]:
    n_g = (K + gs - 1) // gs
    q = rng.integers(-64, 64, size=(N, K), dtype=np.int8)
    s = (rng.uniform(0.5, 1.5, size=(N, n_g)) * scale_std).astype(np.float32)
    return {f"{prefix}.q": q, f"{prefix}.s": s}


def _single_function_ir(function: Dict[str, Any]) -> str:
    """Wrap the measured function in a Graph IR bundle for Session.from_memory."""
    name = function.get("name") or "main"
    return json.dumps(
        {"format": "kiri_graph_ir", "version": 2, "default_function": name, "functions": {name: function}},
        separators=(",", ":"),
    )


def _time_session_run(
    sess: Session, inputs: Dict[str, np.ndarray], warmup: int, iters: int
) -> Tuple[float, float, float, Dict[str, np.ndarray]]:
    out: Dict[str, np.ndarray] = {}
    for _ in range(warmup):
        out = sess.run(inputs)
    times_us: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(inputs)
        times_us.append((time.perf_counter() - t0) * 1e6)
    arr = np.asarray(times_us, dtype=np.float64)
    return float(np.median(arr)), float(np.min(arr)), float(np.mean(arr)), out


def _errors(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    diff = af - bf
    max_abs = float(np.max(np.abs(diff)))
    denom = float(np.linalg.norm(af))
    rel_l2 = float(np.linalg.norm(diff)) / max(denom, 1e-8)
    return max_abs, rel_l2


def _check_dispatch(st: Dict[str, Any], device: str, verify: bool, label: str) -> None:
    if not verify:
        return
    if int(st["run_alloc_count"]) != 0:
        raise RuntimeError(f"[{label}] expected run_alloc_count == 0, got {st['run_alloc_count']}")
    if device in ("cuda", "metal"):
        if int(st["cpu_fallback_ops"]) != 0:
            raise RuntimeError(f"[{label}] expected cpu_fallback_ops == 0, got {st['cpu_fallback_ops']}")
        if int(st["gpu_ops_dispatched"]) <= 0:
            raise RuntimeError(f"[{label}] expected gpu_ops_dispatched > 0, got {st['gpu_ops_dispatched']}")


def _check_parity(diff: float, rel_l2: float, tol: float, rel_tol: float, verify: bool, label: str) -> None:
    if verify and (diff > tol and rel_l2 > rel_tol):
        raise RuntimeError(f"[{label}] max_abs_diff={diff:.3e} (> {tol:.3e}) and rel_l2={rel_l2:.3e} (> {rel_tol:.3e})")


def _resolve_device(requested: str) -> str:
    avail = Session.available_backends()
    req = requested.lower()
    if req == "auto":
        for cand in ("cuda", "metal", "cpu"):
            if cand in avail:
                return cand
        return "cpu"
    if req not in avail:
        raise RuntimeError(f"Requested device={req!r} not available on this host (available={avail})")
    return req


# ---------------------------------------------------------------------------
# Suite 1: Isolated Qwen3-0.6B-shaped Microbenchmarks
# ---------------------------------------------------------------------------


def _build_linear_case(
    rng: np.random.Generator,
    kind: str,
    M: int,
    N: int,
    K: int,
    gs: int,
    ir_dt: str,
    np_dt: Any,
) -> Tuple[str, bytes, Dict[str, np.ndarray], int, float, str]:
    if kind == "w4":
        w = _make_w4_weights(rng, "w", N, K, gs)
        w_bytes = N * (K // 2) + N * ((K + gs - 1) // gs) * 4
    else:
        w = _make_w8_weights(rng, "w", N, K, gs)
        w_bytes = N * K + N * ((K + gs - 1) // gs) * 4
    elem_b = 2 if ir_dt == "f16" else 4
    tot_bytes = w_bytes + (M * K + M * N) * elem_b
    flops = 2.0 * float(M) * float(N) * float(K)
    ir = {
        "name": f"{kind}_{M}x{N}x{K}",
        "inputs": [0],
        "outputs": [1],
        "tensors": [
            {"id": 0, "name": "x", "dtype": ir_dt, "shape": [1, M, K]},
            {"id": 1, "name": "y", "dtype": ir_dt, "shape": [1, M, N]},
        ],
        "ops": [
            {
                "op": f"{kind}_linear",
                "inputs": [0],
                "outputs": [1],
                "weights": {"qweight": "w.q", "scales": "w.s"},
                "attrs": {"group_size": gs, "symmetric": True},
            }
        ],
    }
    x = rng.standard_normal((1, M, K)).astype(np_dt)
    return _single_function_ir(ir), build_safetensors_bytes(w), {"x": x}, tot_bytes, flops, "y"


def _build_res_rms_case(
    rng: np.random.Generator, M: int, D: int, ir_dt: str, np_dt: Any
) -> Tuple[str, bytes, Dict[str, np.ndarray], int, float, str]:
    elem_b = 2 if ir_dt == "f16" else 4
    w = {"rms.w": rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)}
    tot_bytes = (3 * M * D) * elem_b + D * 4
    flops = 5.0 * float(M) * float(D)
    ir = {
        "name": f"res_rms_{M}x{D}",
        "inputs": [0, 1],
        "outputs": [2, 3],
        "tensors": [
            {"id": 0, "name": "a", "dtype": ir_dt, "shape": [1, M, D]},
            {"id": 1, "name": "b", "dtype": ir_dt, "shape": [1, M, D]},
            {"id": 2, "name": "sum", "dtype": ir_dt, "shape": [1, M, D]},
            {"id": 3, "name": "norm", "dtype": ir_dt, "shape": [1, M, D]},
        ],
        "ops": [
            {"op": "add", "inputs": [0, 1], "outputs": [2], "weights": {}},
            {"op": "rms_norm", "inputs": [2], "outputs": [3], "weights": {"weight": "rms.w"}, "attrs": {"eps": 1e-6}},
        ],
    }
    a = rng.standard_normal((1, M, D)).astype(np_dt)
    b = rng.standard_normal((1, M, D)).astype(np_dt)
    return _single_function_ir(ir), build_safetensors_bytes(w), {"a": a, "b": b}, tot_bytes, flops, "norm"


def _build_swiglu_case(
    rng: np.random.Generator, M: int, D: int, ir_dt: str, np_dt: Any
) -> Tuple[str, bytes, Dict[str, np.ndarray], int, float, str]:
    elem_b = 2 if ir_dt == "f16" else 4
    w = {"dummy": np.zeros((1,), dtype=np.float32)}
    tot_bytes = (3 * M * D) * elem_b
    flops = 5.0 * float(M) * float(D)
    ir = {
        "name": f"swiglu_{M}x{D}",
        "inputs": [0, 1],
        "outputs": [3],
        "tensors": [
            {"id": 0, "name": "g", "dtype": ir_dt, "shape": [1, M, D]},
            {"id": 1, "name": "u", "dtype": ir_dt, "shape": [1, M, D]},
            {"id": 2, "name": "gs", "dtype": ir_dt, "shape": [1, M, D]},
            {"id": 3, "name": "y", "dtype": ir_dt, "shape": [1, M, D]},
        ],
        "ops": [
            {"op": "silu", "inputs": [0], "outputs": [2], "weights": {}},
            {"op": "mul", "inputs": [2, 1], "outputs": [3], "weights": {}},
        ],
    }
    g = rng.standard_normal((1, M, D)).astype(np_dt)
    u = rng.standard_normal((1, M, D)).astype(np_dt)
    return _single_function_ir(ir), build_safetensors_bytes(w), {"g": g, "u": u}, tot_bytes, flops, "y"


def _run_gqa_sdpa_case(
    rng: np.random.Generator,
    device: str,
    ir_dt: str,
    np_dt: Any,
    H: int,
    H_kv: int,
    Dh: int,
    kv_len: int,
    warmup: int,
    iters: int,
    verify: bool,
) -> Dict[str, Any]:
    elem_b = 2 if ir_dt == "f16" else 4
    max_len = kv_len + warmup + iters + 8
    w_buf = build_safetensors_bytes({"dummy": np.zeros((1,), dtype=np.float32)})
    ir = _single_function_ir(
        {
            "name": f"gqa_sdpa_kv{kv_len}",
            "inputs": [0, 1, 2],
            "outputs": [5],
            "tensors": [
                {"id": 0, "name": "q", "dtype": ir_dt, "shape": [1, H, 1, Dh]},
                {"id": 1, "name": "k_new", "dtype": ir_dt, "shape": [1, H_kv, 1, Dh]},
                {"id": 2, "name": "v_new", "dtype": ir_dt, "shape": [1, H_kv, 1, Dh]},
                {"id": 3, "name": "kc", "dtype": ir_dt, "shape": [1, H_kv, max_len, Dh], "sym_shape": [1, H_kv, "T_kv", Dh]},
                {"id": 4, "name": "vc", "dtype": ir_dt, "shape": [1, H_kv, max_len, Dh], "sym_shape": [1, H_kv, "T_kv", Dh]},
                {"id": 5, "name": "y", "dtype": ir_dt, "shape": [1, H, 1, Dh]},
            ],
            "ops": [
                {"op": "kv_cache_update", "inputs": [1], "outputs": [3], "weights": {}, "attrs": {"axis": 2, "max_len": max_len, "slot": "k0"}},
                {"op": "kv_cache_update", "inputs": [2], "outputs": [4], "weights": {}, "attrs": {"axis": 2, "max_len": max_len, "slot": "v0"}},
                {"op": "sdpa", "inputs": [0, 3, 4], "outputs": [5], "weights": {}, "attrs": {"causal": True}},
            ],
        }
    )
    q = rng.standard_normal((1, H, 1, Dh)).astype(np_dt)
    k = rng.standard_normal((1, H_kv, 1, Dh)).astype(np_dt)
    v = rng.standard_normal((1, H_kv, 1, Dh)).astype(np_dt)
    inp = {"q": q, "k_new": k, "v_new": v}

    diff = 0.0
    rel_l2 = 0.0
    if verify and device != "cpu":
        with Session.from_memory(ir, w_buf, copy_weights=True, device="cpu") as sc, \
             Session.from_memory(ir, w_buf, copy_weights=True, device=device) as sd:
            sc.reset_state()
            sd.reset_state()
            for _ in range(min(kv_len, 16)):
                oc = sc.run(inp)["y"]
                od = sd.run(inp)["y"]
            diff, rel_l2 = _errors(oc, od)
            tol = 1e-2 if ir_dt == "f16" else 1e-4
            _check_parity(diff, rel_l2, tol, 2e-3 if ir_dt == "f16" else 1e-4, verify, f"gqa_sdpa_kv{kv_len}")

    with Session.from_memory(ir, w_buf, copy_weights=True, device=device) as sess:
        sess.reset_state()
        for _ in range(kv_len - 1):
            sess.run(inp)
        med_us, min_us, avg_us, _ = _time_session_run(sess, inp, warmup, iters)
        st = sess.stats()
        _check_dispatch(st, device, verify, f"gqa_sdpa_kv{kv_len}")

    # Effective bytes: reading K + V cache of length kv_len (plus small Q/out)
    tot_bytes = (2 * H_kv * kv_len * Dh + 2 * H * Dh) * elem_b
    flops = 4.0 * float(H) * float(kv_len) * float(Dh)
    gbps = (tot_bytes / 1e9) / (med_us / 1e6) if med_us > 0 else 0.0
    gflops = (flops / 1e9) / (med_us / 1e6) if med_us > 0 else 0.0
    return {
        "name": f"gqa_sdpa_kv{kv_len}",
        "med_us": med_us,
        "min_us": min_us,
        "avg_us": avg_us,
        "bytes": tot_bytes,
        "gbps": gbps,
        "gflops": gflops,
        "max_abs_diff": diff,
        "rel_l2": rel_l2,
        "gpu_ops": int(st["gpu_ops_dispatched"]),
        "cpu_fallback_ops": int(st["cpu_fallback_ops"]),
        "run_allocs": int(st["run_alloc_count"]),
    }


def run_micro_suite(device: str, dtype: str, warmup: int, iters: int, verify: bool) -> List[Dict[str, Any]]:
    ir_dt, np_dt = _ir_and_np_dtype(dtype)
    rng = np.random.default_rng(20260701)
    cases: List[Tuple[str, str, bytes, Dict[str, np.ndarray], int, float, str, float]] = []

    def add_lin(name: str, kind: str, M: int, N: int, K: int, gs: int = 128) -> None:
        ir, wb, inp, tb, fl, oname = _build_linear_case(rng, kind, M, N, K, gs, ir_dt, np_dt)
        # M > 8 on GPU uses WMMA half TensorCores, which have ~1e-3..1e-2 error vs FP32.
        tol = 2e-2 if (ir_dt == "f16" or (M > 8 and device in ("cuda", "metal"))) else 5e-4
        cases.append((name, ir, wb, inp, tb, fl, oname, tol))

    add_lin("w4_gemv_qkv", "w4", 1, 4096, 1024, 128)
    add_lin("w4_gemv_oproj", "w4", 1, 1024, 2048, 128)
    add_lin("w4_gemv_gateup", "w4", 1, 6144, 1024, 128)
    add_lin("w4_gemv_down", "w4", 1, 1024, 3072, 128)
    add_lin("w4_gemv_lmhead", "w4", 1, 151936, 1024, 128)
    add_lin("w4_gemm_gateup_m64", "w4", 64, 6144, 1024, 128)
    add_lin("w4_gemm_down_m64", "w4", 64, 1024, 3072, 128)
    add_lin("w8_gemv_gateup", "w8", 1, 6144, 1024, 128)
    add_lin("w8_gemm_gateup_m64", "w8", 64, 6144, 1024, 128)

    for M in (1, 64):
        ir, wb, inp, tb, fl, oname = _build_res_rms_case(rng, M, 1024, ir_dt, np_dt)
        cases.append((f"fused_res_rms_m{M}", ir, wb, inp, tb, fl, oname, 1e-2 if ir_dt == "f16" else 1e-4))
    for M in (1, 64):
        ir, wb, inp, fl_name, tb, fl = None, None, None, None, 0, 0.0
        ir, wb, inp, tb, fl, oname = _build_swiglu_case(rng, M, 3072, ir_dt, np_dt)
        del fl_name
        cases.append((f"fused_swiglu_m{M}", ir, wb, inp, tb, fl, oname, 1e-2 if ir_dt == "f16" else 1e-4))

    results: List[Dict[str, Any]] = []
    print(f"\n=== MICRO BENCHMARKS (device={device}, dtype={dtype}, warmup={warmup}, iters={iters}) ===")
    print(f"{'Kernel':<22} {'Med(us)':>9} {'Min(us)':>9} {'GB/s':>9} {'GFLOP/s':>9} {'MaxDiff':>10} {'GPU':>4} {'FB':>3} {'All':>4}")
    print("-" * 92)

    for name, ir, wb, inp, tb, fl, oname, tol in cases:
        diff = 0.0
        rel_l2 = 0.0
        with Session.from_memory(ir, wb, copy_weights=True, device=device) as sess:
            med_us, min_us, avg_us, out_dev = _time_session_run(sess, inp, warmup, iters)
            st = sess.stats()
            _check_dispatch(st, device, verify, name)
        if verify and device != "cpu":
            with Session.from_memory(ir, wb, copy_weights=True, device="cpu") as sc:
                out_cpu = sc.run(inp)
            diff, rel_l2 = _errors(out_cpu[oname], out_dev[oname])
            rel_tol = 5e-3 if tol >= 1e-2 else 1e-4
            _check_parity(diff, rel_l2, tol, rel_tol, verify, name)
        gbps = (tb / 1e9) / (med_us / 1e6) if med_us > 0 else 0.0
        gflops = (fl / 1e9) / (med_us / 1e6) if med_us > 0 else 0.0
        rec = {
            "name": name,
            "med_us": med_us,
            "min_us": min_us,
            "avg_us": avg_us,
            "bytes": tb,
            "gbps": gbps,
            "gflops": gflops,
            "max_abs_diff": diff,
            "rel_l2": rel_l2,
            "gpu_ops": int(st["gpu_ops_dispatched"]),
            "cpu_fallback_ops": int(st["cpu_fallback_ops"]),
            "run_allocs": int(st["run_alloc_count"]),
        }
        results.append(rec)
        print(
            f"{name:<22} {med_us:>9.1f} {min_us:>9.1f} {gbps:>9.1f} {gflops:>9.1f} "
            f"{diff:>10.2e} {rec['gpu_ops']:>4} {rec['cpu_fallback_ops']:>3} {rec['run_allocs']:>4}"
        )

    for kv_len in (128, 1024):
        rec = _run_gqa_sdpa_case(rng, device, ir_dt, np_dt, 16, 8, 128, kv_len, warmup, iters, verify)
        results.append(rec)
        print(
            f"{rec['name']:<22} {rec['med_us']:>9.1f} {rec['min_us']:>9.1f} {rec['gbps']:>9.1f} "
            f"{rec['gflops']:>9.1f} {rec['max_abs_diff']:>10.2e} {rec['gpu_ops']:>4} {rec['cpu_fallback_ops']:>3} {rec['run_allocs']:>4}"
        )

    return results


# ---------------------------------------------------------------------------
# Suite 2: Synthetic 4-Layer Qwen3-Geometry W4 Decoder Block
# ---------------------------------------------------------------------------


def _build_synth_llm_4l(
    dtype: str = "f32",
    n_layers: int = 4,
    D: int = 1024,
    H: int = 16,
    H_kv: int = 8,
    Dh: int = 128,
    D_ff: int = 3072,
    V: int = 16384,
    gs: int = 128,
    max_kv: int = 256,
) -> Tuple[str, bytes, int]:
    ir_dt, _ = _ir_and_np_dtype(dtype)
    rng = np.random.default_rng(20260702)
    weights: Dict[str, np.ndarray] = {}
    D_q = H * Dh
    D_kv = H_kv * Dh

    weights.update(_make_w4_weights(rng, "emb", V, D, gs, scale_std=0.05))
    weights.update(_make_w4_weights(rng, "lm", V, D, gs, scale_std=0.02))
    weights["final_rms.w"] = rng.uniform(0.9, 1.1, size=(D,)).astype(np.float32)

    tensors: List[Dict[str, Any]] = []
    ops: List[Dict[str, Any]] = []

    def add_t(name: str, dt: str, shape: List[int], sym_shape: Optional[List[Any]] = None) -> int:
        tid = len(tensors)
        td: Dict[str, Any] = {"id": tid, "name": name, "dtype": dt, "shape": shape}
        if sym_shape is not None:
            td["sym_shape"] = sym_shape
        tensors.append(td)
        return tid

    t_tok = add_t("input_ids", "i64", [1, 1])
    t_pos = add_t("pos_offset", "i64", [1])
    h = add_t("h0", ir_dt, [1, 1, D])
    ops.append(
        {
            "op": "embedding",
            "inputs": [t_tok],
            "outputs": [h],
            "weights": {"qweight": "emb.q", "scales": "emb.s"},
            "attrs": {"vocab_size": V, "dim": D, "group_size": gs},
        }
    )

    for li in range(n_layers):
        p = f"l{li}"
        weights[f"{p}.rms1.w"] = rng.uniform(0.9, 1.1, size=(D,)).astype(np.float32)
        weights[f"{p}.rms2.w"] = rng.uniform(0.9, 1.1, size=(D,)).astype(np.float32)
        weights.update(_make_w4_weights(rng, f"{p}.q", D_q, D, gs))
        weights.update(_make_w4_weights(rng, f"{p}.k", D_kv, D, gs))
        weights.update(_make_w4_weights(rng, f"{p}.v", D_kv, D, gs))
        weights.update(_make_w4_weights(rng, f"{p}.o", D, D_q, gs))
        weights.update(_make_w4_weights(rng, f"{p}.g", D_ff, D, gs))
        weights.update(_make_w4_weights(rng, f"{p}.u", D_ff, D, gs))
        weights.update(_make_w4_weights(rng, f"{p}.d", D, D_ff, gs))

        n1 = add_t(f"{p}_n1", ir_dt, [1, 1, D])
        q0 = add_t(f"{p}_q0", ir_dt, [1, 1, D_q])
        k0 = add_t(f"{p}_k0", ir_dt, [1, 1, D_kv])
        v0 = add_t(f"{p}_v0", ir_dt, [1, 1, D_kv])
        q1 = add_t(f"{p}_q1", ir_dt, [1, 1, H, Dh])
        k1 = add_t(f"{p}_k1", ir_dt, [1, 1, H_kv, Dh])
        v1 = add_t(f"{p}_v1", ir_dt, [1, 1, H_kv, Dh])
        q2 = add_t(f"{p}_q2", ir_dt, [1, H, 1, Dh])
        k2 = add_t(f"{p}_k2", ir_dt, [1, H_kv, 1, Dh])
        v2 = add_t(f"{p}_v2", ir_dt, [1, H_kv, 1, Dh])
        qr = add_t(f"{p}_qr", ir_dt, [1, H, 1, Dh])
        kr = add_t(f"{p}_kr", ir_dt, [1, H_kv, 1, Dh])
        kc = add_t(f"{p}_kc", ir_dt, [1, H_kv, max_kv, Dh], [1, H_kv, "T_kv", Dh])
        vc = add_t(f"{p}_vc", ir_dt, [1, H_kv, max_kv, Dh], [1, H_kv, "T_kv", Dh])
        ao = add_t(f"{p}_ao", ir_dt, [1, H, 1, Dh])
        ao1 = add_t(f"{p}_ao1", ir_dt, [1, 1, H, Dh])
        ao2 = add_t(f"{p}_ao2", ir_dt, [1, 1, D_q])
        opj = add_t(f"{p}_op", ir_dt, [1, 1, D])
        r1 = add_t(f"{p}_r1", ir_dt, [1, 1, D])
        n2 = add_t(f"{p}_n2", ir_dt, [1, 1, D])
        g0 = add_t(f"{p}_g0", ir_dt, [1, 1, D_ff])
        g1 = add_t(f"{p}_g1", ir_dt, [1, 1, D_ff])
        u0 = add_t(f"{p}_u0", ir_dt, [1, 1, D_ff])
        sw = add_t(f"{p}_sw", ir_dt, [1, 1, D_ff])
        dn = add_t(f"{p}_dn", ir_dt, [1, 1, D])
        r2 = add_t(f"{p}_r2", ir_dt, [1, 1, D])

        ops.extend(
            [
                {"op": "rms_norm", "inputs": [h], "outputs": [n1], "weights": {"weight": f"{p}.rms1.w"}, "attrs": {"eps": 1e-6}},
                {"op": "w4_linear", "inputs": [n1], "outputs": [q0], "weights": {"qweight": f"{p}.q.q", "scales": f"{p}.q.s"}, "attrs": {"group_size": gs, "symmetric": True}},
                {"op": "reshape", "inputs": [q0], "outputs": [q1], "weights": {}},
                {"op": "w4_linear", "inputs": [n1], "outputs": [k0], "weights": {"qweight": f"{p}.k.q", "scales": f"{p}.k.s"}, "attrs": {"group_size": gs, "symmetric": True}},
                {"op": "reshape", "inputs": [k0], "outputs": [k1], "weights": {}},
                {"op": "w4_linear", "inputs": [n1], "outputs": [v0], "weights": {"qweight": f"{p}.v.q", "scales": f"{p}.v.s"}, "attrs": {"group_size": gs, "symmetric": True}},
                {"op": "reshape", "inputs": [v0], "outputs": [v1], "weights": {}},
                {"op": "transpose", "inputs": [q1], "outputs": [q2], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
                {"op": "transpose", "inputs": [k1], "outputs": [k2], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
                {"op": "transpose", "inputs": [v1], "outputs": [v2], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
                {"op": "rope", "inputs": [q2, t_pos], "outputs": [qr], "weights": {}, "attrs": {"layout": "bhtd", "theta": 1000000.0, "offset": 0, "interleaved": False}},
                {"op": "rope", "inputs": [k2, t_pos], "outputs": [kr], "weights": {}, "attrs": {"layout": "bhtd", "theta": 1000000.0, "offset": 0, "interleaved": False}},
                {"op": "kv_cache_update", "inputs": [kr], "outputs": [kc], "weights": {}, "attrs": {"axis": 2, "max_len": max_kv, "slot": f"k{li}"}},
                {"op": "kv_cache_update", "inputs": [v2], "outputs": [vc], "weights": {}, "attrs": {"axis": 2, "max_len": max_kv, "slot": f"v{li}"}},
                {"op": "sdpa", "inputs": [qr, kc, vc], "outputs": [ao], "weights": {}, "attrs": {"causal": True}},
                {"op": "transpose", "inputs": [ao], "outputs": [ao1], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
                {"op": "reshape", "inputs": [ao1], "outputs": [ao2], "weights": {}},
                {"op": "w4_linear", "inputs": [ao2], "outputs": [opj], "weights": {"qweight": f"{p}.o.q", "scales": f"{p}.o.s"}, "attrs": {"group_size": gs, "symmetric": True}},
                {"op": "add", "inputs": [h, opj], "outputs": [r1], "weights": {}},
                {"op": "rms_norm", "inputs": [r1], "outputs": [n2], "weights": {"weight": f"{p}.rms2.w"}, "attrs": {"eps": 1e-6}},
                {"op": "w4_linear", "inputs": [n2], "outputs": [g0], "weights": {"qweight": f"{p}.g.q", "scales": f"{p}.g.s"}, "attrs": {"group_size": gs, "symmetric": True}},
                {"op": "silu", "inputs": [g0], "outputs": [g1], "weights": {}},
                {"op": "w4_linear", "inputs": [n2], "outputs": [u0], "weights": {"qweight": f"{p}.u.q", "scales": f"{p}.u.s"}, "attrs": {"group_size": gs, "symmetric": True}},
                {"op": "mul", "inputs": [g1, u0], "outputs": [sw], "weights": {}},
                {"op": "w4_linear", "inputs": [sw], "outputs": [dn], "weights": {"qweight": f"{p}.d.q", "scales": f"{p}.d.s"}, "attrs": {"group_size": gs, "symmetric": True}},
                {"op": "add", "inputs": [r1, dn], "outputs": [r2], "weights": {}},
            ]
        )
        h = r2

    fn_rms = add_t("final_rms", ir_dt, [1, 1, D])
    logits = add_t("logits", ir_dt, [1, 1, V])
    ops.extend(
        [
            {"op": "rms_norm", "inputs": [h], "outputs": [fn_rms], "weights": {"weight": "final_rms.w"}, "attrs": {"eps": 1e-6}},
            {"op": "w4_linear", "inputs": [fn_rms], "outputs": [logits], "weights": {"qweight": "lm.q", "scales": "lm.s"}, "attrs": {"group_size": gs, "symmetric": True}},
        ]
    )

    ir = {
        "name": f"synth_qwen3_{n_layers}l_w4",
        "inputs": [t_tok, t_pos],
        "outputs": [logits],
        "tensors": tensors,
        "ops": ops,
    }
    w_bytes = build_safetensors_bytes(weights)
    return _single_function_ir(ir), w_bytes, len(w_bytes)


def _bench_llm_session(
    label: str,
    g_bytes: bytes,
    w_buf: Any,
    device: str,
    prompt: Sequence[int],
    n_steps: int,
    n_gen: int,
    verify: bool,
    tol: float,
) -> Dict[str, Any]:
    print(f"\n=== {label} (device={device}) ===")
    with Session.from_memory(g_bytes, w_buf, copy_weights=False, device=device) as sd:
        pos_in = "pos_offset" if "pos_offset" in sd.input_names else None
        max_diff = 0.0
        max_rel_l2 = 0.0
        gen_match = True

        if verify and device != "cpu":
            with Session.from_memory(g_bytes, w_buf, copy_weights=False, device="cpu") as sc:
                sc.reset_state()
                sd.reset_state()
                for step, tok in enumerate(prompt):
                    inp = {"input_ids": np.array([[tok]], dtype=np.int64)}
                    if pos_in:
                        inp[pos_in] = np.array([step], dtype=np.int64)
                    lc = sc.run(inp)["logits"]
                    ld = sd.run(inp)["logits"]
                    d, rl = _errors(lc, ld)
                    max_diff = max(max_diff, d)
                    max_rel_l2 = max(max_rel_l2, rl)
                    tc = int(np.argmax(lc.reshape(-1)))
                    td = int(np.argmax(ld.reshape(-1)))
                    if tc != td:
                        print(f"  WARN step {step}: top1 mismatch cpu={tc} {device}={td} (max_diff={d:.3e})")
                _check_parity(max_diff, max_rel_l2, tol, 5e-3, verify, label)

                sc.reset_state()
                sd.reset_state()
                toks_c = sc.generate(list(prompt), pos_input=pos_in, max_new_tokens=16, temperature=0.0)
                toks_d = sd.generate(list(prompt), pos_input=pos_in, max_new_tokens=16, temperature=0.0)
                gen_match = toks_c == toks_d
                print(f"  parity(4 steps): max_diff={max_diff:.3e} | generate(16) match={gen_match}")
                if not gen_match:
                    raise RuntimeError(f"[{label}] generate(16) mismatch: cpu={toks_c} vs {device}={toks_d}")

        # Warmup step_loop
        sd.reset_state()
        for step in range(min(5, n_steps)):
            inp = {"input_ids": np.array([[prompt[step % len(prompt)]]], dtype=np.int64)}
            if pos_in:
                inp[pos_in] = np.array([step], dtype=np.int64)
            sd.run(inp)
        st = sd.stats()
        _check_dispatch(st, device, verify, label)

        # Timed step_loop
        sd.reset_state()
        times_ms: List[float] = []
        for step in range(n_steps):
            inp = {"input_ids": np.array([[prompt[step % len(prompt)]]], dtype=np.int64)}
            if pos_in:
                inp[pos_in] = np.array([step], dtype=np.int64)
            t0 = time.perf_counter()
            sd.run(inp)
            times_ms.append((time.perf_counter() - t0) * 1e3)
        arr = np.asarray(times_ms[min(10, n_steps // 5) :], dtype=np.float64)
        step_med = float(np.median(arr))
        step_min = float(np.min(arr))
        step_avg = float(np.mean(arr))

        # Timed generate()
        sd.reset_state()
        t0 = time.perf_counter()
        gen_toks = sd.generate(list(prompt), pos_input=pos_in, max_new_tokens=n_gen, temperature=0.0)
        gen_ms = (time.perf_counter() - t0) * 1e3
        ms_per_step = gen_ms / max(1, len(prompt) + max(0, len(gen_toks) - 1))
        gen_tps = (len(gen_toks) * 1000.0 / gen_ms) if gen_ms > 0 else 0.0

        print(
            f"  stats: backend={st['backend']} ({sd.device_name}) ops={st['ops_before']}->{st['ops_after']} "
            f"gpu={st['gpu_ops_dispatched']} fb={st['cpu_fallback_ops']} repacked={st['repacked_bytes'] / 1e6:.1f}MB "
            f"allocs={st['run_alloc_count']}"
        )
        print(
            f"  step_loop({n_steps}): avg={step_avg:.3f}ms med={step_med:.3f}ms min={step_min:.3f}ms "
            f"({1000.0 / step_med:.1f} tok/s med)"
        )
        print(
            f"  generate({n_gen}): total={gen_ms:.2f}ms ({gen_tps:.1f} tok/s incl prefill, "
            f"{ms_per_step:.3f} ms/step)"
        )
        return {
            "label": label,
            "device": st["backend"],
            "device_name": sd.device_name,
            "ops_before": int(st["ops_before"]),
            "ops_after": int(st["ops_after"]),
            "gpu_ops": int(st["gpu_ops_dispatched"]),
            "cpu_fallback_ops": int(st["cpu_fallback_ops"]),
            "repacked_bytes": int(st["repacked_bytes"]),
            "run_allocs": int(st["run_alloc_count"]),
            "max_abs_diff": max_diff,
            "gen_match": gen_match,
            "step_avg_ms": step_avg,
            "step_med_ms": step_med,
            "step_min_ms": step_min,
            "step_med_tps": 1000.0 / step_med if step_med > 0 else 0.0,
            "gen_total_ms": gen_ms,
            "gen_ms_per_step": ms_per_step,
            "gen_tps": gen_tps,
        }


def run_llm_suite(device: str, dtype: str, verify: bool) -> Dict[str, Any]:
    ir, w_bytes, w_len = _build_synth_llm_4l(dtype=dtype)
    del w_len
    tol = 5e-2 if dtype == "f16" else 5e-3
    return _bench_llm_session(
        label=f"SYNTH 4L QWEN3-GEOM W4 ({dtype})",
        g_bytes=ir.encode("utf-8"),
        w_buf=w_bytes,
        device=device,
        prompt=[1, 7, 13, 29],
        n_steps=40 if device == "cpu" else 80,
        n_gen=16 if device == "cpu" else 32,
        verify=verify,
        tol=tol,
    )


def run_model_suite(model_dir: str, device: str, verify: bool) -> Dict[str, Any]:
    mdir = Path(model_dir)
    raw = json.loads((mdir / "kiri_graph.json").read_text(encoding="utf-8"))
    functions = raw.get("functions")
    if raw.get("version") != 2 or not functions:
        raise ValueError("Expected a Graph IR v2 bundle with a non-empty functions map")
    fn_doc = functions.get("decode_step") or functions[raw.get("default_function") or next(iter(functions))]
    # Earlier v2 exporters repeated the legacy version tag inside each function.
    # The bundle owns the version; benchmark only its decode function.
    if fn_doc.get("version") == 1:
        fn_doc.pop("version")
    g_bytes = _single_function_ir(fn_doc).encode("utf-8")
    with open(mdir / "model.safetensors", "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            return _bench_llm_session(
                label=f"MODEL {mdir.name}",
                g_bytes=g_bytes,
                w_buf=mm,
                device=device,
                prompt=[151644, 872, 198, 9707],
                n_steps=20 if device == "cpu" else 100,
                n_gen=16 if device == "cpu" else 64,
                verify=verify,
                tol=1e-2,
            )
        finally:
            mm.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="kiri-runtime v2 LLM kernel optimization harness")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "metal"))
    ap.add_argument("--dtype", default="f32", choices=("f32", "f16"))
    ap.add_argument("--suite", default="all", choices=("all", "micro", "llm", "model"))
    ap.add_argument("--model-dir", default=None, help="Path to exported kiri_graph.json + model.safetensors dir")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--verify", action="store_true", default=True)
    ap.add_argument("--no-verify", action="store_false", dest="verify")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    device = _resolve_device(args.device)
    print(f"kiri-runtime available_backends={Session.available_backends()} selected={device} ({Session.device_name_for(device)})")

    report: Dict[str, Any] = {
        "device": device,
        "device_name": Session.device_name_for(device),
        "dtype": args.dtype,
        "micro": [],
        "llm": None,
        "model": None,
    }
    if args.suite in ("all", "micro"):
        report["micro"] = run_micro_suite(device, args.dtype, args.warmup, args.iters, args.verify)
    if args.suite in ("all", "llm"):
        report["llm"] = run_llm_suite(device, args.dtype, args.verify)
    if args.suite in ("all", "model") and args.model_dir:
        report["model"] = run_model_suite(args.model_dir, device, args.verify)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {out_p}")

    print("\nBENCH HARNESS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
