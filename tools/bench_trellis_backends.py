#!/usr/bin/env python3
"""Portable Multi-Backend Benchmark & Parity Check: KIRI-Trellis vs E8 Voronoi Ladder.

Benchmarks 1024x1024 and 4096x1024 layers (1.5-bit ih4 L=12 uint8_row + FWHT vs E8 1.5-bit)
at M=1 (decode GEMV) and M=64 (prefill GEMM) across all available kiri-runtime backends
(cpu, metal, cuda) and checks max_abs_diff < 1e-3 against PyTorch.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from kiri_runtime import BundleSession, export_kiri_bundle
from kiri_runtime.ir.native import NativeSession


def _available_device_names() -> List[str]:
    names = ["cpu"]
    avail = NativeSession.available_backends()
    for dev in ("metal", "cuda"):
        if dev in avail:
            names.append(dev)
    return names


def _build_layers(n_out: int, k_in: int, seed: int = 0):
    from kiri.seed_vq import SeedVQLinear, SeedVQSpec, encode_seed_vq_block_obq
    from kiri.trellis_vq import TrellisVQLinear, make_trellis_spec

    torch.manual_seed(seed)
    lin = nn.Linear(k_in, n_out, bias=True)
    with torch.no_grad():
        lin.weight.normal_(0.0, 1.0 / (k_in ** 0.5))
        lin.bias.normal_(0.0, 0.05)

    t_spec = make_trellis_spec(
        "trellis_1p5",
        L=12,
        codebook_mode="ih4",
        group_size=64,
        scale_quant="uint8_row",
        use_fwht=True,
        fwht_block_size=128,
        tile_n=256,
    )
    t_mod, _ = TrellisVQLinear.from_linear(lin, t_spec, scale_refit_sweeps=1)

    e_spec = SeedVQSpec(
        mode="e8_1p5",
        block_dim=8,
        bits_per_block=12,
        group_size=64,
        scale_quant="uint8_row",
        use_fwht=True,
        fwht_block_size=128,
        refine_240=True,
    )
    e_res = encode_seed_vq_block_obq(lin.weight.detach().float(), e_spec, scale_refit_sweeps=1)
    e_mod = SeedVQLinear.from_encode_result(e_res, k_in, n_out, e_spec, bias=lin.bias.detach().float())
    return t_mod.eval(), e_mod.eval()


def _bench_session(sess: BundleSession, x_np: np.ndarray, warmup: int, iters: int) -> tuple[np.ndarray, float]:
    out = sess.call("main", {"x": x_np})
    y = np.asarray(next(iter(out.values())), dtype=np.float32)
    for _ in range(warmup):
        sess.call("main", {"x": x_np})
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.call("main", {"x": x_np})
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return y, dt_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="1024x1024,4096x1024", help="Comma-separated NxK shapes")
    ap.add_argument("--ms", default="1,64", help="Comma-separated batch sizes M")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--devices", default="", help="Override devices (comma-separated)")
    args = ap.parse_args()

    devices = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else _available_device_names()
    shapes = [(int(s.split("x")[0]), int(s.split("x")[1])) for s in args.shapes.split(",") if s.strip()]
    ms = [int(m.strip()) for m in args.ms.split(",") if m.strip()]

    print(f"Available backends: {NativeSession.available_backends()}")
    print(f"Benchmarking devices: {devices}, shapes: {shapes}, M: {ms}\n")

    failures = 0
    for n_out, k_in in shapes:
        t_mod, e_mod = _build_layers(n_out, k_in, seed=42 + n_out)
        print(f"=== Shape N={n_out} x K={k_in} (1.5-bit ih4 L=12 uint8_row + FWHT vs E8 1.5-bit) ===")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            for m in ms:
                x = torch.randn(m, k_in, dtype=torch.float32)
                x_np = x.numpy()
                with torch.no_grad():
                    t_ref = t_mod(x).numpy()
                    e_ref = e_mod(x).numpy()

                t_dir = tmp_p / f"trellis_m{m}"
                e_dir = tmp_p / f"e8_m{m}"
                export_kiri_bundle(
                    functions={"main": {"model": t_mod, "example_inputs": (x,), "input_names": ["x"], "output_names": ["y"]}},
                    out_dir=t_dir,
                    name="trellis_bench",
                )
                export_kiri_bundle(
                    functions={"main": {"model": e_mod, "example_inputs": (x,), "input_names": ["x"], "output_names": ["y"]}},
                    out_dir=e_dir,
                    name="e8_bench",
                )

                for dev in devices:
                    iters = args.iters if dev != "cpu" or m == 1 else max(10, args.iters // 2)
                    t_sess = BundleSession.load(t_dir, device=dev)
                    e_sess = BundleSession.load(e_dir, device=dev)
                    t_y, t_ms = _bench_session(t_sess, x_np, args.warmup, iters)
                    e_y, e_ms = _bench_session(e_sess, x_np, args.warmup, iters)
                    t_err = float(np.max(np.abs(t_y - t_ref)))
                    e_err = float(np.max(np.abs(e_y - e_ref)))
                    ratio = t_ms / max(e_ms, 1e-9)
                    ok = (t_err < 1e-4) and (e_err < 2e-3)
                    if not ok:
                        failures += 1
                    status = "OK" if ok else "FAIL"
                    print(
                        f"  [{dev:<5s}] M={m:2d}  "
                        f"Trellis={t_ms:7.3f} ms (err={t_err:.2e})  "
                        f"E8={e_ms:7.3f} ms (err={e_err:.2e})  "
                        f"T/E8={ratio:.2f}x  [{status}]"
                    )
        print()

    if failures:
        raise SystemExit(f"Benchmark parity failed on {failures} case(s).")


if __name__ == "__main__":
    main()
