"""Standalone verification suite for `kiri_runtime` (Python + PyTorch + Graph IR + NativeSession)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

PKG_ROOT = Path(__file__).resolve().parents[1]  # .../kiri-runtime/bindings/python
REPO_ROOT = Path(__file__).resolve().parents[3]  # .../kiri-runtime
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import kiri_runtime as kr
from kiri_runtime import (
    AffineBypassFFN,
    BaseWeightVault,
    BlockContract,
    CartridgeRuntime,
    ISTFT,
    KVCacheUpdate,
    LengthRegulate,
    LICMCachedLinear,
    LRQLinear,
    NativeSession,
    QuantSpec,
    QuantizedEmbedding,
    QuantizedLinear,
    RelShift,
    ResidualBypassBlock,
    RoPE,
    STFT,
    SeedVQLinear,
    SeedVQSpec,
    SharedBasisLinear,
    SharedBasisTable,
    SubBlockBypass,
    export_kiri_graph,
    inspect,
    kernel_status,
    load,
    merge_e8_2p0_nested,
    pack_block_codes,
    plan_static_arena,
    set_fused_kernels,
    set_vq_runtime_mode,
    shared_basis_cache_stats,
    shared_basis_scope,
    split_e8_2p0_nested,
)


# ---------------------------------------------------------------------------
# Helpers to construct deterministic quantized test layers without any optimizer
# ---------------------------------------------------------------------------

def _make_seed_vq_linear(
    in_f: int,
    out_f: int,
    mode: str,
    *,
    group_size: int = 64,
    use_fwht: bool = False,
    fwht_block_size: int = 64,
    fwht_seed: int = 7,
    seed: int = 0,
    bias: bool = True,
) -> SeedVQLinear:
    bits_map = {"e8_1p0": 8, "e8_1p5": 12, "e8_2p0": 16, "e8_2p5": 20, "e8_3p0": 24}
    bpb = bits_map[mode]
    spec = SeedVQSpec(
        mode=mode,
        block_dim=8,
        bits_per_block=bpb,
        group_size=group_size,
        scale_bits=16,
        use_fwht=use_fwht,
        fwht_block_size=fwht_block_size,
        fwht_seed=fwht_seed,
    )
    gen = torch.Generator().manual_seed(seed)
    n_blk = (in_f + 7) // 8
    max_code = 1 << bpb
    raw_codes = torch.randint(0, max_code, (out_f, n_blk), generator=gen, dtype=torch.int64)
    packed = pack_block_codes(raw_codes, bpb)
    g_blk = max(1, group_size // 8)
    n_g = (n_blk + g_blk - 1) // g_blk
    scales = (torch.rand((out_f, n_g), generator=gen) * 0.15 + 0.02).to(torch.float16)
    bias_t = (torch.randn((out_f,), generator=gen) * 0.05) if bias else None
    return SeedVQLinear(in_f, out_f, spec, codes=packed, scales=scales, bias=bias_t)


def _make_quant_linear(
    in_f: int,
    out_f: int,
    bits: int,
    *,
    group_size: int = 64,
    symmetric: bool = True,
    seed: int = 0,
    bias: bool = True,
) -> QuantizedLinear:
    spec = QuantSpec(bits=bits, group_size=group_size, symmetric=symmetric, scale_bits=16, zp_bits=16)
    gen = torch.Generator().manual_seed(seed)
    q_int = torch.randint(spec.qmin, spec.qmax + 1, (out_f, in_f), generator=gen, dtype=torch.int8)
    n_g = (in_f + group_size - 1) // group_size
    scales = (torch.rand((out_f, n_g), generator=gen) * 0.08 + 0.01).to(torch.float16)
    zeros = (
        (torch.rand((out_f, n_g), generator=gen) * 4.0 + 4.0).to(torch.float16)
        if not symmetric
        else None
    )
    bias_t = (torch.randn((out_f,), generator=gen) * 0.05) if bias else None
    return QuantizedLinear(in_f, out_f, spec, q_int=q_int, scales=scales, zeros=zeros, bias=bias_t)


# ---------------------------------------------------------------------------
# 1. Zero `kiri` / `kiri.optimizer` Import Verification
# ---------------------------------------------------------------------------

def test_zero_kiri_imports_ast_and_subprocess():
    # Static AST audit across every python file in kiri_runtime
    pkg_dir = PKG_ROOT / "kiri_runtime"
    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "kiri" and not alias.name.startswith("kiri."), (
                        f"Forbidden import {alias.name!r} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "kiri" and not node.module.startswith("kiri."), (
                    f"Forbidden from-import {node.module!r} in {py_file}"
                )

    # Clean subprocess check ensuring importing all of kiri_runtime never loads `kiri`
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(PKG_ROOT)!r})\n"
        "import kiri_runtime\n"
        "from kiri_runtime import load, inspect, export_kiri_graph, plan_static_arena, NativeSession\n"
        "from kiri_runtime import SeedVQLinear, QuantizedLinear, LRQLinear, SharedBasisLinear, AffineBypassFFN, LICMCachedLinear\n"
        "bad = [m for m in sys.modules if m == 'kiri' or m.startswith('kiri.')]\n"
        "assert not bad, f'Found forbidden kiri modules in sys.modules: {bad}'\n"
        "print('ZERO_KIRI_IMPORTS_OK')\n"
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert "ZERO_KIRI_IMPORTS_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Inference Layer Accuracy & Parity Tests
# ---------------------------------------------------------------------------

def test_seed_vq_linear_forward_parity():
    for mode in ("e8_1p0", "e8_1p5", "e8_2p0"):
        for use_fwht in (False, True):
            torch.manual_seed(42)
            layer = _make_seed_vq_linear(
                64, 48, mode=mode, group_size=64, use_fwht=use_fwht, fwht_block_size=64, fwht_seed=11, seed=101
            ).eval()
            x = torch.randn(4, 64, dtype=torch.float32)

            with torch.no_grad():
                set_fused_kernels(False)
                y_ref = layer(x)
                w_deq = layer.dequantize_weight(dtype=torch.float32)
                y_exact = F.linear(x, w_deq, layer.bias)
                assert torch.allclose(y_ref, y_exact, atol=1e-5, rtol=1e-4)

                set_fused_kernels(True)
                y_fused = layer(x)
                assert torch.allclose(y_fused, y_ref, atol=2e-4, rtol=1e-3), (
                    f"mode={mode} use_fwht={use_fwht} max_diff={(y_fused - y_ref).abs().max().item()}"
                )

            set_vq_runtime_mode(layer, "materialized")
            with torch.no_grad():
                y_mat = layer(x)
            assert torch.allclose(y_mat, y_ref, atol=1e-5, rtol=1e-4)
            set_vq_runtime_mode(layer, "packed")


def test_e8_2p0_nested_split_merge_roundtrip():
    gen = torch.Generator().manual_seed(9)
    codes = torch.randint(0, 65536, (16, 8), generator=gen, dtype=torch.int64)
    coarse, coset = split_e8_2p0_nested(codes)
    merged = merge_e8_2p0_nested(coarse, coset)
    assert torch.equal(merged, codes)


def test_quantized_linear_w4_w8_forward_parity():
    for bits, symmetric in ((4, True), (4, False), (8, True)):
        torch.manual_seed(7)
        layer = _make_quant_linear(64, 48, bits=bits, group_size=32, symmetric=symmetric, seed=17).eval()
        x = torch.randn(5, 64, dtype=torch.float32)

        with torch.no_grad():
            set_fused_kernels(False)
            y_ref = layer(x)
            set_fused_kernels(True)
            y_fused = layer(x)
        assert torch.allclose(y_fused, y_ref, atol=2e-4, rtol=1e-3), (
            f"bits={bits} sym={symmetric} max_diff={(y_fused - y_ref).abs().max().item()}"
        )


def test_lrq_linear_forward_parity():
    torch.manual_seed(13)
    base = _make_seed_vq_linear(64, 48, mode="e8_2p0", use_fwht=True, fwht_block_size=64, seed=21)
    lrq_v = _make_quant_linear(64, 8, bits=8, group_size=64, symmetric=True, seed=22, bias=False)
    lrq_u = _make_quant_linear(8, 48, bits=8, group_size=8, symmetric=True, seed=23, bias=False)
    layer = LRQLinear(base, lrq_v, lrq_u, rank=8, lrq_bits=8).eval()
    x = torch.randn(3, 64, dtype=torch.float32)

    with torch.no_grad():
        y = layer(x)
        y_manual = F.linear(x, layer.dequantize_weight(torch.float32), layer.bias)
    assert torch.allclose(y, y_manual, atol=3e-4, rtol=1e-3)


def test_compiled_and_structural_layers():
    torch.manual_seed(19)
    # SharedBasisLinear row & col + cache scope
    basis_row = SharedBasisTable(torch.randn(16, 64), basis_id="b_row")
    sb1 = SharedBasisLinear(64, 32, 16, mode="row", basis_table=basis_row, core_weight=torch.randn(32, 16), bias=torch.randn(32))
    sb2 = SharedBasisLinear(64, 32, 16, mode="row", basis_table=basis_row, core_weight=torch.randn(32, 16), bias=torch.randn(32))
    x = torch.randn(2, 64)
    with torch.no_grad(), shared_basis_scope(True):
        y1 = sb1(x)
        y2 = sb2(x)
        stats = shared_basis_cache_stats()
    assert stats["hits"] >= 1
    assert torch.allclose(y1, F.linear(x, sb1.weight, sb1.bias), atol=1e-5)
    assert torch.allclose(y2, F.linear(x, sb2.weight, sb2.bias), atol=1e-5)

    # AffineBypassFFN (hybrid + linearized)
    inner = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 64))
    aff_hyb = AffineBypassFFN(
        64, 64, rank=8, inner_ffn=inner, pre_norm=nn.LayerNorm(64),
        weight_a=torch.randn(8, 64) * 0.1, weight_b=torch.randn(64, 8) * 0.1, bias_tensor=torch.randn(64) * 0.05,
    ).eval()
    with torch.no_grad():
        yh = aff_hyb(x)
        xn = aff_hyb.pre_norm(x)
        yh_ref = inner(xn) + aff_hyb.bypass_b(aff_hyb.bypass_a(xn))
    assert torch.allclose(yh, yh_ref, atol=1e-5)

    # LICMCachedLinear (identity + rel_pos)
    lin = nn.Linear(64, 32)
    licm = LICMCachedLinear(lin, table_mode="identity").eval()
    with torch.no_grad():
        out1 = licm(x)
        out2 = licm(x)
    assert torch.equal(out1, out2)
    assert torch.allclose(out1, lin(x), atol=1e-6)
    with torch.inference_mode():
        lin.weight.mul_(2)
        torch.testing.assert_close(licm(x), lin(x))

    # SubBlockBypass & ResidualBypassBlock
    sb_zero = SubBlockBypass(mode="zero", dim=64)
    sb_const = SubBlockBypass(mode="const", dim=64, const_vec=torch.full((64,), 0.25))
    rb_aff = ResidualBypassBlock(mode="affine", dim=64, scale=torch.full((64,), 2.0), bias=torch.full((64,), 1.0))
    with torch.no_grad():
        assert torch.allclose(sb_zero(x), torch.zeros_like(x))
        assert torch.allclose(sb_const(x), torch.full_like(x, 0.25))
        assert torch.allclose(rb_aff(x), x * 2.0 + 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Checkpoint `load()` & `inspect()` Roundtrip
# ---------------------------------------------------------------------------

def test_checkpoint_load_and_inspect_standalone():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 64)
            self.fc1 = nn.Linear(64, 64)
            self.fc2 = nn.Linear(64, 32)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.fc2(F.silu(self.fc1(self.emb(ids))))

    model = TinyBlock().eval()
    model.emb = QuantizedEmbedding.from_embedding(model.emb, bits=4, group_size=16)
    model.fc1 = _make_seed_vq_linear(64, 64, mode="e8_2p0", use_fwht=True, fwht_block_size=64, seed=31)
    model.fc2 = _make_quant_linear(64, 32, bits=4, group_size=32, symmetric=True, seed=32)

    ids = torch.tensor([[1, 5, 12, 3]], dtype=torch.long)
    with torch.no_grad():
        y_expected = model(ids)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td)
        structure = {
            "format_version": "4.1",
            "arch_backend": "custom",
            "model_class": "TinyBlock",
            "shards": ["model.safetensors"],
            "modules": {
                "emb": {"type": "QuantizedEmbedding", "num_embeddings": 32, "embedding_dim": 64, "bits": 4, "group_size": 16},
                "fc1": {
                    "type": "SeedVQLinear",
                    "in_features": 64,
                    "out_features": 64,
                    "has_bias": True,
                    "spec": {
                        "mode": "e8_2p0",
                        "block_dim": 8,
                        "bits_per_block": 16,
                        "group_size": 64,
                        "scale_bits": 16,
                        "use_fwht": True,
                        "fwht_block_size": 64,
                        "fwht_seed": 7,
                    },
                },
                "fc2": {
                    "type": "QuantizedLinear",
                    "in_features": 64,
                    "out_features": 32,
                    "has_bias": True,
                    "spec": {"bits": 4, "group_size": 32, "symmetric": True, "scale_bits": 16, "zp_bits": 16},
                },
            },
            "tied_weights": {},
            "attr_patches": {},
            "rebuild_rules": [],
        }
        (ckpt / "kiri_structure.json").write_text(json.dumps(structure, indent=2), encoding="utf-8")
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt / "model.safetensors"))

        info = inspect(ckpt)
        assert info["format_version"] == "4.1"
        assert info["module_type_counts"]["SeedVQLinear"] == 1
        assert info["module_type_counts"]["QuantizedLinear"] == 1
        assert info["module_type_counts"]["QuantizedEmbedding"] == 1

        loaded = load(ckpt, device="cpu", model_fn=TinyBlock)
        with torch.no_grad():
            y_loaded = loaded(ids)
        assert torch.allclose(y_loaded, y_expected, atol=1e-5)

        # Also exercise BaseWeightVault + CartridgeRuntime with checkpoint dir
        vault = BaseWeightVault(TinyBlock())
        rt = CartridgeRuntime(vault)
        rt.register_checkpoint_dir("tiny_v1", ckpt, model_fn=TinyBlock)
        sw = rt.switch("tiny_v1")
        with torch.no_grad():
            assert torch.allclose(sw(ids), y_expected, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Graph IR Export, Shared-FWHT Fusion, Static Arena & NativeSession Parity
# ---------------------------------------------------------------------------

class MultiLayerSharedFWHTResidualModel(nn.Module):
    """Multi-layer residual model with 3 sibling FWHT E8 projections sharing input + signs + block_size."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # 3 sibling E8 projections sharing identical input, fwht_seed=42, fwht_block_size=64 -> Shared-FWHT fusion!
        self.q_proj = _make_seed_vq_linear(dim, dim, mode="e8_2p0", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=42, seed=101)
        self.k_proj = _make_seed_vq_linear(dim, dim, mode="e8_2p0", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=42, seed=102)
        self.v_proj = _make_seed_vq_linear(dim, dim, mode="e8_2p0", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=42, seed=103)
        self.o_proj = _make_quant_linear(dim, dim, bits=8, group_size=64, symmetric=True, seed=104)

        self.norm2 = nn.LayerNorm(dim)
        self.w4_up = _make_quant_linear(dim, dim, bits=4, group_size=32, symmetric=True, seed=105)
        self.ffn_bypass = AffineBypassFFN(
            dim,
            dim,
            rank=16,
            inner_ffn=nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)),
            weight_a=torch.randn(16, dim) * 0.08,
            weight_b=torch.randn(dim, 16) * 0.08,
            bias_tensor=torch.randn(dim) * 0.02,
        )
        self.norm3 = nn.LayerNorm(dim)
        basis = SharedBasisTable(torch.randn(16, dim) * 0.1, basis_id="out_basis")
        self.head = SharedBasisLinear(dim, dim, 16, mode="row", basis_table=basis, core_weight=torch.randn(dim, 16) * 0.1, bias=torch.randn(dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        attn_mix = F.silu(q) * k + v
        x = x + self.o_proj(attn_mix)

        h2 = self.norm2(x)
        h2 = F.gelu(self.w4_up(h2))
        x = x + self.ffn_bypass(h2)
        return self.head(self.norm3(x))


def test_export_kiri_graph_shared_fwht_and_static_arena_and_native_parity():
    torch.manual_seed(2026)
    model = MultiLayerSharedFWHTResidualModel(dim=64).eval()
    x = torch.randn(2, 6, 64, dtype=torch.float32)

    with torch.no_grad():
        y_torch = model(x)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        rep = export_kiri_graph(model, x, out_dir, name="shared_fwht_resblock")

        graph_path = out_dir / "kiri_graph.json"
        weights_path = out_dir / "model.safetensors"
        assert graph_path.is_file()
        assert weights_path.is_file()

        doc = json.loads(graph_path.read_text(encoding="utf-8"))
        assert doc["format"] == "kiri_graph_ir"
        assert doc["version"] == 1
        assert doc["name"] == "shared_fwht_resblock"
        assert len(doc["inputs"]) == 1
        assert len(doc["outputs"]) == 1

        # Verify Shared-FWHT fusion happened!
        assert rep["shared_fwht_fusions"] == 1
        shared_ops = [op for op in doc["ops"] if op["op"] == "shared_fwht"]
        assert len(shared_ops) == 1
        rot_tid = shared_ops[0]["outputs"][0]

        e8_ops = [op for op in doc["ops"] if op["op"] == "e8_linear"]
        assert len(e8_ops) == 3
        for e8 in e8_ops:
            assert e8["inputs"][0] == rot_tid
            assert e8["attrs"]["pre_rotated"] is True
            assert "fwht_signs" not in e8.get("weights", {})

        # Verify Static Arena Memory Planner reused memory (arena_bytes < naive_bytes) and 64-byte aligned!
        assert doc["arena_bytes"] > 0
        assert doc["arena_bytes"] < doc["naive_bytes"], (
            f"Expected arena reuse: arena_bytes={doc['arena_bytes']} vs naive_bytes={doc['naive_bytes']}"
        )
        for td_item in doc["tensors"]:
            assert td_item["arena_offset"] >= 0
            assert td_item["arena_offset"] % 64 == 0

        # If C++20 libkiri_runtime is built, verify NativeSession end-to-end parity & ZERO run mallocs!
        if NativeSession.is_available():
            with NativeSession.load(graph_path, weights_path) as sess:
                assert sess.abi_version == 2
                assert sess.input_names == ["input_0"]
                assert sess.output_names == ["output_0"]

                out_dict = sess.run({"input_0": x})
                stats = sess.arena_stats()
                assert stats["run_alloc_count"] == 0, f"Expected 0 run allocs, got {stats}"
                assert stats["arena_bytes"] < stats["naive_bytes"]

                y_native = torch.from_numpy(out_dict["output_0"])
                max_diff = float((y_native - y_torch).abs().max().item())
                assert max_diff < 1e-4, f"PyTorch vs NativeSession max_diff={max_diff}"

                # Second run confirms input preservation & zero allocations
                out_dict_2 = sess.run({"input_0": x})
                stats_2 = sess.arena_stats()
                assert stats_2["run_alloc_count"] == 0
                assert np.allclose(out_dict["output_0"], out_dict_2["output_0"], atol=0.0)


def test_export_lrq_licm_conv1d_embedding_native_parity():
    torch.manual_seed(99)

    # 1. QuantizedEmbedding exact FP32 dequant parity with C++ OpKind::Embedding
    qemb = QuantizedEmbedding.from_embedding(nn.Embedding(32, 64), group_size=16).eval()
    ids = torch.tensor([[1, 7, 15, 2, 29]], dtype=torch.long)
    with tempfile.TemporaryDirectory() as td:
        export_kiri_graph(nn.Sequential(qemb), ids, td, name="qemb_ir")
        if NativeSession.is_available():
            with NativeSession.load(td) as sess:
                out_q = sess.run({"input_0": ids}, as_torch=True)["output_0"]
                ref_f32 = qemb(ids)
                torch.testing.assert_close(ref_f32, F.embedding(ids, qemb.dequantize_weight()))
                assert float((out_q - ref_f32).abs().max().item()) < 1e-6
                assert sess.arena_stats()["run_alloc_count"] == 0

    # 2. Composite Embedding + Conv1d + Residual + LRQLinear + LICMCachedLinear parity < 1e-4
    class CompositeIRModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 64)
            self.conv = nn.Conv1d(64, 64, kernel_size=3, padding=1)
            base = _make_seed_vq_linear(64, 64, mode="e8_1p5", use_fwht=True, fwht_block_size=64, fwht_seed=3, seed=51)
            v = _make_quant_linear(64, 8, bits=8, group_size=64, symmetric=True, seed=52, bias=False)
            u = _make_quant_linear(8, 64, bits=8, group_size=8, symmetric=True, seed=53, bias=False)
            self.lrq = LRQLinear(base, v, u, rank=8, lrq_bits=8)
            self.licm = LICMCachedLinear(nn.Linear(64, 32), table_mode="identity")

        def forward(self, ids_in: torch.Tensor) -> torch.Tensor:
            h = self.emb(ids_in)
            c = self.conv(h.transpose(1, 2)).transpose(1, 2)
            h = h + F.relu(c)
            h = self.lrq(h)
            return self.licm(h)

    model = CompositeIRModel().eval()
    with torch.no_grad():
        y_torch = model(ids)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        rep = export_kiri_graph(model, ids, out_dir, name="composite_ir")
        assert rep["arena_bytes"] < rep["naive_bytes"]

        if NativeSession.is_available():
            with NativeSession.load(out_dir) as sess:
                out = sess.run({"input_0": ids}, as_torch=True)
                stats = sess.arena_stats()
                assert stats["run_alloc_count"] == 0
                torch.testing.assert_close(out["output_0"], y_torch, atol=1e-4, rtol=1e-5)


def test_kernel_status_reports_dict():
    st = kernel_status()
    assert isinstance(st, dict)
    for k in ("enabled", "cpu", "cuda", "metal", "blas", "avx2", "cpu_features", "native_lib"):
        assert k in st, f"Missing key {k!r} in kernel_status(): {st}"
    assert st["cpu"] is True
    assert st["blas"] == ("cblas" in st["cpu_features"])
    assert st["native_lib"] is not None
    if torch.backends.mps.is_available():
        assert st["metal"] is True


# ---------------------------------------------------------------------------
# 5. Apple Silicon Metal (MPS) Fused Kernel Parity Tests
# ---------------------------------------------------------------------------

def test_metal_mps_fused_kernels_parity():
    if not torch.backends.mps.is_available():
        return
    st = kernel_status()
    assert st["metal"] is True, f"Expected metal=True on MPS host, got {st}"

    dev = torch.device("mps")
    # 1. SeedVQLinear (e8_1p0, e8_1p5, e8_2p0) with and without FWHT across M in {1, 4, 12}
    for mode in ("e8_1p0", "e8_1p5", "e8_2p0"):
        for use_fwht in (False, True):
            torch.manual_seed(123)
            layer = _make_seed_vq_linear(
                64, 48, mode=mode, group_size=64, use_fwht=use_fwht, fwht_block_size=64, fwht_seed=17, seed=201
            ).eval().to(dev)
            layer.scales[0].zero_()  # The first output must be exactly its bias.
            for m_rows, dt, tol in ((1, torch.float16, 2e-3), (1, torch.float32, 1e-3), (4, torch.float32, 1e-3), (12, torch.float16, 2e-3)):
                x = torch.randn(m_rows, 64, dtype=dt, device=dev)
                with torch.no_grad():
                    set_fused_kernels(False)
                    y_ref = layer(x)
                    set_fused_kernels(True)
                    y_fused = layer(x)
                assert torch.equal(y_fused[:, 0], layer.bias[0].to(dt).expand(m_rows))
                max_diff = float((y_fused.float() - y_ref.float()).abs().max().item())
                assert max_diff < tol, (
                    f"MPS SeedVQLinear mode={mode} fwht={use_fwht} M={m_rows} dt={dt} max_diff={max_diff}"
                )

    # 2. QuantizedLinear (W4 sym & asym, W8 sym) across M in {1, 4, 12}
    for bits, symmetric in ((4, True), (4, False), (8, True)):
        torch.manual_seed(456)
        layer = _make_quant_linear(64, 48, bits=bits, group_size=32, symmetric=symmetric, seed=202).eval().to(dev)
        if bits == 8:
            # Keep W8 weight magnitude realistic (std ~ 0.3) so FP16 outputs don't saturate ULP
            layer.scales.mul_(0.05)
        for m_rows, dt, tol in ((1, torch.float16, 2e-3), (4, torch.float32, 1e-3), (12, torch.float16, 2e-3)):
            x = torch.randn(m_rows, 64, dtype=dt, device=dev)
            with torch.no_grad():
                set_fused_kernels(False)
                y_ref = layer(x)
                if dt == torch.float16 and m_rows > 8:
                    # Metal GEMM adds bias before rounding. MPS addmm can round the product first.
                    w = layer.dequantize_weight(dtype=dt).cpu().float()
                    expected = F.linear(x.cpu().float(), w, layer.bias.cpu()).to(x)
                    torch.testing.assert_close(y_ref, expected, atol=tol, rtol=torch.finfo(dt).eps)
                    y_ref = expected
                set_fused_kernels(True)
                y_fused = layer(x)
            max_diff = float((y_fused.float() - y_ref.float()).abs().max().item())
            assert max_diff < tol, (
                f"MPS QuantizedLinear bits={bits} sym={symmetric} M={m_rows} dt={dt} max_diff={max_diff}"
            )

    # 3. LRQLinear (E8 + INT8 LRQ) on MPS
    torch.manual_seed(789)
    base = _make_seed_vq_linear(64, 48, mode="e8_2p0", use_fwht=True, fwht_block_size=64, seed=203)
    lrq_v = _make_quant_linear(64, 8, bits=8, group_size=64, symmetric=True, seed=204, bias=False)
    lrq_u = _make_quant_linear(8, 48, bits=8, group_size=8, symmetric=True, seed=205, bias=False)
    lrq_v.scales.mul_(0.02)
    lrq_u.scales.mul_(0.02)
    lrq = LRQLinear(base, lrq_v, lrq_u, rank=8, lrq_bits=8).eval().to(dev)
    for m_rows, dt in ((1, torch.float16), (4, torch.float32)):
        x = torch.randn(m_rows, 64, dtype=dt, device=dev)
        with torch.no_grad():
            set_fused_kernels(False)
            y_ref = lrq(x)
            set_fused_kernels(True)
            y_fused = lrq(x)
        max_diff = float((y_fused.float() - y_ref.float()).abs().max().item())
        assert max_diff < 2e-3, f"MPS LRQLinear M={m_rows} dt={dt} max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 6. End-to-End 2-Layer Quantized Conformer/Transformer Encoder (Dynamic T + FP16 Arena)
# ---------------------------------------------------------------------------

class QuantizedConformerBlock(nn.Module):
    """Single Conformer/Transformer encoder block with Shared-FWHT E8 attention, RoPE, SDPA, Conv1d, and E8 FFN."""

    def __init__(self, dim: int = 64, num_heads: int = 4, seed_base: int = 300):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Self-attention (3 sibling FWHT E8 projections -> Shared-FWHT Graph Fusion!)
        self.norm_attn = nn.LayerNorm(dim)
        self.q_proj = _make_seed_vq_linear(
            dim, dim, mode="e8_2p0", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=42, seed=seed_base + 1
        )
        self.k_proj = _make_seed_vq_linear(
            dim, dim, mode="e8_2p0", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=42, seed=seed_base + 2
        )
        self.v_proj = _make_seed_vq_linear(
            dim, dim, mode="e8_2p0", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=42, seed=seed_base + 3
        )
        self.rope = RoPE(self.head_dim, max_seq_len=128)
        self.o_proj = _make_seed_vq_linear(
            dim, dim, mode="e8_2p0", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=43, seed=seed_base + 4
        )

        # Conformer depthwise separable Conv1d module
        self.norm_conv = nn.LayerNorm(dim)
        self.conv_pw1 = nn.Linear(dim, dim * 2)
        self.conv_dw = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.conv_pw2 = nn.Conv1d(dim, dim, kernel_size=1)

        # Quantized E8 FFN module
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn_up = _make_seed_vq_linear(
            dim, dim * 2, mode="e8_1p5", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=44, seed=seed_base + 5
        )
        self.ffn_down = _make_seed_vq_linear(
            dim * 2, dim, mode="e8_2p0", group_size=64, use_fwht=True, fwht_block_size=64, fwht_seed=45, seed=seed_base + 6
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        # 1. Multi-Head Self-Attention with RoPE + SDPA
        h = self.norm_attn(x)
        q = self.q_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.rope(q)
        k = self.rope(k)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, t, d)
        x = x + self.o_proj(attn)

        # 2. Conformer Conv1d module
        c = F.glu(self.conv_pw1(self.norm_conv(x)), dim=-1)
        c = c.transpose(1, 2)
        c = self.conv_pw2(F.silu(self.conv_dw(c))).transpose(1, 2)
        x = x + c

        # 3. Quantized E8 FFN module
        f = self.ffn_down(F.silu(self.ffn_up(self.norm_ffn(x))))
        x = x + f * 0.5
        return x


class TwoLayerQuantizedConformerEncoder(nn.Module):
    """2-layer Quantized Conformer Encoder with 4x Conv2d subsampling."""

    def __init__(self, n_mels: int = 32, sub_channels: int = 16, dim: int = 64):
        super().__init__()
        self.sub_conv1 = nn.Conv2d(1, sub_channels, kernel_size=3, stride=2, padding=1)
        self.sub_conv2 = nn.Conv2d(sub_channels, sub_channels, kernel_size=3, stride=2, padding=1)
        self.sub_out = nn.Linear(sub_channels * (n_mels // 4), dim)
        self.layers = nn.ModuleList(
            [
                QuantizedConformerBlock(dim=dim, num_heads=4, seed_base=400),
                QuantizedConformerBlock(dim=dim, num_heads=4, seed_base=500),
            ]
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T, n_mels)
        h = F.relu(self.sub_conv1(x))
        h = F.relu(self.sub_conv2(h))
        b, c, t_sub, f_sub = h.shape
        h = h.transpose(1, 2).reshape(b, t_sub, c * f_sub)
        h = self.sub_out(h)
        for blk in self.layers:
            h = blk(h)
        return self.final_norm(h)


def test_conformer_encoder_dynamic_t_and_fp16_arena_native_parity():
    torch.manual_seed(2026)
    model = TwoLayerQuantizedConformerEncoder(n_mels=32, sub_channels=32, dim=64).eval()
    x_trace = torch.randn(1, 1, 32, 32, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as td:
        dir_f32 = Path(td) / "conformer_f32"
        dir_f16 = Path(td) / "conformer_f16"

        rep_f32 = export_kiri_graph(
            model,
            x_trace,
            dir_f32,
            name="conformer_2l_f32",
            input_names=["x"],
            dynamic_axes={"x": {2: "T"}},
            max_dims={"T": 64},
            activation_dtype="f32",
        )
        rep_f16 = export_kiri_graph(
            model,
            x_trace,
            dir_f16,
            name="conformer_2l_f16",
            input_names=["x"],
            dynamic_axes={"x": {2: "T"}},
            max_dims={"T": 64},
            activation_dtype="f16",
        )

        # Verify Graph IR metadata & Shared-FWHT fusion
        doc_f32 = rep_f32["graph"]
        doc_f16 = rep_f16["graph"]
        assert doc_f32["max_dims"] == {"T": 64}
        assert doc_f16["max_dims"] == {"T": 64}
        assert rep_f32["shared_fwht_fusions"] == 2
        assert rep_f16["shared_fwht_fusions"] == 2

        op_types_f32 = {op["op"] for op in doc_f32["ops"]}
        for required_op in ("conv2d", "shared_fwht", "e8_linear", "rope", "sdpa", "conv1d", "glu", "silu", "layer_norm"):
            assert required_op in op_types_f32, f"Missing op {required_op!r} in exported Conformer IR"
        assert "cast" in {op["op"] for op in doc_f16["ops"]}

        # Verify dynamic sym_shape emitted and input shape sized to max_dims T=64
        in_td = doc_f32["tensors"][doc_f32["inputs"][0]]
        assert in_td["sym_shape"] == [1, 1, "T", 32]
        assert in_td["shape"] == [1, 1, 64, 32]

        # Verify FP16 static arena reduction (<= 0.55x of FP32 arena)
        ratio = rep_f16["arena_bytes"] / rep_f32["arena_bytes"]
        assert ratio <= 0.55, (
            f"Expected FP16 arena <= 0.55 * FP32 arena, got fp16={rep_f16['arena_bytes']} "
            f"vs fp32={rep_f32['arena_bytes']} (ratio={ratio:.3f})"
        )

        # Verify NativeSession dynamic execution across 3 lengths (T=16, 32, 64)
        if NativeSession.is_available():
            with NativeSession.load(dir_f32) as sess_f32, NativeSession.load(dir_f16) as sess_f16:
                assert sess_f32.input_names == ["x"]
                assert sess_f16.input_names == ["x"]
                st_f32 = sess_f32.arena_stats()
                st_f16 = sess_f16.arena_stats()
                assert st_f16["arena_bytes"] <= 0.55 * st_f32["arena_bytes"]

                for t_len in (16, 32, 64):
                    x_dyn = torch.randn(1, 1, t_len, 32, dtype=torch.float32)
                    with torch.no_grad():
                        y_ref = model(x_dyn)

                    out_f32 = sess_f32.run({"x": x_dyn}, as_torch=True)["output_0"]
                    assert tuple(out_f32.shape) == tuple(y_ref.shape), (
                        f"Dynamic T={t_len} shape mismatch: {tuple(out_f32.shape)} vs {tuple(y_ref.shape)}"
                    )
                    assert sess_f32.arena_stats()["run_alloc_count"] == 0
                    diff_f32 = float((out_f32 - y_ref).abs().max().item())
                    assert diff_f32 < 1e-3, f"Conformer FP32 NativeSession T={t_len} max_diff={diff_f32}"

                    out_f16 = sess_f16.run({"x": x_dyn}, as_torch=True)["output_0"]
                    assert tuple(out_f16.shape) == tuple(y_ref.shape)
                    assert sess_f16.arena_stats()["run_alloc_count"] == 0
                    diff_f16 = float((out_f16 - y_ref).abs().max().item())
                    assert diff_f16 < 2e-2, f"Conformer FP16 NativeSession T={t_len} max_diff={diff_f16}"


def test_export_matmul_gqa_causal_sdpa_and_explicit_cast():
    class GQACausalMatmulBlock(nn.Module):
        def __init__(self, dim: int = 64, n_heads: int = 4, n_kv_heads: int = 2):
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = dim // n_heads
            self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
            self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
            self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
            self.wo = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, d = x.shape
            # Exercise explicit cast roundtrip
            xh = x.half().float()
            q = self.wq(xh).reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.wk(xh).reshape(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.wv(xh).reshape(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            out = self.wo(attn.transpose(1, 2).reshape(b, t, d))
            # Exercise matmul: (B, T, D) @ (B, D, T) -> (B, T, T) -> @ (B, T, D)
            gram = torch.matmul(out, out.transpose(-2, -1)) * (1.0 / d)
            return torch.matmul(gram, out)

    torch.manual_seed(321)
    model = GQACausalMatmulBlock().eval()
    x = torch.randn(1, 8, 64, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as td:
        rep = export_kiri_graph(
            model,
            x,
            td,
            name="gqa_causal_matmul",
            input_names=["x"],
            dynamic_axes={"x": {1: "T"}},
            max_dims={"T": 16},
        )
        ops = {op["op"] for op in rep["graph"]["ops"]}
        assert {"sdpa", "matmul", "cast"}.issubset(ops)

        if NativeSession.is_available():
            with NativeSession.load(td) as sess:
                for t_len in (5, 8, 16):
                    xt = torch.randn(1, t_len, 64, dtype=torch.float32)
                    with torch.no_grad():
                        y_ref = model(xt)
                    y_nat = sess.run({"x": xt}, as_torch=True)["output_0"]
                    assert tuple(y_nat.shape) == tuple(y_ref.shape)
                    assert sess.arena_stats()["run_alloc_count"] == 0
                    diff = float((y_nat - y_ref).abs().max().item())
                    assert diff < 1e-3, f"GQA causal matmul T={t_len} max_diff={diff}"


def test_conv_bn_algebraic_folding_and_unfolded_export():
    """Verify automatic Conv1d/Conv2d + BatchNorm folding eliminates `batch_norm` and matches < 1e-5."""
    torch.manual_seed(2026)

    class Conv1dBNBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(8, 16, kernel_size=3, padding=1, bias=True)
            self.bn1 = nn.BatchNorm1d(16, eps=1e-4)
            self.conv2 = nn.Conv1d(16, 12, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm1d(12, eps=1e-5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.bn1(self.conv1(x)))
            return self.bn2(self.conv2(h))

    model = Conv1dBNBlock().train()
    # Populate non-trivial running_mean / running_var and affine weight / bias
    for _ in range(4):
        model(torch.randn(3, 8, 16))
    with torch.no_grad():
        model.bn1.weight.copy_(torch.randn(16) * 0.5 + 1.0)
        model.bn1.bias.copy_(torch.randn(16) * 0.2)
        model.bn2.weight.copy_(torch.randn(12) * 0.4 + 0.8)
        model.bn2.bias.copy_(torch.randn(12) * 0.3)
    model.eval()

    x = torch.randn(2, 8, 16, dtype=torch.float32)
    with torch.no_grad():
        y_ref = model(x)

    with tempfile.TemporaryDirectory() as td:
        dir_folded = Path(td) / "folded"
        dir_unfolded = Path(td) / "unfolded"

        rep_folded = export_kiri_graph(model, x, dir_folded, name="conv1d_bn_folded", fold_bn=True)
        rep_unfolded = export_kiri_graph(model, x, dir_unfolded, name="conv1d_bn_unfolded", fold_bn=False)

        assert rep_folded["bn_fusions"] == 2
        folded_ops = [op["op"] for op in rep_folded["graph"]["ops"]]
        assert "batch_norm" not in folded_ops
        assert folded_ops == ["conv1d", "silu", "conv1d"]

        assert rep_unfolded["bn_fusions"] == 0
        unfolded_ops = [op["op"] for op in rep_unfolded["graph"]["ops"]]
        assert unfolded_ops.count("batch_norm") == 2

        # Verify folded safetensors weights produce exact output matching unfolded PyTorch < 1e-5
        from safetensors.torch import load_file

        folded_weights = load_file(str(dir_folded / "model.safetensors"))
        op0, _op1, op2 = rep_folded["graph"]["ops"]
        with torch.no_grad():
            w0 = folded_weights[op0["weights"]["weight"]]
            b0 = folded_weights[op0["weights"]["bias"]]
            w2 = folded_weights[op2["weights"]["weight"]]
            b2 = folded_weights[op2["weights"]["bias"]]
            y_manual_folded = F.conv1d(F.silu(F.conv1d(x, w0, b0, padding=1)), w2, b2, padding=1)
        max_diff = float((y_manual_folded - y_ref).abs().max().item())
        assert max_diff < 1e-5, f"Folded Conv1d+BN max_diff={max_diff}"

        # Also verify NativeSession parity on the folded graph (which uses conv1d + silu)
        if NativeSession.is_available():
            with NativeSession.load(dir_folded) as sess:
                y_nat = sess.run({"input_0": x}, as_torch=True)["output_0"]
                assert sess.arena_stats()["run_alloc_count"] == 0
                nat_diff = float((y_nat - y_ref).abs().max().item())
                assert nat_diff < 1e-5, f"Folded Conv1d+BN NativeSession max_diff={nat_diff}"

    # Verify Conv2d + BatchNorm2d folding as well
    class Conv2dBNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 6, kernel_size=3, padding=1)
            self.bn = nn.BatchNorm2d(6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.conv(x))

    m2d = Conv2dBNModel().train()
    m2d(torch.randn(2, 3, 8, 8))
    with torch.no_grad():
        m2d.bn.weight.copy_(torch.randn(6) * 0.3 + 1.1)
        m2d.bn.bias.copy_(torch.randn(6) * 0.2)
    m2d.eval()
    x2d = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        y2d_ref = m2d(x2d)

    with tempfile.TemporaryDirectory() as td:
        rep2d = export_kiri_graph(m2d, x2d, td, name="conv2d_bn_folded", fold_bn=True)
        assert rep2d["bn_fusions"] == 1
        assert [op["op"] for op in rep2d["graph"]["ops"]] == ["conv2d"]
        if NativeSession.is_available():
            with NativeSession.load(td) as sess:
                y2d_nat = sess.run({"input_0": x2d}, as_torch=True)["output_0"]
                assert float((y2d_nat - y2d_ref).abs().max().item()) < 1e-5


def test_export_universal_ops_schema_and_arena():
    """Verify valid v1 kiri_graph.json + model.safetensors export for all new universal ops."""
    torch.manual_seed(777)

    # 1. GroupNorm + ConvTranspose1d + AvgPool1d + MaxPool1d + elementwise math + LogSoftmax + ArgMax
    class UniversalMathConvModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.gn = nn.GroupNorm(4, 16)
            self.deconv = nn.ConvTranspose1d(16, 16, kernel_size=4, stride=2, padding=1)
            self.avgp = nn.AvgPool1d(kernel_size=2, stride=2)
            self.maxp = nn.MaxPool1d(kernel_size=2, stride=2)
            self.tanh = nn.Tanh()
            self.sigmoid = nn.Sigmoid()
            self.log_sm = nn.LogSoftmax(dim=-1)

        def forward(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            cond: torch.Tensor,
            idx: torch.Tensor,
        ):
            h = self.gn(x)
            h = self.deconv(h)
            a = self.avgp(h)
            m = self.maxp(h)
            z = self.tanh(a - m) + self.sigmoid(a)
            # Exercise exp, log, sqrt, sub, div, where, gather, reduce_sum, reduce_mean
            denom = torch.exp(y)
            ratio = torch.log(torch.sqrt(torch.exp(z) / denom))
            selected = torch.where(cond, ratio, z)
            gathered = torch.gather(selected, dim=2, index=idx)
            s = gathered.sum(dim=1, keepdim=True)
            mu = s.mean(dim=-1)
            logp = self.log_sm(gathered.transpose(1, 2))
            toks = torch.argmax(logp, dim=-1)
            return logp, toks, mu

    model1 = UniversalMathConvModel().eval()
    x1 = torch.randn(2, 16, 8)
    y1 = torch.randn(2, 16, 8)
    cond1 = (torch.randn(2, 16, 8) > 0)
    idx1 = torch.randint(0, 8, (2, 16, 4), dtype=torch.int64)

    with tempfile.TemporaryDirectory() as td:
        rep = export_kiri_graph(model1, (x1, y1, cond1, idx1), td, name="universal_math_conv")
        doc = rep["graph"]
        assert doc["format"] == "kiri_graph_ir"
        assert doc["version"] == 1
        assert (Path(td) / "kiri_graph.json").is_file()
        assert (Path(td) / "model.safetensors").is_file()

        op_names = {op["op"] for op in doc["ops"]}
        expected_ops = {
            "group_norm",
            "conv_transpose1d",
            "avg_pool1d",
            "max_pool1d",
            "sub",
            "div",
            "exp",
            "log",
            "sqrt",
            "tanh",
            "sigmoid",
            "where",
            "gather",
            "reduce_sum",
            "reduce_mean",
            "log_softmax",
            "argmax",
        }
        assert expected_ops.issubset(op_names), f"Missing ops: {expected_ops - op_names}"

        # Verify argmax output tensor has dtype="i64" and 8 bytes/elem
        toks_tid = doc["outputs"][1]
        toks_td = doc["tensors"][toks_tid]
        assert toks_td["dtype"] == "i64"
        assert toks_td["shape"] == [2, 4]
        assert toks_td["bytes"] == 2 * 4 * 8

    # 2. 2D Pooling (`avg_pool2d`, `max_pool2d`)
    class Pool2dModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.ap = nn.AvgPool2d(kernel_size=2, stride=2)
            self.mp = nn.MaxPool2d(kernel_size=2, stride=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.ap(x) + self.mp(x)

    with tempfile.TemporaryDirectory() as td:
        rep2d = export_kiri_graph(Pool2dModel().eval(), torch.randn(1, 4, 8, 8), td, name="pool2d")
        assert {"avg_pool2d", "max_pool2d", "add"}.issubset({op["op"] for op in rep2d["graph"]["ops"]})

    # 3. Speech / Audio / TTS / LLM specialized helper modules:
    #    RelShift, STFT, ISTFT, LengthRegulate, KVCacheUpdate
    class SpeechTTSLLMModulesModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.rel_shift = RelShift()
            self.stft = STFT(n_fft=32, hop_length=8, win_length=32, center=True, mode="complex")
            self.istft = ISTFT(n_fft=32, hop_length=8, win_length=32, center=True, length=64)
            self.len_reg = LengthRegulate(max_len=12)
            self.kv_k = KVCacheUpdate(max_len=16, axis=2, slot="layer0.k")

        def forward(
            self,
            rel_scores: torch.Tensor,
            wav: torch.Tensor,
            enc: torch.Tensor,
            durs: torch.Tensor,
            k_step: torch.Tensor,
        ):
            shifted = self.rel_shift(rel_scores)
            spec = self.stft(wav)
            rec = self.istft(spec)
            reg = self.len_reg(enc, durs)
            k_full = self.kv_k(k_step)
            return shifted, rec, reg, k_full

    m_spec = SpeechTTSLLMModulesModel().eval()
    rel_in = torch.randn(1, 2, 4, 7)
    wav_in = torch.randn(1, 64)
    enc_in = torch.randn(1, 4, 8)
    durs_in = torch.tensor([[2, 3, 1, 2]], dtype=torch.int64)
    k_in = torch.randn(1, 2, 3, 8)

    with tempfile.TemporaryDirectory() as td:
        rep_s = export_kiri_graph(m_spec, (rel_in, wav_in, enc_in, durs_in, k_in), td, name="speech_tts_llm")
        doc_s = rep_s["graph"]
        ops_by_name = {op["op"]: op for op in doc_s["ops"]}
        for required in ("rel_shift", "stft", "istft", "length_regulate", "kv_cache_update"):
            assert required in ops_by_name, f"Missing {required!r} in exported ops"

        # Verify RelShift output shape [1, 2, 4, 4]
        rs_out_td = doc_s["tensors"][ops_by_name["rel_shift"]["outputs"][0]]
        assert rs_out_td["shape"] == [1, 2, 4, 4]

        # Verify STFT/ISTFT window weights, complex [B, 2, n_bins, n_frames] layout, and attrs
        assert "window" in ops_by_name["stft"]["weights"]
        assert ops_by_name["stft"]["attrs"]["n_fft"] == 32
        assert ops_by_name["stft"]["attrs"]["hop_length"] == 8
        assert ops_by_name["stft"]["attrs"]["mode"] == "complex"
        stft_out_td = doc_s["tensors"][ops_by_name["stft"]["outputs"][0]]
        assert stft_out_td["shape"] == [1, 2, 17, 9]
        assert "window" in ops_by_name["istft"]["weights"]
        assert ops_by_name["istft"]["attrs"]["length"] == 64

        # Verify LengthRegulate has 2 inputs and max_len=12 sized in static arena
        assert len(ops_by_name["length_regulate"]["inputs"]) == 2
        assert ops_by_name["length_regulate"]["attrs"]["max_len"] == 12
        lr_out_td = doc_s["tensors"][ops_by_name["length_regulate"]["outputs"][0]]
        assert lr_out_td["shape"] == [1, 12, 8]

        # Verify KVCacheUpdate static arena output is sized for max_len=16 (not trace len=3)
        kv_op = ops_by_name["kv_cache_update"]
        assert kv_op["attrs"]["max_len"] == 16
        assert kv_op["attrs"]["axis"] == 2
        assert kv_op["attrs"]["slot"] == "layer0.k"
        kv_out_td = doc_s["tensors"][kv_op["outputs"][0]]
        assert kv_out_td["shape"] == [1, 2, 16, 8]
        assert kv_out_td["bytes"] == 1 * 2 * 16 * 8 * 4

        # Verify export did not mutate PyTorch KVCacheUpdate cursor state
        assert m_spec.kv_k._pos == 0
        assert m_spec.kv_k._cache is None

        # Verify PyTorch eager execution of STFT -> ISTFT roundtrip and KVCacheUpdate multi-step
        with torch.no_grad():
            sh, rec, reg, k1 = m_spec(rel_in, wav_in, enc_in, durs_in, k_in)
            assert tuple(sh.shape) == (1, 2, 4, 4)
            assert float((rec - wav_in).abs().max().item()) < 1e-5
            assert tuple(reg.shape) == (1, 8, 8)
            assert tuple(k1.shape) == (1, 2, 3, 8)
            k2 = m_spec.kv_k(torch.randn(1, 2, 2, 8))
            assert tuple(k2.shape) == (1, 2, 5, 8)
            m_spec.kv_k.reset_state()
            assert m_spec.kv_k._pos == 0


def test_export_pad_dynamic_nd_dtypes_and_modes():
    class DynPadShift(nn.Module):
        def __init__(self, c_in=4, c_out=6, k=3):
            super().__init__()
            self.k = k
            self.proj = nn.Linear(c_in * k, c_out)

        def forward(self, x):
            # EquivConv1dAsLinear pattern: F.pad + dynamic relative slices + cat + linear
            xp = F.pad(x, (self.k - 1, 1), mode="constant", value=0.0)
            taps = []
            for j in range(self.k):
                rem = self.k - 1 - j
                taps.append(xp[:, :, j : (-rem if rem > 0 else None)].transpose(1, 2))
            cols = torch.cat(taps, dim=-1)
            return self.proj(cols).transpose(1, 2)

    class MultiModePad(nn.Module):
        def forward(self, x, ids):
            y_nd = F.pad(x, (1, 2, 1, 0), mode="constant", value=-1.5)
            y_ref = F.pad(x, (0, 4), mode="reflect")
            y_rep = F.pad(x, (2, 1), mode="replicate")
            y_ids = F.pad(ids, (1, 0), mode="constant", value=7)
            return y_nd, y_ref, y_rep, y_ids

    torch.manual_seed(0)
    m_dyn = DynPadShift().eval()
    m_mm = MultiModePad().eval()

    with tempfile.TemporaryDirectory(prefix="kiri_pad_test_") as td:
        tdp = Path(td)
        # 1. Dynamic-axis EquivConv1dAsLinear pad pattern
        x_ex = torch.randn(1, 4, 11)
        exp_dyn = export_kiri_graph(
            m_dyn,
            (x_ex,),
            tdp / "dyn",
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {2: "L"}},
            max_dims={"L": 32},
        )
        doc_dyn = json.loads(Path(exp_dyn["graph_path"]).read_text())
        assert any(op["op"] == "pad" for op in doc_dyn["ops"])

        # 2. Multi-axis ND, reflect, replicate, and int64 constant pad
        x_mm = torch.randn(1, 3, 5)
        ids_mm = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
        exp_mm = export_kiri_graph(
            m_mm,
            (x_mm, ids_mm),
            tdp / "mm",
            input_names=["x", "ids"],
            output_names=["y_nd", "y_ref", "y_rep", "y_ids"],
        )
        # 3. FP16 multi-axis pad
        exp_f16 = export_kiri_graph(
            m_mm,
            (x_mm, ids_mm),
            tdp / "mm_f16",
            input_names=["x", "ids"],
            output_names=["y_nd", "y_ref", "y_rep", "y_ids"],
            activation_dtype="f16",
        )

        if NativeSession.is_available():
            with NativeSession.load(exp_dyn["graph_path"], exp_dyn["weights_path"]) as sess:
                for L in (7, 13, 25):
                    x_t = torch.randn(1, 4, L)
                    with torch.no_grad():
                        ref = m_dyn(x_t).numpy()
                    got = sess.run({"x": x_t.numpy()})["y"]
                    assert got.shape == ref.shape
                    assert np.max(np.abs(got - ref)) < 1e-5
                assert sess.arena_stats()["run_alloc_count"] == 0

            with NativeSession.load(exp_mm["graph_path"], exp_mm["weights_path"]) as sess:
                with torch.no_grad():
                    r_nd, r_ref, r_rep, r_ids = m_mm(x_mm, ids_mm)
                out = sess.run({"x": x_mm.numpy(), "ids": ids_mm.numpy()})
                assert np.max(np.abs(out["y_nd"] - r_nd.numpy())) < 1e-6
                assert np.max(np.abs(out["y_ref"] - r_ref.numpy())) < 1e-6
                assert np.max(np.abs(out["y_rep"] - r_rep.numpy())) < 1e-6
                assert np.array_equal(out["y_ids"], r_ids.numpy())
                assert sess.arena_stats()["run_alloc_count"] == 0

            doc_f16 = json.loads(Path(exp_f16["graph_path"]).read_text())
            f16_pad_dtypes = [
                doc_f16["tensors"][op["outputs"][0]]["dtype"]
                for op in doc_f16["ops"] if op["op"] == "pad"
            ]
            assert f16_pad_dtypes.count("f16") == 3 and f16_pad_dtypes.count("i64") == 1
            with NativeSession.load(exp_f16["graph_path"], exp_f16["weights_path"]) as sess:
                with torch.no_grad():
                    r_nd, r_ref, r_rep, r_ids = m_mm(x_mm, ids_mm)
                out = sess.run({"x": x_mm.numpy(), "ids": ids_mm.numpy()})
                assert np.max(np.abs(out["y_nd"] - r_nd.numpy())) < 5e-3
                assert np.max(np.abs(out["y_ref"] - r_ref.numpy())) < 5e-3
                assert np.max(np.abs(out["y_rep"] - r_rep.numpy())) < 5e-3
                assert np.array_equal(out["y_ids"], r_ids.numpy())
                assert sess.arena_stats()["run_alloc_count"] == 0


def test_export_dynamic_reshape_large_concat_and_slice1_broadcast():
    class DynReshapeMod(nn.Module):
        def forward(self, x):
            # (1, 8, T_in) -> (1, 8, -1, 4): must infer axis 2, NOT batch axis 0
            return x.reshape(1, 8, -1, 4)

    class LargeConcatMod(nn.Module):
        def forward(self, x):
            # 12 chunks (> MAX_IO=8) along axis 0 with dynamic last axis L
            parts = [x + float(i) for i in range(12)]
            return torch.cat(parts, dim=0)

    class Slice1BroadcastMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("k", torch.tensor([[[1.0, 2.0, 3.0]]], dtype=torch.float32))

        def forward(self, x):
            # x: (1, 4, L) -> x[:, :, 0:1] must keep static dim 1 so broadcast gives [1, 4, 3]
            return (x[:, :, 0:1] * 0.0) + self.k

    with tempfile.TemporaryDirectory(prefix="kiri_irodori_fixes_") as td:
        tdp = Path(td)
        # 1. Dynamic reshape with explicit -1
        m_r = DynReshapeMod().eval()
        exp_r = export_kiri_graph(
            m_r,
            (torch.randn(1, 8, 12),),
            tdp / "reshape",
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {2: "T_in"}},
            max_dims={"T_in": 32},
        )
        doc_r = json.loads(Path(exp_r["graph_path"]).read_text())
        rop = [op for op in doc_r["ops"] if op["op"] == "reshape"][0]
        assert rop["attrs"]["shape"] == [1, 8, -1, 4], f"Unexpected reshape attr: {rop['attrs']}"

        # 2. >8-input concat tree split
        m_c = LargeConcatMod().eval()
        exp_c = export_kiri_graph(
            m_c,
            (torch.randn(1, 3, 5),),
            tdp / "concat12",
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {2: "L"}},
            max_dims={"L": 16},
        )
        doc_c = json.loads(Path(exp_c["graph_path"]).read_text())
        cat_ops = [op for op in doc_c["ops"] if op["op"] == "concat"]
        assert len(cat_ops) >= 2 and all(len(op["inputs"]) <= 8 for op in cat_ops)

        # 3. Static size-1 slice broadcast preserves static dim 3
        m_s = Slice1BroadcastMod().eval()
        exp_s = export_kiri_graph(
            m_s,
            (torch.randn(1, 4, 6),),
            tdp / "slice1",
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {2: "L"}},
            max_dims={"L": 16},
        )
        doc_s = json.loads(Path(exp_s["graph_path"]).read_text())
        out_td = doc_s["tensors"][doc_s["outputs"][0]]
        assert out_td["shape"] == [1, 4, 3], f"Unexpected slice1 broadcast shape: {out_td}"
        assert out_td.get("sym_shape", [1, 4, 3]) == [1, 4, 3], f"Unexpected sym_shape: {out_td}"

        if NativeSession.is_available():
            with NativeSession.load(exp_r["graph_path"], exp_r["weights_path"]) as sess:
                for T_in in (12, 20, 32):
                    xt = torch.randn(1, 8, T_in)
                    got = sess.run({"x": xt.numpy()})["y"]
                    ref = m_r(xt).numpy()
                    assert got.shape == ref.shape and np.max(np.abs(got - ref)) < 1e-6
                assert sess.arena_stats()["run_alloc_count"] == 0

            with NativeSession.load(exp_c["graph_path"], exp_c["weights_path"]) as sess:
                for L in (5, 11):
                    xt = torch.randn(1, 3, L)
                    got = sess.run({"x": xt.numpy()})["y"]
                    ref = m_c(xt).numpy()
                    assert got.shape == ref.shape and np.max(np.abs(got - ref)) < 1e-6
                assert sess.arena_stats()["run_alloc_count"] == 0

            with NativeSession.load(exp_s["graph_path"], exp_s["weights_path"]) as sess:
                for L in (4, 9):
                    xt = torch.randn(1, 4, L)
                    got = sess.run({"x": xt.numpy()})["y"]
                    ref = m_s(xt).numpy()
                    assert got.shape == ref.shape and np.max(np.abs(got - ref)) < 1e-6
                assert sess.arena_stats()["run_alloc_count"] == 0


def test_v2_device_hal_stats_and_generate() -> None:
    import json
    from safetensors.numpy import save_file

    if not NativeSession.is_available():
        return
    backends = NativeSession.available_backends()
    assert "cpu" in backends, f"Expected cpu in available_backends, got {backends}"
    cpu_name = NativeSession.device_name_for("cpu")
    assert isinstance(cpu_name, str) and len(cpu_name) > 0

    V, D, gs = 8, 16, 16
    rng = np.random.default_rng(123)
    emb_q = rng.integers(0, 255, size=(V, D // 2), dtype=np.uint8)
    emb_s = np.full((V, 1), 0.1, dtype=np.float32)
    lm_q = rng.integers(0, 255, size=(V, D // 2), dtype=np.uint8)
    lm_s = np.full((V, 1), 0.1, dtype=np.float32)
    ir = {
        "format": "kiri_graph_ir",
        "version": 1,
        "name": "py_v2_gen",
        "inputs": [0, 1],
        "outputs": [4],
        "tensors": [
            {"id": 0, "name": "input_ids", "dtype": "i64", "shape": [1, 1]},
            {"id": 1, "name": "pos_offset", "dtype": "i64", "shape": [1]},
            {"id": 2, "name": "h", "dtype": "f32", "shape": [1, 1, D]},
            {"id": 3, "name": "hc", "dtype": "f32", "shape": [1, 16, D], "sym_shape": [1, "T_kv", D]},
            {"id": 4, "name": "logits", "dtype": "f32", "shape": [1, 1, V]},
        ],
        "ops": [
            {"op": "embedding", "inputs": [0], "outputs": [2], "weights": {"qweight": "e.q", "scales": "e.s"}, "attrs": {"vocab_size": V, "dim": D, "group_size": gs}},
            {"op": "kv_cache_update", "inputs": [2], "outputs": [3], "weights": {}, "attrs": {"axis": 1, "max_len": 16, "slot": "k0"}},
            {"op": "w4_linear", "inputs": [2], "outputs": [4], "weights": {"qweight": "l.q", "scales": "l.s"}, "attrs": {"group_size": gs, "symmetric": True}},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "kiri_graph.json").write_text(json.dumps(ir))
        save_file({"e.q": emb_q, "e.s": emb_s, "l.q": lm_q, "l.s": lm_s}, str(tdp / "model.safetensors"))

        with NativeSession.load(tdp, device="cpu", enable_fusion=True, enable_repack=True, enable_graph_capture=True, enable_l2_pin=True) as s_cpu:
            assert s_cpu.backend == "cpu"
            assert s_cpu.abi_version == 2
            st_cpu = s_cpu.stats()
            assert st_cpu["backend"] == "cpu" and st_cpu["run_alloc_count"] == 0
            toks_cpu = s_cpu.generate([1, 3], pos_input="pos_offset", max_new_tokens=5, temperature=0.0)
            assert len(toks_cpu) == 5

        with NativeSession.load(tdp, device="auto") as s_auto:
            assert s_auto.backend in backends
            toks_auto = s_auto.generate([1, 3], pos_input="pos_offset", max_new_tokens=5, temperature=0.0)
            assert toks_auto == toks_cpu, f"auto ({s_auto.backend}) generate mismatch: {toks_auto} vs {toks_cpu}"


def test_equal_numel_orthogonal_broadcast() -> None:
    """Regression test: [3, 16, 1] * [3, 1, 16] -> [3, 16, 16] has equal input numels (48 == 48 != 768)."""
    import json
    import tempfile
    from pathlib import Path
    from safetensors.numpy import save_file

    rng = np.random.default_rng(123)
    a = rng.standard_normal((3, 16, 1)).astype(np.float32)
    b = rng.standard_normal((3, 1, 16)).astype(np.float32)
    ref = a * b
    ir = {
        "format": "kiri_graph_ir",
        "version": 1,
        "name": "ortho_bcast_test",
        "inputs": [0, 1],
        "outputs": [2],
        "tensors": [
            {"id": 0, "name": "a", "dtype": "f32", "shape": [3, 16, 1]},
            {"id": 1, "name": "b", "dtype": "f32", "shape": [3, 1, 16]},
            {"id": 2, "name": "y", "dtype": "f32", "shape": [3, 16, 16]},
        ],
        "ops": [
            {"op": "mul", "inputs": [0, 1], "outputs": [2], "weights": {}, "attrs": {}},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "kiri_graph.json").write_text(json.dumps(ir))
        save_file({}, str(tdp / "model.safetensors"))
        for dev in ("cpu", "auto"):
            with NativeSession.load(tdp, device=dev) as sess:
                out = sess.run({"a": a, "b": b})["y"]
                diff = float(np.max(np.abs(out - ref)))
                assert diff < 1e-6, f"device={dev} ({sess.backend}) max_abs_diff={diff}"


if __name__ == "__main__":
    tests = [
        test_zero_kiri_imports_ast_and_subprocess,
        test_seed_vq_linear_forward_parity,
        test_e8_2p0_nested_split_merge_roundtrip,
        test_quantized_linear_w4_w8_forward_parity,
        test_lrq_linear_forward_parity,
        test_compiled_and_structural_layers,
        test_checkpoint_load_and_inspect_standalone,
        test_export_kiri_graph_shared_fwht_and_static_arena_and_native_parity,
        test_export_lrq_licm_conv1d_embedding_native_parity,
        test_kernel_status_reports_dict,
        test_metal_mps_fused_kernels_parity,
        test_conformer_encoder_dynamic_t_and_fp16_arena_native_parity,
        test_export_matmul_gqa_causal_sdpa_and_explicit_cast,
        test_conv_bn_algebraic_folding_and_unfolded_export,
        test_export_universal_ops_schema_and_arena,
        test_export_pad_dynamic_nd_dtypes_and_modes,
        test_export_dynamic_reshape_large_concat_and_slice1_broadcast,
        test_v2_device_hal_stats_and_generate,
        test_equal_numel_orthogonal_broadcast,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TESTS PASSED (NativeSession available={NativeSession.is_available()}, metal={kernel_status()['metal']})")
