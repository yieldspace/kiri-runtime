"""Comprehensive tests for Multi-Function Graph IR (`export_kiri_bundle`, `Session`).

Covers:
  1. `single` pipeline (both v1 backward compatibility and v2 bundles), shared weight
     deduplication, `extra_files`, and duck-typed external custom layers.
  2. `autoregressive` pipeline (stateful `KVCacheUpdate` causal model AND explicit
     `state_pairs` prefill + step recurrent model) with exact PyTorch parity.
  3. `tdt_greedy` and `rnnt_greedy` pipelines (3-function `encoder` + recurrent
     `prednet_step` + `joint_step`), verifying exact token-for-token & timestamp
     parity against PyTorch reference AND incremental chunk-by-chunk decoding.
  4. `streaming_cached` pipeline (stateful chunked encoder + TDT greedy decoder),
     verifying exact parity and `reset_state()` idempotence.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import kiri_runtime as kr
from kiri_runtime import (
    Session,
    FactorizedLinear,
    KVCacheUpdate,
    QuantSpec,
    QuantizedConv1d,
    QuantizedEmbedding,
    QuantizedLinear,
    RoPE,
    SeedVQLinear,
    SeedVQSpec,
    export_kiri_bundle,
)


# ---------------------------------------------------------------------------
# 1. Single pipeline (v1 & v2), Weight Deduplication, Extra Files & Duck-Typing
# ---------------------------------------------------------------------------

def test_weight_dedup_and_duck_typing() -> None:
    torch.manual_seed(101)
    d = 32
    shared_w = nn.Parameter(torch.randn(d, d) * 0.2)

    class SharedLinearModel(nn.Module):
        def __init__(self, w: nn.Parameter, scale: float) -> None:
            super().__init__()
            self.w = w
            self.scale = scale
            self.bias = nn.Parameter(torch.randn(d) * 0.05)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.silu(F.linear(x, self.w, self.bias)) * self.scale

    # External duck-typed custom classes (distinct class objects from kiri_runtime.layers)
    class ExternalFactorized(nn.Module):
        def __init__(self, in_f: int, r: int, out_f: int) -> None:
            super().__init__()
            self.proj_a = nn.Linear(in_f, r, bias=False)
            self.proj_b = nn.Linear(r, out_f, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj_b(self.proj_a(x))

    ExternalFactorized.__name__ = "FactorizedLinear"

    class DuckTypedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fact = ExternalFactorized(d, 8, d)
            q_conv = nn.Conv1d(d, d, kernel_size=1, bias=True)
            self.qconv = QuantizedConv1d(
                d,
                d,
                kernel_size=1,
                spec=QuantSpec(bits=8, group_size=16, symmetric=True),
                q_int=torch.randint(-64, 64, (d, d), dtype=torch.int8),
                scales=torch.full((d, 2), 0.02, dtype=torch.float16),
                bias=q_conv.bias.detach().clone(),
            )
            self.qlinear = QuantizedLinear(
                d,
                d,
                QuantSpec(bits=4, group_size=16, symmetric=True),
                q_int=torch.randint(-7, 7, (d, d), dtype=torch.int8),
                scales=torch.full((d, 2), 0.05, dtype=torch.float16),
                bias=torch.randn(d) * 0.05,
            )
            self.svq = SeedVQLinear(
                d,
                d,
                SeedVQSpec(mode="e8_2p0", group_size=16, use_fwht=False),
                codes=torch.randint(0, 256, (d, (d // 8) * 2), dtype=torch.uint8),
                scales=torch.full((d, 2), 0.05, dtype=torch.float16),
                bias=torch.randn(d) * 0.05,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fact(x)
            h = self.qconv(h.transpose(1, 2)).transpose(1, 2)
            h = self.qlinear(h)
            return self.svq(h)

    m_a = SharedLinearModel(shared_w, 1.0).eval()
    m_b = SharedLinearModel(shared_w, 0.5).eval()
    m_duck = DuckTypedModel().eval()

    x_ex = torch.randn(1, 4, d)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # (A) Single-function Graph IR bundle
        single_dir = td_path / "single"
        export_kiri_bundle(
            {
                "main": {
                    "model": m_a,
                    "example_inputs": x_ex,
                    "input_names": ["x"],
                    "output_names": ["y"],
                    "dynamic_axes": {"x": {1: "T"}},
                    "max_dims": {"T": 8},
                }
            },
            single_dir,
            name="single_fn",
        )
        with Session.load(single_dir) as bs_single:
            assert bs_single.function_names == ["main"]
            assert bs_single.default_function == "main"
            assert bs_single.pipeline["type"] == "single"
            x_test = torch.randn(1, 6, d)
            with torch.no_grad():
                ref = m_a(x_test).numpy()
            out = bs_single.run_pipeline({"x": x_test.numpy()})["y"]
            assert np.allclose(out, ref, atol=1e-4), f"single max diff={np.max(np.abs(out - ref))}"

        # (B) v2 bundle with shared weight deduplication, extra_files, and duck-typed layers
        v2_dir = td_path / "v2"
        summary = export_kiri_bundle(
            {
                "fn_a": {
                    "model": m_a,
                    "example_inputs": x_ex,
                    "input_names": ["x"],
                    "output_names": ["y"],
                    "dynamic_axes": {"x": {1: "T"}},
                    "max_dims": {"T": 8},
                    "preferred_backend": "webgpu",
                },
                "fn_b": {
                    "model": m_b,
                    "example_inputs": x_ex,
                    "input_names": ["x"],
                    "output_names": ["y"],
                    "dynamic_axes": {"x": {1: "T"}},
                    "max_dims": {"T": 8},
                    "preferred_backend": "cpu",
                },
                "fn_duck": {
                    "model": m_duck,
                    "example_inputs": x_ex,
                    "input_names": ["x"],
                    "output_names": ["y"],
                    "preferred_backend": "auto",
                },
            },
            v2_dir,
            name="multi_single_bundle",
            default_function="fn_a",
            pipeline={"type": "single", "function": "fn_a"},
            metadata={"task": "unit_test"},
            extra_files={"vocab.json": json.dumps(["a", "b", "c"])},
        )

        assert (v2_dir / "vocab.json").is_file()
        assert json.loads((v2_dir / "vocab.json").read_text(encoding="utf-8")) == ["a", "b", "c"]

        # Verify shared_w was deduplicated: fn_b's linear op must reference fn_a's weight key!
        gdoc = summary["graph"]
        assert gdoc["version"] == 2
        assert gdoc["functions"]["fn_a"]["preferred_backend"] == "webgpu"
        assert gdoc["functions"]["fn_b"]["preferred_backend"] == "cpu"
        w_a = gdoc["functions"]["fn_a"]["ops"][0]["weights"]["weight"]
        w_b = gdoc["functions"]["fn_b"]["ops"][0]["weights"]["weight"]
        assert w_a == w_b, f"Expected deduplicated shared weight key, got {w_a} vs {w_b}"

        # Verify duck-typed layers emitted quantized ops cleanly
        duck_ops = [op["op"] for op in gdoc["functions"]["fn_duck"]["ops"]]
        assert "w8_linear" in duck_ops, f"Expected w8_linear from QuantizedConv1d, got {duck_ops}"
        assert "w4_linear" in duck_ops, f"Expected w4_linear from QuantizedLinear, got {duck_ops}"
        assert "e8_linear" in duck_ops, f"Expected e8_linear from SeedVQLinear, got {duck_ops}"

        with Session.load(v2_dir) as bs:
            assert bs.function_names == ["fn_a", "fn_b", "fn_duck"]
            assert bs.default_function == "fn_a"
            assert bs.metadata == {"task": "unit_test"}

            x_test = torch.randn(1, 5, d)
            with torch.no_grad():
                ref_a = m_a(x_test).numpy()
                ref_b = m_b(x_test).numpy()
                ref_duck = m_duck(x_ex).numpy()

            out_a = bs.run_pipeline({"x": x_test.numpy()})["y"]
            out_b = bs.call("fn_b", {"x": x_test.numpy()})["y"]
            out_duck = bs.call("fn_duck", {"x": x_ex.numpy()})["y"]

            assert np.allclose(out_a, ref_a, atol=1e-4)
            assert np.allclose(out_b, ref_b, atol=1e-4)
            assert np.allclose(out_duck, ref_duck, atol=2e-3), (
                f"duck max diff={np.max(np.abs(out_duck - ref_duck))}"
            )
            stats = bs.arena_stats()
            assert stats["total_arena_bytes"] > 0
            assert stats["total_run_alloc_count"] == 0


# ---------------------------------------------------------------------------
# 2. Autoregressive Pipeline (KVCacheUpdate stateful + explicit state_pairs)
# ---------------------------------------------------------------------------

def test_autoregressive_kv_cache_and_explicit_state() -> None:
    torch.manual_seed(202)
    vocab = 16
    d_model = 16
    n_heads = 2
    head_dim = d_model // n_heads
    max_seq = 16

    # (A) Implicit stateful causal self-attention with KVCacheUpdate
    class TinyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.kv_k = KVCacheUpdate(max_len=max_seq, axis=2, slot="k0")
            self.kv_v = KVCacheUpdate(max_len=max_seq, axis=2, slot="v0")
            self.o_proj = nn.Linear(d_model, d_model)
            self.lm_head = nn.Linear(d_model, vocab)

        def reset_state(self) -> None:
            self.kv_k.reset_state()
            self.kv_v.reset_state()

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            x = self.emb(input_ids)  # [1, T, D]
            b, t, _ = x.shape
            q = self.q_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2)
            k = self.k_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2)
            v = self.v_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2)
            k_all = self.kv_k(k)
            v_all = self.kv_v(v)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(t > 1))
            out = self.o_proj(attn.transpose(1, 2).reshape(b, t, d_model))
            return self.lm_head(F.silu(out + x))

    lm = TinyCausalLM().eval()
    prompt = [2, 5, 1]
    max_new = 6

    # PyTorch reference greedy autoregressive decode
    lm.reset_state()
    with torch.no_grad():
        pf_logits = lm(torch.tensor([prompt], dtype=torch.long))
        next_tok = int(pf_logits[0, -1].argmax().item())
        ref_tokens: List[int] = [next_tok]
        last_ref_logits = pf_logits.numpy()
        for _ in range(max_new - 1):
            step_logits = lm(torch.tensor([[next_tok]], dtype=torch.long))
            last_ref_logits = step_logits.numpy()
            next_tok = int(step_logits[0, -1].argmax().item())
            ref_tokens.append(next_tok)
    lm.reset_state()

    with tempfile.TemporaryDirectory() as td:
        kv_dir = Path(td) / "kv_lm"
        export_kiri_bundle(
            {
                "decode_step": {
                    "model": lm,
                    "example_inputs": torch.tensor([[1, 2, 3]], dtype=torch.long),
                    "input_names": ["input_ids"],
                    "output_names": ["logits"],
                    "dynamic_axes": {"input_ids": {1: "T"}},
                    "max_dims": {"T": max_seq},
                    "preferred_backend": "cpu",
                }
            },
            kv_dir,
            name="tiny_causal_kv",
            pipeline={
                "type": "autoregressive",
                "step_function": "decode_step",
                "token_input": "input_ids",
                "logits_output": "logits",
                "max_tokens": max_new,
            },
        )
        with Session.load(kv_dir) as bs:
            res1 = bs.run_pipeline({"input_ids": np.array([prompt], dtype=np.int64)})
            assert res1["tokens"] == ref_tokens, f"KV AR mismatch: {res1['tokens']} vs {ref_tokens}"
            assert np.allclose(res1["logits"], last_ref_logits, atol=1e-4)

            # Verify automatic reset_state produces identical tokens on second run
            res2 = bs.run_pipeline({"input_ids": np.array([prompt], dtype=np.int64)})
            assert res2["tokens"] == ref_tokens

    # (B) Explicit state_pairs prefill + step recurrent LM with EOS stopping
    class ExplicitStateStep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.w_x = nn.Linear(d_model, d_model)
            self.w_h = nn.Linear(d_model, d_model, bias=False)
            self.head = nn.Linear(d_model, vocab)

        def forward(
            self, input_ids: torch.Tensor, h_in: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            x = self.emb(input_ids).squeeze(1)  # [1, D]
            h_out = torch.tanh(self.w_x(x) + self.w_h(h_in))
            logits = self.head(h_out)
            return logits, h_out

    step_mod = ExplicitStateStep().eval()
    bos_id = 1
    with torch.no_grad():
        h = torch.zeros(1, d_model)
        tok = bos_id
        ref_explicit: List[int] = []
        for _ in range(5):
            lg, h = step_mod(torch.tensor([[tok]], dtype=torch.long), h)
            tok = int(lg[0].argmax().item())
            ref_explicit.append(tok)

    # Pick a generated token as EOS and verify stopping at its first occurrence
    eos_stop_id = next((tok for i, tok in enumerate(ref_explicit) if i > 0 and tok not in ref_explicit[:i]), ref_explicit[0])
    expected_with_eos = ref_explicit[: ref_explicit.index(eos_stop_id)]

    with tempfile.TemporaryDirectory() as td:
        ex_dir = Path(td) / "explicit_ar"
        export_kiri_bundle(
            {
                "decode_step": {
                    "model": step_mod,
                    "example_inputs": (torch.tensor([[1]], dtype=torch.long), torch.zeros(1, d_model)),
                    "input_names": ["input_ids", "h_in"],
                    "output_names": ["logits", "h_out"],
                    "preferred_backend": "cpu",
                }
            },
            ex_dir,
            name="explicit_state_ar",
            pipeline={
                "type": "autoregressive",
                "step_function": "decode_step",
                "token_input": "input_ids",
                "logits_output": "logits",
                "bos_id": bos_id,
                "max_tokens": 5,
                "state_pairs": [["h_in", "h_out"]],
            },
        )
        with Session.load(ex_dir) as bs:
            res = bs.run_pipeline({})
            assert res["tokens"] == ref_explicit, f"{res['tokens']} != {ref_explicit}"

            # Test EOS early stop override via kwargs
            res_eos = bs.run_pipeline({}, eos_id=eos_stop_id)
            assert res_eos["tokens"] == expected_with_eos, (
                f"EOS stop mismatch: {res_eos['tokens']} != {expected_with_eos}"
            )


# ---------------------------------------------------------------------------
# 3. TDT Greedy & RNN-T Greedy (3-Function + Incremental Chunk Decoding)
# ---------------------------------------------------------------------------

class _TinyEncoder(nn.Module):
    def __init__(self, in_dim: int, enc_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, enc_dim)
        self.norm = nn.LayerNorm(enc_dim)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.norm(F.silu(self.proj(feats)))


class _TinyPredNetStep(nn.Module):
    """Recurrent prediction network step with 2 state tensors (h, c) like an LSTM cell."""

    def __init__(self, vocab_size: int, pred_dim: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, pred_dim)
        self.ih = nn.Linear(pred_dim, pred_dim * 2)
        self.hh = nn.Linear(pred_dim, pred_dim * 2, bias=False)
        self.out_proj = nn.Linear(pred_dim, pred_dim)

    def forward(
        self, token: torch.Tensor, h_in: torch.Tensor, c_in: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = self.emb(token)  # [1, 1, D]
        gates = self.ih(e) + self.hh(h_in)
        g_i, g_f = torch.chunk(gates, 2, dim=-1)
        c_out = torch.sigmoid(g_f) * c_in + torch.tanh(g_i)
        h_out = torch.tanh(c_out)
        pred_proj = self.out_proj(h_out)
        return pred_proj, h_out, c_out


class _TinyJointStep(nn.Module):
    def __init__(self, enc_dim: int, pred_dim: int, joint_dim: int, out_dim: int) -> None:
        super().__init__()
        self.enc_lin = nn.Linear(enc_dim, joint_dim)
        self.pred_lin = nn.Linear(pred_dim, joint_dim)
        self.out_lin = nn.Linear(joint_dim, out_dim)

    def forward(self, enc_proj: torch.Tensor, pred_proj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.enc_lin(enc_proj) + self.pred_lin(pred_proj))
        return self.out_lin(h)


def _pytorch_ref_tdt_greedy(
    enc_frames: torch.Tensor,
    prednet: _TinyPredNetStep,
    joint: _TinyJointStep,
    *,
    blank_id: int,
    durations: List[int],
    max_symbols: int = 10,
) -> Tuple[List[int], List[int]]:
    pred_dim = prednet.emb.embedding_dim
    h = torch.zeros(1, 1, pred_dim)
    c = torch.zeros(1, 1, pred_dim)
    with torch.no_grad():
        pred_proj, h, c = prednet(torch.tensor([[blank_id]], dtype=torch.long), h, c)
        T = int(enc_frames.shape[1])
        t = 0
        symbols_on_frame = 0
        tokens: List[int] = []
        timestamps: List[int] = []
        use_tdt = len(durations) > 1
        while t < T:
            logits = joint(enc_frames[:, t : t + 1, :], pred_proj).reshape(-1)
            label = int(logits[: blank_id + 1].argmax().item())
            if use_tdt:
                dur = int(durations[int(logits[blank_id + 1 : blank_id + 1 + len(durations)].argmax().item())])
            else:
                dur = int(durations[0]) if (durations and label == blank_id) else (1 if label == blank_id else 0)

            if label == blank_id:
                if dur == 0:
                    dur = 1
                t += dur
                symbols_on_frame = 0
            else:
                tokens.append(label)
                timestamps.append(t)
                pred_proj, h, c = prednet(torch.tensor([[label]], dtype=torch.long), h, c)
                if dur == 0:
                    symbols_on_frame += 1
                    if symbols_on_frame >= max_symbols:
                        t += 1
                        symbols_on_frame = 0
                else:
                    t += dur
                    symbols_on_frame = 0
    return tokens, timestamps


def test_tdt_greedy_and_incremental_chunks_and_rnnt() -> None:
    torch.manual_seed(303)
    in_dim = 12
    enc_dim = 16
    pred_dim = 16
    joint_dim = 16
    blank_id = 7  # 8 labels: 0..6 tokens + 7 blank
    durations = [0, 1, 2, 3, 4]
    max_symbols = 4

    encoder = _TinyEncoder(in_dim, enc_dim).eval()
    prednet = _TinyPredNetStep(blank_id + 1, pred_dim).eval()
    joint = _TinyJointStep(enc_dim, pred_dim, joint_dim, (blank_id + 1) + len(durations)).eval()

    # Slightly bias duration & label weights so test exercises dur=0, dur>1, blank, and non-blank!
    with torch.no_grad():
        joint.out_lin.bias.zero_()
        joint.out_lin.bias[blank_id] = -0.15  # encourage plenty of non-blank emissions
        joint.out_lin.bias[blank_id + 1] = 0.25  # encourage dur=0 (multi-symbol + max_symbols)
        joint.out_lin.bias[blank_id + 3] = 0.20  # encourage dur=2 (multi-frame skips across chunks!)

    feats = torch.randn(1, 20, in_dim)
    with torch.no_grad():
        enc_ref = encoder(feats)
    ref_tokens, ref_ts = _pytorch_ref_tdt_greedy(
        enc_ref, prednet, joint, blank_id=blank_id, durations=durations, max_symbols=max_symbols
    )
    assert len(ref_tokens) >= 4, f"Expected nontrivial decoded tokens, got {ref_tokens}"

    with tempfile.TemporaryDirectory() as td:
        tdt_dir = Path(td) / "tdt_bundle"
        export_kiri_bundle(
            {
                "encoder": {
                    "model": encoder,
                    "example_inputs": torch.randn(1, 8, in_dim),
                    "input_names": ["feats"],
                    "output_names": ["enc_proj"],
                    "dynamic_axes": {"feats": {1: "T"}},
                    "max_dims": {"T": 32},
                    "preferred_backend": "webgpu",
                },
                "prednet_step": {
                    "model": prednet,
                    "example_inputs": (
                        torch.tensor([[blank_id]], dtype=torch.long),
                        torch.zeros(1, 1, pred_dim),
                        torch.zeros(1, 1, pred_dim),
                    ),
                    "input_names": ["token", "h_in", "c_in"],
                    "output_names": ["pred_proj", "h_out", "c_out"],
                    "preferred_backend": "cpu",
                },
                "joint_step": {
                    "model": joint,
                    "example_inputs": (torch.zeros(1, 1, enc_dim), torch.zeros(1, 1, pred_dim)),
                    "input_names": ["enc_proj", "pred_proj"],
                    "output_names": ["logits"],
                    "preferred_backend": "cpu",
                },
            },
            tdt_dir,
            name="tiny_tdt_asr",
            default_function="encoder",
            pipeline={
                "type": "tdt_greedy",
                "encoder_function": "encoder",
                "prednet_function": "prednet_step",
                "joint_function": "joint_step",
                "blank_id": blank_id,
                "durations": durations,
                "max_symbols": max_symbols,
                "encoder_output": "enc_proj",
                "pred_token_input": "token",
                "pred_output": "pred_proj",
                "joint_enc_input": "enc_proj",
                "joint_pred_input": "pred_proj",
                "joint_output": "logits",
                "pred_state_pairs": [["h_in", "h_out"], ["c_in", "c_out"]],
            },
        )

        with Session.load(tdt_dir) as bs:
            # 1. Full sequence TDT greedy decode
            full_res = bs.run_pipeline({"feats": feats.numpy()})
            assert full_res["tokens"] == ref_tokens, (
                f"TDT token mismatch: {full_res['tokens']} != {ref_tokens}"
            )
            assert full_res["timestamps"] == ref_ts, (
                f"TDT timestamp mismatch: {full_res['timestamps']} != {ref_ts}"
            )

            # 2. Incremental chunk-by-chunk decoding (splitting 20 frames into [6, 5, 4, 5])
            enc_np = full_res["encoder_outputs"]["enc_proj"]
            state = bs.init_tdt_state()
            inc_tokens: List[int] = []
            inc_ts: List[int] = []
            cursor = 0
            for sz in (6, 5, 4, 5):
                chunk_frames = enc_np[:, cursor : cursor + sz, :]
                cursor += sz
                step_res = bs.tdt_decode_frames(chunk_frames, state)
                inc_tokens.extend(step_res["tokens"])
                inc_ts.extend(step_res["timestamps"])

            assert inc_tokens == ref_tokens, (
                f"Incremental TDT mismatch: {inc_tokens} != {ref_tokens}"
            )
            assert inc_ts == ref_ts, f"Incremental timestamp mismatch: {inc_ts} != {ref_ts}"
            assert state["tokens"] == ref_tokens
            assert state["timestamps"] == ref_ts

    # Also test plain `rnnt_greedy` (durations=[1])
    joint_rnnt = _TinyJointStep(enc_dim, pred_dim, joint_dim, blank_id + 1).eval()
    ref_rnnt_toks, ref_rnnt_ts = _pytorch_ref_tdt_greedy(
        enc_ref, prednet, joint_rnnt, blank_id=blank_id, durations=[1], max_symbols=max_symbols
    )
    with tempfile.TemporaryDirectory() as td:
        rnnt_dir = Path(td) / "rnnt_bundle"
        export_kiri_bundle(
            {
                "encoder": {
                    "model": encoder,
                    "example_inputs": torch.randn(1, 8, in_dim),
                    "input_names": ["feats"],
                    "output_names": ["enc_proj"],
                    "dynamic_axes": {"feats": {1: "T"}},
                    "max_dims": {"T": 32},
                },
                "prednet_step": {
                    "model": prednet,
                    "example_inputs": (
                        torch.tensor([[blank_id]], dtype=torch.long),
                        torch.zeros(1, 1, pred_dim),
                        torch.zeros(1, 1, pred_dim),
                    ),
                    "input_names": ["token", "h_in", "c_in"],
                    "output_names": ["pred_proj", "h_out", "c_out"],
                },
                "joint_step": {
                    "model": joint_rnnt,
                    "example_inputs": (torch.zeros(1, 1, enc_dim), torch.zeros(1, 1, pred_dim)),
                    "input_names": ["enc_proj", "pred_proj"],
                    "output_names": ["logits"],
                },
            },
            rnnt_dir,
            name="tiny_rnnt",
            pipeline={
                "type": "rnnt_greedy",
                "blank_id": blank_id,
                "durations": [1],
                "max_symbols": max_symbols,
                "pred_state_pairs": [["h_in", "h_out"], ["c_in", "c_out"]],
            },
        )
        with Session.load(rnnt_dir) as bs:
            res = bs.run_pipeline({"feats": feats.numpy()})
            assert res["tokens"] == ref_rnnt_toks
            assert res["timestamps"] == ref_rnnt_ts


# ---------------------------------------------------------------------------
# 4. Streaming Cached Pipeline (Chunked Stateful Encoder + TDT Greedy Decoder)
# ---------------------------------------------------------------------------

def test_streaming_cached_encoder_with_tdt_decoder_and_reset() -> None:
    torch.manual_seed(404)
    in_dim = 12
    enc_dim = 16
    pred_dim = 16
    joint_dim = 16
    chunk_len = 5
    cache_len = 2
    blank_id = 6
    durations = [0, 1, 2, 3]
    max_symbols = 5

    class StatefulChunkEncoder(nn.Module):
        """Chunk encoder carrying a 2-frame causal context cache across chunks."""

        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(in_dim, enc_dim)
            self.conv = nn.Conv1d(enc_dim, enc_dim, kernel_size=cache_len + 1, padding=0)
            self.norm = nn.LayerNorm(enc_dim)

        def forward(
            self, chunk: torch.Tensor, cache_in: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # chunk: [1, chunk_len, in_dim], cache_in: [1, enc_dim, cache_len]
            h = F.silu(self.in_proj(chunk)).transpose(1, 2)  # [1, enc_dim, chunk_len]
            cat = torch.cat([cache_in, h], dim=2)  # [1, enc_dim, cache_len + chunk_len]
            y = self.conv(cat).transpose(1, 2)  # [1, chunk_len, enc_dim]
            y = self.norm(y)
            # Last `cache_len` frames become next chunk's cache
            cache_out = cat[:, :, chunk_len:]  # [1, enc_dim, cache_len]
            return y, cache_out

    chunk_enc = StatefulChunkEncoder().eval()
    prednet = _TinyPredNetStep(blank_id + 1, pred_dim).eval()
    joint = _TinyJointStep(enc_dim, pred_dim, joint_dim, (blank_id + 1) + len(durations)).eval()
    with torch.no_grad():
        joint.out_lin.bias.zero_()
        joint.out_lin.bias[blank_id] = -0.1

    chunks = [torch.randn(1, chunk_len, in_dim) for _ in range(4)]

    # PyTorch reference chunked encoding + TDT greedy decoding
    ref_enc_list: List[torch.Tensor] = []
    cache = torch.zeros(1, enc_dim, cache_len)
    with torch.no_grad():
        for ch in chunks:
            y_ch, cache = chunk_enc(ch, cache)
            ref_enc_list.append(y_ch)
    ref_full_enc = torch.cat(ref_enc_list, dim=1)
    ref_tokens, ref_ts = _pytorch_ref_tdt_greedy(
        ref_full_enc, prednet, joint, blank_id=blank_id, durations=durations, max_symbols=max_symbols
    )

    with tempfile.TemporaryDirectory() as td:
        stream_dir = Path(td) / "streaming_bundle"
        export_kiri_bundle(
            {
                "encoder_chunk": {
                    "model": chunk_enc,
                    "example_inputs": (
                        torch.zeros(1, chunk_len, in_dim),
                        torch.zeros(1, enc_dim, cache_len),
                    ),
                    "input_names": ["chunk", "cache_in"],
                    "output_names": ["enc_proj", "cache_out"],
                    "preferred_backend": "webgpu",
                },
                "prednet_step": {
                    "model": prednet,
                    "example_inputs": (
                        torch.tensor([[blank_id]], dtype=torch.long),
                        torch.zeros(1, 1, pred_dim),
                        torch.zeros(1, 1, pred_dim),
                    ),
                    "input_names": ["token", "h_in", "c_in"],
                    "output_names": ["pred_proj", "h_out", "c_out"],
                    "preferred_backend": "cpu",
                },
                "joint_step": {
                    "model": joint,
                    "example_inputs": (torch.zeros(1, 1, enc_dim), torch.zeros(1, 1, pred_dim)),
                    "input_names": ["enc_proj", "pred_proj"],
                    "output_names": ["logits"],
                    "preferred_backend": "cpu",
                },
            },
            stream_dir,
            name="streaming_cached_tdt",
            default_function="encoder_chunk",
            pipeline={
                "type": "streaming_cached",
                "chunk_function": "encoder_chunk",
                "chunk_output": "enc_proj",
                "state_pairs": [["cache_in", "cache_out"]],
                "decoder": {
                    "type": "tdt_greedy",
                    "prednet_function": "prednet_step",
                    "joint_function": "joint_step",
                    "blank_id": blank_id,
                    "durations": durations,
                    "max_symbols": max_symbols,
                    "pred_state_pairs": [["h_in", "h_out"], ["c_in", "c_out"]],
                },
            },
        )

        chunk_inputs = [{"chunk": ch.numpy()} for ch in chunks]

        with Session.load(stream_dir) as bs:
            # 1. Run full streaming pipeline
            res1 = bs.run_pipeline(chunk_inputs)
            assert res1["tokens"] == ref_tokens, (
                f"Streaming TDT tokens mismatch: {res1['tokens']} != {ref_tokens}"
            )
            assert res1["timestamps"] == ref_ts, (
                f"Streaming TDT timestamps mismatch: {res1['timestamps']} != {ref_ts}"
            )
            for idx, ref_y in enumerate(ref_enc_list):
                got_y = res1["chunk_outputs"][idx]["enc_proj"]
                assert np.allclose(got_y, ref_y.numpy(), atol=1e-4)

            # 2. Manual step_chunk with reset_state() idempotence check
            bs.reset_state()
            manual_tokens: List[int] = []
            manual_ts: List[int] = []
            for idx, ci in enumerate(chunk_inputs):
                step_out = bs.step_chunk(ci)
                manual_tokens.extend(step_out["tokens"])
                manual_ts.extend(step_out["timestamps"])
                assert np.allclose(step_out["outputs"]["enc_proj"], ref_enc_list[idx].numpy(), atol=1e-4)
            assert manual_tokens == ref_tokens
            assert manual_ts == ref_ts

            # 3. Reset via step_chunk(reset=True) and re-verify first chunk matches chunk 0 cleanly
            first_again = bs.step_chunk(chunk_inputs[0], reset=True)
            assert np.allclose(first_again["outputs"]["enc_proj"], ref_enc_list[0].numpy(), atol=1e-4)


# ---------------------------------------------------------------------------
# 5. Dynamic RoPE `pos_offset` + Negative Slice (`start=-1`) + KVCacheUpdate
# ---------------------------------------------------------------------------

def test_dynamic_rope_pos_offset_and_negative_slice_kv_cache() -> None:
    torch.manual_seed(505)
    vocab = 32
    d_model = 32
    n_heads = 2
    head_dim = d_model // n_heads
    max_seq = 16

    class DynamicRopeCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.rope = RoPE(head_dim=head_dim, max_seq_len=max_seq, base=1000000.0)
            self.kv_k = KVCacheUpdate(max_len=max_seq, axis=2, slot="k0")
            self.kv_v = KVCacheUpdate(max_len=max_seq, axis=2, slot="v0")
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)

        def reset_state(self) -> None:
            self.kv_k.reset_state()
            self.kv_v.reset_state()

        def forward(self, input_ids: torch.Tensor, pos_offset: torch.Tensor) -> torch.Tensor:
            x = self.emb(input_ids)  # [1, S, D]
            b, t, _ = x.shape
            q = self.q_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2)
            k = self.k_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2)
            v = self.v_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2)
            q = self.rope(q, pos_offset=pos_offset)
            k = self.rope(k, pos_offset=pos_offset)
            k_all = self.kv_k(k)
            v_all = self.kv_v(v)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(t > 1))
            out = self.o_proj(attn.transpose(1, 2).reshape(b, t, d_model))
            h = F.silu(out + x)
            last_h = h[:, -1:, :]  # negative start slice -> [1, 1, D]
            return self.lm_head(last_h)

    model = DynamicRopeCausalLM().eval()
    prompt_ids = torch.tensor([[3, 11, 7, 25]], dtype=torch.int64)
    decode_ids = [
        torch.tensor([[4]], dtype=torch.int64),
        torch.tensor([[19]], dtype=torch.int64),
        torch.tensor([[8]], dtype=torch.int64),
        torch.tensor([[12]], dtype=torch.int64),
    ]

    # PyTorch reference: prefill (S=4, pos_offset=0) + 4 decode steps (S=1, pos_offset=4..7)
    model.reset_state()
    ref_logits: List[np.ndarray] = []
    with torch.no_grad():
        ref_logits.append(model(prompt_ids, torch.tensor([0], dtype=torch.int64)).numpy())
        for step_idx, tok in enumerate(decode_ids):
            pos = torch.tensor([4 + step_idx], dtype=torch.int64)
            ref_logits.append(model(tok, pos).numpy())

    model.reset_state()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "dyn_rope_lm"
        export_kiri_bundle(
            {
                "decode_step": {
                    "model": model,
                    "example_inputs": (prompt_ids, torch.tensor([0], dtype=torch.int64)),
                    "input_names": ["input_ids", "pos_offset"],
                    "output_names": ["logits"],
                    "dynamic_axes": {"input_ids": {1: "S"}},
                    "max_dims": {"S": max_seq},
                }
            },
            out_dir,
            name="dyn_rope_lm",
            default_function="decode_step",
            pipeline={
                "type": "autoregressive",
                "step_function": "decode_step",
                "token_input": "input_ids",
                "pos_input": "pos_offset",
                "logits_output": "logits",
            },
        )

        gdoc = json.loads((out_dir / "kiri_graph.json").read_text(encoding="utf-8"))
        fn_ops = gdoc["functions"]["decode_step"]["ops"]
        rope_ops = [op for op in fn_ops if op["op"] == "rope"]
        assert len(rope_ops) == 2
        for rop in rope_ops:
            assert len(rop["inputs"]) == 2, f"Expected 2 inputs [x, pos_offset] on rope, got {rop['inputs']}"

        slice_ops = [op for op in fn_ops if op["op"] == "slice"]
        assert len(slice_ops) == 1
        assert slice_ops[0]["attrs"]["start"] == -1
        assert "end" not in slice_ops[0]["attrs"]
        slice_out_tid = slice_ops[0]["outputs"][0]
        slice_out_td = next(t for t in gdoc["functions"]["decode_step"]["tensors"] if t["id"] == slice_out_tid)
        assert slice_out_td["shape"] == [1, 1, d_model]

        with Session.load(out_dir) as bs:
            # Prefill S=4 at pos_offset=0
            got_pf = bs.call(
                "decode_step",
                {
                    "input_ids": prompt_ids.numpy(),
                    "pos_offset": np.array([0], dtype=np.int64),
                },
            )["logits"]
            assert got_pf.shape == (1, 1, vocab)
            assert np.allclose(got_pf, ref_logits[0], atol=1e-4), (
                f"Prefill max diff={np.max(np.abs(got_pf - ref_logits[0]))}"
            )

            bs.run_pipeline({"input_ids": prompt_ids[:, :-1].numpy()}, max_tokens=0)
            split = bs.run_pipeline({"input_ids": prompt_ids[:, -1:].numpy()}, reset=False, max_tokens=0)
            np.testing.assert_allclose(split["logits"], got_pf, atol=1e-4)

            # 4 decode steps S=1 at pos_offset=4, 5, 6, 7
            for step_idx, tok in enumerate(decode_ids):
                got_step = bs.call(
                    "decode_step",
                    {
                        "input_ids": tok.numpy(),
                        "pos_offset": np.array([4 + step_idx], dtype=np.int64),
                    },
                )["logits"]
                assert got_step.shape == (1, 1, vocab)
                max_diff = float(np.max(np.abs(got_step - ref_logits[1 + step_idx])))
                assert max_diff < 1e-4, f"Decode step {step_idx} max diff={max_diff}"

            assert bs.arena_stats()["total_run_alloc_count"] == 0


# ---------------------------------------------------------------------------
# 6. Tied 4-bit QuantizedEmbedding(bits=4) + QuantizedLinear(bits=4) Dedup
# ---------------------------------------------------------------------------

def test_tied_w4_embedding_and_lm_head_dedup() -> None:
    torch.manual_seed(606)
    vocab = 64
    dim = 32
    group_size = 16

    base_emb = nn.Embedding(vocab, dim)
    q_emb = QuantizedEmbedding.from_embedding(base_emb, bits=4, group_size=group_size)
    lm_head = QuantizedLinear(
        dim,
        vocab,
        QuantSpec(bits=4, group_size=group_size, symmetric=True),
        qweight_packed=q_emb.qweight_packed,
        scales=q_emb.scales,
        bias=None,
    )
    assert q_emb.qweight_packed.data_ptr() == lm_head.qweight_packed.data_ptr()
    assert q_emb.scales.data_ptr() == lm_head.scales.data_ptr()

    class TiedW4Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = q_emb
            self.proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = lm_head

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(input_ids)
            h = F.silu(self.proj(h))
            return self.lm_head(h)

    model = TiedW4Model().eval()
    ids = torch.tensor([[1, 17, 42, 63]], dtype=torch.int64)
    with torch.no_grad():
        ref_out = model(ids).numpy()

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "tied_w4"
        export_kiri_bundle(
            {
                "main": {
                    "model": model,
                    "example_inputs": ids,
                    "input_names": ["input_ids"],
                    "output_names": ["logits"],
                    "dynamic_axes": {"input_ids": {1: "S"}},
                    "max_dims": {"S": 8},
                }
            },
            out_dir,
            name="tied_w4",
            default_function="main",
        )

        # Verify safetensors header stores tied U8 weight & scales ONLY ONCE
        st_bytes = (out_dir / "model.safetensors").read_bytes()
        hdr_len = int.from_bytes(st_bytes[:8], "little")
        hdr = json.loads(st_bytes[8 : 8 + hdr_len].decode("utf-8"))
        u8_keys = [k for k, v in hdr.items() if k != "__metadata__" and v["dtype"] == "U8"]
        scale_keys = [k for k, v in hdr.items() if k != "__metadata__" and "scales" in k]
        assert len(u8_keys) == 1, f"Expected 1 deduplicated U8 weight tensor, got {u8_keys}"
        assert len(scale_keys) == 1, f"Expected 1 deduplicated scales tensor, got {scale_keys}"

        gdoc = json.loads((out_dir / "kiri_graph.json").read_text(encoding="utf-8"))
        ops = gdoc["functions"]["main"]["ops"]
        emb_op = next(op for op in ops if op["op"] == "embedding")
        head_op = next(op for op in ops if op["op"] == "w4_linear")
        assert emb_op["attrs"]["bits"] == 4
        assert emb_op["attrs"]["group_size"] == group_size
        assert emb_op["weights"]["weight"] == head_op["weights"]["qweight"]
        assert emb_op["weights"]["scales"] == head_op["weights"]["scales"]

        # Verify physical weight footprint deduplication (proj F32 + 1x U8 + 1x F16 scales)
        expected_w_bytes = dim * dim * 4 + vocab * (dim // 2) + vocab * (dim // group_size) * 2
        actual_w_bytes = sum(
            v["data_offsets"][1] - v["data_offsets"][0]
            for k, v in hdr.items()
            if k != "__metadata__"
        )
        assert actual_w_bytes == expected_w_bytes, (
            f"Weight bytes not deduplicated: got {actual_w_bytes}, expected {expected_w_bytes}"
        )

        with Session.load(out_dir) as bs:
            got = bs.call("main", {"input_ids": ids.numpy()})["logits"]
            max_diff = float(np.max(np.abs(got - ref_out)))
            assert max_diff < 1e-4, f"Tied W4 embedding+lm_head max diff={max_diff}"

            # Also test dynamic shorter sequence S=1
            ids_1 = torch.tensor([[42]], dtype=torch.int64)
            with torch.no_grad():
                ref_1 = model(ids_1).numpy()
            got_1 = bs.call("main", {"input_ids": ids_1.numpy()})["logits"]
            assert float(np.max(np.abs(got_1 - ref_1))) < 1e-4


# ---------------------------------------------------------------------------
# 7. Session.run_pipeline: Streaming `on_token` + `stop_ids` + `pos_input`
# ---------------------------------------------------------------------------

def test_autoregressive_streaming_callback_stop_ids_pos_input() -> None:
    torch.manual_seed(707)
    vocab = 24
    d_model = 16
    n_heads = 2
    head_dim = d_model // n_heads
    max_seq = 16

    class StreamableRoPELM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            base_emb = nn.Embedding(vocab, d_model)
            self.emb = QuantizedEmbedding.from_embedding(base_emb, bits=4, group_size=8)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.rope = RoPE(head_dim=head_dim, max_seq_len=max_seq, base=10000.0)
            self.kv_k = KVCacheUpdate(max_len=max_seq, axis=2, slot="k0")
            self.kv_v = KVCacheUpdate(max_len=max_seq, axis=2, slot="v0")
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.lm_head = QuantizedLinear(
                d_model,
                vocab,
                QuantSpec(bits=4, group_size=8, symmetric=True),
                qweight_packed=self.emb.qweight_packed,
                scales=self.emb.scales,
                bias=None,
            )

        def reset_state(self) -> None:
            self.kv_k.reset_state()
            self.kv_v.reset_state()

        def forward(self, input_ids: torch.Tensor, pos_offset: torch.Tensor) -> torch.Tensor:
            x = self.emb(input_ids)
            b, t, _ = x.shape
            q = self.rope(self.q_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2), pos_offset=pos_offset)
            k = self.rope(self.k_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2), pos_offset=pos_offset)
            v = self.v_proj(x).reshape(b, t, n_heads, head_dim).transpose(1, 2)
            k_all = self.kv_k(k)
            v_all = self.kv_v(v)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(t > 1))
            h = F.silu(self.o_proj(attn.transpose(1, 2).reshape(b, t, d_model)) + x)
            return self.lm_head(h[:, -1:, :])

    model = StreamableRoPELM().eval()
    prompt = [2, 9, 14, 5]
    max_new = 6

    # Compute exact PyTorch greedy reference
    model.reset_state()
    ref_tokens: List[int] = []
    with torch.no_grad():
        logits = model(torch.tensor([prompt], dtype=torch.int64), torch.tensor([0], dtype=torch.int64))
        next_tok = int(torch.argmax(logits[0, -1]).item())
        for step in range(max_new):
            ref_tokens.append(next_tok)
            if len(ref_tokens) >= max_new:
                break
            logits = model(
                torch.tensor([[next_tok]], dtype=torch.int64),
                torch.tensor([len(prompt) + step], dtype=torch.int64),
            )
            next_tok = int(torch.argmax(logits[0, -1]).item())

    model.reset_state()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "stream_lm"
        export_kiri_bundle(
            {
                "decode_step": {
                    "model": model,
                    "example_inputs": (
                        torch.tensor([prompt], dtype=torch.int64),
                        torch.tensor([0], dtype=torch.int64),
                    ),
                    "input_names": ["input_ids", "pos_offset"],
                    "output_names": ["logits"],
                    "dynamic_axes": {"input_ids": {1: "S"}},
                    "max_dims": {"S": max_seq},
                }
            },
            out_dir,
            name="stream_lm",
            default_function="decode_step",
            pipeline={
                "type": "autoregressive",
                "step_function": "decode_step",
                "token_input": "input_ids",
                "pos_input": "pos_offset",
                "logits_output": "logits",
                "max_tokens": max_new,
            },
        )

        with Session.load(out_dir) as bs:
            # 1. Full greedy streaming run with on_token callback
            streamed: List[Tuple[int, Dict[str, object]]] = []

            def _cb(tok_id: int, info: Dict[str, object]) -> None:
                streamed.append((tok_id, dict(info)))

            res = bs.run_pipeline(
                {"input_ids": np.array([prompt], dtype=np.int64)},
                max_tokens=max_new,
                on_token=_cb,
            )
            assert res["tokens"] == ref_tokens, f"Greedy mismatch: {res['tokens']} != {ref_tokens}"
            assert [t for t, _ in streamed] == ref_tokens
            assert len(streamed) == max_new
            assert streamed[0][1]["step"] == 0 and streamed[0][1]["is_prefill"] is True
            for i in range(1, max_new):
                assert streamed[i][1]["step"] == i
                assert streamed[i][1]["is_prefill"] is False
                assert float(streamed[i][1]["elapsed_ms"]) >= 0.0
                assert float(streamed[i][1]["tok_per_sec"]) >= 0.0

            # 2. Multi-stop-ID early stopping (stop at first occurrence of stop_target)
            stop_target = next((t for t in ref_tokens[1:] if t != ref_tokens[0]), ref_tokens[0])
            expected_stop_prefix = ref_tokens[: ref_tokens.index(stop_target)]
            streamed_stop: List[int] = []
            res_stop = bs.run_pipeline(
                {"input_ids": np.array([prompt], dtype=np.int64)},
                max_tokens=max_new,
                stop_ids=[999, stop_target],
                on_token=lambda tid, _info: streamed_stop.append(tid),
            )
            assert res_stop["tokens"] == expected_stop_prefix, (
                f"Expected stop prefix {expected_stop_prefix} (stop_target={stop_target}, ref={ref_tokens}), "
                f"got {res_stop['tokens']}"
            )
            assert streamed_stop == expected_stop_prefix

            # 3. Sampling path (temperature > 0, top_k, top_p, repetition_penalty)
            res_samp = bs.run_pipeline(
                {"input_ids": np.array([prompt], dtype=np.int64)},
                max_tokens=4,
                temperature=0.8,
                top_k=5,
                top_p=0.9,
                repetition_penalty=1.15,
                seed=42,
            )
            assert len(res_samp["tokens"]) == 4
            assert all(0 <= t < vocab for t in res_samp["tokens"])


def test_bundle_device_stats_and_generate() -> None:
    from safetensors.numpy import save_file

    V, D, gs = 8, 16, 16
    rng = np.random.default_rng(77)
    emb_q = rng.integers(0, 255, size=(V, D // 2), dtype=np.uint8)
    emb_s = np.full((V, 1), 0.1, dtype=np.float32)
    lm_q = rng.integers(0, 255, size=(V, D // 2), dtype=np.uint8)
    lm_s = np.full((V, 1), 0.1, dtype=np.float32)
    bundle = {
        "format": "kiri_graph_ir",
        "version": 2,
        "name": "bundle_gen_test",
        "default_function": "decode_step",
        "pipeline": {
            "type": "autoregressive",
            "step_function": "decode_step",
            "token_input": "input_ids",
            "pos_input": "pos_offset",
            "logits_output": "logits",
        },
        "functions": {
            "decode_step": {
                "name": "decode_step",
                "inputs": [0, 1],
                "outputs": [3],
                "tensors": [
                    {"id": 0, "name": "input_ids", "dtype": "i64", "shape": [1, 1]},
                    {"id": 1, "name": "pos_offset", "dtype": "i64", "shape": [1]},
                    {"id": 2, "name": "h", "dtype": "f32", "shape": [1, 1, D]},
                    {"id": 3, "name": "logits", "dtype": "f32", "shape": [1, 1, V]},
                ],
                "ops": [
                    {"op": "embedding", "inputs": [0], "outputs": [2], "weights": {"qweight": "e.q", "scales": "e.s"}, "attrs": {"vocab_size": V, "dim": D, "group_size": gs}},
                    {"op": "w4_linear", "inputs": [2], "outputs": [3], "weights": {"qweight": "l.q", "scales": "l.s"}, "attrs": {"group_size": gs, "symmetric": True}},
                ],
            }
        },
    }
    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "model.safetensors"
        save_file({"e.q": emb_q, "e.s": emb_s, "l.q": lm_q, "l.s": lm_s}, str(st_path))
        w_bytes = st_path.read_bytes()
        with Session.from_memory(bundle, w_bytes, copy_weights=True, device="cpu") as bs:
            assert bs.backend == "cpu"
            assert bs.backends == {"decode_step": "cpu"}
            assert isinstance(bs.device_name, str) and len(bs.device_name) > 0
            st = bs.stats()
            assert st["backend"] == "cpu" and st["total_run_alloc_count"] == 0
            toks_gen = bs.generate([1, 2], max_new_tokens=5, temperature=0.0)
            toks_pipe = bs.run_pipeline({"input_ids": np.array([[1, 2]], dtype=np.int64)}, max_tokens=5)["tokens"]
            assert toks_gen == toks_pipe, f"Bundle generate mismatch: {toks_gen} vs {toks_pipe}"


def test_bundle_strips_stale_subgraph_version() -> None:
    """Graph IR v2 bundles whose function subgraphs carry legacy `"version": 1` must load cleanly."""
    from safetensors.numpy import save_file

    w = np.eye(4, dtype=np.float32)
    bundle = {
        "format": "kiri_graph_ir",
        "version": 2,
        "name": "stale_subgraph_ver",
        "default_function": "main",
        "functions": {
            "main": {
                "format": "kiri_graph_ir",
                "version": 1,
                "name": "main",
                "inputs": [0],
                "outputs": [1],
                "tensors": [
                    {"id": 0, "name": "x", "dtype": "f32", "shape": [1, 4]},
                    {"id": 1, "name": "y", "dtype": "f32", "shape": [1, 4]},
                ],
                "ops": [
                    {"op": "linear", "inputs": [0], "outputs": [1], "weights": {"weight": "w"}, "attrs": {}},
                ],
            }
        },
    }
    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "model.safetensors"
        save_file({"w": w}, str(st_path))
        with Session.from_memory(bundle, st_path.read_bytes(), copy_weights=True, device="cpu") as sess:
            x = np.array([[1.0, -2.0, 3.5, 0.25]], dtype=np.float32)
            out = sess.call("main", {"x": x})["y"]
            np.testing.assert_allclose(out, x, atol=1e-5)


if __name__ == "__main__":
    tests = [
        test_weight_dedup_and_duck_typing,
        test_autoregressive_kv_cache_and_explicit_state,
        test_tdt_greedy_and_incremental_chunks_and_rnnt,
        test_streaming_cached_encoder_with_tdt_decoder_and_reset,
        test_dynamic_rope_pos_offset_and_negative_slice_kv_cache,
        test_tied_w4_embedding_and_lm_head_dedup,
        test_autoregressive_streaming_callback_stop_ids_pos_input,
        test_bundle_device_stats_and_generate,
        test_bundle_strips_stale_subgraph_version,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} BUNDLE TESTS PASSED")
