"""KIRI Graph IR Exporter (`kiri_runtime.ir.exporter`).

Traces a PyTorch `nn.Module` (sequential, branching, residual, Transformer, Conformer,
CNN, TTS, or vocoder) containing KIRI inference layers (`SeedVQLinear`, `QuantizedLinear`,
`LRQLinear`, `SharedBasisLinear`, `AffineBypassFFN`, `LICMCachedLinear`, `QuantizedEmbedding`,
`RoPE`, `SubBlockBypass`, `ResidualBypassBlock`, `RelShift`, `STFT`, `ISTFT`, `LengthRegulate`,
`KVCacheUpdate`) and standard PyTorch ops (`nn.Linear`, `nn.LayerNorm`, `RMSNorm`,
`nn.BatchNorm1d/2d`, `nn.GroupNorm`, `nn.Conv1d`, `nn.Conv2d`, `nn.ConvTranspose1d`,
`nn.AvgPool1d/2d`, `nn.MaxPool1d/2d`, `nn.Embedding`, `F.scaled_dot_product_attention`,
`torch.matmul`, `torch.bmm`, `nn.SiLU`, `nn.GELU`, `nn.ReLU`, `nn.Tanh`, `nn.Sigmoid`,
`nn.LogSoftmax`, `F.silu`, `F.gelu`, `F.relu`, `F.tanh`, `F.sigmoid`, `F.layer_norm`,
`F.batch_norm`, `F.group_norm`, `F.softmax`, `F.log_softmax`, `F.glu`, `torch.exp`,
`torch.log`, `torch.sqrt`, `torch.gather`, `torch.where`, `torch.argmax`, `sum`, `mean`,
`+`, `-`, `*`, `/`, `transpose`, `permute`, `reshape`, `view`, `unsqueeze`, `squeeze`,
`flatten`, `cat`, slice, `cast`), applies **Conv-BN Algebraic Folding** and **Shared-FWHT
Graph Fusion**, plans exact static arena offsets (with optional dynamic symbolic dims and
FP16 intermediate activation arena), and writes:
  - `out_dir/kiri_graph.json` (v1 schema matching `core/kiri_graph_ir.hpp`)
  - `out_dir/model.safetensors`
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from kiri_runtime.ir.arena import eval_sym_dim, plan_static_arena, tensor_nbytes
from kiri_runtime.layers.compiled import (
    AffineBypassFFN,
    LICMCachedLinear,
    SharedBasisLinear,
)
from kiri_runtime.layers.lrq import LRQConv1d, LRQLinear
from kiri_runtime.layers.ops import ISTFT, STFT, KVCacheUpdate, LengthRegulate, RelShift
from kiri_runtime.layers.quant import QuantizedConv1d, QuantizedEmbedding, QuantizedLinear
from kiri_runtime.layers.rope import RoPE
from kiri_runtime.layers.seed_vq import SeedVQConv1d, SeedVQLinear, _get_fwht_signs_i8
from kiri_runtime.layers.structural import FactorizedLinear, ResidualBypassBlock, SubBlockBypass

# ---------------------------------------------------------------------------
# Duck-Typed Custom Layer Predicates (supports external packages seamlessly)
# ---------------------------------------------------------------------------

def _is_seed_vq_linear(mod: nn.Module) -> bool:
    if isinstance(mod, SeedVQLinear):
        return True
    return (
        mod.__class__.__name__ in ("SeedVQLinear", "E8VQLinear")
        and hasattr(mod, "codes")
        and hasattr(mod, "spec")
        and not hasattr(mod, "kernel_size")
    )


def _is_seed_vq_conv1d(mod: nn.Module) -> bool:
    if isinstance(mod, SeedVQConv1d):
        return True
    return (
        mod.__class__.__name__ == "SeedVQConv1d"
        and hasattr(mod, "codes")
        and hasattr(mod, "spec")
    )


def _is_quantized_linear(mod: nn.Module) -> bool:
    if isinstance(mod, QuantizedLinear):
        return True
    return (
        mod.__class__.__name__ == "QuantizedLinear"
        and hasattr(mod, "spec")
        and hasattr(mod, "in_features")
        and not hasattr(mod, "kernel_size")
    )


def _is_quantized_conv1d(mod: nn.Module) -> bool:
    if isinstance(mod, QuantizedConv1d):
        return True
    return (
        mod.__class__.__name__ == "QuantizedConv1d"
        and hasattr(mod, "spec")
        and hasattr(mod, "in_channels")
    )


def _is_quantized_embedding(mod: nn.Module) -> bool:
    if isinstance(mod, QuantizedEmbedding):
        return True
    return (
        mod.__class__.__name__ == "QuantizedEmbedding"
        and (hasattr(mod, "qweight") or hasattr(mod, "qweight_packed"))
        and hasattr(mod, "scales")
    )


def _is_lrq_linear(mod: nn.Module) -> bool:
    if isinstance(mod, LRQLinear):
        return True
    return (
        mod.__class__.__name__ == "LRQLinear"
        and hasattr(mod, "base")
        and hasattr(mod, "lrq_v")
        and hasattr(mod, "lrq_u")
        and not hasattr(mod, "kernel_size")
    )


def _is_lrq_conv1d(mod: nn.Module) -> bool:
    if isinstance(mod, LRQConv1d):
        return True
    return (
        mod.__class__.__name__ == "LRQConv1d"
        and hasattr(mod, "base")
        and hasattr(mod, "lrq_v")
        and hasattr(mod, "lrq_u")
    )


def _is_shared_basis_linear(mod: nn.Module) -> bool:
    if isinstance(mod, SharedBasisLinear):
        return True
    return (
        mod.__class__.__name__ == "SharedBasisLinear"
        and hasattr(mod, "basis_table")
        and hasattr(mod, "core")
    )


def _is_affine_bypass_ffn(mod: nn.Module) -> bool:
    if isinstance(mod, AffineBypassFFN):
        return True
    return (
        mod.__class__.__name__ == "AffineBypassFFN"
        and hasattr(mod, "bypass_a")
        and hasattr(mod, "bypass_b")
    )


def _is_licm_cached_linear(mod: nn.Module) -> bool:
    if isinstance(mod, LICMCachedLinear):
        return True
    return mod.__class__.__name__ == "LICMCachedLinear" and hasattr(mod, "weight")


def _is_factorized_linear(mod: nn.Module) -> bool:
    if isinstance(mod, FactorizedLinear):
        return True
    return (
        mod.__class__.__name__ == "FactorizedLinear"
        and hasattr(mod, "proj_a")
        and hasattr(mod, "proj_b")
    )


def _is_sub_block_bypass(mod: nn.Module) -> bool:
    if isinstance(mod, SubBlockBypass):
        return True
    return mod.__class__.__name__ == "SubBlockBypass" and hasattr(mod, "mode")


def _is_residual_bypass_block(mod: nn.Module) -> bool:
    if isinstance(mod, ResidualBypassBlock):
        return True
    return mod.__class__.__name__ == "ResidualBypassBlock" and hasattr(mod, "mode")


def _is_rope(mod: nn.Module) -> bool:
    if isinstance(mod, RoPE):
        return True
    return (
        mod.__class__.__name__ == "RoPE"
        and hasattr(mod, "head_dim")
        and hasattr(mod, "base")
    )


def _is_rel_shift(mod: nn.Module) -> bool:
    if isinstance(mod, RelShift):
        return True
    return mod.__class__.__name__ == "RelShift" and hasattr(mod, "out_len")


def _is_stft(mod: nn.Module) -> bool:
    if isinstance(mod, STFT):
        return True
    return (
        mod.__class__.__name__ == "STFT"
        and hasattr(mod, "n_fft")
        and hasattr(mod, "hop_length")
        and hasattr(mod, "mode")
    )


def _is_istft(mod: nn.Module) -> bool:
    if isinstance(mod, ISTFT):
        return True
    return (
        mod.__class__.__name__ == "ISTFT"
        and hasattr(mod, "n_fft")
        and hasattr(mod, "hop_length")
        and not hasattr(mod, "mode")
    )


def _is_length_regulate(mod: nn.Module) -> bool:
    if isinstance(mod, LengthRegulate):
        return True
    return mod.__class__.__name__ == "LengthRegulate" and hasattr(mod, "max_len")


def _is_kv_cache_update(mod: nn.Module) -> bool:
    if isinstance(mod, KVCacheUpdate):
        return True
    return (
        mod.__class__.__name__ == "KVCacheUpdate"
        and hasattr(mod, "max_len")
        and hasattr(mod, "axis")
        and hasattr(mod, "ring")
    )


def _is_pointwise_1x1_conv(mod: nn.Module) -> bool:
    ks = getattr(mod, "kernel_size", None)
    if isinstance(ks, tuple):
        ks = ks[0]
    st = getattr(mod, "stride", 1)
    pd = getattr(mod, "padding", 0)
    dl = getattr(mod, "dilation", 1)
    gr = int(getattr(mod, "groups", 1))
    return (
        ks == 1
        and gr == 1
        and st in (1, (1,))
        and pd in (0, (0,), "valid")
        and dl in (1, (1,))
    )

_TORCH_TO_IR_DTYPE: Dict[torch.dtype, str] = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.int8: "i8",
    torch.uint8: "u8",
    torch.int32: "i32",
    torch.int64: "i64",
}

SymDim = Union[int, str]


def _default_ir_dtype(dt: torch.dtype, activation_dtype: str = "f32") -> str:
    if dt.is_floating_point:
        return activation_dtype
    if dt in _TORCH_TO_IR_DTYPE:
        return _TORCH_TO_IR_DTYPE[dt]
    return "i64"


def _explicit_ir_dtype(dt: torch.dtype) -> str:
    return _TORCH_TO_IR_DTYPE.get(dt, "f32" if dt.is_floating_point else "i64")


def _unwrap(obj: Any) -> Any:
    if isinstance(obj, _TracedTensor):
        return obj._raw
    if isinstance(obj, tuple):
        return tuple(_unwrap(x) for x in obj)
    if isinstance(obj, list):
        return [_unwrap(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _unwrap(v) for k, v in obj.items()}
    return obj


def _to_export_weight(t: torch.Tensor, *, force_f32: bool = False) -> torch.Tensor:
    tc = t.detach().cpu().contiguous()
    if force_f32 and tc.is_floating_point() and tc.dtype != torch.float32:
        tc = tc.float()
    return tc


def _pair(v: Union[int, Tuple[int, int], List[int]]) -> Tuple[int, int]:
    if isinstance(v, (tuple, list)):
        if len(v) == 1:
            return int(v[0]), int(v[0])
        return int(v[0]), int(v[1])
    iv = int(v)
    return iv, iv


def _conv_out_expr(in_expr: SymDim, k: int, s: int, p: int, d: int) -> SymDim:
    if isinstance(in_expr, int):
        return (in_expr + 2 * p - d * (k - 1) - 1) // s + 1
    delta = 2 * p - d * (k - 1) - 1
    if s == 1:
        shift = delta + 1
        if shift == 0:
            return in_expr
        if shift > 0:
            return f"({in_expr}+{shift})"
        return f"({in_expr}-{abs(shift)})"
    if delta == 0:
        return f"(({in_expr})//{s}+1)"
    if delta > 0:
        return f"(({in_expr}+{delta})//{s}+1)"
    return f"(({in_expr}-{abs(delta)})//{s}+1)"


def _pool_out_expr(in_expr: SymDim, k: int, s: int, p: int, d: int, ceil_mode: bool = False) -> SymDim:
    if not ceil_mode:
        return _conv_out_expr(in_expr, k, s, p, d)
    if isinstance(in_expr, int):
        out = math.ceil((in_expr + 2 * p - d * (k - 1) - 1) / s) + 1
        if (out - 1) * s >= in_expr + p:
            out -= 1
        return out
    delta = 2 * p - d * (k - 1) - 1 + (s - 1)
    if delta == 0:
        return f"(({in_expr})//{s}+1)"
    if delta > 0:
        return f"(({in_expr}+{delta})//{s}+1)"
    return f"(({in_expr}-{abs(delta)})//{s}+1)"


def _conv_transpose_out_expr(in_expr: SymDim, k: int, s: int, p: int, opd: int, d: int) -> SymDim:
    if isinstance(in_expr, int):
        return (in_expr - 1) * s - 2 * p + d * (k - 1) + opd + 1
    const = -s - 2 * p + d * (k - 1) + opd + 1
    scaled = str(in_expr) if s == 1 else f"({in_expr}*{s})"
    if const == 0:
        return scaled
    if const > 0:
        return f"({scaled}+{const})"
    return f"({scaled}-{abs(const)})"


def _stft_frames_expr(in_len: SymDim, n_fft: int, hop: int, center: bool) -> SymDim:
    if isinstance(in_len, int):
        return (in_len // hop + 1) if center else ((in_len - n_fft) // hop + 1)
    if center:
        return f"(({in_len})//{hop}+1)"
    return f"(({in_len}-{n_fft})//{hop}+1)"


def _istft_len_expr(
    n_frames: SymDim, n_fft: int, hop: int, center: bool, length: Optional[int]
) -> SymDim:
    if length is not None:
        return int(length)
    if isinstance(n_frames, int):
        return hop * (n_frames - 1) if center else (n_fft + hop * (n_frames - 1))
    if center:
        return f"(({n_frames}-1)*{hop})"
    return f"({n_fft}+({n_frames}-1)*{hop})"


def _broadcast_sym(a: Sequence[SymDim], b: Sequence[SymDim]) -> List[SymDim]:
    na, nb = len(a), len(b)
    nd = max(na, nb)
    out: List[SymDim] = []
    for i in range(nd):
        da = a[i - (nd - na)] if i >= (nd - na) else 1
        db = b[i - (nd - nb)] if i >= (nd - nb) else 1
        if da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        elif da == db:
            out.append(da)
        elif isinstance(da, str):
            out.append(da)
        else:
            out.append(db)
    return out


class _GraphBuilder:
    """Records IR tensors, symbolic shapes, ops, and deduplicated safetensors weights."""

    def __init__(
        self,
        name: str = "model",
        *,
        activation_dtype: str = "f32",
        max_dims: Optional[Dict[str, int]] = None,
        weight_prefix: str = "",
        shared_weights: Optional[Dict[str, torch.Tensor]] = None,
        shared_weight_dedup: Optional[Dict[Tuple[int, str, Tuple[int, ...]], str]] = None,
        shared_fwht_sign_keys: Optional[Dict[Tuple[int, int], str]] = None,
        shared_dedup_refs: Optional[List[torch.Tensor]] = None,
    ) -> None:
        if activation_dtype not in ("f32", "f16"):
            raise ValueError(f"Unsupported activation_dtype={activation_dtype!r}; expected 'f32' or 'f16'")
        self.name = str(name)
        self.activation_dtype = str(activation_dtype)
        self.max_dims: Dict[str, int] = {str(k): int(v) for k, v in (max_dims or {}).items()}
        self._weight_prefix: str = str(weight_prefix)
        self._is_shared_weights: bool = shared_weights is not None
        self.tensors: List[Dict[str, Any]] = []
        # Per-tensor symbolic arithmetic expressions (used to evaluate exact max_shape)
        self._sym_exprs: List[List[SymDim]] = []
        # Canonical derived symbol names for JSON `sym_shape` (distinct from bound input symbols)
        self._expr_to_label: Dict[str, str] = {k: k for k in self.max_dims}
        self._derived_counter: int = 0
        self.ops: List[Dict[str, Any]] = []
        self.inputs: List[int] = []
        self.outputs: List[int] = []
        self.weights: Dict[str, torch.Tensor] = shared_weights if shared_weights is not None else {}
        self._weight_dedup: Dict[Tuple[int, str, Tuple[int, ...]], str] = (
            shared_weight_dedup if shared_weight_dedup is not None else {}
        )
        self._fwht_sign_keys: Dict[Tuple[int, int], str] = (
            shared_fwht_sign_keys if shared_fwht_sign_keys is not None else {}
        )
        self._dedup_refs: List[torch.Tensor] = (
            shared_dedup_refs if shared_dedup_refs is not None else []
        )
        self._pause_depth: int = 0

    @property
    def paused(self) -> bool:
        return self._pause_depth > 0

    def _label_for_expr(self, expr: SymDim) -> SymDim:
        if isinstance(expr, int):
            return int(expr)
        s = str(expr)
        if s in self._expr_to_label:
            return self._expr_to_label[s]
        self._derived_counter += 1
        lbl = f"_dyn_{self._derived_counter}"
        self._expr_to_label[s] = lbl
        return lbl

    def _eval_max_shape(self, concrete_shape: Sequence[int], sym_exprs: Optional[Sequence[SymDim]]) -> List[int]:
        if sym_exprs is None or not self.max_dims:
            return [int(d) for d in concrete_shape]
        out: List[int] = []
        for idx, e in enumerate(sym_exprs):
            if isinstance(e, int):
                out.append(int(e))
            else:
                v = eval_sym_dim(e, self.max_dims)
                if idx < len(concrete_shape):
                    v = max(v, int(concrete_shape[idx]))
                out.append(int(v))
        return out

    def get_sym_exprs(self, tid: int) -> List[SymDim]:
        return list(self._sym_exprs[tid])

    def alloc_tensor(
        self,
        t: torch.Tensor,
        name: Optional[str] = None,
        *,
        dtype_override: Optional[str] = None,
        sym_exprs: Optional[Sequence[SymDim]] = None,
        shape_override: Optional[Sequence[int]] = None,
    ) -> int:
        tid = len(self.tensors)
        dt = dtype_override if dtype_override is not None else _default_ir_dtype(t.dtype, self.activation_dtype)
        concrete = [int(d) for d in (shape_override if shape_override is not None else t.shape)]
        exprs: List[SymDim] = list(sym_exprs) if sym_exprs is not None else list(concrete)
        max_shape = self._eval_max_shape(concrete, exprs)
        if shape_override is not None:
            max_shape = [max(int(a), int(b)) for a, b in zip(max_shape, concrete)]
        td: Dict[str, Any] = {
            "id": tid,
            "name": name or f"t{tid}",
            "dtype": dt,
            "shape": max_shape,
            "arena_offset": -1,
            "bytes": tensor_nbytes(dt, max_shape),
        }
        if any(isinstance(e, str) for e in exprs):
            td["sym_shape"] = [self._label_for_expr(e) for e in exprs]
        self.tensors.append(td)
        self._sym_exprs.append(exprs)
        return tid

    def wrap(self, t: torch.Tensor, tid: int) -> "_TracedTensor":
        return _TracedTensor(t.detach(), tid, self)

    def _prefixed_key(self, key: str) -> str:
        if self._weight_prefix and not key.startswith(self._weight_prefix):
            return f"{self._weight_prefix}{key}"
        return key

    def add_unique_weight(self, key: str, tensor: torch.Tensor, *, force_f32: bool = False) -> str:
        t_exp = _to_export_weight(tensor, force_f32=force_f32)
        base_key = self._prefixed_key(key)
        final_key = base_key
        suffix = 1
        while final_key in self.weights:
            final_key = f"{base_key}_{suffix}"
            suffix += 1
        self.weights[final_key] = t_exp
        return final_key

    def add_weight(self, key: str, tensor: torch.Tensor, *, force_f32: bool = False) -> str:
        t_exp = _to_export_weight(tensor, force_f32=force_f32)
        dedup_k = (int(tensor.data_ptr()), str(t_exp.dtype), tuple(int(s) for s in t_exp.shape))
        if dedup_k in self._weight_dedup:
            return self._weight_dedup[dedup_k]
        # Pin source tensor reference so its data_ptr cannot be recycled during export
        self._dedup_refs.append(tensor)
        base_key = self._prefixed_key(key)
        final_key = base_key
        suffix = 1
        while final_key in self.weights:
            final_key = f"{base_key}_{suffix}"
            suffix += 1
        self.weights[final_key] = t_exp
        self._weight_dedup[dedup_k] = final_key
        return final_key

    def add_fwht_signs(self, in_features: int, seed: int) -> str:
        sk = (int(in_features), int(seed))
        if sk in self._fwht_sign_keys:
            return self._fwht_sign_keys[sk]
        signs = _get_fwht_signs_i8(int(in_features), int(seed), torch.device("cpu")).detach().cpu().contiguous()
        key = f"fwht_signs.n{in_features}_s{seed}"
        self.weights[key] = signs
        self._fwht_sign_keys[sk] = key
        return key

    def emit_op(
        self,
        op: str,
        inputs: Sequence[int],
        out_tensor: torch.Tensor,
        *,
        weights: Optional[Dict[str, str]] = None,
        attrs: Optional[Dict[str, Any]] = None,
        out_name: Optional[str] = None,
        dtype_override: Optional[str] = None,
        sym_exprs: Optional[Sequence[SymDim]] = None,
        shape_override: Optional[Sequence[int]] = None,
    ) -> "_TracedTensor":
        out_tid = self.alloc_tensor(
            out_tensor,
            name=out_name,
            dtype_override=dtype_override,
            sym_exprs=sym_exprs,
            shape_override=shape_override,
        )
        entry: Dict[str, Any] = {
            "op": str(op),
            "inputs": [int(i) for i in inputs],
            "outputs": [out_tid],
        }
        if weights:
            entry["weights"] = dict(weights)
        if attrs:
            entry["attrs"] = dict(attrs)
        self.ops.append(entry)
        return self.wrap(out_tensor, out_tid)

    def _infer_reshape_sym_and_attr(
        self,
        in_tid: int,
        in_concrete: Tuple[int, ...],
        out_concrete: Tuple[int, ...],
    ) -> Tuple[List[SymDim], Optional[List[int]]]:
        in_exprs = self.get_sym_exprs(in_tid)
        dyn_indices = [i for i, e in enumerate(in_exprs) if isinstance(e, str)]
        if not dyn_indices:
            return [int(d) for d in out_concrete], None

        # Single dynamic dim case (covers Transformer/Conformer MHA, ConvSubsampling, flatten, unsqueeze, squeeze)
        if len(dyn_indices) == 1:
            di = dyn_indices[0]
            sym_e = in_exprs[di]
            c_dyn = int(in_concrete[di])
            in_static_prod = 1
            for i, d in enumerate(in_concrete):
                if i != di:
                    in_static_prod *= int(d)

            # First try exact positional / unique dimension matching
            # Case A: Same leading static dims and trailing dims split/merged
            out_exprs: List[SymDim] = [int(d) for d in out_concrete]
            out_attr: List[int] = [int(d) for d in out_concrete]

            # Find which output axis carries the dynamic dim.
            # Prefer an axis whose concrete value equals c_dyn AND whose complementary static product equals in_static_prod.
            matched_ax: Optional[int] = None
            candidates: List[int] = []
            for j, od in enumerate(out_concrete):
                if int(od) == c_dyn:
                    rem_prod = 1
                    for k, other in enumerate(out_concrete):
                        if k != j:
                            rem_prod *= int(other)
                    if rem_prod == in_static_prod:
                        candidates.append(j)
            if len(candidates) == 1:
                matched_ax = candidates[0]
            elif len(candidates) > 1:
                # Prefer matching axis index if present, else first non-1 candidate
                if di in candidates:
                    matched_ax = di
                else:
                    matched_ax = candidates[0]

            if matched_ax is not None:
                out_exprs[matched_ax] = sym_e
                out_attr[matched_ax] = -1
                return out_exprs, out_attr

            # Fallback: find single output axis whose value is a multiple or divisor of c_dyn
            for j, od in enumerate(out_concrete):
                od_i = int(od)
                if od_i <= 0 or c_dyn <= 0:
                    continue
                rem_prod = 1
                for k, other in enumerate(out_concrete):
                    if k != j:
                        rem_prod *= int(other)
                if od_i % c_dyn == 0:
                    mult = od_i // c_dyn
                    if rem_prod * mult == in_static_prod:
                        out_exprs[j] = f"({sym_e}*{mult})" if mult != 1 else sym_e
                        out_attr[j] = -1
                        return out_exprs, out_attr
                if c_dyn % od_i == 0:
                    div = c_dyn // od_i
                    if rem_prod == in_static_prod * div:
                        out_exprs[j] = f"({sym_e}//{div})" if div != 1 else sym_e
                        out_attr[j] = -1
                        return out_exprs, out_attr

        return [int(d) for d in out_concrete], None

    def _emit_linear_like(
        self,
        mod: nn.Module,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        if _is_seed_vq_linear(mod):
            return self._emit_seed_vq_linear(mod, x_traced, prefix, out_raw)
        if _is_quantized_linear(mod):
            return self._emit_quantized_linear(mod, x_traced, prefix, out_raw)
        if _is_lrq_linear(mod):
            return self._emit_lrq_linear(mod, x_traced, prefix, out_raw)
        if _is_shared_basis_linear(mod):
            return self._emit_shared_basis_linear(mod, x_traced, prefix, out_raw)
        if _is_licm_cached_linear(mod):
            return self._emit_licm_linear(mod, x_traced, prefix, out_raw)
        if _is_factorized_linear(mod):
            return self._emit_factorized_linear(mod, x_traced, prefix, out_raw)
        if isinstance(mod, nn.Linear):
            out_sym = self.get_sym_exprs(x_traced.kiri_tid)[:-1] + [int(out_raw.shape[-1])]
            w_map = {"weight": self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)}
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            return self.emit_op(
                "linear", [x_traced.kiri_tid], out_raw, weights=w_map, out_name=f"{prefix}.out", sym_exprs=out_sym
            )
        raise TypeError(f"Unsupported linear-like module in Graph IR export: {type(mod).__name__}")

    def _emit_factorized_linear(
        self,
        mod: Any,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        with torch.no_grad():
            h_raw = mod.proj_a(x_traced._raw)
        h_t = self._emit_linear_like(mod.proj_a, x_traced, f"{prefix}.proj_a", h_raw)
        return self._emit_linear_like(mod.proj_b, h_t, f"{prefix}.proj_b", out_raw)

    def _emit_conv1d_like(
        self,
        mod: nn.Module,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        if _is_seed_vq_conv1d(mod):
            return self._emit_seed_vq_conv1d(mod, x_traced, prefix, out_raw)
        if _is_quantized_conv1d(mod):
            return self._emit_quantized_conv1d(mod, x_traced, prefix, out_raw)
        if _is_lrq_conv1d(mod):
            return self._emit_lrq_conv1d(mod, x_traced, prefix, out_raw)
        if isinstance(mod, nn.Conv1d):
            in_sym = self.get_sym_exprs(x_traced.kiri_tid)
            w_map = {"weight": self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)}
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            st = int(mod.stride[0]) if isinstance(mod.stride, tuple) else int(mod.stride)
            pd = int(mod.padding[0]) if isinstance(mod.padding, tuple) else int(mod.padding)
            dl = int(mod.dilation[0]) if isinstance(mod.dilation, tuple) else int(mod.dilation)
            kw = int(mod.weight.shape[2])
            if len(in_sym) == 3:
                out_sym: List[SymDim] = [in_sym[0], int(mod.out_channels), _conv_out_expr(in_sym[2], kw, st, pd, dl)]
            else:
                out_sym = [int(mod.out_channels), _conv_out_expr(in_sym[1], kw, st, pd, dl)]
            return self.emit_op(
                "conv1d",
                [x_traced.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"stride": st, "padding": pd, "dilation": dl, "groups": int(mod.groups)},
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )
        raise TypeError(f"Unsupported conv1d-like module in Graph IR export: {type(mod).__name__}")

    def _emit_dense_conv1d_from_dequant(
        self,
        mod: Any,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        in_sym = self.get_sym_exprs(x_traced.kiri_tid)
        w_dense = mod.dequantize_weight(dtype=torch.float32)
        w_map = {"weight": self.add_weight(f"{prefix}.weight", w_dense, force_f32=True)}
        bias = getattr(mod, "bias", None)
        if bias is not None:
            w_map["bias"] = self.add_weight(f"{prefix}.bias", bias, force_f32=True)
        st = int(mod.stride[0]) if isinstance(mod.stride, tuple) else int(getattr(mod, "stride", 1))
        pd = int(mod.padding[0]) if isinstance(mod.padding, tuple) else int(getattr(mod, "padding", 0))
        dl = int(mod.dilation[0]) if isinstance(mod.dilation, tuple) else int(getattr(mod, "dilation", 1))
        gr = int(getattr(mod, "groups", 1))
        kw = int(w_dense.shape[2])
        out_c = int(w_dense.shape[0])
        if len(in_sym) == 3:
            out_sym: List[SymDim] = [in_sym[0], out_c, _conv_out_expr(in_sym[2], kw, st, pd, dl)]
        else:
            out_sym = [out_c, _conv_out_expr(in_sym[1], kw, st, pd, dl)]
        return self.emit_op(
            "conv1d",
            [x_traced.kiri_tid],
            out_raw,
            weights=w_map,
            attrs={"stride": st, "padding": pd, "dilation": dl, "groups": gr},
            out_name=f"{prefix}.out",
            sym_exprs=out_sym,
        )

    def _emit_seed_vq_conv1d(
        self,
        mod: Any,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        if _is_pointwise_1x1_conv(mod) and getattr(mod.spec, "is_e8", False) and x_traced._raw.ndim == 3:
            in_ch = int(mod.in_channels)
            use_fwht = bool(getattr(mod.spec, "use_fwht", False))
            eff_bs = int(mod.spec.fwht_block_size) if int(mod.spec.fwht_block_size) > 0 else in_ch
            fwht_ok = (not use_fwht) or (
                eff_bs in (16, 32, 64, 128, 256, 512, 1024) and in_ch % eff_bs == 0
            )
            if fwht_ok:
                in_sym = self.get_sym_exprs(x_traced.kiri_tid)
                x_t_raw = x_traced._raw.transpose(1, 2)
                x_t = self.emit_op(
                    "transpose",
                    [x_traced.kiri_tid],
                    x_t_raw,
                    attrs={"perm": [0, 2, 1]},
                    sym_exprs=[in_sym[0], in_sym[2], in_sym[1]],
                )
                scales = mod._effective_scales() if hasattr(mod, "_effective_scales") else mod.scales
                w_map: Dict[str, str] = {
                    "codes": self.add_weight(f"{prefix}.codes", mod.codes),
                    "scales": self.add_weight(f"{prefix}.scales", scales),
                }
                attrs: Dict[str, Any] = {
                    "k_level": int(mod.spec.e8_k),
                    "group_blocks": int(mod.group_blocks),
                    "pre_rotated": False,
                }
                if use_fwht:
                    w_map["fwht_signs"] = self.add_fwht_signs(in_ch, mod.spec.fwht_seed)
                    attrs["fwht_block_size"] = eff_bs
                if getattr(mod, "bias", None) is not None:
                    w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
                y_t_raw = out_raw.transpose(1, 2)
                y_t = self.emit_op(
                    "e8_linear",
                    [x_t.kiri_tid],
                    y_t_raw,
                    weights=w_map,
                    attrs=attrs,
                    out_name=f"{prefix}.proj",
                    sym_exprs=[in_sym[0], in_sym[2], int(mod.out_channels)],
                )
                return self.emit_op(
                    "transpose",
                    [y_t.kiri_tid],
                    out_raw,
                    attrs={"perm": [0, 2, 1]},
                    out_name=f"{prefix}.out",
                    sym_exprs=[in_sym[0], int(mod.out_channels), in_sym[2]],
                )
        return self._emit_dense_conv1d_from_dequant(mod, x_traced, prefix, out_raw)

    def _emit_quantized_conv1d(
        self,
        mod: Any,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        if (
            _is_pointwise_1x1_conv(mod)
            and not getattr(mod.spec, "use_fwht", False)
            and x_traced._raw.ndim == 3
            and (mod.spec.bits == 4 or (mod.spec.bits == 8 and mod.spec.symmetric))
        ):
            in_ch = int(mod.in_channels)
            in_sym = self.get_sym_exprs(x_traced.kiri_tid)
            x_t_raw = x_traced._raw.transpose(1, 2)
            x_t = self.emit_op(
                "transpose",
                [x_traced.kiri_tid],
                x_t_raw,
                attrs={"perm": [0, 2, 1]},
                sym_exprs=[in_sym[0], in_sym[2], in_sym[1]],
            )
            gs = int(mod.spec.group_size)
            eff_gs = in_ch if (gs <= 0 or gs >= in_ch) else gs
            y_t_raw = out_raw.transpose(1, 2)
            if mod.spec.bits == 4:
                w_map: Dict[str, str] = {
                    "qweight": self.add_weight(f"{prefix}.qweight_packed", mod.qweight_packed),
                    "scales": self.add_weight(f"{prefix}.scales", mod.scales),
                }
                if not mod.spec.symmetric and hasattr(mod, "zeros") and mod.zeros is not None:
                    w_map["zeros"] = self.add_weight(f"{prefix}.zeros", mod.zeros)
                if getattr(mod, "bias", None) is not None:
                    w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
                y_t = self.emit_op(
                    "w4_linear",
                    [x_t.kiri_tid],
                    y_t_raw,
                    weights=w_map,
                    attrs={"group_size": eff_gs, "symmetric": bool(mod.spec.symmetric)},
                    out_name=f"{prefix}.proj",
                    sym_exprs=[in_sym[0], in_sym[2], int(mod.out_channels)],
                )
            else:
                w_map = {
                    "qweight": self.add_weight(f"{prefix}.qweight", mod.qweight),
                    "scales": self.add_weight(f"{prefix}.scales", mod.scales),
                }
                if getattr(mod, "bias", None) is not None:
                    w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
                y_t = self.emit_op(
                    "w8_linear",
                    [x_t.kiri_tid],
                    y_t_raw,
                    weights=w_map,
                    attrs={"group_size": eff_gs},
                    out_name=f"{prefix}.proj",
                    sym_exprs=[in_sym[0], in_sym[2], int(mod.out_channels)],
                )
            return self.emit_op(
                "transpose",
                [y_t.kiri_tid],
                out_raw,
                attrs={"perm": [0, 2, 1]},
                out_name=f"{prefix}.out",
                sym_exprs=[in_sym[0], int(mod.out_channels), in_sym[2]],
            )
        return self._emit_dense_conv1d_from_dequant(mod, x_traced, prefix, out_raw)

    def _emit_lrq_conv1d(
        self,
        mod: Any,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        x_raw = x_traced._raw
        with torch.no_grad():
            base_raw = mod.base(x_raw)
            x_t_raw = x_raw.transpose(1, 2)
            h_raw = mod.lrq_v(x_t_raw)
            res_t_raw = mod.lrq_u(h_raw)
            res_raw = res_t_raw.transpose(1, 2)
        base_t = self._emit_conv1d_like(mod.base, x_traced, f"{prefix}.base", base_raw)
        in_sym = self.get_sym_exprs(x_traced.kiri_tid)
        x_trans = self.emit_op(
            "transpose",
            [x_traced.kiri_tid],
            x_t_raw,
            attrs={"perm": [0, 2, 1]},
            sym_exprs=[in_sym[0], in_sym[2], in_sym[1]],
        )
        h_t = self._emit_linear_like(mod.lrq_v, x_trans, f"{prefix}.lrq_v", h_raw)
        res_t = self._emit_linear_like(mod.lrq_u, h_t, f"{prefix}.lrq_u", res_t_raw)
        res_t_sym = self.get_sym_exprs(res_t.kiri_tid)
        res_c = self.emit_op(
            "transpose",
            [res_t.kiri_tid],
            res_raw,
            attrs={"perm": [0, 2, 1]},
            sym_exprs=[res_t_sym[0], res_t_sym[2], res_t_sym[1]],
        )
        out_sym = _broadcast_sym(self.get_sym_exprs(base_t.kiri_tid), self.get_sym_exprs(res_c.kiri_tid))
        return self.emit_op(
            "add", [base_t.kiri_tid, res_c.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=out_sym
        )

    def _emit_seed_vq_linear(
        self,
        mod: SeedVQLinear,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        out_sym = self.get_sym_exprs(x_traced.kiri_tid)[:-1] + [int(out_raw.shape[-1])]
        if not mod.spec.is_e8:
            w_dense = mod.dequantize_weight(dtype=torch.float32)
            w_map = {"weight": self.add_weight(f"{prefix}.weight", w_dense, force_f32=True)}
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            return self.emit_op(
                "linear", [x_traced.kiri_tid], out_raw, weights=w_map, out_name=f"{prefix}.out", sym_exprs=out_sym
            )

        scales = mod._effective_scales() if hasattr(mod, "_effective_scales") else mod.scales
        w_map: Dict[str, str] = {
            "codes": self.add_weight(f"{prefix}.codes", mod.codes),
            "scales": self.add_weight(f"{prefix}.scales", scales),
        }
        attrs: Dict[str, Any] = {
            "k_level": int(mod.spec.e8_k),
            "group_blocks": int(mod.group_blocks),
            "pre_rotated": False,
        }
        if mod.spec.use_fwht:
            eff_bs = int(mod.spec.fwht_block_size) if int(mod.spec.fwht_block_size) > 0 else int(mod.in_features)
            if eff_bs in (16, 32, 64, 128, 256, 512, 1024) and int(mod.in_features) % eff_bs == 0:
                w_map["fwht_signs"] = self.add_fwht_signs(mod.in_features, mod.spec.fwht_seed)
                attrs["fwht_block_size"] = eff_bs
            else:
                w_dense = mod.dequantize_weight(dtype=torch.float32)
                dense_map = {"weight": self.add_weight(f"{prefix}.weight", w_dense, force_f32=True)}
                if mod.bias is not None:
                    dense_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
                return self.emit_op(
                    "linear", [x_traced.kiri_tid], out_raw, weights=dense_map, out_name=f"{prefix}.out", sym_exprs=out_sym
                )
        if mod.bias is not None:
            w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
        return self.emit_op(
            "e8_linear",
            [x_traced.kiri_tid],
            out_raw,
            weights=w_map,
            attrs=attrs,
            out_name=f"{prefix}.out",
            sym_exprs=out_sym,
        )

    def _emit_quantized_linear(
        self,
        mod: QuantizedLinear,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        out_sym = self.get_sym_exprs(x_traced.kiri_tid)[:-1] + [int(out_raw.shape[-1])]
        if mod.spec.use_fwht:
            w_dense = mod.dequantize_weight(dtype=torch.float32)
            w_map = {"weight": self.add_weight(f"{prefix}.weight", w_dense, force_f32=True)}
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            return self.emit_op(
                "linear", [x_traced.kiri_tid], out_raw, weights=w_map, out_name=f"{prefix}.out", sym_exprs=out_sym
            )

        if mod.spec.bits == 4:
            w_map = {
                "qweight": self.add_weight(f"{prefix}.qweight_packed", mod.qweight_packed),
                "scales": self.add_weight(f"{prefix}.scales", mod.scales),
            }
            if not mod.spec.symmetric and hasattr(mod, "zeros") and mod.zeros is not None:
                w_map["zeros"] = self.add_weight(f"{prefix}.zeros", mod.zeros)
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            gs = int(mod.spec.group_size)
            eff_gs = int(mod.in_features) if (gs <= 0 or gs >= mod.in_features) else gs
            return self.emit_op(
                "w4_linear",
                [x_traced.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"group_size": eff_gs, "symmetric": bool(mod.spec.symmetric)},
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if mod.spec.bits == 8 and mod.spec.symmetric:
            w_map = {
                "qweight": self.add_weight(f"{prefix}.qweight", mod.qweight),
                "scales": self.add_weight(f"{prefix}.scales", mod.scales),
            }
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            gs = int(mod.spec.group_size)
            eff_gs = int(mod.in_features) if (gs <= 0 or gs >= mod.in_features) else gs
            return self.emit_op(
                "w8_linear",
                [x_traced.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"group_size": eff_gs},
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        w_dense = mod.dequantize_weight(dtype=torch.float32)
        w_map = {"weight": self.add_weight(f"{prefix}.weight", w_dense, force_f32=True)}
        if mod.bias is not None:
            w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
        return self.emit_op(
            "linear", [x_traced.kiri_tid], out_raw, weights=w_map, out_name=f"{prefix}.out", sym_exprs=out_sym
        )

    def _emit_lrq_linear(
        self,
        mod: LRQLinear,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        x_raw = x_traced._raw
        with torch.no_grad():
            base_raw = mod.base(x_raw)
            h_raw = mod.lrq_v(x_raw)
            res_raw = mod.lrq_u(h_raw)
        base_t = self._emit_linear_like(mod.base, x_traced, f"{prefix}.base", base_raw)
        h_t = self._emit_linear_like(mod.lrq_v, x_traced, f"{prefix}.lrq_v", h_raw)
        res_t = self._emit_linear_like(mod.lrq_u, h_t, f"{prefix}.lrq_u", res_raw)
        out_sym = _broadcast_sym(self.get_sym_exprs(base_t.kiri_tid), self.get_sym_exprs(res_t.kiri_tid))
        return self.emit_op(
            "add", [base_t.kiri_tid, res_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=out_sym
        )

    def _emit_shared_basis_linear(
        self,
        mod: SharedBasisLinear,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        out_sym = self.get_sym_exprs(x_traced.kiri_tid)[:-1] + [int(out_raw.shape[-1])]
        basis_key = self.add_weight(f"shared_basis.{mod.basis_id}", mod.basis_table.basis, force_f32=True)
        core_w = mod.core.dequantize_weight(dtype=torch.float32) if hasattr(mod.core, "dequantize_weight") else mod.core.weight
        coeff_key = self.add_weight(f"{prefix}.core.weight", core_w, force_f32=True)
        w_map = {"basis": basis_key, "coeff": coeff_key}
        if mod.bias is not None:
            w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
        return self.emit_op(
            "shared_basis_linear",
            [x_traced.kiri_tid],
            out_raw,
            weights=w_map,
            attrs={"mode": str(mod.mode)},
            out_name=f"{prefix}.out",
            sym_exprs=out_sym,
        )

    def _emit_licm_linear(
        self,
        mod: LICMCachedLinear,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        out_sym = self.get_sym_exprs(x_traced.kiri_tid)[:-1] + [int(out_raw.shape[-1])]
        w = mod.weight
        w_map = {"weight": self.add_weight(f"{prefix}.weight", w, force_f32=True)}
        if mod.bias is not None:
            w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
        return self.emit_op(
            "licm_linear", [x_traced.kiri_tid], out_raw, weights=w_map, out_name=f"{prefix}.out", sym_exprs=out_sym
        )

    def _emit_affine_bypass_ffn(
        self,
        mod: AffineBypassFFN,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        cur = x_traced
        if mod.pre_norm is not None:
            with torch.no_grad():
                pn_out = mod.pre_norm(cur._raw)
            cur = self._emit_leaf_module(mod.pre_norm, (cur,), {}, f"{prefix}.pre_norm", pn_out)

        out_sym = self.get_sym_exprs(cur.kiri_tid)[:-1] + [int(out_raw.shape[-1])]
        wa = mod.bypass_a.dequantize_weight(dtype=torch.float32) if hasattr(mod.bypass_a, "dequantize_weight") else mod.bypass_a.weight.detach().float()
        wb = mod.bypass_b.dequantize_weight(dtype=torch.float32) if hasattr(mod.bypass_b, "dequantize_weight") else mod.bypass_b.weight.detach().float()
        scale = float(mod.bypass_scale)
        if scale != 1.0:
            wb = wb * scale
        w_map: Dict[str, str] = {
            "bypass_a": self.add_weight(f"{prefix}.bypass_a.weight", wa, force_f32=True),
            "bypass_b": self.add_weight(f"{prefix}.bypass_b.weight", wb, force_f32=True),
        }
        b_b = getattr(mod.bypass_b, "bias", None)
        if b_b is not None:
            b_val = b_b.detach().float() * scale if scale != 1.0 else b_b.detach().float()
            w_map["bypass_bias"] = self.add_weight(f"{prefix}.bypass_b.bias", b_val, force_f32=True)

        if mod.inner_ffn is None:
            return self.emit_op(
                "affine_bypass_ffn",
                [cur.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"residual": False},
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        fused_inner = _try_extract_simple_ffn(mod.inner_ffn)
        if fused_inner is not None:
            w1, b1, act_name, w2, b2 = fused_inner
            w_map["w1"] = self.add_weight(f"{prefix}.inner.w1", w1, force_f32=True)
            w_map["w2"] = self.add_weight(f"{prefix}.inner.w2", w2, force_f32=True)
            if b1 is not None:
                w_map["b1"] = self.add_weight(f"{prefix}.inner.b1", b1, force_f32=True)
            if b2 is not None:
                w_map["b2"] = self.add_weight(f"{prefix}.inner.b2", b2, force_f32=True)
            return self.emit_op(
                "affine_bypass_ffn",
                [cur.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"residual": False, "activation": act_name},
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        with torch.no_grad():
            y_lin_raw = F.linear(
                F.linear(cur._raw.float(), wa), wb, (b_b.float() * scale) if b_b is not None else None
            ).to(cur._raw.dtype)
        y_lin = self.emit_op(
            "affine_bypass_ffn",
            [cur.kiri_tid],
            y_lin_raw,
            weights=w_map,
            attrs={"residual": False},
            out_name=f"{prefix}.bypass",
            sym_exprs=out_sym,
        )
        saved = self._pause_depth
        self._pause_depth = 0
        try:
            y_nl = mod.inner_ffn(cur)
        finally:
            self._pause_depth = saved
        if not isinstance(y_nl, _TracedTensor):
            raise RuntimeError(f"Expected traced tensor from {prefix}.inner_ffn")
        return self.emit_op(
            "add", [y_nl.kiri_tid, y_lin.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=out_sym
        )

    def _emit_quantized_embedding(
        self,
        mod: Any,
        x_t: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
        in_sym: List[SymDim],
    ) -> "_TracedTensor":
        bits = int(getattr(mod, "bits", 4 if getattr(mod, "qweight_packed", None) is not None else 8))
        out_sym = list(in_sym) + [int(mod.embedding_dim)]
        g_size = int(getattr(mod, "group_size", mod.embedding_dim))
        if bits == 4:
            qw_tensor = getattr(mod, "qweight_packed", None)
            if qw_tensor is None:
                qw_tensor = mod.qweight
            w_map = {
                "weight": self.add_weight(f"{prefix}.qweight_packed", qw_tensor),
                "scales": self.add_weight(f"{prefix}.scales", mod.scales),
            }
            attrs: Dict[str, Any] = {
                "group_size": g_size,
                "bits": 4,
                "embedding_dim": int(mod.embedding_dim),
            }
        else:
            w_map = {
                "weight": self.add_weight(f"{prefix}.qweight", mod.qweight),
                "scales": self.add_weight(f"{prefix}.scales", mod.scales),
            }
            attrs = {"group_size": g_size}
        return self.emit_op(
            "embedding",
            [x_t.kiri_tid],
            out_raw,
            weights=w_map,
            attrs=attrs,
            out_name=f"{prefix}.out",
            sym_exprs=out_sym,
        )

    def _emit_leaf_module(
        self,
        mod: nn.Module,
        args: tuple,
        kwargs: dict,
        prefix: str,
        out_raw: Any,
    ) -> Any:
        if not args or not isinstance(args[0], _TracedTensor) or not isinstance(out_raw, torch.Tensor):
            return out_raw
        x_t: _TracedTensor = args[0]
        in_sym = self.get_sym_exprs(x_t.kiri_tid)

        if (
            _is_seed_vq_linear(mod)
            or _is_quantized_linear(mod)
            or _is_lrq_linear(mod)
            or _is_shared_basis_linear(mod)
            or _is_licm_cached_linear(mod)
            or _is_factorized_linear(mod)
            or isinstance(mod, nn.Linear)
        ):
            return self._emit_linear_like(mod, x_t, prefix, out_raw)

        if _is_seed_vq_conv1d(mod) or _is_quantized_conv1d(mod) or _is_lrq_conv1d(mod):
            return self._emit_conv1d_like(mod, x_t, prefix, out_raw)

        if _is_affine_bypass_ffn(mod):
            return self._emit_affine_bypass_ffn(mod, x_t, prefix, out_raw)

        if _is_rope(mod):
            nd = x_t._raw.ndim
            sd = mod.seq_dim if mod.seq_dim >= 0 else (nd + mod.seq_dim)
            layout = "bthd" if (nd == 4 and sd == 1) else "bhtd"
            pos_arg = kwargs.get(
                "pos_offset",
                kwargs.get("offset", args[1] if len(args) > 1 else 0),
            )
            if isinstance(pos_arg, _TracedTensor):
                rope_inputs = [x_t.kiri_tid, pos_arg.kiri_tid]
                offset = 0
            elif isinstance(pos_arg, torch.Tensor):
                rope_inputs = [x_t.kiri_tid]
                offset = int(pos_arg.reshape(-1)[0].item())
            else:
                rope_inputs = [x_t.kiri_tid]
                offset = int(pos_arg)
            return self.emit_op(
                "rope",
                rope_inputs,
                out_raw,
                attrs={
                    "layout": layout,
                    "theta": float(mod.base),
                    "interleaved": bool(mod.interleaved),
                    "offset": offset,
                    "rotary_dim": int(mod.head_dim),
                },
                out_name=f"{prefix}.out",
                sym_exprs=in_sym,
            )

        if isinstance(mod, nn.LayerNorm):
            w_map: Dict[str, str] = {}
            if mod.weight is not None:
                w_map["weight"] = self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            return self.emit_op(
                "layer_norm",
                [x_t.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"eps": float(mod.eps)},
                out_name=f"{prefix}.out",
                sym_exprs=in_sym,
            )

        if "rmsnorm" in mod.__class__.__name__.lower() and hasattr(mod, "weight"):
            w_map = {}
            if mod.weight is not None:
                w_map["weight"] = self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)
            eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
            return self.emit_op(
                "rms_norm",
                [x_t.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"eps": eps},
                out_name=f"{prefix}.out",
                sym_exprs=in_sym,
            )

        if isinstance(mod, nn.Conv1d):
            w_map = {"weight": self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)}
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            st = int(mod.stride[0]) if isinstance(mod.stride, tuple) else int(mod.stride)
            pd = int(mod.padding[0]) if isinstance(mod.padding, tuple) else int(mod.padding)
            dl = int(mod.dilation[0]) if isinstance(mod.dilation, tuple) else int(mod.dilation)
            kw = int(mod.weight.shape[2])
            if len(in_sym) == 3:
                out_sym: List[SymDim] = [in_sym[0], int(mod.out_channels), _conv_out_expr(in_sym[2], kw, st, pd, dl)]
            else:
                out_sym = [int(mod.out_channels), _conv_out_expr(in_sym[1], kw, st, pd, dl)]
            return self.emit_op(
                "conv1d",
                [x_t.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"stride": st, "padding": pd, "dilation": dl, "groups": int(mod.groups)},
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if isinstance(mod, nn.Conv2d):
            w_map = {"weight": self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)}
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            sh, sw = _pair(mod.stride)
            ph, pw = _pair(mod.padding)
            dh, dw = _pair(mod.dilation)
            kh, kw = int(mod.weight.shape[2]), int(mod.weight.shape[3])
            out_sym = [
                in_sym[0],
                int(mod.out_channels),
                _conv_out_expr(in_sym[2], kh, sh, ph, dh),
                _conv_out_expr(in_sym[3], kw, sw, pw, dw),
            ]
            return self.emit_op(
                "conv2d",
                [x_t.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={
                    "stride": [sh, sw],
                    "padding": [ph, pw],
                    "dilation": [dh, dw],
                    "groups": int(mod.groups),
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if isinstance(mod, nn.Embedding):
            w_map = {"weight": self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)}
            out_sym = list(in_sym) + [int(mod.embedding_dim)]
            return self.emit_op(
                "embedding", [x_t.kiri_tid], out_raw, weights=w_map, out_name=f"{prefix}.out", sym_exprs=out_sym
            )

        if _is_quantized_embedding(mod):
            return self._emit_quantized_embedding(mod, x_t, prefix, out_raw, in_sym)

        if isinstance(mod, nn.SiLU):
            return self.emit_op("silu", [x_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=in_sym)

        if isinstance(mod, nn.GELU):
            return self.emit_op(
                "gelu",
                [x_t.kiri_tid],
                out_raw,
                attrs={"approximate": str(getattr(mod, "approximate", "none"))},
                out_name=f"{prefix}.out",
                sym_exprs=in_sym,
            )

        if isinstance(mod, nn.ReLU):
            return self.emit_op("relu", [x_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=in_sym)

        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            w_map = {}
            if mod.running_mean is not None:
                w_map["running_mean"] = self.add_weight(f"{prefix}.running_mean", mod.running_mean, force_f32=True)
            if mod.running_var is not None:
                w_map["running_var"] = self.add_weight(f"{prefix}.running_var", mod.running_var, force_f32=True)
            if mod.weight is not None:
                w_map["weight"] = self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            return self.emit_op(
                "batch_norm",
                [x_t.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"eps": float(mod.eps)},
                out_name=f"{prefix}.out",
                sym_exprs=in_sym,
            )

        if isinstance(mod, nn.GroupNorm):
            w_map = {}
            if mod.weight is not None:
                w_map["weight"] = self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            return self.emit_op(
                "group_norm",
                [x_t.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={"num_groups": int(mod.num_groups), "eps": float(mod.eps)},
                out_name=f"{prefix}.out",
                sym_exprs=in_sym,
            )

        if isinstance(mod, nn.ConvTranspose1d):
            w_map = {"weight": self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)}
            if mod.bias is not None:
                w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
            st = int(mod.stride[0]) if isinstance(mod.stride, tuple) else int(mod.stride)
            pd = int(mod.padding[0]) if isinstance(mod.padding, tuple) else int(mod.padding)
            opd = int(mod.output_padding[0]) if isinstance(mod.output_padding, tuple) else int(mod.output_padding)
            dl = int(mod.dilation[0]) if isinstance(mod.dilation, tuple) else int(mod.dilation)
            kw = int(mod.weight.shape[2])
            if len(in_sym) == 3:
                out_sym = [
                    in_sym[0],
                    int(mod.out_channels),
                    _conv_transpose_out_expr(in_sym[2], kw, st, pd, opd, dl),
                ]
            else:
                out_sym = [
                    int(mod.out_channels),
                    _conv_transpose_out_expr(in_sym[1], kw, st, pd, opd, dl),
                ]
            return self.emit_op(
                "conv_transpose1d",
                [x_t.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={
                    "stride": st,
                    "padding": pd,
                    "output_padding": opd,
                    "dilation": dl,
                    "groups": int(mod.groups),
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if isinstance(mod, nn.AvgPool1d):
            ks = int(mod.kernel_size[0]) if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
            st_raw = mod.stride if mod.stride is not None else ks
            st = int(st_raw[0]) if isinstance(st_raw, tuple) else int(st_raw)
            pd = int(mod.padding[0]) if isinstance(mod.padding, tuple) else int(mod.padding)
            cm = bool(mod.ceil_mode)
            cip = bool(mod.count_include_pad)
            if len(in_sym) == 3:
                out_sym = [in_sym[0], in_sym[1], _pool_out_expr(in_sym[2], ks, st, pd, 1, cm)]
            else:
                out_sym = [in_sym[0], _pool_out_expr(in_sym[1], ks, st, pd, 1, cm)]
            return self.emit_op(
                "avg_pool1d",
                [x_t.kiri_tid],
                out_raw,
                attrs={
                    "kernel_size": ks,
                    "stride": st,
                    "padding": pd,
                    "ceil_mode": cm,
                    "count_include_pad": cip,
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if isinstance(mod, nn.MaxPool1d):
            ks = int(mod.kernel_size[0]) if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
            st_raw = mod.stride if mod.stride is not None else ks
            st = int(st_raw[0]) if isinstance(st_raw, tuple) else int(st_raw)
            pd = int(mod.padding[0]) if isinstance(mod.padding, tuple) else int(mod.padding)
            dl = int(mod.dilation[0]) if isinstance(mod.dilation, tuple) else int(mod.dilation)
            cm = bool(mod.ceil_mode)
            if len(in_sym) == 3:
                out_sym = [in_sym[0], in_sym[1], _pool_out_expr(in_sym[2], ks, st, pd, dl, cm)]
            else:
                out_sym = [in_sym[0], _pool_out_expr(in_sym[1], ks, st, pd, dl, cm)]
            return self.emit_op(
                "max_pool1d",
                [x_t.kiri_tid],
                out_raw,
                attrs={
                    "kernel_size": ks,
                    "stride": st,
                    "padding": pd,
                    "dilation": dl,
                    "ceil_mode": cm,
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if isinstance(mod, nn.AvgPool2d):
            kh, kw = _pair(mod.kernel_size)
            sh, sw = _pair(mod.stride if mod.stride is not None else (kh, kw))
            ph, pw = _pair(mod.padding)
            cm = bool(mod.ceil_mode)
            cip = bool(mod.count_include_pad)
            if len(in_sym) == 4:
                out_sym = [
                    in_sym[0],
                    in_sym[1],
                    _pool_out_expr(in_sym[2], kh, sh, ph, 1, cm),
                    _pool_out_expr(in_sym[3], kw, sw, pw, 1, cm),
                ]
            else:
                out_sym = [
                    in_sym[0],
                    _pool_out_expr(in_sym[1], kh, sh, ph, 1, cm),
                    _pool_out_expr(in_sym[2], kw, sw, pw, 1, cm),
                ]
            return self.emit_op(
                "avg_pool2d",
                [x_t.kiri_tid],
                out_raw,
                attrs={
                    "kernel_size": [kh, kw],
                    "stride": [sh, sw],
                    "padding": [ph, pw],
                    "ceil_mode": cm,
                    "count_include_pad": cip,
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if isinstance(mod, nn.MaxPool2d):
            kh, kw = _pair(mod.kernel_size)
            sh, sw = _pair(mod.stride if mod.stride is not None else (kh, kw))
            ph, pw = _pair(mod.padding)
            dh, dw = _pair(mod.dilation)
            cm = bool(mod.ceil_mode)
            if len(in_sym) == 4:
                out_sym = [
                    in_sym[0],
                    in_sym[1],
                    _pool_out_expr(in_sym[2], kh, sh, ph, dh, cm),
                    _pool_out_expr(in_sym[3], kw, sw, pw, dw, cm),
                ]
            else:
                out_sym = [
                    in_sym[0],
                    _pool_out_expr(in_sym[1], kh, sh, ph, dh, cm),
                    _pool_out_expr(in_sym[2], kw, sw, pw, dw, cm),
                ]
            return self.emit_op(
                "max_pool2d",
                [x_t.kiri_tid],
                out_raw,
                attrs={
                    "kernel_size": [kh, kw],
                    "stride": [sh, sw],
                    "padding": [ph, pw],
                    "dilation": [dh, dw],
                    "ceil_mode": cm,
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if isinstance(mod, nn.Tanh):
            return self.emit_op("tanh", [x_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=in_sym)

        if isinstance(mod, nn.Sigmoid):
            return self.emit_op("sigmoid", [x_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=in_sym)

        if isinstance(mod, nn.LogSoftmax):
            ax = int(mod.dim) if mod.dim is not None else -1
            return self.emit_op(
                "log_softmax",
                [x_t.kiri_tid],
                out_raw,
                attrs={"axis": ax},
                out_name=f"{prefix}.out",
                sym_exprs=in_sym,
            )

        if _is_rel_shift(mod):
            out_sym = list(in_sym[:-1]) + ([int(mod.out_len)] if mod.out_len is not None else [in_sym[-2]])
            attrs_rs: Optional[Dict[str, Any]] = {"out_len": int(mod.out_len)} if mod.out_len is not None else None
            return self.emit_op(
                "rel_shift",
                [x_t.kiri_tid],
                out_raw,
                attrs=attrs_rs,
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if _is_stft(mod):
            w_map = {}
            if mod.window is not None:
                w_map["window"] = self.add_weight(f"{prefix}.window", mod.window, force_f32=True)
            n_freqs = mod.n_fft // 2 + 1
            if len(in_sym) == 2:
                frames_e = _stft_frames_expr(in_sym[1], mod.n_fft, mod.hop_length, mod.center)
                out_sym = [in_sym[0], 2, n_freqs, frames_e] if mod.mode == "complex" else [in_sym[0], n_freqs, frames_e]
            else:
                frames_e = _stft_frames_expr(in_sym[0], mod.n_fft, mod.hop_length, mod.center)
                out_sym = [2, n_freqs, frames_e] if mod.mode == "complex" else [n_freqs, frames_e]
            return self.emit_op(
                "stft",
                [x_t.kiri_tid],
                out_raw,
                weights=w_map,
                attrs={
                    "n_fft": int(mod.n_fft),
                    "hop_length": int(mod.hop_length),
                    "win_length": int(mod.win_length),
                    "center": bool(mod.center),
                    "pad_mode": str(mod.pad_mode),
                    "normalized": bool(mod.normalized),
                    "mode": str(mod.mode),
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if _is_istft(mod):
            w_map = {}
            if mod.window is not None:
                w_map["window"] = self.add_weight(f"{prefix}.window", mod.window, force_f32=True)
            phase_arg = kwargs.get("phase", args[1] if len(args) > 1 else None)
            in_ids = [x_t.kiri_tid]
            if isinstance(phase_arg, _TracedTensor):
                in_ids.append(phase_arg.kiri_tid)
                if len(in_sym) == 3:
                    out_sym = [in_sym[0], _istft_len_expr(in_sym[2], mod.n_fft, mod.hop_length, mod.center, mod.length)]
                else:
                    out_sym = [_istft_len_expr(in_sym[1], mod.n_fft, mod.hop_length, mod.center, mod.length)]
            else:
                if len(in_sym) == 4:
                    out_sym = [in_sym[0], _istft_len_expr(in_sym[3], mod.n_fft, mod.hop_length, mod.center, mod.length)]
                else:
                    out_sym = [_istft_len_expr(in_sym[2], mod.n_fft, mod.hop_length, mod.center, mod.length)]
            attrs_istft: Dict[str, Any] = {
                "n_fft": int(mod.n_fft),
                "hop_length": int(mod.hop_length),
                "win_length": int(mod.win_length),
                "center": bool(mod.center),
                "normalized": bool(mod.normalized),
            }
            if mod.length is not None:
                attrs_istft["length"] = int(mod.length)
            return self.emit_op(
                "istft",
                in_ids,
                out_raw,
                weights=w_map,
                attrs=attrs_istft,
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if _is_length_regulate(mod):
            dur_arg = kwargs.get("durations", args[1] if len(args) > 1 else None)
            if not isinstance(dur_arg, _TracedTensor):
                return out_raw
            max_sh = [int(d) for d in out_raw.shape]
            if mod.max_len is not None:
                t_ax = 1 if len(max_sh) == 3 else 0
                max_sh[t_ax] = max(int(mod.max_len), max_sh[t_ax])
            if len(in_sym) == 3:
                out_sym = [in_sym[0], max_sh[1], in_sym[2]]
            else:
                out_sym = [max_sh[0], in_sym[1]]
            attrs_lr: Optional[Dict[str, Any]] = {"max_len": int(mod.max_len)} if mod.max_len is not None else None
            return self.emit_op(
                "length_regulate",
                [x_t.kiri_tid, dur_arg.kiri_tid],
                out_raw,
                attrs=attrs_lr,
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
                shape_override=max_sh,
            )

        if _is_kv_cache_update(mod):
            ax_norm = mod.axis % x_t._raw.ndim
            max_sh = [int(d) for d in out_raw.shape]
            max_sh[ax_norm] = max(int(mod.max_len), max_sh[ax_norm])
            out_sym = list(in_sym)
            out_sym[ax_norm] = max_sh[ax_norm]
            return self.emit_op(
                "kv_cache_update",
                [x_t.kiri_tid],
                out_raw,
                attrs={
                    "max_len": int(mod.max_len),
                    "axis": int(ax_norm),
                    "slot": str(mod.slot or prefix),
                    "ring": bool(mod.ring),
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
                shape_override=max_sh,
            )

        if isinstance(mod, nn.GLU):
            out_sym = in_sym[:-1] + [int(out_raw.shape[-1])]
            return self.emit_op("glu", [x_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=out_sym)

        if isinstance(mod, nn.Softmax):
            ax = int(mod.dim) if mod.dim is not None else -1
            return self.emit_op(
                "softmax", [x_t.kiri_tid], out_raw, attrs={"axis": ax}, out_name=f"{prefix}.out", sym_exprs=in_sym
            )

        if isinstance(mod, (nn.Identity, nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
            return x_t

        if _is_sub_block_bypass(mod) and getattr(mod, "mode", None) == "zero":
            return self.emit_op(
                "scale", [x_t.kiri_tid], out_raw, attrs={"alpha": 0.0}, out_name=f"{prefix}.out", sym_exprs=in_sym
            )

        if _is_residual_bypass_block(mod) and getattr(mod, "mode", None) == "identity":
            return x_t

        return out_raw


def _try_extract_simple_ffn(
    mod: nn.Module,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], str, torch.Tensor, Optional[torch.Tensor]]]:
    if not isinstance(mod, nn.Sequential):
        return None
    children = [c for c in mod.children() if not isinstance(c, (nn.Identity, nn.Dropout))]
    if len(children) != 3:
        return None
    m1, act, m2 = children
    if not isinstance(m1, nn.Linear) or not isinstance(m2, nn.Linear):
        return None
    if isinstance(act, nn.SiLU):
        act_name = "silu"
    elif isinstance(act, nn.GELU):
        act_name = "gelu_tanh" if getattr(act, "approximate", "none") == "tanh" else "gelu"
    elif isinstance(act, nn.ReLU):
        act_name = "relu"
    else:
        return None
    return m1.weight, m1.bias, act_name, m2.weight, m2.bias


_LEAF_MODULE_TYPES = (
    SeedVQLinear,
    SeedVQConv1d,
    QuantizedLinear,
    QuantizedConv1d,
    LRQLinear,
    LRQConv1d,
    SharedBasisLinear,
    AffineBypassFFN,
    LICMCachedLinear,
    FactorizedLinear,
    QuantizedEmbedding,
    RoPE,
    RelShift,
    STFT,
    ISTFT,
    LengthRegulate,
    KVCacheUpdate,
    nn.Linear,
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.GroupNorm,
    nn.Conv1d,
    nn.Conv2d,
    nn.ConvTranspose1d,
    nn.AvgPool1d,
    nn.MaxPool1d,
    nn.AvgPool2d,
    nn.MaxPool2d,
    nn.Embedding,
    nn.SiLU,
    nn.GELU,
    nn.ReLU,
    nn.Tanh,
    nn.Sigmoid,
    nn.LogSoftmax,
    nn.GLU,
    nn.Softmax,
    nn.Identity,
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
)


def _is_leaf_module(mod: nn.Module) -> bool:
    if isinstance(mod, _LEAF_MODULE_TYPES):
        return True
    if _is_sub_block_bypass(mod) and getattr(mod, "mode", None) == "zero":
        return True
    if _is_residual_bypass_block(mod) and getattr(mod, "mode", None) == "identity":
        return True
    if (
        _is_seed_vq_linear(mod)
        or _is_seed_vq_conv1d(mod)
        or _is_quantized_linear(mod)
        or _is_quantized_conv1d(mod)
        or _is_quantized_embedding(mod)
        or _is_lrq_linear(mod)
        or _is_lrq_conv1d(mod)
        or _is_shared_basis_linear(mod)
        or _is_affine_bypass_ffn(mod)
        or _is_licm_cached_linear(mod)
        or _is_factorized_linear(mod)
        or _is_rope(mod)
        or _is_rel_shift(mod)
        or _is_stft(mod)
        or _is_istft(mod)
        or _is_length_regulate(mod)
        or _is_kv_cache_update(mod)
    ):
        return True
    if "rmsnorm" in mod.__class__.__name__.lower() and hasattr(mod, "weight"):
        return True
    return False


class _TracedTensor(torch.Tensor):
    """Lightweight `torch.Tensor` subclass carrying a KIRI IR tensor ID across ops."""

    @staticmethod
    def __new__(cls, raw: torch.Tensor, tid: int, builder: _GraphBuilder):
        t = torch.Tensor._make_subclass(cls, raw.detach(), require_grad=False)
        t._raw = raw.detach()
        t.kiri_tid = int(tid)
        t._builder = builder
        return t

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        builder: Optional[_GraphBuilder] = None
        for obj in list(args) + list(kwargs.values()):
            if isinstance(obj, _TracedTensor):
                builder = obj._builder
                break
            if isinstance(obj, (list, tuple)):
                for elem in obj:
                    if isinstance(elem, _TracedTensor):
                        builder = elem._builder
                        break
            if builder is not None:
                break

        raw_args = _unwrap(args)
        raw_kwargs = _unwrap(kwargs)
        raw_out = func(*raw_args, **raw_kwargs)

        if builder is None or builder.paused:
            return raw_out

        # Functional activations
        if func is F.silu and isinstance(args[0], _TracedTensor):
            return builder.emit_op("silu", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func is F.gelu and isinstance(args[0], _TracedTensor):
            approx = str(kwargs.get("approximate", "none"))
            return builder.emit_op(
                "gelu",
                [args[0].kiri_tid],
                raw_out,
                attrs={"approximate": approx},
                sym_exprs=builder.get_sym_exprs(args[0].kiri_tid),
            )
        if func is F.relu and isinstance(args[0], _TracedTensor):
            return builder.emit_op("relu", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.tanh, torch.Tensor.tanh, F.tanh) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("tanh", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.sigmoid, torch.Tensor.sigmoid, F.sigmoid) and isinstance(args[0], _TracedTensor):
            return builder.emit_op(
                "sigmoid", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid)
            )
        if func in (torch.exp, torch.Tensor.exp) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("exp", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.log, torch.Tensor.log) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("log", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.sqrt, torch.Tensor.sqrt) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("sqrt", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.neg, torch.Tensor.neg, torch.Tensor.__neg__) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("neg", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.pow, torch.Tensor.pow, torch.Tensor.__pow__) and isinstance(args[0], _TracedTensor) and len(args) >= 2:
            exp_arg = args[1]
            if isinstance(exp_arg, _TracedTensor):
                out_sym = _broadcast_sym(builder.get_sym_exprs(args[0].kiri_tid), builder.get_sym_exprs(exp_arg.kiri_tid))
                return builder.emit_op("pow", [args[0].kiri_tid, exp_arg.kiri_tid], raw_out, sym_exprs=out_sym)
            if isinstance(exp_arg, (int, float)):
                return builder.emit_op(
                    "pow",
                    [args[0].kiri_tid],
                    raw_out,
                    attrs={"exponent": float(exp_arg)},
                    sym_exprs=builder.get_sym_exprs(args[0].kiri_tid),
                )
        if func is F.glu and isinstance(args[0], _TracedTensor):
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            out_sym = in_sym[:-1] + [int(raw_out.shape[-1])]
            return builder.emit_op("glu", [args[0].kiri_tid], raw_out, sym_exprs=out_sym)
        if func is F.softmax and isinstance(args[0], _TracedTensor):
            ax = int(kwargs.get("dim", args[1] if len(args) > 1 and args[1] is not None else -1))
            return builder.emit_op(
                "softmax",
                [args[0].kiri_tid],
                raw_out,
                attrs={"axis": ax},
                sym_exprs=builder.get_sym_exprs(args[0].kiri_tid),
            )
        if func in (F.log_softmax, torch.log_softmax, torch.Tensor.log_softmax) and isinstance(args[0], _TracedTensor):
            ax = int(kwargs.get("dim", args[1] if len(args) > 1 and args[1] is not None else -1))
            return builder.emit_op(
                "log_softmax",
                [args[0].kiri_tid],
                raw_out,
                attrs={"axis": ax},
                sym_exprs=builder.get_sym_exprs(args[0].kiri_tid),
            )
        if func is F.dropout and isinstance(args[0], _TracedTensor):
            return args[0]

        # Scaled dot-product attention (MHA / GQA / causal / optional mask)
        if func is F.scaled_dot_product_attention and len(args) >= 3:
            q, k, v = args[0], args[1], args[2]
            if isinstance(q, _TracedTensor) and isinstance(k, _TracedTensor) and isinstance(v, _TracedTensor):
                in_ids = [q.kiri_tid, k.kiri_tid, v.kiri_tid]
                attn_mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
                if isinstance(attn_mask, _TracedTensor):
                    in_ids.append(attn_mask.kiri_tid)
                is_causal = bool(kwargs.get("is_causal", args[5] if len(args) > 5 else False))
                scale = kwargs.get("scale", args[6] if len(args) > 6 else None)
                attrs: Dict[str, Any] = {"causal": is_causal}
                if scale is not None:
                    attrs["scale"] = float(scale)
                else:
                    attrs["scale"] = 1.0 / math.sqrt(float(q._raw.shape[-1]))
                q_sym = builder.get_sym_exprs(q.kiri_tid)
                v_sym = builder.get_sym_exprs(v.kiri_tid)
                out_sym = list(q_sym[:-1]) + [v_sym[-1]]
                return builder.emit_op("sdpa", in_ids, raw_out, attrs=attrs, sym_exprs=out_sym)

        # Functional linear / conv1d / conv2d / layer_norm
        if func is F.linear and isinstance(args[0], _TracedTensor) and len(args) >= 2:
            w_t = _unwrap(args[1])
            b_t = _unwrap(kwargs.get("bias", args[2] if len(args) > 2 else None))
            idx = len(builder.ops)
            w_map: Dict[str, str] = {"weight": builder.add_weight(f"linear_{idx}.weight", w_t, force_f32=True)}
            if isinstance(b_t, torch.Tensor):
                w_map["bias"] = builder.add_weight(f"linear_{idx}.bias", b_t, force_f32=True)
            out_sym = builder.get_sym_exprs(args[0].kiri_tid)[:-1] + [int(raw_out.shape[-1])]
            return builder.emit_op("linear", [args[0].kiri_tid], raw_out, weights=w_map, sym_exprs=out_sym)

        if func is F.conv1d and isinstance(args[0], _TracedTensor) and len(args) >= 2:
            w_t = _unwrap(args[1])
            b_t = _unwrap(kwargs.get("bias", args[2] if len(args) > 2 else None))
            st = int(_pair(kwargs.get("stride", args[3] if len(args) > 3 else 1))[0])
            pd = int(_pair(kwargs.get("padding", args[4] if len(args) > 4 else 0))[0])
            dl = int(_pair(kwargs.get("dilation", args[5] if len(args) > 5 else 1))[0])
            gr = int(kwargs.get("groups", args[6] if len(args) > 6 else 1))
            idx = len(builder.ops)
            w_map = {"weight": builder.add_weight(f"conv1d_{idx}.weight", w_t, force_f32=True)}
            if isinstance(b_t, torch.Tensor):
                w_map["bias"] = builder.add_weight(f"conv1d_{idx}.bias", b_t, force_f32=True)
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            kw = int(w_t.shape[2])
            if len(in_sym) == 3:
                out_sym = [in_sym[0], int(w_t.shape[0]), _conv_out_expr(in_sym[2], kw, st, pd, dl)]
            else:
                out_sym = [int(w_t.shape[0]), _conv_out_expr(in_sym[1], kw, st, pd, dl)]
            return builder.emit_op(
                "conv1d",
                [args[0].kiri_tid],
                raw_out,
                weights=w_map,
                attrs={"stride": st, "padding": pd, "dilation": dl, "groups": gr},
                sym_exprs=out_sym,
            )

        if func is F.conv2d and isinstance(args[0], _TracedTensor) and len(args) >= 2:
            w_t = _unwrap(args[1])
            b_t = _unwrap(kwargs.get("bias", args[2] if len(args) > 2 else None))
            sh, sw = _pair(kwargs.get("stride", args[3] if len(args) > 3 else 1))
            ph, pw = _pair(kwargs.get("padding", args[4] if len(args) > 4 else 0))
            dh, dw = _pair(kwargs.get("dilation", args[5] if len(args) > 5 else 1))
            gr = int(kwargs.get("groups", args[6] if len(args) > 6 else 1))
            idx = len(builder.ops)
            w_map = {"weight": builder.add_weight(f"conv2d_{idx}.weight", w_t, force_f32=True)}
            if isinstance(b_t, torch.Tensor):
                w_map["bias"] = builder.add_weight(f"conv2d_{idx}.bias", b_t, force_f32=True)
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            kh, kw = int(w_t.shape[2]), int(w_t.shape[3])
            out_sym = [
                in_sym[0],
                int(w_t.shape[0]),
                _conv_out_expr(in_sym[2], kh, sh, ph, dh),
                _conv_out_expr(in_sym[3], kw, sw, pw, dw),
            ]
            return builder.emit_op(
                "conv2d",
                [args[0].kiri_tid],
                raw_out,
                weights=w_map,
                attrs={"stride": [sh, sw], "padding": [ph, pw], "dilation": [dh, dw], "groups": gr},
                sym_exprs=out_sym,
            )

        if func is F.layer_norm and isinstance(args[0], _TracedTensor):
            w_t = kwargs.get("weight", args[2] if len(args) > 2 else None)
            b_t = kwargs.get("bias", args[3] if len(args) > 3 else None)
            eps = float(kwargs.get("eps", args[4] if len(args) > 4 else 1e-5))
            w_map = {}
            idx = len(builder.ops)
            if isinstance(w_t, torch.Tensor):
                w_map["weight"] = builder.add_weight(f"ln_{idx}.weight", _unwrap(w_t), force_f32=True)
            if isinstance(b_t, torch.Tensor):
                w_map["bias"] = builder.add_weight(f"ln_{idx}.bias", _unwrap(b_t), force_f32=True)
            return builder.emit_op(
                "layer_norm",
                [args[0].kiri_tid],
                raw_out,
                weights=w_map,
                attrs={"eps": eps},
                sym_exprs=builder.get_sym_exprs(args[0].kiri_tid),
            )

        if func is F.batch_norm and isinstance(args[0], _TracedTensor) and len(args) >= 3:
            rm_t = _unwrap(args[1])
            rv_t = _unwrap(args[2])
            w_t = _unwrap(kwargs.get("weight", args[3] if len(args) > 3 else None))
            b_t = _unwrap(kwargs.get("bias", args[4] if len(args) > 4 else None))
            eps = float(kwargs.get("eps", args[7] if len(args) > 7 else 1e-5))
            w_map = {}
            idx = len(builder.ops)
            if isinstance(rm_t, torch.Tensor):
                w_map["running_mean"] = builder.add_weight(f"bn_{idx}.running_mean", rm_t, force_f32=True)
            if isinstance(rv_t, torch.Tensor):
                w_map["running_var"] = builder.add_weight(f"bn_{idx}.running_var", rv_t, force_f32=True)
            if isinstance(w_t, torch.Tensor):
                w_map["weight"] = builder.add_weight(f"bn_{idx}.weight", w_t, force_f32=True)
            if isinstance(b_t, torch.Tensor):
                w_map["bias"] = builder.add_weight(f"bn_{idx}.bias", b_t, force_f32=True)
            return builder.emit_op(
                "batch_norm",
                [args[0].kiri_tid],
                raw_out,
                weights=w_map,
                attrs={"eps": eps},
                sym_exprs=builder.get_sym_exprs(args[0].kiri_tid),
            )

        if func is F.group_norm and isinstance(args[0], _TracedTensor) and len(args) >= 2:
            ng = int(args[1])
            w_t = _unwrap(kwargs.get("weight", args[2] if len(args) > 2 else None))
            b_t = _unwrap(kwargs.get("bias", args[3] if len(args) > 3 else None))
            eps = float(kwargs.get("eps", args[4] if len(args) > 4 else 1e-5))
            w_map = {}
            idx = len(builder.ops)
            if isinstance(w_t, torch.Tensor):
                w_map["weight"] = builder.add_weight(f"gn_{idx}.weight", w_t, force_f32=True)
            if isinstance(b_t, torch.Tensor):
                w_map["bias"] = builder.add_weight(f"gn_{idx}.bias", b_t, force_f32=True)
            return builder.emit_op(
                "group_norm",
                [args[0].kiri_tid],
                raw_out,
                weights=w_map,
                attrs={"num_groups": ng, "eps": eps},
                sym_exprs=builder.get_sym_exprs(args[0].kiri_tid),
            )

        if func is F.conv_transpose1d and isinstance(args[0], _TracedTensor) and len(args) >= 2:
            w_t = _unwrap(args[1])
            b_t = _unwrap(kwargs.get("bias", args[2] if len(args) > 2 else None))
            st = int(_pair(kwargs.get("stride", args[3] if len(args) > 3 else 1))[0])
            pd = int(_pair(kwargs.get("padding", args[4] if len(args) > 4 else 0))[0])
            opd = int(_pair(kwargs.get("output_padding", args[5] if len(args) > 5 else 0))[0])
            gr = int(kwargs.get("groups", args[6] if len(args) > 6 else 1))
            dl = int(_pair(kwargs.get("dilation", args[7] if len(args) > 7 else 1))[0])
            idx = len(builder.ops)
            w_map = {"weight": builder.add_weight(f"conv_t1d_{idx}.weight", w_t, force_f32=True)}
            if isinstance(b_t, torch.Tensor):
                w_map["bias"] = builder.add_weight(f"conv_t1d_{idx}.bias", b_t, force_f32=True)
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            kw = int(w_t.shape[2])
            c_out = int(w_t.shape[1]) * gr
            if len(in_sym) == 3:
                out_sym = [in_sym[0], c_out, _conv_transpose_out_expr(in_sym[2], kw, st, pd, opd, dl)]
            else:
                out_sym = [c_out, _conv_transpose_out_expr(in_sym[1], kw, st, pd, opd, dl)]
            return builder.emit_op(
                "conv_transpose1d",
                [args[0].kiri_tid],
                raw_out,
                weights=w_map,
                attrs={"stride": st, "padding": pd, "output_padding": opd, "dilation": dl, "groups": gr},
                sym_exprs=out_sym,
            )

        if func is F.avg_pool1d and isinstance(args[0], _TracedTensor) and len(args) >= 2:
            ks = int(_pair(args[1])[0])
            st_raw = kwargs.get("stride", args[2] if len(args) > 2 else None)
            st = int(_pair(ks if st_raw is None else st_raw)[0])
            pd = int(_pair(kwargs.get("padding", args[3] if len(args) > 3 else 0))[0])
            cm = bool(kwargs.get("ceil_mode", args[4] if len(args) > 4 else False))
            cip = bool(kwargs.get("count_include_pad", args[5] if len(args) > 5 else True))
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            if len(in_sym) == 3:
                out_sym = [in_sym[0], in_sym[1], _pool_out_expr(in_sym[2], ks, st, pd, 1, cm)]
            else:
                out_sym = [in_sym[0], _pool_out_expr(in_sym[1], ks, st, pd, 1, cm)]
            return builder.emit_op(
                "avg_pool1d",
                [args[0].kiri_tid],
                raw_out,
                attrs={"kernel_size": ks, "stride": st, "padding": pd, "ceil_mode": cm, "count_include_pad": cip},
                sym_exprs=out_sym,
            )

        if func is F.max_pool1d and isinstance(args[0], _TracedTensor) and len(args) >= 2 and isinstance(raw_out, torch.Tensor):
            ks = int(_pair(args[1])[0])
            st_raw = kwargs.get("stride", args[2] if len(args) > 2 else None)
            st = int(_pair(ks if st_raw is None else st_raw)[0])
            pd = int(_pair(kwargs.get("padding", args[3] if len(args) > 3 else 0))[0])
            dl = int(_pair(kwargs.get("dilation", args[4] if len(args) > 4 else 1))[0])
            cm = bool(kwargs.get("ceil_mode", args[5] if len(args) > 5 else False))
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            if len(in_sym) == 3:
                out_sym = [in_sym[0], in_sym[1], _pool_out_expr(in_sym[2], ks, st, pd, dl, cm)]
            else:
                out_sym = [in_sym[0], _pool_out_expr(in_sym[1], ks, st, pd, dl, cm)]
            return builder.emit_op(
                "max_pool1d",
                [args[0].kiri_tid],
                raw_out,
                attrs={"kernel_size": ks, "stride": st, "padding": pd, "dilation": dl, "ceil_mode": cm},
                sym_exprs=out_sym,
            )

        if func is F.avg_pool2d and isinstance(args[0], _TracedTensor) and len(args) >= 2:
            kh, kw = _pair(args[1])
            st_raw = kwargs.get("stride", args[2] if len(args) > 2 else None)
            sh, sw = _pair((kh, kw) if st_raw is None else st_raw)
            ph, pw = _pair(kwargs.get("padding", args[3] if len(args) > 3 else 0))
            cm = bool(kwargs.get("ceil_mode", args[4] if len(args) > 4 else False))
            cip = bool(kwargs.get("count_include_pad", args[5] if len(args) > 5 else True))
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            if len(in_sym) == 4:
                out_sym = [
                    in_sym[0],
                    in_sym[1],
                    _pool_out_expr(in_sym[2], kh, sh, ph, 1, cm),
                    _pool_out_expr(in_sym[3], kw, sw, pw, 1, cm),
                ]
            else:
                out_sym = [
                    in_sym[0],
                    _pool_out_expr(in_sym[1], kh, sh, ph, 1, cm),
                    _pool_out_expr(in_sym[2], kw, sw, pw, 1, cm),
                ]
            return builder.emit_op(
                "avg_pool2d",
                [args[0].kiri_tid],
                raw_out,
                attrs={
                    "kernel_size": [kh, kw],
                    "stride": [sh, sw],
                    "padding": [ph, pw],
                    "ceil_mode": cm,
                    "count_include_pad": cip,
                },
                sym_exprs=out_sym,
            )

        if func is F.max_pool2d and isinstance(args[0], _TracedTensor) and len(args) >= 2 and isinstance(raw_out, torch.Tensor):
            kh, kw = _pair(args[1])
            st_raw = kwargs.get("stride", args[2] if len(args) > 2 else None)
            sh, sw = _pair((kh, kw) if st_raw is None else st_raw)
            ph, pw = _pair(kwargs.get("padding", args[3] if len(args) > 3 else 0))
            dh, dw = _pair(kwargs.get("dilation", args[4] if len(args) > 4 else 1))
            cm = bool(kwargs.get("ceil_mode", args[5] if len(args) > 5 else False))
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            if len(in_sym) == 4:
                out_sym = [
                    in_sym[0],
                    in_sym[1],
                    _pool_out_expr(in_sym[2], kh, sh, ph, dh, cm),
                    _pool_out_expr(in_sym[3], kw, sw, pw, dw, cm),
                ]
            else:
                out_sym = [
                    in_sym[0],
                    _pool_out_expr(in_sym[1], kh, sh, ph, dh, cm),
                    _pool_out_expr(in_sym[2], kw, sw, pw, dw, cm),
                ]
            return builder.emit_op(
                "max_pool2d",
                [args[0].kiri_tid],
                raw_out,
                attrs={
                    "kernel_size": [kh, kw],
                    "stride": [sh, sw],
                    "padding": [ph, pw],
                    "dilation": [dh, dw],
                    "ceil_mode": cm,
                },
                sym_exprs=out_sym,
            )

        # Matmul / BMM (`torch.matmul`, `@`, `torch.bmm`)
        if func in (torch.matmul, torch.bmm, torch.Tensor.__matmul__, torch.Tensor.__rmatmul__):
            a, b = args[0], args[1]
            if func is torch.Tensor.__rmatmul__:
                a, b = b, a
            if isinstance(a, _TracedTensor) and isinstance(b, _TracedTensor):
                sa = builder.get_sym_exprs(a.kiri_tid)
                sb = builder.get_sym_exprs(b.kiri_tid)
                if len(sa) >= 2 and len(sb) >= 2:
                    batch_sym = _broadcast_sym(sa[:-2], sb[:-2])
                    out_sym = batch_sym + [sa[-2], sb[-1]]
                else:
                    out_sym = [int(d) for d in raw_out.shape]
                return builder.emit_op("matmul", [a.kiri_tid, b.kiri_tid], raw_out, sym_exprs=out_sym)

        # Elementwise add / sub / mul / div / scalar scale
        if func in (torch.add, torch.Tensor.add, torch.Tensor.__add__, torch.Tensor.__radd__):
            a, b = args[0], args[1]
            alpha = float(kwargs.get("alpha", 1.0))
            if isinstance(a, _TracedTensor) and isinstance(b, _TracedTensor):
                op_name = "residual_add" if alpha != 1.0 else "add"
                attrs = {"alpha": alpha} if alpha != 1.0 else None
                out_sym = _broadcast_sym(builder.get_sym_exprs(a.kiri_tid), builder.get_sym_exprs(b.kiri_tid))
                return builder.emit_op(op_name, [a.kiri_tid, b.kiri_tid], raw_out, attrs=attrs, sym_exprs=out_sym)

        if func in (torch.sub, torch.Tensor.sub, torch.Tensor.__sub__):
            a, b = args[0], args[1]
            alpha = float(kwargs.get("alpha", 1.0))
            if isinstance(a, _TracedTensor) and isinstance(b, _TracedTensor):
                out_sym = _broadcast_sym(builder.get_sym_exprs(a.kiri_tid), builder.get_sym_exprs(b.kiri_tid))
                if alpha == 1.0:
                    return builder.emit_op("sub", [a.kiri_tid, b.kiri_tid], raw_out, sym_exprs=out_sym)
                return builder.emit_op(
                    "residual_add", [a.kiri_tid, b.kiri_tid], raw_out, attrs={"alpha": -alpha}, sym_exprs=out_sym
                )

        if func in (torch.mul, torch.Tensor.mul, torch.Tensor.__mul__, torch.Tensor.__rmul__):
            a, b = args[0], args[1]
            if isinstance(a, _TracedTensor) and isinstance(b, _TracedTensor):
                out_sym = _broadcast_sym(builder.get_sym_exprs(a.kiri_tid), builder.get_sym_exprs(b.kiri_tid))
                return builder.emit_op("mul", [a.kiri_tid, b.kiri_tid], raw_out, sym_exprs=out_sym)
            if isinstance(a, _TracedTensor) and isinstance(b, (int, float)):
                return builder.emit_op(
                    "scale",
                    [a.kiri_tid],
                    raw_out,
                    attrs={"alpha": float(b)},
                    sym_exprs=builder.get_sym_exprs(a.kiri_tid),
                )
            if isinstance(b, _TracedTensor) and isinstance(a, (int, float)):
                return builder.emit_op(
                    "scale",
                    [b.kiri_tid],
                    raw_out,
                    attrs={"alpha": float(a)},
                    sym_exprs=builder.get_sym_exprs(b.kiri_tid),
                )

        if func in (torch.div, torch.true_divide, torch.Tensor.div, torch.Tensor.__truediv__):
            a, b = args[0], args[1]
            if isinstance(a, _TracedTensor) and isinstance(b, _TracedTensor):
                out_sym = _broadcast_sym(builder.get_sym_exprs(a.kiri_tid), builder.get_sym_exprs(b.kiri_tid))
                return builder.emit_op("div", [a.kiri_tid, b.kiri_tid], raw_out, sym_exprs=out_sym)
            if isinstance(a, _TracedTensor) and isinstance(b, (int, float)) and float(b) != 0.0:
                return builder.emit_op(
                    "scale",
                    [a.kiri_tid],
                    raw_out,
                    attrs={"alpha": 1.0 / float(b)},
                    sym_exprs=builder.get_sym_exprs(a.kiri_tid),
                )

        # Indexing & conditional ops (`gather`, `where`)
        if func in (torch.gather, torch.Tensor.gather) and isinstance(args[0], _TracedTensor):
            dim_arg = kwargs.get("dim", args[1] if len(args) > 1 else None)
            idx_arg = kwargs.get("index", args[2] if len(args) > 2 else None)
            if dim_arg is not None and isinstance(idx_arg, _TracedTensor):
                ax = int(dim_arg) % args[0]._raw.ndim
                in_dt = builder.tensors[args[0].kiri_tid]["dtype"]
                return builder.emit_op(
                    "gather",
                    [args[0].kiri_tid, idx_arg.kiri_tid],
                    raw_out,
                    attrs={"axis": ax, "mode": "torch"},
                    dtype_override=in_dt,
                    sym_exprs=builder.get_sym_exprs(idx_arg.kiri_tid),
                )

        if func is torch.where and len(args) >= 3:
            cond, x_t, y_t = args[0], args[1], args[2]
            if isinstance(cond, _TracedTensor) and isinstance(x_t, _TracedTensor) and isinstance(y_t, _TracedTensor):
                out_dt = builder.tensors[x_t.kiri_tid]["dtype"]
                out_sym = _broadcast_sym(
                    _broadcast_sym(builder.get_sym_exprs(cond.kiri_tid), builder.get_sym_exprs(x_t.kiri_tid)),
                    builder.get_sym_exprs(y_t.kiri_tid),
                )
                return builder.emit_op(
                    "where",
                    [cond.kiri_tid, x_t.kiri_tid, y_t.kiri_tid],
                    raw_out,
                    dtype_override=out_dt,
                    sym_exprs=out_sym,
                )

        # Reductions (`reduce_sum`, `reduce_mean`, `argmax`)
        if func in (torch.sum, torch.Tensor.sum, torch.mean, torch.Tensor.mean) and isinstance(args[0], _TracedTensor):
            op_name = "reduce_sum" if func in (torch.sum, torch.Tensor.sum) else "reduce_mean"
            x_t = args[0]
            nd = x_t._raw.ndim
            dim_arg = kwargs.get("dim", args[1] if len(args) > 1 and not isinstance(args[1], torch.dtype) else None)
            keepdim = bool(kwargs.get("keepdim", args[2] if len(args) > 2 and isinstance(args[2], bool) else False))
            if dim_arg is None:
                axes = list(range(nd))
            elif isinstance(dim_arg, (tuple, list)):
                axes = [int(d) % nd for d in dim_arg]
            else:
                axes = [int(dim_arg) % nd]
            # Chain from highest axis to lowest so lower axis indices remain valid
            cur_t = x_t
            cur_raw = x_t._raw
            for ax in sorted(set(axes), reverse=True):
                step_raw = cur_raw.sum(dim=ax, keepdim=keepdim) if op_name == "reduce_sum" else cur_raw.mean(dim=ax, keepdim=keepdim)
                step_sym = list(builder.get_sym_exprs(cur_t.kiri_tid))
                if keepdim:
                    step_sym[ax] = 1
                else:
                    step_sym.pop(ax)
                cur_t = builder.emit_op(
                    op_name,
                    [cur_t.kiri_tid],
                    step_raw,
                    attrs={"axis": int(ax), "keepdim": keepdim},
                    sym_exprs=step_sym,
                )
                cur_raw = step_raw
            return cur_t

        if func in (torch.argmax, torch.Tensor.argmax) and isinstance(args[0], _TracedTensor):
            x_t = args[0]
            dim_arg = kwargs.get("dim", args[1] if len(args) > 1 else None)
            keepdim = bool(kwargs.get("keepdim", args[2] if len(args) > 2 else False))
            if dim_arg is None:
                cur_t = x_t
                if x_t._raw.ndim > 1:
                    flat_raw = x_t._raw.reshape(-1)
                    out_sym_flat, shape_attr = builder._infer_reshape_sym_and_attr(
                        x_t.kiri_tid, tuple(int(d) for d in x_t._raw.shape), (int(flat_raw.numel()),)
                    )
                    cur_t = builder.emit_op(
                        "reshape",
                        [x_t.kiri_tid],
                        flat_raw,
                        attrs={"shape": shape_attr} if shape_attr is not None else {"shape": [-1]},
                        sym_exprs=out_sym_flat,
                    )
                out_sym = [1] if keepdim else []
                return builder.emit_op(
                    "argmax",
                    [cur_t.kiri_tid],
                    raw_out,
                    attrs={"axis": 0, "keepdim": keepdim},
                    dtype_override="i64",
                    sym_exprs=out_sym,
                )
            ax = int(dim_arg) % x_t._raw.ndim
            out_sym = list(builder.get_sym_exprs(x_t.kiri_tid))
            if keepdim:
                out_sym[ax] = 1
            else:
                out_sym.pop(ax)
            return builder.emit_op(
                "argmax",
                [x_t.kiri_tid],
                raw_out,
                attrs={"axis": ax, "keepdim": keepdim},
                dtype_override="i64",
                sym_exprs=out_sym,
            )

        # Shape / layout ops
        if func in (
            torch.reshape,
            torch.Tensor.reshape,
            torch.Tensor.view,
            torch.unsqueeze,
            torch.Tensor.unsqueeze,
            torch.squeeze,
            torch.Tensor.squeeze,
            torch.flatten,
            torch.Tensor.flatten,
        ) and isinstance(args[0], _TracedTensor):
            out_sym, shape_attr = builder._infer_reshape_sym_and_attr(
                args[0].kiri_tid, tuple(int(d) for d in args[0]._raw.shape), tuple(int(d) for d in raw_out.shape)
            )
            attrs = {"shape": shape_attr} if shape_attr is not None else None
            return builder.emit_op("reshape", [args[0].kiri_tid], raw_out, attrs=attrs, sym_exprs=out_sym)

        if func in (torch.transpose, torch.Tensor.transpose) and isinstance(args[0], _TracedTensor):
            nd = args[0]._raw.ndim
            d0 = int(args[1]) % nd
            d1 = int(args[2]) % nd
            perm = list(range(nd))
            perm[d0], perm[d1] = perm[d1], perm[d0]
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            out_sym = [in_sym[p] for p in perm]
            return builder.emit_op("transpose", [args[0].kiri_tid], raw_out, attrs={"perm": perm}, sym_exprs=out_sym)

        if func in (torch.permute, torch.Tensor.permute) and isinstance(args[0], _TracedTensor):
            nd = args[0]._raw.ndim
            dims = args[1] if (len(args) == 2 and isinstance(args[1], (tuple, list))) else args[1:]
            perm = [int(d) % nd for d in dims]
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            out_sym = [in_sym[p] for p in perm]
            return builder.emit_op("transpose", [args[0].kiri_tid], raw_out, attrs={"perm": perm}, sym_exprs=out_sym)

        if func in (torch.cat, torch.concat) and isinstance(args[0], (list, tuple)):
            t_list = args[0]
            if all(isinstance(x, _TracedTensor) for x in t_list):
                ax = int(kwargs.get("dim", args[1] if len(args) > 1 else 0))
                nd = t_list[0]._raw.ndim
                ax_norm = ax % nd
                out_sym = list(builder.get_sym_exprs(t_list[0].kiri_tid))
                cat_dims = [builder.get_sym_exprs(x.kiri_tid)[ax_norm] for x in t_list]
                if all(isinstance(d, int) for d in cat_dims):
                    out_sym[ax_norm] = sum(int(d) for d in cat_dims)
                else:
                    out_sym[ax_norm] = "(" + "+".join(str(d) for d in cat_dims) + ")"
                return builder.emit_op(
                    "concat", [x.kiri_tid for x in t_list], raw_out, attrs={"axis": ax_norm}, sym_exprs=out_sym
                )

        if func in (torch.chunk, torch.Tensor.chunk, torch.split, torch.Tensor.split) and isinstance(args[0], _TracedTensor):
            if isinstance(raw_out, (tuple, list)):
                x_t = args[0]
                nd = x_t._raw.ndim
                ax = int(kwargs.get("dim", args[2] if len(args) > 2 else 0)) % nd
                in_sym = builder.get_sym_exprs(x_t.kiri_tid)
                traced_parts: List[_TracedTensor] = []
                offset = 0
                for part in raw_out:
                    sz = int(part.shape[ax])
                    p_sym = list(in_sym)
                    p_sym[ax] = sz
                    traced_parts.append(
                        builder.emit_op(
                            "slice",
                            [x_t.kiri_tid],
                            part,
                            attrs={"axis": ax, "start": offset, "end": offset + sz},
                            sym_exprs=p_sym,
                        )
                    )
                    offset += sz
                return tuple(traced_parts)

        if func is torch.Tensor.__getitem__ and isinstance(args[0], _TracedTensor):
            key = args[1]
            x_raw = args[0]._raw
            if isinstance(key, slice):
                key = (key,)
            if isinstance(key, tuple):
                expanded: List[Any] = []
                for k in key:
                    if k is Ellipsis:
                        n_missing = x_raw.ndim - (len(key) - 1)
                        expanded.extend([slice(None)] * max(0, n_missing))
                    else:
                        expanded.append(k)
                while len(expanded) < x_raw.ndim:
                    expanded.append(slice(None))
                slice_axes = [
                    (ax, s)
                    for ax, s in enumerate(expanded)
                    if isinstance(s, slice) and (s.start is not None or s.stop is not None) and (s.step in (None, 1))
                ]
                if len(slice_axes) == 1 and all(isinstance(s, slice) and s.step in (None, 1) for s in expanded):
                    ax, sl = slice_axes[0]
                    dim_sz = int(x_raw.shape[ax])
                    st_val, en_val, _ = sl.indices(dim_sz)
                    in_sym = builder.get_sym_exprs(args[0].kiri_tid)
                    out_sym = list(in_sym)
                    raw_start = 0 if sl.start is None else int(sl.start)
                    slice_attrs: Dict[str, Any] = {"axis": ax, "start": raw_start}
                    if sl.stop is not None:
                        slice_attrs["end"] = int(sl.stop)

                    if not isinstance(in_sym[ax], str):
                        out_sym[ax] = int(en_val - st_val)
                    else:
                        if sl.start is not None and sl.start < 0 and sl.stop is None:
                            out_sym[ax] = int(-sl.start) if dim_sz >= -sl.start else int(en_val - st_val)
                        elif sl.start is not None and sl.start < 0 and sl.stop is not None and sl.stop < 0:
                            out_sym[ax] = max(0, int(sl.stop) - int(sl.start))
                        elif (sl.start is None or sl.start >= 0) and sl.stop is not None and sl.stop >= 0:
                            out_sym[ax] = max(0, int(sl.stop) - raw_start)
                        elif raw_start == 0 and sl.stop is None:
                            out_sym[ax] = in_sym[ax]
                        elif raw_start > 0 and sl.stop is None:
                            out_sym[ax] = f"({in_sym[ax]}-{raw_start})"
                        elif raw_start == 0 and sl.stop is not None and sl.stop < 0:
                            out_sym[ax] = f"({in_sym[ax]}-{-int(sl.stop)})"
                        elif raw_start > 0 and sl.stop is not None and sl.stop < 0:
                            out_sym[ax] = f"({in_sym[ax]}-{raw_start + (-int(sl.stop))})"
                        else:
                            out_sym[ax] = int(en_val - st_val)

                    return builder.emit_op(
                        "slice",
                        [args[0].kiri_tid],
                        raw_out,
                        attrs=slice_attrs,
                        sym_exprs=out_sym,
                    )

        # Explicit dtype casts (`half`, `float`, `bfloat16`, `to(dtype=...)`)
        if func in (torch.Tensor.half, torch.Tensor.float, torch.Tensor.bfloat16, torch.Tensor.to) and isinstance(
            args[0], _TracedTensor
        ):
            in_t = args[0]
            cur_dt = builder.tensors[in_t.kiri_tid]["dtype"]
            # Determine if an explicit floating dtype cast was requested
            req_dtype: Optional[torch.dtype] = None
            if func is torch.Tensor.half:
                req_dtype = torch.float16
            elif func is torch.Tensor.float:
                req_dtype = torch.float32
            elif func is torch.Tensor.bfloat16:
                req_dtype = torch.bfloat16
            elif func is torch.Tensor.to:
                if "dtype" in kwargs and isinstance(kwargs["dtype"], torch.dtype):
                    req_dtype = kwargs["dtype"]
                else:
                    for a in args[1:]:
                        if isinstance(a, torch.dtype):
                            req_dtype = a
                            break
                        if isinstance(a, torch.Tensor):
                            req_dtype = a.dtype
                            break

            if req_dtype is not None and req_dtype.is_floating_point:
                target_ir = _explicit_ir_dtype(req_dtype)
                if target_ir != cur_dt and target_ir in ("f32", "f16", "bf16"):
                    return builder.emit_op(
                        "cast",
                        [in_t.kiri_tid],
                        raw_out,
                        attrs={"to": target_ir},
                        dtype_override=target_ir,
                        sym_exprs=builder.get_sym_exprs(in_t.kiri_tid),
                    )
            return builder.wrap(raw_out, in_t.kiri_tid)

        # Transparent no-ops that preserve tensor identity
        if func in (torch.Tensor.contiguous, torch.Tensor.detach) and isinstance(args[0], _TracedTensor):
            return builder.wrap(raw_out, args[0].kiri_tid)

        return raw_out


def _fold_conv_batch_norm(builder: _GraphBuilder) -> int:
    """Export-Time `Conv1d`/`Conv2d` + `BatchNorm` Algebraic Folding Pass.

    When a `conv1d` or `conv2d` output feeds directly and exclusively into a
    `batch_norm` op (and is not a graph input/output), folds
    `(gamma / sqrt(var + eps), beta - mean * gamma / sqrt(var + eps))` into the
    convolution's weight and bias tensors and eliminates the `batch_norm` op.
    """
    consumer_count: Dict[int, int] = {}
    producer_idx: Dict[int, int] = {}
    for idx, op in enumerate(builder.ops):
        for tid in op.get("inputs", ()):
            consumer_count[int(tid)] = consumer_count.get(int(tid), 0) + 1
        for tid in op.get("outputs", ()):
            producer_idx[int(tid)] = idx

    pinned_io = set(int(t) for t in builder.inputs) | set(int(t) for t in builder.outputs)
    removed_op_indices: set[int] = set()
    folded_count = 0

    for bn_idx, bn_op in enumerate(builder.ops):
        if bn_op.get("op") != "batch_norm":
            continue
        bn_inputs = bn_op.get("inputs") or []
        bn_outputs = bn_op.get("outputs") or []
        if len(bn_inputs) != 1 or len(bn_outputs) != 1:
            continue
        mid_tid = int(bn_inputs[0])
        if mid_tid in pinned_io or consumer_count.get(mid_tid, 0) != 1:
            continue

        conv_idx = producer_idx.get(mid_tid)
        if conv_idx is None or conv_idx in removed_op_indices:
            continue
        conv_op = builder.ops[conv_idx]
        if conv_op.get("op") not in ("conv1d", "conv2d"):
            continue

        conv_w = conv_op.get("weights") or {}
        bn_w = bn_op.get("weights") or {}
        if "weight" not in conv_w or "running_mean" not in bn_w or "running_var" not in bn_w:
            continue
        if (
            conv_w["weight"] not in builder.weights
            or bn_w["running_mean"] not in builder.weights
            or bn_w["running_var"] not in builder.weights
        ):
            continue

        w_conv = builder.weights[conv_w["weight"]].detach().to(torch.float64)
        c_out = int(w_conv.shape[0])
        b_conv = (
            builder.weights[conv_w["bias"]].detach().to(torch.float64)
            if ("bias" in conv_w and conv_w["bias"] in builder.weights)
            else torch.zeros(c_out, dtype=torch.float64)
        )
        mean = builder.weights[bn_w["running_mean"]].detach().to(torch.float64)
        var = builder.weights[bn_w["running_var"]].detach().to(torch.float64)
        eps = float((bn_op.get("attrs") or {}).get("eps", 1e-5))
        gamma = (
            builder.weights[bn_w["weight"]].detach().to(torch.float64)
            if ("weight" in bn_w and bn_w["weight"] in builder.weights)
            else torch.ones(c_out, dtype=torch.float64)
        )
        beta = (
            builder.weights[bn_w["bias"]].detach().to(torch.float64)
            if ("bias" in bn_w and bn_w["bias"] in builder.weights)
            else torch.zeros(c_out, dtype=torch.float64)
        )

        scale = gamma * torch.rsqrt(var + eps)
        view_shape = [c_out] + [1] * (w_conv.ndim - 1)
        w_folded = (w_conv * scale.view(*view_shape)).to(torch.float32).contiguous()
        b_folded = ((b_conv - mean) * scale + beta).to(torch.float32).contiguous()

        base_w_key = conv_w["weight"]
        new_w_key = builder.add_unique_weight(f"{base_w_key}_bn_folded", w_folded, force_f32=True)
        new_b_key = builder.add_unique_weight(f"{base_w_key}_bn_folded_bias", b_folded, force_f32=True)

        conv_op.setdefault("weights", {})["weight"] = new_w_key
        conv_op["weights"]["bias"] = new_b_key
        conv_op["outputs"] = list(bn_outputs)
        removed_op_indices.add(bn_idx)
        folded_count += 1

    if not removed_op_indices:
        return 0

    builder.ops = [op for idx, op in enumerate(builder.ops) if idx not in removed_op_indices]

    # Compact tensor table to remove folded intermediate tensors and keep sequential IDs.
    used_tids: set[int] = set(int(t) for t in builder.inputs) | set(int(t) for t in builder.outputs)
    for op in builder.ops:
        for tid in op.get("inputs", ()):
            used_tids.add(int(tid))
        for tid in op.get("outputs", ()):
            used_tids.add(int(tid))

    old_to_new: Dict[int, int] = {}
    new_tensors: List[Dict[str, Any]] = []
    new_sym_exprs: List[List[SymDim]] = []
    for old_idx, td in enumerate(builder.tensors):
        old_id = int(td["id"])
        if old_id not in used_tids:
            continue
        new_id = len(new_tensors)
        old_to_new[old_id] = new_id
        td["id"] = new_id
        new_tensors.append(td)
        new_sym_exprs.append(builder._sym_exprs[old_idx])

    builder.tensors = new_tensors
    builder._sym_exprs = new_sym_exprs
    builder.inputs = [old_to_new[int(t)] for t in builder.inputs]
    builder.outputs = [old_to_new[int(t)] for t in builder.outputs]
    for op in builder.ops:
        op["inputs"] = [old_to_new[int(t)] for t in op.get("inputs", ())]
        op["outputs"] = [old_to_new[int(t)] for t in op.get("outputs", ())]

    if not builder._is_shared_weights:
        referenced = {wkey for op in builder.ops for wkey in (op.get("weights") or {}).values()}
        builder.weights = {k: v for k, v in builder.weights.items() if k in referenced}
    return folded_count


def _fuse_shared_fwht(builder: _GraphBuilder) -> int:
    """Shared-FWHT Graph Fusion Pass.

    When 2+ `e8_linear` ops share the exact same input tensor ID AND identical
    `(fwht_signs_bytes, fwht_block_size)`, insert ONE `shared_fwht` op before the
    first consumer and mark all downstream `e8_linear` ops with `pre_rotated=True`.
    """
    groups: Dict[Tuple[int, int, str], List[int]] = {}
    sign_key_for_group: Dict[Tuple[int, int, str], str] = {}

    for idx, op in enumerate(builder.ops):
        if op.get("op") != "e8_linear":
            continue
        attrs = op.get("attrs") or {}
        weights = op.get("weights") or {}
        if attrs.get("pre_rotated", False):
            continue
        sign_key = weights.get("fwht_signs")
        if not sign_key or sign_key not in builder.weights:
            continue
        if "lrq_v" in weights or "lrq_u" in weights:
            continue
        bs = int(attrs.get("fwht_block_size", 0))
        if bs <= 0:
            continue
        in_tid = int(op["inputs"][0])
        signs_bytes = builder.weights[sign_key].detach().cpu().contiguous().numpy().tobytes()
        digest = hashlib.sha256(signs_bytes).hexdigest()
        gkey = (in_tid, bs, digest)
        groups.setdefault(gkey, []).append(idx)
        sign_key_for_group.setdefault(gkey, sign_key)

    insertions: Dict[int, List[Dict[str, Any]]] = {}
    fused_count = 0

    for gkey, op_indices in groups.items():
        if len(op_indices) < 2:
            continue
        in_tid, bs, _digest = gkey
        in_td = builder.tensors[in_tid]
        k_dim = int(in_td["shape"][-1])
        n_head = (k_dim // bs) * bs
        if n_head <= 0:
            continue

        rot_tid = len(builder.tensors)
        rot_td: Dict[str, Any] = {
            "id": rot_tid,
            "name": f"{in_td['name']}_fwht_{fused_count}",
            "dtype": in_td["dtype"],
            "shape": list(in_td["shape"]),
            "arena_offset": -1,
            "bytes": int(in_td["bytes"]),
        }
        if "sym_shape" in in_td:
            rot_td["sym_shape"] = list(in_td["sym_shape"])
        builder.tensors.append(rot_td)
        builder._sym_exprs.append(builder.get_sym_exprs(in_tid))

        shared_op: Dict[str, Any] = {
            "op": "shared_fwht",
            "inputs": [in_tid],
            "outputs": [rot_tid],
            "weights": {"fwht_signs": sign_key_for_group[gkey]},
            "attrs": {
                "block_size": int(bs),
                "n_head": int(n_head),
                "inverse": False,
            },
        }
        first_idx = min(op_indices)
        insertions.setdefault(first_idx, []).append(shared_op)

        for oi in op_indices:
            op = builder.ops[oi]
            op["inputs"][0] = rot_tid
            op.setdefault("attrs", {})["pre_rotated"] = True
            op.get("weights", {}).pop("fwht_signs", None)

        fused_count += 1

    if insertions:
        new_ops: List[Dict[str, Any]] = []
        for idx, op in enumerate(builder.ops):
            if idx in insertions:
                new_ops.extend(insertions[idx])
            new_ops.append(op)
        builder.ops = new_ops

        if not builder._is_shared_weights:
            referenced = {wkey for op in builder.ops for wkey in (op.get("weights") or {}).values()}
            builder.weights = {k: v for k, v in builder.weights.items() if k in referenced}

    return fused_count


def _build_function_graph(
    model: nn.Module,
    example_inputs: Union[torch.Tensor, Sequence[torch.Tensor]],
    *,
    name: str = "model",
    input_names: Optional[Sequence[str]] = None,
    output_names: Optional[Sequence[str]] = None,
    dynamic_axes: Optional[Mapping[str, Mapping[int, str]]] = None,
    max_dims: Optional[Mapping[str, int]] = None,
    activation_dtype: str = "f32",
    fold_bn: bool = True,
    align: int = 64,
    preferred_backend: Optional[str] = None,
    weight_prefix: str = "",
    shared_weights: Optional[Dict[str, torch.Tensor]] = None,
    shared_weight_dedup: Optional[Dict[Tuple[int, str, Tuple[int, ...]], str]] = None,
    shared_fwht_sign_keys: Optional[Dict[Tuple[int, int], str]] = None,
    shared_dedup_refs: Optional[List[torch.Tensor]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, torch.Tensor]]:
    """Trace, optimize, and static-arena plan a single PyTorch function into KIRI Graph IR v1."""
    act_dt = str(activation_dtype).lower()
    if act_dt not in ("f32", "f16"):
        raise ValueError(f"Unsupported activation_dtype={activation_dtype!r}; expected 'f32' or 'f16'")
    if preferred_backend is not None and preferred_backend not in ("auto", "webgpu", "cpu"):
        raise ValueError(
            f"Unsupported preferred_backend={preferred_backend!r}; expected 'auto', 'webgpu', or 'cpu'"
        )

    was_training = model.training
    model.eval()

    if isinstance(example_inputs, torch.Tensor):
        in_tensors = [example_inputs]
    else:
        in_tensors = list(example_inputs)

    resolved_in_names: List[str] = []
    dyn_map: Dict[str, Dict[int, str]] = {}
    if dynamic_axes:
        for k, axes_spec in dynamic_axes.items():
            dyn_map[str(k)] = {int(ax): str(sym) for ax, sym in axes_spec.items()}

    for idx in range(len(in_tensors)):
        if input_names and idx < len(input_names):
            resolved_in_names.append(str(input_names[idx]))
        elif len(in_tensors) == 1 and len(dyn_map) == 1:
            resolved_in_names.append(next(iter(dyn_map.keys())))
        else:
            resolved_in_names.append(f"input_{idx}")

    resolved_max_dims: Dict[str, int] = {str(k): int(v) for k, v in (max_dims or {}).items()}
    for idx, t in enumerate(in_tensors):
        in_name = resolved_in_names[idx]
        axes_spec = dyn_map.get(in_name, {})
        for ax, sym in axes_spec.items():
            ax_norm = ax % t.ndim
            cur_d = int(t.shape[ax_norm])
            if sym not in resolved_max_dims:
                resolved_max_dims[sym] = cur_d
            elif cur_d > resolved_max_dims[sym]:
                resolved_max_dims[sym] = cur_d

    builder = _GraphBuilder(
        name=name,
        activation_dtype=act_dt,
        max_dims=resolved_max_dims,
        weight_prefix=weight_prefix,
        shared_weights=shared_weights,
        shared_weight_dedup=shared_weight_dedup,
        shared_fwht_sign_keys=shared_fwht_sign_keys,
        shared_dedup_refs=shared_dedup_refs,
    )
    traced_inputs: List[_TracedTensor] = []
    for idx, t in enumerate(in_tensors):
        in_name = resolved_in_names[idx]
        t_det = t.detach()
        axes_spec = dyn_map.get(in_name, {})
        in_sym: List[SymDim] = [int(d) for d in t_det.shape]
        for ax, sym in axes_spec.items():
            in_sym[ax % t_det.ndim] = sym

        # External floating inputs stay FP32 (matching kiri_session_set_input_f32)
        in_ir_dt = _explicit_ir_dtype(t_det.dtype) if not t_det.dtype.is_floating_point else "f32"
        tid = builder.alloc_tensor(t_det, name=in_name, dtype_override=in_ir_dt, sym_exprs=in_sym)
        builder.inputs.append(tid)

        if act_dt == "f16" and in_ir_dt == "f32":
            casted = builder.emit_op(
                "cast",
                [tid],
                t_det,
                attrs={"to": "f16"},
                out_name=f"{in_name}_f16",
                dtype_override="f16",
                sym_exprs=in_sym,
            )
            traced_inputs.append(casted)
        else:
            traced_inputs.append(builder.wrap(t_det, tid))

    saved_kv_states: List[Tuple[Any, Optional[torch.Tensor], int]] = []
    for mod in model.modules():
        if _is_kv_cache_update(mod):
            prev_c = getattr(mod, "_cache", None)
            prev_p = int(getattr(mod, "_pos", 0))
            saved_kv_states.append((mod, prev_c.clone() if prev_c is not None else None, prev_p))

    patched: List[Tuple[nn.Module, Callable[..., Any]]] = []
    for mod_name, mod in model.named_modules():
        if not _is_leaf_module(mod):
            continue
        prefix = mod_name or mod.__class__.__name__.lower()
        orig_forward = mod.forward

        def _make_wrapped(m: nn.Module, orig_fn: Callable[..., Any], pfx: str) -> Callable[..., Any]:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                if builder.paused:
                    return orig_fn(*args, **kwargs)
                raw_args = _unwrap(args)
                raw_kwargs = _unwrap(kwargs)
                builder._pause_depth += 1
                try:
                    out_raw = orig_fn(*raw_args, **raw_kwargs)
                finally:
                    builder._pause_depth -= 1
                return builder._emit_leaf_module(m, args, kwargs, pfx, out_raw)

            return _wrapped

        mod.forward = _make_wrapped(mod, orig_forward, prefix)  # type: ignore[method-assign]
        patched.append((mod, orig_forward))

    try:
        with torch.no_grad():
            raw_outputs = model(*traced_inputs)
    finally:
        for mod, orig_forward in patched:
            mod.forward = orig_forward  # type: ignore[method-assign]
        for kv_mod, prev_cache, prev_pos in saved_kv_states:
            kv_mod._cache = prev_cache
            kv_mod._pos = prev_pos
        if was_training:
            model.train()

    if isinstance(raw_outputs, _TracedTensor):
        out_list = [raw_outputs]
    elif isinstance(raw_outputs, (tuple, list)):
        out_list = [o for o in raw_outputs if isinstance(o, _TracedTensor)]
    else:
        raise RuntimeError(
            f"export_kiri_graph expected Tensor output(s), got {type(raw_outputs).__name__}"
        )

    if not out_list:
        raise RuntimeError("No traced output tensors were produced during export_kiri_graph")

    for idx, o in enumerate(out_list):
        out_name = str(output_names[idx]) if (output_names and idx < len(output_names)) else f"output_{idx}"
        out_tid = o.kiri_tid
        if act_dt == "f16" and builder.tensors[out_tid]["dtype"] == "f16":
            cast_out = builder.emit_op(
                "cast",
                [out_tid],
                o._raw,
                attrs={"to": "f32"},
                out_name=out_name,
                dtype_override="f32",
                sym_exprs=builder.get_sym_exprs(out_tid),
            )
            out_tid = cast_out.kiri_tid
        elif out_tid in builder.inputs or out_tid in builder.outputs:
            copied = builder.emit_op(
                "scale",
                [out_tid],
                o._raw,
                attrs={"alpha": 1.0},
                out_name=out_name,
                dtype_override=builder.tensors[out_tid]["dtype"],
                sym_exprs=builder.get_sym_exprs(out_tid),
            )
            out_tid = copied.kiri_tid
        else:
            builder.tensors[out_tid]["name"] = out_name
        builder.outputs.append(out_tid)

    # Pass 1: Export-Time Conv + BatchNorm Algebraic Folding
    n_bn_fusions = _fold_conv_batch_norm(builder) if fold_bn else 0

    # Pass 2: Shared-FWHT Graph Fusion
    n_fusions = _fuse_shared_fwht(builder)

    # Pass 3: Exact Static Arena Memory Planning (sized for max_dims & activation_dtype)
    plan = plan_static_arena(
        builder.tensors,
        builder.ops,
        builder.inputs,
        builder.outputs,
        align=align,
    )

    graph_doc: Dict[str, Any] = {
        "format": "kiri_graph_ir",
        "version": 1,
    }
    if preferred_backend is not None:
        graph_doc["preferred_backend"] = str(preferred_backend)
    graph_doc.update(
        {
            "name": builder.name,
            "activation_dtype": act_dt,
            "arena_bytes": int(plan["arena_bytes"]),
            "naive_bytes": int(plan["naive_bytes"]),
            "num_slots": int(plan["num_slots"]),
        }
    )
    if resolved_max_dims:
        graph_doc["max_dims"] = dict(resolved_max_dims)
    graph_doc["inputs"] = list(builder.inputs)
    graph_doc["outputs"] = list(builder.outputs)
    graph_doc["tensors"] = builder.tensors
    graph_doc["ops"] = builder.ops

    stats: Dict[str, Any] = {
        "arena_bytes": int(plan["arena_bytes"]),
        "naive_bytes": int(plan["naive_bytes"]),
        "num_slots": int(plan["num_slots"]),
        "num_ops": len(builder.ops),
        "num_tensors": len(builder.tensors),
        "bn_fusions": int(n_bn_fusions),
        "shared_fwht_fusions": int(n_fusions),
        "activation_dtype": act_dt,
        "max_dims": dict(resolved_max_dims),
    }
    if preferred_backend is not None:
        stats["preferred_backend"] = str(preferred_backend)

    return graph_doc, stats, builder.weights


def export_kiri_graph(
    model: nn.Module,
    example_inputs: Union[torch.Tensor, Sequence[torch.Tensor]],
    out_dir: str | Path,
    *,
    name: str = "model",
    input_names: Optional[Sequence[str]] = None,
    output_names: Optional[Sequence[str]] = None,
    dynamic_axes: Optional[Mapping[str, Mapping[int, str]]] = None,
    max_dims: Optional[Mapping[str, int]] = None,
    activation_dtype: str = "f32",
    fold_bn: bool = True,
    align: int = 64,
) -> Dict[str, Any]:
    """Export a PyTorch `nn.Module` to KIRI Graph IR v1 (`kiri_graph.json` + `model.safetensors`).

    Args:
      model: PyTorch module in inference mode.
      example_inputs: Single input tensor or sequence of input tensors.
      out_dir: Target directory for `kiri_graph.json` and `model.safetensors`.
      name: Graph model name.
      input_names: Optional explicit input names (defaults to `input_0`, ... or keys from `dynamic_axes`).
      output_names: Optional explicit output names (defaults to `output_0`, ...).
      dynamic_axes: Optional mapping `{input_name: {axis_idx: "T", ...}}` declaring dynamic input dims.
      max_dims: Optional mapping `{"T": 64, ...}` sizing static arena buffers for maximum dynamic dims.
      activation_dtype: Intermediate activation dtype (`"f32"` or `"f16"`). When `"f16"`, inserts
        `cast` ops at FP32 I/O boundaries and halves intermediate static arena memory.
      fold_bn: When `True` (default), algebraically folds `Conv1d/Conv2d + BatchNorm1d/BatchNorm2d`
        pairs into the convolution weight and bias tensors and eliminates the `batch_norm` op.
      align: Arena byte alignment (default 64).

    Returns:
      Summary dict with `graph_path`, `weights_path`, `arena_bytes`, `naive_bytes`,
      `num_slots`, `num_ops`, `num_tensors`, `bn_fusions`, `shared_fwht_fusions`,
      `activation_dtype`, `max_dims`, and `graph`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    graph_doc, stats, weights = _build_function_graph(
        model,
        example_inputs,
        name=name,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        max_dims=max_dims,
        activation_dtype=activation_dtype,
        fold_bn=fold_bn,
        align=align,
    )

    graph_path = out_path / "kiri_graph.json"
    weights_path = out_path / "model.safetensors"

    graph_path.write_text(json.dumps(graph_doc, indent=2) + "\n", encoding="utf-8")
    save_file(weights, str(weights_path))

    return {
        "graph_path": graph_path,
        "weights_path": weights_path,
        **stats,
        "graph": graph_doc,
    }


def export_kiri_bundle(
    functions: Mapping[str, Mapping[str, Any]],
    out_dir: Union[str, Path],
    *,
    name: str = "bundle",
    default_function: Optional[str] = None,
    pipeline: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    extra_files: Optional[Mapping[str, Union[bytes, str]]] = None,
) -> Dict[str, Any]:
    """Export multiple PyTorch functions into a single KIRI Graph IR v2 bundle.

    Produces ONE `out_dir/kiri_graph.json` (`version: 2`) containing all static-arena
    function subgraphs and declarative pipeline metadata, plus ONE deduplicated
    `out_dir/model.safetensors` storing shared weight tensors exactly once across
    functions.

    Args:
      functions: Mapping `fn_name -> spec`, where each `spec` dict requires:
        - `model`: `nn.Module`
        - `example_inputs`: `torch.Tensor` or sequence of tensors
        and optionally accepts `input_names`, `output_names`, `dynamic_axes`,
        `max_dims`, `activation_dtype` (`"f32"`), `fold_bn` (`True`),
        `align` (`64`), and `preferred_backend` (`"auto" | "webgpu" | "cpu"`).
      out_dir: Destination directory for `kiri_graph.json`, `model.safetensors`,
        and any `extra_files`.
      name: Bundle name.
      default_function: Primary entry function (defaults to first key in `functions`).
      pipeline: Optional declarative pipeline config dict (`single`, `autoregressive`,
        `tdt_greedy`, `rnnt_greedy`, `streaming_cached`).
      metadata: Optional free-form JSON metadata dict.
      extra_files: Optional mapping `relative_path -> bytes | str` written alongside
        the bundle (e.g. tokenizer vocabulary JSON).

    Returns:
      Summary dict with `graph_path`, `weights_path`, `functions` (per-function stats),
      `total_arena_bytes`, `weight_bytes`, `num_weights`, `default_function`, and `graph`.
    """
    if not functions:
        raise ValueError("export_kiri_bundle requires at least one function entry")

    fn_names = [str(k) for k in functions.keys()]
    resolved_default = str(default_function) if default_function is not None else fn_names[0]
    if resolved_default not in functions:
        raise ValueError(
            f"default_function={resolved_default!r} not found in functions {fn_names}"
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    shared_weights: Dict[str, torch.Tensor] = {}
    shared_weight_dedup: Dict[Tuple[int, str, Tuple[int, ...]], str] = {}
    shared_fwht_sign_keys: Dict[Tuple[int, int], str] = {}
    shared_dedup_refs: List[torch.Tensor] = []

    fn_docs: Dict[str, Dict[str, Any]] = {}
    fn_stats: Dict[str, Dict[str, Any]] = {}
    total_arena_bytes = 0

    for fn_name, spec in functions.items():
        fn_key = str(fn_name)
        if "model" not in spec or "example_inputs" not in spec:
            raise ValueError(
                f"Function spec for {fn_key!r} must include 'model' and 'example_inputs'"
            )
        pref_backend = str(spec.get("preferred_backend", "auto")).lower()
        graph_doc, stats, _ = _build_function_graph(
            spec["model"],
            spec["example_inputs"],
            name=fn_key,
            input_names=spec.get("input_names"),
            output_names=spec.get("output_names"),
            dynamic_axes=spec.get("dynamic_axes"),
            max_dims=spec.get("max_dims"),
            activation_dtype=str(spec.get("activation_dtype", "f32")),
            fold_bn=bool(spec.get("fold_bn", True)),
            align=int(spec.get("align", 64)),
            preferred_backend=pref_backend,
            weight_prefix=f"{fn_key}.",
            shared_weights=shared_weights,
            shared_weight_dedup=shared_weight_dedup,
            shared_fwht_sign_keys=shared_fwht_sign_keys,
            shared_dedup_refs=shared_dedup_refs,
        )
        fn_docs[fn_key] = graph_doc
        fn_stats[fn_key] = stats
        total_arena_bytes += int(stats["arena_bytes"])

    # Prune any weights dropped by Conv-BN folding or Shared-FWHT fusion across all functions.
    referenced_keys = {
        wkey
        for fn_doc in fn_docs.values()
        for op in fn_doc.get("ops", ())
        for wkey in (op.get("weights") or {}).values()
    }
    final_weights = {k: v for k, v in shared_weights.items() if k in referenced_keys}

    resolved_pipeline = (
        dict(pipeline)
        if pipeline is not None
        else {"type": "single", "function": resolved_default}
    )

    bundle_doc: Dict[str, Any] = {
        "format": "kiri_graph_ir",
        "version": 2,
        "name": str(name),
        "default_function": resolved_default,
        "functions": fn_docs,
        "pipeline": resolved_pipeline,
        "metadata": dict(metadata) if metadata is not None else {},
    }

    graph_path = out_path / "kiri_graph.json"
    weights_path = out_path / "model.safetensors"

    graph_path.write_text(json.dumps(bundle_doc, indent=2) + "\n", encoding="utf-8")
    save_file(final_weights, str(weights_path))

    written_extra: Dict[str, Path] = {}
    if extra_files:
        root_resolved = out_path.resolve()
        for rel_name, content in extra_files.items():
            target = (out_path / str(rel_name)).resolve()
            if not str(target).startswith(str(root_resolved)):
                raise ValueError(f"extra_files path escapes out_dir: {rel_name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, (bytes, bytearray, memoryview)):
                target.write_bytes(bytes(content))
            else:
                target.write_text(str(content), encoding="utf-8")
            written_extra[str(rel_name)] = target

    result: Dict[str, Any] = {
        "graph_path": graph_path,
        "weights_path": weights_path,
        "functions": fn_stats,
        "total_arena_bytes": int(total_arena_bytes),
        "weight_bytes": int(weights_path.stat().st_size),
        "num_weights": len(final_weights),
        "default_function": resolved_default,
        "graph": bundle_doc,
    }
    if written_extra:
        result["extra_files"] = written_extra
    return result


__all__ = ["export_kiri_graph", "export_kiri_bundle"]
