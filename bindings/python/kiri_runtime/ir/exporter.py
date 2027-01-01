"""KIRI Graph IR Exporter (`kiri_runtime.ir.exporter`).

Traces a PyTorch `nn.Module` (sequential, branching, residual, Transformer, Conformer,
CNN, TTS, or vocoder) containing KIRI inference layers (`SeedVQLinear`, `QuantizedLinear`,
`TrellisVQLinear`, `LRQLinear`, `SharedBasisLinear`, `AffineBypassFFN`, `LICMCachedLinear`,
`QuantizedEmbedding`, `SeedVQEmbedding`, `ZipfMixedEmbedding`,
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
  - `out_dir/kiri_graph.json` (schema matching `core/kiri_graph_ir.hpp`)
  - `out_dir/model.safetensors`
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import weakref
from pathlib import Path, PureWindowsPath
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
from kiri_runtime.layers.lrq import LRQConv1d, LRQLinear, _apply_lrq_branch
from kiri_runtime.layers.ops import ISTFT, STFT, KVCacheUpdate, LengthRegulate, RelShift
from kiri_runtime.layers.quant import QuantizedConv1d, QuantizedEmbedding, QuantizedLinear
from kiri_runtime.layers.rope import RoPE
from kiri_runtime.layers.seed_vq import SeedVQConv1d, SeedVQLinear, _get_fwht_signs_i8
from kiri_runtime.layers.structural import FactorizedLinear, ResidualBypassBlock, SubBlockBypass

# ---------------------------------------------------------------------------
# Duck-Typed Custom Layer Predicates (supports external packages seamlessly)
# ---------------------------------------------------------------------------

def _is_trellis_vq_linear(mod: nn.Module) -> bool:
    return (
        mod.__class__.__name__ == "TrellisVQLinear"
        and hasattr(mod, "codes_packed")
        and hasattr(mod, "scales")
        and hasattr(mod, "spec")
    )


def _is_seed_vq_linear(mod: nn.Module) -> bool:
    if isinstance(mod, SeedVQLinear):
        return True
    return (
        mod.__class__.__name__ == "SeedVQLinear"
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


def _is_seed_vq_embedding(mod: nn.Module) -> bool:
    return (
        mod.__class__.__name__ == "SeedVQEmbedding"
        and hasattr(mod, "codes")
        and hasattr(mod, "scales")
        and hasattr(mod, "spec")
    )


def _is_zipf_mixed_embedding(mod: nn.Module) -> bool:
    return (
        mod.__class__.__name__ == "ZipfMixedEmbedding"
        and hasattr(mod, "row_map")
        and hasattr(mod, "hot_emb")
        and hasattr(mod, "cold_emb")
    )


def _is_snake1d(mod: nn.Module) -> bool:
    return mod.__class__.__name__ == "Snake1d" and hasattr(mod, "alpha")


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


def _is_cross_residual_linear(mod: nn.Module) -> bool:
    return (
        mod.__class__.__name__ == "CrossResidualLinear"
        and hasattr(mod, "base")
        and hasattr(mod, "delta")
        and hasattr(mod, "alpha")
    )


def _is_cross_residual_embedding(mod: nn.Module) -> bool:
    return (
        mod.__class__.__name__ == "CrossResidualEmbedding"
        and hasattr(mod, "base")
        and hasattr(mod, "delta")
        and hasattr(mod, "alpha")
    )


def _is_quantized_low_rank_linear(mod: nn.Module) -> bool:
    return (
        mod.__class__.__name__ == "QuantizedLowRankLinear"
        and hasattr(mod, "u_codes")
        and hasattr(mod, "v_codes")
        and hasattr(mod, "u_scale")
        and hasattr(mod, "v_scale")
    )


def _is_diagonal_adapted_loop_linear(mod: nn.Module) -> bool:
    return (
        mod.__class__.__name__ == "DiagonalAdaptedLoopLinear"
        and hasattr(mod, "base")
        and hasattr(mod, "s_in")
        and hasattr(mod, "s_out")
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
    tc = t.detach().resolve_conj().resolve_neg().cpu().contiguous()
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
    delta = n_fft % 2 if center else n_fft
    if isinstance(in_len, int):
        return (in_len - delta) // hop + 1
    return f"(({in_len}-{delta})//{hop}+1)"


def _istft_len_expr(
    n_frames: SymDim, n_fft: int, hop: int, center: bool, length: Optional[int]
) -> SymDim:
    if length is not None:
        return int(length)
    delta = n_fft % 2 if center else n_fft
    if isinstance(n_frames, int):
        return delta + hop * (n_frames - 1)
    return f"({delta}+({n_frames}-1)*{hop})"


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
        shared_weight_dedup: Optional[Dict[Tuple[Any, ...], str]] = None,
        shared_fwht_sign_keys: Optional[Dict[Tuple[int, int], str]] = None,
        shared_dedup_refs: Optional[List[torch.Tensor]] = None,
    ) -> None:
        if activation_dtype not in ("f32", "f16"):
            raise ValueError(f"Unsupported activation_dtype={activation_dtype!r}; expected 'f32' or 'f16'")
        self.name = str(name)
        self.activation_dtype = str(activation_dtype)
        self._aliases: Dict[int, List[Any]] = {}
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
        self._weight_dedup: Dict[Tuple[Any, ...], str] = (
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

    def _runtime_extent(self, capacity: int) -> str:
        """A data-dependent dimension has an upper bound but no affine expression."""
        self._derived_counter += 1
        label = f"_dyn_{self._derived_counter}"
        self._expr_to_label[label] = label
        self.max_dims[label] = max(1, capacity)
        return label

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
        ref = _TracedTensor(t.detach(), tid, self)
        self._aliases.setdefault(t.untyped_storage().data_ptr(), []).append(weakref.ref(ref))
        return ref

    def inplace_activation(self, x: "_TracedTensor", op: str) -> "_TracedTensor":
        # Functionalize the update and redirect every use of this object. Other
        # live views would also need an inverse view update. Reject that case.
        refs = self._aliases.get(x._raw.untyped_storage().data_ptr(), ())
        if any(r() is not None and r() is not x for r in refs):
            raise NotImplementedError(f"In-place {op} with aliased views cannot be exported")
        result = F.relu(x._raw) if op == "relu" else F.silu(x._raw)
        new = self.emit_op(op, [x.kiri_tid], result, sym_exprs=self.get_sym_exprs(x.kiri_tid))
        x._raw = result
        x.kiri_tid = new.kiri_tid
        self._aliases.setdefault(result.untyped_storage().data_ptr(), []).append(weakref.ref(x))
        return x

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
        # Check tied weights before copying to the host or materializing a contiguous view.
        export_dtype = torch.float32 if force_f32 and tensor.is_floating_point() else tensor.dtype
        dedup_k = (
            tensor.device, tensor.data_ptr(), tensor.dtype, export_dtype,
            tuple(tensor.shape), tuple(tensor.stride()), tensor.is_conj(), tensor.is_neg(),
        )
        if dedup_k in self._weight_dedup:
            return self._weight_dedup[dedup_k]
        final_key = self.add_unique_weight(key, tensor, force_f32=force_f32)
        # Pin source tensor reference so its data_ptr cannot be recycled during export
        self._dedup_refs.append(tensor)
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
        if dtype_override is None and op in ("transpose", "reshape", "slice", "pad", "kv_cache_update", "length_regulate", "gather"):
            dtype_override = self.tensors[inputs[0]]["dtype"]
        if op in ("w4_linear", "w8_linear", "shared_fwht", "e8_linear", "trellis_linear"):
            # The kernel writes the same element width that it reads. Preserve
            # the traced operation's result dtype via an explicit conversion.
            target = dtype_override or _default_ir_dtype(out_tensor.dtype, self.activation_dtype)
            source = self.tensors[inputs[0]]["dtype"]
            if source != target:
                value = self.emit_op(
                    op, inputs, out_tensor, weights=weights, attrs=attrs, dtype_override=source,
                    sym_exprs=sym_exprs, shape_override=shape_override,
                )
                return self.emit_op(
                    "cast", [value.kiri_tid], out_tensor, attrs={"to": target}, out_name=out_name,
                    dtype_override=target, sym_exprs=sym_exprs, shape_override=shape_override,
                )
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

    def _reshape(self, x, result, dims, *, name=None):
        # Known symbols are bound to their input axes by the session. Infer a
        # single derived extent from numel when flattening or splitting axes.
        dynamic = [i for i, d in enumerate(dims) if isinstance(d, str)]
        spec = list(dims)
        if len(dynamic) == 1:
            spec[dynamic[0]] = -1
        attrs = {"shape": spec} if len(dynamic) <= 1 else None
        return self.emit_op("reshape", [x.kiri_tid], result, sym_exprs=dims, attrs=attrs, out_name=name)

    def _swap_axes(self, x, a, b, *, name=None):
        dims = self.get_sym_exprs(x.kiri_tid)
        perm = list(range(len(dims)))
        perm[a], perm[b] = perm[b], perm[a]
        return self.emit_op(
            "transpose", [x.kiri_tid], x._raw.transpose(a, b), attrs={"perm": perm},
            sym_exprs=[dims[i] for i in perm], out_name=name,
        )

    def _emit_glu(self, x, result, dim, *, name=None):
        axis = int(dim) % result.ndim
        swap = axis != result.ndim - 1
        if swap:
            x = self._swap_axes(x, axis, -1)
        dims = self.get_sym_exprs(x.kiri_tid)
        d = dims[-1]
        dims[-1] = f"({d}//2)" if isinstance(d, str) else d // 2
        y = self.emit_op(
            "glu", [x.kiri_tid], result.transpose(axis, -1) if swap else result,
            out_name=None if swap else name, sym_exprs=dims,
        )
        return self._swap_axes(y, axis, -1, name=name) if swap else y

    def _emit_layer_norm(self, x, result, normalized_shape, weight, bias, eps, prefix):
        dims = self.get_sym_exprs(x.kiri_tid)
        n = len(normalized_shape)
        if any(isinstance(d, str) for d in dims[-n:]):
            raise ValueError("LayerNorm normalized_shape must be static")
        flat = dims[:-n] + [math.prod(normalized_shape)]
        if n > 1:
            x = self._reshape(x, x._raw.flatten(-n), flat)
        weights = {
            key: self.add_weight(f"{prefix}.{key}", param.reshape(-1), force_f32=True)
            for key, param in (("weight", weight), ("bias", bias)) if param is not None
        }
        y = self.emit_op(
            "layer_norm", [x.kiri_tid], result.flatten(-n) if n > 1 else result,
            weights=weights, attrs={"eps": float(eps)}, sym_exprs=flat,
            out_name=None if n > 1 else f"{prefix}.out",
        )
        return self._reshape(y, result, dims, name=f"{prefix}.out") if n > 1 else y

    def _infer_reshape_sym_and_attr(
        self,
        in_tid: int,
        in_concrete: Tuple[int, ...],
        out_concrete: Tuple[int, ...],
        preferred_ax: Optional[int] = None,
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

            out_exprs: List[SymDim] = [int(d) for d in out_concrete]
            out_attr: List[int] = [int(d) for d in out_concrete]

            def _try_axis(j: int) -> Optional[SymDim]:
                od_i = int(out_concrete[j])
                if od_i <= 0 or c_dyn <= 0:
                    return None
                rem_prod = 1
                for k, other in enumerate(out_concrete):
                    if k != j:
                        rem_prod *= int(other)
                if od_i == c_dyn and rem_prod == in_static_prod:
                    return sym_e
                if od_i % c_dyn == 0:
                    mult = od_i // c_dyn
                    if rem_prod * mult == in_static_prod:
                        return f"({sym_e}*{mult})" if mult != 1 else sym_e
                if od_i > 1 and c_dyn % od_i == 0:
                    div = c_dyn // od_i
                    if rem_prod == in_static_prod * div:
                        return f"({sym_e}//{div})" if div != 1 else sym_e
                return None

            # 1. Honor explicit `-1` axis from `.reshape(..., -1, ...)` / `.view(...)`
            if preferred_ax is not None and 0 <= preferred_ax < len(out_concrete):
                expr_p = _try_axis(preferred_ax)
                if expr_p is not None:
                    out_exprs[preferred_ax] = expr_p
                    out_attr[preferred_ax] = -1
                    return out_exprs, out_attr

            # 2. Exact match: concrete value == c_dyn AND complementary static product == in_static_prod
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
                matched_ax = di if di in candidates else candidates[0]

            if matched_ax is not None:
                out_exprs[matched_ax] = sym_e
                out_attr[matched_ax] = -1
                return out_exprs, out_attr

            # 3. Fallback: multiple or non-trivial divisor (never match od_i == 1 as divisor of c_dyn > 1)
            fb_candidates: List[Tuple[bool, int, SymDim]] = []
            for j, od in enumerate(out_concrete):
                od_i = int(od)
                if od_i <= 0 or c_dyn <= 0:
                    continue
                rem_prod = 1
                for k, other in enumerate(out_concrete):
                    if k != j:
                        rem_prod *= int(other)
                same_static = j < len(in_exprs) and isinstance(in_exprs[j], int) and int(in_exprs[j]) == od_i
                if od_i % c_dyn == 0:
                    mult = od_i // c_dyn
                    if rem_prod * mult == in_static_prod:
                        fb_candidates.append((same_static, j, f"({sym_e}*{mult})" if mult != 1 else sym_e))
                        continue
                if od_i > 1 and c_dyn % od_i == 0:
                    div = c_dyn // od_i
                    if rem_prod == in_static_prod * div:
                        fb_candidates.append((same_static, j, f"({sym_e}//{div})" if div != 1 else sym_e))
            if fb_candidates:
                # Prefer axes that did NOT preserve an unchanged static dim at the same index
                fb_candidates.sort(key=lambda item: (item[0], item[1]))
                _, best_j, best_expr = fb_candidates[0]
                out_exprs[best_j] = best_expr
                out_attr[best_j] = -1
                return out_exprs, out_attr

        return [int(d) for d in out_concrete], None

    def _emit_linear_like(
        self,
        mod: nn.Module,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        if _is_trellis_vq_linear(mod):
            return self._emit_trellis_vq_linear(mod, x_traced, prefix, out_raw)
        if _is_seed_vq_linear(mod):
            return self._emit_seed_vq_linear(mod, x_traced, prefix, out_raw)
        if _is_quantized_linear(mod):
            return self._emit_quantized_linear(mod, x_traced, prefix, out_raw)
        if _is_lrq_linear(mod):
            return self._emit_lrq_linear(mod, x_traced, prefix, out_raw)
        if _is_quantized_low_rank_linear(mod):
            return self._emit_quantized_low_rank_linear(mod, x_traced, prefix, out_raw)
        if _is_diagonal_adapted_loop_linear(mod):
            return self._emit_diagonal_adapted_loop_linear(mod, x_traced, prefix, out_raw)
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
                attrs={"stride": st, "padding": pd, "dilation": dl, "groups": int(mod.groups), "padding_mode": mod.padding_mode},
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
            h_raw = _apply_lrq_branch(mod.lrq_v, x_t_raw)
            res_t_raw = _apply_lrq_branch(mod.lrq_u, h_raw)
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

        if getattr(mod, "scale_row", None) is not None and mod.scales.dtype == torch.uint8:
            w_map: Dict[str, str] = {
                "codes": self.add_weight(f"{prefix}.codes", mod.codes),
                "scales": self.add_weight(f"{prefix}.scales", mod.scales),
                "scale_row": self.add_weight(f"{prefix}.scale_row", mod.scale_row),
            }
        else:
            scales = mod._effective_scales() if hasattr(mod, "_effective_scales") else mod.scales
            w_map = {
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

    def _emit_trellis_vq_linear(
        self,
        mod: nn.Module,
        x_traced: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        out_sym = self.get_sym_exprs(x_traced.kiri_tid)[:-1] + [int(out_raw.shape[-1])]
        spec = mod.spec
        w_map: Dict[str, str] = {
            "codes": self.add_weight(f"{prefix}.codes", mod.codes_packed),
            "scales": self.add_weight(f"{prefix}.scales", mod.scales),
        }
        if getattr(mod, "scale_row", None) is not None and mod.scales.dtype == torch.uint8:
            w_map["scale_row"] = self.add_weight(f"{prefix}.scale_row", mod.scale_row)
        attrs: Dict[str, Any] = {
            "L": int(spec.L),
            "V": int(spec.V),
            "k_bits": int(spec.k_bits),
            "tile_n": int(spec.tile_n),
            "group_size": int(spec.group_size),
            "codebook_mode": str(spec.codebook_mode),
            "trellis_seed": int(spec.seed) & 0xFFFFFFFF,
            "pre_rotated": False,
            "out_features": int(mod.out_features),
        }
        if spec.use_fwht:
            eff_bs = int(spec.fwht_block_size) if int(spec.fwht_block_size) > 0 else int(mod.in_features)
            if eff_bs in (16, 32, 64, 128, 256, 512, 1024) and int(mod.in_features) % eff_bs == 0:
                w_map["fwht_signs"] = self.add_fwht_signs(mod.in_features, spec.fwht_seed)
                attrs["fwht_block_size"] = eff_bs
            else:
                w_dense = mod.dequantize_weight(dtype=torch.float32)
                dense_map = {"weight": self.add_weight(f"{prefix}.weight", w_dense, force_f32=True)}
                if mod.bias is not None:
                    dense_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
                return self.emit_op(
                    "linear", [x_traced.kiri_tid], out_raw, weights=dense_map, out_name=f"{prefix}.out", sym_exprs=out_sym
                )
        if getattr(mod, "bias", None) is not None:
            w_map["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
        if getattr(mod, "sp_vals", None) is not None and mod.sp_vals.numel() > 0:
            w_map["sp_row_ptr"] = self.add_weight(f"{prefix}.sp_row_ptr", mod.sp_row_ptr)
            w_map["sp_col_idx"] = self.add_weight(f"{prefix}.sp_col_idx", mod.sp_col_idx)
            w_map["sp_vals"] = self.add_weight(f"{prefix}.sp_vals", mod.sp_vals)
        return self.emit_op(
            "trellis_linear",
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
            h_raw = _apply_lrq_branch(mod.lrq_v, x_raw)
            res_raw = _apply_lrq_branch(mod.lrq_u, h_raw)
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

    def _quantized_embedding_params(self, mod: Any, prefix: str) -> Tuple[Dict[str, str], Dict[str, Any]]:
        bits = int(getattr(mod, "bits", 4 if getattr(mod, "qweight_packed", None) is not None else 8))
        attrs = {"group_size": int(getattr(mod, "group_size", mod.embedding_dim))}
        weight = getattr(mod, "qweight_packed", None) if bits == 4 else None
        if weight is None:
            weight = mod.qweight
        key = "qweight_packed" if bits == 4 else "qweight"
        weights = {
            "weight": self.add_weight(f"{prefix}.{key}", weight),
            "scales": self.add_weight(f"{prefix}.scales", mod.scales),
        }
        if bits == 4:
            attrs.update(bits=4, embedding_dim=int(mod.embedding_dim))
        return weights, attrs

    def _seed_vq_embedding_params(self, mod: Any, prefix: str) -> Tuple[Dict[str, str], Dict[str, Any]]:
        spec = mod.spec
        n_blocks = (int(mod.embedding_dim) + 7) // 8
        g_blk = n_blocks if int(spec.group_size) <= 0 else max(1, int(spec.group_size) // 8)
        w_map: Dict[str, str] = {
            "codes": self.add_weight(f"{prefix}.codes", mod.codes),
            "scales": self.add_weight(f"{prefix}.scales", mod.scales),
        }
        if getattr(mod, "scale_row", None) is not None:
            w_map["scale_row"] = self.add_weight(f"{prefix}.scale_row", mod.scale_row)
        attrs: Dict[str, Any] = {
            "k_level": int(spec.e8_k),
            "group_blocks": int(g_blk),
            "embedding_dim": int(mod.embedding_dim),
        }
        if bool(getattr(spec, "use_fwht", False)):
            eff_bs = int(spec.fwht_block_size) if int(spec.fwht_block_size) > 0 else int(mod.embedding_dim)
            w_map["fwht_signs"] = self.add_fwht_signs(int(mod.embedding_dim), int(spec.fwht_seed))
            attrs["fwht_block_size"] = eff_bs
        return w_map, attrs

    def _emit_embedding(
        self,
        mod: Any,
        x_t: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
        in_sym: List[SymDim],
        *,
        zipf: Optional[Tuple[str, str]] = None,
    ) -> "_TracedTensor":
        out_sym = [*in_sym, int(mod.embedding_dim)]
        if zipf is None and _is_zipf_mixed_embedding(mod):
            # Both partitions reference the same signed map. Each kernel
            # decodes only its own rows and writes zero for the other rows.
            if mod.row_map.dtype != torch.int32 or mod.row_map.shape != (mod.num_embeddings,):
                raise ValueError("ZipfMixedEmbedding requires an int32 row_map[num_embeddings]")
            row_map = self.add_weight(f"{prefix}.row_map", mod.row_map)
            parts = []
            for part, emb in (("hot", mod.hot_emb), ("cold", mod.cold_emb)):
                if emb.embedding_dim != mod.embedding_dim:
                    raise ValueError(f"ZipfMixedEmbedding {part} embedding dimension mismatch")
                child = self._emit_embedding(
                    emb, x_t, f"{prefix}.{part}_emb", out_raw, in_sym, zipf=(row_map, part)
                )
                parts.append(child.kiri_tid)
            return self.emit_op("add", parts, out_raw, out_name=f"{prefix}.out", sym_exprs=out_sym)

        op = "embedding"
        if _is_seed_vq_embedding(mod):
            op = "e8_embedding"
            weights, attrs = self._seed_vq_embedding_params(mod, prefix)
        elif _is_quantized_embedding(mod):
            weights, attrs = self._quantized_embedding_params(mod, prefix)
        elif isinstance(mod, nn.Embedding):
            weights = {"weight": self.add_weight(f"{prefix}.weight", mod.weight, force_f32=True)}
            attrs = {}
        else:
            raise TypeError(f"Unsupported embedding module {prefix}: {type(mod)!r}")
        if zipf is not None:
            # An older reader must reject this graph, not silently add both
            # compressed tables at the original (unmapped) token index.
            op = "zipf_embedding"
            weights["row_map"], attrs["zipf_part"] = zipf
        return self.emit_op(
            op, [x_t.kiri_tid], out_raw, weights=weights, attrs=attrs, out_name=f"{prefix}.out", sym_exprs=out_sym
        )

    def _emit_const_1d(
        self,
        vec: torch.Tensor,
        prefix: str,
        ndim: int,
        ref_tid: int,
        device: torch.device,
    ) -> "_TracedTensor":
        ref_dt = self.tensors[ref_tid]["dtype"]
        shape = [1] * (ndim - 1) + [int(vec.numel())]
        raw = vec.detach().to(device=device, dtype=torch.float32).reshape(shape).contiguous()
        if ref_dt == "f16":
            w_key = self.add_weight(prefix, raw.to(torch.float16), force_f32=False)
            return self.emit_op("constant", [], raw.to(torch.float16), weights={"value": w_key}, dtype_override="f16", sym_exprs=shape)
        w_key = self.add_weight(prefix, raw, force_f32=True)
        return self.emit_op("constant", [], raw, weights={"value": w_key}, dtype_override="f32", sym_exprs=shape)

    def _emit_base_linear_nobias(
        self,
        base_mod: nn.Module,
        x_t: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        base_t = self._emit_linear_like(base_mod, x_t, prefix, out_raw)
        b_attr = getattr(base_mod, "bias", None)
        if isinstance(b_attr, torch.Tensor):
            b_t = self._emit_const_1d(b_attr, f"{prefix}.strip_bias", out_raw.ndim, base_t.kiri_tid, out_raw.device)
            base_sym = self.get_sym_exprs(base_t.kiri_tid)
            base_t = self.emit_op("sub", [base_t.kiri_tid, b_t.kiri_tid], out_raw, sym_exprs=base_sym)
        return base_t

    def _emit_quantized_low_rank_linear(
        self,
        mod: Any,
        x_t: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        bits = int(getattr(mod, "bits", 8))
        if bits not in (4, 8):
            raise ValueError(f"Unsupported QuantizedLowRankLinear bits={bits}; expected 4 or 8")
        op_name = "w4_linear" if bits == 4 else "w8_linear"
        in_f = int(mod.in_features)
        rank = int(mod.rank)
        out_f = int(mod.out_features)
        in_sym = self.get_sym_exprs(x_t.kiri_tid)
        h_sym = in_sym[:-1] + [rank]
        out_sym = in_sym[:-1] + [out_f]
        h_shape = tuple(x_t._raw.shape[:-1]) + (rank,)
        h_raw = torch.empty(h_shape, device=out_raw.device, dtype=out_raw.dtype)

        def _scale_2d(s: torch.Tensor) -> torch.Tensor:
            sf = s.detach().float().reshape(-1, 1).contiguous()
            nz = sf.abs()
            nz_min = float(nz[nz > 0].min().item()) if bool((nz > 0).any()) else 1.0
            return sf.to(torch.float16) if nz_min >= 1e-4 else sf

        v_w = {
            "qweight": self.add_weight(f"{prefix}.v_codes", mod.v_codes),
            "scales": self.add_weight(f"{prefix}.v_scale", _scale_2d(mod.v_scale)),
        }
        v_attrs: Dict[str, Any] = {"group_size": in_f}
        if bits == 4:
            v_attrs["symmetric"] = True
        h_t = self.emit_op(
            op_name, [x_t.kiri_tid], h_raw, weights=v_w, attrs=v_attrs, out_name=f"{prefix}.v_out", sym_exprs=h_sym
        )

        u_w: Dict[str, str] = {
            "qweight": self.add_weight(f"{prefix}.u_codes", mod.u_codes),
            "scales": self.add_weight(f"{prefix}.u_scale", _scale_2d(mod.u_scale)),
        }
        if getattr(mod, "bias", None) is not None:
            u_w["bias"] = self.add_weight(f"{prefix}.bias", mod.bias, force_f32=True)
        u_attrs: Dict[str, Any] = {"group_size": rank}
        if bits == 4:
            u_attrs["symmetric"] = True
        y_t = self.emit_op(
            op_name, [h_t.kiri_tid], out_raw.clone(), weights=u_w, attrs=u_attrs, out_name=f"{prefix}.uv_out", sym_exprs=out_sym
        )

        base_mod = getattr(mod, "base", None)
        alpha = getattr(mod, "alpha", None)
        if base_mod is not None and alpha is not None:
            base_t = self._emit_base_linear_nobias(base_mod, x_t, f"{prefix}.base", out_raw.clone())
            a_t = self._emit_const_1d(alpha, f"{prefix}.alpha", out_raw.ndim, base_t.kiri_tid, out_raw.device)
            scaled_t = self.emit_op("mul", [base_t.kiri_tid, a_t.kiri_tid], out_raw.clone(), sym_exprs=out_sym)
            y_t = self.emit_op("add", [y_t.kiri_tid, scaled_t.kiri_tid], out_raw.clone(), sym_exprs=out_sym)

        extra_bases = tuple(getattr(mod, "extra_bases", ()) or ())
        extra_alphas = getattr(mod, "extra_alphas", None)
        if extra_bases and extra_alphas is not None:
            for k, b_extra in enumerate(extra_bases):
                eb_t = self._emit_base_linear_nobias(b_extra, x_t, f"{prefix}.extra_base_{k}", out_raw.clone())
                ea_t = self._emit_const_1d(extra_alphas[k], f"{prefix}.extra_alpha_{k}", out_raw.ndim, eb_t.kiri_tid, out_raw.device)
                es_t = self.emit_op("mul", [eb_t.kiri_tid, ea_t.kiri_tid], out_raw.clone(), sym_exprs=out_sym)
                y_t = self.emit_op("add", [y_t.kiri_tid, es_t.kiri_tid], out_raw.clone(), sym_exprs=out_sym)

        return y_t

    def _emit_diagonal_adapted_loop_linear(
        self,
        mod: Any,
        x_t: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        in_sym = self.get_sym_exprs(x_t.kiri_tid)
        out_sym = in_sym[:-1] + [int(out_raw.shape[-1])]
        s_in_t = self._emit_const_1d(mod.s_in, f"{prefix}.s_in", x_t._raw.ndim, x_t.kiri_tid, out_raw.device)
        x_scaled = self.emit_op("mul", [x_t.kiri_tid, s_in_t.kiri_tid], x_t._raw.clone(), sym_exprs=in_sym)
        base_t = self._emit_base_linear_nobias(mod.base, x_scaled, f"{prefix}.base", out_raw.clone())
        s_out_t = self._emit_const_1d(mod.s_out, f"{prefix}.s_out", out_raw.ndim, base_t.kiri_tid, out_raw.device)
        y_t = self.emit_op("mul", [base_t.kiri_tid, s_out_t.kiri_tid], out_raw.clone(), sym_exprs=out_sym)

        extra_bases = tuple(getattr(mod, "extra_bases", ()) or ())
        extra_alphas = getattr(mod, "extra_alphas", None)
        if extra_bases and extra_alphas is not None:
            for k, b_extra in enumerate(extra_bases):
                eb_t = self._emit_base_linear_nobias(b_extra, x_t, f"{prefix}.extra_base_{k}", out_raw.clone())
                ea_t = self._emit_const_1d(extra_alphas[k], f"{prefix}.extra_alpha_{k}", out_raw.ndim, eb_t.kiri_tid, out_raw.device)
                es_t = self.emit_op("mul", [eb_t.kiri_tid, ea_t.kiri_tid], out_raw.clone(), sym_exprs=out_sym)
                y_t = self.emit_op("add", [y_t.kiri_tid, es_t.kiri_tid], out_raw.clone(), sym_exprs=out_sym)

        if getattr(mod, "bias", None) is not None:
            b_t = self._emit_const_1d(mod.bias, f"{prefix}.bias", out_raw.ndim, y_t.kiri_tid, out_raw.device)
            y_t = self.emit_op("add", [y_t.kiri_tid, b_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=out_sym)

        return y_t

    def _emit_cross_residual_linear(
        self,
        mod: Any,
        x_t: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
    ) -> "_TracedTensor":
        base_out_raw = out_raw.clone()
        delta_out_raw = out_raw.clone()
        base_t = self._emit_linear_like(mod.base, x_t, f"{prefix}.base", base_out_raw)
        delta_t = self._emit_linear_like(mod.delta, x_t, f"{prefix}.delta", delta_out_raw)
        alpha_shape = [1] * (out_raw.ndim - 1) + [int(mod.alpha.numel())]
        alpha_raw = mod.alpha.detach().to(device=out_raw.device, dtype=torch.float32).reshape(alpha_shape).contiguous()
        alpha_key = self.add_weight(f"{prefix}.alpha", alpha_raw, force_f32=True)
        alpha_t = self.emit_op(
            "constant", [], alpha_raw, weights={"value": alpha_key}, dtype_override="f32", sym_exprs=alpha_shape
        )
        base_sym = self.get_sym_exprs(base_t.kiri_tid)
        scaled_t = self.emit_op("mul", [base_t.kiri_tid, alpha_t.kiri_tid], base_out_raw, sym_exprs=base_sym)
        return self.emit_op(
            "add", [scaled_t.kiri_tid, delta_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=base_sym
        )

    def _emit_cross_residual_embedding(
        self,
        mod: Any,
        x_t: "_TracedTensor",
        prefix: str,
        out_raw: torch.Tensor,
        in_sym: List[SymDim],
    ) -> "_TracedTensor":
        base_t = self._emit_embedding(mod.base, x_t, f"{prefix}.base", out_raw, in_sym)
        delta_t = self._emit_embedding(mod.delta, x_t, f"{prefix}.delta", out_raw, in_sym)
        alpha_shape = [1] * (out_raw.ndim - 1) + [int(mod.alpha.numel())]
        alpha_raw = mod.alpha.detach().to(device=out_raw.device, dtype=torch.float32).reshape(alpha_shape).contiguous()
        alpha_key = self.add_weight(f"{prefix}.alpha", alpha_raw, force_f32=True)
        alpha_t = self.emit_op(
            "constant", [], alpha_raw, weights={"value": alpha_key}, dtype_override="f32", sym_exprs=alpha_shape
        )
        base_sym = self.get_sym_exprs(base_t.kiri_tid)
        scaled_t = self.emit_op("mul", [base_t.kiri_tid, alpha_t.kiri_tid], out_raw.clone(), sym_exprs=base_sym)
        return self.emit_op(
            "add", [scaled_t.kiri_tid, delta_t.kiri_tid], out_raw, out_name=f"{prefix}.out", sym_exprs=base_sym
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
            _is_trellis_vq_linear(mod)
            or _is_seed_vq_linear(mod)
            or _is_quantized_linear(mod)
            or _is_lrq_linear(mod)
            or _is_quantized_low_rank_linear(mod)
            or _is_diagonal_adapted_loop_linear(mod)
            or _is_shared_basis_linear(mod)
            or _is_licm_cached_linear(mod)
            or _is_factorized_linear(mod)
            or isinstance(mod, nn.Linear)
        ):
            return self._emit_linear_like(mod, x_t, prefix, out_raw)

        if _is_seed_vq_conv1d(mod) or _is_quantized_conv1d(mod) or _is_lrq_conv1d(mod):
            return self._emit_conv1d_like(mod, x_t, prefix, out_raw)

        if _is_cross_residual_linear(mod):
            return self._emit_cross_residual_linear(mod, x_t, prefix, out_raw)

        if _is_cross_residual_embedding(mod):
            return self._emit_cross_residual_embedding(mod, x_t, prefix, out_raw, in_sym)

        if _is_affine_bypass_ffn(mod):
            return self._emit_affine_bypass_ffn(mod, x_t, prefix, out_raw)

        if _is_rope(mod):
            nd = x_t._raw.ndim
            sd = mod.seq_dim if mod.seq_dim >= 0 else (nd + mod.seq_dim)
            if nd not in (2, 3, 4):
                raise NotImplementedError("RoPE export requires a rank 2, 3 or 4 tensor")
            layout = "bthd" if nd == 4 and sd == 1 else "bhtd"
            if nd == 2:
                x_t = self._reshape(x_t, x_t._raw.unsqueeze(0), [1, *in_sym])
                rope_raw = out_raw.unsqueeze(0)
            elif sd == 0:
                x_t = self._swap_axes(x_t, 0, -2)
                rope_raw = out_raw.transpose(0, -2)
            else:
                rope_raw = out_raw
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
            y = self.emit_op(
                "rope",
                rope_inputs,
                rope_raw,
                attrs={
                    "layout": layout,
                    "theta": float(mod.base),
                    "interleaved": bool(mod.interleaved),
                    "offset": offset,
                    "rotary_dim": int(mod.head_dim),
                },
                out_name=None if sd == 0 else f"{prefix}.out",
                sym_exprs=self.get_sym_exprs(x_t.kiri_tid),
            )
            if nd == 2:
                return self._reshape(y, out_raw, in_sym, name=f"{prefix}.out")
            return self._swap_axes(y, 0, -2, name=f"{prefix}.out") if sd == 0 else y

        if isinstance(mod, nn.LayerNorm):
            return self._emit_layer_norm(x_t, out_raw, mod.normalized_shape, mod.weight, mod.bias, mod.eps, prefix)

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
                attrs={"stride": st, "padding": pd, "dilation": dl, "groups": int(mod.groups), "padding_mode": mod.padding_mode},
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
                *in_sym[:-3],
                int(mod.out_channels),
                _conv_out_expr(in_sym[-2], kh, sh, ph, dh),
                _conv_out_expr(in_sym[-1], kw, sw, pw, dw),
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
                    "groups": int(mod.groups), "padding_mode": mod.padding_mode,
                },
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
            )

        if (isinstance(mod, nn.Embedding) or _is_quantized_embedding(mod)
                or _is_seed_vq_embedding(mod) or _is_zipf_mixed_embedding(mod)):
            return self._emit_embedding(mod, x_t, prefix, out_raw, in_sym)

        if _is_snake1d(mod):
            w_map = {"alpha": self.add_weight(f"{prefix}.alpha", mod.alpha.detach().reshape(-1), force_f32=True)}
            return self.emit_op("snake1d", [x_t.kiri_tid], out_raw, weights=w_map, out_name=f"{prefix}.out", sym_exprs=in_sym)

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
                    "divisor_override": mod.divisor_override,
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
            t_ax = out_raw.ndim - 2
            capacity = int(mod.max_len) if mod.max_len is not None else int(out_raw.shape[t_ax])
            out_sym = list(in_sym)
            out_sym[t_ax] = self._runtime_extent(capacity)
            attrs_lr = {}
            if mod.max_len is not None:
                attrs_lr = {"max_len": capacity, "pad_to_max_len": bool(getattr(mod, "pad_to_max_len", False))}
            return self.emit_op(
                "length_regulate",
                [x_t.kiri_tid, dur_arg.kiri_tid],
                out_raw,
                attrs=attrs_lr,
                out_name=f"{prefix}.out",
                sym_exprs=out_sym,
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
            return self._emit_glu(x_t, out_raw, mod.dim, name=f"{prefix}.out")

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
        _is_trellis_vq_linear(mod)
        or _is_seed_vq_linear(mod)
        or _is_seed_vq_conv1d(mod)
        or _is_seed_vq_embedding(mod)
        or _is_zipf_mixed_embedding(mod)
        or _is_snake1d(mod)
        or _is_quantized_linear(mod)
        or _is_quantized_conv1d(mod)
        or _is_quantized_embedding(mod)
        or _is_lrq_linear(mod)
        or _is_quantized_low_rank_linear(mod)
        or _is_diagonal_adapted_loop_linear(mod)
        or _is_lrq_conv1d(mod)
        or _is_shared_basis_linear(mod)
        or _is_cross_residual_linear(mod)
        or _is_cross_residual_embedding(mod)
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
        kwargs = dict(kwargs or {})
        # Some torch builtins preserve keyword-only calls when dispatching to
        # __torch_function__. Bind their leading operands before inspecting them.
        if func is F.scaled_dot_product_attention:
            names = ("query", "key", "value")
        elif func in (F.linear, F.conv1d, F.conv2d, F.conv_transpose1d):
            names = ("input", "weight")
        elif func is torch.where:
            names = ("condition", "input", "other")
        elif func in (torch.add, torch.sub, torch.mul, torch.matmul):
            names = ("input", "other")
        else:
            names = ("input",)
        for name in names[len(args):]:
            if name not in kwargs:
                break
            args = (*args, kwargs.pop(name))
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

        if builder is not None and not builder.paused:
            if func in (F.conv1d, F.conv2d, F.conv_transpose1d, F.layer_norm, F.group_norm, F.batch_norm):
                if any(isinstance(t, _TracedTensor) for t in (*args[1:], *kwargs.values())):
                    raise NotImplementedError(f"{func.__name__} requires constant weights, bias and statistics")
            if func in (F.relu, F.silu) and kwargs.get("inplace", args[1] if len(args) > 1 else False):
                return builder.inplace_activation(args[0], "relu" if func is F.relu else "silu")
            if func is torch.Tensor.relu_:
                return builder.inplace_activation(args[0], "relu")
            if func is F.dropout:
                p = kwargs.get("p", args[1] if len(args) > 1 else 0.5)
                training = kwargs.get("training", args[2] if len(args) > 2 else True)
                if training and p:
                    raise NotImplementedError("Active dropout is not supported for inference")
            if getattr(func, "__name__", "").endswith("_") and not func.__name__.endswith("__"):
                raise NotImplementedError(f"Unsupported in-place operation {func.__name__}")
        raw_args = _unwrap(args)
        raw_kwargs = _unwrap(kwargs)
        raw_out = func(*raw_args, **raw_kwargs)

        if builder is None or builder.paused:
            return raw_out

        # Functional activations
        if func in (torch.abs, torch.Tensor.abs, torch.Tensor.__abs__) and isinstance(args[0], _TracedTensor):
            x = args[0]
            if not x._raw.is_floating_point():
                raise NotImplementedError("Integer abs is not supported")
            return x.relu() + (-x).relu()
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
        if func in (F.relu, torch.relu, torch.Tensor.relu) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("relu", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.tanh, torch.Tensor.tanh, F.tanh) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("tanh", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.sin, torch.Tensor.sin) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("sin", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
        if func in (torch.cos, torch.Tensor.cos) and isinstance(args[0], _TracedTensor):
            return builder.emit_op("cos", [args[0].kiri_tid], raw_out, sym_exprs=builder.get_sym_exprs(args[0].kiri_tid))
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
            dim = kwargs.get("dim", args[1] if len(args) > 1 else -1)
            return builder._emit_glu(args[0], raw_out, dim)
        if func in (F.softmax, torch.softmax, torch.Tensor.softmax) and isinstance(args[0], _TracedTensor):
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
                rank = q._raw.ndim
                if not (rank == k._raw.ndim == v._raw.ndim and rank in (2, 3, 4)):
                    raise NotImplementedError("SDPA requires Q, K and V with equal rank 2, 3 or 4")
                if (q._raw.shape[:-3] != k._raw.shape[:-3] or k._raw.shape[:-2] != v._raw.shape[:-2]
                        or (rank >= 3 and (not k._raw.shape[-3] or q._raw.shape[-3] % k._raw.shape[-3]))):
                    raise NotImplementedError("SDPA requires matching batches and compatible Q/K/V head counts")
                # Cached decoding appends to the right. A plain rectangular
                # torch SDPA mask instead starts at the top left.
                cached = {op["outputs"][0] for op in builder.ops if op["op"] == "kv_cache_update"}
                alignment = "lower_right" if k.kiri_tid in cached and v.kiri_tid in cached else "upper_left"
                if rank == 2:
                    q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
                in_ids = [q.kiri_tid, k.kiri_tid, v.kiri_tid]
                attn_mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
                if float(kwargs.get("dropout_p", args[4] if len(args) > 4 else 0.0)) != 0.0:
                    raise NotImplementedError("SDPA with active dropout is not supported for inference")
                weights = {}
                if isinstance(attn_mask, _TracedTensor):
                    in_ids.append(attn_mask.kiri_tid)
                elif attn_mask is not None:
                    if attn_mask.dtype == torch.bool:
                        attn_mask = torch.zeros_like(attn_mask, dtype=torch.float32).masked_fill_(~attn_mask, -math.inf)
                    weights["attn_mask"] = builder.add_weight("sdpa.attn_mask", attn_mask, force_f32=True)
                is_causal = bool(kwargs.get("is_causal", args[5] if len(args) > 5 else False))
                scale = kwargs.get("scale", args[6] if len(args) > 6 else None)
                attrs: Dict[str, Any] = {"causal": is_causal, "causal_alignment": alignment}
                if scale is not None:
                    attrs["scale"] = float(scale)
                q_sym = builder.get_sym_exprs(q.kiri_tid)
                v_sym = builder.get_sym_exprs(v.kiri_tid)
                out_sym = list(q_sym[:-1]) + [v_sym[-1]]
                result = builder.emit_op(
                    "sdpa", in_ids, raw_out.unsqueeze(0) if rank == 2 else raw_out,
                    attrs=attrs, weights=weights, sym_exprs=out_sym,
                    dtype_override=builder.tensors[q.kiri_tid]["dtype"],
                )
                return result.squeeze(0) if rank == 2 else result

        # Functional linear / conv1d / conv2d / layer_norm
        if func is F.linear and isinstance(args[0], _TracedTensor):
            x = args[0]
            weight = kwargs.get("weight", args[1] if len(args) > 1 else None)
            bias = kwargs.get("bias", args[2] if len(args) > 2 else None)
            runtime_w = isinstance(weight, _TracedTensor)
            runtime_b = isinstance(bias, _TracedTensor)
            w_t = _unwrap(weight)
            out_dim = builder.get_sym_exprs(weight.kiri_tid)[0] if runtime_w else int(raw_out.shape[-1])
            out_sym = builder.get_sym_exprs(x.kiri_tid)[:-1] + [out_dim]
            linear_out = F.linear(x._raw, w_t) if runtime_b else raw_out
            if runtime_w:
                if x._raw.ndim < 2 or w_t.ndim != 2 or (bias is not None and not runtime_b):
                    raise NotImplementedError("Runtime linear weight requires matrix input and absent or runtime bias")
                result = builder.emit_op(
                    "matmul", [x.kiri_tid, weight.kiri_tid], linear_out,
                    attrs={"transpose_b": True}, sym_exprs=out_sym,
                )
            else:
                idx = len(builder.ops)
                w_map = {"weight": builder.add_weight(f"linear_{idx}.weight", w_t, force_f32=True)}
                if bias is not None and not runtime_b:
                    w_map["bias"] = builder.add_weight(f"linear_{idx}.bias", bias, force_f32=True)
                result = builder.emit_op("linear", [x.kiri_tid], linear_out, weights=w_map, sym_exprs=out_sym)
            if runtime_b:
                return builder.emit_op("add", [result.kiri_tid, bias.kiri_tid], raw_out, sym_exprs=out_sym)
            return result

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
                *in_sym[:-3],
                int(w_t.shape[0]),
                _conv_out_expr(in_sym[-2], kh, sh, ph, dh),
                _conv_out_expr(in_sym[-1], kw, sw, pw, dw),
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
            normalized_shape = args[1] if len(args) > 1 else kwargs["normalized_shape"]
            return builder._emit_layer_norm(
                args[0], raw_out, normalized_shape, _unwrap(w_t), _unwrap(b_t), eps, f"ln_{len(builder.ops)}"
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

        if func is F.avg_pool1d and isinstance(args[0], _TracedTensor):
            ks = int(_pair(args[1] if len(args) > 1 else kwargs["kernel_size"])[0])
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

        if func is F.max_pool1d and isinstance(args[0], _TracedTensor) and isinstance(raw_out, torch.Tensor):
            ks = int(_pair(args[1] if len(args) > 1 else kwargs["kernel_size"])[0])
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

        if func is F.avg_pool2d and isinstance(args[0], _TracedTensor):
            kh, kw = _pair(args[1] if len(args) > 1 else kwargs["kernel_size"])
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
                    "divisor_override": kwargs.get("divisor_override", args[6] if len(args) > 6 else None),
                    "count_include_pad": cip,
                },
                sym_exprs=out_sym,
            )

        if func is F.max_pool2d and isinstance(args[0], _TracedTensor) and isinstance(raw_out, torch.Tensor):
            kh, kw = _pair(args[1] if len(args) > 1 else kwargs["kernel_size"])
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
        if func in (torch.matmul, torch.Tensor.matmul, torch.bmm, torch.Tensor.bmm, torch.Tensor.__matmul__, torch.Tensor.__rmatmul__):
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
        def _as_const(obj: Any) -> Optional["_TracedTensor"]:
            if isinstance(obj, _TracedTensor):
                return obj
            if isinstance(obj, torch.Tensor):
                c_raw = obj.detach().contiguous()
                wname = builder.add_weight(f"const_{len(builder.ops)}_{len(builder.weights)}", c_raw, force_f32=c_raw.is_floating_point())
                return builder.emit_op("constant", [], c_raw, weights={"value": wname}, sym_exprs=[int(d) for d in c_raw.shape])
            return None

        if func in (torch.add, torch.Tensor.add, torch.Tensor.__add__, torch.Tensor.__radd__):
            a, b = args[0], args[1]
            alpha = float(kwargs.get("alpha", 1.0))
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                ta, tb = _as_const(a), _as_const(b)
                if ta is not None and tb is not None:
                    op_name = "residual_add" if alpha != 1.0 else "add"
                    attrs = {"alpha": alpha} if alpha != 1.0 else None
                    out_sym = _broadcast_sym(builder.get_sym_exprs(ta.kiri_tid), builder.get_sym_exprs(tb.kiri_tid))
                    return builder.emit_op(op_name, [ta.kiri_tid, tb.kiri_tid], raw_out, attrs=attrs, sym_exprs=out_sym)

            if isinstance(a, _TracedTensor) and isinstance(b, (int, float)) and a._raw.is_floating_point():
                return builder.emit_op(
                    "scale", [a.kiri_tid], raw_out, attrs={"alpha": 1.0, "bias": alpha * float(b)},
                    sym_exprs=builder.get_sym_exprs(a.kiri_tid),
                )
            if isinstance(b, _TracedTensor) and isinstance(a, (int, float)) and b._raw.is_floating_point():
                return builder.emit_op(
                    "scale", [b.kiri_tid], raw_out, attrs={"alpha": 1.0, "bias": float(a)},
                    sym_exprs=builder.get_sym_exprs(b.kiri_tid),
                )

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
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                ta, tb = _as_const(a), _as_const(b)
                if ta is not None and tb is not None:
                    out_sym = _broadcast_sym(builder.get_sym_exprs(ta.kiri_tid), builder.get_sym_exprs(tb.kiri_tid))
                    return builder.emit_op("mul", [ta.kiri_tid, tb.kiri_tid], raw_out, sym_exprs=out_sym)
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

        if func in (torch.div, torch.true_divide, torch.Tensor.div, torch.Tensor.__truediv__,
                    torch.floor_divide, torch.Tensor.__floordiv__):
            a = args[0]
            b = args[1] if len(args) > 1 else kwargs["other"]
            mode = "floor" if func in (torch.floor_divide, torch.Tensor.__floordiv__) else kwargs.get("rounding_mode")
            attrs = {"rounding_mode": mode} if mode else {}
            if isinstance(a, _TracedTensor) and isinstance(b, _TracedTensor):
                out_sym = _broadcast_sym(builder.get_sym_exprs(a.kiri_tid), builder.get_sym_exprs(b.kiri_tid))
                return builder.emit_op("div", [a.kiri_tid, b.kiri_tid], raw_out, attrs=attrs, sym_exprs=out_sym)
            if isinstance(a, _TracedTensor) and isinstance(b, (int, float)):
                if not mode and b != 0 and a._raw.is_floating_point():
                    return builder.emit_op(
                        "scale", [a.kiri_tid], raw_out, attrs={"alpha": 1.0 / float(b)},
                        sym_exprs=builder.get_sym_exprs(a.kiri_tid),
                    )
                return builder.emit_op(
                    "div", [a.kiri_tid], raw_out, attrs={**attrs, "divisor": b},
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
            # PyTorch converts the operands before reducing. In particular,
            # mean(dtype=float32) is valid on integer inputs.
            requested_dtype = kwargs.get("dtype")
            if requested_dtype is not None or (nd == 0 and x_t._raw.dtype != raw_out.dtype):
                x_t = x_t.to(dtype=raw_out.dtype)
            if nd == 0:
                return builder.wrap(raw_out, x_t.kiri_tid)
            dim_arg = kwargs.get("dim", args[1] if len(args) > 1 and not isinstance(args[1], torch.dtype) else None)
            keepdim = bool(kwargs.get("keepdim", args[2] if len(args) > 2 and isinstance(args[2], bool) else False))
            if dim_arg is None:
                axes = list(range(nd))
            elif isinstance(dim_arg, (tuple, list)):
                axes = [int(d) % nd for d in dim_arg] if dim_arg else list(range(nd))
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
                    dtype_override=_explicit_ir_dtype(step_raw.dtype) if requested_dtype is not None else None,
                    sym_exprs=step_sym,
                )
                cur_raw = step_raw
            if requested_dtype is not None and cur_raw.dtype != raw_out.dtype:
                return cur_t.to(dtype=raw_out.dtype)
            return cur_t

        if func in (torch.argmax, torch.Tensor.argmax) and isinstance(args[0], _TracedTensor):
            x_t = args[0]
            dim_arg = kwargs.get("dim", args[1] if len(args) > 1 else None)
            keepdim = bool(kwargs.get("keepdim", args[2] if len(args) > 2 else False))
            if dim_arg is None or x_t._raw.ndim == 0:
                dims = builder.get_sym_exprs(x_t.kiri_tid)
                if len(dims) != 1:
                    flat = ("(" + "*".join(map(str, dims)) + ")"
                            if any(isinstance(d, str) for d in dims) else math.prod(dims))
                    x_t = builder._reshape(x_t, x_t._raw.reshape(-1), [flat])
                result = builder.emit_op(
                    "argmax", [x_t.kiri_tid], raw_out.reshape(()),
                    attrs={"axis": 0, "keepdim": False}, dtype_override="i64", sym_exprs=[],
                )
                return builder._reshape(result, raw_out, [1] * len(dims)) if keepdim and dims else result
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
            x_t = args[0]
            dims = builder.get_sym_exprs(x_t.kiri_tid)
            nd = len(dims)
            if func in (torch.unsqueeze, torch.Tensor.unsqueeze):
                dim = int(args[1] if len(args) > 1 else kwargs["dim"])
                dims.insert(dim % (nd + 1), 1)
                return builder._reshape(x_t, raw_out, dims)
            if func in (torch.squeeze, torch.Tensor.squeeze):
                dim = args[1] if len(args) > 1 else kwargs.get("dim")
                axes = range(nd) if dim is None else (dim if isinstance(dim, (tuple, list)) else [dim])
                for i in sorted({int(d) % nd for d in axes} if nd else (), reverse=True):
                    if isinstance(dims[i], str):
                        raise NotImplementedError("squeeze on a dynamic axis can change the output rank")
                    if dims[i] == 1:
                        dims.pop(i)
                return builder._reshape(x_t, raw_out, dims)
            if func in (torch.flatten, torch.Tensor.flatten):
                start = int(kwargs.get("start_dim", args[1] if len(args) > 1 else 0)) % max(nd, 1)
                end = int(kwargs.get("end_dim", args[2] if len(args) > 2 else -1)) % max(nd, 1)
                span = dims[start:end + 1]
                product = ("(" + "*".join(map(str, span)) + ")"
                           if any(isinstance(d, str) for d in span) else math.prod(span))
                return builder._reshape(x_t, raw_out, dims[:start] + [product] + dims[end + 1:])
            preferred_ax: Optional[int] = None
            req_shape: Optional[Sequence[Any]] = None
            if "shape" in kwargs and isinstance(kwargs["shape"], (tuple, list)):
                req_shape = kwargs["shape"]
            elif len(args) == 2 and isinstance(args[1], (tuple, list)):
                req_shape = args[1]
            elif len(args) > 1:
                req_shape = args[1:]
            if req_shape is not None and len(req_shape) == raw_out.ndim:
                neg1_axes = [
                    i for i, d in enumerate(req_shape)
                    if isinstance(d, (int, torch.SymInt)) and not isinstance(d, bool) and int(d) == -1
                ]
                if len(neg1_axes) == 1:
                    preferred_ax = neg1_axes[0]
            out_sym, shape_attr = builder._infer_reshape_sym_and_attr(
                args[0].kiri_tid,
                tuple(int(d) for d in args[0]._raw.shape),
                tuple(int(d) for d in raw_out.shape),
                preferred_ax=preferred_ax,
            )
            attrs = {"shape": shape_attr} if shape_attr is not None else None
            return builder.emit_op("reshape", [args[0].kiri_tid], raw_out, attrs=attrs, sym_exprs=out_sym)

        if func in (torch.t, torch.Tensor.t) or getattr(func, "__self__", None) is torch.Tensor.mT:
            x_t = args[0]
            if x_t._raw.ndim < 2:
                return builder.wrap(raw_out, x_t.kiri_tid)
            return builder._swap_axes(x_t, -2, -1)
        if getattr(func, "__self__", None) is torch.Tensor.T:
            return args[0].permute(tuple(reversed(range(args[0]._raw.ndim))))

        if func in (torch.transpose, torch.Tensor.transpose) and isinstance(args[0], _TracedTensor):
            nd = args[0]._raw.ndim
            d0 = int(args[1] if len(args) > 1 else kwargs["dim0"]) % max(nd, 1)
            d1 = int(args[2] if len(args) > 2 else kwargs["dim1"]) % max(nd, 1)
            return builder._swap_axes(args[0], d0, d1) if nd else builder.wrap(raw_out, args[0].kiri_tid)

        if func in (torch.permute, torch.Tensor.permute) and isinstance(args[0], _TracedTensor):
            nd = args[0]._raw.ndim
            dims = kwargs.get("dims", args[1] if len(args) == 2 and isinstance(args[1], (tuple, list)) else args[1:])
            perm = [int(d) % nd for d in dims]
            if sorted(perm) != list(range(nd)):
                raise ValueError("permute requires exactly one entry per axis")
            in_sym = builder.get_sym_exprs(args[0].kiri_tid)
            out_sym = [in_sym[p] for p in perm]
            return builder.emit_op("transpose", [args[0].kiri_tid], raw_out, attrs={"perm": perm}, sym_exprs=out_sym)

        if func in (torch.cat, torch.concat) and isinstance(args[0], (list, tuple)):
            t_list = list(args[0])
            if all(isinstance(x, _TracedTensor) for x in t_list):
                ax = int(kwargs.get("dim", args[1] if len(args) > 1 else 0))
                nd = t_list[0]._raw.ndim
                ax_norm = ax % nd

                def _cat_sym(items: Sequence[_TracedTensor]) -> List[SymDim]:
                    sym = list(builder.get_sym_exprs(items[0].kiri_tid))
                    cat_dims = [builder.get_sym_exprs(x.kiri_tid)[ax_norm] for x in items]
                    if all(isinstance(d, int) for d in cat_dims):
                        sym[ax_norm] = sum(int(d) for d in cat_dims)
                    else:
                        sym[ax_norm] = "(" + "+".join(str(d) for d in cat_dims) + ")"
                    return sym

                # CompiledOp::MAX_IO is 8 in kiri-runtime; tree-split wider concats automatically.
                current = t_list
                while len(current) > 8:
                    nxt: List[_TracedTensor] = []
                    for i in range(0, len(current), 8):
                        chunk = current[i : i + 8]
                        if len(chunk) == 1:
                            nxt.append(chunk[0])
                        else:
                            chunk_raw = torch.cat([x._raw for x in chunk], dim=ax_norm)
                            nxt.append(
                                builder.emit_op(
                                    "concat",
                                    [x.kiri_tid for x in chunk],
                                    chunk_raw,
                                    attrs={"axis": ax_norm},
                                    sym_exprs=_cat_sym(chunk),
                                )
                            )
                    current = nxt

                return builder.emit_op(
                    "concat", [x.kiri_tid for x in current], raw_out, attrs={"axis": ax_norm}, sym_exprs=_cat_sym(current)
                )

        if func in (torch.chunk, torch.Tensor.chunk, torch.split, torch.Tensor.split) and isinstance(args[0], _TracedTensor):
            if isinstance(raw_out, (tuple, list)):
                x_t = args[0]
                nd = x_t._raw.ndim
                ax = int(kwargs.get("dim", args[2] if len(args) > 2 else 0)) % nd
                in_sym = builder.get_sym_exprs(x_t.kiri_tid)
                traced_parts: List[_TracedTensor] = []
                offset = 0
                dynamic = isinstance(in_sym[ax], str)
                is_chunk = func in (torch.chunk, torch.Tensor.chunk)
                size = args[1] if len(args) > 1 else kwargs.get("chunks", kwargs.get("split_size_or_sections", kwargs.get("split_size")))
                if dynamic:
                    if not isinstance(size, int):
                        raise NotImplementedError("A dynamic split axis requires a fixed split size")
                    capacity = builder.tensors[x_t.kiri_tid]["shape"][ax]
                    width = (capacity + size - 1) // size if is_chunk else size
                    if (capacity + width - 1) // width != len(raw_out):
                        raise ValueError("chunk/split output count changes at max_dims. Use a fixed output count")
                for index, part in enumerate(raw_out):
                    sz = int(part.shape[ax])
                    p_sym = list(in_sym)
                    p_sym[ax] = sz
                    part_attrs = {"axis": ax, "start": offset, "end": offset + sz}
                    if dynamic:
                        part_attrs = {
                            "axis": ax, "chunks" if is_chunk else "split_size": size,
                            "part_index": index, "part_count": len(raw_out),
                        }
                        p_sym[ax] = builder._runtime_extent(min(capacity, width))
                    traced_parts.append(
                        builder.emit_op("slice", [x_t.kiri_tid], part, attrs=part_attrs, sym_exprs=p_sym)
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

                    if isinstance(in_sym[ax], str):
                        if (sl.start in (0, None) and sl.stop == 1) or (sl.start == -1 and sl.stop is None):
                            out_sym[ax] = 1
                        else:
                            # Clipped slice lengths are piecewise linear. Mixed signs
                            # can reach their maximum below max_dims.
                            limit = builder.tensors[args[0].kiri_tid]["shape"][ax]
                            points = [limit, *[abs(v) for v in (sl.start, sl.stop) if v is not None and abs(v) < limit]]
                            capacity = max(len(range(*sl.indices(n))) for n in points)
                            out_sym[ax] = builder._runtime_extent(capacity)
                    else:
                        # Static arenas require positive capacities. Represent
                        # an empty slice with a runtime length of zero instead.
                        out_sym[ax] = en_val - st_val if en_val > st_val else builder._runtime_extent(0)

                    return builder.emit_op(
                        "slice",
                        [args[0].kiri_tid],
                        raw_out,
                        attrs=slice_attrs,
                        sym_exprs=out_sym,
                    )

        if func is F.pad and isinstance(args[0], _TracedTensor):
            x_t = args[0]
            pad_arg = args[1] if len(args) > 1 else kwargs["pad"]
            mode = str(args[2] if len(args) > 2 else kwargs.get("mode", "constant")).lower()
            val = args[3] if len(args) > 3 else kwargs.get("value", None)
            pads = [int(p) for p in pad_arg]
            nd = x_t._raw.ndim
            if len(pads) % 2 != 0 or len(pads) > 2 * nd:
                raise ValueError(f"F.pad expects even pad tuple of length <= {2 * nd}, got {pads}")
            if all(p == 0 for p in pads):
                return builder.wrap(raw_out, x_t.kiri_tid)
            out_sym = list(builder.get_sym_exprs(x_t.kiri_tid))
            for k in range(len(pads) // 2):
                ax = nd - 1 - k
                delta = pads[2 * k] + pads[2 * k + 1]
                if delta == 0:
                    continue
                if isinstance(out_sym[ax], int):
                    out_sym[ax] = int(out_sym[ax]) + delta
                elif delta > 0:
                    out_sym[ax] = f"({out_sym[ax]}+{delta})"
                else:
                    out_sym[ax] = f"({out_sym[ax]}-{abs(delta)})"
            pad_attrs: Dict[str, Any] = {"pads": pads, "mode": mode}
            if mode == "constant":
                if x_t._raw.is_floating_point():
                    pad_attrs["value"] = 0.0 if val is None else float(val)
                else:
                    pad_attrs["value"] = 0 if val is None else int(val)
            return builder.emit_op("pad", [x_t.kiri_tid], raw_out, attrs=pad_attrs, sym_exprs=out_sym)

        # Even when a cast is a no-op on the trace input, it can specify a
        # different dtype from the exporter's default activation precision.
        if func in (
            torch.Tensor.half, torch.Tensor.float, torch.Tensor.bfloat16, torch.Tensor.to,
            torch.Tensor.long, torch.Tensor.int, torch.Tensor.byte, torch.Tensor.char,
        ) and isinstance(args[0], _TracedTensor):
            in_t = args[0]
            explicit = func is not torch.Tensor.to or isinstance(kwargs.get("dtype"), torch.dtype) or any(
                isinstance(a, (torch.dtype, torch.Tensor)) for a in args[1:]
            )
            if explicit:
                if raw_out.dtype not in _TORCH_TO_IR_DTYPE:
                    raise NotImplementedError(f"Unsupported cast target {raw_out.dtype}")
                target_ir = _explicit_ir_dtype(raw_out.dtype)
                if target_ir != builder.tensors[in_t.kiri_tid]["dtype"]:
                    return builder.emit_op(
                        "cast", [in_t.kiri_tid], raw_out, attrs={"to": target_ir},
                        dtype_override=target_ir, sym_exprs=builder.get_sym_exprs(in_t.kiri_tid),
                    )
            return builder.wrap(raw_out, in_t.kiri_tid)

        # Transparent no-ops that preserve tensor identity
        if func in (torch.Tensor.contiguous, torch.Tensor.detach, torch.clone, torch.Tensor.clone) and isinstance(args[0], _TracedTensor):
            return builder.wrap(raw_out, args[0].kiri_tid)

        # A raw tensor passed into another operation would be mistaken for a
        # constant weight or mask and silently freeze the example input.
        if isinstance(raw_out, torch.Tensor) or (
            isinstance(raw_out, (tuple, list)) and any(isinstance(t, torch.Tensor) for t in raw_out)
        ):
            raise NotImplementedError(f"Cannot export tensor output of unsupported operation {func.__name__}")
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

    When 2+ E8 or Trellis projections share the same input tensor ID and identical
    `(fwht_signs_bytes, fwht_block_size)`, insert ONE `shared_fwht` op before the
    first consumer and mark those projections with `pre_rotated=True`.
    """
    groups: Dict[Tuple[int, int, str], List[int]] = {}
    sign_key_for_group: Dict[Tuple[int, int, str], str] = {}

    for idx, op in enumerate(builder.ops):
        if op.get("op") not in ("e8_linear", "trellis_linear"):
            continue
        attrs = op.get("attrs") or {}
        weights = op.get("weights") or {}
        if attrs.get("pre_rotated", False):
            continue
        sign_key = weights.get("fwht_signs")
        if not sign_key or sign_key not in builder.weights:
            continue
        # LRQ and sparse outlier corrections need the original, unrotated input.
        if "lrq_v" in weights or "lrq_u" in weights or "sp_vals" in weights:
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

        # Match the internal Trellis butterfly. Its normalized result may
        # exceed the FP16 range even when the input and projection fit.
        dtype = "f32" if any(builder.ops[i]["op"] == "trellis_linear" for i in op_indices) else in_td["dtype"]
        rot_tid = len(builder.tensors)
        rot_td: Dict[str, Any] = {
            "id": rot_tid,
            "name": f"{in_td['name']}_fwht_{fused_count}",
            "dtype": dtype,
            "shape": list(in_td["shape"]),
            "arena_offset": -1,
            "bytes": tensor_nbytes(dtype, in_td["shape"]),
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
    shared_weight_dedup: Optional[Dict[Tuple[Any, ...], str]] = None,
    shared_fwht_sign_keys: Optional[Dict[Tuple[int, int], str]] = None,
    shared_dedup_refs: Optional[List[torch.Tensor]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, torch.Tensor]]:
    """Trace, optimize, and static-arena plan a single PyTorch function into KIRI Graph IR."""
    act_dt = str(activation_dtype).lower()
    if act_dt not in ("f32", "f16"):
        raise ValueError(f"Unsupported activation_dtype={activation_dtype!r}; expected 'f32' or 'f16'")
    if preferred_backend is not None and preferred_backend not in ("auto", "webgpu", "cpu"):
        raise ValueError(
            f"Unsupported preferred_backend={preferred_backend!r}; expected 'auto', 'webgpu', or 'cpu'"
        )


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

    def _make_wrapped(m: nn.Module, orig_fn: Callable[..., Any], pfx: str) -> Callable[..., Any]:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if builder.paused:
                return orig_fn(*args, **kwargs)
            traced_args = args or (kwargs.get("input", kwargs.get("x", kwargs.get("input_ids"))),)
            if isinstance(m, (nn.ReLU, nn.SiLU)) and m.inplace and isinstance(traced_args[0], _TracedTensor):
                return builder.inplace_activation(traced_args[0], "relu" if isinstance(m, nn.ReLU) else "silu")
            raw_args = _unwrap(args)
            raw_kwargs = _unwrap(kwargs)
            builder._pause_depth += 1
            try:
                out_raw = orig_fn(*raw_args, **raw_kwargs)
            finally:
                builder._pause_depth -= 1
            return builder._emit_leaf_module(m, traced_args, kwargs, pfx, out_raw)

        return _wrapped

    training_modes = [(m, m.training) for m in model.modules()]
    saved_kv_states = []
    patched = []
    try:
        for mod_name, mod in model.named_modules():
            if not _is_leaf_module(mod):
                continue
            if _is_kv_cache_update(mod):
                # Trace against an empty cache. Keep the caller's storage and
                # both ring cursors intact, including on a failed trace.
                for attr, empty in (("_cache", None), ("_pos", 0), ("_start", 0)):
                    if hasattr(mod, attr):
                        saved_kv_states.append((mod, attr, getattr(mod, attr)))
                        setattr(mod, attr, empty)
            prefix = mod_name or mod.__class__.__name__.lower()
            original = vars(mod).get("forward")
            mod.forward = _make_wrapped(mod, mod.forward, prefix)  # type: ignore[method-assign]
            patched.append((mod, original))

        model.eval()
        with torch.no_grad():
            raw_outputs = model(*traced_inputs)
    finally:
        for mod, orig_forward in patched:
            if orig_forward is None:
                del mod.forward
            else:
                mod.forward = orig_forward  # type: ignore[method-assign]
        for mod, attr, value in saved_kv_states:
            setattr(mod, attr, value)
        for module, training in training_modes:
            module.training = training

    out_list = []

    def collect(value: Any, path: str) -> None:
        if isinstance(value, _TracedTensor):
            out_list.append(value)
        elif isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                collect(item, f"{path}[{i}]")
        elif isinstance(value, dict):
            for key, item in value.items():
                collect(item, f"{path}[{key!r}]")
        else:
            raise NotImplementedError(
                f"Cannot export {path} ({type(value).__name__}): untraced or unsupported model output"
            )

    collect(raw_outputs, "output")
    if not out_list:
        raise RuntimeError("No traced output tensors were produced during Graph IR export")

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
                "cast",
                [out_tid],
                o._raw,
                attrs={"to": builder.tensors[out_tid]["dtype"]},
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

    graph_doc: Dict[str, Any] = {}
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


def _write_export(out_path: Path, graph, weights, extra_files=None) -> Dict[str, Path]:
    """Validate and stage every file before publishing the graph last."""
    root = out_path.resolve()
    graph_name, weights_name = Path("kiri_graph.json"), Path("model.safetensors")
    files = {graph_name, weights_name}
    extras = {}
    for name, data in (extra_files or {}).items():
        rel = Path(name)
        if (not rel.parts or rel.anchor or PureWindowsPath(name).anchor or ".." in rel.parts
                or "\\" in str(name) or "\x00" in str(name)):
            raise ValueError(f"Invalid extra_files path: {name!r}")
        if not isinstance(data, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"Invalid content for {name!r}")
        if rel in files:
            raise ValueError(f"Duplicate or reserved extra_files path: {name!r}")
        files.add(rel)
        extras[rel] = data

    # Check both file/directory conflicts and case-insensitive filesystems.
    names = {p.as_posix().casefold() for p in files}
    if len(names) != len(files):
        raise ValueError("Duplicate or reserved output filename")
    for rel in files:
        path = root / rel
        path.resolve().relative_to(root)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Invalid output file: {rel}")
        for parent in rel.parents:
            directory = root / parent
            if (parent.as_posix().casefold() in names or directory.is_symlink()
                    or (directory.exists() and not directory.is_dir())):
                raise ValueError(f"Invalid output directory: {parent}")

    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root if root.exists() else root.parent) as tmp:
        staging = Path(tmp) / "new"
        staging.mkdir()
        (staging / graph_name).write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        # Different contiguous views can overlap even after deduplicating
        # identical weights. Safetensors needs disjoint byte ranges.
        storage_end = 0
        weights = dict(weights)
        for key, tensor in sorted(weights.items(), key=lambda item: item[1].data_ptr()):
            if tensor.data_ptr() < storage_end:
                weights[key] = tensor.clone()
            else:
                storage_end = tensor.data_ptr() + tensor.nbytes
        save_file(weights, str(staging / weights_name))
        for rel, data in extras.items():
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data.encode("utf-8") if isinstance(data, str) else bytes(data))

        if not root.exists():
            staging.replace(root)
        else:
            # Preserve unrelated files in an existing directory. Keep a backup
            # for every replacement until even the final graph rename succeeds.
            replaced = []
            created = []
            try:
                for rel in [*extras, weights_name, graph_name]:
                    target = root / rel
                    for parent in reversed(rel.parents):
                        directory = root / parent
                        if not directory.exists():
                            directory.mkdir()
                            created.append(directory)
                    old = target.replace(Path(tmp) / f"old-{len(replaced)}") if target.exists() else None
                    replaced.append((target, old))
                    (staging / rel).replace(target)
            except BaseException:
                for target, old in reversed(replaced):
                    if old is None:
                        target.unlink(missing_ok=True)
                    else:
                        old.replace(target)
                for directory in reversed(created):
                    directory.rmdir()
                raise
    return {str(name): root / name for name in (extra_files or {})}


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
    """Export multiple PyTorch functions into a single KIRI Graph IR bundle.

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

    shared_weights: Dict[str, torch.Tensor] = {}
    shared_weight_dedup: Dict[Tuple[Any, ...], str] = {}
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

    written_extra = _write_export(out_path, bundle_doc, final_weights, extra_files)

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


__all__ = ["export_kiri_bundle"]
