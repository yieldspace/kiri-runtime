"""Structured linear and caching inference layers (`kiri_runtime.layers.compiled`).

Provides `AffineBypassFFN`, `SharedBasisTable`, `SharedBasisLinear`,
`shared_basis_scope`, and `LICMCachedLinear`.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._cache import autocast_enabled, versions


_BASIS_TLS = threading.local()


def _get_basis_tls() -> threading.local:
    if not hasattr(_BASIS_TLS, "enabled"):
        _BASIS_TLS.enabled = False
        _BASIS_TLS.cache = {}
        _BASIS_TLS.hits = 0
        _BASIS_TLS.misses = 0
    return _BASIS_TLS


def shared_basis_cache_enabled() -> bool:
    return bool(_get_basis_tls().enabled)


def set_shared_basis_cache(enabled: bool) -> None:
    tls = _get_basis_tls()
    tls.enabled = bool(enabled)
    if not enabled:
        tls.cache.clear()


def clear_shared_basis_cache() -> None:
    _get_basis_tls().cache.clear()


def shared_basis_cache_stats() -> Dict[str, int]:
    tls = _get_basis_tls()
    return {"hits": int(tls.hits), "misses": int(tls.misses), "entries": len(tls.cache)}


def reset_shared_basis_cache_stats() -> None:
    tls = _get_basis_tls()
    tls.hits = 0
    tls.misses = 0


@contextmanager
def shared_basis_scope(enabled: bool = True) -> Iterator[None]:
    """Scope that caches `x @ basis.T` across layers sharing the same `SharedBasisTable` & input `x`."""
    tls = _get_basis_tls()
    prev_en = tls.enabled
    prev_cache = tls.cache
    tls.enabled = bool(enabled)
    tls.cache = {}
    try:
        yield
    finally:
        tls.cache.clear()
        tls.enabled = prev_en
        tls.cache = prev_cache


def _is_tracing_or_exporting() -> bool:
    return bool(torch.jit.is_tracing() or torch.onnx.is_in_onnx_export())


class AffineBypassFFN(nn.Module):
    """Compiled FFN combining an optional carved nonlinear FFN with a low-rank affine bypass."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        inner_ffn: Optional[nn.Module] = None,
        pre_norm: Optional[nn.Module] = None,
        bias: bool = True,
        weight_a: Optional[torch.Tensor] = None,
        weight_b: Optional[torch.Tensor] = None,
        bias_tensor: Optional[torch.Tensor] = None,
        bypass_scale: float = 1.0,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.bypass_scale = float(bypass_scale)
        self.pre_norm = pre_norm
        self.inner_ffn = inner_ffn
        self._kiri_pre_norm_attr: Optional[str] = None

        dt = dtype
        dev = device
        if weight_a is not None:
            dt = dt or weight_a.dtype
            dev = dev or weight_a.device

        self.bypass_a = nn.Linear(self.in_features, self.rank, bias=False, dtype=dt, device=dev)
        self.bypass_b = nn.Linear(self.rank, self.out_features, bias=bool(bias), dtype=dt, device=dev)
        with torch.no_grad():
            if weight_a is not None:
                self.bypass_a.weight.copy_(
                    weight_a.to(device=self.bypass_a.weight.device, dtype=self.bypass_a.weight.dtype)
                )
            if weight_b is not None:
                self.bypass_b.weight.copy_(
                    weight_b.to(device=self.bypass_b.weight.device, dtype=self.bypass_b.weight.dtype)
                )
            if bias and bias_tensor is not None and self.bypass_b.bias is not None:
                self.bypass_b.bias.copy_(
                    bias_tensor.to(device=self.bypass_b.bias.device, dtype=self.bypass_b.bias.dtype)
                )

    def _run_linear(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.dtype != x.dtype and w.is_floating_point():
            return mod(x.to(w.dtype))
        return mod(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_in = x
        if self.pre_norm is not None:
            pn_w = getattr(self.pre_norm, "weight", None)
            if isinstance(pn_w, torch.Tensor) and pn_w.dtype != x_in.dtype and pn_w.is_floating_point():
                x_in = self.pre_norm(x_in.to(pn_w.dtype))
            else:
                x_in = self.pre_norm(x_in)

        h_lin = self._run_linear(self.bypass_a, x_in)
        y_lin = self._run_linear(self.bypass_b, h_lin)
        if self.bypass_scale != 1.0:
            y_lin = y_lin * self.bypass_scale

        if self.inner_ffn is None:
            return y_lin.to(orig_dtype)

        y_nl = self.inner_ffn(x_in)
        return (y_nl.to(y_lin.dtype) + y_lin).to(orig_dtype)

    def extra_repr(self) -> str:
        mode = "linearized" if self.inner_ffn is None else "hybrid"
        return (
            f"mode={mode}, in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, pre_norm={self.pre_norm is not None}, bypass_scale={self.bypass_scale}"
        )


class SharedBasisTable(nn.Module):
    """Holds a shared orthonormal/low-rank basis matrix referenced by multiple `SharedBasisLinear` layers."""

    def __init__(
        self,
        basis: torch.Tensor,
        basis_id: str = "shared_basis_0",
    ) -> None:
        super().__init__()
        if basis.ndim != 2:
            raise ValueError(f"SharedBasisTable expects 2D basis, got {tuple(basis.shape)}")
        self.basis_id = str(basis_id)
        self.basis = nn.Parameter(basis.detach().clone(), requires_grad=False)

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.basis.shape[0]), int(self.basis.shape[1]))

    def extra_repr(self) -> str:
        return f"basis_id={self.basis_id!r}, shape={tuple(self.basis.shape)}"


class SharedBasisLinear(nn.Module):
    """Drop-in replacement for `nn.Linear` sharing a cross-layer input (`mode='row'`) or output (`mode='col'`) basis."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        mode: str = "row",
        basis_table: SharedBasisTable,
        core_weight: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        has_bias: Optional[bool] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if mode not in ("row", "col"):
            raise ValueError(f"SharedBasisLinear mode must be 'row' or 'col', got {mode!r}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.mode = mode
        self.basis_id = str(basis_table.basis_id)
        self.basis_table = basis_table

        use_bias = (bias is not None) if has_bias is None else bool(has_bias)
        dt = dtype or (core_weight.dtype if core_weight is not None else basis_table.basis.dtype)
        dev = device or (core_weight.device if core_weight is not None else basis_table.basis.device)

        if mode == "row":
            self.core = nn.Linear(self.rank, self.out_features, bias=use_bias, dtype=dt, device=dev)
            self.bias_out: Optional[nn.Parameter] = None
        else:
            self.core = nn.Linear(self.in_features, self.rank, bias=False, dtype=dt, device=dev)
            if use_bias:
                self.bias_out = nn.Parameter(torch.zeros(self.out_features, dtype=dt, device=dev))
            else:
                self.register_parameter("bias_out", None)

        with torch.no_grad():
            if core_weight is not None:
                self.core.weight.copy_(core_weight.to(device=self.core.weight.device, dtype=self.core.weight.dtype))
            if use_bias and bias is not None:
                if mode == "row" and self.core.bias is not None:
                    self.core.bias.copy_(bias.to(device=self.core.bias.device, dtype=self.core.bias.dtype))
                elif mode == "col" and self.bias_out is not None:
                    self.bias_out.copy_(bias.to(device=self.bias_out.device, dtype=self.bias_out.dtype))

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.core.bias if self.mode == "row" else self.bias_out

    @property
    def weight(self) -> torch.Tensor:
        wc = self.core.dequantize_weight() if hasattr(self.core, "dequantize_weight") else self.core.weight
        b = self.basis_table.basis.to(device=wc.device, dtype=wc.dtype)
        if self.mode == "row":
            return wc @ b
        return b @ wc

    def _project_input_cached(self, x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        tls = _get_basis_tls()
        if not tls.enabled or _is_tracing_or_exporting() or torch.is_grad_enabled() or autocast_enabled(x):
            return F.linear(x.to(b.dtype), b)
        ver = versions((x, self.basis_table.basis))
        if ver is None:
            return F.linear(x.to(b.dtype), b)
        key = (id(self.basis_table), id(x), b.dtype)
        hit = tls.cache.get(key)
        if hit is not None:
            cached_x, cached_ver, cached_proj = hit
            if cached_x is x and cached_ver == ver:
                tls.hits += 1
                return cached_proj
        tls.misses += 1
        proj = F.linear(x.to(b.dtype), b)
        if len(tls.cache) >= 8:
            tls.cache.pop(next(iter(tls.cache)))
        tls.cache[key] = (x, ver, proj)
        return proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        b = self.basis_table.basis
        if b.device != x.device:
            b = b.to(x.device)
        if self.mode == "row":
            z = self._project_input_cached(x, b)
            cw = getattr(self.core, "weight", None)
            if isinstance(cw, torch.Tensor) and cw.dtype != z.dtype and cw.is_floating_point():
                z = z.to(cw.dtype)
            return self.core(z).to(orig_dtype)

        cw = getattr(self.core, "weight", None)
        x_in = x.to(cw.dtype) if (isinstance(cw, torch.Tensor) and cw.dtype != x.dtype and cw.is_floating_point()) else x
        z = self.core(x_in)
        y = F.linear(z.to(b.dtype), b)
        if self.bias_out is not None:
            y = y + self.bias_out.to(device=y.device, dtype=y.dtype)
        return y.to(orig_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, mode={self.mode!r}, basis_id={self.basis_id!r}, bias={self.bias is not None}"
        )


class LICMCachedLinear(nn.Module):
    """Loop-Invariant Code Motion wrapper for linear projections over static/invariant inputs."""

    def __init__(
        self,
        inner: nn.Module,
        *,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        table_mode: str = "identity",
        max_cache_len: int = 0,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.in_features = int(in_features if in_features is not None else getattr(inner, "in_features", 0))
        self.out_features = int(out_features if out_features is not None else getattr(inner, "out_features", 0))
        self.table_mode = str(table_mode)
        self.max_cache_len = int(max_cache_len)
        self._kiri_source_pe_path: Optional[str] = None
        self._precomputed_table: Optional[torch.Tensor] = None
        self._source_pe_ref: Optional[torch.Tensor] = None
        self._table_version: Optional[int] = None
        self._last_key: Optional[Tuple[torch.Tensor, Tuple, int]] = None
        self._dependencies: Optional[Tuple] = None
        self._last_out: Optional[torch.Tensor] = None

    @property
    def weight(self) -> torch.Tensor:
        if hasattr(self.inner, "dequantize_weight"):
            return self.inner.dequantize_weight()
        return self.inner.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.inner, "bias", None)

    def invalidate_cache(self) -> None:
        self._precomputed_table = None
        self._last_key = None
        self._last_out = None

    @torch.no_grad()
    def bind_source_table(self, source_pe: torch.Tensor, eager: bool = False) -> None:
        self._source_pe_ref = source_pe
        self.invalidate_cache()
        self._dependencies = self._dependency_key()
        if eager and not autocast_enabled(source_pe):
            self._materialize_table(source_pe.device, source_pe.dtype)

    def _dependency_key(self) -> Optional[Tuple]:
        params = (*self.inner.parameters(), *self.inner.buffers())
        if self._source_pe_ref is not None:
            params += (self._source_pe_ref,)
        return versions(params)

    @torch.no_grad()
    def _materialize_table(self, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self._source_pe_ref is None:
            return None
        pe = self._source_pe_ref.to(device=device, dtype=dtype)
        if self.max_cache_len > 0 and pe.shape[1] > 2 * self.max_cache_len - 1:
            mid = pe.shape[1] // 2
            span = self.max_cache_len - 1
            pe_sub = pe[:, mid - span : mid + span + 1, :].contiguous()
        else:
            pe_sub = pe
        w = getattr(self.inner, "weight", None)
        pe_in = pe_sub.to(w.dtype) if (isinstance(w, torch.Tensor) and w.is_floating_point() and w.dtype != pe_sub.dtype) else pe_sub
        table = self.inner(pe_in).to(dtype).contiguous()
        # A caller may update a returned slice in-place, mutating the table.
        if not table.is_inference():
            self._precomputed_table = table
            self._table_version = table._version
        return table

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_tracing_or_exporting() or torch.is_grad_enabled() or autocast_enabled(x):
            return self.inner(x)

        deps = self._dependency_key()
        if deps is None or deps != self._dependencies:
            self.invalidate_cache()
            self._dependencies = deps
        if deps is None or x.is_inference():
            return self.inner(x)

        if self.table_mode == "rel_pos" and self._source_pe_ref is not None and x.ndim == 3 and x.shape[0] == 1:
            pos_len = int(x.shape[1])
            if pos_len % 2 == 1:
                tbl = self._precomputed_table
                if tbl is None or tbl._version != self._table_version or tbl.device != x.device or tbl.dtype != x.dtype:
                    tbl = self._materialize_table(x.device, x.dtype)
                if tbl is not None and pos_len <= tbl.shape[1]:
                    mid = tbl.shape[1] // 2
                    half = pos_len // 2
                    return tbl[:, mid - half : mid + half + 1, :]

        ver = versions((x,))
        if (
            self._last_key is not None
            and self._last_key[0] is x
            and self._last_key[1] == ver
            and self._last_out is not None
            and self._last_out.device == x.device
            and self._last_key[2] == self._last_out._version
        ):
            return self._last_out

        out = self.inner(x)
        if self.table_mode == "identity" and ver is not None and not out.is_inference():
            self._last_key = (x, ver, out._version)
            self._last_out = out
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"table_mode={self.table_mode!r}, max_cache_len={self.max_cache_len}"
        )


__all__ = [
    "AffineBypassFFN",
    "SharedBasisTable",
    "SharedBasisLinear",
    "LICMCachedLinear",
    "shared_basis_scope",
    "shared_basis_cache_enabled",
    "set_shared_basis_cache",
    "clear_shared_basis_cache",
    "shared_basis_cache_stats",
    "reset_shared_basis_cache_stats",
]
