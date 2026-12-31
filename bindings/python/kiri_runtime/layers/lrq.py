"""Low-rank quantized residual inference modules (`LRQLinear`, `LRQConv1d`)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri_runtime.kernels import fused_lrq_linear


def _mod_weight_2d(m: nn.Module, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if hasattr(m, "dequantize_weight") and callable(m.dequantize_weight):
        w = m.dequantize_weight(dtype=dtype)
    elif hasattr(m, "weight") and m.weight is not None:
        w = m.weight if dtype is None else m.weight.to(dtype)
    else:
        raise TypeError(f"Module {type(m).__name__} exposes neither dequantize_weight() nor .weight")
    if w.ndim == 3 and w.shape[-1] == 1:
        w = w.squeeze(-1)
    return w


def _mod_physical_bytes(m: nn.Module) -> int:
    if hasattr(m, "physical_bytes") and callable(m.physical_bytes):
        return int(m.physical_bytes())
    total = 0
    for p in m.parameters(recurse=True):
        total += int(p.numel()) * int(p.element_size())
    for b in m.buffers(recurse=True):
        total += int(b.numel()) * int(b.element_size())
    return total


def _apply_lrq_branch(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if isinstance(m, nn.Linear) and m.weight.dtype != x.dtype:
        w = m.weight.to(x.dtype)
        b = m.bias.to(x.dtype) if m.bias is not None else None
        return F.linear(x, w, b)
    return m(x)


class LRQLinear(nn.Module):
    """Base quantized linear plus quantized low-rank residual: `base(x) + lrq_u(lrq_v(x))`."""

    use_fused_kernels: bool = True

    def __init__(
        self,
        base: nn.Module,
        lrq_v: nn.Module,
        lrq_u: nn.Module,
        rank: int,
        lrq_bits: int = 8,
        use_fused_kernels: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.lrq_v = lrq_v
        self.lrq_u = lrq_u
        self.in_features = int(getattr(base, "in_features", lrq_v.in_features))
        self.out_features = int(getattr(base, "out_features", lrq_u.out_features))
        self.rank = int(rank)
        self.lrq_bits = int(lrq_bits)
        self.use_fused_kernels = bool(use_fused_kernels)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.base, "bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused_kernels and not x.requires_grad:
            out = fused_lrq_linear(x, self.base, self.lrq_v, self.lrq_u)
            if out is not None:
                return out
        return self.base(x) + _apply_lrq_branch(self.lrq_u, _apply_lrq_branch(self.lrq_v, x))

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else torch.float32
        base_w = _mod_weight_2d(self.base, out_dt)
        u_w = _mod_weight_2d(self.lrq_u, out_dt)
        v_w = _mod_weight_2d(self.lrq_v, out_dt)
        return base_w + (u_w @ v_w)

    def physical_bytes(self) -> int:
        return (
            _mod_physical_bytes(self.base)
            + _mod_physical_bytes(self.lrq_v)
            + _mod_physical_bytes(self.lrq_u)
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, lrq_bits={self.lrq_bits}"
        )


class LRQConv1d(nn.Module):
    """1x1 pointwise Conv1d plus quantized low-rank residual: `base(x) + lrq_u(lrq_v(x.T)).T`."""

    use_fused_kernels: bool = True

    def __init__(
        self,
        base: nn.Module,
        lrq_v: nn.Module,
        lrq_u: nn.Module,
        rank: int,
        lrq_bits: int = 8,
        use_fused_kernels: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.lrq_v = lrq_v
        self.lrq_u = lrq_u
        self.in_channels = int(getattr(base, "in_channels", lrq_v.in_features))
        self.out_channels = int(getattr(base, "out_channels", lrq_u.out_features))
        self.kernel_size = 1
        self.stride = getattr(base, "stride", 1)
        self.padding = getattr(base, "padding", 0)
        self.dilation = getattr(base, "dilation", 1)
        self.groups = 1
        self.rank = int(rank)
        self.lrq_bits = int(lrq_bits)
        self.use_fused_kernels = bool(use_fused_kernels)

    def _is_pointwise_1x1(self) -> bool:
        return (
            self.groups == 1
            and self.stride in (1, (1,))
            and self.padding in (0, (0,), "valid")
            and self.dilation in (1, (1,))
        )

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.base, "bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused_kernels and not x.requires_grad and x.ndim == 3 and self._is_pointwise_1x1():
            x_t = x.transpose(1, 2).contiguous()
            out = fused_lrq_linear(x_t, self.base, self.lrq_v, self.lrq_u)
            if out is not None:
                return out.transpose(1, 2)
        x_t = x.transpose(1, 2)
        res = _apply_lrq_branch(self.lrq_u, _apply_lrq_branch(self.lrq_v, x_t)).transpose(1, 2)
        return self.base(x) + res

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else torch.float32
        base_w = _mod_weight_2d(self.base, out_dt)
        u_w = _mod_weight_2d(self.lrq_u, out_dt)
        v_w = _mod_weight_2d(self.lrq_v, out_dt)
        return (base_w + (u_w @ v_w)).reshape(self.out_channels, self.in_channels, 1)

    def physical_bytes(self) -> int:
        return (
            _mod_physical_bytes(self.base)
            + _mod_physical_bytes(self.lrq_v)
            + _mod_physical_bytes(self.lrq_u)
        )

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size=1, rank={self.rank}, lrq_bits={self.lrq_bits}"
        )


__all__ = ["LRQLinear", "LRQConv1d"]
