"""Cross-tower residual quantization layers (`CrossResidualLinear`, `CrossResidualEmbedding`).

Represents a correlated target layer (e.g., Caption ModernBERT initialized from the same
checkpoint as Text ModernBERT) as a scaled reference to a shared frozen/quantized `base`
layer plus a low-bitrate residual `delta` layer:

    y = base(x) * alpha + delta(x)

When exported with `export_kiri_bundle`, `base` weights are globally deduplicated by
`data_ptr` across functions so the correlated tower only pays for the compact `delta`.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _dequant_linear_weight(mod: nn.Module, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if hasattr(mod, "dequantize_weight"):
        return mod.dequantize_weight(dtype=dtype)
    if isinstance(mod, nn.Linear):
        return mod.weight.detach().to(dtype=dtype)
    raise TypeError(f"Unsupported base linear module for CrossResidualLinear: {type(mod)!r}")


def _dequant_embedding_rows(mod: nn.Module, r0: int, r1: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    idx = torch.arange(r0, r1, device=_module_device(mod), dtype=torch.long)
    with torch.no_grad():
        return mod(idx).to(dtype=dtype)


def _module_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


class CrossResidualLinear(nn.Module):
    """Scaled shared-base linear layer plus low-bitrate residual delta linear.

    Stores `base` as a non-registered shared reference (`_shared_base`) so owning-tower
    parameter iteration, optimizers, and `state_dict()` never double-count or mutate `base`.
    """

    def __init__(
        self,
        base: nn.Module,
        delta: nn.Module,
        alpha: torch.Tensor,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_shared_base", base)
        self.delta = delta
        out_f = int(alpha.numel())
        self.alpha = nn.Parameter(alpha.detach().to(torch.float32).reshape(out_f).contiguous())
        self.in_features = int(getattr(base, "in_features", getattr(delta, "in_features", 0)))
        self.out_features = out_f

    @property
    def base(self) -> nn.Module:
        return object.__getattribute__(self, "_shared_base")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta_out = self.delta(x)
        a = self.alpha.to(device=base_out.device, dtype=base_out.dtype)
        return base_out * a + delta_out

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = dtype if dtype is not None else torch.float32
        wb = _dequant_linear_weight(self.base, dtype=dt)
        wd = _dequant_linear_weight(self.delta, dtype=dt).to(device=wb.device, dtype=dt)
        return wb * self.alpha.to(device=wb.device, dtype=dt).unsqueeze(1) + wd

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        target: nn.Linear,
        base: nn.Module,
        encode_delta_fn: Callable[[torch.Tensor, Optional[torch.Tensor]], nn.Module],
        *,
        per_row: bool = True,
    ) -> "CrossResidualLinear":
        """Build `CrossResidualLinear` by projecting `target.weight` onto `base` and encoding residual."""
        wt = target.weight.detach().to(dtype=torch.float32)
        dev = wt.device
        wb = _dequant_linear_weight(base, dtype=torch.float32).to(device=dev)
        if wt.shape != wb.shape:
            raise ValueError(f"Shape mismatch: target {tuple(wt.shape)} vs base {tuple(wb.shape)}")

        if per_row:
            num = (wt * wb).sum(dim=1)
            den = (wb * wb).sum(dim=1).clamp_min(1e-8)
            alpha = (num / den).clamp(-4.0, 4.0)
        else:
            num = (wt * wb).sum()
            den = (wb * wb).sum().clamp_min(1e-8)
            alpha = (num / den).clamp(-4.0, 4.0).expand(wt.shape[0]).clone()

        residual = wt - alpha.unsqueeze(1) * wb

        bias: Optional[torch.Tensor] = None
        if target.bias is not None:
            bias = target.bias.detach().to(device=dev, dtype=torch.float32).clone()
        base_bias = getattr(base, "bias", None)
        if base_bias is not None:
            bb = base_bias.detach().to(device=dev, dtype=torch.float32)
            bias = (-alpha * bb) if bias is None else (bias - alpha * bb)

        delta = encode_delta_fn(residual, bias)
        return cls(base=base, delta=delta, alpha=alpha).to(dev)


class CrossResidualEmbedding(nn.Module):
    """Scaled shared-base embedding table plus low-bitrate residual delta embedding.

    Stores `base` as a non-registered shared reference (`_shared_base`) so owning-tower
    parameter iteration, optimizers, and `state_dict()` never double-count or mutate `base`.
    """

    def __init__(
        self,
        base: nn.Module,
        delta: nn.Module,
        alpha: torch.Tensor,
        *,
        num_embeddings: Optional[int] = None,
        embedding_dim: Optional[int] = None,
        padding_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_shared_base", base)
        self.delta = delta
        d = int(alpha.numel())
        self.alpha = nn.Parameter(alpha.detach().to(torch.float32).reshape(d).contiguous())
        self.num_embeddings = int(
            num_embeddings if num_embeddings is not None else getattr(delta, "num_embeddings", getattr(base, "num_embeddings", 0))
        )
        self.embedding_dim = int(embedding_dim if embedding_dim is not None else d)
        self.padding_idx = padding_idx

    @property
    def base(self) -> nn.Module:
        return object.__getattribute__(self, "_shared_base")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        base_out = self.base(input_ids)
        delta_out = self.delta(input_ids)
        a = self.alpha.to(device=base_out.device, dtype=base_out.dtype)
        return base_out * a + delta_out

    @classmethod
    @torch.no_grad()
    def from_embedding(
        cls,
        target: nn.Embedding,
        base: nn.Module,
        encode_delta_fn: Callable[[nn.Embedding], nn.Module],
        *,
        chunk_rows: int = 8192,
    ) -> "CrossResidualEmbedding":
        """Build `CrossResidualEmbedding` by solving per-dim `alpha` in chunks and encoding residual."""
        et = target.weight.detach()
        v_t, d_t = int(et.shape[0]), int(et.shape[1])
        v_b = int(getattr(base, "num_embeddings", et.shape[0]))
        d_b = int(getattr(base, "embedding_dim", d_t))
        if d_t != d_b:
            raise ValueError(f"Embedding dim mismatch: target {d_t} vs base {d_b}")
        if v_t > v_b:
            raise ValueError(f"Target vocab ({v_t}) must be <= base vocab ({v_b}) for CrossResidualEmbedding")

        dev = _module_device(target)
        num = torch.zeros(d_t, device=dev, dtype=torch.float64)
        den = torch.zeros(d_t, device=dev, dtype=torch.float64)
        for r0 in range(0, v_t, chunk_rows):
            r1 = min(v_t, r0 + chunk_rows)
            wt = et[r0:r1].to(device=dev, dtype=torch.float32)
            wb = _dequant_embedding_rows(base, r0, r1, dtype=torch.float32).to(device=dev)
            num += (wt * wb).double().sum(dim=0)
            den += (wb * wb).double().sum(dim=0)
        alpha = (num / den.clamp_min(1e-8)).clamp(-4.0, 4.0).float()

        res_w = torch.empty((v_t, d_t), device="cpu", dtype=torch.float32)
        for r0 in range(0, v_t, chunk_rows):
            r1 = min(v_t, r0 + chunk_rows)
            wt = et[r0:r1].to(device=dev, dtype=torch.float32)
            wb = _dequant_embedding_rows(base, r0, r1, dtype=torch.float32).to(device=dev)
            res_w[r0:r1] = (wt - wb * alpha.unsqueeze(0)).cpu()

        tmp_emb = nn.Embedding(v_t, d_t, padding_idx=target.padding_idx)
        tmp_emb.weight.data.copy_(res_w)
        delta = encode_delta_fn(tmp_emb)
        return cls(
            base=base,
            delta=delta,
            alpha=alpha,
            num_embeddings=v_t,
            embedding_dim=d_t,
            padding_idx=target.padding_idx,
        ).to(dev)


__all__ = ["CrossResidualLinear", "CrossResidualEmbedding"]
