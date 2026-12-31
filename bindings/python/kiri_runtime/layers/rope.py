"""Rotary Position Embedding (`RoPE`) inference layer for `kiri_runtime`."""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn


class RoPE(nn.Module):
    """Precomputed Rotary Position Embedding (RoPE) module.

    Supports both standard split-half rotation (`interleaved=False`, Llama/Conformer style)
    and adjacent even/odd pair rotation (`interleaved=True`, GPT-J/RoFormer style).

    By default expects inputs of shape `(B, H, T, D)` (`seq_dim=-2`), or `(B, T, H, D)`
    when `seq_dim=1` (or `-3`).
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 4096,
        base: float = 10000.0,
        *,
        interleaved: bool = False,
        seq_dim: int = -2,
    ) -> None:
        super().__init__()
        d = int(head_dim)
        if d <= 0 or (d % 2) != 0:
            raise ValueError(f"RoPE head_dim must be a positive even integer, got {head_dim}")
        self.head_dim = d
        self.max_seq_len = int(max_seq_len)
        self.base = float(base)
        self.interleaved = bool(interleaved)
        self.seq_dim = int(seq_dim)

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, d, 2, dtype=torch.float32) / float(d))
        )
        t = torch.arange(self.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)
        self.register_buffer("cos_cached", torch.cos(freqs).contiguous(), persistent=True)
        self.register_buffer("sin_cached", torch.sin(freqs).contiguous(), persistent=True)

    def forward(
        self,
        x: torch.Tensor,
        offset: Union[int, torch.Tensor] = 0,
        *,
        pos_offset: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if x.shape[-1] != self.head_dim:
            raise ValueError(f"RoPE expected last dim {self.head_dim}, got {x.shape[-1]}")
        sd = self.seq_dim if self.seq_dim >= 0 else (x.ndim + self.seq_dim)
        if sd < 0 or sd >= x.ndim - 1:
            raise ValueError(f"Invalid seq_dim={self.seq_dim} for tensor of rank {x.ndim}")
        seq_len = int(x.shape[sd])
        off_arg = pos_offset if pos_offset is not None else offset
        if isinstance(off_arg, torch.Tensor):
            off = int(off_arg.reshape(-1)[0].item())
        else:
            off = int(off_arg)
        if off < 0 or off + seq_len > self.max_seq_len:
            raise ValueError(
                f"RoPE sequence range [{off}, {off + seq_len}) exceeds max_seq_len={self.max_seq_len}"
            )

        cos = self.cos_cached[off : off + seq_len].to(device=x.device, dtype=x.dtype)
        sin = self.sin_cached[off : off + seq_len].to(device=x.device, dtype=x.dtype)

        # Broadcast cos/sin (T, D/2) to match x rank with sequence at `sd` and half-dim at -1
        view_shape = [1] * x.ndim
        view_shape[sd] = seq_len
        view_shape[-1] = self.head_dim // 2
        cos = cos.view(*view_shape)
        sin = sin.view(*view_shape)

        if self.interleaved:
            x_even = x[..., 0::2]
            x_odd = x[..., 1::2]
            out_even = x_even * cos - x_odd * sin
            out_odd = x_odd * cos + x_even * sin
            return torch.stack((out_even, out_odd), dim=-1).flatten(-2)

        half = self.head_dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    def extra_repr(self) -> str:
        return (
            f"head_dim={self.head_dim}, max_seq_len={self.max_seq_len}, "
            f"base={self.base}, interleaved={self.interleaved}, seq_dim={self.seq_dim}"
        )


__all__ = ["RoPE"]
