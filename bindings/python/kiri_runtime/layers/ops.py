"""Reusable PyTorch modules for universal speech, audio, TTS, and LLM Graph IR ops.

Each module executes standard PyTorch math eagerly and exports directly to its
matching KIRI Graph IR v1 op (`rel_shift`, `stft`, `istft`, `length_regulate`,
`kv_cache_update`).
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    # Multi-row F.linear can silently drop the bias on virtualized MPS
    # (pytorch/pytorch#212046). Use addmm to keep a single rounding step.
    if bias is not None and x.device.type == "mps" and x.ndim >= 2:
        out = torch.addmm(bias, x.flatten(0, -2), weight.t())
        return out.reshape(x.shape[:-1] + (weight.size(0),))
    return torch.nn.functional.linear(x, weight, bias)


class RelShift(nn.Module):
    """Relative positional attention shift (`rel_shift` Graph IR op).

    Applies the Conformer / Transformer-XL relative position shift along the
    last two axes of an input tensor `[..., T, L_pos]` (typically `L_pos = 2*T - 1`)
    and returns `[..., T, out_len]` where `out_len` defaults to `T`.
    """

    def __init__(self, out_len: Optional[int] = None) -> None:
        super().__init__()
        self.out_len = int(out_len) if out_len is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError(f"RelShift expects input with ndim >= 2, got shape {tuple(x.shape)}")
        prefix = x.shape[:-2]
        t_q, pos_len = int(x.shape[-2]), int(x.shape[-1])
        eff_out = self.out_len if self.out_len is not None else t_q
        if eff_out <= 0 or eff_out > pos_len:
            raise ValueError(f"RelShift out_len={eff_out} must be in [1, {pos_len}]")
        zero_pad = torch.zeros((*prefix, t_q, 1), device=x.device, dtype=x.dtype)
        x_padded = torch.cat([zero_pad, x], dim=-1)
        x_padded = x_padded.reshape(*prefix, pos_len + 1, t_q)
        shifted = x_padded[..., 1:, :].reshape(*prefix, t_q, pos_len)
        return shifted[..., :eff_out].contiguous()


class STFT(nn.Module):
    """Short-Time Fourier Transform (`stft` Graph IR op).

    Given a real waveform `[B, L]` or `[L]`, computes:
      - `mode="complex"`: `[B, 2, n_bins, n_frames]` (or `[2, n_bins, n_frames]`),
        channel 0 = real, channel 1 = imag.
      - `mode="magnitude"` (`"mag"`): `[B, n_bins, n_frames]` (or `[n_bins, n_frames]`).
      - `mode="power"`: `[B, n_bins, n_frames]` (or `[n_bins, n_frames]`).
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: Optional[int] = None,
        win_length: Optional[int] = None,
        *,
        window: Optional[torch.Tensor] = None,
        center: bool = True,
        pad_mode: str = "reflect",
        normalized: bool = False,
        mode: str = "complex",
    ) -> None:
        super().__init__()
        mode_norm = str(mode).lower()
        if mode_norm not in ("complex", "magnitude", "mag", "power"):
            raise ValueError(f"Unsupported STFT mode={mode!r}; expected 'complex', 'magnitude', or 'power'")
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length) if hop_length is not None else max(1, self.n_fft // 4)
        self.win_length = int(win_length) if win_length is not None else self.n_fft
        self.center = bool(center)
        self.pad_mode = str(pad_mode)
        self.normalized = bool(normalized)
        self.mode = "magnitude" if mode_norm == "mag" else mode_norm
        if window is None:
            win = torch.hann_window(self.win_length, dtype=torch.float32)
        else:
            win = window.detach().to(torch.float32).clone()
        self.register_buffer("window", win)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim not in (1, 2):
            raise ValueError(f"STFT expects 1D [L] or 2D [B, L] input, got shape {tuple(x.shape)}")
        win = self.window.to(device=x.device, dtype=x.dtype) if self.window is not None else None
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=win,
            center=self.center,
            pad_mode=self.pad_mode,
            normalized=self.normalized,
            onesided=True,
            return_complex=True,
        )
        if self.mode == "complex":
            return torch.stack([spec.real, spec.imag], dim=-3).contiguous()
        if self.mode == "magnitude":
            return spec.abs()
        return spec.real.square() + spec.imag.square()


class ISTFT(nn.Module):
    """Inverse Short-Time Fourier Transform (`istft` Graph IR op).

    Reconstructs a real waveform `[B, L]` or `[L]` from either:
      - A single complex real/imag tensor `[B, 2, n_bins, n_frames]` (or `[2, n_bins, n_frames]`), or
      - Two `(magnitude, phase)` tensors `[B, n_bins, n_frames]` (or `[n_bins, n_frames]`).
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: Optional[int] = None,
        win_length: Optional[int] = None,
        *,
        window: Optional[torch.Tensor] = None,
        center: bool = True,
        normalized: bool = False,
        length: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length) if hop_length is not None else max(1, self.n_fft // 4)
        self.win_length = int(win_length) if win_length is not None else self.n_fft
        self.center = bool(center)
        self.normalized = bool(normalized)
        self.length = int(length) if length is not None else None
        if window is None:
            win = torch.hann_window(self.win_length, dtype=torch.float32)
        else:
            win = window.detach().to(torch.float32).clone()
        self.register_buffer("window", win)

    def forward(
        self,
        spec_or_mag: torch.Tensor,
        phase: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        win = (
            self.window.to(device=spec_or_mag.device, dtype=spec_or_mag.dtype)
            if self.window is not None
            else None
        )
        if phase is not None:
            if spec_or_mag.ndim not in (2, 3) or spec_or_mag.shape != phase.shape:
                raise ValueError(
                    f"ISTFT(mag, phase) expects matching 2D/3D shapes, got {tuple(spec_or_mag.shape)} and {tuple(phase.shape)}"
                )
            c_spec = torch.polar(spec_or_mag, phase)
        else:
            if spec_or_mag.ndim == 4 and int(spec_or_mag.shape[1]) == 2:
                c_spec = torch.complex(spec_or_mag[:, 0], spec_or_mag[:, 1])
            elif spec_or_mag.ndim == 3 and int(spec_or_mag.shape[0]) == 2:
                c_spec = torch.complex(spec_or_mag[0], spec_or_mag[1])
            else:
                raise ValueError(
                    f"ISTFT complex input expects [B, 2, n_bins, n_frames] or [2, n_bins, n_frames], "
                    f"got shape {tuple(spec_or_mag.shape)}"
                )
        return torch.istft(
            c_spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=win,
            center=self.center,
            normalized=self.normalized,
            onesided=True,
            length=self.length,
        )


class LengthRegulate(nn.Module):
    """Duration-based frame expansion for non-autoregressive TTS (`length_regulate` Graph IR op).

    Expands `[B, T_in, D]` (or `[T_in, D]`) encoder frames according to `[B, T_in]`
    (or `[T_in]`) durations into `[B, T_out, D]` (or `[T_out, D]`). When `max_len`
    is provided, it caps the sequence length. `pad_to_max_len=True` also
    zero-pads shorter outputs to that length.
    """

    def __init__(self, *, max_len: Optional[int] = None, pad_to_max_len: bool = False) -> None:
        super().__init__()
        self.max_len = int(max_len) if max_len is not None else None
        if self.max_len is not None and not 0 <= self.max_len <= 2**31 - 1:
            raise ValueError("max_len must be a non-negative 32-bit length")
        self.pad_to_max_len = bool(pad_to_max_len)

    def forward(self, x: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
        if x.ndim not in (2, 3) or tuple(durations.shape) != tuple(x.shape[:-1]):
            raise ValueError("LengthRegulate expects [T,D] or [B,T,D] with a duration per input frame")
        # Cap the prefix sums before allocating, including a partially
        # repeated final frame. Limiting only the output can exhaust memory.
        counts = durations.round() if durations.is_floating_point() else durations
        counts = counts.clamp(min=0, max=self.max_len).to(torch.int64)
        if self.max_len is not None:
            ends = counts.cumsum(-1).clamp(max=self.max_len)
            counts = torch.diff(ends, dim=-1, prepend=torch.zeros_like(ends[..., :1]))

        single = x.ndim == 2
        values = x.unsqueeze(0) if single else x
        counts = counts.unsqueeze(0) if single else counts
        sequences = [torch.repeat_interleave(row, count, dim=0) for row, count in zip(values, counts)]
        if self.max_len is not None and self.pad_to_max_len:
            length = self.max_len
        else:
            length = max((seq.shape[0] for seq in sequences), default=0)
        if single and sequences[0].shape[0] == length:
            return sequences[0]
        out = x.new_zeros((values.shape[0], length, x.shape[-1]))
        for b, seq in enumerate(sequences):
            out[b, :seq.shape[0]] = seq
        return out[0] if single else out


class KVCacheUpdate(nn.Module):
    """Stateful KV-cache append/update module (`kv_cache_update` Graph IR op).

    Maintains a pre-bounded `[..., max_len, ...]` cache along `axis` (default `2`
    for `[B, H_kv, T, D]`), appends incoming frames at the current cursor (or wraps
    as a sliding window when `ring=True`), and returns the active cache prefix.
    Call `reset_state()` between independent sequences.
    """

    def __init__(
        self,
        max_len: int,
        *,
        axis: int = 2,
        slot: Optional[str] = None,
        ring: bool = False,
    ) -> None:
        super().__init__()
        if int(max_len) <= 0:
            raise ValueError(f"max_len must be > 0, got {max_len}")
        self.max_len = int(max_len)
        self.axis = int(axis)
        self.slot = str(slot) if slot is not None else None
        self.ring = bool(ring)
        self._cache: Optional[torch.Tensor] = None
        self._pos: int = 0
        self._start: int = 0

    def reset_state(self) -> None:
        """Reset cached frames and write cursor to 0."""
        self._cache = None
        self._pos = self._start = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ax = self.axis % x.ndim
        t_new = int(x.shape[ax])
        cache_shape = list(x.shape)
        cache_shape[ax] = self.max_len
        if (
            self._cache is None
            or list(self._cache.shape) != cache_shape
            or self._cache.device != x.device
            or self._cache.dtype != x.dtype
        ):
            self._cache = x.new_zeros(cache_shape)
            self._pos = self._start = 0

        if not self.ring and self._pos + t_new > self.max_len:
            raise ValueError(
                f"KVCacheUpdate overflow: cur_len={self._pos} + t_new={t_new} > max_len={self.max_len}"
            )
        if t_new >= self.max_len:
            self._cache.copy_(x.narrow(ax, t_new - self.max_len, self.max_len))
            self._pos, self._start = self.max_len, 0
        else:
            pos = (self._start + self._pos) % self.max_len
            first = min(t_new, self.max_len - pos)
            self._cache.narrow(ax, pos, first).copy_(x.narrow(ax, 0, first))
            if first < t_new:
                self._cache.narrow(ax, 0, t_new - first).copy_(x.narrow(ax, first, t_new - first))
            self._pos = min(self.max_len, self._pos + t_new)
            if self._pos == self.max_len:
                self._start = (pos + t_new) % self.max_len

        if not self._start:
            return self._cache.narrow(ax, 0, self._pos).clone()
        return torch.cat((
            self._cache.narrow(ax, self._start, self.max_len - self._start),
            self._cache.narrow(ax, 0, self._start),
        ), dim=ax)


__all__ = [
    "RelShift",
    "STFT",
    "ISTFT",
    "LengthRegulate",
    "KVCacheUpdate",
]
