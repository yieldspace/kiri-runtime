"""Reusable PyTorch modules for universal speech, audio, TTS, and LLM Graph IR ops.

Each module executes standard PyTorch math eagerly and exports directly to its
matching KIRI Graph IR v1 op (`rel_shift`, `stft`, `istft`, `length_regulate`,
`kv_cache_update`).
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn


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
    is provided, sizes the exported static arena buffer to `max_len` (and pads or
    truncates in PyTorch when `pad_to_max_len=True`).
    """

    def __init__(self, *, max_len: Optional[int] = None, pad_to_max_len: bool = False) -> None:
        super().__init__()
        self.max_len = int(max_len) if max_len is not None else None
        self.pad_to_max_len = bool(pad_to_max_len)

    def forward(self, x: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            if durations.ndim != 1 or int(durations.shape[0]) != int(x.shape[0]):
                raise ValueError(
                    f"LengthRegulate durations shape {tuple(durations.shape)} must match [T]={int(x.shape[0])}"
                )
            dur_int = torch.round(durations).to(torch.int64).clamp(min=0)
            seq = torch.repeat_interleave(x, dur_int, dim=0)
            if self.max_len is not None:
                if self.pad_to_max_len:
                    out = x.new_zeros((self.max_len, int(x.shape[1])))
                    take = min(int(seq.shape[0]), self.max_len)
                    if take > 0:
                        out[:take] = seq[:take]
                    return out
                if int(seq.shape[0]) > self.max_len:
                    return seq[: self.max_len]
            return seq

        if x.ndim != 3:
            raise ValueError(f"LengthRegulate expects 3D [B, T, D] or 2D [T, D] input, got shape {tuple(x.shape)}")
        if durations.ndim != 2 or tuple(durations.shape) != tuple(x.shape[:2]):
            raise ValueError(
                f"LengthRegulate durations shape {tuple(durations.shape)} must match [B, T]={tuple(x.shape[:2])}"
            )
        bsz, _t_in, dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        dur_int = torch.round(durations).to(torch.int64).clamp(min=0)
        expanded = [torch.repeat_interleave(x[b], dur_int[b], dim=0) for b in range(bsz)]
        cur_max = max((int(e.shape[0]) for e in expanded), default=0)
        if self.max_len is not None:
            target_len = self.max_len if self.pad_to_max_len else min(cur_max, self.max_len)
        else:
            target_len = cur_max
        out = x.new_zeros((bsz, target_len, dim))
        for b, seq in enumerate(expanded):
            take = min(int(seq.shape[0]), target_len)
            if take > 0:
                out[b, :take] = seq[:take]
        return out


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

    def reset_state(self) -> None:
        """Reset cached frames and write cursor to 0."""
        self._cache = None
        self._pos = 0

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

        if self._pos + t_new <= self.max_len:
            idx = [slice(None)] * x.ndim
            idx[ax] = slice(self._pos, self._pos + t_new)
            self._cache[tuple(idx)] = x
            self._pos += t_new
            return self._cache.narrow(ax, 0, self._pos).clone()

        if not self.ring:
            raise ValueError(
                f"KVCacheUpdate overflow: cur_len={self._pos} + t_new={t_new} > max_len={self.max_len}"
            )

        if t_new >= self.max_len:
            self._cache.copy_(x.narrow(ax, t_new - self.max_len, self.max_len))
            self._pos = self.max_len
            return self._cache.clone()

        keep = self.max_len - t_new
        prev_tail = self._cache.narrow(ax, self._pos - keep, keep).clone()
        idx_head = [slice(None)] * x.ndim
        idx_head[ax] = slice(0, keep)
        self._cache[tuple(idx_head)] = prev_tail
        idx_tail = [slice(None)] * x.ndim
        idx_tail[ax] = slice(keep, self.max_len)
        self._cache[tuple(idx_tail)] = x
        self._pos = self.max_len
        return self._cache.clone()


__all__ = [
    "RelShift",
    "STFT",
    "ISTFT",
    "LengthRegulate",
    "KVCacheUpdate",
]
