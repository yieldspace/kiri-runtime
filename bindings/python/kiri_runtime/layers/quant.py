"""Packed INT4 / INT8 / FP16 quantized PyTorch inference layers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri_runtime.kernels import fused_w4_linear, fused_w8_linear
from .ops import _linear


@dataclass(frozen=True)
class QuantSpec:
    """Canonical quantization specification."""

    bits: int = 16
    group_size: int = 128
    symmetric: bool = True
    scale_bits: int = 16
    zp_bits: int = 16
    mse_scale_search: bool = True
    use_fwht: bool = False
    fwht_block_size: int = 128
    fwht_seed: int = 0

    def __post_init__(self) -> None:
        if self.bits not in (4, 8, 16):
            raise ValueError(f"bits must be one of {{4, 8, 16}}, got {self.bits}")
        if self.group_size != -1 and self.group_size < 1:
            raise ValueError(f"group_size must be >= 1 or -1 (per-row), got {self.group_size}")
        if self.scale_bits not in (16, 32):
            raise ValueError(f"scale_bits must be 16 or 32, got {self.scale_bits}")
        if self.zp_bits not in (8, 16, 32):
            raise ValueError(f"zp_bits must be 8, 16, or 32, got {self.zp_bits}")
        if self.fwht_block_size != 0 and (
            self.fwht_block_size < 8 or (self.fwht_block_size & (self.fwht_block_size - 1)) != 0
        ):
            raise ValueError(
                f"fwht_block_size must be 0 or a power of 2 >= 8, got {self.fwht_block_size}"
            )

    @property
    def qmin(self) -> int:
        if self.bits == 4:
            return -8 if self.symmetric else 0
        if self.bits == 8:
            return -127 if self.symmetric else -128
        return 0

    @property
    def qmax(self) -> int:
        if self.bits == 4:
            return 7 if self.symmetric else 15
        if self.bits == 8:
            return 127
        return 0

    @property
    def q_pos(self) -> int:
        if self.bits == 4:
            return 7 if self.symmetric else 15
        if self.bits == 8:
            return 127
        return 1

    @property
    def scale_dtype(self) -> torch.dtype:
        return torch.float16 if self.scale_bits == 16 else torch.float32

    @property
    def zp_dtype(self) -> torch.dtype:
        if self.zp_bits == 16:
            return torch.float16
        if self.zp_bits == 32:
            return torch.float32
        return torch.int8


QuantConfig = QuantSpec


def _effective_group_size(n_in: int, spec: QuantSpec) -> int:
    if spec.group_size <= 0 or spec.group_size >= n_in:
        return max(1, int(n_in))
    return int(spec.group_size)


def _num_groups(n_in: int, spec: QuantSpec) -> int:
    g = _effective_group_size(n_in, spec)
    return int(math.ceil(n_in / g))


def _min_scale(spec: QuantSpec) -> float:
    if spec.scale_dtype == torch.float16:
        return float(2.0 ** -24)
    return 1e-12


def weight_bytes(n_out: int, n_in: int, spec: QuantSpec) -> int:
    """Exact physical packed buffer byte footprint matching `QuantizedLinear` / `QuantizedConv1d`."""
    n_out = int(n_out)
    n_in = int(n_in)
    if spec.bits == 16:
        return n_out * n_in * 2
    if spec.bits == 8:
        qw_bytes = n_out * n_in
    elif spec.bits == 4:
        qw_bytes = n_out * ((n_in + 1) // 2)
    else:
        raise ValueError(f"Unsupported bits: {spec.bits}")
    ng = _num_groups(n_in, spec)
    scale_bytes = n_out * ng * (spec.scale_bits // 8)
    zp_bytes = 0 if spec.symmetric else n_out * ng * (spec.zp_bits // 8)
    return qw_bytes + scale_bytes + zp_bytes


def pack_int4(q_int: torch.Tensor, symmetric: bool = True) -> torch.Tensor:
    """Pack integer codes `(n_out, n_in)` into uint8 nibbles `(n_out, ceil(n_in / 2))`."""
    if q_int.ndim != 2:
        raise ValueError(f"pack_int4 expects 2D tensor, got {tuple(q_int.shape)}")
    _n_out, n_in = q_int.shape
    q16 = q_int.to(torch.int16)
    u = (q16 + 8).clamp(0, 15).to(torch.uint8) if symmetric else q16.clamp(0, 15).to(torch.uint8)
    if n_in % 2 == 1:
        u = F.pad(u, (0, 1), value=0)
    low = u[:, 0::2] & 0x0F
    high = (u[:, 1::2] & 0x0F) << 4
    return (low | high).contiguous()


def unpack_int4(packed: torch.Tensor, n_in: int, symmetric: bool = True) -> torch.Tensor:
    """Unpack uint8 nibbles `(n_out, ceil(n_in / 2))` back into `int8 (n_out, n_in)`."""
    n_out = packed.shape[0]
    low = (packed & 0x0F).to(torch.int8)
    high = ((packed >> 4) & 0x0F).to(torch.int8)
    unpacked = torch.stack((low, high), dim=2).reshape(n_out, -1)[:, :n_in]
    if symmetric:
        unpacked = unpacked - 8
    return unpacked.contiguous()


def dct_sign_orthogonal(
    r: int,
    seed: int = 0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Exact orthonormal sign-flipped DCT-II matrix of size `(r, r)` for any integer `r >= 1`."""
    r = int(r)
    if r < 1:
        raise ValueError(f"r must be >= 1, got {r}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = (torch.randint(0, 2, (r,), generator=gen, dtype=torch.int64) * 2 - 1).to(torch.float64)
    if r == 1:
        q = signs.reshape(1, 1)
    else:
        n = torch.arange(r, dtype=torch.float64).unsqueeze(0)
        k = torch.arange(r, dtype=torch.float64).unsqueeze(1)
        c = torch.cos(math.pi * (n + 0.5) * k / float(r)) * math.sqrt(2.0 / float(r))
        c[0, :] *= 1.0 / math.sqrt(2.0)
        q = c * signs.unsqueeze(0)
    target_dt = (
        torch.float32
        if (device is not None and torch.device(device).type == "mps" and dtype == torch.float64)
        else dtype
    )
    return q.to(device=device, dtype=target_dt)


def _expand_group_params(
    params: torch.Tensor,
    n_in: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    ng = params.shape[1]
    if ng == 1:
        return params.to(dtype).expand(-1, n_in)
    return params.to(dtype).repeat_interleave(group_size, dim=1)[:, :n_in]


def _fwht_transform(x: torch.Tensor, *, seed: int, inverse: bool, block_size: int) -> torch.Tensor:
    from kiri_runtime.layers.seed_vq import fwht_transform

    return fwht_transform(x, seed=seed, inverse=inverse, block_size=block_size)


_PACKED_BUFFER_NAMES = frozenset({"qweight", "qweight_packed", "scales", "zeros", "weight_fp16"})


class _QuantizedModuleBase(nn.Module):
    """Shared pure-inference buffer packing and dequantization logic."""

    def _apply(self, fn, recurse=True):
        saved_bufs = {
            k: v
            for k, v in self._buffers.items()
            if v is not None and k in _PACKED_BUFFER_NAMES
        }
        for k in saved_bufs:
            del self._buffers[k]
        try:
            res = super()._apply(fn, recurse=recurse)
        finally:
            for k, orig_buf in saved_bufs.items():
                probe = fn(torch.empty((1,), dtype=torch.float32, device=orig_buf.device))
                if probe.device != orig_buf.device:
                    self._buffers[k] = orig_buf.to(device=probe.device).contiguous()
                else:
                    self._buffers[k] = orig_buf
        return res

    def _init_quant_buffers(
        self,
        n_out: int,
        n_in: int,
        spec: QuantSpec,
        *,
        q_int: Optional[torch.Tensor] = None,
        qweight_packed: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        zeros: Optional[torch.Tensor] = None,
        weight_fp16: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        self.spec = spec
        self._n_out = int(n_out)
        self._n_in = int(n_in)

        if spec.bits == 16:
            w16 = (
                weight_fp16.to(torch.float16)
                if weight_fp16 is not None
                else torch.zeros((n_out, n_in), dtype=torch.float16)
            )
            self.register_buffer("weight_fp16", w16.contiguous())
        elif spec.bits == 8:
            ng = _num_groups(n_in, spec)
            qw = q_int.to(torch.int8) if q_int is not None else torch.zeros((n_out, n_in), dtype=torch.int8)
            sc = (
                scales.to(spec.scale_dtype)
                if scales is not None
                else torch.ones((n_out, ng), dtype=spec.scale_dtype)
            )
            self.register_buffer("qweight", qw.contiguous())
            self.register_buffer("scales", sc.contiguous())
            if not spec.symmetric:
                zp = (
                    zeros.to(spec.zp_dtype)
                    if zeros is not None
                    else torch.zeros((n_out, ng), dtype=spec.zp_dtype)
                )
                self.register_buffer("zeros", zp.contiguous())
        elif spec.bits == 4:
            ng = _num_groups(n_in, spec)
            packed_in = (n_in + 1) // 2
            if qweight_packed is not None:
                qp = qweight_packed.to(torch.uint8)
            elif q_int is not None:
                qp = pack_int4(q_int, symmetric=spec.symmetric)
            else:
                qp = torch.zeros((n_out, packed_in), dtype=torch.uint8)
            sc = (
                scales.to(spec.scale_dtype)
                if scales is not None
                else torch.ones((n_out, ng), dtype=spec.scale_dtype)
            )
            self.register_buffer("qweight_packed", qp.contiguous())
            self.register_buffer("scales", sc.contiguous())
            if not spec.symmetric:
                zp = (
                    zeros.to(spec.zp_dtype)
                    if zeros is not None
                    else torch.zeros((n_out, ng), dtype=spec.zp_dtype)
                )
                self.register_buffer("zeros", zp.contiguous())

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def _unpack_qweight(self) -> torch.Tensor:
        if self.spec.bits == 8:
            return self.qweight
        if self.spec.bits == 4:
            return unpack_int4(self.qweight_packed, self._n_in, symmetric=self.spec.symmetric)
        raise RuntimeError("No integer qweight for 16-bit module")

    def _dequantize_2d_raw(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else (self.bias.dtype if self.bias is not None else torch.float32)
        if self.spec.bits == 16:
            return self.weight_fp16.to(torch.float32).to(out_dt)
        q = self._unpack_qweight().to(torch.float32)
        g = _effective_group_size(self._n_in, self.spec)
        s = _expand_group_params(self.scales.clamp_min(_min_scale(self.spec)), self._n_in, g, torch.float32)
        if self.spec.symmetric or not hasattr(self, "zeros") or self.zeros is None:
            w = q * s
        else:
            z = _expand_group_params(self.zeros, self._n_in, g, torch.float32)
            w = (q - z) * s
        return w.to(out_dt)

    def _dequantize_2d(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else (self.bias.dtype if self.bias is not None else torch.float32)
        if self.spec.bits == 16:
            return self.weight_fp16.to(torch.float32).to(out_dt)
        w = self._dequantize_2d_raw(dtype=torch.float32)
        if self.spec.use_fwht:
            w = _fwht_transform(
                w, seed=self.spec.fwht_seed, inverse=True, block_size=self.spec.fwht_block_size
            )
        return w.to(out_dt)

    def physical_bytes(self) -> int:
        total = 0
        for b in self.buffers(recurse=False):
            total += int(b.numel()) * int(b.element_size())
        if self.bias is not None:
            total += int(self.bias.numel()) * int(self.bias.element_size())
        return total


class QuantizedLinear(_QuantizedModuleBase):
    """Packed INT4/INT8/FP16 inference drop-in replacement for `nn.Linear`."""

    use_fused_kernels: bool = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        spec: QuantSpec,
        *,
        q_int: Optional[torch.Tensor] = None,
        qweight_packed: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        zeros: Optional[torch.Tensor] = None,
        weight_fp16: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        use_fused_kernels: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.use_fused_kernels = bool(use_fused_kernels)
        self._init_quant_buffers(
            out_features,
            in_features,
            spec,
            q_int=q_int,
            qweight_packed=qweight_packed,
            scales=scales,
            zeros=zeros,
            weight_fp16=weight_fp16,
            bias=bias,
        )

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        return self._dequantize_2d(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused_kernels and not x.requires_grad and self.spec.bits in (4, 8):
            zeros = getattr(self, "zeros", None) if not self.spec.symmetric else None
            if self.spec.use_fwht:
                x_in = _fwht_transform(
                    x, seed=self.spec.fwht_seed, inverse=False, block_size=self.spec.fwht_block_size
                )
            else:
                x_in = x
            if self.spec.bits == 4:
                out = fused_w4_linear(
                    x_in,
                    self.qweight_packed,
                    self.scales,
                    zeros,
                    self.bias,
                    self.in_features,
                    self.spec.group_size,
                    self.spec.symmetric,
                )
            else:
                out = fused_w8_linear(
                    x_in,
                    self.qweight,
                    self.scales,
                    zeros,
                    self.bias,
                    self.in_features,
                    self.spec.group_size,
                    self.spec.symmetric,
                )
            if out is not None:
                return out
        w = self._dequantize_2d(dtype=x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return _linear(x, w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.spec.bits}, group_size={self.spec.group_size}, "
            f"symmetric={self.spec.symmetric}, bias={self.bias is not None}"
        )


class QuantizedConv1d(_QuantizedModuleBase):
    """Packed INT4/INT8/FP16 inference drop-in replacement for `nn.Conv1d`."""

    use_fused_kernels: bool = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        spec: QuantSpec,
        *,
        stride: int | Tuple[int, ...] = 1,
        padding: int | Tuple[int, ...] | str = 0,
        dilation: int | Tuple[int, ...] = 1,
        groups: int = 1,
        q_int: Optional[torch.Tensor] = None,
        qweight_packed: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        zeros: Optional[torch.Tensor] = None,
        weight_fp16: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        use_fused_kernels: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = int(groups)
        self.use_fused_kernels = bool(use_fused_kernels)
        flat_in = (self.in_channels // max(1, self.groups)) * self.kernel_size
        self._init_quant_buffers(
            self.out_channels,
            flat_in,
            spec,
            q_int=q_int,
            qweight_packed=qweight_packed,
            scales=scales,
            zeros=zeros,
            weight_fp16=weight_fp16,
            bias=bias,
        )

    def _is_pointwise_1x1(self) -> bool:
        return (
            self.kernel_size == 1
            and self.groups == 1
            and self.stride in (1, (1,))
            and self.padding in (0, (0,), "valid")
            and self.dilation in (1, (1,))
        )

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        w2d = self._dequantize_2d(dtype=dtype)
        return w2d.reshape(self.out_channels, self.in_channels // max(1, self.groups), self.kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.use_fused_kernels
            and self._is_pointwise_1x1()
            and not x.requires_grad
            and self.spec.bits in (4, 8)
            and x.ndim == 3
        ):
            x_t = x.transpose(1, 2).contiguous()
            if self.spec.use_fwht:
                x_t = _fwht_transform(
                    x_t, seed=self.spec.fwht_seed, inverse=False, block_size=self.spec.fwht_block_size
                ).contiguous()
            zeros = getattr(self, "zeros", None) if not self.spec.symmetric else None
            if self.spec.bits == 4:
                out = fused_w4_linear(
                    x_t,
                    self.qweight_packed,
                    self.scales,
                    zeros,
                    self.bias,
                    self.in_channels,
                    self.spec.group_size,
                    self.spec.symmetric,
                )
            else:
                out = fused_w8_linear(
                    x_t,
                    self.qweight,
                    self.scales,
                    zeros,
                    self.bias,
                    self.in_channels,
                    self.spec.group_size,
                    self.spec.symmetric,
                )
            if out is not None:
                return out.transpose(1, 2)
        w2d = self._dequantize_2d(dtype=x.dtype)
        w = w2d.reshape(self.out_channels, self.in_channels // max(1, self.groups), self.kernel_size)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.conv1d(x, w, b, self.stride, self.padding, self.dilation, self.groups)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, bits={self.spec.bits}, "
            f"group_size={self.spec.group_size}, symmetric={self.spec.symmetric}"
        )


class QuantizedEmbedding(nn.Module):
    """Symmetric INT8 or packed 4-bit (U8) quantized inference drop-in replacement for `nn.Embedding`."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
        qweight: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        *,
        bits: int = 8,
        group_size: Optional[int] = None,
        qweight_packed: Optional[torch.Tensor] = None,
        output_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if not output_dtype.is_floating_point:
            raise ValueError("Embedding output_dtype must be floating point")
        self.output_dtype = output_dtype
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.bits = int(bits)
        if self.bits not in (4, 8):
            raise ValueError(f"QuantizedEmbedding bits must be 4 or 8, got {bits}")

        if group_size is not None:
            g = int(group_size)
            self.group_size = self.embedding_dim if (g <= 0 or g >= self.embedding_dim) else g
        elif scales is not None and scales.ndim == 2 and int(scales.shape[1]) > 1:
            self.group_size = int(math.ceil(self.embedding_dim / int(scales.shape[1])))
        else:
            self.group_size = self.embedding_dim
        n_groups = int(math.ceil(self.embedding_dim / max(1, self.group_size)))

        if self.bits == 8:
            if qweight is None:
                qw = torch.zeros((self.num_embeddings, self.embedding_dim), dtype=torch.int8)
            else:
                if tuple(qweight.shape) != (self.num_embeddings, self.embedding_dim):
                    raise ValueError(
                        f"qweight shape {tuple(qweight.shape)} != {(self.num_embeddings, self.embedding_dim)}"
                    )
                qw = qweight.detach()
                if qw.dtype != torch.int8 or not qw.is_contiguous():
                    qw = qw.to(torch.int8).contiguous()

            if scales is None:
                sc = torch.ones((self.num_embeddings, n_groups), dtype=torch.float16)
            else:
                if tuple(scales.shape) != (self.num_embeddings, n_groups):
                    raise ValueError(
                        f"scales shape {tuple(scales.shape)} != {(self.num_embeddings, n_groups)}"
                    )
                sc = scales.detach()
                if sc.dtype not in (torch.float16, torch.float32) or not sc.is_contiguous():
                    sc = sc.to(torch.float16).contiguous()

            self.register_buffer("qweight", qw)
            self.register_buffer("scales", sc)
        else:
            packed_dim = (self.embedding_dim + 1) // 2
            src_q = qweight_packed if qweight_packed is not None else qweight
            if src_q is None:
                qp = torch.zeros((self.num_embeddings, packed_dim), dtype=torch.uint8)
            elif src_q.dtype == torch.uint8 and tuple(src_q.shape) == (self.num_embeddings, packed_dim):
                qp = src_q.detach()
                if not qp.is_contiguous():
                    qp = qp.contiguous()
            elif tuple(src_q.shape) == (self.num_embeddings, self.embedding_dim):
                qp = pack_int4(src_q.detach(), symmetric=True)
            else:
                raise ValueError(
                    f"4-bit qweight_packed shape {tuple(src_q.shape)} != {(self.num_embeddings, packed_dim)}"
                )

            if scales is None:
                sc = torch.ones((self.num_embeddings, n_groups), dtype=torch.float16)
            else:
                if tuple(scales.shape) != (self.num_embeddings, n_groups):
                    raise ValueError(
                        f"scales shape {tuple(scales.shape)} != {(self.num_embeddings, n_groups)}"
                    )
                sc = scales.detach()
                if sc.dtype not in (torch.float16, torch.float32) or not sc.is_contiguous():
                    sc = sc.to(torch.float16).contiguous()

            self.register_buffer("qweight_packed", qp)
            self.register_buffer("scales", sc)

    @classmethod
    def from_embedding(
        cls,
        emb: nn.Embedding,
        *,
        bits: int = 8,
        group_size: Optional[int] = None,
    ) -> "QuantizedEmbedding":
        w = emb.weight.detach().to(torch.float32)
        min_s = float(2.0 ** -24)
        b = int(bits)
        if b not in (4, 8):
            raise ValueError(f"QuantizedEmbedding bits must be 4 or 8, got {bits}")

        if b == 8:
            g = emb.embedding_dim if (group_size is None or group_size <= 0 or group_size >= emb.embedding_dim) else int(group_size)
            if g == emb.embedding_dim:
                row_max = w.abs().amax(dim=1, keepdim=True)
                scales = (row_max / 127.0).clamp_min(min_s).to(torch.float16)
                qweight = torch.round(w / scales.to(torch.float32).clamp_min(1e-30)).clamp(-127, 127).to(torch.int8)
            else:
                n_g = int(math.ceil(emb.embedding_dim / g))
                pad = n_g * g - emb.embedding_dim
                w_pad = F.pad(w, (0, pad)) if pad > 0 else w
                w_grp = w_pad.reshape(emb.num_embeddings, n_g, g)
                grp_max = w_grp.abs().amax(dim=2)
                scales = (grp_max / 127.0).clamp_min(min_s).to(torch.float16)
                s_exp = _expand_group_params(scales, emb.embedding_dim, g, torch.float32).clamp_min(1e-30)
                qweight = torch.round(w / s_exp).clamp(-127, 127).to(torch.int8)
            if emb.padding_idx is not None and 0 <= emb.padding_idx < emb.num_embeddings:
                qweight[emb.padding_idx].zero_()
            return cls(
                num_embeddings=emb.num_embeddings,
                embedding_dim=emb.embedding_dim,
                padding_idx=emb.padding_idx,
                qweight=qweight,
                scales=scales,
                bits=8,
                group_size=g,
                output_dtype=emb.weight.dtype,
            )

        g = 128 if group_size is None else int(group_size)
        g = emb.embedding_dim if (g <= 0 or g >= emb.embedding_dim) else g
        n_g = int(math.ceil(emb.embedding_dim / g))
        pad = n_g * g - emb.embedding_dim
        w_pad = F.pad(w, (0, pad)) if pad > 0 else w
        w_grp = w_pad.reshape(emb.num_embeddings, n_g, g)
        grp_max = w_grp.abs().amax(dim=2)
        scales = (grp_max / 7.0).clamp_min(min_s).to(torch.float16)
        s_exp = _expand_group_params(scales, emb.embedding_dim, g, torch.float32).clamp_min(1e-30)
        q_int = torch.round(w / s_exp).clamp(-8, 7).to(torch.int8)
        if emb.padding_idx is not None and 0 <= emb.padding_idx < emb.num_embeddings:
            q_int[emb.padding_idx].zero_()
        qp = pack_int4(q_int, symmetric=True)
        return cls(
            num_embeddings=emb.num_embeddings,
            embedding_dim=emb.embedding_dim,
            padding_idx=emb.padding_idx,
            qweight_packed=qp,
            scales=scales,
            bits=4,
            group_size=g,
            output_dtype=emb.weight.dtype,
        )

    def _apply(self, fn, recurse=True):
        # Preserve quantization storage while following .half(), .float()
        # and device moves for the logical embedding values.
        probe = fn(torch.empty(0, dtype=self.output_dtype, device=self.scales.device))
        self.output_dtype = probe.dtype
        saved_bufs = {
            k: v
            for k, v in self._buffers.items()
            if v is not None and k in ("qweight", "qweight_packed", "scales")
        }
        for k in saved_bufs:
            del self._buffers[k]
        try:
            res = super()._apply(fn, recurse=recurse)
        finally:
            for k, orig_buf in saved_bufs.items():
                if probe.device != orig_buf.device:
                    self._buffers[k] = orig_buf.to(device=probe.device).contiguous()
                else:
                    self._buffers[k] = orig_buf
        return res

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else self.output_dtype
        if self.bits == 4:
            q = unpack_int4(self.qweight_packed, self.embedding_dim, symmetric=True).to(torch.float32)
        else:
            q = self.qweight.to(torch.float32)
        s = _expand_group_params(self.scales, self.embedding_dim, self.group_size, torch.float32)
        return (q * s).to(out_dt)

    def lookup_one(self, idx: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else self.output_dtype
        if self.bits == 4:
            q = unpack_int4(self.qweight_packed[idx : idx + 1], self.embedding_dim, symmetric=True)[0].to(torch.float32)
        else:
            q = self.qweight[idx].to(torch.float32)
        s = _expand_group_params(self.scales[idx : idx + 1], self.embedding_dim, self.group_size, torch.float32)[0]
        return (q * s).to(out_dt)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.bits == 8:
            rows = F.embedding(input_ids, self.qweight)
        else:
            packed = F.embedding(input_ids, self.qweight_packed)
            lo = (packed & 0x0F).to(torch.int8) - 8
            hi = (packed >> 4).to(torch.int8) - 8
            rows = torch.stack((lo, hi), dim=-1).flatten(-2)[..., : self.embedding_dim]
        scales = F.embedding(input_ids, self.scales)
        if scales.shape[-1] != 1:
            scales = scales.repeat_interleave(self.group_size, dim=-1)[..., : self.embedding_dim]
        return (rows.float() * scales.float()).to(self.output_dtype)

    def physical_bytes(self) -> int:
        total = 0
        for b in self.buffers(recurse=False):
            total += int(b.numel()) * int(b.element_size())
        return total

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"padding_idx={self.padding_idx}, bits={self.bits}, group_size={self.group_size}"
        )


__all__ = [
    "QuantSpec",
    "QuantConfig",
    "weight_bytes",
    "pack_int4",
    "unpack_int4",
    "dct_sign_orthogonal",
    "QuantizedLinear",
    "QuantizedConv1d",
    "QuantizedEmbedding",
]
