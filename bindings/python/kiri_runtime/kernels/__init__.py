"""Unified pure-inference fused kernel dispatcher for `kiri_runtime`.

Dispatches fused E8 / W4 / W8 / FWHT / LRQ kernels across:
  - CPU C++20 SIMD backend (`kiri_runtime.kernels.cpu_backend`)
  - CUDA C++ backend (`kiri_runtime.kernels.cuda_backend`)
  - Apple Silicon Metal / MPS backend (`kiri_runtime.kernels.metal_backend`)

All backends are lazily imported so optional toolchains never break `import kiri_runtime`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    import torch

_TORCH_INSTALL_HINT = "Install PyTorch support via: pip install kiri-runtime[torch]"


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(_TORCH_INSTALL_HINT) from exc
    return torch

_FUSED_KERNELS_ENABLED: bool = True

_BACKEND_MODULES: Dict[str, str] = {
    "cpu": "kiri_runtime.kernels.cpu_backend",
    "cuda": "kiri_runtime.kernels.cuda_backend",
    "mps": "kiri_runtime.kernels.metal_backend",
}

_BACKEND_CACHE: Dict[str, Any] = {}


def set_fused_kernels(enabled: bool) -> None:
    """Globally enable or disable fused kernel dispatch."""
    global _FUSED_KERNELS_ENABLED
    _FUSED_KERNELS_ENABLED = bool(enabled)


def fused_kernels_enabled() -> bool:
    """Return whether fused kernel dispatch is globally enabled."""
    return _FUSED_KERNELS_ENABLED


def _load_backend(device_type: str) -> Optional[Any]:
    mod_name = _BACKEND_MODULES.get(device_type)
    if mod_name is None:
        return None
    cached = _BACKEND_CACHE.get(device_type)
    if cached is not None:
        return cached
    try:
        mod = importlib.import_module(mod_name)
    except ImportError:
        return None
    _BACKEND_CACHE[device_type] = mod
    return mod


def _get_available_backend(device_type: str) -> Optional[Any]:
    backend = _load_backend(device_type)
    if backend is None:
        return None
    is_avail = getattr(backend, "is_available", None)
    if not callable(is_avail) or not bool(is_avail()):
        return None
    return backend


def kernel_status() -> Dict[str, Any]:
    """Report global toggle state and availability of each fused kernel backend."""
    from kiri_runtime.kernels import _build

    cpu_backend = _get_available_backend("cpu")
    cuda_ok = _get_available_backend("cuda") is not None
    metal_ok = _get_available_backend("mps") is not None
    native_lib = _build.find_native_runtime_lib()
    native_lib_str = str(native_lib) if native_lib is not None else None
    cpu_lib = cpu_backend.get_library_path() if cpu_backend is not None else None
    features = _build.native_cpu_features(native_lib or cpu_lib)
    return {
        "enabled": _FUSED_KERNELS_ENABLED,
        "cpu": cpu_backend is not None,
        "cuda": cuda_ok,
        "metal": metal_ok,
        "mps": metal_ok,
        "blas": "cblas" in features,
        "avx2": "avx2_fma" in features,
        "cpu_features": features,
        "native_lib": native_lib_str,
        "native_runtime_lib": native_lib_str,
        "cpu_library_path": str(cpu_lib) if cpu_lib is not None else None,
    }


def _normalize_group_size(in_features: int, group_size: int) -> int:
    if group_size <= 0 or group_size >= in_features:
        return max(1, int(in_features))
    return int(group_size)


def _check_dispatch_tensors(
    x: torch.Tensor,
    weight_buf: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
) -> bool:
    torch = _require_torch()
    if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
        return False
    if x.numel() == 0:
        return False
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if x.device != weight_buf.device or x.device != scales.device:
        return False
    if x.ndim < 1 or x.shape[-1] != in_features:
        raise ValueError(
            f"Input last dimension {x.shape[-1] if x.ndim >= 1 else None} "
            f"does not match in_features={in_features}"
        )
    return True


def _check_fwht_dispatch_tensors(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    weight_buf: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
) -> bool:
    torch = _require_torch()
    if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
        return False
    if x.requires_grad or x.numel() == 0:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if signs_i8.dtype != torch.int8 or signs_i8.device != x.device:
        return False
    if x.device != weight_buf.device or x.device != scales.device:
        return False
    if x.ndim < 1 or x.shape[-1] != in_features:
        raise ValueError(
            f"Input last dimension {x.shape[-1] if x.ndim >= 1 else None} "
            f"does not match in_features={in_features}"
        )
    return True


def fused_w4_linear(
    x: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    if not _check_dispatch_tensors(x, qweight_packed, scales, in_features):
        return None
    if zeros is not None and zeros.device != x.device:
        return None
    if bias is not None and bias.device != x.device:
        return None
    fn = getattr(backend, "w4_linear", None)
    if not callable(fn):
        return None
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, in_features)
    eff_gs = _normalize_group_size(in_features, int(group_size))
    out = fn(x_2d, qweight_packed, scales, zeros, bias, int(in_features), eff_gs, bool(symmetric))
    if out is None:
        return None
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])


def fused_w8_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    if not _check_dispatch_tensors(x, qweight, scales, in_features):
        return None
    if zeros is not None and zeros.device != x.device:
        return None
    if bias is not None and bias.device != x.device:
        return None
    fn = getattr(backend, "w8_linear", None)
    if not callable(fn):
        return None
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, in_features)
    eff_gs = _normalize_group_size(in_features, int(group_size))
    out = fn(x_2d, qweight, scales, zeros, bias, int(in_features), eff_gs, bool(symmetric))
    if out is None:
        return None
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])


def fused_e8_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    if not _check_dispatch_tensors(x, codes, scales, in_features):
        return None
    if bias is not None and bias.device != x.device:
        return None
    fn = getattr(backend, "e8_linear", None)
    if not callable(fn):
        return None
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, in_features)
    out = fn(x_2d, codes, scales, bias, int(in_features), int(k), int(group_blocks))
    if out is None:
        return None
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])


def fused_fwht_e8_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
    block_size: int,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    fn = getattr(backend, "fwht_e8_linear", None)
    if not callable(fn):
        return None
    if not _check_fwht_dispatch_tensors(x, signs_i8, codes, scales, in_features):
        return None
    if bias is not None and bias.device != x.device:
        return None
    orig_shape = x.shape
    x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, in_features).contiguous()
    out = fn(
        x_2d,
        signs_i8,
        codes,
        scales,
        bias,
        int(in_features),
        int(k),
        int(group_blocks),
        int(block_size),
    )
    if out is None:
        return None
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])


def fused_fwht_e8_lrq_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    z: torch.Tensor,
    u_qw: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
    block_size: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    fn = getattr(backend, "fwht_e8_lrq_linear", None)
    if not callable(fn):
        return None
    if not _check_fwht_dispatch_tensors(x, signs_i8, codes, scales, in_features):
        return None
    if z.device != x.device or u_qw.device != x.device:
        return None
    if u_scales is not None and u_scales.device != x.device:
        return None
    if u_zeros is not None and u_zeros.device != x.device:
        return None
    if bias is not None and bias.device != x.device:
        return None
    orig_shape = x.shape
    x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, in_features).contiguous()
    z_2d = z if (z.ndim == 2 and z.is_contiguous()) else z.reshape(x_2d.shape[0], -1).contiguous()
    out = fn(
        x_2d,
        signs_i8,
        codes,
        scales,
        z_2d,
        u_qw,
        u_scales,
        u_zeros,
        bias,
        int(in_features),
        int(k),
        int(group_blocks),
        int(block_size),
        int(u_mode),
        int(u_group_size),
        bool(u_symmetric),
    )
    if out is None:
        return None
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])


def fused_fwht_w4_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    block_size: int,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    fn = getattr(backend, "fwht_w4_linear", None)
    if not callable(fn):
        return None
    if not _check_fwht_dispatch_tensors(x, signs_i8, qweight_packed, scales, in_features):
        return None
    if zeros is not None and zeros.device != x.device:
        return None
    if bias is not None and bias.device != x.device:
        return None
    orig_shape = x.shape
    x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, in_features).contiguous()
    eff_gs = _normalize_group_size(in_features, int(group_size))
    out = fn(
        x_2d,
        signs_i8,
        qweight_packed,
        scales,
        zeros,
        bias,
        int(in_features),
        eff_gs,
        bool(symmetric),
        int(block_size),
    )
    if out is None:
        return None
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])


def fused_fwht_w8_linear(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    block_size: int,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    fn = getattr(backend, "fwht_w8_linear", None)
    if not callable(fn):
        return None
    if not _check_fwht_dispatch_tensors(x, signs_i8, qweight, scales, in_features):
        return None
    if zeros is not None and zeros.device != x.device:
        return None
    if bias is not None and bias.device != x.device:
        return None
    orig_shape = x.shape
    x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, in_features).contiguous()
    eff_gs = _normalize_group_size(in_features, int(group_size))
    out = fn(
        x_2d,
        signs_i8,
        qweight,
        scales,
        zeros,
        bias,
        int(in_features),
        eff_gs,
        bool(symmetric),
        int(block_size),
    )
    if out is None:
        return None
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])


def fused_fwht_block(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    block_size: int,
    inverse: bool = False,
    n_head: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    torch = _require_torch()
    if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
        return None
    if x.requires_grad or x.numel() == 0:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    bs = int(block_size)
    if bs not in (16, 32, 64, 128, 256, 512, 1024):
        return None
    if x.device != signs_i8.device:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    fn = getattr(backend, "fwht_block", None)
    if not callable(fn):
        return None
    return fn(x, signs_i8, bs, inverse=bool(inverse), n_head=n_head, out=out)


def _extract_lrq_branch_params(mod: Any, dev: torch.device):
    torch = _require_torch()
    cls_name = mod.__class__.__name__
    if cls_name == "QuantizedLinear":
        spec = mod.spec
        if (
            getattr(mod, "_qat_active", False)
            or not getattr(mod, "use_fused_kernels", True)
            or spec.bits not in (4, 8)
            or getattr(spec, "use_fwht", False)
            or getattr(mod, "bias", None) is not None
        ):
            return None
        w = mod.qweight_packed if spec.bits == 4 else mod.qweight
        sc = mod.scales
        zp = getattr(mod, "zeros", None) if not spec.symmetric else None
        if w.device != dev or sc.device != dev or (zp is not None and zp.device != dev):
            return None
        return (0 if spec.bits == 4 else 1), w, sc, zp, int(spec.group_size), bool(spec.symmetric)
    if isinstance(mod, torch.nn.Linear):
        if mod.bias is not None or mod.weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return None
        if mod.weight.device != dev:
            return None
        return 2, mod.weight, None, None, int(mod.in_features), True
    return None


def _eval_lrq_v(mod: Any, x2d: torch.Tensor) -> Optional[torch.Tensor]:
    torch = _require_torch()
    cls_name = mod.__class__.__name__
    if cls_name == "QuantizedLinear":
        spec = mod.spec
        zp = getattr(mod, "zeros", None) if not spec.symmetric else None
        if spec.bits == 4:
            return fused_w4_linear(
                x2d, mod.qweight_packed, mod.scales, zp, None,
                mod.in_features, spec.group_size, spec.symmetric,
            )
        return fused_w8_linear(
            x2d, mod.qweight, mod.scales, zp, None,
            mod.in_features, spec.group_size, spec.symmetric,
        )
    w = mod.weight if mod.weight.dtype == x2d.dtype else mod.weight.to(x2d.dtype)
    return torch.nn.functional.linear(x2d, w, None)


def fused_lrq_linear(
    x: torch.Tensor,
    base: Any,
    lrq_v: Any,
    lrq_u: Any,
) -> Optional[torch.Tensor]:
    """Dispatch fused `base(x) + lrq_u(lrq_v(x))` on CUDA/MPS backends, or return None."""
    if not _FUSED_KERNELS_ENABLED:
        return None
    torch = _require_torch()
    if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
        return None
    if x.requires_grad or x.numel() == 0:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if x.device.type not in ("cuda", "mps"):
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None

    dev = x.device
    base_cls = base.__class__.__name__
    is_e8_base = base_cls in ("SeedVQLinear", "SeedVQConv1d")
    is_q_base = base_cls in ("QuantizedLinear", "QuantizedConv1d")
    if not (is_e8_base or is_q_base):
        return None
    if not getattr(base, "use_fused_kernels", True):
        return None
    if base_cls in ("SeedVQConv1d", "QuantizedConv1d") and not base._is_pointwise_1x1():
        return None

    if is_e8_base:
        if (
            getattr(base, "_polish_active", False)
            or not base.spec.is_e8
            or getattr(base, "runtime_mode", "packed") not in ("packed", "fused")
        ):
            return None
        in_features = int(base.in_features if hasattr(base, "in_features") else base.in_channels)
        base_fn = getattr(backend, "e8_lrq_linear", None)
        if not callable(base_fn):
            return None
        b_scales = base._effective_scales()
        if base.codes.device != dev or b_scales.device != dev:
            return None
    else:
        if getattr(base, "_qat_active", False) or base.spec.bits not in (4, 8):
            return None
        in_features = int(base.in_features if hasattr(base, "in_features") else base.in_channels)
        fn_name = "w4_lrq_linear" if base.spec.bits == 4 else "w8_lrq_linear"
        base_fn = getattr(backend, fn_name, None)
        if not callable(base_fn):
            return None
        b_qw = base.qweight_packed if base.spec.bits == 4 else base.qweight
        b_scales = base.scales
        b_zeros = getattr(base, "zeros", None) if not base.spec.symmetric else None
        if b_qw.device != dev or b_scales.device != dev or (b_zeros is not None and b_zeros.device != dev):
            return None

    b_bias = getattr(base, "bias", None)
    if b_bias is not None and b_bias.device != dev:
        return None

    v_params = _extract_lrq_branch_params(lrq_v, dev)
    u_params = _extract_lrq_branch_params(lrq_u, dev)
    if v_params is None or u_params is None:
        return None

    rank = int(lrq_u.in_features)
    if int(lrq_v.out_features) != rank or int(lrq_v.in_features) != in_features:
        return None
    if x.ndim < 1 or x.shape[-1] != in_features:
        return None

    orig_shape = x.shape
    x2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, in_features).contiguous()

    # Branch V always receives unrotated x2d.
    h = _eval_lrq_v(lrq_v, x2d)
    if h is None:
        return None
    if h.dtype != x2d.dtype or not h.is_contiguous():
        h = h.to(dtype=x2d.dtype).contiguous()

    u_mode, u_w, u_s, u_z, u_gs, u_sym = u_params

    if getattr(base.spec, "use_fwht", False):
        from kiri_runtime.layers.seed_vq import _get_fwht_signs_i8, fwht_transform

        if is_e8_base:
            m_x = int(x2d.shape[0])
            fwht_bs = int(base.spec.fwht_block_size)
            eff_bs = fwht_bs if fwht_bs > 0 else in_features
            fwht_lrq_fn = getattr(backend, "fwht_e8_lrq_linear", None)
            if (
                callable(fwht_lrq_fn)
                and eff_bs in (16, 32, 64, 128, 256, 512, 1024)
                and in_features % eff_bs == 0
                and (
                    (
                        dev.type == "cuda"
                        and in_features <= 8192
                        and (
                            m_x == 1
                            or (
                                m_x <= 4
                                and in_features * int(getattr(base, "out_features", getattr(base, "out_channels", 0)))
                                <= 1024 * 1024
                            )
                        )
                    )
                    or (
                        dev.type == "mps"
                        and m_x == 1
                        and in_features <= 512
                        and in_features * int(getattr(base, "out_features", getattr(base, "out_channels", 0)))
                        <= 256 * 1024
                    )
                )
            ):
                signs = _get_fwht_signs_i8(in_features, base.spec.fwht_seed, dev)
                out = fwht_lrq_fn(
                    x2d,
                    signs,
                    base.codes,
                    b_scales,
                    h,
                    u_w,
                    u_s,
                    u_z,
                    b_bias,
                    in_features,
                    int(base.spec.e8_k),
                    int(base.group_blocks),
                    eff_bs,
                    u_mode,
                    u_gs,
                    u_sym,
                )
                if out is not None:
                    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])

        x_base = fwht_transform(
            x2d,
            seed=base.spec.fwht_seed,
            inverse=False,
            block_size=base.spec.fwht_block_size,
        )
        if not x_base.is_contiguous():
            x_base = x_base.contiguous()
    else:
        x_base = x2d

    if is_e8_base:
        out = base_fn(
            x_base, h, base.codes, b_scales, b_bias,
            in_features, int(base.spec.e8_k), int(base.group_blocks),
            u_w, u_s, u_z, rank, u_mode, u_gs, u_sym,
        )
    else:
        out = base_fn(
            x_base, h, b_qw, b_scales, b_zeros, b_bias,
            in_features, int(base.spec.group_size), bool(base.spec.symmetric),
            u_w, u_s, u_z, rank, u_mode, u_gs, u_sym,
        )
    if out is None:
        return None
    return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], out.shape[-1])


def fused_trellis_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    scale_row: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    L: int = 12,
    k_bits: int = 3,
    tile_n: int = 256,
    group_size: int = 64,
    codebook_mode: str = "ih4",
    seed: int = 0x5452454C,
) -> Optional[torch.Tensor]:
    if not _FUSED_KERNELS_ENABLED:
        return None
    backend = _get_available_backend(x.device.type)
    if backend is None:
        return None
    fn = getattr(backend, "trellis_linear", None)
    if not callable(fn):
        return None
    return fn(
        x, codes, scales, scale_row, bias, in_features,
        L=L, k_bits=k_bits, tile_n=tile_n, group_size=group_size,
        codebook_mode=codebook_mode, seed=seed,
    )


__all__ = [
    "set_fused_kernels",
    "fused_kernels_enabled",
    "kernel_status",
    "fused_w4_linear",
    "fused_w8_linear",
    "fused_e8_linear",
    "fused_fwht_e8_linear",
    "fused_fwht_e8_lrq_linear",
    "fused_trellis_linear",
    "fused_fwht_w4_linear",
    "fused_fwht_w8_linear",
    "fused_fwht_block",
    "fused_lrq_linear",
]
