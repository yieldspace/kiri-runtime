"""Apple Silicon Metal Shading Language (MSL) fused zero-materialization backend.

Uses PyTorch's native `torch.mps.compile_shader` with zero-copy MPS buffers:
  - Small-M (`M == 1` FP16/FP16-scale pow2 fast path): 4 rows/simdgroup QMV
    (W4/W8) and 2-4 rows/simdgroup specialized E8 QMV (zero integer division,
    vectorized `uint2`/`char4`/`half4` loads, branchless register-scalar
    Conway-Sloane for `k in {5, 6}`).
  - Small-M general (`M <= 8`): simdgroup-cooperative GEMV with `simd_sum()`.
  - Large-M (`M > 8`): hardware `simdgroup_matrix` (8x8) tiled GEMM.
  - Native Metal shaders for `e8_1p0` (`k=2`, 8 KB L1-hot root-shell LUT),
    `e8_1p5` (`k=3`), `e8_2p0` (`k=4`), `e8_2p5` (`k=5`), `e8_3p0` (`k=6`),
    `w4`, `w8`, `fwht_block`, `fwht_e8_linear`, and `lrq` kernels.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from kiri_runtime.kernels import _build

_SHADER_LIB = None
_SHADER_COMPILE_FAILED = False
_SHADER_ERROR: Optional[str] = None
_HAS_BF16_KERNELS = False

# Per-device caches (zero allocations / zero CPU syncs inside steady-state forward)
_DUMMY_BUF_CACHE: Dict[Tuple[int, torch.dtype], torch.Tensor] = {}
_E8_LUT_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_E8_K2_LUT_CACHE: Dict[int, torch.Tensor] = {}

_DTYPE_CODE = {
    torch.float16: 0,
    torch.float32: 1,
    torch.bfloat16: 2,
    torch.int8: 3,
}

_DTYPE_SUFFIX = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
}

# Companion MSL kernel for E8 1.0-bit root-shell quantization (k=2, 8 bits/block).
_E8_K2_EXTRA_MSL = r"""
template <typename T>
kernel void e8_k2_linear_impl(
    device const T*     x           [[buffer(0)]],
    device const uchar* codes       [[buffer(1)]],
    device const uchar* scales      [[buffer(2)]],
    device const uchar* bias        [[buffer(3)]],
    device const float* lut_f32     [[buffer(4)]],
    device T*           y           [[buffer(5)]],
    constant uint&      M           [[buffer(6)]],
    constant uint&      N           [[buffer(7)]],
    constant uint&      in_k        [[buffer(8)]],
    constant uint&      n_blocks    [[buffer(9)]],
    constant uint&      row_bytes   [[buffer(10)]],
    constant uint&      g_blk       [[buffer(11)]],
    constant uint&      n_g         [[buffer(12)]],
    constant uint&      scale_dt    [[buffer(13)]],
    constant uint&      bias_dt     [[buffer(14)]],
    constant uint&      has_bias    [[buffer(15)]],
    uint2               tg_id       [[threadgroup_position_in_grid]],
    uint                sg_id       [[simdgroup_index_in_threadgroup]],
    uint                lane        [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4u + sg_id;
    uint m = tg_id.y;
    if (row >= N || m >= M) return;

    device const T* xm = x + (ulong)m * (ulong)in_k;
    device const uchar* crow = codes + (ulong)row * (ulong)row_bytes;

    float acc = 0.0f;
    for (uint b = lane; b < n_blocks; b += 32u) {
        uint code = uint(crow[b]);
        uint g = b / g_blk;
        float sc = load_scale_clamped(scales, row * n_g + g, scale_dt);
        device const float* atom = lut_f32 + code * 8u;
        uint base = b * 8u;
        float dot = 0.0f;
        if (base + 8u <= in_k) {
            dot = fma(float(xm[base + 0u]), atom[0],
                  fma(float(xm[base + 1u]), atom[1],
                  fma(float(xm[base + 2u]), atom[2],
                  fma(float(xm[base + 3u]), atom[3],
                  fma(float(xm[base + 4u]), atom[4],
                  fma(float(xm[base + 5u]), atom[5],
                  fma(float(xm[base + 6u]), atom[6],
                      float(xm[base + 7u]) * atom[7])))))));
        } else {
            for (uint j = 0u; j < 8u && (base + j) < in_k; ++j) {
                dot = fma(float(xm[base + j]), atom[j], dot);
            }
        }
        acc = fma(sc, dot, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        acc += load_bias_opt(bias, row, bias_dt, has_bias);
        y[(ulong)m * (ulong)N + (ulong)row] = T(acc);
    }
}

template [[host_name("e8_k2_linear_f32")]]
kernel void e8_k2_linear_impl<float>(
    device const float*, device const uchar*, device const uchar*, device const uchar*,
    device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    uint2, uint, uint);

template [[host_name("e8_k2_linear_f16")]]
kernel void e8_k2_linear_impl<half>(
    device const half*, device const uchar*, device const uchar*, device const uchar*,
    device const float*, device half*,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    uint2, uint, uint);
"""


def get_shader_path() -> Optional[Path]:
    return _build.find_metal_shader()


def is_available() -> bool:
    """Return True if Apple Silicon MPS, `torch.mps.compile_shader`, and MSL source are available."""
    if _SHADER_COMPILE_FAILED:
        return False
    return bool(
        hasattr(torch, "backends")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "compile_shader")
        and get_shader_path() is not None
    )


def _get_lib():
    global _SHADER_LIB, _SHADER_COMPILE_FAILED, _SHADER_ERROR, _HAS_BF16_KERNELS
    if _SHADER_LIB is not None:
        return _SHADER_LIB
    if _SHADER_COMPILE_FAILED:
        raise RuntimeError(f"Metal shader compilation previously failed: {_SHADER_ERROR}")
    if not is_available():
        raise RuntimeError("Apple Silicon MPS with torch.mps.compile_shader is not available.")
    shader_path = get_shader_path()
    if shader_path is None:
        _SHADER_COMPILE_FAILED = True
        _SHADER_ERROR = "kiri_metal_kernels.metal not found"
        raise RuntimeError(_SHADER_ERROR)
    src = shader_path.read_text(encoding="utf-8") + "\n" + _E8_K2_EXTRA_MSL
    try:
        lib = torch.mps.compile_shader(src)
    except Exception as exc:
        _SHADER_COMPILE_FAILED = True
        _SHADER_ERROR = str(exc)
        raise RuntimeError(f"Failed to compile Metal kernels from {shader_path}: {exc}") from exc
    _SHADER_LIB = lib
    _HAS_BF16_KERNELS = hasattr(lib, "w4_gemv_m1_sym_bf16")
    return lib


def _pow2_shift(val: int) -> int:
    if val > 0 and (val & (val - 1)) == 0:
        return val.bit_length() - 1
    return -1


def _device_key(device: torch.device) -> int:
    return 0 if device.index is None else int(device.index)


def _get_dummy(device: torch.device, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    key = (_device_key(device), dtype)
    buf = _DUMMY_BUF_CACHE.get(key)
    if buf is None:
        buf = torch.zeros((4,), dtype=dtype, device=device)
        _DUMMY_BUF_CACHE[key] = buf
    return buf


def _get_e8_lut_i8(device: torch.device, k: int) -> torch.Tensor:
    """Return global procedural int8 LUT for 4*u (32 KB for k=3, 512 KB for k=4)."""
    if k not in (3, 4):
        return _get_dummy(device, torch.int8)
    key = (_device_key(device), k)
    lut = _E8_LUT_CACHE.get(key)
    if lut is None:
        from kiri_runtime.layers.seed_vq import decode_e8_codes

        n_entries = 1 << (4 * k)
        codes = torch.arange(n_entries, dtype=torch.int64)
        u_f64 = decode_e8_codes(codes, k=k, dtype=torch.float64)
        lut_cpu = torch.round(u_f64 * 4.0).to(torch.int8).contiguous()
        lut = lut_cpu.to(device=device, non_blocking=False)
        _E8_LUT_CACHE[key] = lut
    return lut


def _get_e8_k2_lut_f32(device: torch.device) -> torch.Tensor:
    """Return 8 KB float32 LUT for E8 1.0-bit root-shell codes (k=2, 256 x 8)."""
    key = _device_key(device)
    lut = _E8_K2_LUT_CACHE.get(key)
    if lut is None:
        from kiri_runtime.layers.seed_vq import decode_e8_codes

        codes = torch.arange(256, dtype=torch.int64)
        lut_cpu = decode_e8_codes(codes, k=2, dtype=torch.float32).contiguous()
        lut = lut_cpu.to(device=device, non_blocking=False)
        _E8_K2_LUT_CACHE[key] = lut
    return lut


def _dtype_code(t: torch.Tensor) -> int:
    code = _DTYPE_CODE.get(t.dtype)
    if code is None:
        raise TypeError(f"Unsupported tensor dtype for Metal kernel: {t.dtype}")
    return code


def _prepare_x(x: torch.Tensor) -> Tuple[torch.Tensor, torch.dtype, Tuple[int, ...], int, int, bool]:
    orig_dtype = x.dtype
    orig_shape = tuple(x.shape)
    in_k = orig_shape[-1]
    x2d = x.reshape(-1, in_k)
    m = x2d.shape[0]
    need_cast_back = False
    if orig_dtype == torch.bfloat16 and not _HAS_BF16_KERNELS:
        x2d = x2d.to(torch.float32)
        need_cast_back = True
    elif orig_dtype not in _DTYPE_SUFFIX:
        x2d = x2d.to(torch.float32)
        need_cast_back = True
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    return x2d, orig_dtype, orig_shape, m, in_k, need_cast_back


def _resolve_bias(bias: Optional[torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, int, int]:
    if bias is None:
        return _get_dummy(device, torch.uint8), 0, 0
    b = bias if bias.is_contiguous() else bias.contiguous()
    return b, _dtype_code(b), 1


def _resolve_zeros(
    zeros: Optional[torch.Tensor],
    symmetric: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, int]:
    if symmetric or zeros is None:
        return _get_dummy(device, torch.uint8), 0
    z = zeros if zeros.is_contiguous() else zeros.contiguous()
    return z, _dtype_code(z)


def _check_quant_params(x, scales, zeros, bias, n, k, g) -> None:
    shape = (n, (k + g - 1) // g)
    if scales.shape != shape or scales.device != x.device or scales.dtype not in _DTYPE_SUFFIX:
        raise ValueError(f"Metal scales must be floating point with shape {shape} on the input device")
    if zeros is not None and (zeros.shape != shape or zeros.device != x.device):
        raise ValueError(f"Metal zero points must have shape {shape} on the input device")
    if bias is not None and (bias.shape != (n,) or bias.device != x.device):
        raise ValueError(f"Metal bias must have shape ({n},) on the input device")


def w4_linear(
    x: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
) -> torch.Tensor:
    """Fused zero-materialization W4 linear on Apple Silicon Metal GPU."""
    lib = _get_lib()
    x2d, orig_dtype, orig_shape, m, k_x, need_cast_back = _prepare_x(x)
    k = int(in_features)
    if k_x != k:
        raise ValueError(f"Expected x last dim == in_features ({k}), got {k_x}")
    n = int(qweight_packed.shape[0])
    out_shape = orig_shape[:-1] + (n,)
    if m == 0 or n == 0:
        return torch.empty(out_shape, dtype=orig_dtype, device=x.device)

    qw = qweight_packed if qweight_packed.is_contiguous() else qweight_packed.contiguous()
    sc = scales if scales.is_contiguous() else scales.contiguous()
    b, bias_dt, has_bias = _resolve_bias(bias, x.device)

    g = k if group_size <= 0 else min(k, int(group_size))
    if qw.shape != (n, (k + 1) // 2) or qw.dtype != torch.uint8 or qw.device != x.device:
        raise ValueError("Expected packed uint8 Metal W4 weights on the input device")
    _check_quant_params(x, sc, None if symmetric else zeros, bias, n, k, g)
    n_g = int(sc.shape[1])
    packed_stride = int(qw.shape[1])
    scale_dt = _dtype_code(sc)

    suffix = _DTYPE_SUFFIX[x2d.dtype]
    symmetric = bool(symmetric) or zeros is None
    sym_tag = "sym" if symmetric else "asym"
    y2d = torch.empty((m, n), dtype=x2d.dtype, device=x2d.device)

    if m == 1:
        g_shift = _pow2_shift(g)
        if (
            symmetric
            and x2d.dtype == torch.float16
            and scale_dt == 0
            and (k & 15) == 0
            and (packed_stride & 7) == 0
            and g_shift >= 4
            and (k & (g - 1)) == 0
        ):
            n_tg = (n + 15) // 16
            lib.w4_qmv_m1_sym_f16_fast(
                x2d, qw, sc, b, y2d,
                n, k, g_shift, bias_dt, has_bias,
                threads=(n_tg * 128, 1, 1),
                group_size=(128, 1, 1),
            )
        else:
            zp, zp_dt = _resolve_zeros(zeros, symmetric, x.device)
            fn = getattr(lib, f"w4_gemv_m1_{sym_tag}_{suffix}")
            n_tg = (n + 3) // 4
            fn(
                x2d, qw, sc, zp, b, y2d,
                n, k, g, n_g, packed_stride, scale_dt, zp_dt, bias_dt, has_bias,
                threads=(n_tg * 128, 1, 1),
                group_size=(128, 1, 1),
            )
    elif m <= 8:
        zp, zp_dt = _resolve_zeros(zeros, symmetric, x.device)
        fn = getattr(lib, f"w4_gemv_mn_{sym_tag}_{suffix}")
        n_tg = (n + 3) // 4
        fn(
            x2d, qw, sc, zp, b, y2d,
            m, n, k, g, n_g, packed_stride, scale_dt, zp_dt, bias_dt, has_bias,
            threads=(n_tg * 128, 1, 1),
            group_size=(128, 1, 1),
        )
    else:
        zp, zp_dt = _resolve_zeros(zeros, symmetric, x.device)
        g_shift = _pow2_shift(g)
        g_shift_arg = g_shift if g_shift >= 0 else 0xFFFFFFFF
        fn = getattr(lib, f"w4_sgmm_tiled_{sym_tag}_{suffix}")
        gx = (n + 63) // 64
        gy = (m + 15) // 16
        fn(
            x2d, qw, sc, zp, b, y2d,
            m, n, k, g, n_g, packed_stride, scale_dt, zp_dt, bias_dt, has_bias, g_shift_arg,
            threads=(gx * 128, gy, 1),
            group_size=(128, 1, 1),
        )

    out = y2d.to(orig_dtype) if need_cast_back else y2d
    return out.reshape(out_shape)


def w8_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
) -> torch.Tensor:
    """Fused zero-materialization W8 linear on Apple Silicon Metal GPU."""
    lib = _get_lib()
    x2d, orig_dtype, orig_shape, m, k_x, need_cast_back = _prepare_x(x)
    k = int(in_features)
    if k_x != k:
        raise ValueError(f"Expected x last dim == in_features ({k}), got {k_x}")
    n = int(qweight.shape[0])
    out_shape = orig_shape[:-1] + (n,)
    if m == 0 or n == 0:
        return torch.empty(out_shape, dtype=orig_dtype, device=x.device)

    qw = qweight if qweight.is_contiguous() else qweight.contiguous()
    sc = scales if scales.is_contiguous() else scales.contiguous()
    b, bias_dt, has_bias = _resolve_bias(bias, x.device)

    g = k if group_size <= 0 else min(k, int(group_size))
    if qw.shape != (n, k) or qw.dtype != torch.int8 or qw.device != x.device:
        raise ValueError("Expected int8 Metal W8 weights on the input device")
    _check_quant_params(x, sc, None if symmetric else zeros, bias, n, k, g)
    n_g = int(sc.shape[1])
    scale_dt = _dtype_code(sc)

    suffix = _DTYPE_SUFFIX[x2d.dtype]
    symmetric = bool(symmetric) or zeros is None
    sym_tag = "sym" if symmetric else "asym"
    y2d = torch.empty((m, n), dtype=x2d.dtype, device=x2d.device)

    if m == 1:
        g_shift = _pow2_shift(g)
        if (
            symmetric
            and x2d.dtype == torch.float16
            and scale_dt == 0
            and (k & 7) == 0
            and g_shift >= 3
            and (k & (g - 1)) == 0
        ):
            n_tg = (n + 15) // 16
            lib.w8_qmv_m1_sym_f16_fast(
                x2d, qw, sc, b, y2d,
                n, k, g_shift, bias_dt, has_bias,
                threads=(n_tg * 128, 1, 1),
                group_size=(128, 1, 1),
            )
        else:
            zp, zp_dt = _resolve_zeros(zeros, symmetric, x.device)
            fn = getattr(lib, f"w8_gemv_m1_{sym_tag}_{suffix}")
            n_tg = (n + 3) // 4
            fn(
                x2d, qw, sc, zp, b, y2d,
                n, k, g, n_g, scale_dt, zp_dt, bias_dt, has_bias,
                threads=(n_tg * 128, 1, 1),
                group_size=(128, 1, 1),
            )
    elif m <= 8:
        zp, zp_dt = _resolve_zeros(zeros, symmetric, x.device)
        fn = getattr(lib, f"w8_gemv_mn_{sym_tag}_{suffix}")
        n_tg = (n + 3) // 4
        fn(
            x2d, qw, sc, zp, b, y2d,
            m, n, k, g, n_g, scale_dt, zp_dt, bias_dt, has_bias,
            threads=(n_tg * 128, 1, 1),
            group_size=(128, 1, 1),
        )
    else:
        zp, zp_dt = _resolve_zeros(zeros, symmetric, x.device)
        g_shift = _pow2_shift(g)
        g_shift_arg = g_shift if g_shift >= 0 else 0xFFFFFFFF
        fn = getattr(lib, f"w8_sgmm_tiled_{sym_tag}_{suffix}")
        gx = (n + 63) // 64
        gy = (m + 15) // 16
        fn(
            x2d, qw, sc, zp, b, y2d,
            m, n, k, g, n_g, scale_dt, zp_dt, bias_dt, has_bias, g_shift_arg,
            threads=(gx * 128, gy, 1),
            group_size=(128, 1, 1),
        )

    out = y2d.to(orig_dtype) if need_cast_back else y2d
    return out.reshape(out_shape)


def e8_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
) -> Optional[torch.Tensor]:
    """Fused zero-materialization E8 Voronoi ladder / root-shell linear on Metal GPU."""
    e8_k = int(k)
    if e8_k not in (2, 3, 4, 5, 6):
        raise ValueError(f"Unsupported E8 level k={e8_k}; expected one of {{2, 3, 4, 5, 6}}")

    lib = _get_lib()
    x2d, orig_dtype, orig_shape, m, k_x, need_cast_back = _prepare_x(x)
    in_k = int(in_features)
    if k_x != in_k:
        raise ValueError(f"Expected x last dim == in_features ({in_k}), got {k_x}")
    n = int(codes.shape[0])
    out_shape = orig_shape[:-1] + (n,)
    if m == 0 or n == 0:
        return torch.empty(out_shape, dtype=orig_dtype, device=x.device)

    cd = codes if codes.is_contiguous() else codes.contiguous()
    sc = scales if scales.is_contiguous() else scales.contiguous()
    b, bias_dt, has_bias = _resolve_bias(bias, x.device)

    n_blocks = int(math.ceil(in_k / 8.0))
    row_bytes = int(cd.shape[1])
    g_blk = max(1, int(group_blocks))
    n_g = int(sc.shape[1])
    scale_dt = _dtype_code(sc)

    if e8_k == 2:
        # Native Metal E8 1.0-bit root-shell kernel (L1-hot 8 KB float32 LUT)
        if x2d.dtype == torch.bfloat16:
            x2d = x2d.to(torch.float32)
            need_cast_back = True
        suffix = _DTYPE_SUFFIX[x2d.dtype]
        lut_k2 = _get_e8_k2_lut_f32(x2d.device)
        y2d = torch.empty((m, n), dtype=x2d.dtype, device=x2d.device)
        fn = getattr(lib, f"e8_k2_linear_{suffix}")
        n_tg = (n + 3) // 4
        fn(
            x2d, cd, sc, b, lut_k2, y2d,
            m, n, in_k, n_blocks, row_bytes, g_blk, n_g, scale_dt, bias_dt, has_bias,
            threads=(n_tg * 128, m, 1),
            group_size=(128, 1, 1),
        )
        out = y2d.to(orig_dtype) if need_cast_back else y2d
        return out.reshape(out_shape)

    lut = _get_e8_lut_i8(x.device, e8_k)
    suffix = _DTYPE_SUFFIX[x2d.dtype]
    y2d = torch.empty((m, n), dtype=x2d.dtype, device=x2d.device)

    if m == 1:
        gb_shift = _pow2_shift(g_blk)
        if (
            x2d.dtype == torch.float16
            and scale_dt == 0
            and (in_k & 7) == 0
            and gb_shift >= 0
            and (n_blocks & (g_blk - 1)) == 0
        ):
            fn = getattr(lib, f"e8_qmv_m1_k{e8_k}_f16_fast")
            rows_per_sg = 4 if e8_k in (3, 4) else 2
            n_tg = (n + 4 * rows_per_sg - 1) // (4 * rows_per_sg)
            fn(
                x2d, cd, sc, b, lut, y2d,
                n, n_blocks, row_bytes, gb_shift, bias_dt, has_bias,
                threads=(n_tg * 128, 1, 1),
                group_size=(128, 1, 1),
            )
        else:
            fn = getattr(lib, f"e8_gemv_m1_k{e8_k}_{suffix}")
            n_tg = (n + 3) // 4
            fn(
                x2d, cd, sc, b, lut, y2d,
                n, in_k, n_blocks, row_bytes, g_blk, n_g, scale_dt, bias_dt, has_bias,
                threads=(n_tg * 128, 1, 1),
                group_size=(128, 1, 1),
            )
    elif m <= 8:
        fn = getattr(lib, f"e8_gemv_mn_k{e8_k}_{suffix}")
        n_tg = (n + 3) // 4
        fn(
            x2d, cd, sc, b, lut, y2d,
            m, n, in_k, n_blocks, row_bytes, g_blk, n_g, scale_dt, bias_dt, has_bias,
            threads=(n_tg * 128, 1, 1),
            group_size=(128, 1, 1),
        )
    else:
        gb_shift = _pow2_shift(g_blk)
        gb_shift_arg = gb_shift if gb_shift >= 0 else 0xFFFFFFFF
        fn = getattr(lib, f"e8_sgmm_tiled_k{e8_k}_{suffix}")
        gx = (n + 63) // 64
        gy = (m + 15) // 16
        fn(
            x2d, cd, sc, b, lut, y2d,
            m, n, in_k, n_blocks, row_bytes, g_blk, n_g, scale_dt, bias_dt, has_bias, gb_shift_arg,
            threads=(gx * 128, gy, 1),
            group_size=(128, 1, 1),
        )

    out = y2d.to(orig_dtype) if need_cast_back else y2d
    return out.reshape(out_shape)


_U_MODE_TAG = {0: "w4", 1: "w8", 2: "fp"}


def _prep_lrq_u_metal(
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    device: torch.device,
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int, int, int, int]:
    uw = u_weight if (u_weight.device == device and u_weight.is_contiguous()) else u_weight.to(device=device).contiguous()
    if u_mode == 2:
        us = _get_dummy(device, torch.uint8)
        uz = _get_dummy(device, torch.uint8)
        us_dt = _dtype_code(uw)
        uz_dt = 0
        sym_i = 1
        ug = rank
        ug_shift = 0xFFFFFFFF
        ung = 1
        u_row_bytes = rank
        return uw, us, uz, u_row_bytes, ug, ug_shift, ung, sym_i, us_dt, uz_dt
    if u_scales is None:
        raise ValueError("u_scales required for quantized LRQ-U")
    us = u_scales if (u_scales.device == device and u_scales.is_contiguous()) else u_scales.to(device=device).contiguous()
    uz, uz_dt = _resolve_zeros(u_zeros, bool(u_symmetric), device)
    us_dt = _dtype_code(us)
    sym_i = 1 if (u_symmetric or u_zeros is None) else 0
    ug = rank if (u_group_size <= 0 or u_group_size >= rank) else int(u_group_size)
    sh = _pow2_shift(ug)
    ug_shift = sh if sh >= 0 else 0xFFFFFFFF
    ung = (rank + ug - 1) // ug
    u_row_bytes = ((rank + 1) >> 1) if u_mode == 0 else rank
    return uw, us, uz, u_row_bytes, ug, ug_shift, ung, sym_i, us_dt, uz_dt


def fwht_block(
    x: torch.Tensor,
    signs_i8: torch.Tensor,
    block_size: int,
    inverse: bool = False,
    n_head: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused simdgroup-shuffle block-FWHT on Apple Silicon Metal."""
    bs = int(block_size)
    if bs not in (16, 32, 64, 128, 256, 512, 1024):
        raise ValueError(f"Unsupported block_size={bs}")
    lib = _get_lib()
    orig_dtype = x.dtype
    orig_shape = tuple(x.shape)
    in_k = orig_shape[-1]
    x2d = x if x.ndim == 2 else x.reshape(-1, in_k)
    m = int(x2d.shape[0])
    eff_head = in_k if n_head is None else int(n_head)
    need_cast_back = False
    if orig_dtype == torch.bfloat16 and not _HAS_BF16_KERNELS:
        x2d = x2d.to(torch.float32)
        need_cast_back = True
    elif orig_dtype not in _DTYPE_SUFFIX:
        x2d = x2d.to(torch.float32)
        need_cast_back = True
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()

    if out is None:
        y2d = torch.empty((m, eff_head), dtype=x2d.dtype, device=x2d.device)
        stride_out = eff_head
    else:
        if need_cast_back:
            y2d = torch.empty((m, eff_head), dtype=x2d.dtype, device=x2d.device)
            stride_out = eff_head
        else:
            y2d = out
            stride_out = int(out.stride(0))

    if m == 0 or eff_head == 0:
        if out is not None and need_cast_back:
            out[:, :eff_head].copy_(y2d.to(orig_dtype))
            return out
        return y2d if (out is not None or x.ndim == 2) else y2d.reshape(orig_shape[:-1] + (eff_head,))

    sg = (
        signs_i8
        if (signs_i8.device == x2d.device and signs_i8.dtype == torch.int8 and signs_i8.is_contiguous())
        else signs_i8.to(device=x2d.device, dtype=torch.int8).contiguous()
    )
    n_full = eff_head // bs
    suffix = _DTYPE_SUFFIX[x2d.dtype]
    fn = getattr(lib, f"fwht_block{bs}_{suffix}")
    if bs == 16:
        gx = (n_full + 7) // 8
    elif bs in (32, 64, 128, 256):
        gx = (n_full + 3) // 4
    else:
        gx = n_full
    gy = min(m, 65535)
    inv_i = 1 if inverse else 0
    fn(
        x2d, sg, y2d,
        m, in_k, stride_out, n_full, inv_i,
        threads=(gx * 128, gy, 1),
        group_size=(128, 1, 1),
    )

    if out is not None:
        if need_cast_back:
            out[:, :eff_head].copy_(y2d.to(orig_dtype))
        return out
    res = y2d.to(orig_dtype) if need_cast_back else y2d
    return res if x.ndim == 2 else res.reshape(orig_shape[:-1] + (eff_head,))


def lrq_u_add(
    y: torch.Tensor,
    h: torch.Tensor,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> None:
    """In-place `y += U(h)` on Apple Silicon Metal GPU."""
    lib = _get_lib()
    m, n = int(y.shape[0]), int(y.shape[1])
    if m == 0 or n == 0:
        return
    if y.dtype == torch.bfloat16 and not _HAS_BF16_KERNELS:
        y_f = y.to(torch.float32).contiguous()
        lrq_u_add(y_f, h.to(torch.float32), u_weight, u_scales, u_zeros, rank, u_mode, u_group_size, u_symmetric)
        y.copy_(y_f.to(torch.bfloat16))
        return
    suffix = _DTYPE_SUFFIX[y.dtype]
    tag = _U_MODE_TAG[int(u_mode)]
    h2d = (
        h
        if (h.device == y.device and h.dtype == y.dtype and h.is_contiguous())
        else h.to(device=y.device, dtype=y.dtype).contiguous()
    )
    uw, us, uz, u_row_bytes, ug, ug_shift, ung, sym_i, us_dt, uz_dt = _prep_lrq_u_metal(
        u_weight, u_scales, u_zeros, y.device, int(rank), int(u_mode), int(u_group_size), bool(u_symmetric)
    )
    if m <= 8:
        fn = getattr(lib, f"lrq_u_add_small_{tag}_{suffix}")
        gx = (n + 127) // 128
        fn(
            h2d, uw, us, uz, y,
            m, n, int(rank), u_row_bytes, ug, ug_shift, ung, sym_i, us_dt, uz_dt,
            threads=(gx * 128, 1, 1),
            group_size=(128, 1, 1),
        )
    else:
        fn = getattr(lib, f"lrq_u_add_tiled_{tag}_{suffix}")
        gx = (n + 31) // 32
        gy = (m + 31) // 32
        fn(
            h2d, uw, us, uz, y,
            m, n, int(rank), u_row_bytes, ug, ug_shift, ung, sym_i, us_dt, uz_dt,
            threads=(gx * 128, gy, 1),
            group_size=(128, 1, 1),
        )


def e8_lrq_linear(
    x_e8: torch.Tensor,
    h: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> Optional[torch.Tensor]:
    """Fused E8 + LRQ-U + Bias linear on Metal (true single-pass for FP16 M==1 fast path)."""
    e8_k = int(k)
    if e8_k not in (2, 3, 4, 5, 6):
        raise ValueError(f"Unsupported E8 level k={e8_k}; expected one of {{2, 3, 4, 5, 6}}")
    lib = _get_lib()
    x2d, orig_dtype, orig_shape, m, k_x, need_cast_back = _prepare_x(x_e8)
    in_k = int(in_features)
    n = int(codes.shape[0])
    out_shape = orig_shape[:-1] + (n,)
    if m == 0 or n == 0:
        return torch.empty(out_shape, dtype=orig_dtype, device=x_e8.device)

    n_blocks = int(math.ceil(in_k / 8.0))
    g_blk = max(1, int(group_blocks))
    sc = scales if scales.is_contiguous() else scales.contiguous()
    scale_dt = _dtype_code(sc)
    gb_shift = _pow2_shift(g_blk)

    if (
        e8_k in (3, 4, 5, 6)
        and m == 1
        and x2d.dtype == torch.float16
        and h.dtype == torch.float16
        and scale_dt == 0
        and (in_k & 7) == 0
        and gb_shift >= 0
        and (n_blocks & (g_blk - 1)) == 0
    ):
        cd = codes if codes.is_contiguous() else codes.contiguous()
        b, bias_dt, has_bias = _resolve_bias(bias, x2d.device)
        lut = _get_e8_lut_i8(x2d.device, e8_k)
        h2d = h.reshape(1, int(rank))
        if not h2d.is_contiguous():
            h2d = h2d.contiguous()
        uw, us, uz, u_row_bytes, ug, ug_shift, ung, sym_i, us_dt, uz_dt = _prep_lrq_u_metal(
            u_weight, u_scales, u_zeros, x2d.device, int(rank), int(u_mode), int(u_group_size), bool(u_symmetric)
        )
        y2d = torch.empty((1, n), dtype=torch.float16, device=x2d.device)
        fn = getattr(lib, f"e8_lrq_qmv_m1_k{e8_k}_f16_fast")
        rows_per_sg = 4 if e8_k in (3, 4) else 2
        n_tg = (n + 4 * rows_per_sg - 1) // (4 * rows_per_sg)
        fn(
            x2d, h2d, cd, sc, b, lut, uw, us, uz, y2d,
            n, n_blocks, int(cd.shape[1]), gb_shift, bias_dt, has_bias,
            int(rank), u_row_bytes, ug, ug_shift, ung, int(u_mode), sym_i, us_dt, uz_dt,
            threads=(n_tg * 128, 1, 1),
            group_size=(128, 1, 1),
        )
        out = y2d.to(orig_dtype) if need_cast_back else y2d
        return out.reshape(out_shape)

    y2d = e8_linear(x2d, codes, sc, bias, in_k, e8_k, g_blk)
    if y2d is None:
        return None
    lrq_u_add(y2d, h, u_weight, u_scales, u_zeros, rank, u_mode, u_group_size, u_symmetric)
    return y2d.reshape(out_shape)


def fwht_e8_linear(
    x_2d: torch.Tensor,
    signs_i8: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    in_features: int,
    k: int,
    group_blocks: int,
    block_size: int,
) -> Optional[torch.Tensor]:
    """Single-dispatch Metal M==1 fused FWHT -> E8 linear (FP16, K <= 4096, bs in {32,64,128,256})."""
    e8_k = int(k)
    in_k = int(in_features)
    bs = int(block_size) if int(block_size) > 0 else in_k
    if e8_k not in (3, 4, 5, 6):
        return None
    if bs not in (32, 64, 128, 256) or in_k <= 0 or in_k > 4096 or (in_k & 7) != 0 or (in_k % bs) != 0:
        return None
    if x_2d.dtype != torch.float16 or scales.dtype != torch.float16:
        return None
    if signs_i8.dtype != torch.int8 or signs_i8.device != x_2d.device:
        return None
    if x_2d.ndim != 2 or int(x_2d.shape[0]) != 1 or int(x_2d.shape[1]) != in_k:
        return None
    n = int(codes.shape[0])
    if n == 0:
        return torch.empty((1, 0), dtype=torch.float16, device=x_2d.device)

    n_blocks = in_k >> 3
    g_blk = max(1, int(group_blocks))
    gb_shift = _pow2_shift(g_blk)
    if gb_shift < 0 or (n_blocks & (g_blk - 1)) != 0:
        return None

    lib = _get_lib()
    fn = getattr(lib, f"fwht_e8_qmv_m1_k{e8_k}_f16_fast", None)
    if fn is None:
        return None

    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    sg = signs_i8 if signs_i8.is_contiguous() else signs_i8.contiguous()
    cd = codes if codes.is_contiguous() else codes.contiguous()
    sc = scales if scales.is_contiguous() else scales.contiguous()
    b, bias_dt, has_bias = _resolve_bias(bias, x_c.device)
    lut = _get_e8_lut_i8(x_c.device, e8_k)
    y2d = torch.empty((1, n), dtype=torch.float16, device=x_c.device)

    rows_per_sg = 4 if e8_k in (3, 4) else 2
    n_tg = (n + 4 * rows_per_sg - 1) // (4 * rows_per_sg)
    fn(
        x_c, sg, cd, sc, b, lut, y2d,
        n, in_k, n_blocks, int(cd.shape[1]), gb_shift, bs, bias_dt, has_bias,
        threads=(n_tg * 128, 1, 1),
        group_size=(128, 1, 1),
    )
    return y2d


def fwht_e8_lrq_linear(
    x_2d: torch.Tensor,
    signs_i8: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    z_2d: torch.Tensor,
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
    """Single-dispatch Metal M==1 fused FWHT -> E8 + LRQ-U linear (FP16, K <= 4096, R <= 256)."""
    e8_k = int(k)
    in_k = int(in_features)
    bs = int(block_size) if int(block_size) > 0 else in_k
    if e8_k not in (3, 4, 5, 6):
        return None
    if bs not in (32, 64, 128, 256) or in_k <= 0 or in_k > 4096 or (in_k & 7) != 0 or (in_k % bs) != 0:
        return None
    if x_2d.dtype != torch.float16 or z_2d.dtype != torch.float16 or scales.dtype != torch.float16:
        return None
    if signs_i8.dtype != torch.int8 or signs_i8.device != x_2d.device:
        return None
    if x_2d.ndim != 2 or int(x_2d.shape[0]) != 1 or int(x_2d.shape[1]) != in_k:
        return None
    rank = int(z_2d.shape[-1])
    if rank <= 0 or rank > 256:
        return None
    n = int(codes.shape[0])
    if n == 0:
        return torch.empty((1, 0), dtype=torch.float16, device=x_2d.device)

    n_blocks = in_k >> 3
    g_blk = max(1, int(group_blocks))
    gb_shift = _pow2_shift(g_blk)
    if gb_shift < 0 or (n_blocks & (g_blk - 1)) != 0:
        return None

    lib = _get_lib()
    fn = getattr(lib, f"fwht_e8_lrq_qmv_m1_k{e8_k}_f16_fast", None)
    if fn is None:
        return None

    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    sg = signs_i8 if signs_i8.is_contiguous() else signs_i8.contiguous()
    h2d = z_2d.reshape(1, rank)
    if not h2d.is_contiguous():
        h2d = h2d.contiguous()
    cd = codes if codes.is_contiguous() else codes.contiguous()
    sc = scales if scales.is_contiguous() else scales.contiguous()
    b, bias_dt, has_bias = _resolve_bias(bias, x_c.device)
    lut = _get_e8_lut_i8(x_c.device, e8_k)
    uw, us, uz, u_row_bytes, ug, ug_shift, ung, sym_i, us_dt, uz_dt = _prep_lrq_u_metal(
        u_qw, u_scales, u_zeros, x_c.device, rank, int(u_mode), int(u_group_size), bool(u_symmetric)
    )
    y2d = torch.empty((1, n), dtype=torch.float16, device=x_c.device)

    rows_per_sg = 4 if e8_k in (3, 4) else 2
    n_tg = (n + 4 * rows_per_sg - 1) // (4 * rows_per_sg)
    fn(
        x_c, sg, h2d, cd, sc, b, lut, uw, us, uz, y2d,
        n, in_k, n_blocks, int(cd.shape[1]), gb_shift, bs, bias_dt, has_bias,
        rank, u_row_bytes, ug, ug_shift, ung, int(u_mode), sym_i, us_dt, uz_dt,
        threads=(n_tg * 128, 1, 1),
        group_size=(128, 1, 1),
    )
    return y2d


def w4_lrq_linear(
    x_base: torch.Tensor,
    h: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> torch.Tensor:
    y2d = w4_linear(x_base, qweight_packed, scales, zeros, bias, in_features, group_size, symmetric)
    lrq_u_add(y2d, h, u_weight, u_scales, u_zeros, rank, u_mode, u_group_size, u_symmetric)
    return y2d


def w8_lrq_linear(
    x_base: torch.Tensor,
    h: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    symmetric: bool,
    u_weight: torch.Tensor,
    u_scales: Optional[torch.Tensor],
    u_zeros: Optional[torch.Tensor],
    rank: int,
    u_mode: int,
    u_group_size: int,
    u_symmetric: bool,
) -> torch.Tensor:
    y2d = w8_linear(x_base, qweight, scales, zeros, bias, in_features, group_size, symmetric)
    lrq_u_add(y2d, h, u_weight, u_scales, u_zeros, rank, u_mode, u_group_size, u_symmetric)
    return y2d


__all__ = [
    "is_available",
    "get_shader_path",
    "w4_linear",
    "w8_linear",
    "e8_linear",
    "fwht_block",
    "lrq_u_add",
    "e8_lrq_linear",
    "w4_lrq_linear",
    "w8_lrq_linear",
    "fwht_e8_linear",
    "fwht_e8_lrq_linear",
]
