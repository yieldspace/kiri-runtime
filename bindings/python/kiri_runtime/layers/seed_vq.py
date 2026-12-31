"""E8 lattice and Seed-VQ quantized PyTorch inference layers (`kiri_runtime.layers.seed_vq`)."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._cache import autocast_enabled, versions
from .ops import _linear

from kiri_runtime.kernels import fused_e8_linear, fused_fwht_block, fused_fwht_e8_linear
from kiri_runtime.layers.quant import dct_sign_orthogonal

# ---------------------------------------------------------------------------
# 1. Cross-Platform Overflow-Free PRNG Constants
# ---------------------------------------------------------------------------

C_S = 0x61C88647
C_P = 0x27D4EB2D
C_J = 0x165667B1
M1 = 0x7FEB352D
M2 = 0x2C1B3C6D
M3 = 0x297A2D39
U32_MASK = 0xFFFFFFFF

_IH4_STD = math.sqrt(21845.0)

_MODE_TO_BITS: Dict[str, int] = {
    "e8_1p0": 8,
    "e8_1p5": 12,
    "e8_2p0": 16,
    "e8_2p5": 20,
    "e8_3p0": 24,
    "seed_sub_2p0": 16,
    "seed_omp_2p0": 16,
}

_E8_MODE_TO_K: Dict[str, int] = {
    "e8_1p0": 2,
    "e8_1p5": 3,
    "e8_2p0": 4,
    "e8_2p5": 5,
    "e8_3p0": 6,
}


def _is_power_of_2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def hash32_safe(seeds: torch.Tensor, p: int, j: int, salt: int = 0) -> torch.Tensor:
    """Overflow-free uint32 hash implemented in signed int64 with `& 0xFFFFFFFF` after every op."""
    s = seeds.to(torch.int64) & U32_MASK
    salt_i = int(salt) & U32_MASK
    p_i = int(p) & U32_MASK
    j_i = int(j) & U32_MASK
    h = (s ^ salt_i) & U32_MASK
    h = (h * C_S) & U32_MASK
    h = (h + ((p_i * C_P) & U32_MASK)) & U32_MASK
    h = (h + ((j_i * C_J) & U32_MASK)) & U32_MASK
    h = ((h ^ (h >> 16)) * M1) & U32_MASK
    h = ((h ^ (h >> 15)) * M2) & U32_MASK
    h = ((h ^ (h >> 16)) * M3) & U32_MASK
    h = (h ^ (h >> 16)) & U32_MASK
    return h


def generate_seed_atoms(
    seeds: torch.Tensor,
    block_dim: int = 8,
    p: int = 0,
    salt: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate deterministic Irwin-Hall 4x uint8 atoms of shape `(*seeds.shape, block_dim)`."""
    d = int(block_dim)
    if d < 1:
        raise ValueError(f"block_dim must be >= 1, got {d}")
    cols: List[torch.Tensor] = []
    for j in range(d):
        h = hash32_safe(seeds, p, j, salt)
        b0 = h & 0xFF
        b1 = (h >> 8) & 0xFF
        b2 = (h >> 16) & 0xFF
        b3 = (h >> 24) & 0xFF
        s = (b0 + b1 + b2 + b3) - 510
        cols.append(s.to(dtype) / _IH4_STD)
    return torch.stack(cols, dim=-1)


# ---------------------------------------------------------------------------
# 2. Canonical Frozen Spec & Footprint Helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeedVQSpec:
    """Canonical frozen specification for KIRI-Seed / E8 Voronoi Ladder quantization."""

    mode: str = "e8_2p0"
    block_dim: int = 8
    bits_per_block: int = 16
    group_size: int = 128
    scale_bits: int = 16
    use_fwht: bool = False
    fwht_seed: int = 0
    layer_salt: int = 0
    refine_240: bool = True
    act_order: bool = True
    prng_id: str = "kiri_hash32_safe_ih4_v1"
    fwht_block_size: int = 0
    scale_quant: str = "none"
    ecvq_lambda: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in _MODE_TO_BITS:
            raise ValueError(f"Unsupported SeedVQ mode '{self.mode}'; expected one of {sorted(_MODE_TO_BITS)}")
        expected_bits = _MODE_TO_BITS[self.mode]
        if self.bits_per_block != expected_bits:
            raise ValueError(
                f"Mode '{self.mode}' requires bits_per_block={expected_bits}, got {self.bits_per_block}"
            )
        if self.block_dim != 8:
            raise ValueError(f"Mode '{self.mode}' requires block_dim=8, got {self.block_dim}")
        if self.scale_bits not in (16, 32):
            raise ValueError(f"scale_bits must be 16 or 32, got {self.scale_bits}")
        if self.group_size != -1 and self.group_size < 0:
            raise ValueError(f"group_size must be >= 0 (0 or -1 => per-row), got {self.group_size}")
        if self.prng_id != "kiri_hash32_safe_ih4_v1":
            raise ValueError(f"Unsupported prng_id '{self.prng_id}'")
        if self.fwht_block_size != 0 and (self.fwht_block_size < 8 or not _is_power_of_2(self.fwht_block_size)):
            raise ValueError(
                f"fwht_block_size must be 0 or a power of 2 >= 8, got {self.fwht_block_size}"
            )
        if self.scale_quant not in ("none", "uint8_row"):
            raise ValueError(f"scale_quant must be 'none' or 'uint8_row', got {self.scale_quant!r}")
        if not math.isfinite(float(self.ecvq_lambda)) or float(self.ecvq_lambda) < 0.0:
            raise ValueError(f"ecvq_lambda must be finite and >= 0.0, got {self.ecvq_lambda!r}")

    @property
    def is_e8(self) -> bool:
        return self.mode in _E8_MODE_TO_K

    @property
    def e8_k(self) -> int:
        if not self.is_e8:
            raise ValueError(f"Mode '{self.mode}' is not an E8 lattice mode")
        return _E8_MODE_TO_K[self.mode]

    @property
    def scale_dtype(self) -> torch.dtype:
        return torch.float16 if self.scale_bits == 16 else torch.float32

    @property
    def nominal_bpw(self) -> float:
        return float(self.bits_per_block) / float(self.block_dim)


E8VQSpec = SeedVQSpec

SEED_VQ_PRESETS: Dict[str, SeedVQSpec] = {
    "e8_1p0": SeedVQSpec(mode="e8_1p0", block_dim=8, bits_per_block=8),
    "e8_1p5": SeedVQSpec(mode="e8_1p5", block_dim=8, bits_per_block=12),
    "e8_2p0": SeedVQSpec(mode="e8_2p0", block_dim=8, bits_per_block=16),
    "e8_2p5": SeedVQSpec(mode="e8_2p5", block_dim=8, bits_per_block=20),
    "e8_3p0": SeedVQSpec(mode="e8_3p0", block_dim=8, bits_per_block=24),
    "seed_sub_2p0": SeedVQSpec(mode="seed_sub_2p0", block_dim=8, bits_per_block=16),
    "seed_omp_2p0": SeedVQSpec(mode="seed_omp_2p0", block_dim=8, bits_per_block=16),
}


def num_blocks(n_in: int, block_dim: int = 8) -> int:
    return int(math.ceil(int(n_in) / int(block_dim)))


def effective_group_blocks(n_in: int, spec: SeedVQSpec) -> int:
    b_tot = num_blocks(n_in, spec.block_dim)
    if spec.group_size <= 0:
        return max(1, b_tot)
    return max(1, int(spec.group_size) // int(spec.block_dim))


def num_groups(n_in: int, spec: SeedVQSpec) -> int:
    b_tot = num_blocks(n_in, spec.block_dim)
    g_blk = effective_group_blocks(n_in, spec)
    return int(math.ceil(b_tot / g_blk))


def packed_bytes_per_row(n_in: int, spec: SeedVQSpec) -> int:
    b_tot = num_blocks(n_in, spec.block_dim)
    return int(math.ceil(b_tot * spec.bits_per_block / 8.0))


def seed_vq_bytes(n_out: int, n_in: int, spec: SeedVQSpec) -> int:
    n_out = int(n_out)
    n_in = int(n_in)
    code_bytes = n_out * packed_bytes_per_row(n_in, spec)
    if spec.scale_quant == "uint8_row":
        scale_bytes = n_out * 2 + n_out * num_groups(n_in, spec)
    else:
        scale_bytes = n_out * num_groups(n_in, spec) * (spec.scale_bits // 8)
    return code_bytes + scale_bytes


def pack_row_uint8_scales(scales: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    s = scales.float()
    row_scale = s.amax(dim=1, keepdim=True).clamp_min(float(torch.finfo(torch.float16).tiny)).to(torch.float16)
    rs_f = row_scale.float().clamp_min(1e-30)
    q = torch.round((s / rs_f) * 255.0).clamp(1, 255).to(torch.uint8)
    return row_scale.contiguous(), q.contiguous()


def unpack_row_uint8_scales(scale_row: torch.Tensor, scales_q: torch.Tensor) -> torch.Tensor:
    return (scale_row.to(torch.float32) * (scales_q.to(torch.float32) / 255.0)).to(torch.float16).contiguous()


def _expand_block_scales(
    scales: torch.Tensor,
    n_blocks: int,
    group_blocks: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if scales.shape[1] == 1:
        return scales.to(dtype).expand(-1, n_blocks)
    return scales.to(dtype).repeat_interleave(group_blocks, dim=1)[:, :n_blocks]


# ---------------------------------------------------------------------------
# 3. Universal uint8 Bit Packing / Unpacking (8 / 12 / 16 / 20 / 24 bits)
# ---------------------------------------------------------------------------

def pack_block_codes(codes: torch.Tensor, bits_per_block: int) -> torch.Tensor:
    """Pack integer block codes `(n_out, B)` into `uint8[n_out, ceil(B * bits_per_block / 8)]`."""
    if codes.ndim != 2:
        raise ValueError(f"pack_block_codes expects 2D tensor, got {tuple(codes.shape)}")
    n_out, b_tot = codes.shape
    b = int(bits_per_block)
    n_bytes = int(math.ceil(b_tot * b / 8.0))
    c = codes.to(torch.int64)
    dev = c.device

    if b == 8:
        return (c & 0xFF).to(torch.uint8).contiguous()

    if b == 16:
        out = torch.empty((n_out, n_bytes), dtype=torch.uint8, device=dev)
        out[:, 0::2] = (c & 0xFF).to(torch.uint8)
        out[:, 1::2] = ((c >> 8) & 0xFF).to(torch.uint8)
        return out.contiguous()

    if b == 24:
        out = torch.empty((n_out, n_bytes), dtype=torch.uint8, device=dev)
        out[:, 0::3] = (c & 0xFF).to(torch.uint8)
        out[:, 1::3] = ((c >> 8) & 0xFF).to(torch.uint8)
        out[:, 2::3] = ((c >> 16) & 0xFF).to(torch.uint8)
        return out.contiguous()

    if b == 12:
        n_pairs = b_tot // 2
        out = torch.zeros((n_out, n_bytes), dtype=torch.uint8, device=dev)
        if n_pairs > 0:
            c0 = c[:, 0 : 2 * n_pairs : 2]
            c1 = c[:, 1 : 2 * n_pairs : 2]
            out[:, 0 : 3 * n_pairs : 3] = (c0 & 0xFF).to(torch.uint8)
            out[:, 1 : 3 * n_pairs : 3] = (((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)).to(torch.uint8)
            out[:, 2 : 3 * n_pairs : 3] = ((c1 >> 4) & 0xFF).to(torch.uint8)
        if b_tot % 2 == 1:
            cl = c[:, -1]
            out[:, 3 * n_pairs] = (cl & 0xFF).to(torch.uint8)
            out[:, 3 * n_pairs + 1] = ((cl >> 8) & 0x0F).to(torch.uint8)
        return out.contiguous()

    if b == 20:
        n_pairs = b_tot // 2
        out = torch.zeros((n_out, n_bytes), dtype=torch.uint8, device=dev)
        if n_pairs > 0:
            c0 = c[:, 0 : 2 * n_pairs : 2]
            c1 = c[:, 1 : 2 * n_pairs : 2]
            out[:, 0 : 5 * n_pairs : 5] = (c0 & 0xFF).to(torch.uint8)
            out[:, 1 : 5 * n_pairs : 5] = ((c0 >> 8) & 0xFF).to(torch.uint8)
            out[:, 2 : 5 * n_pairs : 5] = (((c0 >> 16) & 0x0F) | ((c1 & 0x0F) << 4)).to(torch.uint8)
            out[:, 3 : 5 * n_pairs : 5] = ((c1 >> 4) & 0xFF).to(torch.uint8)
            out[:, 4 : 5 * n_pairs : 5] = ((c1 >> 12) & 0xFF).to(torch.uint8)
        if b_tot % 2 == 1:
            cl = c[:, -1]
            out[:, 5 * n_pairs] = (cl & 0xFF).to(torch.uint8)
            out[:, 5 * n_pairs + 1] = ((cl >> 8) & 0xFF).to(torch.uint8)
            out[:, 5 * n_pairs + 2] = ((cl >> 16) & 0x0F).to(torch.uint8)
        return out.contiguous()

    raise ValueError(f"Unsupported bits_per_block={b}")


def unpack_block_codes(packed: torch.Tensor, n_blocks: int, bits_per_block: int) -> torch.Tensor:
    """Unpack `uint8[n_out, ceil(B * bits_per_block / 8)]` into `int64[n_out, B]`."""
    n_out = packed.shape[0]
    b_tot = int(n_blocks)
    b = int(bits_per_block)
    p = packed.to(torch.int64)
    dev = p.device

    if b == 8:
        return p[:, :b_tot].contiguous()

    if b == 16:
        lo = p[:, 0::2]
        hi = p[:, 1::2]
        return (lo | (hi << 8)).contiguous()

    if b == 24:
        b0 = p[:, 0::3]
        b1 = p[:, 1::3]
        b2 = p[:, 2::3]
        return (b0 | (b1 << 8) | (b2 << 16)).contiguous()

    if b == 12:
        n_pairs = b_tot // 2
        out = torch.empty((n_out, b_tot), dtype=torch.int64, device=dev)
        if n_pairs > 0:
            x0 = p[:, 0 : 3 * n_pairs : 3]
            x1 = p[:, 1 : 3 * n_pairs : 3]
            x2 = p[:, 2 : 3 * n_pairs : 3]
            out[:, 0 : 2 * n_pairs : 2] = x0 | ((x1 & 0x0F) << 8)
            out[:, 1 : 2 * n_pairs : 2] = (x1 >> 4) | (x2 << 4)
        if b_tot % 2 == 1:
            x0 = p[:, 3 * n_pairs]
            x1 = p[:, 3 * n_pairs + 1]
            out[:, -1] = x0 | ((x1 & 0x0F) << 8)
        return out.contiguous()

    if b == 20:
        n_pairs = b_tot // 2
        out = torch.empty((n_out, b_tot), dtype=torch.int64, device=dev)
        if n_pairs > 0:
            x0 = p[:, 0 : 5 * n_pairs : 5]
            x1 = p[:, 1 : 5 * n_pairs : 5]
            x2 = p[:, 2 : 5 * n_pairs : 5]
            x3 = p[:, 3 : 5 * n_pairs : 5]
            x4 = p[:, 4 : 5 * n_pairs : 5]
            out[:, 0 : 2 * n_pairs : 2] = x0 | (x1 << 8) | ((x2 & 0x0F) << 16)
            out[:, 1 : 2 * n_pairs : 2] = (x2 >> 4) | (x3 << 4) | (x4 << 12)
        if b_tot % 2 == 1:
            x0 = p[:, 5 * n_pairs]
            x1 = p[:, 5 * n_pairs + 1]
            x2 = p[:, 5 * n_pairs + 2]
            out[:, -1] = x0 | (x1 << 8) | ((x2 & 0x0F) << 16)
        return out.contiguous()

    raise ValueError(f"Unsupported bits_per_block={b}")


# ---------------------------------------------------------------------------
# 4. Deterministic Sign-FWHT Transform (0 Buffer Bytes + Thread-Local Cache)
# ---------------------------------------------------------------------------

_FUSED_FWHT_BLOCK_SIZES = (16, 32, 64, 128, 256, 512, 1024)
_FWHT_SIGNS_I8_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}
_FWHT_SIGNS_TYPED_CACHE: Dict[Tuple[int, int, str, str], torch.Tensor] = {}
_DCT_TAIL_CACHE: Dict[Tuple[int, int, str, str, bool], torch.Tensor] = {}
_HADAMARD_CACHE: Dict[Tuple[int, str, str], torch.Tensor] = {}

_SHARED_FWHT_ENABLED: bool = True
_SHARED_FWHT_CAPACITY: int = 4
_SHARED_FWHT_TLS = threading.local()


def _get_fwht_signs_i8(n: int, seed: int, device: torch.device) -> torch.Tensor:
    key = (int(n), int(seed), str(device))
    cached = _FWHT_SIGNS_I8_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        s = (torch.randint(0, 2, (int(n),), generator=gen, dtype=torch.int64) * 2 - 1).to(dtype=torch.int8)
        s_dev = s.to(device=device).contiguous()
    if len(_FWHT_SIGNS_I8_CACHE) >= 4096:
        _FWHT_SIGNS_I8_CACHE.clear()
    _FWHT_SIGNS_I8_CACHE[key] = s_dev
    return s_dev


def get_fwht_signs_for_graph(
    in_features: int,
    seed: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    _ = block_size
    return _get_fwht_signs_i8(in_features, seed, device)


def _fwht_signs(n: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(n), int(seed), str(device), str(dtype))
    cached = _FWHT_SIGNS_TYPED_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        s = _get_fwht_signs_i8(n, seed, device).to(dtype=dtype).contiguous()
    if len(_FWHT_SIGNS_TYPED_CACHE) >= 4096:
        _FWHT_SIGNS_TYPED_CACHE.clear()
    _FWHT_SIGNS_TYPED_CACHE[key] = s
    return s


def _get_dct_sign_ortho_cached(
    r: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    transpose: bool,
) -> torch.Tensor:
    key = (int(r), int(seed), str(device), str(dtype), bool(transpose))
    cached = _DCT_TAIL_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        q = dct_sign_orthogonal(r, seed=seed, device=device, dtype=dtype)
        mat = q.T.contiguous() if transpose else q.contiguous()
    if len(_DCT_TAIL_CACHE) >= 1024:
        _DCT_TAIL_CACHE.clear()
    _DCT_TAIL_CACHE[key] = mat
    return mat


def _fwht_core(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    if n == 1:
        return x
    h = x.clone()
    shape = h.shape
    half = 1
    while half < n:
        h = h.reshape(*shape[:-1], n // (2 * half), 2, half)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2)
        half *= 2
    return h.reshape(shape) * (1.0 / math.sqrt(float(n)))


def _get_fwht_tls():
    ring = getattr(_SHARED_FWHT_TLS, "ring", None)
    if ring is None:
        ring = OrderedDict()
        _SHARED_FWHT_TLS.ring = ring
        _SHARED_FWHT_TLS.scopes = []
        _SHARED_FWHT_TLS.hits = 0
        _SHARED_FWHT_TLS.misses = 0
    return _SHARED_FWHT_TLS


def shared_fwht_enabled() -> bool:
    return _SHARED_FWHT_ENABLED


def set_shared_fwht(enabled: bool) -> None:
    global _SHARED_FWHT_ENABLED
    _SHARED_FWHT_ENABLED = bool(enabled)


def clear_shared_fwht_cache() -> None:
    tls = _get_fwht_tls()
    tls.ring.clear()
    for scope in tls.scopes:
        scope.clear()


def fwht_cache_stats() -> Dict[str, int]:
    tls = _get_fwht_tls()
    py_entries = len(tls.scopes[-1]) if tls.scopes else len(tls.ring)
    return {"hits": int(tls.hits), "misses": int(tls.misses), "entries": int(py_entries)}


def reset_fwht_cache_stats() -> None:
    tls = _get_fwht_tls()
    tls.hits = 0
    tls.misses = 0


@contextmanager
def shared_fwht_scope():
    tls = _get_fwht_tls()
    scope: Dict[Tuple[Any, ...], Tuple[torch.Tensor, torch.Tensor, int]] = {}
    tls.scopes.append(scope)
    try:
        yield
    finally:
        scope.clear()
        tls.scopes.pop()


def _make_fwht_cache_key(
    x: torch.Tensor,
    seed: int,
    block_size: int,
    inverse: bool,
) -> Optional[Tuple[Any, ...]]:
    if (
        x.requires_grad
        or x.numel() == 0
        or torch.jit.is_tracing()
        or torch.onnx.is_in_onnx_export()
    ):
        return None
    if x.is_inference() or autocast_enabled(x):
        return None
    ver = int(x._version)
    return (
        x.device,
        int(x.data_ptr()),
        tuple(x.shape),
        tuple(x.stride()),
        x.is_neg(),
        x.dtype,
        ver,
        int(seed),
        int(block_size),
        bool(inverse),
    )


def _get_hadamard_matrix(b: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    b = int(b)
    if not _is_power_of_2(b):
        raise ValueError(f"Hadamard block size must be a power of 2, got {b}")
    target_dt = torch.float32 if (device.type == "mps" and dtype == torch.float64) else dtype
    key = (b, str(device), str(target_dt))
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        h = torch.ones((1, 1), dtype=torch.float64, device="cpu")
        while h.shape[0] < b:
            top = torch.cat((h, h), dim=1)
            bot = torch.cat((h, -h), dim=1)
            h = torch.cat((top, bot), dim=0)
        h = (h * (1.0 / math.sqrt(float(b)))).to(device=device, dtype=target_dt).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def _fwht_transform_uncached(
    x: torch.Tensor,
    seed: int = 0,
    inverse: bool = False,
    block_size: int = 0,
) -> torch.Tensor:
    n = x.shape[-1]
    bs = int(block_size)
    if bs > 0:
        if not _is_power_of_2(bs):
            raise ValueError(f"block_size must be a power of 2, got {bs}")
        n_full = n // bs
        rem = n % bs
        n_head = n_full * bs
        if (
            n_full > 0
            and bs in _FUSED_FWHT_BLOCK_SIZES
            and not x.requires_grad
            and x.device.type in ("cpu", "cuda", "mps")
        ):
            s_i8 = _get_fwht_signs_i8(n, seed=seed, device=x.device)
            if rem == 0:
                out = fused_fwht_block(x, s_i8, bs, inverse=inverse)
                if out is not None:
                    return out
            else:
                orig_shape = x.shape
                x2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, n).contiguous()
                out_2d = torch.empty((x2d.shape[0], n), device=x.device, dtype=x.dtype)
                res = fused_fwht_block(x2d, s_i8, bs, inverse=inverse, n_head=n_head, out=out_2d)
                if res is not None:
                    q_mat = _get_dct_sign_ortho_cached(
                        rem, seed ^ 0x9E3779B9, x.device, x.dtype, transpose=(not inverse)
                    )
                    out_2d[:, n_head:].copy_(x2d[:, n_head:] @ q_mat)
                    return out_2d.reshape(orig_shape)
        s = _fwht_signs(n, seed=seed, device=x.device, dtype=x.dtype)
        parts: List[torch.Tensor] = []
        if n_full > 0:
            H_B = _get_hadamard_matrix(bs, x.device, x.dtype)
            if not inverse:
                xp = (x[..., :n_head] * s[:n_head]).reshape(*x.shape[:-1], n_full, bs) @ H_B
                parts.append(xp.reshape(*x.shape[:-1], n_head))
            else:
                xp = (x[..., :n_head].reshape(*x.shape[:-1], n_full, bs) @ H_B).reshape(*x.shape[:-1], n_head) * s[:n_head]
                parts.append(xp)
        if rem > 0:
            q_mat = _get_dct_sign_ortho_cached(
                rem, seed ^ 0x9E3779B9, x.device, x.dtype, transpose=(not inverse)
            )
            parts.append(x[..., n_head:] @ q_mat)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    if _is_power_of_2(n):
        if (
            n in _FUSED_FWHT_BLOCK_SIZES
            and not x.requires_grad
            and x.device.type in ("cpu", "cuda", "mps")
        ):
            s_i8 = _get_fwht_signs_i8(n, seed=seed, device=x.device)
            out = fused_fwht_block(x, s_i8, n, inverse=inverse)
            if out is not None:
                return out
        s = _fwht_signs(n, seed=seed, device=x.device, dtype=x.dtype)
        if not inverse:
            return _fwht_core(x * s)
        return _fwht_core(x) * s
    q_mat = _get_dct_sign_ortho_cached(n, seed, x.device, x.dtype, transpose=(not inverse))
    return x @ q_mat


def fwht_transform(
    x: torch.Tensor,
    seed: int = 0,
    inverse: bool = False,
    block_size: int = 0,
) -> torch.Tensor:
    """Deterministic orthonormal sign-FWHT along the last dim (DCT-sign fallback if non-pow2)."""
    if not _SHARED_FWHT_ENABLED:
        return _fwht_transform_uncached(x, seed=seed, inverse=inverse, block_size=block_size)

    tls = _get_fwht_tls()
    active_scope = tls.scopes[-1] if tls.scopes else None
    key = _make_fwht_cache_key(x, seed, block_size, inverse)
    if key is None:
        return _fwht_transform_uncached(x, seed=seed, inverse=inverse, block_size=block_size)

    cache = active_scope if active_scope is not None else tls.ring
    entry = cache.get(key)
    if entry is not None and entry[1]._version == entry[2]:
        if active_scope is None:
            cache.move_to_end(key)
        tls.hits += 1
        return entry[1]
    tls.misses += 1
    y = _fwht_transform_uncached(x, seed=seed, inverse=inverse, block_size=block_size)
    if not y.is_inference():
        cache[key] = (x, y, y._version)
        if active_scope is None and len(cache) > _SHARED_FWHT_CAPACITY:
            cache.popitem(last=False)
    return y


# ---------------------------------------------------------------------------
# 5. Generalized Half-Bit E8 Voronoi Ladder Decoder (k = 2, 3, 4, 5, 6)
# ---------------------------------------------------------------------------

def _cvp_d8(x: torch.Tensor) -> torch.Tensor:
    r = torch.round(x)
    r_sum = r.sum(dim=-1)
    odd = (r_sum - 2.0 * torch.floor(r_sum * 0.5)) > 0.5
    diff = x - r
    idx = diff.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(diff >= 0.0, torch.ones_like(diff), -torch.ones_like(diff))
    flip = torch.zeros_like(r)
    flip.scatter_(-1, idx, step.gather(-1, idx))
    return torch.where(odd.unsqueeze(-1), r + flip, r)


def cvp_e8(x: torch.Tensor) -> torch.Tensor:
    """Exact branch-free Conway-Sloane O(8) nearest-point quantizer for E_8."""
    z0 = _cvp_d8(x)
    z1 = _cvp_d8(x - 0.5) + 0.5
    d0 = (x - z0).square().sum(dim=-1, keepdim=True)
    d1 = (x - z1).square().sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, z0, z1)


def _integer_snf_8x8(mat: List[List[int]]) -> Tuple[List[List[int]], List[List[int]], List[int]]:
    n = len(mat)
    A = [[int(mat[i][j]) for j in range(n)] for i in range(n)]
    U = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    V = [[1 if i == j else 0 for j in range(n)] for i in range(n)]

    def _swap_rows(i: int, j: int) -> None:
        A[i], A[j] = A[j], A[i]
        U[i], U[j] = U[j], U[i]

    def _swap_cols(i: int, j: int) -> None:
        for r in range(n):
            A[r][i], A[r][j] = A[r][j], A[r][i]
            V[r][i], V[r][j] = V[r][j], V[r][i]

    def _neg_row(i: int) -> None:
        A[i] = [-v for v in A[i]]
        U[i] = [-v for v in U[i]]

    def _add_row(dst: int, src: int, q: int) -> None:
        for c in range(n):
            A[dst][c] += q * A[src][c]
            U[dst][c] += q * U[src][c]

    def _add_col(dst: int, src: int, q: int) -> None:
        for r in range(n):
            A[r][dst] += q * A[r][src]
            V[r][dst] += q * V[r][src]

    for k in range(n):
        while True:
            piv = None
            piv_val = None
            for i in range(k, n):
                for j in range(k, n):
                    val = abs(A[i][j])
                    if val != 0 and (piv_val is None or val < piv_val):
                        piv_val = val
                        piv = (i, j)
            if piv is None:
                break
            pi, pj = piv
            if pi != k:
                _swap_rows(k, pi)
            if pj != k:
                _swap_cols(k, pj)
            if A[k][k] < 0:
                _neg_row(k)

            changed = False
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    q = A[i][k] // A[k][k]
                    _add_row(i, k, -q)
                    if A[i][k] != 0:
                        changed = True
            for j in range(k + 1, n):
                if A[k][j] != 0:
                    q = A[k][j] // A[k][k]
                    _add_col(j, k, -q)
                    if A[k][j] != 0:
                        changed = True
            if changed:
                continue

            bad = None
            for i in range(k + 1, n):
                for j in range(k + 1, n):
                    if A[i][j] % A[k][k] != 0:
                        bad = i
                        break
                if bad is not None:
                    break
            if bad is not None:
                _add_row(k, bad, 1)
                continue
            break

    diag = [A[i][i] for i in range(n)]
    return U, V, diag


def _invert_unimodular_int(mat: List[List[int]]) -> List[List[int]]:
    n = len(mat)
    aug = [
        [Fraction(mat[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ValueError("Matrix is singular")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
    inv = []
    for i in range(n):
        row = []
        for j in range(n):
            val = aug[i][n + j]
            if val.denominator != 1:
                raise ValueError("Matrix is not unimodular")
            row.append(int(val.numerator))
        inv.append(row)
    return inv


def _build_b_e8_f64() -> torch.Tensor:
    return torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        ],
        dtype=torch.float64,
    )


def _build_phi_f64() -> torch.Tensor:
    blk = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64)
    return torch.kron(torch.eye(4, dtype=torch.float64), blk)


def _build_e8_roots_240_f64() -> torch.Tensor:
    roots: List[List[float]] = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    v = [0.0] * 8
                    v[i] = si
                    v[j] = sj
                    roots.append(v)
    for mask in range(256):
        if bin(mask).count("1") % 2 == 0:
            v = [-0.5 if ((mask >> i) & 1) else 0.5 for i in range(8)]
            roots.append(v)
    return torch.tensor(roots, dtype=torch.float64)


_A_TIE_F64 = (2.0 ** -19) * torch.tensor([1, 3, 9, 27, 81, 243, 729, 2187], dtype=torch.float64)
_E8_SHIFT = 0.25
_B_E8_F64 = _build_b_e8_f64()
_PHI_F64 = _build_phi_f64()
_ROOTS_240_F64 = _build_e8_roots_240_f64()


@dataclass(frozen=True)
class _E8LevelParams:
    k: int
    bits: int
    b_tilde: torch.Tensor
    b_tilde_inv: torch.Tensor
    phi_k: torch.Tensor
    phi_inv_k: torch.Tensor
    radices: Tuple[int, ...]
    bit_widths: Tuple[int, ...]
    bit_shifts: Tuple[int, ...]


_E8_LEVEL_CACHE: Dict[int, _E8LevelParams] = {}


def _get_e8_level_params(k: int) -> _E8LevelParams:
    if k in _E8_LEVEL_CACHE:
        return _E8_LEVEL_CACHE[k]
    if k not in (3, 4, 5, 6):
        raise ValueError(f"Unsupported E8 ladder level k={k}; expected one of {{3, 4, 5, 6}}")

    b_e8 = _B_E8_F64
    b_e8_inv = torch.round(torch.linalg.inv(b_e8) * 2.0) / 2.0
    phi_k = torch.linalg.matrix_power(_PHI_F64, k)
    phi_inv_k = torch.linalg.inv(phi_k)

    if k % 2 == 0:
        radix = 2 ** (k // 2)
        bw = k // 2
        b_tilde = b_e8.clone()
        b_tilde_inv = b_e8_inv.clone()
        radices = tuple([radix] * 8)
        bit_widths = tuple([bw] * 8)
    else:
        m_f = b_e8 @ phi_k @ b_e8_inv
        m_int = [[int(round(float(m_f[i, j].item()))) for j in range(8)] for i in range(8)]
        _u, v, diag = _integer_snf_8x8(m_int)
        v_inv_int = _invert_unimodular_int(v)
        v_inv = torch.tensor(v_inv_int, dtype=torch.float64)
        v_t = torch.tensor(v, dtype=torch.float64)
        b_tilde = v_inv @ b_e8
        b_tilde_inv = b_e8_inv @ v_t
        radices = tuple(int(s) for s in diag)
        bit_widths = tuple(int(round(math.log2(s))) for s in radices)

    shifts: List[int] = []
    acc = 0
    for bw in bit_widths:
        shifts.append(acc)
        acc += bw

    params = _E8LevelParams(
        k=k,
        bits=4 * k,
        b_tilde=b_tilde,
        b_tilde_inv=b_tilde_inv,
        phi_k=phi_k,
        phi_inv_k=phi_inv_k,
        radices=radices,
        bit_widths=bit_widths,
        bit_shifts=tuple(shifts),
    )
    _E8_LEVEL_CACHE[k] = params
    return params


def get_e8_ladder_info(k: int) -> Dict[str, object]:
    p = _get_e8_level_params(k)
    return {
        "k": p.k,
        "bits": p.bits,
        "b_tilde": p.b_tilde.clone(),
        "b_tilde_inv": p.b_tilde_inv.clone(),
        "phi_k": p.phi_k.clone(),
        "phi_inv_k": p.phi_inv_k.clone(),
        "radices": p.radices,
        "bit_widths": p.bit_widths,
        "det_b_tilde": float(torch.linalg.det(p.b_tilde).item()),
    }


def _unpack_e8_digits(codes: torch.Tensor, p: _E8LevelParams) -> torch.Tensor:
    cols = [((codes >> p.bit_shifts[i]) & (p.radices[i] - 1)) for i in range(8)]
    return torch.stack(cols, dim=-1)


def decode_e8_codes(
    codes: torch.Tensor,
    k: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact 0-byte decode of E8 Voronoi ladder codes `(...,)` -> `(..., 8)`."""
    if k == 2:
        return _decode_e8_1p0_codes(codes, dtype=dtype)
    p = _get_e8_level_params(k)
    dev = codes.device
    calc_dt = torch.float64 if (dtype == torch.float64 and dev.type != "mps") else torch.float32
    amp_dev = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=amp_dev, enabled=False):
        b_tilde = p.b_tilde.to(device=dev, dtype=calc_dt)
        phi_k = p.phi_k.to(device=dev, dtype=calc_dt)
        phi_inv_k = p.phi_inv_k.to(device=dev, dtype=calc_dt)
        a_tie = _A_TIE_F64.to(device=dev, dtype=calc_dt)

        digits = _unpack_e8_digits(codes.to(torch.int64), p).to(calc_dt)
        x = digits @ b_tilde + _E8_SHIFT
        q = cvp_e8((x - a_tie) @ phi_inv_k)
        u = x - q @ phi_k
    if dev.type == "mps" and dtype == torch.float64:
        return u
    return u.to(dtype)


_E8_1P0_LUT_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}


def _get_e8_1p0_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), str(dtype))
    cached = _E8_1P0_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    roots = _ROOTS_240_F64.clone()
    axes = []
    for i in range(8):
        for s in (1.0, -1.0):
            v = [0.0] * 8
            v[i] = 0.8 * s
            axes.append(v)
    cb = torch.cat([roots, torch.tensor(axes, dtype=torch.float64)], dim=0)
    cb = cb / torch.sqrt((cb ** 2).mean())
    out = cb.to(device=device, dtype=dtype).contiguous()
    _E8_1P0_LUT_CACHE[key] = out
    return out


def _decode_e8_1p0_codes(codes_int: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    lut = _get_e8_1p0_lut(codes_int.device, dtype)
    return lut[codes_int.to(torch.long) & 0xFF]


def split_e8_2p0_nested(codes_2p0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless modular decomposition of `e8_2p0` codes into `(coarse_1p0, coset_1p0)` uint8 streams."""
    c = codes_2p0.to(torch.int64)
    coarse = torch.zeros_like(c)
    coset = torch.zeros_like(c)
    for i in range(8):
        di = (c >> (2 * i)) & 3
        coset = coset | ((di & 1) << i)
        coarse = coarse | (((di >> 1) & 1) << i)
    return coarse.to(torch.uint8), coset.to(torch.uint8)


def merge_e8_2p0_nested(coarse_1p0: torch.Tensor, coset_1p0: torch.Tensor) -> torch.Tensor:
    """Losslessly reassemble `(coarse_1p0, coset_1p0)` uint8 streams back into 16-bit `e8_2p0` codes."""
    q = coarse_1p0.to(torch.int64)
    r = coset_1p0.to(torch.int64)
    out = torch.zeros_like(q)
    for i in range(8):
        di = (((q >> i) & 1) << 1) | ((r >> i) & 1)
        out = out | (di << (2 * i))
    return out


_SUB_LEVELS = (-1.5, -0.5, 0.5, 1.5)
_OMP_RHO = 0.65


def _decode_seed_sub_codes(codes: torch.Tensor, salt: int, dtype: torch.dtype) -> torch.Tensor:
    dev = codes.device
    c = codes.to(torch.int64)
    seed_idx = c & 0x0FFF
    q0_idx = (c >> 12) & 0x03
    q1_idx = (c >> 14) & 0x03
    levels = torch.tensor(_SUB_LEVELS, dtype=dtype, device=dev)
    c0 = levels[q0_idx].unsqueeze(-1)
    c1 = levels[q1_idx].unsqueeze(-1)
    a0 = generate_seed_atoms(seed_idx, block_dim=8, p=0, salt=salt, dtype=dtype)
    a1 = generate_seed_atoms(seed_idx, block_dim=8, p=1, salt=salt, dtype=dtype)
    return c0 * a0 + c1 * a1


def _decode_seed_omp_codes(codes: torch.Tensor, salt: int, dtype: torch.dtype) -> torch.Tensor:
    c = codes.to(torch.int64)
    idx0 = c & 0x7F
    s0 = torch.where(((c >> 7) & 1) == 0, 1.0, -1.0).to(dtype).unsqueeze(-1)
    idx1 = (c >> 8) & 0x7F
    s1 = torch.where(((c >> 15) & 1) == 0, 1.0, -1.0).to(dtype).unsqueeze(-1)
    a0 = generate_seed_atoms(idx0, block_dim=8, p=0, salt=salt, dtype=dtype)
    a1 = generate_seed_atoms(idx1, block_dim=8, p=1, salt=salt, dtype=dtype)
    a0 = a0 / a0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    a1 = a1 / a1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return s0 * a0 + (_OMP_RHO * s1) * a1


def _decode_codes_matrix(codes_int: torch.Tensor, spec: SeedVQSpec, dtype: torch.dtype) -> torch.Tensor:
    if spec.mode == "e8_1p0":
        return _decode_e8_1p0_codes(codes_int, dtype=dtype)
    if spec.is_e8:
        return decode_e8_codes(codes_int, k=spec.e8_k, dtype=dtype)
    if spec.mode == "seed_sub_2p0":
        return _decode_seed_sub_codes(codes_int, salt=spec.layer_salt, dtype=dtype)
    if spec.mode == "seed_omp_2p0":
        return _decode_seed_omp_codes(codes_int, salt=spec.layer_salt, dtype=dtype)
    raise ValueError(f"Unsupported mode: {spec.mode}")


# ---------------------------------------------------------------------------
# 6. Zero-Codebook Inference Modules: `SeedVQLinear` & `SeedVQConv1d`
# ---------------------------------------------------------------------------

class _SeedVQBase(nn.Module):
    def _packed_version(self):
        return versions(self.buffers(recurse=False))

    def _effective_scales(self) -> torch.Tensor:
        if self.spec.scale_quant != "uint8_row":
            return self.scales
        key = versions((self.scale_row, self.scales))
        if key is None or self._scales_fp16_cache is None or key != self._scale_key:
            self._scales_fp16_cache = unpack_row_uint8_scales(self.scale_row, self.scales)
            self._scale_key = key
        return self._scales_fp16_cache

    def _refresh_materialized(self) -> None:
        key = self._packed_version()
        if key is None or self._cached_weight is None or key != self._weight_key:
            dtype = self._cached_weight.dtype if self._cached_weight is not None else None
            self.materialize_cache(dtype=dtype)

    def _load_from_state_dict(self, *args, **kwargs):
        self._scales_fp16_cache = None
        self._cached_weight = None
        super()._load_from_state_dict(*args, **kwargs)


class SeedVQLinear(_SeedVQBase):
    """Packed zero-codebook E8 / Seed-VQ inference drop-in replacement for `nn.Linear`."""

    use_fused_kernels: bool = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        spec: SeedVQSpec,
        *,
        codes: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        scale_row: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        use_fused_kernels: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.spec = spec
        self.use_fused_kernels = bool(use_fused_kernels)
        self.num_blocks = num_blocks(self.in_features, spec.block_dim)
        self.group_blocks = effective_group_blocks(self.in_features, spec)
        self.n_groups = num_groups(self.in_features, spec)
        self.packed_row_bytes = packed_bytes_per_row(self.in_features, spec)

        if codes is None:
            c_buf = torch.zeros((self.out_features, self.packed_row_bytes), dtype=torch.uint8)
        else:
            if codes.dtype != torch.uint8 or tuple(codes.shape) != (self.out_features, self.packed_row_bytes):
                raise ValueError(
                    f"codes must be uint8[{(self.out_features, self.packed_row_bytes)}], "
                    f"got {codes.dtype}{tuple(codes.shape)}"
                )
            c_buf = codes.detach().contiguous()

        if spec.scale_quant == "uint8_row":
            if scales is None:
                s_buf = torch.full((self.out_features, self.n_groups), 255, dtype=torch.uint8)
            else:
                if tuple(scales.shape) != (self.out_features, self.n_groups):
                    raise ValueError(
                        f"scales must have shape {(self.out_features, self.n_groups)}, got {tuple(scales.shape)}"
                    )
                s_buf = scales.detach().to(torch.uint8).contiguous()
            if scale_row is None:
                sr_buf = torch.ones((self.out_features, 1), dtype=torch.float16)
            else:
                if tuple(scale_row.shape) != (self.out_features, 1):
                    raise ValueError(
                        f"scale_row must have shape {(self.out_features, 1)}, got {tuple(scale_row.shape)}"
                    )
                sr_buf = scale_row.detach().to(torch.float16).contiguous()
            self.register_buffer("codes", c_buf)
            self.register_buffer("scales", s_buf)
            self.register_buffer("scale_row", sr_buf)
        else:
            if scales is None:
                s_buf = torch.ones((self.out_features, self.n_groups), dtype=spec.scale_dtype)
            else:
                if tuple(scales.shape) != (self.out_features, self.n_groups):
                    raise ValueError(
                        f"scales must have shape {(self.out_features, self.n_groups)}, got {tuple(scales.shape)}"
                    )
                s_buf = scales.detach().to(spec.scale_dtype).contiguous()
            self.register_buffer("codes", c_buf)
            self.register_buffer("scales", s_buf)

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

        self.runtime_mode: str = "packed"
        self._cached_weight: Optional[torch.Tensor] = None
        self._scales_fp16_cache: Optional[torch.Tensor] = None

    def physical_bytes(self) -> int:
        total = 0
        for b in self.buffers(recurse=False):
            total += int(b.numel()) * int(b.element_size())
        if self.bias is not None:
            total += int(self.bias.numel()) * int(self.bias.element_size())
        return total

    def _decode_unit_vectors(self, dtype: torch.dtype) -> torch.Tensor:
        codes_int = unpack_block_codes(self.codes, self.num_blocks, self.spec.bits_per_block)
        return _decode_codes_matrix(codes_int, self.spec, dtype=dtype)

    def _assemble_weight(self, u: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        s_blk = _expand_block_scales(scales, self.num_blocks, self.group_blocks, dtype=u.dtype)
        w_pad = (u * s_blk.unsqueeze(-1)).reshape(self.out_features, self.num_blocks * self.spec.block_dim)
        w = w_pad[:, : self.in_features]
        if self.spec.use_fwht:
            w = fwht_transform(w, seed=self.spec.fwht_seed, inverse=True, block_size=self.spec.fwht_block_size)
        return w.to(dtype)

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else (self.bias.dtype if self.bias is not None else torch.float32)
        calc_dt = torch.float64 if (out_dt == torch.float64 and self.codes.device.type != "mps") else torch.float32
        u = self._decode_unit_vectors(dtype=calc_dt)
        return self._assemble_weight(u, self._effective_scales(), dtype=out_dt)

    def materialize_cache(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        w = self.dequantize_weight(dtype=dtype)
        self._cached_weight = w
        self._weight_key = self._packed_version()
        self.runtime_mode = "materialized"
        return w

    def clear_cache(self) -> None:
        self._cached_weight = None
        self._scales_fp16_cache = None
        self.runtime_mode = "packed"

    def _apply(self, fn):
        codes_orig = self._buffers.get("codes")
        scales_orig = self._buffers.get("scales")
        scale_row_orig = self._buffers.get("scale_row")
        if codes_orig is not None:
            self._buffers["codes"] = None
        if scales_orig is not None:
            self._buffers["scales"] = None
        if scale_row_orig is not None:
            self._buffers["scale_row"] = None
        try:
            res = super()._apply(fn)
        finally:
            if codes_orig is not None:
                c_dev = fn(torch.empty(0, device=codes_orig.device, dtype=torch.float32)).device
                self._buffers["codes"] = codes_orig.to(device=c_dev, dtype=torch.uint8)
            if scales_orig is not None:
                s_dev = fn(torch.empty(0, device=scales_orig.device, dtype=torch.float32)).device
                s_dt = torch.uint8 if self.spec.scale_quant == "uint8_row" else self.spec.scale_dtype
                self._buffers["scales"] = scales_orig.to(device=s_dev, dtype=s_dt)
            if scale_row_orig is not None:
                sr_dev = fn(torch.empty(0, device=scale_row_orig.device, dtype=torch.float32)).device
                self._buffers["scale_row"] = scale_row_orig.to(device=sr_dev, dtype=torch.float16)
        self._cached_weight = None
        self._scales_fp16_cache = None
        if self.runtime_mode == "materialized":
            self.runtime_mode = "packed"
        return res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not x.requires_grad
            and self.spec.is_e8
            and self.use_fused_kernels
            and self.runtime_mode in ("packed", "fused")
        ):
            if self.spec.use_fwht:
                eff_bs = self.spec.fwht_block_size if self.spec.fwht_block_size > 0 else self.in_features
                tls = _get_fwht_tls()
                in_shared_scope = bool(tls.scopes)
                if (
                    not in_shared_scope
                    and eff_bs in _FUSED_FWHT_BLOCK_SIZES
                    and self.in_features % eff_bs == 0
                    and x.device.type in ("cpu", "cuda", "mps")
                ):
                    signs = _get_fwht_signs_i8(self.in_features, self.spec.fwht_seed, x.device)
                    out = fused_fwht_e8_linear(
                        x,
                        signs,
                        self.codes,
                        self._effective_scales(),
                        self.bias,
                        self.in_features,
                        self.spec.e8_k,
                        self.group_blocks,
                        eff_bs,
                    )
                    if out is not None:
                        return out
                x_in = fwht_transform(
                    x,
                    seed=self.spec.fwht_seed,
                    inverse=False,
                    block_size=self.spec.fwht_block_size,
                )
            else:
                x_in = x
            out = fused_e8_linear(
                x_in,
                self.codes,
                self._effective_scales(),
                self.bias,
                self.in_features,
                self.spec.e8_k,
                self.group_blocks,
            )
            if out is not None:
                return out

        if self.runtime_mode == "materialized":
            self._refresh_materialized()
            w = self._cached_weight if self._cached_weight.dtype == x.dtype else self._cached_weight.to(x.dtype)
        else:
            w = self.dequantize_weight(dtype=x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return _linear(x, w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"mode='{self.spec.mode}', bits_per_block={self.spec.bits_per_block}, "
            f"group_size={self.spec.group_size}, use_fwht={self.spec.use_fwht}, "
            f"runtime_mode='{self.runtime_mode}', bias={self.bias is not None}"
        )


E8VQLinear = SeedVQLinear


class SeedVQConv1d(_SeedVQBase):
    """Packed zero-codebook E8 / Seed-VQ inference drop-in replacement for `nn.Conv1d`."""

    use_fused_kernels: bool = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        spec: SeedVQSpec,
        *,
        stride: int | Tuple[int, ...] = 1,
        padding: int | Tuple[int, ...] | str = 0,
        dilation: int | Tuple[int, ...] = 1,
        groups: int = 1,
        codes: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        scale_row: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        use_fused_kernels: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size[0]) if isinstance(kernel_size, (tuple, list)) else int(kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = int(groups)
        self.spec = spec
        self.use_fused_kernels = bool(use_fused_kernels)
        self.flat_in = (self.in_channels // max(1, self.groups)) * self.kernel_size
        self.num_blocks = num_blocks(self.flat_in, spec.block_dim)
        self.group_blocks = effective_group_blocks(self.flat_in, spec)
        self.n_groups = num_groups(self.flat_in, spec)
        self.packed_row_bytes = packed_bytes_per_row(self.flat_in, spec)

        if codes is None:
            c_buf = torch.zeros((self.out_channels, self.packed_row_bytes), dtype=torch.uint8)
        else:
            if codes.dtype != torch.uint8 or tuple(codes.shape) != (self.out_channels, self.packed_row_bytes):
                raise ValueError(
                    f"codes must be uint8[{(self.out_channels, self.packed_row_bytes)}], "
                    f"got {codes.dtype}{tuple(codes.shape)}"
                )
            c_buf = codes.detach().contiguous()

        if spec.scale_quant == "uint8_row":
            if scales is None:
                s_buf = torch.full((self.out_channels, self.n_groups), 255, dtype=torch.uint8)
            else:
                if tuple(scales.shape) != (self.out_channels, self.n_groups):
                    raise ValueError(
                        f"scales must have shape {(self.out_channels, self.n_groups)}, got {tuple(scales.shape)}"
                    )
                s_buf = scales.detach().to(torch.uint8).contiguous()
            if scale_row is None:
                sr_buf = torch.ones((self.out_channels, 1), dtype=torch.float16)
            else:
                if tuple(scale_row.shape) != (self.out_channels, 1):
                    raise ValueError(
                        f"scale_row must have shape {(self.out_channels, 1)}, got {tuple(scale_row.shape)}"
                    )
                sr_buf = scale_row.detach().to(torch.float16).contiguous()
            self.register_buffer("codes", c_buf)
            self.register_buffer("scales", s_buf)
            self.register_buffer("scale_row", sr_buf)
        else:
            if scales is None:
                s_buf = torch.ones((self.out_channels, self.n_groups), dtype=spec.scale_dtype)
            else:
                if tuple(scales.shape) != (self.out_channels, self.n_groups):
                    raise ValueError(
                        f"scales must have shape {(self.out_channels, self.n_groups)}, got {tuple(scales.shape)}"
                    )
                s_buf = scales.detach().to(spec.scale_dtype).contiguous()
            self.register_buffer("codes", c_buf)
            self.register_buffer("scales", s_buf)

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

        self.runtime_mode: str = "packed"
        self._cached_weight: Optional[torch.Tensor] = None
        self._scales_fp16_cache: Optional[torch.Tensor] = None

    def physical_bytes(self) -> int:
        total = 0
        for b in self.buffers(recurse=False):
            total += int(b.numel()) * int(b.element_size())
        if self.bias is not None:
            total += int(self.bias.numel()) * int(self.bias.element_size())
        return total

    def _is_pointwise_1x1(self) -> bool:
        return (
            self.kernel_size == 1
            and self.groups == 1
            and self.stride in (1, (1,))
            and self.padding in (0, (0,), "valid")
            and self.dilation in (1, (1,))
        )

    def _decode_unit_vectors(self, dtype: torch.dtype) -> torch.Tensor:
        codes_int = unpack_block_codes(self.codes, self.num_blocks, self.spec.bits_per_block)
        return _decode_codes_matrix(codes_int, self.spec, dtype=dtype)

    def _assemble_weight_2d(self, u: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        s_blk = _expand_block_scales(scales, self.num_blocks, self.group_blocks, dtype=u.dtype)
        w_pad = (u * s_blk.unsqueeze(-1)).reshape(self.out_channels, self.num_blocks * self.spec.block_dim)
        w = w_pad[:, : self.flat_in]
        if self.spec.use_fwht:
            w = fwht_transform(w, seed=self.spec.fwht_seed, inverse=True, block_size=self.spec.fwht_block_size)
        return w.to(dtype)

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else (self.bias.dtype if self.bias is not None else torch.float32)
        calc_dt = torch.float64 if (out_dt == torch.float64 and self.codes.device.type != "mps") else torch.float32
        u = self._decode_unit_vectors(dtype=calc_dt)
        w2d = self._assemble_weight_2d(u, self._effective_scales(), dtype=out_dt)
        return w2d.reshape(self.out_channels, self.in_channels // max(1, self.groups), self.kernel_size)

    def materialize_cache(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = dtype if dtype is not None else (self.bias.dtype if self.bias is not None else torch.float32)
        calc_dt = torch.float64 if (out_dt == torch.float64 and self.codes.device.type != "mps") else torch.float32
        u = self._decode_unit_vectors(dtype=calc_dt)
        w2d = self._assemble_weight_2d(u, self._effective_scales(), dtype=out_dt)
        self._cached_weight = w2d
        self._weight_key = self._packed_version()
        self.runtime_mode = "materialized"
        return w2d.reshape(self.out_channels, self.in_channels // max(1, self.groups), self.kernel_size)

    def clear_cache(self) -> None:
        self._cached_weight = None
        self._scales_fp16_cache = None
        self.runtime_mode = "packed"

    def _apply(self, fn):
        codes_orig = self._buffers.get("codes")
        scales_orig = self._buffers.get("scales")
        scale_row_orig = self._buffers.get("scale_row")
        if codes_orig is not None:
            self._buffers["codes"] = None
        if scales_orig is not None:
            self._buffers["scales"] = None
        if scale_row_orig is not None:
            self._buffers["scale_row"] = None
        try:
            res = super()._apply(fn)
        finally:
            if codes_orig is not None:
                c_dev = fn(torch.empty(0, device=codes_orig.device, dtype=torch.float32)).device
                self._buffers["codes"] = codes_orig.to(device=c_dev, dtype=torch.uint8)
            if scales_orig is not None:
                s_dev = fn(torch.empty(0, device=scales_orig.device, dtype=torch.float32)).device
                s_dt = torch.uint8 if self.spec.scale_quant == "uint8_row" else self.spec.scale_dtype
                self._buffers["scales"] = scales_orig.to(device=s_dev, dtype=s_dt)
            if scale_row_orig is not None:
                sr_dev = fn(torch.empty(0, device=scale_row_orig.device, dtype=torch.float32)).device
                self._buffers["scale_row"] = scale_row_orig.to(device=sr_dev, dtype=torch.float16)
        self._cached_weight = None
        self._scales_fp16_cache = None
        if self.runtime_mode == "materialized":
            self.runtime_mode = "packed"
        return res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not x.requires_grad
            and self.spec.is_e8
            and self.use_fused_kernels
            and self.runtime_mode in ("packed", "fused")
            and self._is_pointwise_1x1()
            and x.ndim == 3
        ):
            x_t = x.transpose(1, 2).contiguous()
            if self.spec.use_fwht:
                x_t = fwht_transform(
                    x_t,
                    seed=self.spec.fwht_seed,
                    inverse=False,
                    block_size=self.spec.fwht_block_size,
                ).contiguous()
            out = fused_e8_linear(
                x_t,
                self.codes,
                self._effective_scales(),
                self.bias,
                self.in_channels,
                self.spec.e8_k,
                self.group_blocks,
            )
            if out is not None:
                return out.transpose(1, 2)
        if self.runtime_mode == "materialized":
            self._refresh_materialized()
            w2d = self._cached_weight if self._cached_weight.dtype == x.dtype else self._cached_weight.to(x.dtype)
        else:
            u = self._decode_unit_vectors(
                dtype=torch.float64 if (x.dtype == torch.float64 and x.device.type != "mps") else torch.float32
            )
            w2d = self._assemble_weight_2d(u, self._effective_scales(), dtype=x.dtype)
        w = w2d.reshape(self.out_channels, self.in_channels // max(1, self.groups), self.kernel_size)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.conv1d(x, w, b, self.stride, self.padding, self.dilation, self.groups)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, mode='{self.spec.mode}', "
            f"bits_per_block={self.spec.bits_per_block}, group_size={self.spec.group_size}, "
            f"use_fwht={self.spec.use_fwht}, runtime_mode='{self.runtime_mode}', bias={self.bias is not None}"
        )


def set_vq_runtime_mode(model: nn.Module, mode: str) -> int:
    """Set runtime mode (`'packed'`, `'fused'`, or `'materialized'`) on all `SeedVQLinear`/`SeedVQConv1d`."""
    if mode not in ("packed", "fused", "materialized"):
        raise ValueError(f"mode must be 'packed', 'fused', or 'materialized', got {mode!r}")
    count = 0
    for mod in model.modules():
        if isinstance(mod, (SeedVQLinear, SeedVQConv1d)):
            if mode == "packed":
                mod.clear_cache()
            elif mode == "fused":
                mod.clear_cache()
                mod.runtime_mode = "fused"
            else:
                if mod._cached_weight is None:
                    mod.materialize_cache()
                else:
                    mod.runtime_mode = "materialized"
            count += 1
    return count


def materialize_vq_caches(model: nn.Module, dtype: Optional[torch.dtype] = None) -> int:
    count = 0
    for mod in model.modules():
        if isinstance(mod, (SeedVQLinear, SeedVQConv1d)):
            mod.materialize_cache(dtype=dtype)
            count += 1
    return count


def clear_vq_caches(model: nn.Module) -> int:
    count = 0
    for mod in model.modules():
        if isinstance(mod, (SeedVQLinear, SeedVQConv1d)):
            mod.clear_cache()
            count += 1
    return count


__all__ = [
    "SeedVQSpec",
    "E8VQSpec",
    "SEED_VQ_PRESETS",
    "SeedVQLinear",
    "E8VQLinear",
    "SeedVQConv1d",
    "hash32_safe",
    "generate_seed_atoms",
    "num_blocks",
    "effective_group_blocks",
    "num_groups",
    "packed_bytes_per_row",
    "seed_vq_bytes",
    "pack_row_uint8_scales",
    "unpack_row_uint8_scales",
    "pack_block_codes",
    "unpack_block_codes",
    "fwht_transform",
    "_get_fwht_signs_i8",
    "get_fwht_signs_for_graph",
    "shared_fwht_scope",
    "shared_fwht_enabled",
    "set_shared_fwht",
    "clear_shared_fwht_cache",
    "fwht_cache_stats",
    "reset_fwht_cache_stats",
    "cvp_e8",
    "get_e8_ladder_info",
    "decode_e8_codes",
    "split_e8_2p0_nested",
    "merge_e8_2p0_nested",
    "set_vq_runtime_mode",
    "materialize_vq_caches",
    "clear_vq_caches",
]
