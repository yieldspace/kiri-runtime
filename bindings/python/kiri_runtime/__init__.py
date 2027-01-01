"""kiri-runtime: lightweight inference runtime for quantized neural networks.

Core runtime (zero PyTorch dependency; requires only NumPy):
  - Native C++20 static-arena Graph IR session (`NativeSession`).
  - Exact static-arena memory planner (`plan_static_arena`).

Optional PyTorch integration (`pip install kiri-runtime[torch]`):
  - Quantized and structured inference layers (`SeedVQLinear`, `QuantizedLinear`,
    `LRQLinear`, `SharedBasisLinear`, `AffineBypassFFN`, `LICMCachedLinear`,
    `ResidualBypassBlock`, `SubBlockBypass`, `FactorizedLinear`, `RoPE`).
  - Checkpoint loader, inspector, and cartridge vault (`load`, `load_with_meta`,
    `inspect`, `BaseWeightVault`, `CartridgeRuntime`).
  - Graph IR exporter (`export_kiri_graph`) and fused CPU/CUDA/Metal kernel
    dispatch (`set_fused_kernels`, `kernel_status`).
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

__version__ = "0.3.0"

from kiri_runtime.ir.arena import plan_static_arena
from kiri_runtime.ir.bundle import BundleSession
from kiri_runtime.ir.native import NativeSession

_TORCH_INSTALL_MSG = "Install PyTorch support via: pip install kiri-runtime[torch]"

_LAZY_TORCH_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Checkpoint I/O & Vault
    "inspect": ("kiri_runtime.io.checkpoint", "inspect"),
    "inspect_checkpoint": ("kiri_runtime.io.checkpoint", "inspect_checkpoint"),
    "load": ("kiri_runtime.io.checkpoint", "load"),
    "load_carved": ("kiri_runtime.io.checkpoint", "load_carved"),
    "load_with_meta": ("kiri_runtime.io.checkpoint", "load_with_meta"),
    "register_arch_backend": ("kiri_runtime.io.checkpoint", "register_arch_backend"),
    "register_buffer_rebuild_rule": ("kiri_runtime.io.checkpoint", "register_buffer_rebuild_rule"),
    "register_sidecar_hook": ("kiri_runtime.io.checkpoint", "register_sidecar_hook"),
    "BaseWeightVault": ("kiri_runtime.io.vault", "BaseWeightVault"),
    "CartridgeRuntime": ("kiri_runtime.io.vault", "CartridgeRuntime"),
    # Graph IR Exporter
    "export_kiri_graph": ("kiri_runtime.ir.exporter", "export_kiri_graph"),
    "export_kiri_bundle": ("kiri_runtime.ir.exporter", "export_kiri_bundle"),
    # Fused Kernels Dispatch
    "fused_kernels_enabled": ("kiri_runtime.kernels", "fused_kernels_enabled"),
    "kernel_status": ("kiri_runtime.kernels", "kernel_status"),
    "set_fused_kernels": ("kiri_runtime.kernels", "set_fused_kernels"),
    # Compiled Layers
    "AffineBypassFFN": ("kiri_runtime.layers.compiled", "AffineBypassFFN"),
    "LICMCachedLinear": ("kiri_runtime.layers.compiled", "LICMCachedLinear"),
    "SharedBasisLinear": ("kiri_runtime.layers.compiled", "SharedBasisLinear"),
    "SharedBasisTable": ("kiri_runtime.layers.compiled", "SharedBasisTable"),
    "clear_shared_basis_cache": ("kiri_runtime.layers.compiled", "clear_shared_basis_cache"),
    "reset_shared_basis_cache_stats": ("kiri_runtime.layers.compiled", "reset_shared_basis_cache_stats"),
    "set_shared_basis_cache": ("kiri_runtime.layers.compiled", "set_shared_basis_cache"),
    "shared_basis_cache_enabled": ("kiri_runtime.layers.compiled", "shared_basis_cache_enabled"),
    "shared_basis_cache_stats": ("kiri_runtime.layers.compiled", "shared_basis_cache_stats"),
    "shared_basis_scope": ("kiri_runtime.layers.compiled", "shared_basis_scope"),
    # Cross-Tower Residual Layers
    "CrossResidualLinear": ("kiri_runtime.layers.cross_residual", "CrossResidualLinear"),
    "CrossResidualEmbedding": ("kiri_runtime.layers.cross_residual", "CrossResidualEmbedding"),
    # LRQ, RoPE & Universal Op Layers
    "LRQConv1d": ("kiri_runtime.layers.lrq", "LRQConv1d"),
    "LRQLinear": ("kiri_runtime.layers.lrq", "LRQLinear"),
    "RoPE": ("kiri_runtime.layers.rope", "RoPE"),
    "RelShift": ("kiri_runtime.layers.ops", "RelShift"),
    "STFT": ("kiri_runtime.layers.ops", "STFT"),
    "ISTFT": ("kiri_runtime.layers.ops", "ISTFT"),
    "LengthRegulate": ("kiri_runtime.layers.ops", "LengthRegulate"),
    "KVCacheUpdate": ("kiri_runtime.layers.ops", "KVCacheUpdate"),
    # Quantized Layers
    "QuantConfig": ("kiri_runtime.layers.quant", "QuantConfig"),
    "QuantSpec": ("kiri_runtime.layers.quant", "QuantSpec"),
    "QuantizedConv1d": ("kiri_runtime.layers.quant", "QuantizedConv1d"),
    "QuantizedEmbedding": ("kiri_runtime.layers.quant", "QuantizedEmbedding"),
    "QuantizedLinear": ("kiri_runtime.layers.quant", "QuantizedLinear"),
    "pack_int4": ("kiri_runtime.layers.quant", "pack_int4"),
    "unpack_int4": ("kiri_runtime.layers.quant", "unpack_int4"),
    "weight_bytes": ("kiri_runtime.layers.quant", "weight_bytes"),
    # SeedVQ / E8 Layers
    "E8VQLinear": ("kiri_runtime.layers.seed_vq", "E8VQLinear"),
    "E8VQSpec": ("kiri_runtime.layers.seed_vq", "E8VQSpec"),
    "SEED_VQ_PRESETS": ("kiri_runtime.layers.seed_vq", "SEED_VQ_PRESETS"),
    "SeedVQConv1d": ("kiri_runtime.layers.seed_vq", "SeedVQConv1d"),
    "SeedVQLinear": ("kiri_runtime.layers.seed_vq", "SeedVQLinear"),
    "SeedVQSpec": ("kiri_runtime.layers.seed_vq", "SeedVQSpec"),
    "clear_shared_fwht_cache": ("kiri_runtime.layers.seed_vq", "clear_shared_fwht_cache"),
    "clear_vq_caches": ("kiri_runtime.layers.seed_vq", "clear_vq_caches"),
    "decode_e8_codes": ("kiri_runtime.layers.seed_vq", "decode_e8_codes"),
    "fwht_cache_stats": ("kiri_runtime.layers.seed_vq", "fwht_cache_stats"),
    "fwht_transform": ("kiri_runtime.layers.seed_vq", "fwht_transform"),
    "materialize_vq_caches": ("kiri_runtime.layers.seed_vq", "materialize_vq_caches"),
    "merge_e8_2p0_nested": ("kiri_runtime.layers.seed_vq", "merge_e8_2p0_nested"),
    "pack_block_codes": ("kiri_runtime.layers.seed_vq", "pack_block_codes"),
    "reset_fwht_cache_stats": ("kiri_runtime.layers.seed_vq", "reset_fwht_cache_stats"),
    "seed_vq_bytes": ("kiri_runtime.layers.seed_vq", "seed_vq_bytes"),
    "set_shared_fwht": ("kiri_runtime.layers.seed_vq", "set_shared_fwht"),
    "set_vq_runtime_mode": ("kiri_runtime.layers.seed_vq", "set_vq_runtime_mode"),
    "shared_fwht_enabled": ("kiri_runtime.layers.seed_vq", "shared_fwht_enabled"),
    "shared_fwht_scope": ("kiri_runtime.layers.seed_vq", "shared_fwht_scope"),
    "split_e8_2p0_nested": ("kiri_runtime.layers.seed_vq", "split_e8_2p0_nested"),
    "unpack_block_codes": ("kiri_runtime.layers.seed_vq", "unpack_block_codes"),
    # Structural Layers
    "BlockContract": ("kiri_runtime.layers.structural", "BlockContract"),
    "CompactEmbedding": ("kiri_runtime.layers.structural", "CompactEmbedding"),
    "CompactLMHead": ("kiri_runtime.layers.structural", "CompactLMHead"),
    "ConstantBranchModule": ("kiri_runtime.layers.structural", "ConstantBranchModule"),
    "DeadBranchStub": ("kiri_runtime.layers.structural", "DeadBranchStub"),
    "FactorizedConv1d": ("kiri_runtime.layers.structural", "FactorizedConv1d"),
    "FactorizedConv2d": ("kiri_runtime.layers.structural", "FactorizedConv2d"),
    "FactorizedLinear": ("kiri_runtime.layers.structural", "FactorizedLinear"),
    "ResidualBypassBlock": ("kiri_runtime.layers.structural", "ResidualBypassBlock"),
    "SubBlockBypass": ("kiri_runtime.layers.structural", "SubBlockBypass"),
    "VocabRemapWrapper": ("kiri_runtime.layers.structural", "VocabRemapWrapper"),
}

__all__ = [
    "__version__",
    "plan_static_arena",
    "NativeSession",
    "BundleSession",
    *_LAZY_TORCH_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_TORCH_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            f"`kiri_runtime.{name}` requires PyTorch. {_TORCH_INSTALL_MSG}"
        ) from exc
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
