"""Pure-runtime Hot-Swappable Multi-Cartridge Serving (`BaseWeightVault` & `CartridgeRuntime`).

Self-contained runtime kernel dispatch. Accepts any cartridge object exposing `.name`
and `.apply_to_model(...)` or checkpoint directories containing `kiri_structure.json`.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Sequence

import torch
import torch.nn as nn

from kiri_runtime.io.checkpoint import STRUCTURE_FILENAME, load


class BaseWeightVault:
    """Immutable single-copy base model snapshot stored on CPU RAM for instant instantiation."""

    def __init__(
        self,
        base_model: nn.Module,
        sites_factory: Optional[Callable[[nn.Module], Sequence[Any]]] = None,
        *,
        device: str | torch.device = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self._base_cpu = copy.deepcopy(base_model).to("cpu").eval()
        for p in self._base_cpu.parameters():
            p.requires_grad_(False)
        self._sites_factory = sites_factory
        self.device = torch.device(device)
        self.dtype = dtype

    @property
    def base_bytes(self) -> int:
        total = 0
        for p in self._base_cpu.parameters():
            total += p.numel() * p.element_size()
        for b in self._base_cpu.buffers():
            total += b.numel() * b.element_size()
        return total

    def instantiate(self) -> tuple[nn.Module, Sequence[Any]]:
        m = copy.deepcopy(self._base_cpu)
        if self.dtype is not None:
            m = m.to(dtype=self.dtype)
        sites = self._sites_factory(m) if self._sites_factory is not None else ()
        return m, sites


def _stats_key(value: Any):
    if isinstance(value, torch.Tensor):
        # The reference prevents object ID reuse. Unsupported mutations (e.g.
        # writes through a NumPy alias) can be signalled via invalidate().
        if value.is_inference():
            return object()
        return (torch.Tensor, id(value), value._version, value)
    if isinstance(value, dict):
        return (dict, frozenset((k, _stats_key(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_stats_key(v) for v in value))
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (type(value), value)
    # Opaque mutable statistics have no reliable version. Refit on use.
    return object()


class CartridgeRuntime:
    """Thread-safe LRU hot-swapping runtime for pre-carved checkpoints or cartridge objects."""

    def __init__(
        self,
        vault: Optional[BaseWeightVault] = None,
        *,
        cache_size: int = 4,
        apply_quantization: bool = False,
        device: str | torch.device | None = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.vault = vault
        self.cache_size = max(1, int(cache_size))
        self.apply_quantization = apply_quantization
        if vault is not None:
            device = vault.device if device is None else device
            dtype = vault.dtype if dtype is None else dtype
        self.device = torch.device("cpu" if device is None else device)
        self.dtype = dtype
        self._lock = threading.RLock()
        self._registry: Dict[str, Any] = {}
        self._revisions: Dict[str, int] = {}
        self._cache: "OrderedDict[tuple, nn.Module]" = OrderedDict()
        self._active_name: Optional[str] = None
        self._hits = 0
        self._misses = 0
        self._last_swap_ms = 0.0

    def _evict_name_locked(self, name: str) -> None:
        stale_keys = [k for k in self._cache if k[0] == name]
        for k in stale_keys:
            self._cache.pop(k, None)

    def _make_cache_key(
        self,
        name: str,
        mode: str,
        stats: Optional[Dict[str, Any]],
        *,
        damping_alpha: float = 1e-3,
    ) -> tuple:
        rev = self._revisions.get(name, 0)
        effective_mode = "exact" if (mode == "exact" or (mode == "auto" and stats is not None)) else "fast"
        stats_key = _stats_key(stats) if stats is not None else None
        return (
            name,
            rev,
            effective_mode,
            stats_key,
            float(damping_alpha),
            self.apply_quantization,
            str(self.device),
            str(self.dtype),
        )

    def _put_cache(self, key: tuple, model: nn.Module) -> None:
        if key in self._cache:
            self._cache[key] = model
            self._cache.move_to_end(key)
        else:
            while len(self._cache) >= self.cache_size:
                self._cache.popitem(last=False)
            self._cache[key] = model

    def register(self, cartridge: Any, *, name: Optional[str] = None) -> None:
        """Register a cartridge object, a checkpoint directory `Path`, or a `Callable[[], nn.Module]`."""
        cname = str(name or getattr(cartridge, "name", ""))
        if isinstance(cartridge, Path):
            self.register_checkpoint_dir(cname, cartridge)
            return
        if not cname:
            raise ValueError("Cartridge must provide a non-empty name")
        with self._lock:
            self._registry[cname] = cartridge
            self._revisions[cname] = self._revisions.get(cname, 0) + 1
            self._evict_name_locked(cname)

    def register_checkpoint_dir(
        self,
        name: str,
        ckpt_dir: str | Path,
        *,
        model_fn: Optional[Callable[[], nn.Module]] = None,
    ) -> None:
        p = Path(ckpt_dir)
        if not (p / STRUCTURE_FILENAME).exists():
            raise FileNotFoundError(f"Missing {STRUCTURE_FILENAME} in {p}")
        self.register((p, model_fn), name=name)

    def invalidate(self, name: str) -> None:
        """Discard cached variants after external changes to a cartridge or its statistics."""
        with self._lock:
            if name not in self._registry:
                raise KeyError(name)
            self._revisions[name] += 1
            self._evict_name_locked(name)

    def list_cartridges(self) -> list[str]:
        with self._lock:
            return sorted(self._registry.keys())

    def switch(
        self,
        name: str,
        *,
        stats: Optional[Dict[str, Any]] = None,
        mode: Literal["auto", "exact", "fast"] = "fast",
        damping_alpha: float = 1e-3,
    ) -> nn.Module:
        t0 = time.perf_counter()
        with self._lock:
            if name not in self._registry:
                raise KeyError(f"Cartridge '{name}' not registered. Available: {sorted(self._registry)}")
            cache_key = self._make_cache_key(name, mode, stats, damping_alpha=damping_alpha)
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                self._active_name = name
                self._hits += 1
                self._last_swap_ms = (time.perf_counter() - t0) * 1000.0
                return self._cache[cache_key]

            entry = self._registry[name]
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], Path):
                ckpt_path, model_fn = entry
                m = load(ckpt_path, device=self.device, dtype=self.dtype, model_fn=model_fn)
            elif callable(entry):
                m = entry().to(device=self.device, dtype=self.dtype).eval()
            elif hasattr(entry, "apply_to_model"):
                if self.vault is None:
                    raise RuntimeError("CartridgeRuntime requires a BaseWeightVault to apply cartridge recipes")
                m, sites = self.vault.instantiate()
                entry.apply_to_model(
                    m,
                    sites,
                    stats=stats,
                    mode=mode,
                    apply_quantization=self.apply_quantization,
                    damping_alpha=damping_alpha,
                    device=self.device,
                )
                m.to(device=self.device, dtype=self.dtype).eval()
            else:
                raise TypeError(f"Unsupported cartridge entry type for '{name}': {type(entry).__name__}")

            self._put_cache(cache_key, m)
            self._active_name = name
            self._misses += 1
            self._last_swap_ms = (time.perf_counter() - t0) * 1000.0
            return m

    def compose(
        self,
        op: Literal["union", "intersect", "subtract"],
        names: Sequence[str],
        *,
        cache_key: Optional[str] = None,
        stats: Optional[Dict[str, Any]] = None,
        mode: Literal["auto", "exact", "fast"] = "fast",
    ) -> nn.Module:
        if len(names) < 2:
            raise ValueError("compose() requires at least 2 cartridge names")
        if op not in ("union", "intersect", "subtract"):
            raise ValueError(f"Unknown compose op: {op}")
        with self._lock:
            carts = [self._registry[n] for n in names]
            acc = carts[0]
            for nxt in carts[1:]:
                op_fn = getattr(type(acc), op, None)
                if not callable(op_fn):
                    raise TypeError(f"Cartridge type {type(acc).__name__} does not support '{op}'")
                acc = op_fn(acc, nxt)
            key = cache_key or f"{op}({','.join(names)})"
            acc.name = key
            self._registry[key] = acc
            self._revisions[key] = self._revisions.get(key, 0) + 1
            self._evict_name_locked(key)
            return self.switch(key, stats=stats, mode=mode)

    def upgrade_exact(
        self,
        name: str,
        stats: Dict[str, Any],
        *,
        damping_alpha: float = 1e-3,
    ) -> nn.Module:
        """Atomically replace a cached fast-mode model with an exact-mode refit."""
        with self._lock:
            if name not in self._registry:
                raise KeyError(f"Cartridge '{name}' not registered.")
            if self.vault is None:
                raise RuntimeError("CartridgeRuntime requires a BaseWeightVault for upgrade_exact()")
            cart = self._registry[name]
            m, sites = self.vault.instantiate()
            cart.apply_to_model(
                m,
                sites,
                stats=stats,
                mode="exact",
                apply_quantization=self.apply_quantization,
                damping_alpha=damping_alpha,
                device=self.device,
            )
            m.to(device=self.device, dtype=self.dtype).eval()
            self._evict_name_locked(name)
            exact_key = self._make_cache_key(name, "exact", stats, damping_alpha=damping_alpha)
            self._put_cache(exact_key, m)
            self._active_name = name
            return m

    def stats(self) -> Dict[str, object]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "active": self._active_name,
                "registered": sorted(self._registry.keys()),
                "cached": [k[0] for k in self._cache.keys()],
                "cache_hits": self._hits,
                "cache_misses": self._misses,
                "hit_rate": round(self._hits / max(1, total), 4),
                "last_swap_ms": round(self._last_swap_ms, 3),
                "base_mb": round(self.vault.base_bytes / (1024 * 1024), 2) if self.vault is not None else 0.0,
            }


__all__ = ["BaseWeightVault", "CartridgeRuntime"]
