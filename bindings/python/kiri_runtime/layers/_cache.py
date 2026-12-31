"""Mutation-aware cache keys for inference-only tensor results."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch


def autocast_enabled(x: torch.Tensor) -> bool:
    if x.is_meta:
        return False
    # Torch 2.2 exposes separate CPU and CUDA queries.
    try:
        return torch.is_autocast_enabled(x.device.type)
    except TypeError:
        return torch.is_autocast_cpu_enabled() if x.device.type == "cpu" else torch.is_autocast_enabled()


def versions(tensors: Iterable[torch.Tensor]) -> Optional[Tuple]:
    # Inference tensors have no version counter. Neither -1 nor the address
    # alone distinguishes an in-place update, even inside a shared scope.
    key = []
    for t in tensors:
        if t.is_inference():
            return None
        key.append((id(t), t._version, t.device, t.dtype, tuple(t.shape), tuple(t.stride())))
    return tuple(key)
