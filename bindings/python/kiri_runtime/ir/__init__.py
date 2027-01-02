"""KIRI Graph IR exporter, Static Arena Planner, and unified `Session`."""

from __future__ import annotations

from typing import Any

from kiri_runtime.ir.arena import DTYPE_NBYTES, align_up, plan_static_arena, tensor_nbytes
from kiri_runtime.ir.session import Session

__all__ = [
    "DTYPE_NBYTES",
    "align_up",
    "tensor_nbytes",
    "plan_static_arena",
    "export_kiri_bundle",
    "Session",
]


def __getattr__(name: str) -> Any:
    if name == "export_kiri_bundle":
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Install PyTorch support via: pip install kiri-runtime[torch]"
            ) from exc
        from kiri_runtime.ir import exporter

        val = getattr(exporter, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
