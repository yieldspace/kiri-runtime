"""KIRI Graph IR exporter, Static Arena Planner, and NativeSession."""

from __future__ import annotations

from typing import Any

from kiri_runtime.ir.arena import DTYPE_NBYTES, align_up, plan_static_arena, tensor_nbytes
from kiri_runtime.ir.native import NativeSession

__all__ = [
    "DTYPE_NBYTES",
    "align_up",
    "tensor_nbytes",
    "plan_static_arena",
    "export_kiri_graph",
    "NativeSession",
]


def __getattr__(name: str) -> Any:
    if name == "export_kiri_graph":
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Install PyTorch support via: pip install kiri-runtime[torch]"
            ) from exc
        from kiri_runtime.ir.exporter import export_kiri_graph

        globals()[name] = export_kiri_graph
        return export_kiri_graph
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
