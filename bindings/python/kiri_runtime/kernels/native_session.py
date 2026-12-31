"""Re-export of ctypes `NativeSession` wrapper around `libkiri_runtime.{dylib,so,dll}`."""

from kiri_runtime.ir.native import NativeSession

__all__ = ["NativeSession"]
