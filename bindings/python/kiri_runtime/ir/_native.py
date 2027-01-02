"""Internal ctypes `_NativeSession` wrapper around `libkiri_runtime` C ABI (`include/kiri_runtime.h`)."""

from __future__ import annotations

import ctypes
import threading
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from kiri_runtime.kernels._build import find_native_runtime_lib

KIRI_MAX_RANK = 8
KIRI_OK = 0

_BACKEND_NAME_TO_ID = {"auto": 0, "cpu": 1, "cuda": 2, "metal": 3, "webgpu": 4}
_BACKEND_ID_TO_NAME = {v: k for k, v in _BACKEND_NAME_TO_ID.items()}
_DTYPE_IDS = {"f32": 0, "f16": 1, "bf16": 2, "i8": 3, "u8": 4, "i32": 5, "i64": 6, "u16": 9}
_KV_DTYPES = {**_DTYPE_IDS, "int8": 3, "int4": 7, "i4": 7, "paged": 8}
_ID_TO_DTYPE = {v: k for k, v in _DTYPE_IDS.items()}
_ABI_TYPES = {
    "f32": ctypes.c_float, "f16": ctypes.c_uint16, "bf16": ctypes.c_uint16,
    "i64": ctypes.c_int64, "i32": ctypes.c_int32, "i8": ctypes.c_int8, "u8": ctypes.c_uint8,
    "u16": ctypes.c_uint16,
}


class _KiriSessionOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("backend", ctypes.c_int),
        ("device_id", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("enable_fusion", ctypes.c_int32),
        ("enable_repack", ctypes.c_int32),
        ("enable_graph_capture", ctypes.c_int32),
        ("kv_cache_dtype", ctypes.c_int32),
        ("enable_l2_pin", ctypes.c_int32),
    ]


class _KiriTensorInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("dtype", ctypes.c_int),
        ("ndim", ctypes.c_int32),
        ("max_shape", ctypes.c_int64 * KIRI_MAX_RANK),
    ]


class _KiriKvCacheStats(ctypes.Structure):
    _fields_ = [
        ("capacity_bytes", ctypes.c_uint64),
        ("live_bytes", ctypes.c_uint64),
        ("table_bytes", ctypes.c_uint64),
        ("page_tokens", ctypes.c_uint32),
        ("capacity_pages", ctypes.c_uint32),
        ("live_pages", ctypes.c_uint32),
        ("kv_cache_dtype", ctypes.c_int32),
        ("position", ctypes.c_int64),
    ]


class _KiriSessionStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("backend", ctypes.c_int),
        ("arena_bytes", ctypes.c_size_t),
        ("naive_bytes", ctypes.c_size_t),
        ("weight_mmap_bytes", ctypes.c_size_t),
        ("scratch_bytes", ctypes.c_size_t),
        ("repacked_bytes", ctypes.c_size_t),
        ("num_tensors", ctypes.c_uint32),
        ("num_slots", ctypes.c_uint32),
        ("ops_before", ctypes.c_uint32),
        ("ops_after", ctypes.c_uint32),
        ("zero_copy_reshapes", ctypes.c_uint32),
        ("fused_residual_rms", ctypes.c_uint32),
        ("fused_swiglu", ctypes.c_uint32),
        ("fused_horiz_linears", ctypes.c_uint32),
        ("gpu_ops_dispatched", ctypes.c_uint32),
        ("cpu_fallback_ops", ctypes.c_uint32),
        ("run_alloc_count", ctypes.c_uint64),
    ]


class _KiriSpeculativeConfig(ctypes.Structure):
    _fields_ = [
        ("max_new_tokens", ctypes.c_int32),
        ("draft_tokens", ctypes.c_int32),
        ("ngram_max", ctypes.c_int32),
        ("reset_state", ctypes.c_int32),
        ("stop_ids", ctypes.POINTER(ctypes.c_int64)),
        ("num_stop_ids", ctypes.c_int32),
        ("token_input", ctypes.c_char_p),
        ("pos_input", ctypes.c_char_p),
        ("logits_output", ctypes.c_char_p),
        ("shortlist_ids", ctypes.POINTER(ctypes.c_int32)),
        ("shortlist_size", ctypes.c_int32),
    ]


class _KiriSpeculativeStats(ctypes.Structure):
    _fields_ = [
        ("generated_tokens", ctypes.c_int32),
        ("verify_calls", ctypes.c_int32),
        ("draft_calls", ctypes.c_int32),
        ("ngram_hits", ctypes.c_int32),
        ("total_proposed", ctypes.c_int32),
        ("total_accepted", ctypes.c_int32),
    ]


class _KiriGenerateConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("token_input", ctypes.c_char_p),
        ("pos_input", ctypes.c_char_p),
        ("logits_output", ctypes.c_char_p),
        ("stop_ids", ctypes.POINTER(ctypes.c_int64)),
        ("num_stop_ids", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
    ]


_BOUND_LIBS: Dict[str, ctypes.CDLL] = {}


def _load_native_lib(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    resolved = Path(lib_path).resolve() if lib_path is not None else find_native_runtime_lib()
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(
            "Could not locate libkiri_runtime shared library. Build with CMake (`build/libkiri_runtime.dylib`/`.so`) "
            "or set the `KIRI_RUNTIME_LIB` environment variable."
        )
    key = str(resolved)
    if key in _BOUND_LIBS:
        return _BOUND_LIBS[key]

    lib = ctypes.CDLL(key)

    lib.kiri_runtime_abi_version.argtypes = []
    lib.kiri_runtime_abi_version.restype = ctypes.c_int

    lib.kiri_available_backends.argtypes = []
    lib.kiri_available_backends.restype = ctypes.c_uint32

    lib.kiri_backend_device_name.argtypes = [ctypes.c_int]
    lib.kiri_backend_device_name.restype = ctypes.c_char_p

    lib.kiri_session_options_default.argtypes = [ctypes.POINTER(_KiriSessionOptions)]
    lib.kiri_session_options_default.restype = None

    lib.kiri_generate_config_default.argtypes = [ctypes.POINTER(_KiriGenerateConfig)]
    lib.kiri_generate_config_default.restype = None

    lib.kiri_session_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_KiriSessionOptions)]
    lib.kiri_session_load.restype = ctypes.c_void_p

    lib.kiri_session_load_memory.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.POINTER(_KiriSessionOptions),
    ]
    lib.kiri_session_load_memory.restype = ctypes.c_void_p

    lib.kiri_session_free.argtypes = [ctypes.c_void_p]
    lib.kiri_session_free.restype = None

    lib.kiri_session_backend.argtypes = [ctypes.c_void_p]
    lib.kiri_session_backend.restype = ctypes.c_int

    lib.kiri_session_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_KiriSessionStats)]
    lib.kiri_session_stats.restype = ctypes.c_int
    if hasattr(lib, "kiri_session_kv_cache_stats"):
        lib.kiri_session_kv_cache_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_KiriKvCacheStats)]
        lib.kiri_session_kv_cache_stats.restype = ctypes.c_int

    lib.kiri_session_num_inputs.argtypes = [ctypes.c_void_p]
    lib.kiri_session_num_inputs.restype = ctypes.c_int

    lib.kiri_session_num_outputs.argtypes = [ctypes.c_void_p]
    lib.kiri_session_num_outputs.restype = ctypes.c_int

    lib.kiri_session_input_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_KiriTensorInfo)]
    lib.kiri_session_input_info.restype = ctypes.c_int

    lib.kiri_session_output_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_KiriTensorInfo)]
    lib.kiri_session_output_info.restype = ctypes.c_int

    lib.kiri_session_set_input.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
    ]
    lib.kiri_session_set_input.restype = ctypes.c_int

    lib.kiri_session_get_output.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
    ]
    lib.kiri_session_get_output.restype = ctypes.c_int

    lib.kiri_session_copy_output.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
    ]
    lib.kiri_session_copy_output.restype = ctypes.c_int

    lib.kiri_session_run.argtypes = [ctypes.c_void_p]
    lib.kiri_session_run.restype = ctypes.c_int

    lib.kiri_session_reset_state.argtypes = [ctypes.c_void_p]
    lib.kiri_session_reset_state.restype = ctypes.c_int

    if hasattr(lib, "kiri_session_kv_truncate"):
        lib.kiri_session_kv_truncate.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.kiri_session_kv_truncate.restype = ctypes.c_int

    if hasattr(lib, "kiri_speculative_config_default"):
        lib.kiri_speculative_config_default.argtypes = [ctypes.POINTER(_KiriSpeculativeConfig)]
        lib.kiri_speculative_config_default.restype = None

    if hasattr(lib, "kiri_session_generate_speculative"):
        lib.kiri_session_generate_speculative.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
            ctypes.POINTER(_KiriSpeculativeConfig),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(_KiriSpeculativeStats),
        ]
        lib.kiri_session_generate_speculative.restype = ctypes.c_int

    lib.kiri_session_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
        ctypes.POINTER(_KiriGenerateConfig),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
    ]
    lib.kiri_session_generate.restype = ctypes.c_int

    lib.kiri_session_last_error.argtypes = [ctypes.c_void_p]
    lib.kiri_session_last_error.restype = ctypes.c_char_p

    _BOUND_LIBS[key] = lib
    return lib


def _build_session_options(
    lib: ctypes.CDLL,
    *,
    device: str = "auto",
    device_id: int = 0,
    enable_fusion: bool = True,
    enable_repack: bool = True,
    enable_graph_capture: bool = True,
    enable_l2_pin: bool = True,
    kv_cache_dtype: Optional[Union[str, int]] = None,
    num_threads: int = 0,
) -> _KiriSessionOptions:
    opts = _KiriSessionOptions()
    lib.kiri_session_options_default(ctypes.byref(opts))
    dev_key = str(device or "auto").lower()
    if dev_key not in _BACKEND_NAME_TO_ID:
        raise ValueError(f"Unsupported device={device!r}; expected one of {tuple(_BACKEND_NAME_TO_ID)}")
    opts.backend = _BACKEND_NAME_TO_ID[dev_key]
    opts.device_id = int(device_id)
    opts.num_threads = int(num_threads)
    opts.enable_fusion = 1 if enable_fusion else 0
    opts.enable_repack = 1 if enable_repack else 0
    opts.enable_graph_capture = 1 if enable_graph_capture else 0
    opts.enable_l2_pin = 1 if enable_l2_pin else 0
    if kv_cache_dtype is None:
        opts.kv_cache_dtype = -1
    elif isinstance(kv_cache_dtype, str):
        dt_key = kv_cache_dtype.lower()
        if dt_key not in _KV_DTYPES:
            raise ValueError(f"Unsupported kv_cache_dtype={kv_cache_dtype!r}; expected one of {tuple(_KV_DTYPES)}")
        opts.kv_cache_dtype = _KV_DTYPES[dt_key]
    else:
        opts.kv_cache_dtype = int(kv_cache_dtype)
    if opts.kv_cache_dtype in (3, 7, 8) and not hasattr(lib, "kiri_session_kv_cache_stats"):
        raise RuntimeError("Paged KV requires an updated KIRI runtime library")
    return opts


def _exclusive(fn):
    @wraps(fn)
    def guarded(self, *args, **kwargs):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError(f"{type(self).__name__} is busy. Use a separate session for concurrent inference")
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._lock.release()
    return guarded


def _load_error(lib: ctypes.CDLL) -> str:
    return (lib.kiri_session_last_error(None) or b"unknown load error").decode("utf-8", errors="replace")


class _NativeSession:
    """Internal single-function C++20 Static-Arena Graph IR handle via `libkiri_runtime` v2."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: int,
        *,
        pinned_buffers: Optional[List[Any]] = None,
    ) -> None:
        self._handle: Optional[int] = None
        self._lib = lib
        self._lock = threading.Lock()
        self._can_reuse_inputs = False
        self._pinned = pinned_buffers or []

        in_names: List[str] = []
        in_dtypes: Dict[str, str] = {}
        info = _KiriTensorInfo()
        for i in range(int(lib.kiri_session_num_inputs(handle))):
            if int(lib.kiri_session_input_info(handle, i, ctypes.byref(info))) != KIRI_OK:
                raise RuntimeError(f"kiri_session_input_info({i}) failed")
            nm = info.name.decode("utf-8")
            in_names.append(nm)
            in_dtypes[nm] = _ID_TO_DTYPE[int(info.dtype)]

        out_names: List[str] = []
        out_dtypes: Dict[str, str] = {}
        for i in range(int(lib.kiri_session_num_outputs(handle))):
            if int(lib.kiri_session_output_info(handle, i, ctypes.byref(info))) != KIRI_OK:
                raise RuntimeError(f"kiri_session_output_info({i}) failed")
            nm = info.name.decode("utf-8")
            out_names.append(nm)
            out_dtypes[nm] = _ID_TO_DTYPE[int(info.dtype)]

        self._input_names = tuple(in_names)
        self._output_names = tuple(out_names)
        self._input_dtypes = in_dtypes
        self._output_dtypes = out_dtypes
        self._handle = int(handle)

    @classmethod
    def _adopt(cls, lib, handle, **kwargs) -> "_NativeSession":
        try:
            return cls(lib, handle, **kwargs)
        except BaseException:
            lib.kiri_session_free(handle)
            raise

    @classmethod
    def is_available(cls, lib_path: Optional[Union[str, Path]] = None) -> bool:
        try:
            _load_native_lib(lib_path)
            return True
        except Exception:
            return False

    @classmethod
    def available_backends(cls, lib_path: Optional[Union[str, Path]] = None) -> List[str]:
        lib = _load_native_lib(lib_path)
        mask = int(lib.kiri_available_backends())
        return [name for bid, name in sorted(_BACKEND_ID_TO_NAME.items()) if bid != 0 and (mask & (1 << bid))]

    @classmethod
    def device_name_for(cls, device: str, lib_path: Optional[Union[str, Path]] = None) -> str:
        dev_key = str(device or "auto").lower()
        if dev_key not in _BACKEND_NAME_TO_ID:
            raise ValueError(f"Unsupported device={device!r}; expected one of {tuple(_BACKEND_NAME_TO_ID)}")
        lib = _load_native_lib(lib_path)
        raw = lib.kiri_backend_device_name(_BACKEND_NAME_TO_ID[dev_key])
        return raw.decode("utf-8", errors="replace") if raw else "unknown"

    @classmethod
    def load(
        cls,
        graph_json: str | Path,
        weights_st: Optional[str | Path] = None,
        *,
        device: str = "auto",
        device_id: int = 0,
        enable_fusion: bool = True,
        enable_repack: bool = True,
        enable_graph_capture: bool = True,
        enable_l2_pin: bool = True,
        kv_cache_dtype: Optional[Union[str, int]] = None,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "_NativeSession":
        """Load a KIRI Graph IR model from disk (`kiri_graph.json` + zero-copy mmap `model.safetensors`)."""
        gp = Path(graph_json)
        if gp.is_dir():
            wp = Path(weights_st) if weights_st is not None else (gp / "model.safetensors")
            gp = gp / "kiri_graph.json"
        else:
            wp = Path(weights_st) if weights_st is not None else (gp.parent / "model.safetensors")
        if not gp.is_file():
            raise FileNotFoundError(f"Missing kiri_graph.json: {gp}")
        if not wp.is_file():
            raise FileNotFoundError(f"Missing model.safetensors: {wp}")

        lib = _load_native_lib(lib_path)
        opts = _build_session_options(
            lib,
            device=device,
            device_id=device_id,
            enable_fusion=enable_fusion,
            enable_repack=enable_repack,
            enable_graph_capture=enable_graph_capture,
            enable_l2_pin=enable_l2_pin,
            kv_cache_dtype=kv_cache_dtype,
            num_threads=num_threads,
        )
        handle = lib.kiri_session_load(str(gp).encode("utf-8"), str(wp).encode("utf-8"), ctypes.byref(opts))
        if not handle:
            raise RuntimeError(f"kiri_session_load failed for graph={gp}, weights={wp}: {_load_error(lib)}")
        return cls._adopt(lib, handle)

    @classmethod
    def from_memory(
        cls,
        graph_json_bytes: Union[bytes, bytearray, memoryview, str],
        weights_buf: Union[bytes, bytearray, memoryview, np.ndarray, Any],
        *,
        copy_weights: bool = False,
        device: str = "auto",
        device_id: int = 0,
        enable_fusion: bool = True,
        enable_repack: bool = True,
        enable_graph_capture: bool = True,
        enable_l2_pin: bool = True,
        kv_cache_dtype: Optional[Union[str, int]] = None,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "_NativeSession":
        """Load a KIRI Graph IR session zero-copy from in-memory buffers (including `mmap.mmap`)."""
        lib = _load_native_lib(lib_path)
        gb = graph_json_bytes.encode("utf-8") if isinstance(graph_json_bytes, str) else bytes(graph_json_bytes)
        g_arr = np.frombuffer(gb, dtype=np.uint8)
        if isinstance(weights_buf, np.ndarray):
            w_arr = np.ascontiguousarray(weights_buf).view(np.uint8).reshape(-1)
        else:
            w_arr = np.frombuffer(weights_buf, dtype=np.uint8)
        opts = _build_session_options(
            lib,
            device=device,
            device_id=device_id,
            enable_fusion=enable_fusion,
            enable_repack=enable_repack,
            enable_graph_capture=enable_graph_capture,
            enable_l2_pin=enable_l2_pin,
            kv_cache_dtype=kv_cache_dtype,
            num_threads=num_threads,
        )
        handle = lib.kiri_session_load_memory(
            ctypes.c_void_p(int(g_arr.ctypes.data)) if g_arr.nbytes > 0 else None,
            int(g_arr.nbytes),
            ctypes.c_void_p(int(w_arr.ctypes.data)) if w_arr.nbytes > 0 else None,
            int(w_arr.nbytes),
            1 if copy_weights else 0,
            ctypes.byref(opts),
        )
        if not handle:
            del w_arr
            del g_arr
            raise RuntimeError(f"kiri_session_load_memory failed: {_load_error(lib)}")
        pinned: List[Any] = [] if copy_weights else [w_arr, weights_buf]
        return cls._adopt(lib, handle, pinned_buffers=pinned)

    @classmethod
    def load_memory(
        cls,
        graph_json_bytes: Union[bytes, bytearray, memoryview, str],
        weights_bytes: Union[bytes, bytearray, memoryview, np.ndarray, Any],
        *,
        copy_weights: bool = True,
        device: str = "auto",
        device_id: int = 0,
        enable_fusion: bool = True,
        enable_repack: bool = True,
        enable_graph_capture: bool = True,
        enable_l2_pin: bool = True,
        kv_cache_dtype: Optional[Union[str, int]] = None,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "_NativeSession":
        return cls.from_memory(
            graph_json_bytes,
            weights_bytes,
            copy_weights=copy_weights,
            device=device,
            device_id=device_id,
            enable_fusion=enable_fusion,
            enable_repack=enable_repack,
            enable_graph_capture=enable_graph_capture,
            enable_l2_pin=enable_l2_pin,
            kv_cache_dtype=kv_cache_dtype,
            num_threads=num_threads,
            lib_path=lib_path,
        )

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("Session is closed")
        return self._handle

    def _last_error(self) -> str:
        if not self._handle:
            return "session closed"
        msg = self._lib.kiri_session_last_error(self._handle)
        return msg.decode("utf-8", errors="replace") if msg else ""

    @property
    def abi_version(self) -> int:
        return int(self._lib.kiri_runtime_abi_version())

    @property
    def input_names(self) -> List[str]:
        self._require_handle()
        return list(self._input_names)

    @property
    def output_names(self) -> List[str]:
        self._require_handle()
        return list(self._output_names)

    @property
    def input_dtypes(self) -> Dict[str, str]:
        return dict(self._input_dtypes)

    @property
    def output_dtypes(self) -> Dict[str, str]:
        return dict(self._output_dtypes)

    @property
    def backend(self) -> str:
        h = self._require_handle()
        return _BACKEND_ID_TO_NAME.get(int(self._lib.kiri_session_backend(h)), "cpu")

    @property
    def device_name(self) -> str:
        h = self._require_handle()
        bid = int(self._lib.kiri_session_backend(h))
        raw = self._lib.kiri_backend_device_name(bid)
        return raw.decode("utf-8", errors="replace") if raw else "unknown"

    def kv_cache_stats(self) -> Dict[str, int]:
        """Return committed KV payload and page counts separately from the activation arena."""
        st = _KiriKvCacheStats()
        if not hasattr(self._lib, "kiri_session_kv_cache_stats"):
            raise RuntimeError("KV statistics require a newer native runtime")
        rc = self._lib.kiri_session_kv_cache_stats(self._require_handle(), ctypes.byref(st))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_kv_cache_stats failed (rc={rc}): {self._last_error()}")
        return {name: int(getattr(st, name)) for name, _ in st._fields_}

    def stats(self) -> Dict[str, Any]:
        h = self._require_handle()
        st = _KiriSessionStats()
        rc = int(self._lib.kiri_session_stats(h, ctypes.byref(st)))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_stats failed (rc={rc}): {self._last_error()}")
        return {
            "backend": _BACKEND_ID_TO_NAME.get(int(st.backend), "cpu"),
            "arena_bytes": int(st.arena_bytes),
            "naive_bytes": int(st.naive_bytes),
            "weight_mmap_bytes": int(st.weight_mmap_bytes),
            "scratch_bytes": int(st.scratch_bytes),
            "repacked_bytes": int(st.repacked_bytes),
            "num_tensors": int(st.num_tensors),
            "num_slots": int(st.num_slots),
            "ops_before": int(st.ops_before),
            "ops_after": int(st.ops_after),
            "num_ops": int(st.ops_after),
            "zero_copy_reshapes": int(st.zero_copy_reshapes),
            "fused_residual_rms": int(st.fused_residual_rms),
            "fused_swiglu": int(st.fused_swiglu),
            "fused_horiz_linears": int(st.fused_horiz_linears),
            "gpu_ops_dispatched": int(st.gpu_ops_dispatched),
            "cpu_fallback_ops": int(st.cpu_fallback_ops),
            "run_alloc_count": int(st.run_alloc_count),
        }

    def fusion_stats(self) -> Dict[str, int]:
        st = self.stats()
        return {
            "ops_before": st["ops_before"],
            "ops_after": st["ops_after"],
            "zero_copy_reshapes": st["zero_copy_reshapes"],
            "fused_residual_rms": st["fused_residual_rms"],
            "fused_swiglu": st["fused_swiglu"],
            "fused_horiz_linears": st["fused_horiz_linears"],
            "repacked_bytes": st["repacked_bytes"],
        }

    @_exclusive
    def arena_stats(self) -> Dict[str, int]:
        st = self.stats()
        return {
            "arena_bytes": st["arena_bytes"],
            "naive_bytes": st["naive_bytes"],
            "weight_mmap_bytes": st["weight_mmap_bytes"],
            "scratch_bytes": st["scratch_bytes"],
            "num_ops": st["ops_after"],
            "num_tensors": st["num_tensors"],
            "num_slots": st["num_slots"],
            "run_alloc_count": st["run_alloc_count"],
            "gpu_ops_dispatched": st["gpu_ops_dispatched"],
            "cpu_fallback_ops": st["cpu_fallback_ops"],
        }

    @_exclusive
    def generate(
        self,
        prompt_ids: List[int],
        *,
        token_input: str = "input_ids",
        pos_input: Optional[str] = "pos_offset",
        logits_output: str = "logits",
        stop_ids: Optional[List[int]] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
    ) -> List[int]:
        h = self._require_handle()
        cfg = _KiriGenerateConfig()
        self._lib.kiri_generate_config_default(ctypes.byref(cfg))
        cfg.token_input = token_input.encode("utf-8")
        cfg.pos_input = pos_input.encode("utf-8") if pos_input else None
        cfg.logits_output = logits_output.encode("utf-8")
        s_list = list(stop_ids or ())
        s_arr = np.ascontiguousarray(s_list, dtype=np.int64) if s_list else None
        cfg.stop_ids = s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if s_arr is not None else None
        cfg.num_stop_ids = int(len(s_list))
        cfg.max_new_tokens = int(max_new_tokens)
        cfg.temperature = float(temperature)
        cfg.top_p = float(top_p)
        cfg.top_k = int(top_k)
        cfg.seed = int(seed)

        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int64)
        out_arr = np.empty((max(1, int(max_new_tokens)),), dtype=np.int64)
        out_n = ctypes.c_int(0)
        rc = int(
            self._lib.kiri_session_generate(
                h,
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                int(p_arr.size),
                ctypes.byref(cfg),
                out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.byref(out_n),
            )
        )
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_generate failed (rc={rc}): {self._last_error()}")
        return [int(x) for x in out_arr[: int(out_n.value)]]

    def generate_greedy(
        self,
        prompt_ids: List[int],
        *,
        token_input: str = "input_ids",
        pos_input: Optional[str] = "pos_offset",
        logits_output: str = "logits",
        stop_ids: Optional[List[int]] = None,
        max_new_tokens: int = 64,
    ) -> List[int]:
        return self.generate(
            prompt_ids,
            token_input=token_input,
            pos_input=pos_input,
            logits_output=logits_output,
            stop_ids=stop_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )

    @_exclusive
    def reset_state(self) -> None:
        h = self._require_handle()
        self._can_reuse_inputs = False
        rc = int(self._lib.kiri_session_reset_state(h))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_reset_state failed (rc={rc}): {self._last_error()}")

    @_exclusive
    def kv_truncate(self, new_len: int) -> None:
        h = self._require_handle()
        self._can_reuse_inputs = False
        fn = getattr(self._lib, "kiri_session_kv_truncate", None)
        if fn is None:
            raise RuntimeError("kiri_session_kv_truncate requires a rebuilt libkiri_runtime")
        rc = int(fn(h, int(new_len)))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_kv_truncate failed (rc={rc}): {self._last_error()}")

    def generate_speculative(
        self,
        draft_session: Optional["_NativeSession"],
        prompt_ids: List[int],
        *,
        max_new_tokens: int = 64,
        draft_tokens: int = 4,
        ngram_max: int = 4,
        reset_state: bool = True,
        stop_ids: Optional[List[int]] = None,
        token_input: str = "input_ids",
        pos_input: Optional[str] = "pos_offset",
        logits_output: str = "logits",
        shortlist_ids: Optional[np.ndarray] = None,
    ) -> Tuple[List[int], Dict[str, Any]]:
        h_tgt = self._require_handle()
        h_drf = draft_session._require_handle() if draft_session is not None else None
        fn = getattr(self._lib, "kiri_session_generate_speculative", None)
        if fn is None:
            raise RuntimeError("kiri_session_generate_speculative requires a rebuilt libkiri_runtime")
        cfg = _KiriSpeculativeConfig()
        self._lib.kiri_speculative_config_default(ctypes.byref(cfg))
        cfg.max_new_tokens = int(max_new_tokens)
        cfg.draft_tokens = int(draft_tokens)
        cfg.ngram_max = int(ngram_max)
        cfg.reset_state = 1 if reset_state else 0
        s_list = list(stop_ids or ())
        s_arr = np.ascontiguousarray(s_list, dtype=np.int64) if s_list else None
        cfg.stop_ids = s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if s_arr is not None else None
        cfg.num_stop_ids = int(len(s_list))
        cfg.token_input = token_input.encode("utf-8")
        cfg.pos_input = pos_input.encode("utf-8") if pos_input else None
        cfg.logits_output = logits_output.encode("utf-8")
        sl_arr = np.ascontiguousarray(shortlist_ids, dtype=np.int32) if shortlist_ids is not None else None
        cfg.shortlist_ids = sl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if sl_arr is not None else None
        cfg.shortlist_size = int(sl_arr.size) if sl_arr is not None else 0

        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int64)
        out_arr = np.empty((max(1, int(max_new_tokens)),), dtype=np.int64)
        out_n = ctypes.c_int(0)
        stats = _KiriSpeculativeStats()
        rc = int(
            fn(
                h_tgt,
                h_drf,
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                int(p_arr.size),
                ctypes.byref(cfg),
                out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.byref(out_n),
                ctypes.byref(stats),
            )
        )
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_generate_speculative failed (rc={rc}): {self._last_error()}")
        tokens = [int(x) for x in out_arr[: int(out_n.value)]]
        proposed = int(stats.total_proposed)
        accepted = int(stats.total_accepted)
        verify_calls = int(stats.verify_calls)
        return tokens, {
            "generated_tokens": int(stats.generated_tokens),
            "verify_calls": verify_calls,
            "draft_calls": int(stats.draft_calls),
            "ngram_hits": int(stats.ngram_hits),
            "total_proposed": proposed,
            "total_accepted": accepted,
            "acceptance_rate": round(accepted / proposed, 4) if proposed > 0 else 0.0,
            "tokens_per_verify": round(int(stats.generated_tokens) / max(1, verify_calls), 3),
        }

    @_exclusive
    def run(
        self,
        inputs: Dict[str, Any],
        *,
        as_torch: bool = False,
        reuse_inputs: bool = False,
    ) -> Dict[str, Any]:
        h = self._require_handle()
        reusable = self._can_reuse_inputs and reuse_inputs
        self._can_reuse_inputs = False
        missing = set(self._input_names).difference(inputs)
        unknown = set(inputs).difference(self._input_names)
        if (missing and not reusable) or unknown:
            raise ValueError(f"Invalid session inputs. Missing {sorted(missing)}, unexpected {sorted(unknown)}")

        for name, val in inputs.items():
            dtype = self._input_dtypes[name]
            if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
                val = val.detach().cpu()
                if str(val.dtype) == "torch.bfloat16":
                    val = val.float()
                val = val.numpy()
            arr = np.asarray(val)
            shape_arr = (ctypes.c_int64 * max(1, arr.ndim))(*arr.shape)
            ctype = _ABI_TYPES[dtype]
            if dtype == "bf16":
                bits = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
                arr_c = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
                nan = (bits & 0x7FFFFFFF) > 0x7F800000
                if nan.any():
                    arr_c[nan] = (bits[nan] >> 16) | 0x40
            elif dtype == "f16":
                arr_c = np.ascontiguousarray(arr, dtype=np.float16).view(np.uint16)
            else:
                arr_c = np.ascontiguousarray(arr, dtype=ctype)
            rc = int(
                self._lib.kiri_session_set_input(
                    h, name.encode("utf-8"), ctypes.c_void_p(int(arr_c.ctypes.data)),
                    _DTYPE_IDS[dtype], shape_arr, arr.ndim,
                )
            )
            if rc != KIRI_OK:
                raise RuntimeError(f"Failed to set input '{name}' (rc={rc}): {self._last_error()}")

        rc = int(self._lib.kiri_session_run(h))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_run failed (rc={rc}): {self._last_error()}")

        outputs: Dict[str, Any] = {}
        out_shape = (ctypes.c_int64 * KIRI_MAX_RANK)()
        out_ndim = ctypes.c_int()
        for out_name in self._output_names:
            out_dt = self._output_dtypes.get(out_name, "f32")
            name_bytes = out_name.encode("utf-8")
            ctype = _ABI_TYPES[out_dt]
            code = _DTYPE_IDS[out_dt]
            rc = self._lib.kiri_session_copy_output(h, name_bytes, code, None, 0, out_shape, ctypes.byref(out_ndim))
            if rc == KIRI_OK:
                arr_copy = np.empty(tuple(out_shape[: out_ndim.value]), dtype=ctype)
                rc = self._lib.kiri_session_copy_output(
                    h, name_bytes, code, arr_copy.ctypes.data, arr_copy.nbytes, None, None
                )
            if rc != KIRI_OK:
                raise RuntimeError(f"Failed to get {out_dt} output '{out_name}' (rc={rc}): {self._last_error()}")
            if out_dt == "f16":
                arr_copy = arr_copy.view(np.float16)
            elif out_dt == "bf16":
                arr_copy = np.asarray(arr_copy.astype(np.uint32) << np.uint32(16)).view(np.float32)
            if as_torch:
                try:
                    import torch
                except ImportError as exc:
                    raise ImportError("Install PyTorch support via: pip install kiri-runtime[torch]") from exc
                result = torch.from_numpy(arr_copy)
                outputs[out_name] = result.bfloat16() if out_dt == "bf16" else result
            else:
                outputs[out_name] = arr_copy
        self._can_reuse_inputs = True
        return outputs

    @_exclusive
    def close(self) -> None:
        if self._handle:
            self._lib.kiri_session_free(self._handle)
            self._handle = None
            self._pinned.clear()

    def __enter__(self) -> "_NativeSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["_NativeSession"]
