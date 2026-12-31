"""CUDA Graph capture and replay helpers for `kiri_runtime` quantized models."""

from __future__ import annotations

import contextlib
from typing import Any, Callable, Optional, Tuple

import torch
import torch.nn as nn

from kiri_runtime.kernels import cuda_backend


def _clone_tree(obj: Any, *, detach: bool = True) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone() if detach else obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x, detach=detach) for x in obj)
    if isinstance(obj, list):
        return [_clone_tree(x, detach=detach) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_tree(v, detach=detach) for k, v in obj.items()}
    return obj


def _copy_tree_(dst: Any, src: Any) -> None:
    # A source may be a view of a different static input, including swaps.
    # Stage only reads that overlap an earlier write or their own target.
    copies = []
    _plan_copies(dst, src, copies, set())
    for target, value in copies:
        target.copy_(value, non_blocking=True)


def _plan_copies(dst: Any, src: Any, copies: list, targets: set) -> None:
    if isinstance(dst, torch.Tensor):
        if not isinstance(src, torch.Tensor):
            raise TypeError(f"Expected Tensor matching static input, got {type(src).__name__}")
        if dst.shape != src.shape:
            raise ValueError(
                f"Input shape mismatch for CUDA Graph replay: expected {tuple(dst.shape)}, got {tuple(src.shape)}"
            )
        if dst.dtype != src.dtype:
            raise ValueError(
                f"Input dtype mismatch for CUDA Graph replay: expected {dst.dtype}, got {src.dtype}"
            )
        if (dst.device == src.device and dst.data_ptr() == src.data_ptr()
                and dst.stride() == src.stride() and dst.is_conj() == src.is_conj()
                and dst.is_neg() == src.is_neg()):
            return
        targets.add((dst.device, dst.untyped_storage().data_ptr()))
        if (src.device, src.untyped_storage().data_ptr()) in targets:
            src = src.clone()
        copies.append((dst, src))
        return
    if isinstance(dst, tuple):
        if not isinstance(src, tuple) or len(dst) != len(src):
            raise ValueError("Tuple structure mismatch for CUDA Graph replay")
        for d, s in zip(dst, src):
            _plan_copies(d, s, copies, targets)
        return
    if isinstance(dst, list):
        if not isinstance(src, list) or len(dst) != len(src):
            raise ValueError("List structure mismatch for CUDA Graph replay")
        for d, s in zip(dst, src):
            _plan_copies(d, s, copies, targets)
        return
    if isinstance(dst, dict):
        if not isinstance(src, dict) or dst.keys() != src.keys():
            raise ValueError("Dict structure mismatch for CUDA Graph replay")
        for k in dst:
            _plan_copies(dst[k], src[k], copies, targets)
        return
    if dst != src:
        raise ValueError(f"Static non-tensor input changed between capture ({dst!r}) and replay ({src!r})")


def _find_cuda_device(obj: Any) -> Optional[torch.device]:
    if isinstance(obj, torch.Tensor):
        return obj.device if obj.is_cuda else None
    if isinstance(obj, (tuple, list)):
        for x in obj:
            dev = _find_cuda_device(x)
            if dev is not None:
                return dev
    elif isinstance(obj, dict):
        for v in obj.values():
            dev = _find_cuda_device(v)
            if dev is not None:
                return dev
    return None


def _get_shared_fwht_scope() -> Callable[[], Any]:
    try:
        from kiri_runtime.layers.seed_vq import shared_fwht_scope

        if callable(shared_fwht_scope):
            return shared_fwht_scope
    except ImportError:
        pass
    return contextlib.nullcontext


def _warm_fwht_signs(n: int, seed: int, block_size: int, device: torch.device) -> None:
    try:
        from kiri_runtime.layers.seed_vq import _get_fwht_signs_i8

        _get_fwht_signs_i8(n, seed, device)
    except ImportError:
        pass


def prepare_for_cuda_graph(model: nn.Module, device: Optional[torch.device] = None) -> None:
    """Pre-allocate lazy caches and device tables before CUDA Graph capture.

    - Initializes E8 kernel tables (idempotent).
    - Pre-warms `_effective_scales()` caches on `SeedVQLinear` / `SeedVQConv1d`.
    - Pre-warms FWHT sign buffers for all modules with `spec.use_fwht == True`.
    - Pre-allocates chunked large-M scratch buffers on `device`.
    """
    if device is None:
        dev: Optional[torch.device] = None
        for t in list(model.parameters()) + list(model.buffers()):
            if t.is_cuda:
                dev = t.device
                break
        if dev is None:
            if not torch.cuda.is_available():
                return
            dev = torch.device("cuda", torch.cuda.current_device())
    else:
        dev = torch.device(device)

    if dev.type != "cuda" or not torch.cuda.is_available():
        return

    cuda_backend.init_e8_tables(dev)

    seen_signs: set[Tuple[int, int, int]] = set()
    for mod in model.modules():
        eff_fn = getattr(mod, "_effective_scales", None)
        if callable(eff_fn):
            try:
                eff_fn()
            except Exception:
                pass
        spec = getattr(mod, "spec", None)
        if spec is not None and bool(getattr(spec, "use_fwht", False)):
            n = int(getattr(mod, "in_features", getattr(mod, "in_channels", 0)))
            seed = int(getattr(spec, "fwht_seed", 0))
            bs = int(getattr(spec, "fwht_block_size", 0))
            if n > 0 and (n, seed, bs) not in seen_signs:
                seen_signs.add((n, seed, bs))
                _warm_fwht_signs(n, seed, bs, dev)

    for dt in (torch.float16, torch.bfloat16, torch.float32):
        try:
            cuda_backend._get_chunk_scratch(dev, dt, 64, 4096)
        except Exception:
            pass


class CUDAGraphRunner:
    """Reusable CUDA Graph handle with static input/output buffers."""

    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        static_inputs: Tuple[Any, ...],
        static_output: Any,
        *,
        clone_output: bool = False,
        device: Optional[torch.device] = None,
        scratch: Tuple[torch.Tensor, ...] = (),
    ) -> None:
        self._scratch = scratch
        self.graph = graph
        self.static_inputs = static_inputs
        self.static_output = static_output
        self.clone_output = bool(clone_output)
        self.device = device

    def replay(self) -> Any:
        """Replay the captured graph directly on its existing static input buffers."""
        self.graph.replay()
        return _clone_tree(self.static_output, detach=True) if self.clone_output else self.static_output

    def __call__(self, *args: Any) -> Any:
        if len(args) != len(self.static_inputs):
            raise ValueError(f"Expected {len(self.static_inputs)} input(s), got {len(args)}")
        _copy_tree_(self.static_inputs, args)
        self.graph.replay()
        return _clone_tree(self.static_output, detach=True) if self.clone_output else self.static_output


def capture_cuda_graph(
    fn: Callable[..., Any],
    sample_inputs: Any,
    warmup: int = 3,
    pool: Optional[Any] = None,
    clone_output: bool = False,
) -> CUDAGraphRunner:
    """Capture `fn(*sample_inputs)` into a reusable `CUDAGraphRunner`."""
    if not torch.cuda.is_available():
        raise RuntimeError("capture_cuda_graph requires CUDA")

    args_tuple: Tuple[Any, ...] = sample_inputs if isinstance(sample_inputs, tuple) else (sample_inputs,)
    dev = _find_cuda_device(args_tuple)
    if dev is None:
        dev = torch.device("cuda", torch.cuda.current_device())

    static_inputs: Tuple[Any, ...] = _clone_tree(args_tuple, detach=True)
    scope_fn = _get_shared_fwht_scope()

    cur_stream = torch.cuda.current_stream(dev)
    side_stream = torch.cuda.Stream(device=dev)
    side_stream.wait_stream(cur_stream)
    with torch.cuda.stream(side_stream), torch.no_grad(), scope_fn():
        for _ in range(max(1, int(warmup))):
            _ = fn(*static_inputs)
    cur_stream.wait_stream(side_stream)
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with cuda_backend._capture_scratch() as retained:
        with torch.cuda.graph(graph, pool=pool, stream=side_stream), torch.no_grad(), scope_fn():
            static_output = fn(*static_inputs)
    torch.cuda.synchronize(dev)

    return CUDAGraphRunner(
        graph=graph,
        scratch=tuple(retained),
        static_inputs=static_inputs,
        static_output=static_output,
        clone_output=clone_output,
        device=dev,
    )


__all__ = [
    "prepare_for_cuda_graph",
    "CUDAGraphRunner",
    "capture_cuda_graph",
]
