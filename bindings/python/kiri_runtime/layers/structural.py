"""Structural inference modules: bypass blocks, factorized layers, vocabulary remapping, and stubs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn

from .ops import _linear


# ---------------------------------------------------------------------------
# Module Path Helpers
# ---------------------------------------------------------------------------

def get_parent_and_attr(root: nn.Module, path: str) -> Tuple[nn.Module, str]:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        if p.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
            parent = parent[int(p)]
        else:
            parent = getattr(parent, p)
    return parent, parts[-1]


def set_module_by_path(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parent, attr = get_parent_and_attr(root, path)
    if attr.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(attr)] = new_module
    else:
        setattr(parent, attr, new_module)


def get_module_by_path(root: nn.Module, path: str) -> nn.Module:
    parent, attr = get_parent_and_attr(root, path)
    if attr.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        return parent[int(attr)]
    return getattr(parent, attr)


def module_physical_bytes(mod: nn.Module) -> int:
    """Return storage-deduplicated physical byte count for all parameters and buffers in `mod`."""
    seen: set[int] = set()
    total = 0
    for t in (*mod.parameters(recurse=True), *mod.buffers(recurse=True)):
        ptr = int(t.untyped_storage().data_ptr())
        if ptr not in seen:
            seen.add(ptr)
            total += int(t.numel()) * int(t.element_size())
    return total


_module_bytes = module_physical_bytes


# ---------------------------------------------------------------------------
# Depth & Sub-Block Bypass Modules
# ---------------------------------------------------------------------------

@dataclass
class BlockContract:
    """Exact call & return signature contract for a residual block."""

    primary_arg_idx: int = 0
    primary_kwarg_name: Optional[str] = None
    return_is_tuple: bool = False
    primary_out_idx: int = 0
    tuple_len: int = 1
    aux_out_kinds: Tuple[str, ...] = ()
    pkv_arg_idx: int = -1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_arg_idx": int(self.primary_arg_idx),
            "primary_kwarg_name": self.primary_kwarg_name,
            "return_is_tuple": bool(self.return_is_tuple),
            "primary_out_idx": int(self.primary_out_idx),
            "tuple_len": int(self.tuple_len),
            "aux_out_kinds": list(self.aux_out_kinds),
            "pkv_arg_idx": int(self.pkv_arg_idx),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BlockContract":
        return cls(
            primary_arg_idx=int(data.get("primary_arg_idx", 0)),
            primary_kwarg_name=data.get("primary_kwarg_name"),
            return_is_tuple=bool(data.get("return_is_tuple", False)),
            primary_out_idx=int(data.get("primary_out_idx", 0)),
            tuple_len=int(data.get("tuple_len", 1)),
            aux_out_kinds=tuple(str(x) for x in data.get("aux_out_kinds", ())),
            pkv_arg_idx=int(data.get("pkv_arg_idx", -1)),
        )


def _extract_primary(args: tuple, kwargs: dict, contract: BlockContract) -> torch.Tensor:
    if contract.primary_kwarg_name and contract.primary_kwarg_name in kwargs:
        val = kwargs[contract.primary_kwarg_name]
        if isinstance(val, torch.Tensor):
            return val
    if 0 <= contract.primary_arg_idx < len(args) and isinstance(args[contract.primary_arg_idx], torch.Tensor):
        return args[contract.primary_arg_idx]
    if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
        return kwargs["hidden_states"]
    for a in args:
        if isinstance(a, torch.Tensor):
            return a
    for v in kwargs.values():
        if isinstance(v, torch.Tensor):
            return v
    raise RuntimeError("ResidualBypassBlock could not locate primary input tensor in args/kwargs.")


def _pack_return(primary: torch.Tensor, contract: BlockContract, kwargs: dict, args: tuple = ()) -> Any:
    if not contract.return_is_tuple:
        return primary
    tlen = max(1, int(contract.tuple_len))
    out: List[Any] = [None] * tlen
    for i in range(tlen):
        if i == contract.primary_out_idx:
            out[i] = primary
            continue
        kind = contract.aux_out_kinds[i] if i < len(contract.aux_out_kinds) else "none"
        if kind == "past_key_value":
            pkv = kwargs.get("past_key_value")
            if pkv is None:
                pkv = kwargs.get("past_key_values")
            if pkv is None and 0 <= contract.pkv_arg_idx < len(args):
                pkv = args[contract.pkv_arg_idx]
            out[i] = pkv
        elif kind == "zero_like_primary":
            out[i] = torch.zeros_like(primary)
        else:
            out[i] = None
    return tuple(out)


class ResidualBypassBlock(nn.Module):
    """Drop-in replacement for a dropped residual block (`identity`, `affine`, or `lowrank`)."""

    def __init__(
        self,
        mode: Literal["identity", "affine", "lowrank"] = "identity",
        dim: int = 0,
        rank: int = 0,
        contract: Optional[BlockContract] = None,
        scale: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        weight_v: Optional[torch.Tensor] = None,
        weight_u: Optional[torch.Tensor] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        channel_axis: int = -1,
        explicit_channel_axis: Optional[bool] = None,
    ) -> None:
        super().__init__()
        if mode not in ("identity", "affine", "lowrank"):
            raise ValueError(f"Unsupported bypass mode: {mode!r}")
        self.mode = mode
        self.dim = int(dim)
        self.rank = int(rank) if mode == "lowrank" else 0
        self.contract = contract if contract is not None else BlockContract()
        self.channel_axis = int(channel_axis)
        self._explicit_channel_axis = (
            bool(explicit_channel_axis) if explicit_channel_axis is not None else (self.channel_axis >= 0)
        )

        dt = dtype if dtype is not None else torch.float32
        dev = device

        if mode in ("affine", "lowrank"):
            if self.dim <= 0:
                raise ValueError(f"dim must be > 0 for mode={mode!r}, got {self.dim}")
            s_init = (
                torch.ones(self.dim, dtype=dt, device=dev)
                if scale is None
                else scale.detach().to(device=dev, dtype=dt).reshape(self.dim)
            )
            b_init = (
                torch.zeros(self.dim, dtype=dt, device=dev)
                if bias is None
                else bias.detach().to(device=dev, dtype=dt).reshape(self.dim)
            )
            self.scale = nn.Parameter(s_init.clone())
            self.bias = nn.Parameter(b_init.clone())
        else:
            self.register_parameter("scale", None)
            self.register_parameter("bias", None)

        if mode == "lowrank":
            if self.rank <= 0:
                raise ValueError(f"rank must be > 0 for mode='lowrank', got {self.rank}")
            self.proj_v = nn.Linear(self.dim, self.rank, bias=False, dtype=dt, device=dev)
            self.proj_u = nn.Linear(self.rank, self.dim, bias=False, dtype=dt, device=dev)
            with torch.no_grad():
                if weight_v is not None:
                    self.proj_v.weight.copy_(weight_v.to(device=dev, dtype=dt))
                else:
                    self.proj_v.weight.zero_()
                if weight_u is not None:
                    self.proj_u.weight.copy_(weight_u.to(device=dev, dtype=dt))
                else:
                    self.proj_u.weight.zero_()
        else:
            self.proj_v = None
            self.proj_u = None

    @staticmethod
    def _apply_linear_like(mod: nn.Module, z: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        if isinstance(mod, nn.Linear):
            return _linear(z, mod.weight.to(dt), mod.bias.to(dt) if mod.bias is not None else None)
        return mod(z)

    def _apply_transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return x
        dt = x.dtype
        s = self.scale.to(device=x.device, dtype=dt)  # type: ignore[union-attr]
        b = self.bias.to(device=x.device, dtype=dt)  # type: ignore[union-attr]

        if self._explicit_channel_axis or self.channel_axis >= 0:
            ax = self.channel_axis % x.ndim if x.ndim > 0 else 0
            if x.ndim >= 1 and 0 <= ax < x.ndim and x.shape[ax] == self.dim:
                shape = [1] * x.ndim
                shape[ax] = self.dim
                y = x * s.view(shape) + b.view(shape)
                if self.mode == "lowrank" and self.proj_v is not None and self.proj_u is not None:
                    if ax == x.ndim - 1:
                        lr = self._apply_linear_like(self.proj_u, self._apply_linear_like(self.proj_v, x, dt), dt)
                        y = y + lr
                    else:
                        perm = [i for i in range(x.ndim) if i != ax] + [ax]
                        inv = [0] * x.ndim
                        for pos, orig_ax in enumerate(perm):
                            inv[orig_ax] = pos
                        xc = x.permute(*perm)
                        lr = self._apply_linear_like(self.proj_u, self._apply_linear_like(self.proj_v, xc, dt), dt)
                        y = y + lr.permute(*inv)
                return y

        if x.ndim == 4 and x.shape[1] == self.dim:
            y = x * s.view(1, self.dim, 1, 1) + b.view(1, self.dim, 1, 1)
            if self.mode == "lowrank" and self.proj_v is not None and self.proj_u is not None:
                xc = x.permute(0, 2, 3, 1)
                lr = self._apply_linear_like(self.proj_u, self._apply_linear_like(self.proj_v, xc, dt), dt)
                y = y + lr.permute(0, 3, 1, 2)
            return y

        if x.ndim == 3 and x.shape[1] == self.dim and x.shape[2] != self.dim:
            y = x * s.view(1, self.dim, 1) + b.view(1, self.dim, 1)
            if self.mode == "lowrank" and self.proj_v is not None and self.proj_u is not None:
                xc = x.transpose(1, 2)
                lr = self._apply_linear_like(self.proj_u, self._apply_linear_like(self.proj_v, xc, dt), dt)
                y = y + lr.transpose(1, 2)
            return y

        shape = [1] * x.ndim
        if x.ndim >= 1 and x.shape[-1] == self.dim:
            shape[-1] = self.dim
            y = x * s.view(shape) + b.view(shape)
            if self.mode == "lowrank" and self.proj_v is not None and self.proj_u is not None:
                lr = self._apply_linear_like(self.proj_u, self._apply_linear_like(self.proj_v, x, dt), dt)
                y = y + lr
            return y

        if x.ndim >= 2 and x.shape[1] == self.dim:
            shape[1] = self.dim
            y = x * s.view(shape) + b.view(shape)
            if self.mode == "lowrank" and self.proj_v is not None and self.proj_u is not None:
                perm = [i for i in range(x.ndim) if i != 1] + [1]
                inv = [0] * x.ndim
                for pos, ax in enumerate(perm):
                    inv[ax] = pos
                xc = x.permute(*perm)
                lr = self._apply_linear_like(self.proj_u, self._apply_linear_like(self.proj_v, xc, dt), dt)
                y = y + lr.permute(*inv)
            return y

        return x

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        x = _extract_primary(args, kwargs, self.contract)
        y = self._apply_transform(x)
        return _pack_return(y, self.contract, kwargs, args)

    def physical_bytes(self) -> int:
        return _module_bytes(self)

    def extra_repr(self) -> str:
        return f"mode={self.mode!r}, dim={self.dim}, rank={self.rank}"


class SubBlockBypass(nn.Module):
    """Drop-in replacement for a dropped additive residual sub-block (`zero` or `const`)."""

    def __init__(
        self,
        mode: Literal["zero", "const"] = "zero",
        dim: int = 0,
        *,
        kind: str = "generic",
        channel_axis: int = -1,
        return_is_tuple: bool = False,
        tuple_len: int = 1,
        primary_out_idx: int = 0,
        aux_out_kinds: Tuple[str, ...] = (),
        const_vec: Optional[torch.Tensor] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if mode not in ("zero", "const"):
            raise ValueError(f"Unsupported SubBlockBypass mode: {mode!r}")
        self.mode = mode
        self.dim = int(dim)
        self.kind = str(kind)
        self.channel_axis = int(channel_axis)
        self.return_is_tuple = bool(return_is_tuple)
        self.tuple_len = max(1, int(tuple_len))
        self.primary_out_idx = int(primary_out_idx)
        self.aux_out_kinds = tuple(str(x) for x in aux_out_kinds)

        if mode == "const":
            if self.dim <= 0:
                raise ValueError(f"dim must be > 0 for mode='const', got {self.dim}")
            dt = dtype if dtype is not None else torch.float32
            if const_vec is not None:
                c_init = const_vec.detach().to(device=device, dtype=dt).reshape(self.dim).clone()
            else:
                c_init = torch.zeros(self.dim, dtype=dt, device=device)
            self.const_vec: Optional[nn.Parameter] = nn.Parameter(c_init)
        else:
            self.register_parameter("const_vec", None)

    def _contract(self) -> BlockContract:
        return BlockContract(
            return_is_tuple=self.return_is_tuple,
            primary_out_idx=self.primary_out_idx,
            tuple_len=self.tuple_len,
            aux_out_kinds=self.aux_out_kinds,
        )

    def _compute_out(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "zero" or self.const_vec is None:
            return torch.zeros_like(x)
        c = self.const_vec.to(device=x.device, dtype=x.dtype)
        if x.ndim == 0:
            return torch.zeros_like(x)
        ax = self.channel_axis if self.channel_axis >= 0 else (x.ndim + self.channel_axis)
        if not (0 <= ax < x.ndim and int(x.shape[ax]) == self.dim):
            if int(x.shape[-1]) == self.dim:
                ax = x.ndim - 1
            elif x.ndim >= 2 and int(x.shape[1]) == self.dim:
                ax = 1
            else:
                raise ValueError(
                    f"SubBlockBypass const_vec dim={self.dim} does not match input shape "
                    f"{tuple(x.shape)} at channel_axis={self.channel_axis}"
                )
        shape = [1] * x.ndim
        shape[ax] = self.dim
        return c.view(shape).expand_as(x)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        x = _extract_primary(args, kwargs, BlockContract())
        out = self._compute_out(x)
        return _pack_return(out, self._contract(), kwargs, args)

    def forward_chunk(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        out = self._compute_out(x)
        if self.kind == "attn" or len(args) >= 4:
            return (out, None, None)
        if self.kind == "conv" or len(args) in (1, 2, 3):
            return (out, None)
        return _pack_return(out, self._contract(), kwargs, (x, *args))

    def physical_bytes(self) -> int:
        return _module_bytes(self)

    def extra_repr(self) -> str:
        return (
            f"mode={self.mode!r}, dim={self.dim}, kind={self.kind!r}, "
            f"channel_axis={self.channel_axis}"
        )


# ---------------------------------------------------------------------------
# Factorized Layers, Branch Folding & Vocab Compaction
# ---------------------------------------------------------------------------

class FactorizedLinear(nn.Module):
    """Physically low-rank linear layer: `x -> proj_a(x) -> proj_b(proj_a(x))`."""

    def __init__(
        self,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        r, in_features = weight_a.shape
        out_features, r2 = weight_b.shape
        if r != r2:
            raise ValueError(f"Rank mismatch: {r} vs {r2}")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = r
        self.proj_a = nn.Linear(in_features, r, bias=False, dtype=weight_a.dtype, device=weight_a.device)
        self.proj_b = nn.Linear(r, out_features, bias=(bias is not None), dtype=weight_b.dtype, device=weight_b.device)
        with torch.no_grad():
            self.proj_a.weight.copy_(weight_a)
            self.proj_b.weight.copy_(weight_b)
            if bias is not None and self.proj_b.bias is not None:
                self.proj_b.bias.copy_(bias)

    @property
    def weight(self) -> torch.Tensor:
        wa = self.proj_a.dequantize_weight() if hasattr(self.proj_a, "dequantize_weight") else self.proj_a.weight
        wb = self.proj_b.dequantize_weight() if hasattr(self.proj_b, "dequantize_weight") else self.proj_b.weight
        return wb @ wa.to(dtype=wb.dtype)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.proj_b.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_b(self.proj_a(x))

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, rank={self.rank}, "
            f"out_features={self.out_features}, bias={self.proj_b.bias is not None}"
        )


class FactorizedConv1d(nn.Module):
    """Physically low-rank 1x1 Conv1d: `conv_a -> conv_b`."""

    def __init__(
        self,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        stride: int | Tuple[int, ...] = 1,
        padding: int | Tuple[int, ...] | str = 0,
        dilation: int | Tuple[int, ...] = 1,
    ) -> None:
        super().__init__()
        r, in_c = weight_a.shape
        out_c, r2 = weight_b.shape
        if r != r2:
            raise ValueError(f"Rank mismatch: {r} vs {r2}")
        self.in_channels = in_c
        self.out_channels = out_c
        self.rank = r
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.conv_a = nn.Conv1d(in_c, r, kernel_size=1, bias=False, dtype=weight_a.dtype, device=weight_a.device)
        self.conv_b = nn.Conv1d(
            r,
            out_c,
            kernel_size=1,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=(bias is not None),
            dtype=weight_b.dtype,
            device=weight_b.device,
        )
        with torch.no_grad():
            self.conv_a.weight.copy_(weight_a.unsqueeze(-1))
            self.conv_b.weight.copy_(weight_b.unsqueeze(-1))
            if bias is not None and self.conv_b.bias is not None:
                self.conv_b.bias.copy_(bias)

    @property
    def weight(self) -> torch.Tensor:
        wa = self.conv_a.dequantize_weight() if hasattr(self.conv_a, "dequantize_weight") else self.conv_a.weight
        wa2 = wa.squeeze(-1) if wa.ndim == 3 else wa
        wb = self.conv_b.dequantize_weight() if hasattr(self.conv_b, "dequantize_weight") else self.conv_b.weight
        wb2 = wb.squeeze(-1) if wb.ndim == 3 else wb
        return (wb2 @ wa2.to(dtype=wb2.dtype)).unsqueeze(-1)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.conv_b.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_b(self.conv_a(x))


class FactorizedConv2d(nn.Module):
    """Physically low-rank 1x1 Conv2d: `conv_a -> conv_b`."""

    def __init__(
        self,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        stride: int | Tuple[int, int] = 1,
        padding: int | Tuple[int, int] | str = 0,
        dilation: int | Tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        r, in_c = weight_a.shape
        out_c, r2 = weight_b.shape
        if r != r2:
            raise ValueError(f"Rank mismatch: {r} vs {r2}")
        self.in_channels = in_c
        self.out_channels = out_c
        self.rank = r
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.conv_a = nn.Conv2d(in_c, r, kernel_size=1, bias=False, dtype=weight_a.dtype, device=weight_a.device)
        self.conv_b = nn.Conv2d(
            r,
            out_c,
            kernel_size=1,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=(bias is not None),
            dtype=weight_b.dtype,
            device=weight_b.device,
        )
        with torch.no_grad():
            self.conv_a.weight.copy_(weight_a.unsqueeze(-1).unsqueeze(-1))
            self.conv_b.weight.copy_(weight_b.unsqueeze(-1).unsqueeze(-1))
            if bias is not None and self.conv_b.bias is not None:
                self.conv_b.bias.copy_(bias)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.conv_b.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_b(self.conv_a(x))


class ConstantBranchModule(nn.Module):
    """Replaces a zero-variance conditioning branch with a dynamically broadcast constant buffer."""

    def __init__(self, const_tensor: torch.Tensor, batch_dim: Optional[int] = 0) -> None:
        super().__init__()
        self.batch_dim = batch_dim
        if batch_dim is not None and const_tensor.ndim > batch_dim:
            stored = const_tensor.narrow(batch_dim, 0, 1).detach().clone()
        else:
            stored = const_tensor.detach().clone()
        self.register_buffer("const_value", stored)

    def _find_batch_ref(self, args: tuple, kwargs: dict) -> Optional[torch.Tensor]:
        if self.batch_dim is None:
            return None
        for v in args:
            if isinstance(v, torch.Tensor) and v.ndim > self.batch_dim:
                return v
        for v in kwargs.values():
            if isinstance(v, torch.Tensor) and v.ndim > self.batch_dim:
                return v
        return None

    def forward(self, *args, **kwargs) -> torch.Tensor:
        val = self.const_value
        if self.batch_dim is not None and val.ndim > self.batch_dim:
            ref = self._find_batch_ref(args, kwargs)
            if ref is not None:
                shape = list(val.shape)
                shape[self.batch_dim] = ref.shape[self.batch_dim]
                return val.expand(shape)
        return val


class DeadBranchStub(nn.Module):
    """Explicit placeholder replacing a dead (call_count == 0) branch subtree."""

    def __init__(self, branch_name: str = "") -> None:
        super().__init__()
        self.branch_name = branch_name

    def forward(self, *args, **kwargs) -> torch.Tensor:
        name = f" '{self.branch_name}'" if self.branch_name else ""
        raise RuntimeError(f"DeadBranchStub{name} was invoked at runtime despite being deleted as dead.")


class VocabRemapWrapper(nn.Module):
    """Export-safe deterministic compact-vocab mapping between original and kept token IDs."""

    def __init__(
        self,
        kept_ids: torch.Tensor,
        orig_vocab_size: int,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        orig_v = int(orig_vocab_size)
        if orig_v <= 0:
            raise ValueError(f"orig_vocab_size must be positive, got {orig_v}")
        raw = kept_ids.to(device=device or kept_ids.device, dtype=torch.long).reshape(-1)
        if raw.numel() == 0:
            raise ValueError("kept_ids must be non-empty")
        if bool((raw < 0).any().item()) or bool((raw >= orig_v).any().item()):
            raise ValueError(f"kept_ids must be in [0, {orig_v})")
        kept = raw.sort().values.unique()
        self.orig_vocab_size = orig_v
        self.new_vocab_size = int(kept.numel())
        self.register_buffer("new_to_orig", kept)
        orig_to_new = torch.full((orig_v,), -1, dtype=torch.long, device=kept.device)
        orig_to_new[kept] = torch.arange(self.new_vocab_size, dtype=torch.long, device=kept.device)
        self.register_buffer("orig_to_new", orig_to_new)

    @staticmethod
    def _is_exporting() -> bool:
        return bool(torch.jit.is_tracing() or torch.onnx.is_in_onnx_export())

    def encode_ids(self, orig_ids: torch.Tensor, fallback_new_id: int = 0) -> torch.Tensor:
        if not self._is_exporting() and self.orig_to_new.device != orig_ids.device:
            self.to(orig_ids.device)
        in_range = (orig_ids >= 0) & (orig_ids < self.orig_vocab_size)
        safe_ids = torch.where(in_range, orig_ids, torch.zeros_like(orig_ids))
        mapped = self.orig_to_new[safe_ids]
        valid = in_range & (mapped >= 0)
        return torch.where(valid, mapped, torch.full_like(mapped, fallback_new_id))

    def decode_ids(self, new_ids: torch.Tensor) -> torch.Tensor:
        if not self._is_exporting() and self.new_to_orig.device != new_ids.device:
            self.to(new_ids.device)
        return self.new_to_orig[new_ids.clamp(0, self.new_vocab_size - 1)]

    def expand_logits(self, compact_logits: torch.Tensor, fill_value: float = -1e4) -> torch.Tensor:
        if not self._is_exporting() and self.new_to_orig.device != compact_logits.device:
            self.to(compact_logits.device)
        shape = list(compact_logits.shape[:-1]) + [self.orig_vocab_size]
        out = compact_logits.new_full(shape, fill_value)
        idx = self.new_to_orig.view(*([1] * (compact_logits.ndim - 1)), self.new_vocab_size).expand_as(compact_logits)
        return out.scatter(-1, idx, compact_logits)


class CompactEmbedding(nn.Module):
    """Physically compacted `nn.Embedding` that accepts original token IDs seamlessly."""

    def __init__(
        self,
        weight: torch.Tensor,
        kept_ids: torch.Tensor,
        orig_vocab_size: int,
        padding_idx: Optional[int] = None,
        unk_new_id: int = 0,
    ) -> None:
        super().__init__()
        self.remap = VocabRemapWrapper(kept_ids, orig_vocab_size, device=weight.device)
        self.unk_new_id = int(unk_new_id)
        new_pad = None
        if padding_idx is not None and 0 <= padding_idx < orig_vocab_size:
            mapped_pad = int(self.remap.orig_to_new[padding_idx].item())
            new_pad = mapped_pad if mapped_pad >= 0 else None
        self.embedding = nn.Embedding(
            self.remap.new_vocab_size,
            weight.shape[1],
            padding_idx=new_pad,
            dtype=weight.dtype,
            device=weight.device,
        )
        with torch.no_grad():
            self.embedding.weight.copy_(weight[self.remap.new_to_orig])

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(self.remap.encode_ids(input_ids, self.unk_new_id))


class CompactLMHead(nn.Module):
    """Physically compacted output projection keeping exact compact logits (or optional expand)."""

    def __init__(
        self,
        weight: torch.Tensor,
        kept_ids: torch.Tensor,
        orig_vocab_size: int,
        bias: Optional[torch.Tensor] = None,
        expand_output: bool = False,
        shared_embedding: Optional[CompactEmbedding] = None,
    ) -> None:
        super().__init__()
        self.remap = VocabRemapWrapper(kept_ids, orig_vocab_size, device=weight.device)
        if weight.ndim != 2 or weight.shape[0] != orig_vocab_size:
            raise ValueError("CompactLMHead weight must contain one row per original token")
        if bias is not None and (bias.shape != (orig_vocab_size,) or bias.dtype != weight.dtype or bias.device != weight.device):
            raise ValueError("CompactLMHead bias must match the original vocabulary, dtype and device")
        self.expand_output = expand_output
        self.shared_embedding = shared_embedding
        if shared_embedding is None:
            self.proj = nn.Linear(
                weight.shape[1],
                self.remap.new_vocab_size,
                bias=(bias is not None),
                dtype=weight.dtype,
                device=weight.device,
            )
            with torch.no_grad():
                self.proj.weight.copy_(weight[self.remap.new_to_orig])
                if bias is not None and self.proj.bias is not None:
                    self.proj.bias.copy_(bias[self.remap.new_to_orig])
        else:
            self._bind_shared(weight.shape[1], weight.dtype, weight.device)
            self.proj = None
            if bias is not None:
                self.register_parameter("bias_param", nn.Parameter(bias[self.remap.new_to_orig].clone()))
            else:
                self.register_parameter("bias_param", None)

    def _bind_shared(self, width: int, dtype: torch.dtype, device: torch.device) -> None:
        self._validate_shared(width, dtype, device)
        self._shared_width = width
        self.register_load_state_dict_post_hook(self._check_loaded_shared)

    @staticmethod
    def _check_loaded_shared(head, incompatible_keys) -> None:
        # Both remap buffers are children and only final after recursive loading.
        ref = head.bias_param if head.bias_param is not None else head.shared_embedding.weight
        head._validate_shared(head._shared_width, ref.dtype, ref.device)

    def _validate_shared(self, width: int, dtype: torch.dtype, device: torch.device) -> None:
        shared = self.shared_embedding
        if (shared.weight.shape != (self.remap.new_vocab_size, width)
                or shared.weight.dtype != dtype or shared.weight.device != device
                or shared.remap.orig_vocab_size != self.remap.orig_vocab_size
                or any(t.dtype != torch.long for r in (shared.remap, self.remap)
                       for t in (r.new_to_orig, r.orig_to_new))
                or not torch.equal(shared.remap.new_to_orig, self.remap.new_to_orig)
                or not torch.equal(shared.remap.orig_to_new, self.remap.orig_to_new)):
            raise ValueError("CompactLMHead shared embedding must match the vocabulary mapping, width, dtype and device")

    @property
    def weight(self) -> torch.Tensor:
        return self.shared_embedding.weight if self.shared_embedding is not None else self.proj.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shared_embedding is not None:
            logits = _linear(x, self.shared_embedding.weight, self.bias_param)
        else:
            logits = self.proj(x)
        if self.expand_output:
            return self.remap.expand_logits(logits)
        return logits


__all__ = [
    "get_parent_and_attr",
    "get_module_by_path",
    "set_module_by_path",
    "BlockContract",
    "ResidualBypassBlock",
    "SubBlockBypass",
    "FactorizedLinear",
    "FactorizedConv1d",
    "FactorizedConv2d",
    "ConstantBranchModule",
    "DeadBranchStub",
    "VocabRemapWrapper",
    "CompactEmbedding",
    "CompactLMHead",
]
