"""Exact MiniMax-H3 AdaLN projection memoization.

Adapted from vLLM-Omni's exact projection cache. Cached values are reused only
for identical timestep values, unchanged weights, and matching numerical state.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.modules import module as module_hooks


class MiniMaxH3AdalnCache:
    """A bounded cache for a transformer's block and output modulation tables."""

    def __init__(self, max_bytes: int) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("MiniMax-H3 AdaLN cache size must be a nonnegative byte count")
        self.max_bytes = max_bytes
        self._entries: dict[Any, tuple[Any, tuple[torch.Tensor, torch.Tensor], int]] = {}
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.bypasses = 0

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "bypasses": self.bypasses,
            "entries": len(self._entries),
            "bytes": self._bytes,
            "max_bytes": self.max_bytes,
        }

    @staticmethod
    def _numerical_settings(device_type: str) -> tuple[Any, ...]:
        return (
            torch.get_float32_matmul_precision(),
            torch.is_autocast_enabled(device_type),
            torch.get_autocast_dtype(device_type),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        )

    @staticmethod
    def _has_forward_hooks(module: nn.Module) -> bool:
        return bool(
            module_hooks._global_forward_pre_hooks
            or module_hooks._global_forward_hooks
            or any(child._forward_pre_hooks or child._forward_hooks for child in module.modules())
        )

    @classmethod
    def _signature(cls, module: nn.Module) -> tuple[Any, ...]:
        tensors = [*module.named_parameters(), *module.named_buffers()]
        return (
            id(module),
            id(getattr(module, "quant_method", None)),
            *(
                (
                    name,
                    id(value),
                    value.data_ptr(),
                    # The runner creates inference tensors during initialization.
                    # They stay immutable afterward; the wrapper's generation
                    # invalidates them on every model load or device move.
                    None if value.is_inference() else value._version,
                    tuple(value.shape),
                    value.dtype,
                    value.device,
                )
                for name, value in tensors
            ),
        )

    @classmethod
    def _signatures(cls, modules: tuple[nn.Module, ...]) -> tuple[Any, ...] | None:
        try:
            if any(cls._has_forward_hooks(module) for module in modules):
                return None
            return tuple(cls._signature(module) for module in modules)
        except RuntimeError:
            return None

    def key(self, transformer: nn.Module, timestep: torch.Tensor) -> Any | None:
        """Name the exact timestep grid and the embedding modules that consume it."""
        if not self.max_bytes or torch.is_grad_enabled() or torch.compiler.is_compiling():
            return None
        modules = (transformer.time_proj, transformer.time_embedder)
        signature = self._signatures(modules)
        if signature is None:
            return None
        # Only a few distinct timesteps exist. Reading them avoids hashing the
        # much larger embedding while keeping the key exact.
        values = repr(timestep.detach().cpu().tolist())
        return (
            values,
            tuple(timestep.shape),
            timestep.dtype,
            timestep.device,
            getattr(transformer, "_adaln_cache_generation", 0),
            signature,
            self._numerical_settings(timestep.device.type),
        )

    def lookup(self, key: Any | None, modules: tuple[nn.Module, ...]) -> tuple[torch.Tensor, torch.Tensor] | None:
        if key is None or torch.is_grad_enabled() or torch.compiler.is_compiling():
            self.bypasses += 1
            return None
        signatures = self._signatures(modules)
        entry = self._entries.get(key)
        if signatures is not None and entry is not None and entry[0] == signatures:
            self.hits += 1
            return entry[1]
        self.misses += 1
        return None

    def store(
        self,
        key: Any | None,
        modules: tuple[nn.Module, ...],
        value: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        if key is None or torch.is_grad_enabled() or torch.compiler.is_compiling():
            return
        signatures = self._signatures(modules)
        if signatures is None:
            return
        size = sum(tensor.numel() * tensor.element_size() for tensor in value)
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._bytes -= previous[2]
        if self._bytes + size > self.max_bytes:
            return
        # Own the storage so a provider cannot later mutate a cached workspace.
        owned = tuple(tensor.detach().clone() for tensor in value)
        self._entries[key] = (signatures, owned, size)
        self._bytes += size
