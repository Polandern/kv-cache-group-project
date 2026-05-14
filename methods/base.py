from __future__ import annotations

from argparse import Namespace
from typing import Any

import torch

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover
    DynamicCache = None


class BaseKVMethod:
    name = "base"
    requires_attentions = False
    use_absolute_position_ids = False

    def __init__(self, args: Namespace):
        self.args = args

    def compress(
        self,
        past_key_values: Any,
        attentions: Any | None = None,
        step: int = 0,
    ) -> Any:
        return past_key_values

    def config_dict(self) -> dict[str, Any]:
        return {}


def cache_lengths(past_key_values: Any) -> list[int]:
    if past_key_values is None:
        return []
    if hasattr(past_key_values, "to_legacy_cache"):
        past_key_values = past_key_values.to_legacy_cache()
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        past_key_values = tuple(zip(past_key_values.key_cache, past_key_values.value_cache))
    lengths: list[int] = []
    for layer in past_key_values:
        key = layer[0]
        lengths.append(int(key.shape[-2]))
    return lengths


def avg_cache_length(past_key_values: Any) -> float:
    lengths = cache_lengths(past_key_values)
    if not lengths:
        return 0.0
    return float(sum(lengths) / len(lengths))


def cache_ratio(past_key_values: Any, dense_length: int) -> float:
    if dense_length <= 0:
        return 0.0
    return avg_cache_length(past_key_values) / float(dense_length)


def select_cache_indices(layer_cache: tuple[torch.Tensor, ...], indices: torch.Tensor) -> tuple[torch.Tensor, ...]:
    key, value = layer_cache[:2]
    indices = indices.to(device=key.device, dtype=torch.long)
    new_key = key.index_select(dim=-2, index=indices)
    new_value = value.index_select(dim=-2, index=indices)
    if len(layer_cache) > 2:
        return (new_key, new_value, *layer_cache[2:])
    return (new_key, new_value)


def cache_to_legacy(past_key_values: Any) -> tuple[tuple[tuple[torch.Tensor, torch.Tensor], ...], str]:
    if isinstance(past_key_values, tuple):
        return past_key_values, "tuple"
    if hasattr(past_key_values, "to_legacy_cache"):
        return past_key_values.to_legacy_cache(), "dynamic"
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return tuple(zip(past_key_values.key_cache, past_key_values.value_cache)), "dynamic"
    raise TypeError(f"Unsupported cache type: {type(past_key_values)!r}")


def legacy_to_cache(
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    cache_format: str,
) -> Any:
    if cache_format == "tuple" or DynamicCache is None:
        return past_key_values
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(past_key_values)

    cache = DynamicCache()
    for layer_idx, (key, value) in enumerate(past_key_values):
        cache.update(key, value, layer_idx=layer_idx)
    return cache


def finalize_indices(indices: torch.Tensor, seq_len: int, budget: int, device: torch.device) -> torch.Tensor:
    budget = min(seq_len, max(1, int(budget)))
    if indices.numel() == 0:
        indices = torch.arange(max(0, seq_len - budget), seq_len, device=device)
    indices = indices.to(device=device, dtype=torch.long).clamp(0, seq_len - 1).unique(sorted=True)
    if indices.numel() < budget:
        all_idx = torch.arange(seq_len, device=device, dtype=torch.long)
        mask = torch.ones(seq_len, device=device, dtype=torch.bool)
        mask[indices] = False
        fill = all_idx[mask][-(budget - indices.numel()) :]
        indices = torch.cat([indices, fill]).unique(sorted=True)
    if indices.numel() > budget:
        indices = indices[-budget:]
    return indices
