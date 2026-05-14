from __future__ import annotations

import torch

from .base import BaseKVMethod, finalize_indices, select_cache_indices


class PyramidKV(BaseKVMethod):
    name = "pyramidkv"
    requires_attentions = False

    def compress(self, past_key_values, attentions=None, step: int = 0):
        if past_key_values is None:
            return past_key_values
        current_len = int(past_key_values[0][0].shape[-2])
        warmup = max(0, int(self.args.warmup_tokens))
        interval = max(1, int(self.args.compress_interval))
        if current_len < warmup:
            return past_key_values
        if step > 0 and current_len % interval != 0:
            return past_key_values

        budgets = self._layer_budgets(len(past_key_values))
        compressed = []
        for layer_idx, layer in enumerate(past_key_values):
            seq_len = int(layer[0].shape[-2])
            budget = min(seq_len, budgets[layer_idx])
            device = layer[0].device
            sink = min(max(0, int(self.args.sink_size)), budget)
            recent = min(max(1, int(self.args.recent_size)), budget - sink)
            middle_budget = max(0, budget - sink - recent)

            sink_idx = torch.arange(0, min(sink, seq_len), device=device)
            recent_start = max(0, seq_len - recent)
            recent_idx = torch.arange(recent_start, seq_len, device=device)
            middle_start = min(sink, recent_start)
            middle_end = max(middle_start, recent_start)
            if middle_budget > 0 and middle_end > middle_start:
                middle_idx = torch.linspace(
                    middle_start,
                    middle_end - 1,
                    steps=min(middle_budget, middle_end - middle_start),
                    device=device,
                ).round().long()
            else:
                middle_idx = torch.empty(0, device=device, dtype=torch.long)
            indices = finalize_indices(torch.cat([sink_idx, middle_idx, recent_idx]), seq_len, budget, device)
            compressed.append(select_cache_indices(layer, indices))
        return tuple(compressed)

    def _layer_budgets(self, num_layers: int) -> list[int]:
        base = max(1, int(self.args.budget))
        min_budget = max(1, int(self.args.min_budget))
        if num_layers <= 1 or self.args.budget_mode == "uniform":
            budgets = [max(min_budget, base)] * num_layers
            return self._make_rope_safe_budgets(budgets)
        front = max(min_budget, int(base * float(self.args.pyramid_front_ratio)))
        back = max(min_budget, int(base * float(self.args.pyramid_back_ratio)))
        budgets = [
            max(min_budget, int(round(front + (back - front) * idx / (num_layers - 1))))
            for idx in range(num_layers)
        ]
        return self._make_rope_safe_budgets(budgets)

    @staticmethod
    def _make_rope_safe_budgets(budgets: list[int]) -> list[int]:
        if not budgets:
            return budgets
        safe = [max(1, int(budget)) for budget in budgets]
        anchor = min(safe)
        safe[0] = anchor
        return [max(anchor, budget) for budget in safe]

    def config_dict(self) -> dict:
        return {
            "variant": "improved_pyramidkv",
            "budget": self.args.budget,
            "budget_mode": self.args.budget_mode,
            "min_budget": self.args.min_budget,
            "sink_size": self.args.sink_size,
            "recent_size": self.args.recent_size,
            "middle_strategy": "landmark",
            "warmup_tokens": self.args.warmup_tokens,
            "compress_interval": self.args.compress_interval,
            "rope_safe_layerwise": True,
            "pyramid_front_ratio": self.args.pyramid_front_ratio,
            "pyramid_back_ratio": self.args.pyramid_back_ratio,
        }
