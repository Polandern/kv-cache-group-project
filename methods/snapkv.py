from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import BaseKVMethod, finalize_indices, select_cache_indices


class SnapKV(BaseKVMethod):
    name = "snapkv"
    requires_attentions = True

    def compress(self, past_key_values, attentions=None, step: int = 0):
        if past_key_values is None or attentions is None:
            return past_key_values

        compressed = []
        for layer_idx, layer in enumerate(past_key_values):
            seq_len = int(layer[0].shape[-2])
            budget = min(seq_len, max(1, int(self.args.budget)))
            window = min(max(1, int(self.args.observation_window)), seq_len)
            device = layer[0].device

            recent_idx = torch.arange(seq_len - window, seq_len, device=device)
            prefix_len = max(0, seq_len - window)
            prefix_budget = max(0, budget - recent_idx.numel())
            if prefix_len > 0 and prefix_budget > 0:
                scores = self._attention_scores(attentions[layer_idx], seq_len, device)
                prefix_scores = scores[:prefix_len]
                prefix_scores = self._pool_scores(prefix_scores)
                topk = torch.topk(prefix_scores, k=min(prefix_budget, prefix_scores.numel())).indices
                indices = torch.cat([topk.sort().values, recent_idx])
            else:
                indices = recent_idx
            indices = finalize_indices(indices, seq_len, budget, device)
            compressed.append(select_cache_indices(layer, indices))
        return tuple(compressed)

    def _attention_scores(self, attention: torch.Tensor, seq_len: int, device: torch.device) -> torch.Tensor:
        attn = attention.detach().to(device=device, dtype=torch.float32)
        obs = min(max(1, int(self.args.observation_window)), attn.shape[-2])
        scores = attn[:, :, -obs:, :].mean(dim=(0, 1, 2))
        if scores.numel() < seq_len:
            padded = torch.zeros(seq_len, device=device, dtype=torch.float32)
            padded[-scores.numel() :] = scores
            return padded
        return scores[-seq_len:]

    def _pool_scores(self, scores: torch.Tensor) -> torch.Tensor:
        pooling = str(self.args.pooling).lower()
        kernel = max(1, int(self.args.kernel_size))
        if kernel % 2 == 0:
            kernel += 1
        if scores.numel() < kernel or pooling == "none":
            return scores
        x = scores.view(1, 1, -1)
        if pooling == "max":
            return F.max_pool1d(x, kernel_size=kernel, stride=1, padding=kernel // 2).view(-1)
        return F.avg_pool1d(x, kernel_size=kernel, stride=1, padding=kernel // 2).view(-1)

    def config_dict(self) -> dict:
        return {
            "budget": self.args.budget,
            "observation_window": self.args.observation_window,
            "pooling": self.args.pooling,
            "kernel_size": self.args.kernel_size,
        }
