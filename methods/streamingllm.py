from __future__ import annotations

import torch

from .base import BaseKVMethod, cache_to_legacy, legacy_to_cache


class StreamingLLM(BaseKVMethod):
    name = "streamingllm"
    requires_attentions = False

    def compress(self, past_key_values, attentions=None, step: int = 0):
        if past_key_values is None:
            return past_key_values

        legacy_cache, cache_format = cache_to_legacy(past_key_values)
        sink_size = max(0, int(self.args.sink_size))
        window_size = self._window_size()
        compressed = self._compress_sink_window(
            past_key_values=legacy_cache,
            sink_size=sink_size,
            window_size=window_size,
        )
        return legacy_to_cache(compressed, cache_format)

    def _window_size(self) -> int:
        budget = max(1, int(self.args.budget))
        sink = max(0, int(self.args.sink_size))
        if budget > sink:
            return max(1, budget - sink)
        return max(1, int(self.args.recent_size))

    @staticmethod
    def _compress_sink_window(
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        sink_size: int,
        window_size: int,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        if not past_key_values:
            return past_key_values
        keep = sink_size + window_size
        seq_len = int(past_key_values[0][0].shape[-2])
        if seq_len <= keep:
            return past_key_values

        compressed: list[tuple[torch.Tensor, torch.Tensor]] = []
        for key, value in past_key_values:
            key_sink = key[..., :sink_size, :] if sink_size > 0 else key[..., :0, :]
            value_sink = value[..., :sink_size, :] if sink_size > 0 else value[..., :0, :]
            key_window = key[..., -window_size:, :]
            value_window = value[..., -window_size:, :]
            compressed.append(
                (
                    torch.cat([key_sink, key_window], dim=-2).contiguous(),
                    torch.cat([value_sink, value_window], dim=-2).contiguous(),
                )
            )
        return tuple(compressed)

    def config_dict(self) -> dict:
        effective_window_size = self._window_size()
        return {
            "policy": "attention_sink_plus_recent_window",
            "budget": self.args.budget,
            "sink_size": self.args.sink_size,
            "window_size": effective_window_size,
            "recent_size": effective_window_size,
        }
