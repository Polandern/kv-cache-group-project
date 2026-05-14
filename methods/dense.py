from __future__ import annotations

from .base import BaseKVMethod


class DenseKV(BaseKVMethod):
    name = "dense"
    requires_attentions = False
    use_absolute_position_ids = True

    def config_dict(self) -> dict:
        return {"compression": "none"}
