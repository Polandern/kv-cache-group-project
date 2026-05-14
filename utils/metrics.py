from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F

from methods.base import avg_cache_length, cache_ratio


def sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_cuda_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024**2))


def estimate_cache_flops(model, tokens: int, generated_tokens: int = 0) -> float:
    layers = int(getattr(model.config, "num_hidden_layers", 0) or getattr(model.config, "n_layer", 0) or 0)
    hidden = int(getattr(model.config, "hidden_size", 0) or 0)
    return float(2 * layers * hidden * max(1, tokens) * max(1, generated_tokens or tokens))


def position_ids_for(input_ids: torch.Tensor, start_position: int) -> torch.Tensor:
    batch_size, seq_len = input_ids.shape
    positions = torch.arange(
        start_position,
        start_position + seq_len,
        device=input_ids.device,
        dtype=torch.long,
    )
    return positions.unsqueeze(0).expand(batch_size, -1)


def maybe_position_ids(method, input_ids: torch.Tensor, start_position: int) -> torch.Tensor | None:
    if getattr(method, "use_absolute_position_ids", False):
        return position_ids_for(input_ids, start_position)
    return None


@torch.no_grad()
def warmup_model(model, input_ids: torch.Tensor, method, device: torch.device) -> None:
    warmup_len = int(input_ids.size(1))
    if warmup_len <= 0:
        return
    warmup_ids = input_ids[:, :warmup_len].to(device)
    outputs = model(
        input_ids=warmup_ids,
        position_ids=maybe_position_ids(method, warmup_ids, 0),
        use_cache=True,
        output_attentions=method.requires_attentions,
        return_dict=True,
    )
    _ = method.compress(outputs.past_key_values, outputs.attentions, step=0)
    sync_if_needed(device)


@torch.no_grad()
def compute_ppl(model, input_ids: torch.Tensor, method, device: torch.device, max_tokens: int) -> tuple[float, float]:
    input_ids = input_ids[:, :max_tokens].to(device)
    if input_ids.size(1) < 2:
        raise ValueError("Need at least two tokens for PPL.")

    cache: Any = None
    losses = []
    for pos in range(input_ids.size(1) - 1):
        outputs = model(
            input_ids=input_ids[:, pos : pos + 1],
            past_key_values=cache,
            position_ids=maybe_position_ids(method, input_ids[:, pos : pos + 1], pos),
            use_cache=True,
            output_attentions=method.requires_attentions,
            return_dict=True,
        )
        logits = outputs.logits[:, -1, :]
        target = input_ids[:, pos + 1]
        losses.append(F.cross_entropy(logits.float(), target, reduction="none"))
        cache = method.compress(outputs.past_key_values, outputs.attentions, step=pos)

    mean_loss = torch.cat(losses).mean()
    return float(torch.exp(mean_loss).item()), avg_cache_length(cache)


@torch.no_grad()
def measure_speed(
    model,
    prompt_ids: torch.Tensor,
    method,
    device: torch.device,
    max_new_tokens: int,
) -> dict[str, float]:
    prompt_ids = prompt_ids.to(device)
    warmup_model(model, prompt_ids, method, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    sync_if_needed(device)
    t0 = time.perf_counter()
    outputs = model(
        input_ids=prompt_ids,
        position_ids=maybe_position_ids(method, prompt_ids, 0),
        use_cache=True,
        output_attentions=method.requires_attentions,
        return_dict=True,
    )
    cache = method.compress(outputs.past_key_values, outputs.attentions, step=0)
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    sync_if_needed(device)
    ttft = time.perf_counter() - t0

    decode_times = []
    next_position = int(prompt_ids.size(1))
    for step in range(max(0, max_new_tokens - 1)):
        sync_if_needed(device)
        step_start = time.perf_counter()
        outputs = model(
            input_ids=next_token,
            past_key_values=cache,
            position_ids=maybe_position_ids(method, next_token, next_position),
            use_cache=True,
            output_attentions=method.requires_attentions,
            return_dict=True,
        )
        cache = method.compress(outputs.past_key_values, outputs.attentions, step=step + 1)
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        next_position += 1
        sync_if_needed(device)
        decode_times.append(time.perf_counter() - step_start)

    decode_total = sum(decode_times)
    total_time = ttft + decode_total
    tpot = decode_total / max(1, len(decode_times))
    return {
        "ttft_ms": ttft * 1000.0,
        "tpot_ms": tpot * 1000.0,
        "throughput_tok_s": max_new_tokens / total_time if total_time > 0 else 0.0,
        "decode_total_ms": decode_total * 1000.0,
        "kv_cache_ratio": cache_ratio(cache, dense_length=prompt_ids.size(1) + max(0, max_new_tokens - 1)),
        "avg_cache_length": avg_cache_length(cache),
        "peak_cuda_memory_mb": peak_cuda_memory_mb(device),
        "estimated_cache_flops": estimate_cache_flops(model, prompt_ids.size(1), max_new_tokens),
    }
