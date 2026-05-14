import argparse
import json
import math
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_HOME = PROJECT_ROOT / ".hf_cache"
os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
os.environ.setdefault("HF_MODULES_CACHE", str(DEFAULT_HF_HOME / "modules"))
os.environ.setdefault("HF_DATASETS_CACHE", str(DEFAULT_HF_HOME / "datasets"))

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_DynamicCache: Optional[type[Any]]
try:
    from transformers.cache_utils import DynamicCache as _DynamicCache
except ImportError:
    _DynamicCache = None


PastKeyValues = Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
BudgetArgs = dict[str, Optional[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate training-free KV cache compression on Pythia-70M."
    )
    parser.add_argument("--model", default="EleutherAI/pythia-70m")
    parser.add_argument(
        "--dataset",
        choices=["wikitext", "pg19"],
        default="wikitext",
        help="Dataset used for text. pg19 may require more download time.",
    )
    parser.add_argument(
        "--method",
        choices=[
            "dense",
            "recent_window",
            "streaming_llm",
            "sink_window",
            "pyramid_window",
        ],
        default="streaming_llm",
        help=(
            "Inference method. streaming_llm reproduces the attention-sink plus "
            "recent-window KV cache policy. sink_window is kept as a backward "
            "compatible alias."
        ),
    )
    parser.add_argument("--sink-size", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument(
        "--min-window-size",
        type=int,
        default=32,
        help="Smallest per-layer window used by pyramid_window.",
    )
    parser.add_argument("--max-eval-tokens", type=int, default=256)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument(
        "--token-offset",
        type=int,
        default=0,
        help="Skip this many tokens before selecting the evaluation/prompt slice.",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Dataset sample index. For PG-19 this selects which streamed book to use.",
    )
    parser.add_argument("--gen-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16"], default="auto")
    parser.add_argument("--output", default="results/run.json")
    return parser.parse_args()


def load_text(dataset_name: str, sample_index: int) -> str:
    if dataset_name == "wikitext":
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        texts = [row["text"] for row in dataset if row["text"].strip()]
    else:
        dataset = load_dataset(
            "pg19",
            split="test",
            streaming=True,
            trust_remote_code=True,
        )
        texts = []
        seen = 0
        for row in dataset:
            if row["text"].strip():
                if seen == sample_index:
                    texts.append(row["text"])
                    break
                seen += 1
    return "\n\n".join(texts)


def choose_dtype(name: str, device: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    return torch.float16 if device.startswith("cuda") else torch.float32


def validate_device(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch installation cannot use CUDA. "
            "Install a CUDA-enabled PyTorch build, then rerun with --device cuda."
        )


def cache_length(past_key_values: Optional[Any]) -> int:
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    return int(past_key_values[0][0].shape[-2])


def cache_layer_lengths(past_key_values: Optional[Any]) -> list[int]:
    if past_key_values is None:
        return []
    legacy_cache, _ = cache_to_legacy(past_key_values)
    return [int(key.shape[-2]) for key, _ in legacy_cache]


def cache_to_legacy(past_key_values: Any) -> Tuple[PastKeyValues, str]:
    if isinstance(past_key_values, tuple):
        return past_key_values, "tuple"
    if hasattr(past_key_values, "to_legacy_cache"):
        return past_key_values.to_legacy_cache(), "dynamic"
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return tuple(zip(past_key_values.key_cache, past_key_values.value_cache)), "dynamic"
    raise TypeError(f"Unsupported cache type: {type(past_key_values)!r}")


def legacy_to_cache(past_key_values: PastKeyValues, cache_format: str) -> Any:
    if cache_format == "tuple" or _DynamicCache is None:
        return past_key_values
    if hasattr(_DynamicCache, "from_legacy_cache"):
        return _DynamicCache.from_legacy_cache(past_key_values)

    cache = _DynamicCache()
    for key, value in past_key_values:
        cache.update(key, value, layer_idx=len(cache))
    return cache


def compress_sink_window(
    past_key_values: PastKeyValues,
    sink_size: int,
    window_size: int,
) -> PastKeyValues:
    keep = sink_size + window_size
    seq_len = cache_length(past_key_values)
    if seq_len <= keep:
        return past_key_values

    compressed: list[tuple[torch.Tensor, torch.Tensor]] = []
    for key, value in past_key_values:
        key_sink = key[..., :sink_size, :]
        value_sink = value[..., :sink_size, :]
        key_window = key[..., -window_size:, :]
        value_window = value[..., -window_size:, :]
        compressed.append(
            (
                torch.cat([key_sink, key_window], dim=-2).contiguous(),
                torch.cat([value_sink, value_window], dim=-2).contiguous(),
            )
        )
    return tuple(compressed)


def compress_recent_window(
    past_key_values: PastKeyValues,
    window_size: int,
) -> PastKeyValues:
    seq_len = cache_length(past_key_values)
    if seq_len <= window_size:
        return past_key_values

    compressed: list[tuple[torch.Tensor, torch.Tensor]] = []
    for key, value in past_key_values:
        compressed.append(
            (
                key[..., -window_size:, :].contiguous(),
                value[..., -window_size:, :].contiguous(),
            )
        )
    return tuple(compressed)


def layer_window_size(
    layer_index: int,
    num_layers: int,
    min_window_size: int,
    max_window_size: int,
) -> int:
    if num_layers <= 1:
        return max_window_size
    ratio = layer_index / (num_layers - 1)
    budget = min_window_size + ratio * (max_window_size - min_window_size)
    return max(1, int(round(budget)))


def compress_pyramid_window(
    past_key_values: PastKeyValues,
    sink_size: int,
    min_window_size: int,
    max_window_size: int,
) -> PastKeyValues:
    num_layers = len(past_key_values)
    compressed: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_index, (key, value) in enumerate(past_key_values):
        window_size = layer_window_size(
            layer_index=layer_index,
            num_layers=num_layers,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
        )
        keep = sink_size + window_size
        seq_len = key.shape[-2]
        if seq_len <= keep:
            compressed.append((key, value))
            continue

        key_sink = key[..., :sink_size, :]
        value_sink = value[..., :sink_size, :]
        key_window = key[..., -window_size:, :]
        value_window = value[..., -window_size:, :]
        compressed.append(
            (
                torch.cat([key_sink, key_window], dim=-2).contiguous(),
                torch.cat([value_sink, value_window], dim=-2).contiguous(),
            )
        )
    return tuple(compressed)


def maybe_compress(
    past_key_values: Optional[Any],
    method: str,
    sink_size: int,
    window_size: int,
    min_window_size: int,
) -> Optional[Any]:
    if past_key_values is None or method == "dense":
        return past_key_values

    legacy_cache, cache_format = cache_to_legacy(past_key_values)
    if method == "recent_window":
        compressed = compress_recent_window(legacy_cache, window_size)
        return legacy_to_cache(compressed, cache_format)
    if method in {"streaming_llm", "sink_window"}:
        compressed = compress_sink_window(legacy_cache, sink_size, window_size)
        return legacy_to_cache(compressed, cache_format)
    if method == "pyramid_window":
        compressed = compress_pyramid_window(
            past_key_values=legacy_cache,
            sink_size=sink_size,
            min_window_size=min_window_size,
            max_window_size=window_size,
        )
        return legacy_to_cache(compressed, cache_format)
    raise ValueError(f"Unknown method: {method}")


def iter_token_ids(input_ids: torch.Tensor, max_tokens: int) -> Iterable[torch.Tensor]:
    limit = min(input_ids.shape[1], max_tokens)
    for index in range(limit):
        yield input_ids[:, index : index + 1]


def position_ids_for(input_ids: torch.Tensor, start_position: int) -> torch.Tensor:
    batch_size, seq_len = input_ids.shape
    positions = torch.arange(
        start_position,
        start_position + seq_len,
        device=input_ids.device,
        dtype=torch.long,
    )
    return positions.unsqueeze(0).expand(batch_size, -1)


def forward_with_positions(
    model: Any,
    input_ids: torch.Tensor,
    past_key_values: Optional[Any],
    start_position: int,
) -> Any:
    return model(
        input_ids=input_ids,
        past_key_values=past_key_values,
        position_ids=position_ids_for(input_ids, start_position),
        use_cache=True,
    )


@torch.inference_mode()
def evaluate_ppl(
    model: Any,
    input_ids: torch.Tensor,
    method: str,
    sink_size: int,
    window_size: int,
    min_window_size: int,
    max_eval_tokens: int,
) -> Tuple[float, int, list[int]]:
    past_key_values = None
    prev_logits = None
    total_nll = 0.0
    scored_tokens = 0

    for token in tqdm(
        iter_token_ids(input_ids, max_eval_tokens),
        total=min(input_ids.shape[1], max_eval_tokens),
        desc="ppl",
    ):
        if prev_logits is not None:
            target = token.reshape(-1)
            nll = F.cross_entropy(prev_logits.float(), target, reduction="sum")
            total_nll += nll.item()
            scored_tokens += 1

        outputs = forward_with_positions(
            model=model,
            input_ids=token,
            past_key_values=past_key_values,
            start_position=scored_tokens,
        )
        prev_logits = outputs.logits[:, -1, :]
        past_key_values = maybe_compress(
            outputs.past_key_values, method, sink_size, window_size, min_window_size
        )

    ppl = math.exp(total_nll / max(scored_tokens, 1))
    return ppl, scored_tokens, cache_layer_lengths(past_key_values)


@torch.inference_mode()
def benchmark_generation(
    model: Any,
    prompt_ids: torch.Tensor,
    method: str,
    sink_size: int,
    window_size: int,
    min_window_size: int,
    gen_new_tokens: int,
) -> Tuple[float, float, float, list[int]]:
    outputs = forward_with_positions(
        model=model,
        input_ids=prompt_ids,
        past_key_values=None,
        start_position=0,
    )
    past_key_values = maybe_compress(
        outputs.past_key_values, method, sink_size, window_size, min_window_size
    )
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    next_position = int(prompt_ids.shape[1])

    first_start = time.perf_counter()
    outputs = forward_with_positions(
        model=model,
        input_ids=next_token,
        past_key_values=past_key_values,
        start_position=next_position,
    )
    first_end = time.perf_counter()
    past_key_values = maybe_compress(
        outputs.past_key_values, method, sink_size, window_size, min_window_size
    )
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    next_position += 1

    remaining = max(gen_new_tokens - 1, 0)
    decode_start = time.perf_counter()
    for _ in range(remaining):
        outputs = forward_with_positions(
            model=model,
            input_ids=next_token,
            past_key_values=past_key_values,
            start_position=next_position,
        )
        past_key_values = maybe_compress(
            outputs.past_key_values, method, sink_size, window_size, min_window_size
        )
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        next_position += 1
    decode_end = time.perf_counter()

    ttft = first_end - first_start
    tpot = (decode_end - decode_start) / max(remaining, 1)
    total_time = ttft + (decode_end - decode_start)
    throughput = gen_new_tokens / max(total_time, 1e-9)
    return ttft, tpot, throughput, cache_layer_lengths(past_key_values)


def estimate_kv_cache_mb(
    model: Any,
    layer_cache_tokens: list[int],
    dtype: torch.dtype,
) -> float:
    if not layer_cache_tokens:
        return 0.0

    config = model.config
    heads = getattr(config, "num_attention_heads")
    hidden = getattr(config, "hidden_size")
    head_dim = hidden // heads
    bytes_per_value = torch.tensor([], dtype=dtype).element_size()
    total_tokens = sum(layer_cache_tokens)
    total_bytes = 2 * heads * total_tokens * head_dim * bytes_per_value
    return total_bytes / (1024**2)


def active_budget_args(args: argparse.Namespace) -> BudgetArgs:
    if args.method == "dense":
        return {"sink_size": None, "window_size": None, "min_window_size": None}
    if args.method == "recent_window":
        return {
            "sink_size": None,
            "window_size": args.window_size,
            "min_window_size": None,
        }
    if args.method in {"streaming_llm", "sink_window"}:
        return {
            "sink_size": args.sink_size,
            "window_size": args.window_size,
            "min_window_size": None,
        }
    return {
        "sink_size": args.sink_size,
        "window_size": args.window_size,
        "min_window_size": args.min_window_size,
    }


def main() -> None:
    args = parse_args()
    validate_device(args.device)
    dtype = choose_dtype(args.dtype, args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.to(args.device)
    model.eval()

    text = load_text(args.dataset, args.sample_index)
    encoded = tokenizer(text, return_tensors="pt", truncation=False).input_ids.to(args.device)
    start = min(args.token_offset, max(encoded.shape[1] - 1, 0))
    eval_ids = encoded[:, start : start + args.max_eval_tokens]
    prompt_ids = encoded[:, start : start + args.prompt_tokens]

    ppl, scored_tokens, ppl_cache_layer_tokens = evaluate_ppl(
        model=model,
        input_ids=eval_ids,
        method=args.method,
        sink_size=args.sink_size,
        window_size=args.window_size,
        min_window_size=args.min_window_size,
        max_eval_tokens=args.max_eval_tokens,
    )
    ttft, tpot, throughput, gen_cache_layer_tokens = benchmark_generation(
        model=model,
        prompt_ids=prompt_ids,
        method=args.method,
        sink_size=args.sink_size,
        window_size=args.window_size,
        min_window_size=args.min_window_size,
        gen_new_tokens=args.gen_new_tokens,
    )

    budget_args = active_budget_args(args)
    result = {
        "model": args.model,
        "dataset": args.dataset,
        "method": args.method,
        "sink_size": budget_args["sink_size"],
        "window_size": budget_args["window_size"],
        "min_window_size": budget_args["min_window_size"],
        "max_eval_tokens": args.max_eval_tokens,
        "prompt_tokens": args.prompt_tokens,
        "sample_index": args.sample_index,
        "token_offset": start,
        "gen_new_tokens": args.gen_new_tokens,
        "scored_tokens": scored_tokens,
        "ppl": ppl,
        "ttft_seconds": ttft,
        "tpot_seconds": tpot,
        "throughput_tokens_per_second": throughput,
        "kv_cache_tokens_after_ppl": max(ppl_cache_layer_tokens, default=0),
        "kv_cache_layer_tokens_after_ppl": ppl_cache_layer_tokens,
        "kv_cache_tokens_final": max(gen_cache_layer_tokens, default=0),
        "kv_cache_layer_tokens_final": gen_cache_layer_tokens,
        "kv_cache_memory_mb_estimate": estimate_kv_cache_mb(
            model, gen_cache_layer_tokens, dtype
        ),
        "device": args.device,
        "dtype": str(dtype).replace("torch.", ""),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
