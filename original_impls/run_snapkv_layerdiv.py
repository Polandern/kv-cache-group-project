import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SnapKV benchmark with layer-wise compression and diversity-constrained TopK."
    )
    parser.add_argument("--model_id", type=str, default="EleutherAI/pythia-70m")
    parser.add_argument("--dataset", type=str, choices=["wikitext", "pg19"], default="wikitext")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument(
        "--pg19_local_path",
        type=str,
        default=None,
        help="Optional local PG-19 file/dir fallback when HF loading is unavailable.",
    )
    parser.add_argument("--max_eval_tokens", type=int, default=4096)
    parser.add_argument("--max_context_tokens", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument(
        "--compression_ratio",
        type=float,
        default=None,
        help="If set, use one fixed compression ratio for all layers.",
    )
    parser.add_argument(
        "--compression_ratio_front",
        type=float,
        default=0.3,
        help="Layer-wise schedule start ratio (early layers).",
    )
    parser.add_argument(
        "--compression_ratio_back",
        type=float,
        default=0.5,
        help="Layer-wise schedule end ratio (late layers).",
    )
    parser.add_argument("--window_size", type=int, default=64)
    parser.add_argument("--kernel_size", type=int, default=5)
    parser.add_argument(
        "--min_keep_gap",
        type=int,
        default=8,
        help="Minimum gap constraint for diverse prefix TopK selection (0/1 disables).",
    )
    parser.add_argument("--output_csv", type=str, default="results/snapkv_layerdiv_metrics.csv")
    return parser.parse_args()


def sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_model_max_length(model, max_length_override: int | None) -> int:
    candidates = [
        getattr(model.config, "max_position_embeddings", None),
        getattr(model.config, "n_positions", None),
    ]
    max_len = next((x for x in candidates if isinstance(x, int) and x > 0), 2048)
    if max_length_override is not None:
        return min(max_len, max_length_override)
    return max_len


def _text_from_record(record: dict) -> str | None:
    for field in ("text", "book_text"):
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _load_pg19_from_local(pg19_local_path: str, sample_index: int) -> str:
    path = Path(pg19_local_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"pg19_local_path not found: {path}")

    if path.is_dir():
        txt_files = sorted(path.rglob("*.txt"))
        if not txt_files:
            raise ValueError(f"No .txt files found under local PG-19 dir: {path}")
        target = txt_files[sample_index % len(txt_files)]
        text = target.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            return text
        raise ValueError(f"Selected local PG-19 file is empty: {target}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            return text
        raise ValueError(f"Local PG-19 txt file is empty: {path}")

    if suffix in {".jsonl", ".json"}:
        records: list[dict] = []
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                records = [x for x in data if isinstance(x, dict)]
            elif isinstance(data, dict):
                records = [data]
        if not records:
            raise ValueError(f"No valid records found in local PG-19 file: {path}")
        sample = records[sample_index % len(records)]
        text = _text_from_record(sample)
        if text:
            return text
        raise ValueError(f"Local PG-19 record has no usable text/book_text fields: {path}")

    raise ValueError(
        f"Unsupported pg19_local_path format: {path}. Supported: .txt, .jsonl, .json, or a directory of .txt files."
    )


def _load_pg19_from_hf(split: str, sample_index: int) -> str:
    errors: list[str] = []
    for dataset_id in ("pg19", "deepmind/pg19"):
        try:
            ds = load_dataset(dataset_id, split=split)
            sample = ds[sample_index % len(ds)]
            text = _text_from_record(sample)
            if text:
                return text
            raise ValueError(f"{dataset_id} sample has no usable text field.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{dataset_id}: {type(exc).__name__}: {exc}")
    raise RuntimeError(" ; ".join(errors))


def load_text_sample(
    dataset_name: str,
    split: str,
    sample_index: int,
    pg19_local_path: str | None = None,
) -> str:
    if dataset_name == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        lines = [t.strip() for t in ds["text"] if t and t.strip()]
        if not lines:
            raise ValueError("No non-empty text found in wikitext split.")
        start = sample_index % len(lines)
        end = min(start + 400, len(lines))
        chunk = "\n\n".join(lines[start:end])
        if len(chunk) < 2000:
            chunk = "\n\n".join(lines)
        return chunk

    if dataset_name == "pg19":
        try:
            return _load_pg19_from_hf(split=split, sample_index=sample_index)
        except Exception as hf_exc:  # noqa: BLE001
            if pg19_local_path:
                return _load_pg19_from_local(pg19_local_path=pg19_local_path, sample_index=sample_index)
            raise RuntimeError(
                "Failed to load PG-19 from Hugging Face and no --pg19_local_path was provided. "
                f"Root cause: {hf_exc}"
            ) from hf_exc

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _check_inputs(
    seq_len: int,
    layer_compression_ratio: float,
    window_size: int,
    kernel_size: int,
) -> None:
    if not (0.0 < layer_compression_ratio <= 1.0):
        raise ValueError("layer_compression_ratio must be in (0, 1].")
    if window_size < 1:
        raise ValueError("window_size must be >= 1.")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd positive integer.")
    if seq_len <= window_size:
        raise ValueError("Prompt length must be larger than window_size for SnapKV.")


def _build_layerwise_ratios(
    num_layers: int,
    ratio_const: float | None,
    ratio_front: float,
    ratio_back: float,
) -> list[float]:
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1.")

    def _valid_ratio(v: float) -> bool:
        return 0.0 < v <= 1.0

    if ratio_const is not None:
        if not _valid_ratio(ratio_const):
            raise ValueError("compression_ratio must be in (0, 1].")
        return [ratio_const for _ in range(num_layers)]

    if not _valid_ratio(ratio_front) or not _valid_ratio(ratio_back):
        raise ValueError("compression_ratio_front and compression_ratio_back must be in (0, 1].")

    if num_layers == 1:
        return [ratio_back]

    ratios: list[float] = []
    for i in range(num_layers):
        t = i / (num_layers - 1)
        ratios.append(ratio_front + (ratio_back - ratio_front) * t)
    return ratios


def _compute_keep_total(seq_len: int, compression_ratio: float, window_size: int) -> int:
    keep_total = int(seq_len * compression_ratio)
    keep_total = max(1, min(seq_len, keep_total))
    return max(window_size, keep_total)


def _select_diverse_topk(scores: torch.Tensor, k: int, min_gap: int) -> torch.Tensor:
    if scores.dim() != 1:
        raise ValueError("scores must be a 1D tensor.")
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)

    ranked = torch.argsort(scores, descending=True)
    if min_gap <= 1:
        return torch.sort(ranked[:k]).values

    selected: list[int] = []
    ranked_list = ranked.tolist()

    for idx in ranked_list:
        if all(abs(idx - prev) >= min_gap for prev in selected):
            selected.append(idx)
            if len(selected) == k:
                break

    if len(selected) < k:
        selected_set = set(selected)
        for idx in ranked_list:
            if idx in selected_set:
                continue
            selected.append(idx)
            selected_set.add(idx)
            if len(selected) == k:
                break

    selected = sorted(selected[:k])
    return torch.tensor(selected, device=scores.device, dtype=torch.long)


def _snapkv_select_indices(
    layer_attn: torch.Tensor,
    layer_compression_ratio: float,
    window_size: int,
    kernel_size: int,
    min_keep_gap: int,
    target_keep_total: int | None = None,
) -> torch.Tensor:
    # layer_attn: [1, num_heads, q_len, k_len]
    _, _, q_len, k_len = layer_attn.shape
    _check_inputs(k_len, layer_compression_ratio, window_size, kernel_size)

    prefix_len = k_len - window_size
    keep_total_layer = _compute_keep_total(k_len, layer_compression_ratio, window_size)
    if target_keep_total is None:
        keep_total_target = keep_total_layer
    else:
        keep_total_target = max(window_size, min(k_len, target_keep_total))

    keep_prefix_layer = max(0, min(prefix_len, keep_total_layer - window_size))
    keep_prefix_target = max(0, min(prefix_len, keep_total_target - window_size))

    if keep_prefix_target == 0:
        return torch.arange(prefix_len, k_len, device=layer_attn.device)

    # Use attentions from the last window queries to prefix keys.
    score = layer_attn[:, :, q_len - window_size : q_len, :prefix_len]
    score = score.mean(dim=2)  # [1, num_heads, prefix_len]

    # Smooth scores with local max-pooling.
    pooled = F.max_pool1d(score, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    # Merge heads and pick diverse TopK from prefix.
    merged = pooled.mean(dim=1)[0]  # [prefix_len]
    topk = _select_diverse_topk(merged, k=keep_prefix_layer, min_gap=min_keep_gap)

    if topk.numel() > keep_prefix_target:
        topk_scores = merged.index_select(0, topk)
        chosen = torch.topk(topk_scores, k=keep_prefix_target, largest=True, sorted=False).indices
        topk = topk.index_select(0, chosen)

    if topk.numel() < keep_prefix_target:
        ranked = torch.argsort(merged, descending=True)
        selected = set(topk.tolist())
        fill: list[int] = []
        needed = keep_prefix_target - topk.numel()
        for idx in ranked.tolist():
            if idx in selected:
                continue
            fill.append(idx)
            if len(fill) == needed:
                break
        if fill:
            fill_tensor = torch.tensor(fill, device=topk.device, dtype=torch.long)
            topk = torch.cat([topk, fill_tensor], dim=0)

    topk = torch.sort(topk).values

    keep_window = torch.arange(prefix_len, k_len, device=layer_attn.device)
    return torch.cat([topk, keep_window], dim=0)


def _compress_past_key_values_snapkv(
    past_key_values,
    attentions: tuple[torch.Tensor, ...],
    layerwise_ratios: list[float],
    window_size: int,
    kernel_size: int,
    min_keep_gap: int,
    target_keep_total: int,
):
    compressed = DynamicCache()
    for layer_idx, (layer_cache, attn) in enumerate(zip(past_key_values, attentions)):
        if attn is None:
            raise ValueError(f"Layer {layer_idx} attention is None; set output_attentions=True.")
        if not isinstance(layer_cache, tuple) or len(layer_cache) < 2:
            raise ValueError(f"Unexpected cache format at layer {layer_idx}: {type(layer_cache)}")
        if layer_idx >= len(layerwise_ratios):
            raise ValueError("layerwise_ratios is shorter than the number of layers.")

        layer_ratio = layerwise_ratios[layer_idx]
        k, v = layer_cache[0], layer_cache[1]

        keep_idx = _snapkv_select_indices(
            layer_attn=attn,
            layer_compression_ratio=layer_ratio,
            window_size=window_size,
            kernel_size=kernel_size,
            min_keep_gap=min_keep_gap,
            target_keep_total=target_keep_total,
        )
        # k, v shape: [1, num_heads, seq_len, head_dim]
        k_new = k.index_select(dim=2, index=keep_idx)
        v_new = v.index_select(dim=2, index=keep_idx)
        compressed.update(k_new, v_new, layer_idx=layer_idx)
    return compressed


def compute_perplexity_dense_like(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    stride: int,
    max_length: int,
    device: torch.device,
) -> float:
    seq_len = input_ids.size(1)
    nll_sum = 0.0
    n_tokens = 0
    prev_end = 0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        window_ids = input_ids[:, begin:end].to(device)
        target_ids = window_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_ids=window_ids, labels=target_ids)
            neg_log_likelihood = outputs.loss

        valid_tokens = (target_ids != -100).sum().item()
        num_loss_tokens = valid_tokens - target_ids.size(0)
        if num_loss_tokens > 0:
            nll_sum += float(neg_log_likelihood) * num_loss_tokens
            n_tokens += num_loss_tokens

        prev_end = end
        if end == seq_len:
            break

    if n_tokens == 0:
        raise ValueError("Not enough tokens to compute perplexity.")
    return math.exp(nll_sum / n_tokens)


def measure_speed_snapkv(
    model: AutoModelForCausalLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    compression_ratio: float | None,
    compression_ratio_front: float,
    compression_ratio_back: float,
    window_size: int,
    kernel_size: int,
    min_keep_gap: int,
) -> tuple[dict[str, float], list[float], int]:
    with torch.no_grad():
        attention_mask = torch.ones_like(prompt_ids, device=device)

        sync_if_needed(device)
        t0 = time.perf_counter()
        prefill = model(
            input_ids=prompt_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_attentions=True,
            return_dict=True,
        )
        if prefill.attentions is None or len(prefill.attentions) == 0:
            raise RuntimeError(
                "No attentions were returned. SnapKV needs attention maps. "
                "Please run with attn_implementation='eager'."
            )

        layerwise_ratios = _build_layerwise_ratios(
            num_layers=len(prefill.attentions),
            ratio_const=compression_ratio,
            ratio_front=compression_ratio_front,
            ratio_back=compression_ratio_back,
        )
        max_layer_ratio = max(layerwise_ratios)
        prompt_len = int(prompt_ids.size(1))
        target_keep_total = _compute_keep_total(
            seq_len=prompt_len,
            compression_ratio=max_layer_ratio,
            window_size=window_size,
        )
        compressed_cache = _compress_past_key_values_snapkv(
            past_key_values=prefill.past_key_values,
            attentions=prefill.attentions,
            layerwise_ratios=layerwise_ratios,
            window_size=window_size,
            kernel_size=kernel_size,
            min_keep_gap=min_keep_gap,
            target_keep_total=target_keep_total,
        )
        first_token = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        sync_if_needed(device)
        ttft = time.perf_counter() - t0

        decode_times: list[float] = []
        next_token = first_token
        cache = compressed_cache
        for _ in range(max_new_tokens - 1):
            sync_if_needed(device)
            step_start = time.perf_counter()
            outputs = model(
                input_ids=next_token,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            sync_if_needed(device)
            decode_times.append(time.perf_counter() - step_start)
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cache = outputs.past_key_values

    decode_total = sum(decode_times)
    tpot = decode_total / max(1, max_new_tokens - 1)
    total_time = ttft + decode_total
    throughput = max_new_tokens / total_time if total_time > 0 else 0.0
    return (
        {
            "ttft_sec": ttft,
            "tpot_sec": tpot,
            "throughput_tok_per_sec": throughput,
            "decode_total_sec": decode_total,
        },
        layerwise_ratios,
        target_keep_total,
    )


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=dtype,
        attn_implementation="eager",
    ).to(device)
    model.eval()

    text = load_text_sample(
        dataset_name=args.dataset,
        split=args.split,
        sample_index=args.sample_index,
        pg19_local_path=args.pg19_local_path,
    )
    token_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]

    max_len = get_model_max_length(model, args.max_length)
    eval_token_budget = min(args.max_eval_tokens, token_ids.numel())
    if eval_token_budget < 16:
        raise ValueError("Tokenized text is too short for evaluation.")

    ppl_ids = token_ids[:eval_token_budget].unsqueeze(0)
    ppl = compute_perplexity_dense_like(
        model=model,
        input_ids=ppl_ids,
        stride=min(args.stride, max_len),
        max_length=max_len,
        device=device,
    )

    if token_ids.numel() < args.max_context_tokens + 1:
        raise ValueError("Text too short for speed benchmark context.")
    prompt_ids = token_ids[: args.max_context_tokens].unsqueeze(0).to(device)
    speed, layerwise_ratios, target_keep_total = measure_speed_snapkv(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        device=device,
        compression_ratio=args.compression_ratio,
        compression_ratio_front=args.compression_ratio_front,
        compression_ratio_back=args.compression_ratio_back,
        window_size=args.window_size,
        kernel_size=args.kernel_size,
        min_keep_gap=args.min_keep_gap,
    )

    ratio_mode = "fixed" if args.compression_ratio is not None else "layerwise_linear"
    row = {
        "method": "snapkv_layerwise_diverse",
        "model_id": args.model_id,
        "dataset": args.dataset,
        "split": args.split,
        "sample_index": args.sample_index,
        "max_eval_tokens": eval_token_budget,
        "max_context_tokens": args.max_context_tokens,
        "max_new_tokens": args.max_new_tokens,
        "compression_ratio_mode": ratio_mode,
        "compression_ratio": args.compression_ratio if args.compression_ratio is not None else "",
        "compression_ratio_front": args.compression_ratio_front,
        "compression_ratio_back": args.compression_ratio_back,
        "layer_ratio_first": f"{layerwise_ratios[0]:.6f}",
        "layer_ratio_last": f"{layerwise_ratios[-1]:.6f}",
        "effective_compression_ratio": f"{(target_keep_total / args.max_context_tokens):.6f}",
        "window_size": args.window_size,
        "kernel_size": args.kernel_size,
        "min_keep_gap": args.min_keep_gap,
        "ppl": f"{ppl:.6f}",
        "ttft_sec": f"{speed['ttft_sec']:.6f}",
        "tpot_sec": f"{speed['tpot_sec']:.6f}",
        "throughput_tok_per_sec": f"{speed['throughput_tok_per_sec']:.6f}",
        "device": str(device),
    }

    output_path = Path(args.output_csv)
    append_csv(output_path, row)
    print(f"[snapkv_layerdiv] metrics written to {output_path}")
    print(row)


if __name__ == "__main__":
    main()
