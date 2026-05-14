from __future__ import annotations

import argparse
from pathlib import Path

from methods import METHODS
from utils.dataset_loader import load_text
from utils.metrics import compute_ppl, measure_speed
from utils.model_loader import get_device, load_model_and_tokenizer
from utils.result_io import append_summary_csv, save_json_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified KV cache compression evaluation entry.")
    parser.add_argument("--method", choices=sorted(METHODS.keys()), required=True)
    parser.add_argument("--model", default="EleutherAI/pythia-70m")
    parser.add_argument("--dataset", choices=["wikitext", "pg19", "custom"], default="wikitext")
    parser.add_argument(
        "--dataset_label",
        default=None,
        help="Label written to result files. Useful when --dataset custom uses a local WikiText/PG-19 sample.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--local_data_path", type=str, default=None)
    parser.add_argument("--tokens", type=int, default=512, help="Tokens used for PPL evaluation.")
    parser.add_argument("--prompt_tokens", type=int, default=None, help="Prompt length for speed evaluation.")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=0, help="Latency repeat index written to results.")
    parser.add_argument("--skip_ppl", action="store_true", help="Skip PPL for repeated speed-only runs.")
    parser.add_argument("--experiment", default="manual", help="Tag such as main, length_sweep, budget_sweep, or smoke.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", help="auto, float16, bfloat16, or float32.")

    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--min_budget", type=int, default=32)
    parser.add_argument("--sink_size", type=int, default=4)
    parser.add_argument("--recent_size", type=int, default=64)
    parser.add_argument("--observation_window", type=int, default=64)
    parser.add_argument("--pooling", choices=["avg", "max", "none"], default="avg")
    parser.add_argument("--kernel_size", type=int, default=5)
    parser.add_argument("--budget_mode", choices=["pyramid", "uniform"], default="pyramid")
    parser.add_argument("--pyramid_front_ratio", type=float, default=0.5)
    parser.add_argument("--pyramid_back_ratio", type=float, default=1.0)
    parser.add_argument("--warmup_tokens", type=int, default=512)
    parser.add_argument("--compress_interval", type=int, default=128)

    parser.add_argument("--output_dir", default="results/raw_json")
    parser.add_argument("--summary_csv", default="results/summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.prompt_tokens is None:
        args.prompt_tokens = args.tokens
    dataset_label = args.dataset_label or args.dataset
    device = get_device(args.device)
    method = METHODS[args.method](args)

    model, tokenizer = load_model_and_tokenizer(args.model, device=device, dtype_arg=args.dtype)
    text = load_text(args.dataset, args.split, args.sample_index, args.local_data_path)
    token_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if token_ids.size(1) < max(args.tokens, args.prompt_tokens) + 1:
        raise ValueError(
            f"Dataset sample is too short: got {token_ids.size(1)} tokens, "
            f"need at least {max(args.tokens, args.prompt_tokens) + 1}."
        )

    ppl = None
    ppl_avg_cache_length = None
    if not args.skip_ppl:
        ppl, ppl_avg_cache_length = compute_ppl(
            model=model,
            input_ids=token_ids,
            method=method,
            device=device,
            max_tokens=args.tokens,
        )
    speed = measure_speed(
        model=model,
        prompt_ids=token_ids[:, : args.prompt_tokens],
        method=method,
        device=device,
        max_new_tokens=args.max_new_tokens,
    )

    result = {
        "method": args.method,
        "experiment": args.experiment,
        "model": args.model,
        "dataset": dataset_label,
        "dataset_source": args.dataset,
        "local_data_path": args.local_data_path or "",
        "split": args.split,
        "sample_index": args.sample_index,
        "tokens": args.tokens,
        "prompt_tokens": args.prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "budget": args.budget if args.method != "dense" else "",
        "repeat": args.repeat,
        "device": str(device),
        "ppl": ppl,
        "ppl_avg_cache_length": ppl_avg_cache_length,
        **speed,
        "method_config": method.config_dict(),
    }

    json_path = save_json_result(result, Path(args.output_dir))
    append_summary_csv(result, Path(args.summary_csv))
    print(f"Saved JSON result to {json_path}")
    print(f"Updated summary CSV at {args.summary_csv}")
    print(result)


if __name__ == "__main__":
    main()
