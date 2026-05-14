from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


GROUP_KEYS = ["experiment", "method", "dataset", "tokens", "budget"]
MEAN_FIELDS = [
    "ttft_ms",
    "tpot_ms",
    "throughput_tok_s",
    "peak_cuda_memory_mb",
    "kv_cache_ratio",
    "avg_cache_length",
    "decode_total_ms",
    "estimated_cache_flops",
]
FIRST_FIELDS = [
    "model",
    "split",
    "sample_index",
    "prompt_tokens",
    "max_new_tokens",
    "device",
    "ppl",
    "ppl_avg_cache_length",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize raw JSON results into a paper-ready CSV.")
    parser.add_argument("--input", default="results/raw_json")
    parser.add_argument("--output", default="results/summary.csv")
    return parser.parse_args()


def load_rows(input_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(input_dir.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["_source"] = path.name
        rows.append(row)
    return rows


def as_float(value) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def first_present(rows: list[dict], field: str):
    for row in rows:
        value = row.get(field)
        if value not in ("", None):
            return value
    return ""


def summarize_group(rows: list[dict]) -> dict:
    out = {key: rows[0].get(key, "") for key in GROUP_KEYS}
    out["num_runs"] = len(rows)
    for field in FIRST_FIELDS:
        out[field] = first_present(rows, field)
    for field in MEAN_FIELDS:
        values = [v for v in (as_float(row.get(field)) for row in rows) if v is not None]
        if not values:
            out[field] = ""
            out[f"{field}_std"] = ""
            continue
        out[field] = mean(values)
        out[f"{field}_std"] = stdev(values) if len(values) > 1 else 0.0
    return out


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.input))
    if not rows:
        raise SystemExit(f"No JSON files found under {args.input}")

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(group_key, "") for group_key in GROUP_KEYS)
        groups[key].append(row)

    summary = [summarize_group(group_rows) for group_rows in groups.values()]
    summary.sort(key=lambda row: (row["experiment"], row["dataset"], int(row["tokens"]), str(row["budget"]), row["method"]))

    fieldnames = []
    for row in summary:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)
    print(f"Wrote {len(summary)} grouped rows to {output}")


if __name__ == "__main__":
    main()
