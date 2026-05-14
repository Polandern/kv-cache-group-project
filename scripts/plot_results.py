from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot paper figures from summary.csv.")
    parser.add_argument("--input", default="results/summary.csv")
    parser.add_argument("--output", default="results/figures")
    return parser.parse_args()


def as_float(value) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_budget_tradeoff(rows: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt

    data = [row for row in rows if row.get("experiment") == "budget_sweep" and row.get("dataset") == "wikitext"]
    if not data:
        return
    methods = sorted({row["method"] for row in data})
    plt.figure(figsize=(7, 4.5))
    for method in methods:
        points = []
        for row in data:
            if row["method"] != method:
                continue
            x = as_float(row.get("kv_cache_ratio"))
            y = as_float(row.get("ppl"))
            if x is not None and y is not None:
                points.append((x, y))
        if points:
            points.sort()
            plt.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=method)
    plt.xlabel("KV cache ratio")
    plt.ylabel("PPL")
    plt.title("PPL vs. KV Budget on WikiText")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "figure1_ppl_vs_kv_budget.png", dpi=200)
    plt.close()


def plot_length_scaling(rows: list[dict], output: Path, metric: str, ylabel: str, filename: str) -> None:
    import matplotlib.pyplot as plt

    data = [row for row in rows if row.get("experiment") == "length_sweep" and row.get("dataset") == "wikitext"]
    if not data:
        return
    methods = sorted({row["method"] for row in data})
    plt.figure(figsize=(7, 4.5))
    for method in methods:
        points = []
        for row in data:
            if row["method"] != method:
                continue
            x = as_float(row.get("tokens"))
            y = as_float(row.get(metric))
            if x is not None and y is not None:
                points.append((x, y))
        if points:
            points.sort()
            plt.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=method)
    plt.xlabel("Input tokens")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} vs. Input Length on WikiText")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / filename, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(args.input))
    try:
        plot_budget_tradeoff(rows, output)
        plot_length_scaling(rows, output, "throughput_tok_s", "Throughput (tok/s)", "figure2_throughput_vs_length.png")
        plot_length_scaling(rows, output, "tpot_ms", "TPOT (ms)", "figure2_tpot_vs_length.png")
        plot_length_scaling(rows, output, "peak_cuda_memory_mb", "Peak CUDA memory (MB)", "figure2_memory_vs_length.png")
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required for plotting. Install it with `pip install matplotlib`.") from exc
    print(f"Wrote figures to {output}")


if __name__ == "__main__":
    main()
