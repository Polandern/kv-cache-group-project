# KV Cache Group Project

This repository is the group project codebase for **Efficient Language Model Inference**. It integrates four evaluation methods under one entry:

```text
dense
streamingllm
snapkv
pyramidkv
```

`pyramidkv` is the improved PyramidKV implementation from `original_impls/improve_pyramidkv.py`, adapted into `methods/pyramidkv.py`. If we later need to compare against unmodified reproduction baselines, those original reproduction settings can be added as configs or separate reference scripts after the three pre-improvement files are available.

The design rule remains:

```text
run_eval.py is the scheduler.
methods/*.py contains algorithm implementations.
utils/*.py contains model/data/metrics/result utilities.
scripts/*.py and scripts/*.ps1 run paper experiments.
```

## Method Notes

- `dense`: Hugging Face dense KV cache baseline, no compression.
- `streamingllm`: attention-sink + recent-window compression adapted from `original_impls/evaluate_streamingllm.py`. It keeps the first `sink_size` KV tokens and the latest `budget - sink_size` window tokens.
- `snapkv`: integrated SnapKV-style attention-score selection.
- `pyramidkv`: improved PyramidKV using layer-wise budgets, sink/recent/landmark retention, RoPE-safe layer budgets, warmup, and block-wise compression.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Unified Entry

Example:

```bash
python run_eval.py \
  --method pyramidkv \
  --model EleutherAI/pythia-70m \
  --dataset wikitext \
  --tokens 512 \
  --budget 128 \
  --warmup_tokens 512 \
  --compress_interval 128 \
  --device cuda
```

Useful options:

```text
--method dense|streamingllm|snapkv|pyramidkv
--dataset wikitext|pg19|custom
--dataset_label wikitext|pg19
--tokens 256|512|1024
--budget 64|128|256
--repeat 0
--skip_ppl
--experiment main|length_sweep|budget_sweep|smoke
```

Repeated latency runs should use `--skip_ppl` after the first repeat, so PPL is measured once and TTFT/TPOT/throughput are averaged across repeats by `scripts/summarize_results.py`.

For offline servers, use local text files with `--dataset custom` and preserve the paper-facing dataset name with `--dataset_label`:

```bash
python run_eval.py \
  --experiment main \
  --method streamingllm \
  --model /group-KV/hf_assets/models/pythia-70m \
  --dataset custom \
  --dataset_label wikitext \
  --local_data_path /group-KV/hf_assets/data/wikitext_sample.txt \
  --tokens 512 \
  --budget 128 \
  --device cuda
```

## Recommended Execution Order on RTX 4090

### 1. Smoke Check

Run the smallest sanity check first:

```powershell
.\scripts\run_smoke.ps1
```

This runs:

```text
dense + pyramidkv
wikitext
tokens=512
budget=128
```

### 2. Main Table

```powershell
.\scripts\run_main_table.ps1
```

This targets Table 1:

| Method | Dataset | Tokens | Budget | PPL | TTFT ↓ | TPOT ↓ | Throughput ↑ | Peak Mem ↓ | KV Ratio ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | wikitext | 512 | - | TODO | TODO | TODO | TODO | TODO | TODO |
| streamingllm | wikitext | 512 | 128 | TODO | TODO | TODO | TODO | TODO | TODO |
| snapkv | wikitext | 512 | 128 | TODO | TODO | TODO | TODO | TODO | TODO |
| pyramidkv | wikitext | 512 | 128 | TODO | TODO | TODO | TODO | TODO | TODO |

The same methods should also be run on `pg19`.

### 3. Full Experiment Matrix

On Git Bash or WSL:

```bash
MODEL=EleutherAI/pythia-70m DEVICE=cuda REPEATS=3 bash run_all.sh
```

`run_all.sh` runs:

- Main results: Dense + StreamingLLM + SnapKV + improved PyramidKV
- Datasets: WikiText and PG-19 single sample
- Length sweep: 256 / 512 / 1024 tokens
- Budget sweep: 64 / 128 / 256 for compressed methods

## Output

Raw result files:

```text
results/raw_json/*.json
```

Grouped summary:

```bash
python scripts/summarize_results.py --input results/raw_json --output results/summary.csv
```

Figures:

```bash
python scripts/plot_results.py --input results/summary.csv --output results/figures
```

Expected figure files:

```text
results/figures/figure1_ppl_vs_kv_budget.png
results/figures/figure2_throughput_vs_length.png
results/figures/figure2_tpot_vs_length.png
results/figures/figure2_memory_vs_length.png
```

## 4090 Results

The committed `results/` directory contains the final RTX 4090 runs used for the report:

```text
results/summary.csv
results/raw_json/*.json
results/figures/*.png
```

Main-table setting:

```text
Model: EleutherAI/pythia-70m
Datasets: WikiText local sample, PG-19 local sample
Tokens: 512
Budget: 128 for compressed methods
Batch size: 1
Latency repeats: 3
Device: NVIDIA RTX 4090
```

Main results:

| Dataset | Method | PPL | TTFT ms ↓ | TPOT ms ↓ | Throughput ↑ | KV Ratio ↓ | Peak Mem MB ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wikitext | dense | 42.06 | 10.58 | 5.69 | 173.42 | 1.000 | 248.62 |
| wikitext | streamingllm | 245.40 | 10.96 | 6.06 | 163.10 | 0.223 | 243.24 |
| wikitext | snapkv | 244.67 | 12.61 | 7.62 | 130.04 | 0.223 | 274.47 |
| wikitext | pyramidkv | 42.06 | 11.85 | 5.75 | 171.40 | 0.277 | 242.12 |
| pg19 | dense | 41.10 | 10.84 | 5.73 | 172.53 | 1.000 | 248.62 |
| pg19 | streamingllm | 189.30 | 10.99 | 6.09 | 162.49 | 0.223 | 243.24 |
| pg19 | snapkv | 187.11 | 12.65 | 7.57 | 130.97 | 0.223 | 274.47 |
| pg19 | pyramidkv | 41.10 | 11.83 | 5.75 | 171.44 | 0.277 | 242.12 |

Observed trends:

- Improved PyramidKV keeps PPL close to Dense while reducing KV ratio to about 0.277.
- StreamingLLM and SnapKV compress more aggressively, but PPL degrades substantially under the same budget.
- SnapKV has the highest TPOT because attention-score selection introduces additional overhead.
- End-to-end speedups are limited at this scale, so the report should discuss engineering overhead and quality-efficiency trade-offs rather than claiming universal acceleration.

## Paper Mapping

Use the outputs as follows:

| Paper item | Source |
| --- | --- |
| Table 1: Main results on WikiText and PG-19 | `summary.csv`, `experiment=main` |
| Figure 1: PPL vs KV budget | `experiment=budget_sweep` |
| Figure 2: Throughput / TPOT / memory vs input length | `experiment=length_sweep` |
| Table 3: Compute environment | `docs/compute_environment.md` |

If we add comparisons with original, non-improved reproductions later, they should be introduced clearly as reproduction baselines, not as extra improved methods in `methods/`.

## Paper

The NeurIPS-style report is in:

```text
paper/main.tex
paper/references.bib
paper/neurips_2025.sty
paper/main.pdf
```

To rebuild the PDF:

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Project Structure

```text
kv-cache-group-project/
├── README.md
├── requirements.txt
├── run_eval.py
├── run_all.sh
├── methods/
│   ├── dense.py
│   ├── streamingllm.py
│   ├── snapkv.py
│   └── pyramidkv.py
├── utils/
│   ├── model_loader.py
│   ├── dataset_loader.py
│   ├── metrics.py
│   └── result_io.py
├── configs/
├── results/
│   ├── raw_json/
│   ├── figures/
│   └── summary.csv
├── scripts/
│   ├── summarize_results.py
│   ├── plot_results.py
│   ├── run_smoke.ps1
│   └── run_main_table.ps1
├── docs/
│   └── compute_environment.md
├── original_impls/
│   ├── evaluate_streamingllm.py
│   ├── run_snapkv_layerdiv.py
│   └── improve_pyramidkv.py
└── paper/
```

## Group Division

Fill before submission:

| Member | Responsibility | Workload |
| --- | --- | --- |
| TODO | Dense baseline / metrics | TODO |
| TODO | StreamingLLM | TODO |
| TODO | SnapKV | TODO |
| TODO | Improved PyramidKV | TODO |
| TODO | Paper / experiments | TODO |
