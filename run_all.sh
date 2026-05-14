#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-EleutherAI/pythia-70m}"
DEVICE="${DEVICE:-cuda}"
REPEATS="${REPEATS:-3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
DATASETS="${DATASETS:-wikitext pg19}"
MAIN_METHODS="dense streamingllm snapkv pyramidkv"
COMPRESSED_METHODS="streamingllm snapkv pyramidkv"

mkdir -p results/raw_json results/figures

run_one() {
  local experiment="$1"
  local method="$2"
  local dataset="$3"
  local tokens="$4"
  local budget="$5"
  local repeat="$6"
  local skip_ppl="$7"

  local cmd=(
    python run_eval.py
    --experiment "${experiment}"
    --method "${method}"
    --model "${MODEL}"
    --dataset "${dataset}"
    --tokens "${tokens}"
    --prompt_tokens "${tokens}"
    --max_new_tokens "${MAX_NEW_TOKENS}"
    --repeat "${repeat}"
    --device "${DEVICE}"
  )
  if [[ "${method}" != "dense" ]]; then
    cmd+=(--budget "${budget}")
  fi
  if [[ "${skip_ppl}" == "yes" ]]; then
    cmd+=(--skip_ppl)
  fi
  "${cmd[@]}"
}

echo "[0/3] Smoke check: dense + pyramidkv on WikiText."
for method in dense pyramidkv; do
  run_one smoke "${method}" wikitext 512 128 0 no
done

echo "[1/3] Main table: 4 methods x 2 datasets, tokens=512, budget=128, speed repeats=${REPEATS}."
for dataset in ${DATASETS}; do
  for method in ${MAIN_METHODS}; do
    for repeat in $(seq 0 $((REPEATS - 1))); do
      if [[ "${repeat}" == "0" ]]; then
        run_one main "${method}" "${dataset}" 512 128 "${repeat}" no
      else
        run_one main "${method}" "${dataset}" 512 128 "${repeat}" yes
      fi
    done
  done
done

echo "[2/3] Length sweep: tokens=256/512/1024, budget=128."
for dataset in ${DATASETS}; do
  for tokens in 256 512 1024; do
    for method in ${MAIN_METHODS}; do
      run_one length_sweep "${method}" "${dataset}" "${tokens}" 128 0 no
    done
  done
done

echo "[3/3] Budget sweep: compressed methods only, budget=64/128/256."
for dataset in ${DATASETS}; do
  for budget in 64 128 256; do
    for method in ${COMPRESSED_METHODS}; do
      run_one budget_sweep "${method}" "${dataset}" 512 "${budget}" 0 no
    done
  done
done

python scripts/summarize_results.py --input results/raw_json --output results/summary.csv
python scripts/plot_results.py --input results/summary.csv --output results/figures
