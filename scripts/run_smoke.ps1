$ErrorActionPreference = "Stop"
$Model = if ($env:MODEL) { $env:MODEL } else { "EleutherAI/pythia-70m" }
$Device = if ($env:DEVICE) { $env:DEVICE } else { "cuda" }

foreach ($Method in @("dense", "pyramidkv")) {
  python run_eval.py `
    --experiment smoke `
    --method $Method `
    --model $Model `
    --dataset wikitext `
    --tokens 512 `
    --prompt_tokens 512 `
    --budget 128 `
    --device $Device
}

python scripts/summarize_results.py --input results/raw_json --output results/summary.csv
