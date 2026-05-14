$ErrorActionPreference = "Stop"
$Model = if ($env:MODEL) { $env:MODEL } else { "EleutherAI/pythia-70m" }
$Device = if ($env:DEVICE) { $env:DEVICE } else { "cuda" }
$Repeats = if ($env:REPEATS) { [int]$env:REPEATS } else { 3 }

foreach ($Dataset in @("wikitext", "pg19")) {
  foreach ($Method in @("dense", "streamingllm", "snapkv", "pyramidkv")) {
    for ($Repeat = 0; $Repeat -lt $Repeats; $Repeat++) {
      $Args = @(
        "run_eval.py", "--experiment", "main", "--method", $Method,
        "--model", $Model, "--dataset", $Dataset,
        "--tokens", "512", "--prompt_tokens", "512",
        "--repeat", "$Repeat", "--device", $Device
      )
      if ($Method -ne "dense") { $Args += @("--budget", "128") }
      if ($Repeat -ne 0) { $Args += "--skip_ppl" }
      python @Args
    }
  }
}

python scripts/summarize_results.py --input results/raw_json --output results/summary.csv
