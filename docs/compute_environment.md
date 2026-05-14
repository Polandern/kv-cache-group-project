# Compute Environment and Reproducibility Settings

Fill this table after running the 4090 experiments.

| Item | Value |
| --- | --- |
| GPU | NVIDIA RTX 4090 |
| GPU memory | TODO |
| CPU | TODO |
| RAM | TODO |
| OS | TODO |
| CUDA version | TODO |
| Python version | TODO |
| PyTorch version | TODO |
| Transformers version | TODO |
| Model | EleutherAI/pythia-70m |
| Datasets | WikiText, PG-19 single sample |
| Precision | fp16 on CUDA, fp32 on CPU fallback |
| Batch size | 1 |
| Input lengths | 256 / 512 / 1024 |
| Budgets | 64 / 128 / 256 |
| Latency repeats | 3 |

Recommended exact setting for the full experiment matrix:

```bash
MODEL=EleutherAI/pythia-70m DEVICE=cuda REPEATS=3 bash run_all.sh
```

For Windows PowerShell smoke testing:

```powershell
$env:MODEL="EleutherAI/pythia-70m"
$env:DEVICE="cuda"
.\scripts\run_smoke.ps1
```
