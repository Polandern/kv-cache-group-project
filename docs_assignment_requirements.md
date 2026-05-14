# Assignment Requirements Summary

Source: `大作业.pptx`

## Personal Part

- Choose and reproduce KV cache or inference acceleration methods.
- Use `EleutherAI/pythia-70m`.
- Use training-free optimization.
- Evaluate on WikiText and PG-19 where possible.
- Report PPL and speed metrics.
- Provide a public GitHub repository with all code and a README.

## Group Part

- Integrate a series of acceleration methods.
- Compare against Dense baseline.
- Report PPL and speed or efficiency metrics, including TTFT, TPOT, throughput, and FLOPs where possible.
- Write an English NeurIPS-style paper with abstract, introduction, method, and experiments.
- Include code or repository links that reproduce the results.
- Clearly state group member division and workload.

## Repository Design Used Here

- `run_eval.py` is the unified scheduler.
- `methods/*.py` contains Dense, StreamingLLM, SnapKV, and PyramidKV implementations.
- `utils/*.py` contains model loading, dataset loading, metrics, and result saving.
- `results/raw_json/` stores raw runs.
- `results/summary.csv` stores the table used for the report.
