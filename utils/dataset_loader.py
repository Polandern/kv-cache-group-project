from __future__ import annotations

import json
from pathlib import Path


def _record_text(record: dict) -> str | None:
    for key in ("text", "book_text"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _load_local_text(path_arg: str) -> str:
    path = Path(path_arg).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Local data path not found: {path}")
    if path.is_dir():
        files = sorted(path.rglob("*.txt")) + sorted(path.rglob("*.raw"))
        text = "\n\n".join(p.read_text(encoding="utf-8", errors="ignore").strip() for p in files)
    elif path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        text = _record_text(obj)
                        if text:
                            rows.append(text)
        text = "\n\n".join(rows)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        raise ValueError(f"No usable text found in {path}")
    return text


def load_text(dataset: str, split: str, sample_index: int = 0, local_path: str | None = None) -> str:
    from datasets import load_dataset

    if local_path:
        return _load_local_text(local_path)

    if dataset == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        lines = [line.strip() for line in ds["text"] if line and line.strip()]
        if not lines:
            raise ValueError("WikiText split has no non-empty text.")
        start = sample_index % len(lines)
        return "\n\n".join(lines[start : min(start + 400, len(lines))])

    if dataset == "pg19":
        errors = []
        for dataset_id in ("pg19", "deepmind/pg19"):
            try:
                ds = load_dataset(dataset_id, split=split)
                sample = ds[sample_index % len(ds)]
                text = _record_text(sample)
                if text:
                    return text
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{dataset_id}: {exc}")
        raise RuntimeError("Failed to load PG-19: " + " ; ".join(errors))

    if dataset == "custom":
        raise ValueError("--local_data_path is required when --dataset custom.")
    raise ValueError(f"Unsupported dataset: {dataset}")
