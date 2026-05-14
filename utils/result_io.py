from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def save_json_result(result: dict[str, Any], output_dir: str | Path) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    budget = result.get("budget") or "dense"
    filename = (
        f"{timestamp}_{result.get('experiment', 'manual')}_{result['method']}_"
        f"{result['dataset']}_t{result['tokens']}_b{budget}_r{result.get('repeat', 0)}.json"
    )
    path = output / filename
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def append_summary_csv(result: dict[str, Any], csv_path: str | Path) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {
        key: value
        for key, value in result.items()
        if not isinstance(value, (dict, list))
    }
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(flat)
