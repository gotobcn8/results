#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parent
DEFAULT_ROOTS = [
    RESULTS_DIR / "metrics",
    RESULTS_DIR / "raw",
]
OUTPUT_CSV = RESULTS_DIR / "metrics_summary.csv"


def find_metric_files(search_root: Path) -> list[Path]:
    if not search_root.exists():
        return []
    return sorted(search_root.glob("**/metrics/*/res.json"))


def infer_dataset_name(metric_file: Path) -> str:
    parts = metric_file.parts
    if "metrics" in parts:
        metrics_index = parts.index("metrics")
        if metrics_index >= 2:
            return parts[metrics_index - 2]
    return metric_file.parents[3].name


def load_rows(metric_files: list[Path]) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    for metric_file in metric_files:
        data = json.loads(metric_file.read_text())
        rows.append(
            {
                "dataset": infer_dataset_name(metric_file),
                "task": metric_file.parent.name,
                "succ_num": float(data["succ_num"]),
                "total_num": float(data["total_num"]),
                "succ_rate": float(data["succ_rate"]),
                "file": str(metric_file),
            }
        )
    return rows


def write_csv(rows: list[dict[str, str | float]]) -> None:
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset", "task", "succ_num", "total_num", "succ_rate", "file"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    metric_files: list[Path] = []
    used_root: Path | None = None
    for root in DEFAULT_ROOTS:
        metric_files = find_metric_files(root)
        if metric_files:
            used_root = root
            break

    if not metric_files or used_root is None:
        raise RuntimeError("No metrics files found under results/metrics or results/raw")

    rows = load_rows(metric_files)
    write_csv(rows)

    print(f"Read metric files: {len(metric_files)}")
    print(f"Using root: {used_root}")
    print(f"Saved summary csv: {OUTPUT_CSV}")
    print()

    for row in rows:
        print(
            f"{row['dataset']} | {row['task']} | "
            f"{row['succ_rate']:.4f} ({int(row['succ_num'])}/{int(row['total_num'])})"
        )


if __name__ == "__main__":
    main()
