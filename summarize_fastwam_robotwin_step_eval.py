#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parent
METRICS_DIR = RESULTS_DIR / "metrics"
DEFAULT_METRIC_DIR = "wormbaby1___fastwam_robotwin_step_010000_metrics"
DEFAULT_SEED_DIR = "stseed-10000"


@dataclass(frozen=True)
class Metric:
    task: str
    eval_mode: str
    succ_num: float
    total_num: float
    succ_rate: float
    file: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize fastwam_robotwin_step success rates by eval mode."
    )
    parser.add_argument(
        "metric_dir",
        nargs="?",
        default=DEFAULT_METRIC_DIR,
        help=(
            "Metric directory name under results/metrics, or an absolute/relative path. "
            f"Default: {DEFAULT_METRIC_DIR}"
        ),
    )
    parser.add_argument(
        "--seed-dir",
        default=DEFAULT_SEED_DIR,
        help=f"Seed subdirectory to read. Default: {DEFAULT_SEED_DIR}",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Optional CSV output path for per-task rows.",
    )
    return parser.parse_args()


def resolve_metric_dir(name: str) -> Path:
    path = Path(name)
    if path.is_dir():
        return path

    direct = METRICS_DIR / name
    if direct.is_dir():
        return direct

    matches = sorted(path for path in METRICS_DIR.iterdir() if path.is_dir() and path.name.endswith(name))
    if not matches:
        raise FileNotFoundError(f"Could not find metric directory {name!r} under {METRICS_DIR}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple metric directories ending with {name!r}: "
            + ", ".join(path.name for path in matches)
        )
    return matches[0]


def load_metrics(metric_dir: Path, seed_dir: str) -> list[Metric]:
    metrics_root = metric_dir / seed_dir / "metrics"
    if not metrics_root.is_dir():
        raise FileNotFoundError(f"Metrics root not found: {metrics_root}")

    rows: list[Metric] = []
    for res_path in sorted(metrics_root.glob("*/*/res.json")):
        data = json.loads(res_path.read_text())
        rows.append(
            Metric(
                task=res_path.parents[1].name,
                eval_mode=res_path.parent.name,
                succ_num=float(data["succ_num"]),
                total_num=float(data["total_num"]),
                succ_rate=float(data["succ_rate"]),
                file=res_path,
            )
        )

    if not rows:
        raise RuntimeError(f"No eval-mode res.json files found under {metrics_root}")
    return rows


def fmt_metric(succ_num: float, total_num: float) -> str:
    succ = int(succ_num) if succ_num.is_integer() else succ_num
    total = int(total_num) if total_num.is_integer() else total_num
    rate = succ_num / total_num if total_num else float("nan")
    return f"{rate * 100:.2f}% ({succ}/{total})"


def write_csv(rows: list[Metric], csv_path: Path) -> None:
    if not csv_path.is_absolute():
        csv_path = Path.cwd() / csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task", "eval_mode", "succ_num", "total_num", "succ_rate", "file"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "task": row.task,
                    "eval_mode": row.eval_mode,
                    "succ_num": row.succ_num,
                    "total_num": row.total_num,
                    "succ_rate": row.succ_rate,
                    "file": row.file,
                }
            )
    print(f"Saved CSV: {csv_path}")


def print_summary(rows: list[Metric], metric_dir: Path, seed_dir: str) -> None:
    eval_modes = sorted({row.eval_mode for row in rows})
    tasks = sorted({row.task for row in rows})

    print(f"Metric dir: {metric_dir}")
    print(f"Seed dir: {seed_dir}")
    print(f"Tasks: {len(tasks)}")
    print()
    print("Overall by eval mode")
    for eval_mode in eval_modes:
        mode_rows = [row for row in rows if row.eval_mode == eval_mode]
        succ_num = sum(row.succ_num for row in mode_rows)
        total_num = sum(row.total_num for row in mode_rows)
        print(f"  {eval_mode}: {fmt_metric(succ_num, total_num)}")

    print()
    print("Per-task accuracy")
    header = ["task", *eval_modes]
    table_rows: list[list[str]] = []
    by_key = {(row.task, row.eval_mode): row for row in rows}
    for task in tasks:
        table_rows.append(
            [
                task,
                *[
                    fmt_metric(row.succ_num, row.total_num) if (row := by_key.get((task, mode))) else "N/A"
                    for mode in eval_modes
                ],
            ]
        )

    widths = [len(name) for name in header]
    for table_row in table_rows:
        widths = [max(width, len(value)) for width, value in zip(widths, table_row)]

    print("  " + "  ".join(value.ljust(width) for value, width in zip(header, widths)))
    print("  " + "  ".join("-" * width for width in widths))
    for table_row in table_rows:
        print("  " + "  ".join(value.ljust(width) for value, width in zip(table_row, widths)))


def main() -> None:
    args = parse_args()
    metric_dir = resolve_metric_dir(args.metric_dir)
    rows = load_metrics(metric_dir, args.seed_dir)
    print_summary(rows, metric_dir, args.seed_dir)
    if args.csv:
        write_csv(rows, args.csv)


if __name__ == "__main__":
    main()
