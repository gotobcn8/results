#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parent
METRICS_DIR = RESULTS_DIR / "metrics"
DEFAULT_SEED_DIR = "stseed-10000"

MPL_CONFIG_DIR = RESULTS_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


Metric = dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare any two folders under results/metrics and render a task-level "
            "success-rate table image."
        )
    )
    parser.add_argument("metric_dir_a", help="First folder name under results/metrics")
    parser.add_argument("metric_dir_b", help="Second folder name under results/metrics")
    parser.add_argument(
        "--seed-dir",
        default=DEFAULT_SEED_DIR,
        help=f"Seed subdirectory to read. Default: {DEFAULT_SEED_DIR}",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output PNG path. Default: results/<dir_a>__vs__<dir_b>.png",
    )
    return parser.parse_args()


def resolve_metric_dir(name: str) -> Path:
    direct = METRICS_DIR / name
    if direct.is_dir():
        return direct

    matches = sorted(path for path in METRICS_DIR.iterdir() if path.is_dir() and path.name.endswith(name))
    if not matches:
        raise FileNotFoundError(
            f"Could not find a metrics directory named or ending with {name!r} under {METRICS_DIR}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple metrics directories ending with {name!r}: "
            + ", ".join(path.name for path in matches)
        )
    return matches[0]


def load_task_metrics(metric_dir: Path, seed_dir: str) -> dict[str, Metric]:
    metrics_root = metric_dir / seed_dir / "metrics"
    if not metrics_root.exists():
        raise FileNotFoundError(f"Metrics directory not found: {metrics_root}")

    metrics: dict[str, Metric] = {}
    for res_path in sorted(metrics_root.glob("*/res.json")):
        data = json.loads(res_path.read_text())
        metrics[res_path.parent.name] = {
            "succ_num": float(data["succ_num"]),
            "total_num": float(data["total_num"]),
            "succ_rate": float(data["succ_rate"]),
        }

    if not metrics:
        raise RuntimeError(f"No task res.json files found under {metrics_root}")
    return metrics


def format_metric(metric: Metric | None) -> str:
    if metric is None:
        return "N/A"
    rate = metric["succ_rate"] * 100.0
    return f"{rate:.1f}% ({int(metric['succ_num'])}/{int(metric['total_num'])})"


def format_delta(metric_a: Metric | None, metric_b: Metric | None) -> str:
    if metric_a is None or metric_b is None:
        return "N/A"
    delta = (metric_b["succ_rate"] - metric_a["succ_rate"]) * 100.0
    return f"{delta:+.1f}%"


def total_metric(metrics: dict[str, Metric]) -> Metric:
    succ_num = sum(metric["succ_num"] for metric in metrics.values())
    total_num = sum(metric["total_num"] for metric in metrics.values())
    succ_rate = succ_num / total_num if total_num else math.nan
    return {"succ_num": succ_num, "total_num": total_num, "succ_rate": succ_rate}


def build_table_rows(
    metrics_a: dict[str, Metric],
    metrics_b: dict[str, Metric],
    label_a: str,
    label_b: str,
) -> list[list[str]]:
    tasks = sorted(set(metrics_a) | set(metrics_b))
    rows: list[list[str]] = []
    for task in tasks:
        metric_a = metrics_a.get(task)
        metric_b = metrics_b.get(task)
        rows.append([task, format_metric(metric_a), format_metric(metric_b), format_delta(metric_a, metric_b)])

    total_a = total_metric(metrics_a)
    total_b = total_metric(metrics_b)
    rows.append(["ALL_TASKS_TOTAL", format_metric(total_a), format_metric(total_b), format_delta(total_a, total_b)])

    return rows


def render_table(
    rows: list[list[str]],
    label_a: str,
    label_b: str,
    output_path: Path,
) -> None:
    col_labels = ["Task", label_a, label_b, f"{label_b} - {label_a}"]
    fig_width = max(12.0, 0.13 * max(len(label_a), len(label_b)) + 10.5)
    fig_height = max(4.0, 0.42 * (len(rows) + 1) + 1.2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=180)
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.30, 0.25, 0.25, 0.15],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.55)

    total_row_index = len(rows)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        if row == 0:
            cell.set_facecolor("#dbeafe")
            cell.set_text_props(weight="bold")
        elif row == total_row_index:
            cell.set_facecolor("#e5e7eb")
            cell.set_text_props(weight="bold")
        elif col == 3:
            value = rows[row - 1][col]
            if value.startswith("+"):
                cell.set_facecolor("#dcfce7")
            elif value.startswith("-"):
                cell.set_facecolor("#fee2e2")

    ax.set_title(f"{label_a} vs {label_b}", fontsize=14, weight="bold", pad=18)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def default_output_path(label_a: str, label_b: str) -> Path:
    safe_a = label_a.replace("/", "_")
    safe_b = label_b.replace("/", "_")
    return RESULTS_DIR / f"{safe_a}__vs__{safe_b}.png"


def main() -> None:
    args = parse_args()
    metric_dir_a = resolve_metric_dir(args.metric_dir_a)
    metric_dir_b = resolve_metric_dir(args.metric_dir_b)
    label_a = metric_dir_a.name
    label_b = metric_dir_b.name

    metrics_a = load_task_metrics(metric_dir_a, args.seed_dir)
    metrics_b = load_task_metrics(metric_dir_b, args.seed_dir)
    rows = build_table_rows(metrics_a, metrics_b, label_a, label_b)

    output_path = args.output if args.output else default_output_path(label_a, label_b)
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path

    render_table(rows, label_a, label_b, output_path)
    total_a = total_metric(metrics_a)
    total_b = total_metric(metrics_b)

    print(f"Saved table image: {output_path}")
    print(f"{label_a}: {int(total_a['succ_num'])}/{int(total_a['total_num'])} ({total_a['succ_rate'] * 100:.1f}%)")
    print(f"{label_b}: {int(total_b['succ_num'])}/{int(total_b['total_num'])} ({total_b['succ_rate'] * 100:.1f}%)")


if __name__ == "__main__":
    main()
