#!/usr/bin/env python3

from __future__ import annotations

import json
import os
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent
RAW_DIR = RESULTS_DIR / "metrics"
MODEL_SUFFIXES = {
    "TA": "results_unified_clean16k",
    "VA": "results_unified_clean20k",
}
OUTPUT_PNG = RESULTS_DIR / "lingbot_task_compare.png"
OUTPUT_CSV = RESULTS_DIR / "lingbot_task_compare.csv"

MPL_CONFIG_DIR = RESULTS_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_model_dir(model_suffix: str) -> Path:
    matches = sorted(
        path
        for path in RAW_DIR.iterdir()
        if path.is_dir() and path.name.endswith(model_suffix)
    )
    if not matches:
        raise FileNotFoundError(f"Could not find model directory ending with: {model_suffix}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple model directories for suffix {model_suffix}: "
            + ", ".join(path.name for path in matches)
        )
    return matches[0]


def load_task_metrics(model_dir: Path) -> dict[str, dict[str, float]]:
    metrics_root = model_dir / "stseed-10000" / "metrics"
    if not metrics_root.exists():
        raise FileNotFoundError(f"Metrics directory not found: {metrics_root}")

    metrics: dict[str, dict[str, float]] = {}
    for res_path in sorted(metrics_root.glob("*/res.json")):
        task = res_path.parent.name
        data = json.loads(res_path.read_text())
        metrics[task] = {
            "succ_rate": float(data["succ_rate"]),
            "succ_num": float(data["succ_num"]),
            "total_num": float(data["total_num"]),
        }
    return metrics


def format_model_cell(metric: dict[str, float] | None) -> str:
    if metric is None:
        return "N/A"
    rate = metric["succ_rate"] * 100
    succ_num = int(metric["succ_num"])
    total_num = int(metric["total_num"])
    return f"{rate:.1f}% ({succ_num}/{total_num})"


def write_csv(rows: list[dict[str, str]]) -> None:
    header = ["task", "ta_rate_pct", "va_rate_pct", "delta_pct"]
    lines = [",".join(header)]
    for row in rows:
        lines.append(
            ",".join(
                [
                    row["task"],
                    row["ta_rate_pct"],
                    row["va_rate_pct"],
                    row["delta_pct"],
                ]
            )
        )
    OUTPUT_CSV.write_text("\n".join(lines) + "\n")


def collect_rows() -> tuple[list[str], list[list[str]], list[dict[str, str]], list[float], list[float]]:
    model_dirs = {label: find_model_dir(suffix) for label, suffix in MODEL_SUFFIXES.items()}
    metrics_by_model = {
        label: load_task_metrics(model_dir) for label, model_dir in model_dirs.items()
    }

    tasks = sorted(set().union(*(metrics.keys() for metrics in metrics_by_model.values())))
    table_rows: list[list[str]] = []
    csv_rows: list[dict[str, str]] = []
    ta_values: list[float] = []
    va_values: list[float] = []

    for task in tasks:
        ta_metric = metrics_by_model["TA"].get(task)
        va_metric = metrics_by_model["VA"].get(task)
        ta_rate = ta_metric["succ_rate"] * 100 if ta_metric else float("nan")
        va_rate = va_metric["succ_rate"] * 100 if va_metric else float("nan")
        delta = ta_rate  - va_rate if ta_metric and va_metric else float("nan")
        ta_values.append(ta_rate)
        va_values.append(va_rate)

        table_rows.append(
            [
                task,
                format_model_cell(va_metric),
                format_model_cell(ta_metric),
                f"{delta:+.1f}%" if ta_metric and va_metric else "N/A",
            ]
        )
        csv_rows.append(
            {
                "task": task,
                "ta_rate_pct": f"{ta_rate:.4f}" if ta_metric else "",
                "va_rate_pct": f"{va_rate:.4f}" if va_metric else "",
                "delta_pct": f"{delta:.4f}" if ta_metric and va_metric else "",
            }
        )

    mean_ta = sum(ta_values) / len(ta_values)
    mean_va = sum(va_values) / len(va_values)
    mean_delta = mean_ta - mean_va
    table_rows.append(
        [
            "macro_avg",
            f"{mean_va:.1f}%",
            f"{mean_ta:.1f}%",
            f"{mean_delta:+.1f}%",
        ]
    )
    csv_rows.append(
        {
            "task": "macro_avg",
            "va_rate_pct": f"{mean_va:.4f}",
            "ta_rate_pct": f"{mean_ta:.4f}",
            "delta_pct": f"{mean_delta:.4f}",
        }
    )
    return tasks, table_rows, csv_rows, ta_values, va_values


def render_matplotlib(
    tasks: list[str],
    table_rows: list[list[str]],
    ta_values: list[float],
    va_values: list[float],
) -> None:
    fig = plt.figure(figsize=(14, 9), dpi=180)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.7], hspace=0.28)

    ax_table = fig.add_subplot(grid[0])
    ax_table.axis("off")
    col_labels = ["Task", "VA" , "TA", "TA - VA"]
    table = ax_table.table(
        cellText=table_rows,
        colLabels=col_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.28, 0.24, 0.24, 0.14],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    n_rows = len(table_rows)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#dbeafe")
            cell.set_text_props(weight="bold")
        elif row == n_rows:
            cell.set_facecolor("#e5e7eb")
            cell.set_text_props(weight="bold")
        elif col == 3:
            raw_value = table_rows[row - 1][col]
            if raw_value.startswith("+"):
                cell.set_facecolor("#dcfce7")
            elif raw_value.startswith("-"):
                cell.set_facecolor("#fee2e2")

    ax_bar = fig.add_subplot(grid[1])
    x_positions = list(range(len(tasks)))
    width = 0.36
    ax_bar.bar(
        [x - width / 2 for x in x_positions],
        ta_values,
        width=width,
        label="TA",
        color="#2563eb",
    )
    ax_bar.bar(
        [x + width / 2 for x in x_positions],
        va_values,
        width=width,
        label="VA",
        color="#f97316",
    )
    ax_bar.set_xticks(x_positions)
    ax_bar.set_xticklabels(tasks, rotation=18, ha="right")
    ax_bar.set_ylabel("Success Rate (%)")
    ax_bar.set_ylim(0, max(max(ta_values), max(va_values)) + 15)
    ax_bar.set_title("Task-Level Comparison")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(frameon=False)

    fig.suptitle("ta_lingbot_wan_merged vs va_lingbot_wan_merged", fontsize=16, weight="bold")
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.08, top=0.90, hspace=0.34)
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tasks, table_rows, csv_rows, ta_values, va_values = collect_rows()
    write_csv(csv_rows)
    render_matplotlib(tasks, table_rows, ta_values, va_values)
    print(f"Saved PNG figure to: {OUTPUT_PNG}")
    print(f"Saved csv to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
