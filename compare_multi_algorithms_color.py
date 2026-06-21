#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Optional

RESULTS_DIR = Path(__file__).resolve().parent
RAW_DIR = RESULTS_DIR / "metrics"

# Add as many algorithms as you want here.
# Key: algorithm display name in the table/figure.
# Value: suffix of the corresponding model directory under RAW_DIR.
MODEL_SUFFIXES = {
    "Lingbot-va": "va_lingbot_wan_merged",
    ' + motion':"motiontoken_merged_v3_eval",
    "+ motion + dest": "unified_dest_motion2500",
    # "NewAlg": "your_new_model_dir_suffix",
    # "AnotherAlg": "another_model_dir_suffix",
}

# Optional: choose a baseline algorithm.
# The table will not add extra delta columns; instead, only the macro_avg row
# appends each algorithm's difference from this baseline, e.g. "54.2% (+3.1%)".
# If None, macro_avg cells will show only the mean success rate.
BASELINE_LABEL: Optional[str] = "Lingbot-va"


OUTPUT_PNG = RESULTS_DIR / "lingbot_task_compare_multi.png"
OUTPUT_CSV = RESULTS_DIR / "lingbot_task_compare_multi.csv"

# Soft bar colors. Matplotlib will cycle through this list automatically when
# there are more algorithms than colors.
SOFT_BAR_COLORS = [
    "#8ECAE6",  # soft blue
    "#FFB703",  # warm amber
    "#B8E0D2",  # mint
    "#CDB4DB",  # lavender
    "#F4A261",  # soft orange
    "#A8DADC",  # pale cyan
    "#E9C46A",  # muted yellow
    "#BFD7EA",  # powder blue
    "#F7B2AD",  # soft coral
    "#D4A5A5",  # dusty rose
    "#CDEAC0",  # light green
    "#BDE0FE",  # baby blue
]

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


def safe_mean(values: list[float]) -> float:
    valid_values = [v for v in values if not math.isnan(v)]
    if not valid_values:
        return float("nan")
    return sum(valid_values) / len(valid_values)


def format_macro_cell(label: str, mean_rates: dict[str, float]) -> str:
    mean_rate = mean_rates[label]
    if math.isnan(mean_rate):
        return "N/A"

    if BASELINE_LABEL is None:
        return f"{mean_rate:.1f}%"

    baseline_mean = mean_rates[BASELINE_LABEL]
    if math.isnan(baseline_mean):
        return f"{mean_rate:.1f}%"

    if label == BASELINE_LABEL:
        return f"{mean_rate:.1f}% (baseline)"

    delta = mean_rate - baseline_mean
    return f"{mean_rate:.1f}% ({delta:+.1f}%)"


def collect_rows() -> tuple[list[str], list[str], list[list[str]], list[dict[str, str]], dict[str, list[float]]]:
    labels = list(MODEL_SUFFIXES.keys())
    if not labels:
        raise ValueError("MODEL_SUFFIXES is empty. Please add at least one algorithm.")

    if BASELINE_LABEL is not None and BASELINE_LABEL not in MODEL_SUFFIXES:
        raise ValueError(
            f"BASELINE_LABEL={BASELINE_LABEL!r} is not in MODEL_SUFFIXES. "
            f"Available labels: {labels}"
        )

    model_dirs = {label: find_model_dir(suffix) for label, suffix in MODEL_SUFFIXES.items()}
    metrics_by_model = {
        label: load_task_metrics(model_dir) for label, model_dir in model_dirs.items()
    }

    tasks = sorted(set().union(*(metrics.keys() for metrics in metrics_by_model.values())))
    values_by_model: dict[str, list[float]] = {label: [] for label in labels}

    # Table columns: Task + each algorithm only.
    # Relative-to-baseline values are shown only inside the macro_avg row cells.
    col_labels = ["Task", *labels]

    table_rows: list[list[str]] = []
    csv_rows: list[dict[str, str]] = []

    for task in tasks:
        metrics_for_task = {
            label: metrics_by_model[label].get(task) for label in labels
        }
        rates = {
            label: (metrics_for_task[label]["succ_rate"] * 100 if metrics_for_task[label] else float("nan"))
            for label in labels
        }

        for label in labels:
            values_by_model[label].append(rates[label])

        row = [task]
        row.extend(format_model_cell(metrics_for_task[label]) for label in labels)

        csv_row: dict[str, str] = {"task": task}
        for label in labels:
            csv_row[f"{label}_rate_pct"] = f"{rates[label]:.4f}" if not math.isnan(rates[label]) else ""
            metric = metrics_for_task[label]
            csv_row[f"{label}_succ_num"] = str(int(metric["succ_num"])) if metric else ""
            csv_row[f"{label}_total_num"] = str(int(metric["total_num"])) if metric else ""

        table_rows.append(row)
        csv_rows.append(csv_row)

    # Macro average row. Delta from baseline is displayed inside each algorithm cell,
    # not as an additional column.
    mean_rates = {label: safe_mean(values_by_model[label]) for label in labels}
    mean_row = ["macro_avg"]
    mean_row.extend(format_macro_cell(label, mean_rates) for label in labels)

    mean_csv_row: dict[str, str] = {"task": "macro_avg"}
    for label in labels:
        mean_csv_row[f"{label}_rate_pct"] = (
            f"{mean_rates[label]:.4f}" if not math.isnan(mean_rates[label]) else ""
        )
        mean_csv_row[f"{label}_succ_num"] = ""
        mean_csv_row[f"{label}_total_num"] = ""

    csv_rows.append(mean_csv_row)
    table_rows.append(mean_row)

    return tasks, col_labels, table_rows, csv_rows, values_by_model


def write_csv(csv_rows: list[dict[str, str]]) -> None:
    if not csv_rows:
        return
    fieldnames = list(csv_rows[0].keys())
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)


def render_matplotlib(
    tasks: list[str],
    col_labels: list[str],
    table_rows: list[list[str]],
    values_by_model: dict[str, list[float]],
) -> None:
    labels = list(values_by_model.keys())
    n_models = len(labels)

    # Wider table when more algorithms are used.
    fig_width = max(14, 2.4 + 1.7 * len(col_labels))
    fig_height = max(9, 0.35 * len(table_rows) + 5.8)
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=180)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.8], hspace=0.30)

    ax_table = fig.add_subplot(grid[0])
    ax_table.axis("off")

    # First column wider, remaining columns equal width.
    task_col_width = 0.25
    other_width = (0.98 - task_col_width) / max(1, len(col_labels) - 1)
    col_widths = [task_col_width] + [other_width] * (len(col_labels) - 1)

    table = ax_table.table(
        cellText=table_rows,
        colLabels=col_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9 if len(col_labels) > 6 else 10)
    table.scale(1, 1.55)

    n_rows = len(table_rows)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#dbeafe")
            cell.set_text_props(weight="bold")
        elif row == n_rows:
            cell.set_facecolor("#e5e7eb")
            cell.set_text_props(weight="bold")

            # Highlight only the macro_avg cells that contain relative-to-baseline deltas.
            if col > 0:
                raw_value = table_rows[row - 1][col]
                if "(+" in raw_value:
                    cell.set_facecolor("#dcfce7")
                elif "(-" in raw_value:
                    cell.set_facecolor("#fee2e2")

    ax_bar = fig.add_subplot(grid[1])
    x_positions = list(range(len(tasks)))
    total_group_width = 0.82
    width = total_group_width / max(1, n_models)

    for idx, label in enumerate(labels):
        offset = (idx - (n_models - 1) / 2) * width
        ax_bar.bar(
            [x + offset for x in x_positions],
            values_by_model[label],
            width=width * 0.92,
            label=label,
            color=SOFT_BAR_COLORS[idx % len(SOFT_BAR_COLORS)],
            edgecolor="white",
            linewidth=0.7,
        )

    ax_bar.set_xticks(x_positions)
    ax_bar.set_xticklabels(tasks, rotation=18, ha="right")
    ax_bar.set_ylabel("Success Rate (%)")

    all_values = [v for values in values_by_model.values() for v in values if not math.isnan(v)]
    upper = max(all_values) + 15 if all_values else 100
    ax_bar.set_ylim(0, min(100, upper) if upper <= 100 else upper)
    ax_bar.set_title("Task-Level Comparison")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(frameon=False, ncol=min(n_models, 4))

    title = " vs ".join(labels)
    if BASELINE_LABEL is not None:
        title += f"  |  Macro baseline: {BASELINE_LABEL}"
    fig.suptitle(title, fontsize=16, weight="bold")
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.08, top=0.90, hspace=0.34)
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tasks, col_labels, table_rows, csv_rows, values_by_model = collect_rows()
    write_csv(csv_rows)
    render_matplotlib(tasks, col_labels, table_rows, values_by_model)
    print(f"Saved PNG figure to: {OUTPUT_PNG}")
    print(f"Saved CSV to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
