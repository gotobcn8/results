#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Iterable


RESULTS_DIR = Path(__file__).resolve().parent
METRICS_DIR = RESULTS_DIR / "metrics"
DEFAULT_FASTWAM_METRIC_DIR = "wormbaby1___fastwam_robotwin_step_010000_metrics"
DEFAULT_SEED_DIR = "stseed-10000"
PREFERRED_EVAL_MODE_ORDER = ["clean", "random"]

# Set STATIC_INPUT to a dict to run this script without command-line arguments.
# Leave it as None to keep using argparse/CLI.
#
# Example:
# STATIC_INPUT = {
#     "models": {
#         "fastwam": "wormbaby1___fastwam_robotwin_step_010000_metrics",
#         "lingbot-va": {
#             "clean": "wormbaby1___lingbot_va_robotwin_step_010000_metrics",
#             # "random": "wormbaby1___lingbot_va_robotwin_random_step_010000_metrics",
#         },
#     },
#     "seed_dir": "stseed-10000",
#     "csv": "robotwin_summary.csv",
#     "show_counts": True,
#     "precision": 2,
#     "missing_value": "N/A",
# }
# STATIC_INPUT: dict[str, Any] | None = None
STATIC_INPUT = {
    "models": {
        "fastwam": "wormbaby1___fastwam_robotwin_step_010000_metrics/20260529_211245",
        # "lingbot-va": "wormbaby1___va_lingbot_wan_merged",
        "4Dlingbot20k":{
            "clean":"wormbaby1___results_unified_clean20k",
            "random":"wormbaby1___results_unified_clean20k_random",
        },
        "4Dlingbot16k":{
            "clean":"wormbaby1___results_unified_clean16k",
            "random":'wormbaby1___results_unified_clean16k_random',
        },
        'lingbot-va20k':{
            "clean":"wormbaby1___results_lingbot_va_clean20k",
            # "random":'wormbaby1___results_unified_clean16k_random',
        }
        # "4D-fastwamjoint-26k": "wormbaby1___4Dfastwam_26k-26/20260614_060037_gpu57",
        # # "4D-fastwamjoint-23k": "wormbaby1___4Dfastwam_23k-23/20260612_185000_gpu67",
        # "4D-fastwamjoint-24k": "wormbaby1___4Dfastwam_24k-24/20260613_104849_gpu246",
        # # "4D-fastwamjoint-16k": "wormbaby1___fastwam16k17kjoint-16/20260609_161916",
        # # "4D-fastwamjoint-19k": "wormbaby1___fastwam18k19k-19/20260610_165531",
        # "4D-fastwamjoint-25k": "wormbaby1___4Dfastwam_25k-25/20260614_053504_gpu246",
        # "29kfinal-4D-fastwamjoint": "wormbaby1___4Dfastwam_final-29/20260615_181201_gpu2457",
    },
    "seed_dir": "stseed-10000",
    "csv": "robotwin_summary.csv",
    "show_counts": True,
    "precision": 2,
    "missing_value": "N/A",
}

@dataclass(frozen=True)
class Metric:
    model: str
    task: str
    eval_mode: str
    succ_num: float
    total_num: float
    succ_rate: float
    file: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize RobotWin step-eval success rates and print a two-level "
            "table: model names on the first header row and eval modes on the second."
        )
    )
    parser.add_argument(
        "--model",
        nargs=2,
        action="append",
        metavar=("MODEL_NAME", "METRIC_DIR"),
        help=(
            "Model name and metric directory. Can be used multiple times, e.g. "
            "--model lingbot-va wormbaby1___lingbot_va_robotwin_step_010000_metrics "
            "--model fastwam wormbaby1___fastwam_robotwin_step_010000_metrics"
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
        help="Optional CSV output path for the arranged table.",
    )
    parser.add_argument(
        "--show-counts",
        action="store_true",
        help="Show values as percentage plus counts, e.g. 72.00%% (18/25).",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=2,
        help="Number of decimal places for percentages. Default: 2.",
    )
    parser.add_argument(
        "--missing-value",
        default="N/A",
        help="Value printed when one model does not have a task/eval-mode result. Default: N/A.",
    )
    args = parser.parse_args()
    args.model = _normalize_model_specs(args.model)
    return args


def _is_eval_mode_map(value: dict[Any, Any]) -> bool:
    return bool(value) and all(isinstance(metric_dir, (str, Path)) for metric_dir in value.values())


def _normalize_model_specs(models: Any) -> list[tuple[str, str, str | None]]:
    if models is None:
        return [("fastwam", DEFAULT_FASTWAM_METRIC_DIR, None)]

    if isinstance(models, dict):
        model_specs: list[tuple[str, str, str | None]] = []
        for model_name, metric_config in models.items():
            if isinstance(metric_config, dict):
                if not _is_eval_mode_map(metric_config):
                    raise ValueError(
                        "Model dict values must be a metric directory string or an "
                        "eval-mode dict such as {'clean': 'metric_dir'}."
                    )
                for eval_mode, metric_dir in metric_config.items():
                    model_specs.append((str(model_name), str(metric_dir), str(eval_mode)))
            else:
                model_specs.append((str(model_name), str(metric_config), None))
        return model_specs

    model_specs: list[tuple[str, str, str | None]] = []
    for item in models:
        if isinstance(item, dict):
            if "name" not in item:
                raise ValueError("Model dict entries must contain 'name'.")
            model_name = item["name"]
            if "metric_dir" in item:
                eval_mode = item.get("eval_mode")
                model_specs.append(
                    (
                        str(model_name),
                        str(item["metric_dir"]),
                        str(eval_mode) if eval_mode is not None else None,
                    )
                )
            else:
                eval_mode_items = [
                    (key, value)
                    for key, value in item.items()
                    if key != "name" and isinstance(value, (str, Path))
                ]
                if not eval_mode_items:
                    raise ValueError(
                        "Model dict entries must contain 'metric_dir' or eval-mode keys "
                        "such as 'clean'/'random'."
                    )
                for eval_mode, metric_dir in eval_mode_items:
                    model_specs.append((str(model_name), str(metric_dir), str(eval_mode)))
        else:
            try:
                if len(item) == 3:
                    model_name, metric_dir, eval_mode = item
                else:
                    model_name, metric_dir = item
                    eval_mode = None
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Models must be a dict, a list of [model_name, metric_dir] pairs, "
                    "or dict entries with {'name': ..., 'metric_dir': ...} / eval-mode keys."
                ) from exc
            model_specs.append(
                (str(model_name), str(metric_dir), str(eval_mode) if eval_mode is not None else None)
            )

    return model_specs


def args_from_static_input(config: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        model=_normalize_model_specs(config.get("models", config.get("model"))),
        seed_dir=config.get("seed_dir", DEFAULT_SEED_DIR),
        csv=Path(config["csv"]) if config.get("csv") else None,
        show_counts=bool(config.get("show_counts", False)),
        precision=int(config.get("precision", 2)),
        missing_value=str(config.get("missing_value", "N/A")),
    )


def resolve_metric_dir(name: str) -> Path:
    """Resolve metric directory from absolute path, relative path, metrics/name, or suffix match."""
    path = Path(name).expanduser()

    if path.is_dir():
        return path.resolve()

    cwd_direct = (Path.cwd() / path)
    if cwd_direct.is_dir():
        return cwd_direct.resolve()

    direct = METRICS_DIR / name
    if direct.is_dir():
        return direct.resolve()

    if not METRICS_DIR.is_dir():
        raise FileNotFoundError(
            f"Metrics directory root not found: {METRICS_DIR}. "
            "Please pass absolute metric directories with --model MODEL_NAME METRIC_DIR."
        )

    matches = sorted(p for p in METRICS_DIR.iterdir() if p.is_dir() and p.name.endswith(name))
    if not matches:
        available = ", ".join(sorted(p.name for p in METRICS_DIR.iterdir() if p.is_dir()))
        raise FileNotFoundError(
            f"Could not find metric directory {name!r} under {METRICS_DIR}. "
            f"Available metric directories: {available}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple metric directories ending with {name!r}: "
            + ", ".join(p.name for p in matches)
        )
    return matches[0].resolve()


def _read_metric(model_name: str, res_path: Path, metrics_root: Path, eval_mode: str | None) -> Metric:
    data = json.loads(res_path.read_text())
    succ_num = float(data["succ_num"])
    total_num = float(data["total_num"])
    succ_rate = float(data.get("succ_rate", succ_num / total_num if total_num else math.nan))

    if res_path.parent.parent == metrics_root:
        task = res_path.parent.name
        inferred_eval_mode = "clean"
    else:
        task = res_path.parents[1].name
        inferred_eval_mode = res_path.parent.name

    return Metric(
        model=model_name,
        task=task,
        eval_mode=eval_mode or inferred_eval_mode,
        succ_num=succ_num,
        total_num=total_num,
        succ_rate=succ_rate,
        file=res_path,
    )


def load_metrics(
    model_name: str,
    metric_dir: Path,
    seed_dir: str,
    eval_mode: str | None = None,
) -> list[Metric]:
    metrics_root = metric_dir / seed_dir / "metrics"
    if not metrics_root.is_dir():
        raise FileNotFoundError(f"Metrics root not found: {metrics_root}")

    rows: list[Metric] = []
    res_paths = sorted({*metrics_root.glob("*/*/res.json"), *metrics_root.glob("*/res.json")})
    for res_path in res_paths:
        rows.append(_read_metric(model_name, res_path, metrics_root, eval_mode))

    if not rows:
        raise RuntimeError(f"No eval-mode res.json files found under {metrics_root}")
    return rows


def _format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def fmt_metric(succ_num: float, total_num: float, *, precision: int = 2, show_counts: bool = False) -> str:
    if total_num == 0:
        return "nan"

    rate = succ_num / total_num
    text = f"{rate * 100:.{precision}f}%"
    if show_counts:
        text += f" ({_format_number(succ_num)}/{_format_number(total_num)})"
    return text


def sort_eval_modes(eval_modes: Iterable[str]) -> list[str]:
    eval_modes = list(eval_modes)
    preferred_rank = {name: i for i, name in enumerate(PREFERRED_EVAL_MODE_ORDER)}
    return sorted(eval_modes, key=lambda x: (preferred_rank.get(x, len(preferred_rank)), x))


def build_arranged_table(
    model_rows: dict[str, list[Metric]],
    *,
    precision: int = 2,
    show_counts: bool = False,
    missing_value: str = "N/A",
) -> tuple[list[str], list[str], list[list[str]], list[str], list[str]]:
    """
    Return header_top, header_sub, table_rows, model_names, eval_modes.

    Layout:
        Model             lingbot-va          fastwam
                          clean    random     clean    random
        task/average acc  ...      ...        ...      ...
        move              ...      ...        ...      ...
    """
    model_names = list(model_rows.keys())
    eval_modes = sort_eval_modes({row.eval_mode for rows in model_rows.values() for row in rows})
    tasks = sorted({row.task for rows in model_rows.values() for row in rows})

    by_key = {
        (row.model, row.task, row.eval_mode): row
        for rows in model_rows.values()
        for row in rows
    }

    header_top = ["Model"]
    header_sub = [""]
    for model_name in model_names:
        header_top.extend([model_name] + [""] * (len(eval_modes) - 1))
        header_sub.extend(eval_modes)

    table_rows: list[list[str]] = []

    average_row = ["task/average acc"]
    for model_name in model_names:
        rows = model_rows[model_name]
        for eval_mode in eval_modes:
            mode_rows = [r for r in rows if r.eval_mode == eval_mode]
            if not mode_rows:
                average_row.append(missing_value)
                continue
            succ_num = sum(r.succ_num for r in mode_rows)
            total_num = sum(r.total_num for r in mode_rows)
            average_row.append(
                fmt_metric(succ_num, total_num, precision=precision, show_counts=show_counts)
            )
    table_rows.append(average_row)

    for task in tasks:
        row_values = [task]
        for model_name in model_names:
            for eval_mode in eval_modes:
                metric = by_key.get((model_name, task, eval_mode))
                if metric is None:
                    row_values.append(missing_value)
                else:
                    row_values.append(
                        fmt_metric(
                            metric.succ_num,
                            metric.total_num,
                            precision=precision,
                            show_counts=show_counts,
                        )
                    )
        table_rows.append(row_values)

    return header_top, header_sub, table_rows, model_names, eval_modes


def print_arranged_table(header_top: list[str], header_sub: list[str], table_rows: list[list[str]]) -> None:
    all_rows = [header_top, header_sub, *table_rows]
    widths = [max(len(str(row[i])) for row in all_rows) for i in range(len(header_top))]

    def print_row(row: list[str]) -> None:
        print("  " + "  ".join(str(value).ljust(width) for value, width in zip(row, widths)))

    print_row(header_top)
    print_row(header_sub)
    print_row(["-" * width for width in widths])
    for row in table_rows:
        print_row(row)


def write_csv(
    csv_path: Path,
    table_rows: list[list[str]],
    model_names: list[str],
    eval_modes: list[str],
) -> None:
    if not csv_path.is_absolute():
        csv_path = Path.cwd() / csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    flat_header = ["task"]
    for model_name in model_names:
        for eval_mode in eval_modes:
            flat_header.append(f"{model_name}_{eval_mode}")

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(flat_header)
        writer.writerows(table_rows)

    print(f"\nSaved CSV: {csv_path}")


def main(config: dict[str, Any] | None = None) -> None:
    args = args_from_static_input(config) if config is not None else parse_args()

    # Default: keep compatibility with the original single-model script.
    # For the layout in your screenshot, pass two --model arguments.
    model_specs = args.model or [("fastwam", DEFAULT_FASTWAM_METRIC_DIR, None)]

    model_rows: dict[str, list[Metric]] = {}
    print("Loaded metric directories:")
    for model_name, metric_dir_name, eval_mode in model_specs:
        metric_dir = resolve_metric_dir(metric_dir_name)
        print(metric_dir.name)
        # if metric_dir.find('._____temp') > 0:
        #     continue
        rows = load_metrics(model_name, metric_dir, args.seed_dir, eval_mode)
        model_rows.setdefault(model_name, []).extend(rows)
        eval_mode_label = f" [{eval_mode}]" if eval_mode else ""
        print(f"  {model_name}{eval_mode_label}: {metric_dir}")

    print(f"Seed dir: {args.seed_dir}")
    print()

    header_top, header_sub, table_rows, model_names, eval_modes = build_arranged_table(
        model_rows,
        precision=args.precision,
        show_counts=args.show_counts,
        missing_value=args.missing_value,
    )
    print_arranged_table(header_top, header_sub, table_rows)

    if args.csv:
        write_csv(args.csv, table_rows, model_names, eval_modes)


if __name__ == "__main__":
    main(STATIC_INPUT)
