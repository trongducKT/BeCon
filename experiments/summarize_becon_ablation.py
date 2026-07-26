from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


CASE_ORDER = [
    "full",
    "belief_feasible",
    "recurrent_concat",
    "fixed_alpha_fusion",
    "no_uncertainty_gate",
    "shuffled_uncertainty",
    "no_intent",
    "observed_only",
    "no_history_belief",
    "no_active_query",
    "no_belief_kl",
    "no_intent_transition",
    "no_feasibility",
    "static_pref",
    "no_pcgrad",
    "no_per",
    "drift_pref",
]

DEFAULT_METRICS = [
    "hv",
    "ut",
    "ed",
    "front_size",
    "mean_cost",
    "violation_rate",
    "feasible_hv",
    "feasible_ut",
    "feasible_front_size",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize BECON ablation outputs into CSV/Markdown tables.")
    parser.add_argument("--root", type=str, default="./comparison_runs/ablation/becon", help="Root directory produced by experiments/run_becon_ablation.sh")
    parser.add_argument("--metrics", type=str, default=",".join(DEFAULT_METRICS), help="Comma-separated metric list to report.")
    parser.add_argument("--output-prefix", type=str, default="ablation_summary", help="Output file prefix written under --root.")
    return parser.parse_args()


def extract_step(path: Path) -> int:
    match = re.search(r"eval_step_(\d+)\.json$", path.name)
    return int(match.group(1)) if match else -1


def discover_case_dirs(root: Path) -> list[Path]:
    case_dirs: set[Path] = set()
    for eval_path in root.rglob("eval_step_*.json"):
        if any(part in {"results", "logs"} for part in eval_path.parts):
            continue
        case_dirs.add(eval_path.parent)
    return sorted(case_dirs)


def case_sort_key(case_name: str) -> tuple[int, str]:
    try:
        return (CASE_ORDER.index(case_name), case_name)
    except ValueError:
        return (len(CASE_ORDER), case_name)


def latest_eval_file(case_dir: Path) -> Path | None:
    candidates = sorted(case_dir.glob("eval_step_*.json"), key=extract_step)
    return candidates[-1] if candidates else None


def infer_metadata(root: Path, case_dir: Path, payload: dict) -> tuple[str, int | None, str]:
    rel_parts = case_dir.relative_to(root).parts
    env_id = payload.get("test_config", {}).get("env_id", "unknown_env")
    seed = None
    case_name = case_dir.name

    if len(rel_parts) >= 3:
        env_id = rel_parts[0]
        seed_part = rel_parts[1]
        case_name = rel_parts[2]
        if seed_part.startswith("seed"):
            try:
                seed = int(seed_part[4:])
            except ValueError:
                seed = None

    return env_id, seed, case_name


def load_run_rows(root: Path, metric_names: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case_dir in discover_case_dirs(root):
        eval_path = latest_eval_file(case_dir)
        if eval_path is None:
            continue
        with open(eval_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        metrics = payload.get("metrics", {})
        env_id, seed, case_name = infer_metadata(root, case_dir, payload)
        row: dict[str, object] = {
            "env_id": env_id,
            "seed": seed if seed is not None else "",
            "case": case_name,
            "step": extract_step(eval_path),
            "run_dir": str(case_dir.resolve()),
        }
        for metric_name in metric_names:
            row[metric_name] = float(metrics.get(metric_name, 0.0))
        rows.append(row)
    rows.sort(key=lambda row: (str(row["env_id"]), case_sort_key(str(row["case"])), str(row["seed"])))
    return rows


def aggregate_rows(rows: list[dict[str, object]], metric_names: list[str]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["env_id"]), str(row["case"]))].append(row)

    summary_rows: list[dict[str, object]] = []
    for (env_id, case_name), group_rows in grouped.items():
        summary: dict[str, object] = {
            "env_id": env_id,
            "case": case_name,
            "num_seeds": len(group_rows),
        }
        for metric_name in metric_names:
            values = [float(row[metric_name]) for row in group_rows]
            summary[f"{metric_name}_mean"] = mean(values)
            summary[f"{metric_name}_std"] = stdev(values) if len(values) > 1 else 0.0
        summary_rows.append(summary)
    summary_rows.sort(key=lambda row: (str(row["env_id"]), case_sort_key(str(row["case"]))))
    return summary_rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_metric(mean_value: float, std_value: float) -> str:
    return f"{mean_value:.4f} +- {std_value:.4f}"


def write_markdown(path: Path, summary_rows: list[dict[str, object]], metric_names: list[str]) -> None:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in summary_rows:
        grouped[str(row["env_id"])].append(row)

    lines: list[str] = []
    for env_id in sorted(grouped):
        rows = sorted(grouped[env_id], key=lambda row: case_sort_key(str(row["case"])))
        lines.append(f"## {env_id}")
        header = ["Case", "Seeds", *metric_names]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in rows:
            values = [
                str(row["case"]),
                str(row["num_seeds"]),
            ]
            for metric_name in metric_names:
                values.append(format_metric(float(row[f"{metric_name}_mean"]), float(row[f"{metric_name}_std"])))
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).strip() + "\n")


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    metric_names = [metric.strip() for metric in args.metrics.split(",") if metric.strip()]
    rows = load_run_rows(root, metric_names)
    summary_rows = aggregate_rows(rows, metric_names)

    runs_csv = root / f"{args.output_prefix}_runs.csv"
    summary_csv = root / f"{args.output_prefix}.csv"
    summary_md = root / f"{args.output_prefix}.md"

    run_fields = ["env_id", "seed", "case", "step", "run_dir", *metric_names]
    summary_fields = ["env_id", "case", "num_seeds"]
    for metric_name in metric_names:
        summary_fields.extend([f"{metric_name}_mean", f"{metric_name}_std"])

    write_csv(runs_csv, rows, run_fields)
    write_csv(summary_csv, summary_rows, summary_fields)
    write_markdown(summary_md, summary_rows, metric_names)

    print(f"[summary] runs_csv={runs_csv}")
    print(f"[summary] summary_csv={summary_csv}")
    print(f"[summary] summary_md={summary_md}")


if __name__ == "__main__":
    main()
