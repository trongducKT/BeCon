from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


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
    parser = argparse.ArgumentParser(description="Summarize standardized comparison eval_step_*.json outputs.")
    parser.add_argument("--root", type=str, required=True, help="Root directory with env/seed/algorithm result folders.")
    parser.add_argument("--metrics", type=str, default=",".join(DEFAULT_METRICS), help="Comma-separated metric names.")
    parser.add_argument("--output-prefix", type=str, default="comparison_summary", help="Output file prefix under --root.")
    return parser.parse_args()


def extract_step(path: Path) -> int:
    match = re.search(r"eval_step_(\d+)\.json$", path.name)
    return int(match.group(1)) if match else -1


def discover_run_dirs(root: Path) -> list[Path]:
    run_dirs: set[Path] = set()
    for eval_path in root.rglob("eval_step_*.json"):
        if "logs" in eval_path.parts:
            continue
        parent = eval_path.parent
        run_dirs.add(parent.parent if parent.name == "results" else parent)
    return sorted(run_dirs)


def latest_eval_file(run_dir: Path) -> Path | None:
    candidates = list(run_dir.glob("eval_step_*.json"))
    results_dir = run_dir / "results"
    if results_dir.exists():
        candidates.extend(results_dir.glob("eval_step_*.json"))
    if not candidates:
        return None
    return sorted(candidates, key=extract_step)[-1]


def infer_metadata(root: Path, run_dir: Path, payload: dict) -> tuple[str, int | None, str]:
    rel_parts = run_dir.relative_to(root).parts
    env_id = payload.get("test_config", {}).get("env_id", "unknown_env")
    seed = None
    algorithm = run_dir.name

    if len(rel_parts) >= 3:
        env_id = rel_parts[0]
        seed_part = rel_parts[1]
        algorithm = rel_parts[2]
        if seed_part.startswith("seed"):
            try:
                seed = int(seed_part[4:])
            except ValueError:
                seed = None
    return str(env_id), seed, str(algorithm)


def metric_value(metrics: dict, metric_name: str) -> float | None:
    value = metrics.get(metric_name)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_rows(root: Path, metric_names: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run_dir in discover_run_dirs(root):
        eval_path = latest_eval_file(run_dir)
        if eval_path is None:
            continue
        with open(eval_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        metrics = payload.get("metrics", {})
        env_id, seed, algorithm = infer_metadata(root, run_dir, payload)
        row: dict[str, object] = {
            "env_id": env_id,
            "seed": seed if seed is not None else "",
            "algorithm": algorithm,
            "step": extract_step(eval_path),
            "run_dir": str(run_dir.resolve()),
        }
        for metric_name in metric_names:
            value = metric_value(metrics, metric_name)
            row[metric_name] = value if value is not None else ""
        rows.append(row)
    rows.sort(key=lambda item: (str(item["env_id"]), str(item["algorithm"]), str(item["seed"])))
    return rows


def aggregate_rows(rows: list[dict[str, object]], metric_names: list[str]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["env_id"]), str(row["algorithm"]))].append(row)

    summary_rows: list[dict[str, object]] = []
    for (env_id, algorithm), group_rows in grouped.items():
        summary: dict[str, object] = {
            "env_id": env_id,
            "algorithm": algorithm,
            "num_seeds": len(group_rows),
        }
        for metric_name in metric_names:
            values = [
                float(row[metric_name])
                for row in group_rows
                if row.get(metric_name) not in ("", None)
            ]
            if values:
                summary[f"{metric_name}_mean"] = mean(values)
                summary[f"{metric_name}_std"] = stdev(values) if len(values) > 1 else 0.0
            else:
                summary[f"{metric_name}_mean"] = ""
                summary[f"{metric_name}_std"] = ""
        summary_rows.append(summary)
    summary_rows.sort(key=lambda item: (str(item["env_id"]), str(item["algorithm"])))
    return summary_rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_cell(mean_value: object, std_value: object) -> str:
    if mean_value in ("", None):
        return "NA"
    return f"{float(mean_value):.4f} +- {float(std_value):.4f}"


def write_markdown(path: Path, summary_rows: list[dict[str, object]], metric_names: list[str]) -> None:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in summary_rows:
        grouped[str(row["env_id"])].append(row)

    lines: list[str] = []
    for env_id in sorted(grouped):
        rows = sorted(grouped[env_id], key=lambda item: str(item["algorithm"]))
        lines.append(f"## {env_id}")
        header = ["Algorithm", "Seeds", *metric_names]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in rows:
            values = [str(row["algorithm"]), str(row["num_seeds"])]
            for metric_name in metric_names:
                values.append(format_cell(row[f"{metric_name}_mean"], row[f"{metric_name}_std"]))
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).strip() + "\n")


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    metric_names = [metric.strip() for metric in args.metrics.split(",") if metric.strip()]

    rows = load_rows(root, metric_names)
    summary_rows = aggregate_rows(rows, metric_names)

    run_fields = ["env_id", "seed", "algorithm", "step", "run_dir", *metric_names]
    summary_fields = ["env_id", "algorithm", "num_seeds"]
    for metric_name in metric_names:
        summary_fields.extend([f"{metric_name}_mean", f"{metric_name}_std"])

    runs_csv = root / f"{args.output_prefix}_runs.csv"
    summary_csv = root / f"{args.output_prefix}.csv"
    summary_md = root / f"{args.output_prefix}.md"

    write_csv(runs_csv, rows, run_fields)
    write_csv(summary_csv, summary_rows, summary_fields)
    write_markdown(summary_md, summary_rows, metric_names)

    print(f"[summary] runs_csv={runs_csv}")
    print(f"[summary] summary_csv={summary_csv}")
    print(f"[summary] summary_md={summary_md}")


if __name__ == "__main__":
    main()
