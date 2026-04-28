from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from comparison.common import build_test_config, default_preferences, load_txt_matrix, write_eval_result, write_test_config
from comparison_eval import build_archive_eval_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export C-MORL archive outputs to the common eval_step_*.json format.")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing init/, iteration/, and final/ archive outputs.")
    parser.add_argument("--env-id", type=str, required=True)
    parser.add_argument("--reward-dim", type=int, required=True)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--budget", type=float, default=0.0)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--step", type=str, default=None, help="Optional snapshot label to export: init, final, or an iteration number.")
    return parser.parse_args()


def parse_saved_argv(input_dir: Path) -> dict[str, str | bool]:
    args_path = input_dir / "args.txt"
    if not args_path.exists():
        return {}
    argv = ast.literal_eval(args_path.read_text(encoding="utf-8"))
    parsed: dict[str, str | bool] = {}
    index = 0
    while index < len(argv):
        token = argv[index]
        if isinstance(token, str) and token.startswith("--"):
            key = token.lstrip("-").replace("-", "_")
            if index + 1 < len(argv) and not str(argv[index + 1]).startswith("--"):
                parsed[key] = str(argv[index + 1])
                index += 2
                continue
            parsed[key] = True
        index += 1
    return parsed


def snapshot_step(snapshot_name: str, saved_argv: dict[str, str | bool], reward_dim: int) -> int | str:
    num_init_steps = int(saved_argv.get("num_init_steps", 0) or 0)
    num_time_steps = int(saved_argv.get("num_time_steps", num_init_steps) or num_init_steps)
    num_select = int(saved_argv.get("num_select", 5) or 5)
    num_steps = int(saved_argv.get("num_steps", 512) or 512)
    obj_num = int(saved_argv.get("obj_num", reward_dim) or reward_dim)
    num_processes = int(saved_argv.get("num_processes", 1) or 1)
    if snapshot_name == "init":
        return num_init_steps
    if snapshot_name == "final":
        return num_time_steps
    extension_iter = int(snapshot_name)
    return min(num_time_steps, num_init_steps + extension_iter * num_select * num_steps * obj_num * num_processes)


def collect_snapshot_dirs(input_dir: Path, requested_step: str | None) -> list[tuple[str, Path]]:
    snapshots: list[tuple[str, Path]] = []
    init_dir = input_dir / "init" / "ep"
    if init_dir.joinpath("objs.txt").exists():
        snapshots.append(("init", init_dir))

    for child in sorted(
        (path for path in input_dir.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    ):
        ep_dir = child / "ep"
        if ep_dir.joinpath("objs.txt").exists():
            snapshots.append((child.name, ep_dir))

    final_dir = input_dir / "final"
    if final_dir.joinpath("objs.txt").exists():
        snapshots.append(("final", final_dir))

    if requested_step is None:
        return snapshots
    return [(name, path) for name, path in snapshots if name == requested_step]


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else input_dir / "results"
    preferences = default_preferences(args.reward_dim)
    saved_argv = parse_saved_argv(input_dir)
    test_config = build_test_config(
        env_id=args.env_id,
        reward_dim=args.reward_dim,
        eval_episodes=args.eval_episodes,
        budget=args.budget,
    )
    write_test_config(output_dir, test_config)

    for snapshot_name, snapshot_dir in collect_snapshot_dirs(input_dir, args.step):
        archive_returns = load_txt_matrix(snapshot_dir / "objs.txt")
        costs_path = snapshot_dir / "costs.txt"
        archive_mean_costs = load_txt_matrix(costs_path).reshape(-1) if costs_path.exists() else np.zeros((len(archive_returns),), dtype=np.float32)
        eval_payload = build_archive_eval_payload(
            archive_returns=archive_returns,
            archive_mean_costs=archive_mean_costs,
            preferences=preferences,
            budget=args.budget,
            env_id=args.env_id,
        )
        write_eval_result(
            output_dir,
            snapshot_step(snapshot_name, saved_argv, args.reward_dim),
            preferences,
            eval_payload["returns"],
            eval_payload["mean_costs"],
            test_config,
            eval_payload["metrics"],
            extra={
                "stage": snapshot_name,
                **eval_payload["extra"],
            },
        )


if __name__ == "__main__":
    main()
