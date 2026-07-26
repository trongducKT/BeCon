from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

try:
    from .trainer import LatentConstrainedMoETrainer, TrainerConfig
except ImportError:  # pragma: no cover - allows `python BECON/eval_checkpoint.py`
    from trainer import LatentConstrainedMoETrainer, TrainerConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a BECON checkpoint with an overridden preference grid.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint_*.pt")
    parser.add_argument("--eval-preferences", type=int, default=None, help="Override the checkpoint eval preference count.")
    parser.add_argument("--eval-preference-scheme", choices=("cola", "becon", "lcmorl"), default=None, help="Override the checkpoint eval preference scheme.")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Override eval episodes stored in the checkpoint config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for eval_step_<step>.json. Defaults to checkpoint parent.")
    parser.add_argument("--step", type=int, default=None, help="Step label used in the output filename. Defaults to the checkpoint step.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cuda", dest="use_cuda", action="store_true")
    parser.add_argument("--cpu", dest="use_cuda", action="store_false")
    parser.add_argument("--cuda-device", "--cuda_device", dest="cuda_device", type=int, default=0)
    parser.add_argument("--budget", type=float, default=None, help="Override the eval feasibility budget.")
    parser.add_argument("--action-cost-coef", type=float, default=None, help="Override the fallback action-cost coefficient.")
    parser.add_argument("--preference-mode", choices=("episode", "step", "drift"), default=None, help="Override preference schedule mode during eval.")
    parser.add_argument("--preference-refresh-steps", type=int, default=None, help="Override preference refresh interval during eval.")
    parser.add_argument("--preference-drift", type=float, default=None, help="Override preference drift strength during eval.")
    parser.add_argument("--preference-observation-noise", type=float, default=None, help="Override observed-preference Gaussian noise during eval.")
    parser.add_argument("--dynamic-budget", action="store_true", default=False, help="Enable dynamic budgets during eval.")
    parser.add_argument("--budget-min", type=float, default=None, help="Override dynamic budget minimum during eval.")
    parser.add_argument("--budget-max", type=float, default=None, help="Override dynamic budget maximum during eval.")
    parser.add_argument("--budget-refresh-steps", type=int, default=None, help="Override budget refresh interval during eval.")
    parser.add_argument("--budget-drift", type=float, default=None, help="Override budget drift strength during eval.")
    parser.add_argument("--budget-observation-delay", type=int, default=None, help="Override observed-budget delay during eval.")
    parser.add_argument("--budget-observation-noise", type=float, default=None, help="Override observed-budget Gaussian noise during eval.")
    parser.add_argument("--story-eval-episodes", type=int, default=None, help="Override drift/story eval episodes stored in the checkpoint config.")
    parser.add_argument("--story-eval-adaptation-window", type=int, default=None, help="Override drift/story adaptation window stored in the checkpoint config.")
    parser.add_argument("--story-only", action="store_true", help="Run only drift/story eval and write eval_step_<step>.json with diagnostic metrics.")
    parser.add_argument("--disable-story-eval", action="store_true", help="Skip drift/story metrics for cheap eval-only sweeps.")
    parser.set_defaults(use_cuda=None)
    return parser.parse_args()


def resolve_device(args: argparse.Namespace, checkpoint_device: str | None) -> str:
    device = args.device if args.device != "auto" else (checkpoint_device or "auto")
    if args.use_cuda is True:
        return f"cuda:{args.cuda_device}" if torch.cuda.is_available() else "cpu"
    if args.use_cuda is False:
        return "cpu"
    if device == "auto":
        return f"cuda:{args.cuda_device}" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def upgrade_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map older checkpoint parameter names to the current module layout."""
    upgraded: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key.replace(".gru.", ".sequence_encoder.")
        if new_key in upgraded and new_key != key:
            continue
        upgraded[new_key] = value
    return upgraded


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    config_dict = dict(checkpoint["config"])
    config_dict["device"] = resolve_device(args, config_dict.get("device"))
    if args.eval_preferences is not None:
        config_dict["eval_preferences"] = args.eval_preferences
    if args.eval_preference_scheme is not None:
        config_dict["eval_preference_scheme"] = args.eval_preference_scheme
    if args.eval_episodes is not None:
        config_dict["eval_episodes"] = args.eval_episodes
    if args.budget is not None:
        config_dict["budget"] = float(args.budget)
        config_dict["dynamic_budget"] = False
        config_dict["budget_min"] = None
        config_dict["budget_max"] = None
    if args.action_cost_coef is not None:
        config_dict["action_cost_coef"] = float(args.action_cost_coef)
    if args.preference_mode is not None:
        config_dict["preference_mode"] = args.preference_mode
    if args.preference_refresh_steps is not None:
        config_dict["preference_refresh_steps"] = int(args.preference_refresh_steps)
    if args.preference_drift is not None:
        config_dict["preference_drift"] = float(args.preference_drift)
    if args.preference_observation_noise is not None:
        config_dict["preference_observation_noise"] = float(args.preference_observation_noise)
    if args.dynamic_budget:
        config_dict["dynamic_budget"] = True
    if args.budget_min is not None:
        config_dict["budget_min"] = float(args.budget_min)
    if args.budget_max is not None:
        config_dict["budget_max"] = float(args.budget_max)
    if args.budget_refresh_steps is not None:
        config_dict["budget_refresh_steps"] = int(args.budget_refresh_steps)
    if args.budget_drift is not None:
        config_dict["budget_drift"] = float(args.budget_drift)
    if args.budget_observation_delay is not None:
        config_dict["budget_observation_delay"] = int(args.budget_observation_delay)
    if args.budget_observation_noise is not None:
        config_dict["budget_observation_noise"] = float(args.budget_observation_noise)
    if args.story_eval_episodes is not None:
        config_dict["story_eval_episodes"] = int(args.story_eval_episodes)
    if args.story_eval_adaptation_window is not None:
        config_dict["story_eval_adaptation_window"] = int(args.story_eval_adaptation_window)
    if args.disable_story_eval:
        config_dict["use_story_eval"] = False
    config_dict["output_dir"] = str(Path(args.output_dir).expanduser().resolve() if args.output_dir else checkpoint_path.parent)

    config = TrainerConfig(**config_dict)
    trainer = LatentConstrainedMoETrainer(
        config=config,
        workspace_root=Path(__file__).resolve().parents[1],
        wandb_run=None,
    )
    trainer.model.load_state_dict(upgrade_state_dict_keys(checkpoint["model"]))
    trainer.target_model.load_state_dict(upgrade_state_dict_keys(checkpoint["target_model"]))
    trainer.total_env_steps = int(checkpoint.get("step", 0))
    trainer.total_updates = int(checkpoint.get("total_updates", 0))
    trainer.episodes = int(checkpoint.get("episodes", 0))

    step = int(args.step if args.step is not None else checkpoint.get("step", 0))
    if args.story_only:
        story_eval = trainer.evaluate_story(step=step)
        metrics = story_eval["metrics"]
        payload = {
            "metrics": metrics,
            "test_config": trainer._test_config_payload(),
            "story_eval": story_eval,
            "checkpoint": str(checkpoint_path),
        }
        for path in (
            trainer.output_dir / f"eval_step_{step}.json",
            trainer.results_dir / f"eval_step_{step}.json",
        ):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
    else:
        metrics = trainer.evaluate(step=step)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
