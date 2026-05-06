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
    metrics = trainer.evaluate(step=step)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
