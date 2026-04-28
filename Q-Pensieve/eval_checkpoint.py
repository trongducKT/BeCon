from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from comparison.common import summarize_eval
from agent import SacAgent
from env_setup import ensure_envs_registered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Q-Pensieve checkpoint and export eval_step_<step>.json.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint_<step>.pt")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Override eval episodes stored in the checkpoint config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for eval_step_<step>.json. Defaults to <log_dir>/results.")
    parser.add_argument("--step", type=int, default=None, help="Override the step label used in the output filename.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cuda", dest="use_cuda", action="store_true")
    parser.add_argument("--cpu", dest="use_cuda", action="store_false")
    parser.add_argument("--cuda-device", "--cuda_device", dest="cuda_device", type=int, default=0)
    parser.set_defaults(use_cuda=None)
    return parser.parse_args()


def resolve_cuda_flag(args: argparse.Namespace, config: dict) -> tuple[bool, int]:
    cuda_device = int(args.cuda_device if args.cuda_device is not None else config.get("cuda_device", 0))
    if args.use_cuda is True:
        return bool(torch.cuda.is_available()), cuda_device
    if args.use_cuda is False:
        return False, cuda_device
    device = args.device
    if device == "auto":
        return bool(config.get("cuda", False) and torch.cuda.is_available()), cuda_device
    if device.startswith("cuda"):
        return bool(torch.cuda.is_available()), cuda_device
    return False, cuda_device


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    config = dict(checkpoint["config"])
    env_id = str(config.pop("env_id"))
    if args.eval_episodes is not None:
        config["eval_episodes"] = int(args.eval_episodes)
    use_cuda, cuda_device = resolve_cuda_flag(args, config)
    config["cuda"] = use_cuda
    config["cuda_device"] = cuda_device

    ensure_envs_registered()
    env = gym.make(env_id, disable_env_checker=True)
    log_dir = checkpoint_path.parent.parent
    results_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else log_dir / "results"

    agent = SacAgent(
        env=env,
        log_dir=str(log_dir),
        results_dir=str(results_dir),
        **config,
    )
    agent.policy.load_state_dict(checkpoint["policy"])
    agent.critic.load_state_dict(checkpoint["critic"])
    agent.critic_target.load_state_dict(checkpoint["critic_target"])
    if "log_alpha" in checkpoint and getattr(agent, "entropy_tuning", False):
        agent.log_alpha.data.copy_(checkpoint["log_alpha"].to(agent.device))
        agent.alpha = agent.log_alpha.exp()
    elif "alpha" in checkpoint:
        agent.alpha = torch.tensor(float(checkpoint["alpha"]), device=agent.device)

    agent.steps = int(checkpoint.get("step", 0))
    agent.episodes = int(checkpoint.get("episodes", 0))
    agent.learning_steps = int(checkpoint.get("learning_steps", 0))

    preferences = agent._evaluation_preferences()
    objs, mean_costs = agent.get_objs(preferences, eval_episodes=agent.eval_episodes)
    metrics = summarize_eval(
        returns=objs,
        preferences=preferences,
        mean_costs=mean_costs,
        budget=agent.comparison_budget,
        env_id=env_id,
    )
    step = int(args.step if args.step is not None else checkpoint.get("step", 0))
    agent._save_eval_result(step, preferences, objs, mean_costs, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
