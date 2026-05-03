from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

try:
    import gymnasium as gym
except ModuleNotFoundError:  # pragma: no cover - compatibility with older stacks
    import gym

sys.modules.setdefault("gym", gym)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from environments import *  # noqa: F401,F403 - registers local env ids
from agent import SacAgent
from comparison.common import summarize_eval
from utils import promote_unwrapped_attrs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a COLA checkpoint and export eval_step_<step>.json.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint_<step>.pt")
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for eval_step_<step>.json. Defaults to <log_dir>/results.")
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cuda", dest="use_cuda", action="store_true")
    parser.add_argument("--cpu", dest="use_cuda", action="store_false")
    parser.add_argument("--cuda-device", "--cuda_device", dest="cuda_device", type=int, default=0)
    parser.add_argument("--comparison-budget", type=float, default=None)
    parser.add_argument("--comparison-action-cost-coef", type=float, default=None)
    parser.set_defaults(use_cuda=None)
    return parser.parse_args()


def resolve_cuda_flag(args: argparse.Namespace, config: dict) -> tuple[bool, int]:
    cuda_device = int(args.cuda_device if args.cuda_device is not None else config.get("cuda_device", 0))
    if args.use_cuda is True:
        return bool(torch.cuda.is_available()), cuda_device
    if args.use_cuda is False:
        return False, cuda_device
    if args.device == "auto":
        return bool(config.get("cuda", False) and torch.cuda.is_available()), cuda_device
    if args.device.startswith("cuda"):
        return bool(torch.cuda.is_available()), cuda_device
    return False, cuda_device


def load_source_test_config(checkpoint_path: Path) -> dict:
    run_dir = checkpoint_path.parent.parent.parent
    test_config_path = run_dir / "results" / "test_config.json"
    if not test_config_path.exists():
        return {}
    with open(test_config_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def agent_config(checkpoint: dict, args: argparse.Namespace, source_test_config: dict) -> dict:
    saved = dict(checkpoint.get("config", {}))
    use_cuda, cuda_device = resolve_cuda_flag(args, saved)
    eval_episodes = int(args.eval_episodes if args.eval_episodes is not None else saved.get("eval_episodes", 3))
    comparison_budget = args.comparison_budget
    if comparison_budget is None:
        comparison_budget = float(saved.get("comparison_budget", source_test_config.get("budget", 0.01)))
    comparison_action_cost_coef = args.comparison_action_cost_coef
    if comparison_action_cost_coef is None:
        comparison_action_cost_coef = float(saved.get("comparison_action_cost_coef", 0.01))

    return {
        "num_steps": int(saved.get("num_steps", saved.get("total_steps", 0))),
        "batch_size": int(saved.get("batch_size", 256)),
        "lr": float(saved.get("lr", 3e-4)),
        "hidden_units": list(saved.get("hidden_units", [256, 256])),
        "memory_size": int(saved.get("memory_size", 10000)),
        "prefer_num": int(saved.get("prefer_num", 0)),
        "buf_num": int(saved.get("buf_num", 0)),
        "gamma": float(saved.get("gamma", 0.99)),
        "tau": float(saved.get("tau", 0.005)),
        "entropy_tuning": bool(saved.get("entropy_tuning", True)),
        "ent_coef": float(saved.get("ent_coef", 0.2)),
        "multi_step": int(saved.get("multi_step", 1)),
        "per": bool(saved.get("per", False)),
        "alpha": float(saved.get("alpha", 0.6)),
        "beta": float(saved.get("beta", 0.4)),
        "beta_annealing": float(saved.get("beta_annealing", 0.0001)),
        "grad_clip": saved.get("grad_clip", None),
        "updates_per_step": int(saved.get("updates_per_step", 1)),
        "start_steps": int(saved.get("start_steps", 10000)),
        "log_interval": int(saved.get("log_interval", 10)),
        "target_update_interval": int(saved.get("target_update_interval", 1)),
        "eval_interval": int(saved.get("eval_interval", 50000)),
        "save_interval": int(saved.get("save_interval", 50000)),
        "eval_episodes": eval_episodes,
        "cuda": use_cuda,
        "seed": int(saved.get("seed", 0)),
        "cuda_device": cuda_device,
        "q_frequency": int(saved.get("q_frequency", 1000)),
        "model_saved_step": int(saved.get("model_saved_step", 100000)),
        "Use_Policy_Preference": bool(saved.get("Use_Policy_Preference", True)),
        "Use_Critic_Preference": bool(saved.get("Use_Critic_Preference", True)),
        "train_with_fixed_preference": bool(saved.get("train_with_fixed_preference", False)),
        "iso_sigma": float(saved.get("iso_sigma", 0.01)),
        "line_sigma": float(saved.get("line_sigma", 0.2)),
        "EA_policy_num": int(saved.get("EA_policy_num", 1)),
        "warm_steps": int(saved.get("warm_steps", 10000)),
        "RL_policy_num": int(saved.get("RL_policy_num", 1)),
        "latent_dim": int(saved.get("latent_dim", 50)),
        "reward_coef": float(saved.get("reward_coef", 0.2)),
        "dynamic_coef": float(saved.get("dynamic_coef", 0.2)),
        "value_coef": float(saved.get("value_coef", 0.2)),
        "Policy_use_latent": bool(saved.get("Policy_use_latent", True)),
        "Policy_use_s": bool(saved.get("Policy_use_s", True)),
        "Policy_use_w": bool(saved.get("Policy_use_w", True)),
        "Critic_use_s": bool(saved.get("Critic_use_s", True)),
        "Critic_use_a": bool(saved.get("Critic_use_a", True)),
        "Policy_use_target": bool(saved.get("Policy_use_target", False)),
        "encoder_update_freq": int(saved.get("encoder_update_freq", 1)),
        "use_avg": bool(saved.get("use_avg", False)),
        "Critic_use_both": bool(saved.get("Critic_use_both", True)),
        "use_encoder_hardupdate": bool(saved.get("use_encoder_hardupdate", False)),
        "regular_alpha": float(saved.get("regular_alpha", 0.001)),
        "Wandb_name": str(saved.get("Wandb_name", "COLA_eval_checkpoint")),
        "Use_pc_grad": bool(saved.get("Use_pc_grad", False)),
        "step_random": bool(saved.get("step_random", False)),
        "old_Q_update_freq": int(saved.get("old_Q_update_freq", 1)),
        "regular_bar": float(saved.get("regular_bar", 0.25)),
        "consider_other": bool(saved.get("consider_other", False)),
        "comparison_budget": float(comparison_budget),
        "comparison_action_cost_coef": float(comparison_action_cost_coef),
    }


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_test_config = load_source_test_config(checkpoint_path)
    config = agent_config(checkpoint, args, source_test_config)
    env_id = str(checkpoint.get("config", {}).get("env_id", source_test_config.get("env_id", "")))
    if not env_id:
        raise ValueError("Could not infer env_id from checkpoint config or source test_config.json.")

    env = gym.make(env_id, disable_env_checker=True)
    promote_unwrapped_attrs(env, "reward_num", "max_episode_steps", "obj_dim")

    log_dir = checkpoint_path.parent.parent
    results_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else log_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    agent = SacAgent(env_id=env_id, env=env, log_dir=str(log_dir), results_dir=str(results_dir), **config)

    agent.policy.load_state_dict(checkpoint["policy"])
    agent.critic.load_state_dict(checkpoint["critic"])
    agent.critic_target.load_state_dict(checkpoint["critic_target"])
    if "latent_encoder" in checkpoint:
        agent.latent_encoder.load_state_dict(checkpoint["latent_encoder"])
    if "latent_encoder_target" in checkpoint:
        agent.latent_encoder_target.load_state_dict(checkpoint["latent_encoder_target"])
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
