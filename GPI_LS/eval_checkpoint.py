from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch as th

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(1, str(REPO_ROOT))

from algos.multi_policy.gpi_pd.gpi_pd import GPILS
from algos.multi_policy.gpi_pd.gpi_pd_continuous_action import GPILSContinuousAction
from comparison.common import build_test_config, default_preferences, resolve_reference_point, summarize_eval, write_eval_result, write_test_config
from comparison.drift_eval import drift_eval_config_from_env, drift_eval_test_config, evaluate_observed_preference_story
from main import attach_reward_space, choose_algorithm, evaluate_agent, infer_reward_dim, make_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a GPI-LS checkpoint and export eval_step_<step>.json.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint_<step>.pt")
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--eval-preferences", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for eval_step_<step>.json. Defaults to checkpoint run dir.")
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--results-only", action="store_true", help="Only write test_config.json and eval_step_<step>.json under <output-dir>/results.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument("--action-cost-coef", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1000000)
    parser.add_argument("--learning-starts", type=int, default=100)
    parser.add_argument("--gradient-updates", type=int, default=1)
    parser.add_argument("--net-arch", type=str, default="256,256")
    parser.add_argument("--initial-epsilon", type=float, default=0.01)
    parser.add_argument("--final-epsilon", type=float, default=0.01)
    return parser.parse_args()


def parse_net_arch(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def run_dir_from_checkpoint(checkpoint_path: Path) -> Path:
    if checkpoint_path.parent.name == "model" and checkpoint_path.parent.parent.name == "logs":
        return checkpoint_path.parent.parent.parent
    return checkpoint_path.parent


def load_checkpoint_state(agent, checkpoint: dict) -> None:
    weight_support = checkpoint.get("weight_support", [])
    if hasattr(agent, "set_weight_support") and weight_support:
        weights = [w.detach().cpu().numpy() if th.is_tensor(w) else np.asarray(w, dtype=np.float32) for w in weight_support]
        agent.set_weight_support(weights)

    for net, state in zip(getattr(agent, "q_nets", []), checkpoint.get("q_nets", [])):
        net.load_state_dict(state)
    for net, state in zip(getattr(agent, "target_q_nets", []), checkpoint.get("target_q_nets", [])):
        net.load_state_dict(state)
    if "policy" in checkpoint and hasattr(agent, "policy"):
        agent.policy.load_state_dict(checkpoint["policy"])
    if "target_policy" in checkpoint and hasattr(agent, "target_policy"):
        agent.target_policy.load_state_dict(checkpoint["target_policy"])
    if checkpoint.get("q_optimizer") is not None and hasattr(agent, "q_optim"):
        try:
            agent.q_optim.load_state_dict(checkpoint["q_optimizer"])
        except ValueError:
            pass
    if checkpoint.get("policy_optimizer") is not None and hasattr(agent, "policy_optim"):
        try:
            agent.policy_optim.load_state_dict(checkpoint["policy_optimizer"])
        except ValueError:
            pass
    agent.global_step = int(checkpoint.get("global_step", checkpoint.get("step", 0)))
    agent.num_episodes = int(checkpoint.get("episodes", 0))
    if hasattr(agent, "_n_updates"):
        agent._n_updates = int(checkpoint.get("total_updates", 0))


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = th.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(checkpoint.get("config", {}))

    env_id = str(config["env_id"])
    seed = int(config.get("seed", 0))
    eval_episodes = int(args.eval_episodes if args.eval_episodes is not None else config.get("eval_episodes", 3))
    budget = float(args.budget if args.budget is not None else config.get("budget", 0.01))
    action_cost_coef = float(args.action_cost_coef if args.action_cost_coef is not None else config.get("action_cost_coef", 0.01))
    reward_dim_arg = int(config.get("reward_dim", 0) or 0)

    run_dir = run_dir_from_checkpoint(checkpoint_path)
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else run_dir
    results_dir = output_dir / "results"
    logs_dir = output_dir / "logs"
    summary_dir = logs_dir / "summary"
    directories = (results_dir,) if args.results_only else (output_dir, results_dir, logs_dir, summary_dir)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    eval_env = make_env(env_id)
    reward_dim = infer_reward_dim(eval_env, reward_dim_arg)
    attach_reward_space(eval_env, reward_dim)
    if hasattr(eval_env.action_space, "seed"):
        eval_env.action_space.seed(seed + 1000)

    algorithm_kind = "continuous" if str(config.get("algorithm", "")).endswith("continuous") else choose_algorithm(eval_env, "auto")
    net_arch = parse_net_arch(str(config.get("net_arch", args.net_arch)))
    common_kwargs = {
        "env": eval_env,
        "gamma": float(config.get("gamma", 0.99)),
        "seed": seed,
        "device": args.device if args.device != "auto" else config.get("device", "auto"),
        "log": False,
        "project_name": "GPI-LS",
        "wandb_group": "comparison_eval",
    }
    if algorithm_kind == "continuous":
        agent = GPILSContinuousAction(
            **common_kwargs,
            buffer_size=int(config.get("buffer_size", args.buffer_size)),
            batch_size=int(config.get("batch_size", args.batch_size)),
            learning_starts=int(config.get("learning_starts", args.learning_starts)),
            gradient_updates=int(config.get("gradient_updates", args.gradient_updates)),
            net_arch=net_arch,
        )
    else:
        agent = GPILS(
            **common_kwargs,
            buffer_size=int(config.get("buffer_size", args.buffer_size)),
            batch_size=int(config.get("batch_size", args.batch_size)),
            learning_starts=int(config.get("learning_starts", args.learning_starts)),
            gradient_updates=int(config.get("gradient_updates", args.gradient_updates)),
            net_arch=net_arch,
            initial_epsilon=float(config.get("initial_epsilon", args.initial_epsilon)),
            final_epsilon=float(config.get("final_epsilon", args.final_epsilon)),
        )

    load_checkpoint_state(agent, checkpoint)
    ref_point = np.asarray(config.get("reference_point", resolve_reference_point(env_id, reward_dim)), dtype=np.float32)
    preferences = default_preferences(reward_dim)
    eval_preferences = args.eval_preferences if args.eval_preferences is not None else config.get("eval_preferences")
    if eval_preferences is not None:
        preferences = preferences[: int(eval_preferences)]

    test_config = build_test_config(
        env_id=env_id,
        reward_dim=reward_dim,
        eval_episodes=eval_episodes,
        budget=budget,
    )
    test_config["reference_point"] = ref_point.tolist()
    test_config["eval_preferences"] = int(len(preferences))
    drift_eval_config = drift_eval_config_from_env(budget)
    if drift_eval_config.enabled:
        test_config.update(drift_eval_test_config(drift_eval_config))
    if not args.results_only:
        write_test_config(output_dir, test_config)
    write_test_config(results_dir, test_config)

    returns, costs = evaluate_agent(
        agent,
        eval_env,
        preferences=preferences,
        eval_episodes=eval_episodes,
        action_cost_coef=action_cost_coef,
        seed=seed + 2000,
    )
    metrics = summarize_eval(
        returns=returns,
        preferences=preferences,
        mean_costs=costs,
        budget=budget,
        env_id=env_id,
        reference_point=ref_point,
    )
    extra = {
        "algorithm": str(config.get("algorithm", f"gpi_ls_{algorithm_kind}")),
        "run_config": config,
    }
    story_eval = evaluate_observed_preference_story(
        env=eval_env,
        policy_fn=lambda obs, observed_pref, observed_budget: agent.eval(obs, observed_pref),
        reward_dim=reward_dim,
        env_id=env_id,
        seed=seed,
        config=drift_eval_config,
        action_cost_coef=action_cost_coef,
    )
    if story_eval.get("metrics"):
        metrics.update(story_eval["metrics"])
        extra["story_eval"] = story_eval

    step = int(args.step if args.step is not None else checkpoint.get("step", 0))
    if not args.results_only:
        np.save(summary_dir / f"objs_{step}.npy", returns)
        write_eval_result(output_dir, step, preferences, returns, costs, test_config, metrics, extra=extra)
    write_eval_result(results_dir, step, preferences, returns, costs, test_config, metrics, extra=extra)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
