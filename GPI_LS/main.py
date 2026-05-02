from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(1, str(REPO_ROOT))

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_SILENT", "true")
os.environ.setdefault("WANDB_CONSOLE", "off")

import gymnasium as gym
import torch as th
from gymnasium.spaces import Box, Discrete, MultiBinary

try:
    import mo_gymnasium as mo_gym
except ModuleNotFoundError:  # pragma: no cover - dependency check reports this cleanly
    mo_gym = None

from algos.multi_policy.gpi_pd.gpi_pd import GPILS
from algos.multi_policy.gpi_pd.gpi_pd_continuous_action import GPILSContinuousAction
from algos.multi_policy.gpi_pd.progress import describe_device, format_weight, log_progress
from comparison.common import (
    build_test_config,
    compute_action_cost,
    default_preferences,
    resolve_reference_point,
    summarize_eval,
    write_eval_result,
    write_test_config,
)
from comparison.drift_eval import (
    drift_eval_config_from_env,
    drift_eval_test_config,
    evaluate_observed_preference_story,
)


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value!r}")


def _parse_net_arch(value: str) -> list[int]:
    stripped = value.strip()
    if not stripped:
        return [256, 256]
    return [int(item.strip()) for item in stripped.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone GPI-LS runner.")
    parser.add_argument("--env-id", "--env_id", dest="env_id", required=True)
    parser.add_argument("--reward-dim", "--reward_dim", dest="reward_dim", type=int, default=None)
    parser.add_argument("--total-steps", "--num-timesteps", dest="total_steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="./GPI_LS/results")
    parser.add_argument("--eval-interval", type=int, default=50000)
    parser.add_argument("--save-interval", type=int, default=50000)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--eval-preferences", type=int, default=None)
    parser.add_argument("--budget", type=float, default=0.0)
    parser.add_argument("--action-cost-coef", type=float, default=0.0)
    parser.add_argument("--ref-point", type=float, nargs="+", default=None)
    parser.add_argument("--algo", choices=("auto", "continuous", "discrete"), default="auto")
    parser.add_argument("--log", type=_parse_bool, default=False)
    parser.add_argument("--checkpoints", action="store_true")
    parser.add_argument("--timesteps-per-iter", type=int, default=None)
    parser.add_argument("--num-eval-weights-for-front", type=int, default=32)
    parser.add_argument("--num-eval-weights-for-eval", type=int, default=32)
    parser.add_argument("--num-eval-episodes-for-front", type=int, default=1)
    parser.add_argument("--learning-starts", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1000000)
    parser.add_argument("--gradient-updates", type=int, default=1)
    parser.add_argument("--net-arch", type=_parse_net_arch, default=[256, 256])
    parser.add_argument("--final-epsilon", type=float, default=0.01)
    parser.add_argument("--initial-epsilon", type=float, default=0.01)
    return parser.parse_args()


def register_local_envs() -> None:
    try:
        import BECON.environments  # noqa: F401
    except Exception:
        pass
    try:
        from comparison.classic_envs import register_classic_proxy_envs

        register_classic_proxy_envs()
    except Exception:
        pass
    try:
        from comparison.game_envs import register_game_proxy_envs

        register_game_proxy_envs()
    except Exception:
        pass
    try:
        from comparison.building_envs import register_building_proxy_envs

        register_building_proxy_envs()
    except Exception:
        pass


def _gym_make(env_id: str):
    try:
        return gym.make(env_id, disable_env_checker=True)
    except TypeError:
        return gym.make(env_id)


def make_env(env_id: str):
    register_local_envs()
    try:
        return _gym_make(env_id)
    except Exception as gym_error:
        if mo_gym is None:
            raise gym_error
        try:
            return mo_gym.make(env_id, disable_env_checker=True)
        except TypeError:
            return mo_gym.make(env_id)
        except Exception:
            raise gym_error


def infer_reward_dim(env, requested: int | None) -> int:
    if requested is not None:
        return int(requested)
    unwrapped = getattr(env, "unwrapped", env)
    reward_space = getattr(unwrapped, "reward_space", None)
    reward_shape = getattr(reward_space, "shape", None)
    if reward_shape is not None and len(reward_shape) > 0:
        return int(np.prod(reward_shape))
    for name in ("reward_num", "obj_dim"):
        value = getattr(unwrapped, name, None)
        if value is not None:
            return int(value)
    raise ValueError(
        f"Could not infer reward dimension for {getattr(getattr(unwrapped, 'spec', None), 'id', '<unknown>')}. "
        "Pass --reward-dim explicitly."
    )


def attach_reward_space(env, reward_dim: int) -> None:
    unwrapped = getattr(env, "unwrapped", env)
    reward_space = Box(
        low=-np.inf,
        high=np.inf,
        shape=(int(reward_dim),),
        dtype=np.float32,
    )
    setattr(unwrapped, "reward_space", reward_space)
    if not hasattr(unwrapped, "reward_num"):
        setattr(unwrapped, "reward_num", int(reward_dim))
    if not hasattr(unwrapped, "obj_dim"):
        setattr(unwrapped, "obj_dim", int(reward_dim))


def reset_env(env, seed: int | None = None):
    try:
        output = env.reset(seed=seed)
    except TypeError:
        if seed is not None and hasattr(env, "seed"):
            env.seed(seed)
        output = env.reset()
    if isinstance(output, tuple):
        return output
    return output, {}


def step_env(env, action):
    transition = env.step(action)
    if isinstance(transition, tuple) and len(transition) == 5:
        obs, reward, terminated, truncated, info = transition
        return obs, reward, bool(terminated), bool(truncated), info
    obs, reward, done, info = transition
    return obs, reward, bool(done), False, info


def extract_step_cost(action, info: dict[str, Any] | None, action_cost_coef: float) -> float:
    info_dict = info if isinstance(info, dict) else {}
    for key in ("cost", "costs", "constraint", "constraints", "mean_cost"):
        if key in info_dict:
            value = np.asarray(info_dict[key], dtype=np.float32)
            return float(value.mean())
    return compute_action_cost(np.asarray(action, dtype=np.float32), float(action_cost_coef))


def evaluate_agent(agent, env, preferences: np.ndarray, eval_episodes: int, action_cost_coef: float, seed: int):
    returns = np.zeros((len(preferences), agent.reward_dim), dtype=np.float32)
    mean_costs = np.zeros((len(preferences),), dtype=np.float32)
    eval_progress_interval = max(1, len(preferences) // 10)
    max_episode_steps = int(
        getattr(env, "_max_episode_steps", 0)
        or getattr(getattr(env, "spec", None), "max_episode_steps", 0)
        or getattr(getattr(env, "unwrapped", env), "_max_episode_steps", 0)
        or 1000
    )

    if not getattr(agent, "weight_support", None):
        agent.set_weight_support([preferences[0]])

    for pref_index, preference in enumerate(preferences):
        if (
            pref_index == 0
            or pref_index + 1 == len(preferences)
            or (pref_index + 1) % eval_progress_interval == 0
        ):
            log_progress(
                f"[eval] preference={pref_index + 1}/{len(preferences)} "
                f"weight={format_weight(preference)} episodes={eval_episodes}"
            )
        pref_return = np.zeros((agent.reward_dim,), dtype=np.float32)
        pref_cost = 0.0
        for episode in range(eval_episodes):
            obs, _ = reset_env(env, seed=seed + pref_index * max(eval_episodes, 1) + episode)
            done = False
            steps = 0
            episode_return = np.zeros((agent.reward_dim,), dtype=np.float32)
            episode_cost = 0.0
            while not done and steps < max_episode_steps:
                action = agent.eval(obs, preference)
                obs, reward, terminated, truncated, info = step_env(env, action)
                episode_return += np.asarray(reward, dtype=np.float32).reshape(-1)[: agent.reward_dim]
                episode_cost += extract_step_cost(action, info, action_cost_coef)
                done = terminated or truncated
                steps += 1
            pref_return += episode_return
            pref_cost += episode_cost / max(steps, 1)
        returns[pref_index] = pref_return / max(eval_episodes, 1)
        mean_costs[pref_index] = pref_cost / max(eval_episodes, 1)
    return returns, mean_costs


def choose_algorithm(env, requested: str) -> str:
    if requested != "auto":
        return requested
    if isinstance(env.action_space, (Discrete, MultiBinary)):
        return "discrete"
    return "continuous"


def save_checkpoint_like_becon(agent, output_dir: Path, model_dir: Path, step: int, config_payload: dict[str, Any]) -> None:
    checkpoint = {
        "algorithm": config_payload["algorithm"],
        "config": config_payload,
        "step": int(step),
        "global_step": int(getattr(agent, "global_step", step)),
        "episodes": int(getattr(agent, "num_episodes", 0)),
        "total_updates": int(getattr(agent, "_n_updates", 0)),
        "weight_support": getattr(agent, "weight_support", []),
        "q_nets": [net.state_dict() for net in getattr(agent, "q_nets", [])],
        "target_q_nets": [net.state_dict() for net in getattr(agent, "target_q_nets", [])],
        "q_optimizer": getattr(getattr(agent, "q_optim", None), "state_dict", lambda: None)(),
    }
    if hasattr(agent, "policy"):
        checkpoint["policy"] = agent.policy.state_dict()
    if hasattr(agent, "target_policy"):
        checkpoint["target_policy"] = agent.target_policy.state_dict()
    if hasattr(agent, "policy_optim"):
        checkpoint["policy_optimizer"] = agent.policy_optim.state_dict()

    for path in (
        output_dir / f"checkpoint_{step}.pt",
        model_dir / f"checkpoint_{step}.pt",
    ):
        th.save(checkpoint, path)
    log_progress(f"[save] checkpoint_step={step} output={model_dir / f'checkpoint_{step}.pt'}")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    logs_dir = output_dir / "logs"
    model_dir = logs_dir / "model"
    summary_dir = logs_dir / "summary"
    results_dir = output_dir / "results"
    for directory in (output_dir, logs_dir, model_dir, summary_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    train_env = make_env(args.env_id)
    eval_env = make_env(args.env_id)
    reward_dim = infer_reward_dim(train_env, args.reward_dim)
    attach_reward_space(train_env, reward_dim)
    attach_reward_space(eval_env, reward_dim)

    if hasattr(train_env.action_space, "seed"):
        train_env.action_space.seed(args.seed)
    if hasattr(eval_env.action_space, "seed"):
        eval_env.action_space.seed(args.seed + 1000)

    algorithm_kind = choose_algorithm(train_env, args.algo)
    ref_point = (
        np.asarray(args.ref_point, dtype=np.float32)
        if args.ref_point is not None
        else resolve_reference_point(args.env_id, reward_dim)
    )
    timesteps_per_iter = args.timesteps_per_iter or args.eval_interval
    timesteps_per_iter = max(1, min(int(timesteps_per_iter), int(args.total_steps)))

    common_kwargs = {
        "env": train_env,
        "gamma": args.gamma,
        "seed": args.seed,
        "device": args.device,
        "log": bool(args.log),
        "project_name": "GPI-LS",
        "wandb_group": "comparison",
    }
    if algorithm_kind == "continuous":
        agent = GPILSContinuousAction(
            **common_kwargs,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            learning_starts=args.learning_starts,
            gradient_updates=args.gradient_updates,
            net_arch=args.net_arch,
        )
    else:
        agent = GPILS(
            **common_kwargs,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            learning_starts=args.learning_starts,
            gradient_updates=args.gradient_updates,
            net_arch=args.net_arch,
            initial_epsilon=args.initial_epsilon,
            final_epsilon=args.final_epsilon,
        )

    resolved_device = str(agent.device)
    device_payload = {
        "requested_device": args.device,
        "resolved_device": resolved_device,
        "cuda_available": bool(th.cuda.is_available()),
        "cuda_device_count": int(th.cuda.device_count()),
    }
    config_payload = {
        "env_id": args.env_id,
        "reward_dim": reward_dim,
        "algorithm": f"gpi_ls_{algorithm_kind}",
        "total_steps": args.total_steps,
        "timesteps_per_iter": timesteps_per_iter,
        "eval_interval": args.eval_interval,
        "eval_episodes": args.eval_episodes,
        "budget": args.budget,
        "action_cost_coef": args.action_cost_coef,
        "reference_point": ref_point.tolist(),
        "device": args.device,
        **device_payload,
        "seed": args.seed,
    }
    drift_eval_config = drift_eval_config_from_env(args.budget)
    if drift_eval_config.enabled:
        config_payload.update(drift_eval_test_config(drift_eval_config))
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, indent=2)

    preferences = default_preferences(reward_dim)
    if args.eval_preferences is not None:
        preferences = preferences[: int(args.eval_preferences)]

    test_config = build_test_config(
        env_id=args.env_id,
        reward_dim=reward_dim,
        eval_episodes=args.eval_episodes,
        budget=args.budget,
    )
    test_config["reference_point"] = ref_point.tolist()
    test_config["eval_preferences"] = int(len(preferences))
    if drift_eval_config.enabled:
        test_config.update(drift_eval_test_config(drift_eval_config))
    write_test_config(output_dir, test_config)
    write_test_config(results_dir, test_config)

    log_progress(
        f"env={args.env_id} reward_dim={reward_dim} kind={algorithm_kind} "
        f"total_steps={args.total_steps} timesteps_per_iter={timesteps_per_iter} output={output_dir}"
    )
    log_progress(
        f"device requested={args.device} resolved={describe_device(agent.device)} "
        f"cuda_available={device_payload['cuda_available']} cuda_device_count={device_payload['cuda_device_count']}"
    )
    log_progress(
        f"hyperparams batch_size={args.batch_size} learning_starts={args.learning_starts} "
        f"buffer_size={args.buffer_size} gradient_updates={args.gradient_updates} net_arch={args.net_arch}"
    )

    def write_eval_like_becon(step: int) -> dict[str, float]:
        log_progress(
            f"[eval] step={step} start preferences={len(preferences)} "
            f"eval_episodes={args.eval_episodes} action_cost_coef={args.action_cost_coef}"
        )
        eval_returns, eval_costs = evaluate_agent(
            agent,
            eval_env,
            preferences=preferences,
            eval_episodes=args.eval_episodes,
            action_cost_coef=args.action_cost_coef,
            seed=args.seed + 2000 + int(step),
        )
        eval_metrics = summarize_eval(
            returns=eval_returns,
            preferences=preferences,
            mean_costs=eval_costs,
            budget=args.budget,
            env_id=args.env_id,
            reference_point=ref_point,
        )
        eval_extra = {
            "algorithm": f"gpi_ls_{algorithm_kind}",
            "run_config": config_payload,
        }
        story_eval = evaluate_observed_preference_story(
            env=eval_env,
            policy_fn=lambda obs, observed_pref, observed_budget: agent.eval(obs, observed_pref),
            reward_dim=reward_dim,
            env_id=args.env_id,
            seed=args.seed,
            config=drift_eval_config,
            action_cost_coef=args.action_cost_coef,
        )
        if story_eval.get("metrics"):
            eval_metrics.update(story_eval["metrics"])
            eval_extra["story_eval"] = story_eval
        np.save(summary_dir / f"objs_{step}.npy", eval_returns)
        write_eval_result(output_dir, step, preferences, eval_returns, eval_costs, test_config, eval_metrics, extra=eval_extra)
        write_eval_result(results_dir, step, preferences, eval_returns, eval_costs, test_config, eval_metrics, extra=eval_extra)
        log_progress(f"[eval] step={step} {json.dumps(eval_metrics, sort_keys=True)}")
        return eval_metrics

    agent.train(
        total_timesteps=args.total_steps,
        eval_env=eval_env,
        ref_point=ref_point,
        known_pareto_front=None,
        num_eval_weights_for_front=args.num_eval_weights_for_front,
        num_eval_episodes_for_front=args.num_eval_episodes_for_front,
        num_eval_weights_for_eval=args.num_eval_weights_for_eval,
        timesteps_per_iter=timesteps_per_iter,
        eval_mo_freq=args.eval_interval,
        checkpoints=args.checkpoints,
        save_freq=args.save_interval,
        periodic_eval_fn=write_eval_like_becon,
        checkpoint_fn=lambda step: save_checkpoint_like_becon(agent, output_dir, model_dir, step, config_payload),
        test_generalization=False,
    )

    metrics = write_eval_like_becon(args.total_steps)
    save_checkpoint_like_becon(agent, output_dir, model_dir, args.total_steps, config_payload)
    log_progress(f"final_metrics={json.dumps(metrics, sort_keys=True)}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
