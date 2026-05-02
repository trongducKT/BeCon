from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import os
from typing import Any, Callable

import numpy as np

from comparison.common import compute_action_cost


@dataclass(frozen=True)
class DriftEvalConfig:
    enabled: bool = False
    episodes: int = 0
    preference_mode: str = "drift"
    preference_refresh_steps: int = 50
    preference_drift: float = 0.25
    preference_observation_noise: float = 0.15
    dynamic_budget: bool = False
    budget: float = 0.01
    budget_min: float | None = None
    budget_max: float | None = None
    budget_refresh_steps: int = 50
    budget_drift: float = 0.30
    budget_observation_delay: int = 20
    budget_observation_noise: float = 0.0
    adaptation_window: int = 20


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _optional_float_env(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def drift_eval_config_from_env(default_budget: float = 0.01) -> DriftEvalConfig:
    enabled = _truthy(os.environ.get("COMPARISON_DRIFT_EVAL"))
    return DriftEvalConfig(
        enabled=enabled,
        episodes=max(_int_env("COMPARISON_DRIFT_STORY_EPISODES", 0), 0),
        preference_mode=os.environ.get("COMPARISON_DRIFT_PREFERENCE_MODE", "drift"),
        preference_refresh_steps=max(_int_env("COMPARISON_DRIFT_PREFERENCE_REFRESH_STEPS", 50), 1),
        preference_drift=float(np.clip(_float_env("COMPARISON_DRIFT_PREFERENCE_DRIFT", 0.25), 0.0, 1.0)),
        preference_observation_noise=max(_float_env("COMPARISON_DRIFT_PREFERENCE_OBSERVATION_NOISE", 0.15), 0.0),
        dynamic_budget=_truthy(os.environ.get("COMPARISON_DRIFT_DYNAMIC_BUDGET")),
        budget=float(default_budget),
        budget_min=_optional_float_env("COMPARISON_DRIFT_BUDGET_MIN"),
        budget_max=_optional_float_env("COMPARISON_DRIFT_BUDGET_MAX"),
        budget_refresh_steps=max(_int_env("COMPARISON_DRIFT_BUDGET_REFRESH_STEPS", 50), 1),
        budget_drift=float(np.clip(_float_env("COMPARISON_DRIFT_BUDGET_DRIFT", 0.30), 0.0, 1.0)),
        budget_observation_delay=max(_int_env("COMPARISON_DRIFT_BUDGET_OBSERVATION_DELAY", 20), 0),
        budget_observation_noise=max(_float_env("COMPARISON_DRIFT_BUDGET_OBSERVATION_NOISE", 0.0), 0.0),
        adaptation_window=max(_int_env("COMPARISON_DRIFT_STORY_ADAPTATION_WINDOW", 20), 1),
    )


def drift_eval_test_config(config: DriftEvalConfig) -> dict[str, Any]:
    return {
        "comparison_drift_eval": bool(config.enabled),
        "comparison_drift_story_episodes": int(config.episodes),
        "comparison_drift_preference_mode": config.preference_mode,
        "comparison_drift_preference_refresh_steps": int(config.preference_refresh_steps),
        "comparison_drift_preference_drift": float(config.preference_drift),
        "comparison_drift_preference_observation_noise": float(config.preference_observation_noise),
        "comparison_drift_dynamic_budget": bool(config.dynamic_budget),
        "comparison_drift_budget_min": config.budget_min,
        "comparison_drift_budget_max": config.budget_max,
        "comparison_drift_budget_refresh_steps": int(config.budget_refresh_steps),
        "comparison_drift_budget_drift": float(config.budget_drift),
        "comparison_drift_budget_observation_delay": int(config.budget_observation_delay),
        "comparison_drift_budget_observation_noise": float(config.budget_observation_noise),
        "comparison_drift_story_adaptation_window": int(config.adaptation_window),
    }


def _normalize_preference(preference: np.ndarray) -> np.ndarray:
    pref = np.asarray(preference, dtype=np.float32).reshape(-1)
    pref = np.clip(pref, 1e-8, None)
    total = float(pref.sum())
    if total <= 0.0:
        pref.fill(1.0 / max(len(pref), 1))
        return pref
    return (pref / total).astype(np.float32)


def _sample_preference(rng: np.random.Generator, reward_dim: int, env_id: str | None) -> np.ndarray:
    if env_id in {"MO-Ant-v5", "MO-Ant-5d"} and int(reward_dim) == 5:
        head = rng.dirichlet(np.ones(2, dtype=np.float32)).astype(np.float32)
        tail = rng.dirichlet(np.ones(4, dtype=np.float32)).astype(np.float32)
        return np.asarray(
            [head[0], head[1] * tail[0], head[1] * tail[1], head[1] * tail[2], head[1] * tail[3]],
            dtype=np.float32,
        )
    return rng.dirichlet(np.ones(int(reward_dim), dtype=np.float32)).astype(np.float32)


def _max_episode_steps(env) -> int:
    for value in (
        getattr(env, "max_episode_steps", None),
        getattr(env, "_max_episode_steps", None),
        getattr(getattr(env, "spec", None), "max_episode_steps", None),
        getattr(getattr(env, "unwrapped", env), "max_episode_steps", None),
        getattr(getattr(env, "unwrapped", env), "_max_episode_steps", None),
    ):
        if value:
            return max(int(value), 1)
    return 1000


def _reset_env(env, seed: int | None):
    try:
        output = env.reset(seed=seed)
    except TypeError:
        if seed is not None and hasattr(env, "seed"):
            env.seed(seed)
        output = env.reset()
    return output[0] if isinstance(output, tuple) else output


def _step_env(env, action):
    transition = env.step(action)
    if isinstance(transition, tuple) and len(transition) == 5:
        obs, reward, terminated, truncated, info = transition
        return obs, reward, bool(terminated or truncated), info
    obs, reward, done, info = transition
    return obs, reward, bool(done), info


def _extract_reward(reward, info: dict[str, Any] | None, reward_dim: int) -> np.ndarray:
    if isinstance(info, dict) and "obj" in info:
        reward_vec = np.asarray(info["obj"], dtype=np.float32)
    else:
        reward_vec = np.asarray(reward, dtype=np.float32)
    reward_vec = reward_vec.reshape(-1)
    if reward_vec.shape[0] < reward_dim:
        reward_vec = np.pad(reward_vec, (0, reward_dim - reward_vec.shape[0]))
    return reward_vec[:reward_dim].astype(np.float32)


def _extract_cost(action, info: dict[str, Any] | None, action_cost_coef: float) -> float:
    if isinstance(info, dict):
        for key in ("cost", "costs", "constraint", "constraints", "mean_cost"):
            if key in info:
                return float(np.asarray(info[key], dtype=np.float32).mean())
    return compute_action_cost(np.asarray(action, dtype=np.float32), action_cost_coef)


def _observe_preference(pref: np.ndarray, rng: np.random.Generator, noise: float) -> np.ndarray:
    if noise <= 0.0:
        return np.asarray(pref, dtype=np.float32).copy()
    return _normalize_preference(np.asarray(pref, dtype=np.float32) + rng.normal(0.0, noise, size=pref.shape))


def _observe_budget(hidden_budget: float, history: deque[float], rng: np.random.Generator, noise: float) -> float:
    history.append(float(hidden_budget))
    observed = float(history[0])
    if noise > 0.0:
        observed += float(rng.normal(0.0, noise))
    return max(observed, 0.0)


def _sample_budget(rng: np.random.Generator, config: DriftEvalConfig) -> float:
    if config.budget_min is not None and config.budget_max is not None:
        low = min(float(config.budget_min), float(config.budget_max))
        high = max(float(config.budget_min), float(config.budget_max))
        return float(rng.uniform(low, high))
    return float(config.budget)


def _story_schedule(
    reward_dim: int,
    env_id: str | None,
    max_steps: int,
    seed: int,
    config: DriftEvalConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    preferences = np.zeros((max_steps, reward_dim), dtype=np.float32)
    budgets = np.zeros((max_steps,), dtype=np.float32)
    pref_changes = np.zeros((max_steps,), dtype=np.float32)
    budget_changes = np.zeros((max_steps,), dtype=np.float32)

    current_pref = _normalize_preference(_sample_preference(rng, reward_dim, env_id))
    current_budget = float(config.budget)
    for step in range(max_steps):
        preferences[step] = current_pref
        budgets[step] = current_budget
        next_step = step + 1
        if next_step >= max_steps:
            continue
        if config.preference_mode != "episode" and next_step % config.preference_refresh_steps == 0:
            sampled = _normalize_preference(_sample_preference(rng, reward_dim, env_id))
            previous = current_pref.copy()
            if config.preference_mode == "step":
                current_pref = sampled
            else:
                current_pref = _normalize_preference((1.0 - config.preference_drift) * current_pref + config.preference_drift * sampled)
            if not np.allclose(previous, current_pref):
                pref_changes[next_step] = 1.0
        if config.dynamic_budget and next_step % config.budget_refresh_steps == 0:
            sampled_budget = _sample_budget(rng, config)
            previous_budget = current_budget
            current_budget = float((1.0 - config.budget_drift) * current_budget + config.budget_drift * sampled_budget)
            if abs(previous_budget - current_budget) > 1e-8:
                budget_changes[next_step] = 1.0
    return preferences, budgets, pref_changes, budget_changes


def _run_observed_story_episode(
    env,
    policy_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
    reward_dim: int,
    env_id: str | None,
    schedule_seed: int,
    rollout_seed: int,
    config: DriftEvalConfig,
    action_cost_coef: float,
) -> dict[str, float]:
    max_steps = _max_episode_steps(env)
    preferences, budgets, pref_changes, budget_changes = _story_schedule(
        reward_dim=reward_dim,
        env_id=env_id,
        max_steps=max_steps,
        seed=schedule_seed,
        config=config,
    )
    observation_rng = np.random.default_rng(rollout_seed + 424242)
    budget_history: deque[float] = deque(maxlen=config.budget_observation_delay + 1)
    for _ in range(config.budget_observation_delay + 1):
        budget_history.append(float(budgets[0]))

    state = _reset_env(env, seed=rollout_seed)
    done = False
    steps = 0
    scalarized_return = 0.0
    total_cost = 0.0
    violations = 0.0
    observed_pref_l1 = 0.0
    observed_budget_mae = 0.0
    post_change_utility = 0.0
    post_change_steps = 0
    pref_cooldown = 0
    budget_cooldown = 0

    while not done and steps < max_steps:
        pref = preferences[steps]
        budget = float(budgets[steps])
        observed_pref = _observe_preference(pref, observation_rng, config.preference_observation_noise)
        observed_budget = _observe_budget(budget, budget_history, observation_rng, config.budget_observation_noise)
        observed_pref_l1 += float(np.abs(observed_pref - pref).mean())
        observed_budget_mae += abs(observed_budget - budget)

        if pref_changes[steps] > 0.0:
            pref_cooldown = config.adaptation_window
        if budget_changes[steps] > 0.0:
            budget_cooldown = config.adaptation_window

        action = np.asarray(policy_fn(np.asarray(state, dtype=np.float32), observed_pref, observed_budget), dtype=np.float32)
        state, reward, done, info = _step_env(env, action)
        reward_vec = _extract_reward(reward, info, reward_dim)
        cost = _extract_cost(action, info, action_cost_coef)

        scalarized = float(np.dot(pref, reward_vec))
        scalarized_return += scalarized
        total_cost += cost
        violations += float(cost > budget + 1e-6)
        if pref_cooldown > 0 or budget_cooldown > 0:
            post_change_utility += scalarized
            post_change_steps += 1

        pref_cooldown = max(pref_cooldown - 1, 0)
        budget_cooldown = max(budget_cooldown - 1, 0)
        steps += 1

    denom = float(max(steps, 1))
    used_preferences = preferences[: max(steps, 1)]
    used_budgets = budgets[: max(steps, 1)]
    return {
        "scalarized_return": float(scalarized_return),
        "scalarized_return_per_step": float(scalarized_return / denom),
        "mean_cost": float(total_cost / denom),
        "violation_rate": float(violations / denom),
        "episode_steps": float(steps),
        "observed_pref_l1": float(observed_pref_l1 / denom),
        "observed_budget_mae": float(observed_budget_mae / denom),
        "preference_shift_mean": float(np.abs(np.diff(used_preferences, axis=0)).sum(axis=-1).mean()) if steps > 1 else 0.0,
        "budget_shift_mean": float(np.abs(np.diff(used_budgets)).mean()) if steps > 1 else 0.0,
        "post_change_utility": float(post_change_utility / max(post_change_steps, 1)),
    }


def evaluate_observed_preference_story(
    env,
    policy_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
    reward_dim: int,
    env_id: str | None,
    seed: int,
    config: DriftEvalConfig,
    action_cost_coef: float,
) -> dict[str, Any]:
    if not config.enabled or config.episodes <= 0:
        return {"metrics": {}, "episodes": []}

    per_episode: list[dict[str, Any]] = []
    observed_metrics: dict[str, list[float]] = defaultdict(list)
    for episode_idx in range(config.episodes):
        schedule_seed = int(seed + 100000 + episode_idx)
        rollout_seed = int(seed + 200000 + episode_idx)
        metrics = _run_observed_story_episode(
            env=env,
            policy_fn=policy_fn,
            reward_dim=reward_dim,
            env_id=env_id,
            schedule_seed=schedule_seed,
            rollout_seed=rollout_seed,
            config=config,
            action_cost_coef=action_cost_coef,
        )
        for key, value in metrics.items():
            observed_metrics[key].append(float(value))
        per_episode.append(
            {
                "episode": int(episode_idx),
                "schedule_seed": schedule_seed,
                "rollout_seed": rollout_seed,
                "observed_only": metrics,
            }
        )

    aggregated: dict[str, float] = {}
    for key, values in observed_metrics.items():
        value = float(np.mean(values))
        aggregated[f"story_observed_only_{key}"] = value
        aggregated[f"story_full_{key}"] = value
    aggregated["story_history_gain"] = 0.0
    aggregated["story_history_cost_delta"] = 0.0
    aggregated["story_history_violation_delta"] = 0.0
    return {"metrics": aggregated, "episodes": per_episode}
