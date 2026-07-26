from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

try:
    import gymnasium as gym
except ModuleNotFoundError:  # pragma: no cover - compatibility with older Gym stacks
    import gym
import numpy as np
import torch
import torch.nn.functional as F
from comparison.common import resolve_reference_point

try:
    from tqdm.auto import tqdm
except ModuleNotFoundError:  # pragma: no cover - tqdm is optional
    tqdm = None

try:
    from .data import (
        EnvConfig,
        EnvInfo,
        OnlineReplayBuffer,
        ReplayBatch,
        bootstrap_becon_envs,
        build_env_info,
        denormalize_action,
        extract_constraint_value,
        extract_reward_vector,
        make_env,
        normalize_action,
        sample_preference,
    )
    from .metrics import cola_preference_grid, compute_ed, compute_hv, compute_ut, pareto_filter, preference_grid
    from .models import LatentConstrainedMoE, soft_update
    from .curriculum import PreferenceCoverageBuffer
except ImportError:  # pragma: no cover - allows `python BECON/main.py`
    from data import (
        EnvConfig,
        EnvInfo,
        OnlineReplayBuffer,
        ReplayBatch,
        bootstrap_becon_envs,
        build_env_info,
        denormalize_action,
        extract_constraint_value,
        extract_reward_vector,
        make_env,
        normalize_action,
        sample_preference,
    )
    from metrics import cola_preference_grid, compute_ed, compute_hv, compute_ut, pareto_filter, preference_grid
    from models import LatentConstrainedMoE, soft_update
    from curriculum import PreferenceCoverageBuffer

sys.modules.setdefault("gym", gym)


@dataclass
class TrainerConfig:
    env_id: str = "MO-Hopper-v2"
    total_steps: int = 100000
    batch_size: int = 256
    memory_size: int = 1000000
    start_steps: int = 10000
    updates_per_step: int = 1
    gamma: float = 0.99
    tau: float = 0.005
    latent_dim: int = 64
    actor_lr: float = 3e-4
    main_lr: float = 3e-4
    lagrange_lr: float = 1e-4
    entropy_coef: float = 0.2
    latent_coef: float = 1.0
    contrastive_coef: float = 0.1
    contrastive_temperature: float = 0.1
    projector_dim: int = 64
    constraint_coef: float = 1.0
    constraint_warmup_steps: int = 0
    budget_utilization_coef: float = 0.0
    budget_utilization_target: float = 0.9
    dual_mode: str = "context"
    fixed_dual_penalty: float = 1.0
    num_atoms: int = 51
    value_min: float = -500.0
    value_max: float = 500.0
    adaptive_value_support: bool = True
    adaptive_value_margin: float = 0.25
    use_pcgrad: bool = False
    prioritized_replay: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_frames: int = 100000
    budget: float = 0.0
    constraint_indices: tuple[int, ...] = field(default_factory=tuple)
    action_cost_coef: float = 0.0
    use_feasibility: bool = True
    preference_mode: str = "drift"
    preference_refresh_steps: int = 50
    preference_drift: float = 0.2
    dynamic_budget: bool = False
    budget_min: Optional[float] = None
    budget_max: Optional[float] = None
    budget_refresh_steps: int = 50
    budget_drift: float = 0.2
    preference_observation_noise: float = 0.0
    budget_observation_delay: int = 0
    budget_observation_noise: float = 0.0
    history_length: int = 8
    belief_encoder: str = "gru"
    belief_transformer_heads: int = 4
    belief_transformer_layers: int = 2
    belief_tcn_layers: int = 2
    belief_tcn_kernel_size: int = 3
    intent_dim: int = 64
    use_intent: bool = True
    intent_mix: float = 0.5
    fusion_mode: str = "uncertainty"
    intent_coef: float = 1.0
    intent_transition_coef: float = 0.5
    belief_kl_coef: float = 1e-3
    active_query_coef: float = 0.1
    log_interval: int = 1000
    eval_interval: int = 10000
    save_interval: int = 20000
    eval_preferences: int = 24
    eval_episodes: int = 3
    eval_preference_scheme: str = "cola"
    use_story_eval: bool = True
    story_eval_episodes: int = 1
    story_eval_adaptation_window: int = 10
    device: str = "cpu"
    output_dir: str = "./BECON/results"
    seed: int = 0
    # P3: CVaR distributional constraint
    cvar_alpha: float = 0.9
    num_cost_atoms: int = 51
    cost_max: float = 1.0
    # P2: preference coverage curriculum
    curriculum_prob: float = 0.3
    curriculum_ucb_coef: float = 1.0
    show_progress: bool = True


class LatentConstrainedMoETrainer:
    def __init__(self, config: TrainerConfig, workspace_root: Optional[Path] = None, wandb_run=None) -> None:
        self.config = config
        self.workspace_root = Path(workspace_root or Path(__file__).resolve().parents[1])
        self.wandb_run = wandb_run
        self._wandb_finished = False
        resolved_device = config.device
        if resolved_device == "auto":
            resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(resolved_device)
        self._seed_everything(config.seed)
        self.rng = np.random.default_rng(config.seed)

        env_config = EnvConfig(
            env_id=config.env_id,
            budget=config.budget,
            constraint_indices=config.constraint_indices,
            action_cost_coef=config.action_cost_coef,
            seed=config.seed,
        )
        self.env = make_env(config.env_id, workspace_root=self.workspace_root, seed=config.seed)
        self.eval_env = make_env(config.env_id, workspace_root=self.workspace_root, seed=config.seed + 1)
        self.env_info = build_env_info(self.env, env_config)
        self.context_active = bool(config.use_intent)
        self.constraint_active = bool(
            config.dynamic_budget
            or config.budget > 0.0
            or config.action_cost_coef > 0.0
            or len(config.constraint_indices) > 0
        )
        self.probe_active = bool(self.context_active and config.active_query_coef > 0.0)
        self.history_feature_dim = (
            self.env_info.state_dim
            + self.env_info.action_dim
            + self.env_info.reward_dim
            + self.env_info.reward_dim
            + 2
        )
        gamma_horizon = 1.0 / max(1.0 - self.config.gamma, 1e-6)
        self.discount_horizon = float(min(self.env_info.max_episode_steps, max(1.0, gamma_horizon)))
        self.value_support_abs = max(abs(config.value_min), abs(config.value_max), 1.0)

        self.replay = OnlineReplayBuffer(
            config.memory_size,
            env_info=self.env_info,
            device=self.device,
            prioritized=config.prioritized_replay,
            alpha=config.per_alpha,
            beta_start=config.per_beta_start,
            beta_frames=config.per_beta_frames,
            history_length=config.history_length,
            history_feature_dim=self.history_feature_dim,
        )

        self.model = LatentConstrainedMoE(
            state_dim=self.env_info.state_dim,
            action_dim=self.env_info.action_dim,
            reward_dim=self.env_info.reward_dim,
            latent_dim=config.latent_dim,
            budget_dim=1,
            history_feature_dim=self.history_feature_dim,
            intent_dim=config.intent_dim,
            history_length=config.history_length,
            belief_encoder_type=config.belief_encoder,
            belief_transformer_heads=config.belief_transformer_heads,
            belief_transformer_layers=config.belief_transformer_layers,
            belief_tcn_layers=config.belief_tcn_layers,
            belief_tcn_kernel_size=config.belief_tcn_kernel_size,
            num_atoms=config.num_atoms,
            value_min=config.value_min,
            value_max=config.value_max,
            projector_dim=config.projector_dim,
            num_cost_atoms=config.num_cost_atoms,
            cost_max=config.cost_max,
            cvar_alpha=config.cvar_alpha,
            dual_mode=config.dual_mode,
            fixed_dual_penalty=config.fixed_dual_penalty,
        ).to(self.device)

        # P2: preference coverage curriculum buffer
        self.coverage_buffer: PreferenceCoverageBuffer | None = None
        if config.curriculum_prob > 0.0:
            self.coverage_buffer = PreferenceCoverageBuffer(
                reward_dim=self.env_info.reward_dim,
                ucb_coef=config.curriculum_ucb_coef,
            )
        self.target_model = self.model.frozen_copy().to(self.device)

        self.main_params = []
        main_modules = [
            self.model.encoder,
            self.model.q1_head,
            self.model.q2_head,
        ]
        if config.latent_coef > 0.0 or config.contrastive_coef > 0.0:
            main_modules.extend([self.model.dynamics, self.model.temporal_projector])
        if self.context_active:
            main_modules.extend(
                [
                    self.model.intent_encoder,
                    self.model.preference_head,
                    self.model.budget_head,
                ]
            )
            if config.intent_transition_coef > 0.0:
                main_modules.append(self.model.intent_transition)
        if self.constraint_active:
            main_modules.append(self.model.constraint_head)
        if self.probe_active:
            main_modules.append(self.model.probe_head)
        for module in main_modules:
            self.main_params.extend(list(module.parameters()))
        self.main_optimizer = torch.optim.Adam(self.main_params, lr=config.main_lr)
        self.actor_optimizer = torch.optim.Adam(self.model.policy_head.parameters(), lr=config.actor_lr)
        lagrange_params = list(self.model.lagrange_parameters())
        self.lagrange_optimizer = (
            torch.optim.Adam(lagrange_params, lr=config.lagrange_lr)
            if len(lagrange_params) > 0
            else None
        )

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.output_dir / "logs"
        self.model_dir = self.logs_dir / "model"
        self.summary_dir = self.logs_dir / "summary"
        self.results_dir = self.output_dir / "results"
        for directory in (self.logs_dir, self.model_dir, self.summary_dir, self.results_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.total_env_steps = 0
        self.total_updates = 0
        self._progress_bar = None
        self.episodes = 0
        self.current_state = self._reset_env(self.env)
        self.current_preference = self._sample_preference()
        self.current_budget = self._sample_budget()
        self.budget_observation_history: deque[float] = deque(maxlen=max(int(config.budget_observation_delay), 0) + 1)
        self.current_observed_preference = self.current_preference.copy()
        self.current_observed_budget = float(self.current_budget)
        self.episode_steps = 0
        self.episode_return = np.zeros(self.env_info.reward_dim, dtype=np.float32)
        self.episode_constraint = 0.0
        self.episode_budget_total = 0.0
        self.episode_observed_preference_error = 0.0
        self.episode_observed_budget_error = 0.0
        self.episode_preference_start = self.current_preference.copy()
        self.episode_budget_start = float(self.current_budget)
        self.episode_start_time = time.time()
        self.rollout_history: deque[np.ndarray] = deque(maxlen=self.config.history_length)
        self._reset_observation_context()

        self._print_startup()
        self._write_test_config()

    def _print_startup(self) -> None:
        budget_desc = f"{self.config.budget:.4f}"
        if self.config.dynamic_budget:
            lower = self.config.budget_min if self.config.budget_min is not None else 0.0
            upper = self.config.budget_max if self.config.budget_max is not None else max(self.config.budget, lower)
            budget_desc = f"[{lower:.4f}, {upper:.4f}]"
        print("--------------------------", self.config.preference_mode, self.config.dynamic_budget, self.config.use_intent)
        print(str(self.device))
        print(self.env_info.state_dim)
        print(self.env_info.reward_dim)
        print(
            "[config] "
            f"env={self.env_info.env_id} "
            f"state_dim={self.env_info.state_dim} "
            f"action_dim={self.env_info.action_dim} "
            f"reward_dim={self.env_info.reward_dim} "
            f"latent_dim={self.config.latent_dim} "
            f"intent_dim={self.config.intent_dim} "
            f"belief_encoder={self.config.belief_encoder} "
            f"use_intent={self.config.use_intent} "
            f"context_active={self.context_active} "
            f"constraint_active={self.constraint_active} "
            f"probe_active={self.probe_active} "
            f"history={self.config.history_length} "
            f"pref_mode={self.config.preference_mode} "
            f"budget={budget_desc} "
            f"pref_obs_noise={self.config.preference_observation_noise:.4f} "
            f"budget_obs_delay={self.config.budget_observation_delay} "
            f"budget_obs_noise={self.config.budget_observation_noise:.4f} "
            f"dual_mode={self.config.dual_mode} "
            f"fixed_dual_penalty={self.config.fixed_dual_penalty:.4f} "
            f"value_support=[{self.config.value_min:.1f}, {self.config.value_max:.1f}] "
            f"adaptive_value_support={self.config.adaptive_value_support}"
        )

    def _constraint_scale(self) -> float:
        if not self.constraint_active:
            return 0.0
        warmup_steps = int(max(self.config.constraint_warmup_steps, 0))
        if warmup_steps <= 0:
            return 1.0
        return float(min(1.0, self.total_env_steps / float(warmup_steps)))

    def _set_value_support(self, support_abs: float) -> None:
        support_abs = max(float(support_abs), 1.0)
        self.value_support_abs = support_abs
        value_min = -support_abs
        value_max = support_abs
        self.config.value_min = value_min
        self.config.value_max = value_max
        self.model.set_value_support(value_min, value_max)
        self.target_model.set_value_support(value_min, value_max)

    def _maybe_expand_value_support(self, episode_return: np.ndarray, episode_steps: int) -> None:
        if not self.config.adaptive_value_support:
            return
        if episode_steps <= 0:
            return
        mean_step_returns = np.asarray(episode_return, dtype=np.float32) / float(max(episode_steps, 1))
        observed_abs = float(np.max(np.abs(mean_step_returns))) * self.discount_horizon
        target_abs = observed_abs * (1.0 + max(self.config.adaptive_value_margin, 0.0))
        if not np.isfinite(target_abs) or target_abs <= self.value_support_abs * 1.05:
            return
        self._set_value_support(target_abs)
        self._progress_write(
            "[adaptive-support] "
            f"expanded critic support to [{self.config.value_min:.1f}, {self.config.value_max:.1f}] "
            f"from episode_return={np.asarray(episode_return, dtype=np.float32).round(2).tolist()}"
        )

    def _progress_enabled(self) -> bool:
        return bool(self.config.show_progress and tqdm is not None and sys.stderr.isatty())

    def _make_progress_bar(self):
        if not self._progress_enabled():
            return None
        return tqdm(
            total=int(self.config.total_steps),
            initial=int(self.total_env_steps),
            desc="BECON train",
            unit="step",
            dynamic_ncols=True,
            leave=True,
        )

    def _progress_write(self, message: str) -> None:
        if self._progress_bar is not None:
            self._progress_bar.write(message)
        else:
            print(message)

    def _update_progress_postfix(self) -> None:
        if self._progress_bar is None:
            return
        self._progress_bar.set_postfix(
            episode=self.episodes,
            updates=self.total_updates,
            refresh=False,
        )

    def _build_eval_preferences(self) -> np.ndarray:
        if self.config.eval_preference_scheme == "cola":
            try:
                return cola_preference_grid(self.env_info.reward_dim)
            except ValueError:
                # COLA's dense grid is only defined up to 6 objectives. High
                # dimensional suites such as Building-9d use the generic grid.
                return preference_grid(self.env_info.reward_dim, max_points=self.config.eval_preferences)
        return preference_grid(self.env_info.reward_dim, max_points=self.config.eval_preferences)

    def _test_config_payload(self) -> Dict[str, object]:
        prefs = self._build_eval_preferences()
        ref_point = resolve_reference_point(self.env_info.env_id, self.env_info.reward_dim)
        return {
            "env_id": self.env_info.env_id,
            "reward_dim": int(self.env_info.reward_dim),
            "eval_preference_scheme": self.config.eval_preference_scheme,
            "eval_preferences": int(len(prefs)),
            "eval_episodes": int(self.config.eval_episodes),
            "use_story_eval": bool(self.config.use_story_eval),
            "story_eval_episodes": int(self.config.story_eval_episodes),
            "story_eval_adaptation_window": int(self.config.story_eval_adaptation_window),
            "preference_observation_noise": float(self.config.preference_observation_noise),
            "budget_observation_delay": int(self.config.budget_observation_delay),
            "budget_observation_noise": float(self.config.budget_observation_noise),
            "history_length": int(self.config.history_length),
            "belief_encoder": self.config.belief_encoder,
            "belief_transformer_heads": int(self.config.belief_transformer_heads),
            "belief_transformer_layers": int(self.config.belief_transformer_layers),
            "belief_tcn_layers": int(self.config.belief_tcn_layers),
            "belief_tcn_kernel_size": int(self.config.belief_tcn_kernel_size),
            "intent_dim": int(self.config.intent_dim),
            "use_intent": bool(self.config.use_intent),
            "intent_mix": float(self.config.intent_mix),
            "use_feasibility": bool(self.config.use_feasibility),
            "belief_kl_coef": float(self.config.belief_kl_coef),
            "active_query_coef": float(self.config.active_query_coef),
            "constraint_warmup_steps": int(self.config.constraint_warmup_steps),
            "budget_utilization_coef": float(self.config.budget_utilization_coef),
            "budget_utilization_target": float(self.config.budget_utilization_target),
            "dual_mode": self.config.dual_mode,
            "fixed_dual_penalty": float(self.config.fixed_dual_penalty),
            "reference_point": ref_point.tolist(),
        }

    def _write_test_config(self) -> None:
        payload = self._test_config_payload()
        for path in (
            self.output_dir / "test_config.json",
            self.results_dir / "test_config.json",
        ):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)

    def _format_array(self, values: np.ndarray) -> str:
        return np.array2string(np.asarray(values, dtype=np.float32), precision=4, separator=" ", suppress_small=False)

    def _build_transition_feature(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward_vec: np.ndarray,
        preference: np.ndarray,
        constraint: float,
        budget: float,
    ) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(state, dtype=np.float32).reshape(-1),
                np.asarray(action, dtype=np.float32).reshape(-1),
                np.asarray(reward_vec, dtype=np.float32).reshape(-1),
                np.asarray(preference, dtype=np.float32).reshape(-1),
                np.asarray([constraint, budget], dtype=np.float32),
            ],
            axis=0,
        ).astype(np.float32)

    def _effective_history_window_length(self) -> int:
        return max(int(self.config.history_length), 1)

    def _empty_history_window(self) -> np.ndarray:
        return np.zeros((self._effective_history_window_length(), self.history_feature_dim), dtype=np.float32)

    def _history_snapshot(self, history: deque[np.ndarray]) -> tuple[np.ndarray, int]:
        if self.config.history_length <= 0:
            return self._empty_history_window(), 0
        items = list(history)[-self.config.history_length :]
        window = self._empty_history_window()
        if items:
            window[-len(items) :] = np.asarray(items, dtype=np.float32)
        return window, len(items)

    def _history_snapshot_with_append(self, history: deque[np.ndarray], feature: np.ndarray) -> tuple[np.ndarray, int]:
        if self.config.history_length <= 0:
            return self._empty_history_window(), 0
        items = list(history)[-(self.config.history_length - 1) :] if self.config.history_length > 1 else []
        items = [*items, np.asarray(feature, dtype=np.float32)]
        window = self._empty_history_window()
        if items:
            window[-len(items) :] = np.asarray(items, dtype=np.float32)
        return window, len(items)

    def _normalize_preference_tensor(self, preferences: torch.Tensor, objective_masks: torch.Tensor) -> torch.Tensor:
        base = preferences.clamp_min(0.0) * objective_masks
        base = base + objective_masks * 1e-8
        return base / torch.clamp(base.sum(dim=-1, keepdim=True), min=1e-8)

    def _wandb_log(self, metrics: Dict[str, object], step: Optional[int] = None) -> None:
        if self.wandb_run is None:
            return
        payload = {}
        for key, value in metrics.items():
            if isinstance(value, np.ndarray):
                flat = np.asarray(value, dtype=np.float32).reshape(-1)
                for idx, item in enumerate(flat):
                    payload[f"{key}_{idx}"] = float(item)
            elif isinstance(value, (list, tuple)):
                flat = np.asarray(value, dtype=np.float32).reshape(-1)
                for idx, item in enumerate(flat):
                    payload[f"{key}_{idx}"] = float(item)
            elif isinstance(value, (np.floating, np.integer)):
                payload[key] = float(value)
            else:
                payload[key] = value
        if payload:
            self.wandb_run.log(payload, step=self.total_env_steps if step is None else step)

    def _log_episode(self, summary: Dict[str, object]) -> None:
        self._wandb_log(
            {
                "episode/index": summary["episode"],
                "episode/steps": summary["episode_steps"],
                "episode/reward": summary["episode_return"],
                "episode/reward_mean": summary["episode_return_mean"],
                "episode/constraint_mean": summary["episode_cost_mean"],
                "episode/budget_mean": summary["episode_budget_mean"],
                "episode/budget_start": summary["budget_start"],
                "episode/budget_end": summary["budget_end"],
                "episode/preference_start": summary["preference_start"],
                "episode/preference_end": summary["preference_end"],
                "episode/observed_preference_l1": summary.get("observed_preference_l1", 0.0),
                "episode/observed_budget_mae": summary.get("observed_budget_mae", 0.0),
                "episode/time_per_step": summary["time_per_step"],
                "episode/env_steps": self.total_env_steps,
            }
        )

    def _log_train_summary(self, summary: Dict[str, float]) -> None:
        self._wandb_log({f"train/{key}": value for key, value in summary.items()})

    def _log_eval_summary(self, metrics: Dict[str, float]) -> None:
        self._wandb_log({f"eval/{key}": value for key, value in metrics.items()})

    def _finish_wandb(self) -> None:
        if self.wandb_run is None or self._wandb_finished:
            return
        try:
            self.wandb_run.finish()
        except Exception:
            pass
        self._wandb_finished = True

    def _format_episode_summary(self, summary: Dict[str, object]) -> str:
        return (
            f"episode: {int(summary['episode']):<5} "
            f"episode steps: {int(summary['episode_steps']):<4} "
            f"episode weight start: {self._format_array(summary['preference_start'])} "
            f"episode weight end: {self._format_array(summary['preference_end'])} "
            f"budget start: {float(summary['budget_start']):.4f} "
            f"budget avg: {float(summary['episode_budget_mean']):.4f} "
            f"obs pref err: {float(summary.get('observed_preference_l1', 0.0)):.4f} "
            f"obs budget err: {float(summary.get('observed_budget_mae', 0.0)):.4f} "
            f"rl reward: {self._format_array(summary['episode_return'])} "
            f"constraint avg: {float(summary['episode_cost_mean']):.4f} "
            f"cost avg time {float(summary['time_per_step']):.6f}"
        )

    def _seed_everything(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _reset_env(self, env: gym.Env):
        output = env.reset()
        return output[0] if isinstance(output, tuple) else output

    def _step_env(self, env: gym.Env, action: np.ndarray):
        output = env.step(action)
        if len(output) == 5:
            next_state, reward, terminated, truncated, info = output
            return next_state, reward, terminated or truncated, info
        next_state, reward, done, info = output
        return next_state, reward, done, info

    def _sample_preference(self) -> np.ndarray:
        # P2: use coverage-based curriculum with probability curriculum_prob
        if (
            self.coverage_buffer is not None
            and self.rng.random() < self.config.curriculum_prob
        ):
            preference = self.coverage_buffer.sample(rng=self.rng)
        else:
            preference = sample_preference(self.rng, self.env_info.reward_dim, self.env_info.env_id)
        return self._normalize_preference(preference)

    def _normalize_preference(self, preference: np.ndarray) -> np.ndarray:
        preference = np.asarray(preference, dtype=np.float32)
        preference = np.clip(preference, 0.0, None) * self.env_info.objective_mask
        preference = preference + self.env_info.objective_mask * 1e-8
        preference /= np.clip(preference.sum(), 1e-8, None)
        return preference.astype(np.float32)

    def _sample_budget(self) -> float:
        base_budget = float(self.config.budget)
        if not self.config.dynamic_budget:
            return base_budget
        lower = self.config.budget_min
        upper = self.config.budget_max
        if lower is None and upper is None:
            if base_budget > 0.0:
                lower = 0.5 * base_budget
                upper = 1.5 * base_budget
            else:
                lower = 0.0
                upper = 1.0
        elif lower is None:
            lower = min(base_budget, upper)
        elif upper is None:
            upper = max(base_budget, lower)
        lower = float(max(0.0, lower))
        upper = float(max(lower + 1e-6, upper))
        return float(self.rng.uniform(lower, upper))

    def _nominal_budget(self) -> float:
        if self.config.dynamic_budget and self.config.budget_min is not None and self.config.budget_max is not None:
            return 0.5 * (float(self.config.budget_min) + float(self.config.budget_max))
        return float(self.config.budget)

    def _observe_preference(self, hidden_preference: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        hidden_preference = np.asarray(hidden_preference, dtype=np.float32)
        noise_std = float(max(self.config.preference_observation_noise, 0.0))
        if noise_std <= 0.0:
            return hidden_preference.copy()
        generator = self.rng if rng is None else rng
        noisy = hidden_preference + generator.normal(0.0, noise_std, size=hidden_preference.shape).astype(np.float32)
        return self._normalize_preference(noisy)

    def _observe_budget_value(self, hidden_budget: float, rng: Optional[np.random.Generator] = None) -> float:
        noise_std = float(max(self.config.budget_observation_noise, 0.0))
        observed = float(hidden_budget)
        if noise_std > 0.0:
            generator = self.rng if rng is None else rng
            observed += float(generator.normal(0.0, noise_std))
        return float(max(0.0, observed))

    def _reset_observation_context(self) -> None:
        self.budget_observation_history.clear()
        for _ in range(max(int(self.config.budget_observation_delay), 0) + 1):
            self.budget_observation_history.append(float(self.current_budget))
        self.current_observed_preference = self._observe_preference(self.current_preference)
        self.current_observed_budget = self._observe_budget_value(self.budget_observation_history[0])

    def _refresh_observation_context(self) -> None:
        self.budget_observation_history.append(float(self.current_budget))
        delayed_budget = self.budget_observation_history[0]
        self.current_observed_preference = self._observe_preference(self.current_preference)
        self.current_observed_budget = self._observe_budget_value(delayed_budget)

    def _story_observed_budget(
        self,
        budget_history: deque[float],
        hidden_budget: float,
        rng: np.random.Generator,
    ) -> float:
        budget_history.append(float(hidden_budget))
        return self._observe_budget_value(budget_history[0], rng=rng)

    def _should_refresh(self, interval: int) -> bool:
        return interval > 0 and self.episode_steps > 0 and self.episode_steps % interval == 0

    def _refresh_rollout_preference(self) -> None:
        if self.config.preference_mode == "episode":
            return
        if not self._should_refresh(self.config.preference_refresh_steps):
            return
        sampled = self._sample_preference()
        if self.config.preference_mode == "step":
            self.current_preference = sampled
            return
        drift = float(np.clip(self.config.preference_drift, 0.0, 1.0))
        blended = (1.0 - drift) * self.current_preference + drift * sampled
        self.current_preference = self._normalize_preference(blended)

    def _refresh_rollout_budget(self) -> None:
        if not self.config.dynamic_budget:
            return
        if not self._should_refresh(self.config.budget_refresh_steps):
            return
        sampled = self._sample_budget()
        drift = float(np.clip(self.config.budget_drift, 0.0, 1.0))
        self.current_budget = float((1.0 - drift) * self.current_budget + drift * sampled)

    def _objective_masks(self, batch_size: int) -> torch.Tensor:
        mask = np.repeat(self.env_info.objective_mask[None, :], batch_size, axis=0)
        return torch.tensor(mask, device=self.device, dtype=torch.float32)

    def _action_masks(self, batch_size: int) -> torch.Tensor:
        mask = np.repeat(self.env_info.action_mask[None, :], batch_size, axis=0)
        return torch.tensor(mask, device=self.device, dtype=torch.float32)

    def _sample_training_preferences(self, batch_size: int) -> torch.Tensor:
        prefs = np.stack([self._sample_preference() for _ in range(batch_size)], axis=0)
        return torch.tensor(prefs, device=self.device, dtype=torch.float32)

    def _effective_preferences(
        self,
        preferences: torch.Tensor,
        objective_masks: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.blend_preferences(preferences, objective_masks, budgets, intents=intents)

    def _intent_context(
        self,
        histories: torch.Tensor,
        history_lengths: torch.Tensor,
        observed_preferences: torch.Tensor,
        observed_budgets: torch.Tensor,
        objective_masks: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if not self.context_active:
            zero_intents = self.model.zero_intent(observed_preferences.shape[0], observed_preferences.device, observed_preferences.dtype)
            zero_scalar = torch.zeros((observed_preferences.shape[0], 1), device=observed_preferences.device, dtype=observed_preferences.dtype)
            fused_preferences = self._normalize_preference_tensor(observed_preferences, objective_masks)
            model_budgets = observed_budgets if self.config.use_feasibility else zero_scalar
            effective_preferences = self._effective_preferences(
                fused_preferences,
                objective_masks,
                model_budgets,
                intents=zero_intents,
            )
            return {
                "intents": zero_intents,
                "belief_mean": zero_intents,
                "belief_logvar": zero_intents,
                "belief_std": zero_intents,
                "belief_uncertainty": zero_scalar,
                "belief_confidence": torch.ones_like(zero_scalar),
                "adaptive_mix": zero_scalar,
                "inferred_preferences": fused_preferences,
                "inferred_budgets": model_budgets,
                "fused_preferences": fused_preferences,
                "fused_budgets": model_budgets,
                "effective_preferences": effective_preferences,
            }
        has_history = history_lengths.view(-1, 1).gt(0).to(observed_preferences.dtype)
        mix = float(np.clip(self.config.intent_mix, 0.0, 1.0))
        if self.config.fusion_mode == "recurrent_concat":
            belief_state = self.model.infer_belief(histories, history_lengths)
            zero_scalar = torch.zeros((observed_preferences.shape[0], 1), device=observed_preferences.device, dtype=observed_preferences.dtype)
            fused_preferences = self._normalize_preference_tensor(observed_preferences, objective_masks)
            model_budgets = observed_budgets if self.config.use_feasibility else zero_scalar
            effective_preferences = self._effective_preferences(
                fused_preferences,
                objective_masks,
                model_budgets,
                intents=belief_state.sample,
            )
            return {
                "intents": belief_state.sample,
                "belief_mean": belief_state.mean,
                "belief_logvar": belief_state.logvar,
                "belief_std": belief_state.std,
                "belief_uncertainty": belief_state.uncertainty,
                "belief_confidence": has_history,
                "adaptive_mix": zero_scalar,
                "inferred_preferences": fused_preferences,
                "inferred_budgets": model_budgets,
                "fused_preferences": fused_preferences,
                "fused_budgets": model_budgets,
                "effective_preferences": effective_preferences,
            }
        belief_state, inferred_preferences, inferred_budgets = self.model.infer_preference_budget(
            histories,
            history_lengths,
            objective_masks,
        )
        if self.config.fusion_mode == "fixed":
            confidence = has_history
            adaptive_mix = mix * has_history
        elif self.config.fusion_mode in {"uncertainty", "shuffled_uncertainty"}:
            # P1: per-objective adaptive mixing when factored uncertainty is available
            if belief_state.uncertainty_per_obj is not None:
                # uncertainty_per_obj: [batch, reward_dim] → per-dim confidence
                uncertainty_per_obj = belief_state.uncertainty_per_obj
                if self.config.fusion_mode == "shuffled_uncertainty" and uncertainty_per_obj.shape[0] > 1:
                    uncertainty_per_obj = uncertainty_per_obj[torch.randperm(uncertainty_per_obj.shape[0], device=uncertainty_per_obj.device)]
                adaptive_mix_vec = mix * torch.exp(-uncertainty_per_obj) * has_history
                # Scalar aggregate for logging
                confidence = adaptive_mix_vec.mean(dim=-1, keepdim=True)
                adaptive_mix = adaptive_mix_vec          # [batch, K] — used for pref blending
            else:
                uncertainty = belief_state.uncertainty
                if self.config.fusion_mode == "shuffled_uncertainty" and uncertainty.shape[0] > 1:
                    uncertainty = uncertainty[torch.randperm(uncertainty.shape[0], device=uncertainty.device)]
                confidence = torch.exp(-uncertainty) * has_history
                adaptive_mix = mix * confidence          # [batch, 1] — broadcast over K
        else:
            raise ValueError(f"Unsupported fusion_mode: {self.config.fusion_mode!r}")

        fused_preferences = self._normalize_preference_tensor(
            (1.0 - adaptive_mix) * observed_preferences + adaptive_mix * inferred_preferences,
            objective_masks,
        )
        budget_mix = (
            adaptive_mix.mean(dim=-1, keepdim=True)
            if adaptive_mix.dim() == 2 and adaptive_mix.shape[-1] > 1
            else adaptive_mix
        )
        if self.config.use_feasibility:
            fused_budgets = (1.0 - budget_mix) * observed_budgets + budget_mix * inferred_budgets
        else:
            inferred_budgets = torch.zeros_like(observed_budgets)
            fused_budgets = torch.zeros_like(observed_budgets)
        effective_preferences = self._effective_preferences(
            fused_preferences,
            objective_masks,
            fused_budgets,
            intents=belief_state.sample,
        )
        # Ensure adaptive_mix stored in context is always scalar [batch,1] for logging
        adaptive_mix_scalar = (
            budget_mix
        )
        return {
            "intents": belief_state.sample,
            "belief_mean": belief_state.mean,
            "belief_logvar": belief_state.logvar,
            "belief_std": belief_state.std,
            "belief_uncertainty": belief_state.uncertainty,
            "belief_confidence": confidence,
            "adaptive_mix": adaptive_mix_scalar,
            "inferred_preferences": inferred_preferences,
            "inferred_budgets": inferred_budgets,
            "fused_preferences": fused_preferences,
            "fused_budgets": fused_budgets,
            "effective_preferences": effective_preferences,
        }

    def _scalarize(self, values: torch.Tensor, preferences: torch.Tensor) -> torch.Tensor:
        return (values * preferences).sum(dim=-1, keepdim=True)

    @staticmethod
    def _spearman_corr(xs: list[float], ys: list[float]) -> float:
        if len(xs) < 2 or len(xs) != len(ys):
            return 0.0
        x = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
            return 0.0
        x_rank = np.argsort(np.argsort(x)).astype(np.float64)
        y_rank = np.argsort(np.argsort(y)).astype(np.float64)
        corr = np.corrcoef(x_rank, y_rank)[0, 1]
        return float(corr) if np.isfinite(corr) else 0.0

    def _policy_decision_with_history(
        self,
        state: np.ndarray,
        preference: np.ndarray,
        budget: float,
        history_window: np.ndarray,
        history_length: int,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray | float]]:
        state_tensor = torch.tensor(state, device=self.device, dtype=torch.float32).unsqueeze(0)
        pref_tensor = torch.tensor(preference, device=self.device, dtype=torch.float32).unsqueeze(0)
        budget_tensor = torch.tensor([[budget]], device=self.device, dtype=torch.float32)
        history_tensor = torch.tensor(history_window, device=self.device, dtype=torch.float32).unsqueeze(0)
        history_length_tensor = torch.tensor([[history_length]], device=self.device, dtype=torch.long)
        objective_masks = self._objective_masks(1)
        action_masks = self._action_masks(1)
        with torch.no_grad():
            intent_ctx = self._intent_context(
                history_tensor,
                history_length_tensor,
                pref_tensor,
                budget_tensor,
                objective_masks,
            )
            latent = self.model.encode(state_tensor)
            output = self.model.sample_action(
                latent,
                intent_ctx["effective_preferences"],
                intent_ctx["fused_budgets"],
                action_masks,
                intents=intent_ctx["intents"],
            )
            norm_action = output.mean_actions if deterministic else output.actions
            predicted_cost = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
            if self.config.use_feasibility and self.constraint_active:
                cost_logits = self.model.constraint_distribution(
                    latent,
                    norm_action,
                    intent_ctx["effective_preferences"],
                    intent_ctx["fused_budgets"],
                    intents=intent_ctx["intents"],
                )
                predicted_cost = self.model.expected_constraint_from_logits(cost_logits)
        norm_action_np = norm_action[0].cpu().numpy()
        env_action = denormalize_action(norm_action_np, self.env_info)
        diagnostics = {
            "belief_uncertainty": float(intent_ctx["belief_uncertainty"][0, 0].item()),
            "adaptive_mix": float(intent_ctx["adaptive_mix"][0, 0].item()),
            "inferred_preferences": intent_ctx["inferred_preferences"][0].detach().cpu().numpy().astype(np.float32),
            "fused_preferences": intent_ctx["fused_preferences"][0].detach().cpu().numpy().astype(np.float32),
            "inferred_budget": float(intent_ctx["inferred_budgets"][0, 0].item()),
            "fused_budget": float(intent_ctx["fused_budgets"][0, 0].item()),
            "predicted_cost": float(predicted_cost[0, 0].item()),
        }
        return norm_action_np, env_action, diagnostics

    def _select_action_with_history(
        self,
        state: np.ndarray,
        preference: np.ndarray,
        budget: float,
        history_window: np.ndarray,
        history_length: int,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.total_env_steps < self.config.start_steps and not deterministic:
            env_action = self.env.action_space.sample().astype(np.float32)
            norm_action = normalize_action(env_action, self.env_info)
            return norm_action, env_action

        norm_action_np, env_action, _ = self._policy_decision_with_history(
            state,
            preference,
            budget,
            history_window,
            history_length,
            deterministic=deterministic,
        )
        return norm_action_np, env_action

    def _select_action(
        self,
        state: np.ndarray,
        preference: np.ndarray,
        budget: float,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        history_window, history_length = self._history_snapshot(self.rollout_history)
        return self._select_action_with_history(
            state,
            preference,
            budget,
            history_window,
            history_length,
            deterministic=deterministic,
        )

    def _story_schedule(self, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        max_steps = int(max(self.env_info.max_episode_steps, 1))
        prefs = np.zeros((max_steps, self.env_info.reward_dim), dtype=np.float32)
        budgets = np.zeros((max_steps,), dtype=np.float32)
        pref_changes = np.zeros((max_steps,), dtype=np.float32)
        budget_changes = np.zeros((max_steps,), dtype=np.float32)

        current_pref = self._normalize_preference(sample_preference(rng, self.env_info.reward_dim, self.env_info.env_id))
        current_budget = float(self._nominal_budget())
        pref_refresh = max(int(self.config.preference_refresh_steps), 1)
        budget_refresh = max(int(self.config.budget_refresh_steps), 1)

        for step in range(max_steps):
            prefs[step] = current_pref
            budgets[step] = current_budget
            next_step = step + 1
            if next_step >= max_steps:
                continue

            if self.config.preference_mode != "episode" and next_step % pref_refresh == 0:
                sampled_pref = self._normalize_preference(
                    sample_preference(rng, self.env_info.reward_dim, self.env_info.env_id)
                )
                previous_pref = current_pref.copy()
                if self.config.preference_mode == "step":
                    current_pref = sampled_pref
                else:
                    drift = float(np.clip(self.config.preference_drift, 0.0, 1.0))
                    current_pref = self._normalize_preference((1.0 - drift) * current_pref + drift * sampled_pref)
                if not np.allclose(previous_pref, current_pref):
                    pref_changes[next_step] = 1.0

            if self.config.dynamic_budget and next_step % budget_refresh == 0:
                sampled_budget = self._sample_budget()
                previous_budget = current_budget
                drift = float(np.clip(self.config.budget_drift, 0.0, 1.0))
                current_budget = float((1.0 - drift) * current_budget + drift * sampled_budget)
                if abs(previous_budget - current_budget) > 1e-8:
                    budget_changes[next_step] = 1.0

        return prefs, budgets, pref_changes, budget_changes

    def _run_story_rollout(
        self,
        seed: int,
        preferences: np.ndarray,
        budgets: np.ndarray,
        pref_changes: np.ndarray,
        budget_changes: np.ndarray,
        use_history: bool,
    ) -> Dict[str, float]:
        eval_history: deque[np.ndarray] = deque(maxlen=self.config.history_length)
        observation_rng = np.random.default_rng(seed + 424242)
        budget_observation_history: deque[float] = deque(maxlen=max(int(self.config.budget_observation_delay), 0) + 1)
        initial_budget = float(budgets[0]) if len(budgets) > 0 else float(self._nominal_budget())
        for _ in range(max(int(self.config.budget_observation_delay), 0) + 1):
            budget_observation_history.append(initial_budget)
        adaptation_window = max(int(self.config.story_eval_adaptation_window), 1)
        pref_cooldown = 0
        budget_cooldown = 0

        try:
            reset_output = self.eval_env.reset(seed=seed)
            state = reset_output[0] if isinstance(reset_output, tuple) else reset_output
        except Exception:
            state = self._reset_env(self.eval_env)

        done = False
        episode_steps = 0
        total_rewards = np.zeros(self.env_info.reward_dim, dtype=np.float32)
        scalarized_return = 0.0
        total_cost = 0.0
        violations = 0.0
        observed_pref_l1 = 0.0
        observed_budget_mae = 0.0
        belief_pref_l1 = 0.0
        fused_pref_l1 = 0.0
        belief_budget_mae = 0.0
        fused_budget_mae = 0.0
        adaptive_mix_mean = 0.0
        belief_uncertainty_mean = 0.0
        post_change_pref_error = 0.0
        post_change_budget_error = 0.0
        post_change_utility = 0.0
        post_change_steps = 0
        delta_omega_exp = 0.0
        delta_omega_inf = 0.0
        delta_omega_fused = 0.0
        delta_budget_exp = 0.0
        delta_budget_inf = 0.0
        delta_budget_fused = 0.0
        epsilon_cost = 0.0
        uncertainty_values: list[float] = []
        delta_inf_values: list[float] = []

        while not done and episode_steps < self.env_info.max_episode_steps:
            pref = preferences[min(episode_steps, len(preferences) - 1)]
            budget = float(budgets[min(episode_steps, len(budgets) - 1)])
            observed_pref = self._observe_preference(pref, rng=observation_rng)
            observed_budget = self._story_observed_budget(budget_observation_history, budget, rng=observation_rng)
            observed_pref_l1 += float(np.abs(observed_pref - pref).mean())
            observed_budget_mae += abs(observed_budget - budget)
            if pref_changes[min(episode_steps, len(pref_changes) - 1)] > 0.0:
                pref_cooldown = adaptation_window
            if budget_changes[min(episode_steps, len(budget_changes) - 1)] > 0.0:
                budget_cooldown = adaptation_window

            if use_history:
                history_window, history_length = self._history_snapshot(eval_history)
            else:
                history_window = self._empty_history_window()
                history_length = 0

            prev_state = np.asarray(state, dtype=np.float32).copy()
            norm_action, env_action, diagnostics = self._policy_decision_with_history(
                state,
                observed_pref,
                observed_budget,
                history_window,
                history_length,
                deterministic=True,
            )
            state, reward, done, info = self._step_env(self.eval_env, env_action.astype(np.float32))
            reward_vec = extract_reward_vector(reward, info, self.env_info.reward_dim)
            constraint = extract_constraint_value(reward_vec, info, env_action, self.env_info)

            total_rewards += reward_vec
            scalarized_return += float(np.dot(pref, reward_vec))
            total_cost += float(constraint)
            violations += float(constraint > budget + 1e-6)

            if use_history:
                inferred_pref = np.asarray(diagnostics["inferred_preferences"], dtype=np.float32)
                fused_pref = np.asarray(diagnostics["fused_preferences"], dtype=np.float32)
                observed_pref_l2 = float(np.linalg.norm(observed_pref - pref, ord=2))
                inferred_pref_l2 = float(np.linalg.norm(inferred_pref - pref, ord=2))
                fused_pref_l2 = float(np.linalg.norm(fused_pref - pref, ord=2))
                observed_budget_abs = abs(observed_budget - budget)
                inferred_budget_abs = abs(float(diagnostics["inferred_budget"]) - budget)
                fused_budget_abs = abs(float(diagnostics["fused_budget"]) - budget)
                belief_pref_l1 += float(np.abs(inferred_pref - pref).mean())
                fused_pref_l1 += float(np.abs(fused_pref - pref).mean())
                belief_budget_mae += inferred_budget_abs
                fused_budget_mae += fused_budget_abs
                adaptive_mix_mean += float(diagnostics["adaptive_mix"])
                belief_uncertainty_mean += float(diagnostics["belief_uncertainty"])
                delta_omega_exp += observed_pref_l2
                delta_omega_inf += inferred_pref_l2
                delta_omega_fused += fused_pref_l2
                delta_budget_exp += observed_budget_abs
                delta_budget_inf += inferred_budget_abs
                delta_budget_fused += fused_budget_abs
                epsilon_cost += abs(float(diagnostics["predicted_cost"]) - float(constraint))
                uncertainty_values.append(float(diagnostics["belief_uncertainty"]))
                delta_inf_values.append(inferred_pref_l2)
                if pref_cooldown > 0:
                    post_change_pref_error += float(np.abs(fused_pref - pref).mean())
                if budget_cooldown > 0:
                    post_change_budget_error += fused_budget_abs
                if pref_cooldown > 0 or budget_cooldown > 0:
                    post_change_utility += float(np.dot(pref, reward_vec))
                    post_change_steps += 1

            if use_history:
                eval_history.append(
                    self._build_transition_feature(
                        state=prev_state,
                        action=norm_action,
                        reward_vec=reward_vec,
                        preference=observed_pref,
                        constraint=constraint,
                        budget=observed_budget,
                    )
                )

            pref_cooldown = max(pref_cooldown - 1, 0)
            budget_cooldown = max(budget_cooldown - 1, 0)
            episode_steps += 1

        denom = float(max(episode_steps, 1))
        metrics = {
            "scalarized_return": float(scalarized_return),
            "scalarized_return_per_step": float(scalarized_return / denom),
            "mean_cost": float(total_cost / denom),
            "violation_rate": float(violations / denom),
            "episode_steps": float(episode_steps),
            "observed_pref_l1": float(observed_pref_l1 / denom),
            "observed_budget_mae": float(observed_budget_mae / denom),
            "preference_shift_mean": float(np.abs(np.diff(preferences[: max(episode_steps, 1)], axis=0)).sum(axis=-1).mean()) if episode_steps > 1 else 0.0,
            "budget_shift_mean": float(np.abs(np.diff(budgets[: max(episode_steps, 1)])).mean()) if episode_steps > 1 else 0.0,
        }
        if use_history:
            metrics.update(
                {
                    "belief_pref_l1": float(belief_pref_l1 / denom),
                    "fused_pref_l1": float(fused_pref_l1 / denom),
                    "belief_budget_mae": float(belief_budget_mae / denom),
                    "fused_budget_mae": float(fused_budget_mae / denom),
                    "adaptive_mix_mean": float(adaptive_mix_mean / denom),
                    "belief_uncertainty_mean": float(belief_uncertainty_mean / denom),
                    "post_change_pref_error": float(post_change_pref_error / max(post_change_steps, 1)),
                    "post_change_budget_error": float(post_change_budget_error / max(post_change_steps, 1)),
                    "post_change_utility": float(post_change_utility / max(post_change_steps, 1)),
                    "delta_omega": float(delta_omega_fused / denom),
                    "delta_budget": float(delta_budget_fused / denom),
                    "epsilon_cost": float(epsilon_cost / denom),
                    "delta_omega_exp": float(delta_omega_exp / denom),
                    "delta_omega_inf": float(delta_omega_inf / denom),
                    "delta_omega_fused": float(delta_omega_fused / denom),
                    "delta_budget_exp": float(delta_budget_exp / denom),
                    "delta_budget_inf": float(delta_budget_inf / denom),
                    "delta_budget_fused": float(delta_budget_fused / denom),
                    "gate_alpha_mean": float(adaptive_mix_mean / denom),
                    "uncertainty_mean": float(belief_uncertainty_mean / denom),
                    "uncertainty_delta_omega_inf_spearman": self._spearman_corr(uncertainty_values, delta_inf_values),
                }
            )
        return metrics

    def evaluate_story(self, step: int) -> Dict[str, object]:
        del step
        episodes = max(int(self.config.story_eval_episodes), 0)
        if not self.config.use_story_eval or episodes <= 0:
            return {"metrics": {}, "episodes": []}

        self.model.eval()
        per_episode = []
        full_metrics = defaultdict(list)
        observed_only_metrics = defaultdict(list)
        try:
            for episode_idx in range(episodes):
                schedule_seed = self.config.seed + 100000 + episode_idx
                preferences, budgets, pref_changes, budget_changes = self._story_schedule(schedule_seed)
                full = self._run_story_rollout(
                    seed=self.config.seed + 200000 + episode_idx,
                    preferences=preferences,
                    budgets=budgets,
                    pref_changes=pref_changes,
                    budget_changes=budget_changes,
                    use_history=True,
                )
                observed_only = self._run_story_rollout(
                    seed=self.config.seed + 200000 + episode_idx,
                    preferences=preferences,
                    budgets=budgets,
                    pref_changes=pref_changes,
                    budget_changes=budget_changes,
                    use_history=False,
                )
                for key, value in full.items():
                    full_metrics[key].append(float(value))
                for key, value in observed_only.items():
                    observed_only_metrics[key].append(float(value))
                per_episode.append(
                    {
                        "episode": int(episode_idx),
                        "schedule_seed": int(schedule_seed),
                        "preference_changes": int(pref_changes.sum()),
                        "budget_changes": int(budget_changes.sum()),
                        "full_history": full,
                        "observed_only": observed_only,
                    }
                )
        finally:
            self.model.train()

        metrics: Dict[str, float] = {}
        for key, values in full_metrics.items():
            metrics[f"story_full_{key}"] = float(np.mean(values))
        for key, values in observed_only_metrics.items():
            metrics[f"story_observed_only_{key}"] = float(np.mean(values))
        if "story_full_scalarized_return_per_step" in metrics and "story_observed_only_scalarized_return_per_step" in metrics:
            metrics["story_history_gain"] = (
                metrics["story_full_scalarized_return_per_step"]
                - metrics["story_observed_only_scalarized_return_per_step"]
            )
        if "story_full_mean_cost" in metrics and "story_observed_only_mean_cost" in metrics:
            metrics["story_history_cost_delta"] = (
                metrics["story_full_mean_cost"] - metrics["story_observed_only_mean_cost"]
            )
        if "story_full_violation_rate" in metrics and "story_observed_only_violation_rate" in metrics:
            metrics["story_history_violation_delta"] = (
                metrics["story_full_violation_rate"] - metrics["story_observed_only_violation_rate"]
            )
        if "story_full_delta_omega" in metrics:
            metrics["delta_omega"] = metrics["story_full_delta_omega"]
        if "story_full_delta_budget" in metrics:
            metrics["delta_budget"] = metrics["story_full_delta_budget"]
        if "story_full_epsilon_cost" in metrics:
            metrics["epsilon_cost"] = metrics["story_full_epsilon_cost"]
        if "story_full_delta_omega_exp" in metrics:
            metrics["delta_exp"] = metrics["story_full_delta_omega_exp"]
        elif "story_full_observed_pref_l1" in metrics:
            metrics["delta_exp"] = metrics["story_full_observed_pref_l1"]
        if "story_full_delta_omega_inf" in metrics:
            metrics["delta_inf"] = metrics["story_full_delta_omega_inf"]
        elif "story_full_belief_pref_l1" in metrics:
            metrics["delta_inf"] = metrics["story_full_belief_pref_l1"]
        if "story_full_delta_omega_fused" in metrics:
            metrics["delta_fused"] = metrics["story_full_delta_omega_fused"]
        elif "story_full_fused_pref_l1" in metrics:
            metrics["delta_fused"] = metrics["story_full_fused_pref_l1"]
        if "story_full_gate_alpha_mean" in metrics:
            metrics["gate_alpha_mean"] = metrics["story_full_gate_alpha_mean"]
        if "story_full_uncertainty_mean" in metrics:
            metrics["uncertainty_mean"] = metrics["story_full_uncertainty_mean"]
        if "story_full_uncertainty_delta_omega_inf_spearman" in metrics:
            metrics["uncertainty_delta_omega_inf_spearman"] = metrics["story_full_uncertainty_delta_omega_inf_spearman"]
        if "story_full_scalarized_return_per_step" in metrics:
            metrics["sr"] = metrics["story_full_scalarized_return_per_step"]
        return {"metrics": metrics, "episodes": per_episode}

    def _project_distribution(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        next_probs: torch.Tensor,
        entropy_bonus: torch.Tensor,
    ) -> torch.Tensor:
        support = self.model.support.view(1, 1, -1)
        gamma_term = self.config.gamma * (1.0 - dones).unsqueeze(-1)
        targets = rewards.unsqueeze(-1) + gamma_term * (support + entropy_bonus.unsqueeze(-1))
        targets = targets.clamp(self.config.value_min, self.config.value_max)
        delta_z = (self.config.value_max - self.config.value_min) / max(self.config.num_atoms - 1, 1)
        b = (targets - self.config.value_min) / delta_z
        lower = b.floor().long().clamp(0, self.config.num_atoms - 1)
        upper = b.ceil().long().clamp(0, self.config.num_atoms - 1)
        same = upper == lower
        lower_weight = torch.where(same, torch.ones_like(b), upper.float() - b)
        upper_weight = torch.where(same, torch.zeros_like(b), b - lower.float())
        projection = torch.zeros_like(next_probs)
        for atom_idx in range(self.config.num_atoms):
            atom_prob = next_probs[:, :, atom_idx]
            projection.scatter_add_(2, lower[:, :, atom_idx].unsqueeze(-1), (atom_prob * lower_weight[:, :, atom_idx]).unsqueeze(-1))
            projection.scatter_add_(2, upper[:, :, atom_idx].unsqueeze(-1), (atom_prob * upper_weight[:, :, atom_idx]).unsqueeze(-1))
        return projection

    def _critic_targets(
        self,
        batch: ReplayBatch,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            next_latents = self.target_model.encode(batch.next_states)
            if self.context_active:
                next_intents = self.target_model.infer_intent(batch.next_histories, batch.next_history_lengths)
            else:
                next_intents = self.target_model.zero_intent(
                    batch.next_states.shape[0],
                    batch.next_states.device,
                    next_latents.dtype,
                )
            next_policy = self.model.sample_action(
                next_latents,
                preferences,
                budgets,
                batch.action_masks,
                intents=next_intents,
            )
            next_logits1, next_logits2 = self.target_model.critic_distribution(
                next_latents,
                next_policy.actions,
                preferences,
                budgets,
                intents=next_intents,
            )
            next_q1 = self.model.q_expectation_from_logits(next_logits1)
            next_q2 = self.model.q_expectation_from_logits(next_logits2)
            choose_q1 = (self._scalarize(next_q1, preferences) <= self._scalarize(next_q2, preferences)).unsqueeze(-1)
            next_logits = torch.where(choose_q1, next_logits1, next_logits2)
            next_probs = F.softmax(next_logits, dim=-1)
            entropy_bonus = -self.config.entropy_coef * next_policy.log_probs
            target_probs = self._project_distribution(batch.rewards, batch.dones, next_probs, entropy_bonus)
            target_values = torch.sum(target_probs * self.model.support.view(1, 1, -1), dim=-1)
            return target_probs, target_values

    def _critic_loss(
        self,
        batch: ReplayBatch,
        latents: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits1, logits2 = self.model.critic_distribution(
            latents,
            batch.actions,
            preferences,
            budgets,
            intents=intents,
        )
        current_q1 = self.model.q_expectation_from_logits(logits1)
        current_q2 = self.model.q_expectation_from_logits(logits2)
        target_probs, target_values = self._critic_targets(batch, preferences, budgets)
        log_probs1 = F.log_softmax(logits1, dim=-1)
        log_probs2 = F.log_softmax(logits2, dim=-1)
        per_obj1 = -(target_probs * log_probs1).sum(dim=-1)
        per_obj2 = -(target_probs * log_probs2).sum(dim=-1)
        q1_loss = (((per_obj1 * preferences).sum(dim=-1, keepdim=True)) * batch.weights).mean()
        q2_loss = (((per_obj2 * preferences).sum(dim=-1, keepdim=True)) * batch.weights).mean()
        td_error = ((current_q1 - target_values).abs() + (current_q2 - target_values).abs()) * 0.5
        priorities = (td_error * preferences).sum(dim=-1)
        return q1_loss, q2_loss, current_q1, current_q2, priorities

    def _discretize_costs(self, costs: torch.Tensor) -> torch.Tensor:
        """Convert scalar costs → soft probability targets over cost_support.

        Uses linear interpolation between neighbouring atoms (same scheme as
        the Bellman distribution projection) so the target is always a valid
        probability distribution.  Returns [batch, num_cost_atoms].
        """
        cost_max = float(self.config.cost_max)
        n = int(self.config.num_cost_atoms)
        delta = cost_max / max(n - 1, 1)
        costs_clamped = costs.clamp(0.0, cost_max).squeeze(-1)   # [batch]
        b = costs_clamped / delta                                  # [batch]
        lower = b.floor().long().clamp(0, n - 1)
        upper = b.ceil().long().clamp(0, n - 1)
        same = (upper == lower)
        lower_w = torch.where(same, torch.ones_like(b), upper.float() - b)
        upper_w = torch.where(same, torch.zeros_like(b), b - lower.float())
        target = torch.zeros(costs_clamped.shape[0], n, device=costs.device, dtype=costs.dtype)
        target.scatter_add_(1, lower.unsqueeze(1), lower_w.unsqueeze(1))
        target.scatter_add_(1, upper.unsqueeze(1), upper_w.unsqueeze(1))
        return target

    def _constraint_loss(
        self,
        batch: ReplayBatch,
        latents: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # P3: distributional constraint — cross-entropy on cost distribution
        cost_logits = self.model.constraint_distribution(
            latents,
            batch.actions,
            preferences,
            budgets,
            intents=intents,
        )                                                          # [batch, num_cost_atoms]
        target_probs = self._discretize_costs(batch.constraints)   # [batch, num_cost_atoms]
        log_probs = F.log_softmax(cost_logits, dim=-1)
        per_sample = -(target_probs * log_probs).sum(dim=-1, keepdim=True)  # [batch, 1]
        loss = (per_sample * batch.weights).mean()
        predicted_mean = self.model.expected_constraint_from_logits(cost_logits)  # [batch, 1]
        predicted_cvar = self.model.cvar_constraint(cost_logits)   # [batch, 1]
        return loss, predicted_mean, predicted_cvar

    def _contrastive_loss(self, predicted_next_latents: torch.Tensor, target_next_latents: torch.Tensor) -> torch.Tensor:
        pred_proj = self.model.project_latent(predicted_next_latents)
        target_proj = self.model.project_latent(target_next_latents)
        logits = (pred_proj @ target_proj.t()) / max(self.config.contrastive_temperature, 1e-6)
        labels = torch.arange(logits.shape[0], device=self.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

    def _pcgrad_step(self, optimizer: torch.optim.Optimizer, losses: list[torch.Tensor], params: list[torch.nn.Parameter]) -> None:
        valid_losses = [loss for loss in losses if loss is not None]
        if not valid_losses:
            return
        grads = []
        for idx, loss in enumerate(valid_losses):
            grads.append(
                [
                    torch.zeros_like(param) if grad is None else grad.detach().clone()
                    for param, grad in zip(params, torch.autograd.grad(loss, params, retain_graph=idx < len(valid_losses) - 1, allow_unused=True))
                ]
            )
        projected = []
        for grad_i in grads:
            current = [component.clone() for component in grad_i]
            for grad_j in grads:
                dot = sum((g_i * g_j).sum() for g_i, g_j in zip(current, grad_j))
                if dot < 0:
                    denom = sum((g_j * g_j).sum() for g_j in grad_j) + 1e-10
                    coeff = dot / denom
                    current = [g_i - coeff * g_j for g_i, g_j in zip(current, grad_j)]
            projected.append(current)
        optimizer.zero_grad(set_to_none=True)
        for param_idx, param in enumerate(params):
            param.grad = torch.stack([grad[param_idx] for grad in projected], dim=0).mean(dim=0)
        optimizer.step()

    def collect_step(self) -> Optional[Dict[str, float]]:
        history_window, history_length = self._history_snapshot(self.rollout_history)
        hidden_preference = self.current_preference.copy()
        hidden_budget = float(self.current_budget)
        observed_preference = self.current_observed_preference.copy()
        observed_budget = float(self.current_observed_budget)
        norm_action, env_action = self._select_action(
            self.current_state,
            observed_preference,
            observed_budget,
            deterministic=False,
        )
        next_state, reward, done, info = self._step_env(self.env, env_action.astype(np.float32))
        reward_vec = extract_reward_vector(reward, info, self.env_info.reward_dim)
        constraint = extract_constraint_value(reward_vec, info, env_action, self.env_info)
        transition_feature = self._build_transition_feature(
            self.current_state,
            norm_action,
            reward_vec,
            observed_preference,
            constraint,
            observed_budget,
        )
        next_history_window, next_history_length = self._history_snapshot_with_append(self.rollout_history, transition_feature)
        self.total_env_steps += 1
        self.episode_steps += 1
        self.episode_return += reward_vec
        self.episode_constraint += float(constraint)
        self.episode_budget_total += hidden_budget
        self.episode_observed_preference_error += float(np.abs(observed_preference - hidden_preference).mean())
        self.episode_observed_budget_error += abs(observed_budget - hidden_budget)
        timeout = self.episode_steps >= self.env_info.max_episode_steps
        done_for_training = 0.0 if timeout else float(done)
        self.replay.append(
            state=self.current_state,
            preference=observed_preference,
            hidden_preference=hidden_preference,
            action=norm_action,
            reward=reward_vec,
            next_state=next_state,
            done=done_for_training,
            constraint=constraint,
            budget=observed_budget,
            hidden_budget=hidden_budget,
            history=history_window,
            next_history=next_history_window,
            history_length=history_length,
            next_history_length=next_history_length,
            transition_feature=transition_feature,
        )
        self.rollout_history.append(transition_feature)
        self.current_state = next_state
        if done or timeout:
            elapsed = time.time() - self.episode_start_time
            episode_summary = {
                "episode": float(self.episodes + 1),
                "episode_steps": float(self.episode_steps),
                "episode_return": self.episode_return.copy(),
                "episode_return_mean": float(np.mean(self.episode_return)),
                "episode_cost_mean": float(self.episode_constraint / max(self.episode_steps, 1)),
                "episode_budget_mean": float(self.episode_budget_total / max(self.episode_steps, 1)),
                "observed_preference_l1": float(self.episode_observed_preference_error / max(self.episode_steps, 1)),
                "observed_budget_mae": float(self.episode_observed_budget_error / max(self.episode_steps, 1)),
                "preference_start": self.episode_preference_start.copy(),
                "preference_end": self.current_preference.copy(),
                "budget_start": float(self.episode_budget_start),
                "budget_end": float(self.current_budget),
                "time_per_step": float(elapsed / max(self.episode_steps, 1)),
            }
            self._maybe_expand_value_support(self.episode_return, self.episode_steps)
            # P2: update coverage buffer with episode utility
            if self.coverage_buffer is not None:
                utility = float(np.dot(self.episode_return, self.episode_preference_start))
                self.coverage_buffer.update(self.episode_preference_start, utility)
            self.episodes += 1
            self.current_state = self._reset_env(self.env)
            self.current_preference = self._sample_preference()
            self.current_budget = self._sample_budget()
            self.episode_steps = 0
            self.episode_return = np.zeros(self.env_info.reward_dim, dtype=np.float32)
            self.episode_constraint = 0.0
            self.episode_budget_total = 0.0
            self.episode_observed_preference_error = 0.0
            self.episode_observed_budget_error = 0.0
            self.rollout_history.clear()
            self.episode_preference_start = self.current_preference.copy()
            self.episode_budget_start = float(self.current_budget)
            self.episode_start_time = time.time()
            self._reset_observation_context()
            return episode_summary
        self._refresh_rollout_preference()
        self._refresh_rollout_budget()
        self._refresh_observation_context()
        return None

    def update_step(self) -> Dict[str, float]:
        batch = self.replay.sample(self.config.batch_size)
        observed_pref = batch.preferences
        target_pref = batch.hidden_preferences
        target_budget = batch.hidden_budgets
        constraint_scale = self._constraint_scale()
        intent_ctx = self._intent_context(
            batch.histories,
            batch.history_lengths,
            observed_pref,
            batch.budgets,
            batch.objective_masks,
        )
        effective_pref = intent_ctx["effective_preferences"]

        latents = self.model.encode(batch.states)
        next_latents_target = self.target_model.encode(batch.next_states).detach()
        predicted_next_latents = self.model.predict_next_latent(latents, batch.actions)
        latent_loss = F.mse_loss(predicted_next_latents, next_latents_target)
        contrastive_loss = latents.new_zeros(())
        if self.config.contrastive_coef > 0.0:
            contrastive_loss = self._contrastive_loss(predicted_next_latents, next_latents_target)

        zero_scalar = latents.new_zeros(())
        zero_column = latents.new_zeros((latents.shape[0], 1))
        intent_pref_loss = zero_scalar
        intent_budget_loss = zero_scalar
        intent_transition_loss = zero_scalar
        belief_kl_loss = zero_scalar
        probe_loss = zero_scalar
        predicted_probe = zero_column
        if self.context_active:
            next_belief_target = None
            if self.config.intent_transition_coef > 0.0 or self.probe_active:
                next_belief_target = self.target_model.infer_belief(
                    batch.next_histories,
                    batch.next_history_lengths,
                    sample=False,
                )
            if self.config.intent_coef > 0.0:
                intent_pref_loss = F.mse_loss(intent_ctx["inferred_preferences"], target_pref)
                if self.config.use_feasibility:
                    intent_budget_loss = F.mse_loss(intent_ctx["inferred_budgets"], target_budget)
            if self.config.intent_transition_coef > 0.0 and next_belief_target is not None:
                next_intent_target = next_belief_target.mean.detach()
                predicted_next_intent = self.model.predict_next_intent(intent_ctx["intents"], batch.transition_features)
                intent_transition_loss = F.mse_loss(predicted_next_intent, next_intent_target)
            if self.config.belief_kl_coef > 0.0:
                belief_kl_loss = -0.5 * (
                    1.0
                    + intent_ctx["belief_logvar"]
                    - intent_ctx["belief_mean"].pow(2)
                    - intent_ctx["belief_logvar"].exp()
                ).sum(dim=-1).mean()
            if self.probe_active and next_belief_target is not None:
                probe_targets = torch.relu(intent_ctx["belief_uncertainty"].detach() - next_belief_target.uncertainty.detach())
                predicted_probe = self.model.probe_value(
                    latents,
                    batch.actions,
                    effective_pref,
                    intent_ctx["fused_budgets"],
                    intents=intent_ctx["intents"],
                    uncertainties=intent_ctx["belief_uncertainty"],
                )
                probe_loss = (F.mse_loss(predicted_probe, probe_targets, reduction="none") * batch.weights).mean()
        context_loss = (
            self.config.intent_coef * (intent_pref_loss + intent_budget_loss)
            + self.config.intent_transition_coef * intent_transition_loss
            + self.config.belief_kl_coef * belief_kl_loss
            + probe_loss
        )

        q1_loss, q2_loss, _, _, priorities = self._critic_loss(
            batch,
            latents,
            effective_pref,
            intent_ctx["fused_budgets"],
            intent_ctx["intents"],
        )
        critic_loss = q1_loss + q2_loss
        predicted_costs = zero_column
        predicted_costs_cvar = zero_column
        constraint_loss = zero_scalar
        if self.config.use_feasibility and self.constraint_active:
            constraint_loss, predicted_costs, predicted_costs_cvar = self._constraint_loss(
                batch,
                latents,
                effective_pref,
                intent_ctx["fused_budgets"],
                intent_ctx["intents"],
            )
        temporal_loss = self.config.latent_coef * latent_loss + self.config.contrastive_coef * contrastive_loss
        regularizer_loss = temporal_loss + context_loss + constraint_scale * self.config.constraint_coef * constraint_loss
        main_loss = critic_loss + regularizer_loss

        if self.config.use_pcgrad:
            self._pcgrad_step(self.main_optimizer, [critic_loss, regularizer_loss], self.main_params)
        else:
            self.main_optimizer.zero_grad(set_to_none=True)
            main_loss.backward()
            self.main_optimizer.step()

        with torch.no_grad():
            detached_pref = effective_pref.detach()
            detached_budgets = intent_ctx["fused_budgets"].detach()
            detached_intents = intent_ctx["intents"].detach()
            detached_uncertainty = intent_ctx["belief_uncertainty"].detach()
        actor_latents = self.model.encode(batch.states).detach()
        actor_output = self.model.sample_action(
            actor_latents,
            detached_pref,
            detached_budgets,
            batch.action_masks,
            intents=detached_intents,
        )
        actor_q1, actor_q2 = self.model.critic(
            actor_latents,
            actor_output.actions,
            detached_pref,
            detached_budgets,
            intents=detached_intents,
        )
        actor_value = self._scalarize(torch.min(actor_q1, actor_q2), detached_pref)
        predicted_actor_costs = zero_column
        lagrange_values = zero_column
        constraint_penalty = zero_column
        budget_utilization_penalty = zero_column
        predicted_actor_costs_cvar = zero_column
        if self.config.use_feasibility and self.constraint_active:
            actor_cost_logits = self.model.constraint_distribution(
                actor_latents,
                actor_output.actions,
                detached_pref,
                detached_budgets,
                intents=detached_intents,
            )
            predicted_actor_costs = self.model.expected_constraint_from_logits(actor_cost_logits)
            predicted_actor_costs_cvar = self.model.cvar_constraint(actor_cost_logits)
            lagrange_values = self.model.lagrange(detached_budgets, intents=detached_intents)
            constraint_penalty = constraint_scale * lagrange_values.detach() * torch.relu(predicted_actor_costs - detached_budgets)
            if self.config.budget_utilization_coef > 0.0:
                target_budget = detached_budgets * float(np.clip(self.config.budget_utilization_target, 0.0, 1.0))
                budget_utilization_penalty = (
                    constraint_scale
                    * self.config.budget_utilization_coef
                    * torch.relu(target_budget - predicted_actor_costs)
                )
        actor_probe = zero_column
        probing_bonus = zero_column
        if self.probe_active:
            actor_probe = self.model.probe_value(
                actor_latents,
                actor_output.actions,
                detached_pref,
                detached_budgets,
                intents=detached_intents,
                uncertainties=detached_uncertainty,
            )
            probing_bonus = self.config.active_query_coef * detached_uncertainty * actor_probe
        actor_loss = (
            batch.weights
            * (
                self.config.entropy_coef * actor_output.log_probs
                - actor_value
                + constraint_penalty
                + budget_utilization_penalty
                - probing_bonus
            )
        ).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        lagrange_loss = zero_scalar
        if (
            self.config.use_feasibility
            and self.constraint_active
            and constraint_scale > 0.0
            and self.lagrange_optimizer is not None
        ):
            lagrange_loss = -(
                batch.weights
                * self.model.lagrange(detached_budgets, intents=detached_intents)
                * (predicted_actor_costs.detach() - detached_budgets)
            ).mean()
            lagrange_loss = lagrange_loss * constraint_scale
            self.lagrange_optimizer.zero_grad(set_to_none=True)
            lagrange_loss.backward()
            self.lagrange_optimizer.step()

        soft_update(self.target_model.encoder, self.model.encoder, self.config.tau)
        soft_update(self.target_model.dynamics, self.model.dynamics, self.config.tau)
        soft_update(self.target_model.intent_encoder, self.model.intent_encoder, self.config.tau)
        soft_update(self.target_model.preference_head, self.model.preference_head, self.config.tau)
        soft_update(self.target_model.budget_head, self.model.budget_head, self.config.tau)
        soft_update(self.target_model.intent_transition, self.model.intent_transition, self.config.tau)
        soft_update(self.target_model.probe_head, self.model.probe_head, self.config.tau)
        soft_update(self.target_model.q1_head, self.model.q1_head, self.config.tau)
        soft_update(self.target_model.q2_head, self.model.q2_head, self.config.tau)
        self.replay.update_priorities(batch.indices, priorities.detach().cpu().numpy())
        self.total_updates += 1
        return {
            "main_loss": float(main_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "latent_loss": float(latent_loss.item()),
            "contrastive_loss": float(contrastive_loss.item()),
            "context_loss": float(context_loss.item()),
            "belief_kl_loss": float(belief_kl_loss.item()),
            "probe_loss": float(probe_loss.item()),
            "intent_pref_loss": float(intent_pref_loss.item()),
            "intent_budget_loss": float(intent_budget_loss.item()),
            "intent_transition_loss": float(intent_transition_loss.item()),
            "constraint_loss": float(constraint_loss.item()),
            "constraint_scale": float(constraint_scale),
            "observed_preference_l1": float((observed_pref - target_pref).abs().mean().item()),
            "observed_budget_mae": float((batch.budgets - target_budget).abs().mean().item()),
            "preference_shift": float((effective_pref - target_pref).abs().mean().item()),
            "fused_preference_l1": float((intent_ctx["fused_preferences"] - target_pref).abs().mean().item()),
            "fused_budget_mae": float((intent_ctx["fused_budgets"] - target_budget).abs().mean().item()),
            "intent_preference_shift": float((intent_ctx["inferred_preferences"] - target_pref).abs().mean().item()),
            "intent_budget_shift": float((intent_ctx["inferred_budgets"] - target_budget).abs().mean().item()),
            "belief_uncertainty": float(intent_ctx["belief_uncertainty"].mean().item()),
            "adaptive_mix": float(intent_ctx["adaptive_mix"].mean().item()),
            "actor_loss": float(actor_loss.item()),
            "actor_value": float(actor_value.mean().item()),
            "actor_probe": float(actor_probe.mean().item()),
            "probing_bonus": float(probing_bonus.mean().item()),
            "budget_utilization_penalty": float(budget_utilization_penalty.mean().item()),
            "predicted_cost": float(predicted_costs.mean().item()),
            "predicted_cost_cvar": float(predicted_costs_cvar.mean().item()),
            "predicted_actor_cost": float(predicted_actor_costs.mean().item()),
            "predicted_actor_cost_cvar": float(predicted_actor_costs_cvar.mean().item()),
            "lagrange": float(lagrange_values.mean().item()),
            # P1 / P3 diagnostic metrics
            "belief_uncertainty_per_obj": float(
                intent_ctx["belief_std"].mean().item()
                if "belief_std" in intent_ctx else 0.0
            ),
            "cvar_alpha": float(self.config.cvar_alpha),
        }

    def evaluate(self, step: int) -> Dict[str, float]:
        bootstrap_becon_envs()
        self.model.eval()
        prefs = self._build_eval_preferences()
        returns = []
        mean_costs = []
        eval_budget = self._nominal_budget()
        for pref in prefs:
            episode_returns = []
            episode_costs = []
            for episode_idx in range(self.config.eval_episodes):
                eval_history: deque[np.ndarray] = deque(maxlen=self.config.history_length)
                try:
                    reset_output = self.eval_env.reset(seed=self.config.seed + episode_idx)
                    state = reset_output[0] if isinstance(reset_output, tuple) else reset_output
                except Exception:
                    state = self._reset_env(self.eval_env)
                done = False
                episode_steps = 0
                total = np.zeros(self.env_info.reward_dim, dtype=np.float32)
                total_cost = 0.0
                while not done and episode_steps < self.env_info.max_episode_steps:
                    history_window, history_length = self._history_snapshot(eval_history)
                    prev_state = np.asarray(state, dtype=np.float32).copy()
                    norm_action, env_action = self._select_action_with_history(
                        state,
                        pref,
                        eval_budget,
                        history_window,
                        history_length,
                        deterministic=True,
                    )
                    state, reward, done, info = self._step_env(self.eval_env, env_action.astype(np.float32))
                    reward_vec = extract_reward_vector(reward, info, self.env_info.reward_dim)
                    constraint = extract_constraint_value(reward_vec, info, env_action, self.env_info)
                    total += reward_vec
                    total_cost += constraint
                    eval_history.append(
                        self._build_transition_feature(
                            state=prev_state,
                            action=norm_action,
                            reward_vec=reward_vec,
                            preference=pref,
                            constraint=constraint,
                            budget=eval_budget,
                        )
                    )
                    episode_steps += 1
                episode_returns.append(total)
                episode_costs.append(total_cost / max(episode_steps, 1))
            returns.append(np.mean(episode_returns, axis=0))
            mean_costs.append(float(np.mean(episode_costs)))
        self.model.train()
        returns_np = np.asarray(returns, dtype=np.float32)
        costs_np = np.asarray(mean_costs, dtype=np.float32)
        front = pareto_filter(returns_np)
        feasible_mask = costs_np <= (eval_budget + 1e-6)
        feasible_points = returns_np[feasible_mask]
        feasible_front = pareto_filter(feasible_points) if len(feasible_points) > 0 else np.zeros((0, self.env_info.reward_dim), dtype=np.float32)
        ref_point = resolve_reference_point(self.env_info.env_id, self.env_info.reward_dim)
        metrics = {
            "hv": compute_hv(front, ref_point),
            "ut": compute_ut(front, prefs),
            "ed": compute_ed(front),
            "front_size": float(len(front)),
            "budget": float(eval_budget),
            "mean_cost": float(costs_np.mean()) if len(costs_np) > 0 else 0.0,
            "violation_rate": float(np.mean(costs_np > eval_budget)) if len(costs_np) > 0 else 0.0,
            "feasible_hv": compute_hv(feasible_front, ref_point) if len(feasible_front) > 0 else 0.0,
            "feasible_ut": compute_ut(feasible_front, prefs) if len(feasible_front) > 0 else 0.0,
            "feasible_front_size": float(len(feasible_front)),
        }
        story_eval = self.evaluate_story(step)
        metrics.update(story_eval["metrics"])
        payload = {
            "metrics": metrics,
            "test_config": self._test_config_payload(),
            "preferences": prefs.tolist(),
            "returns": returns_np.tolist(),
            "mean_costs": costs_np.tolist(),
            "story_eval": story_eval,
        }
        np.save(self.summary_dir / f"objs_{step}.npy", returns_np)
        for path in (
            self.output_dir / f"eval_step_{step}.json",
            self.results_dir / f"eval_step_{step}.json",
        ):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        return metrics

    def save(self, step: int) -> None:
        checkpoint = {
            "model": self.model.state_dict(),
            "target_model": self.target_model.state_dict(),
            "config": asdict(self.config),
            "env_info": asdict(self.env_info),
            "step": step,
            "total_updates": self.total_updates,
            "episodes": self.episodes,
        }
        for path in (
            self.output_dir / f"checkpoint_{step}.pt",
            self.model_dir / f"checkpoint_{step}.pt",
        ):
            torch.save(checkpoint, path)

    def train(self) -> None:
        rolling = defaultdict(list)
        try:
            self._progress_bar = self._make_progress_bar()
            if self._progress_bar is not None:
                self._update_progress_postfix()
            try:
                while self.total_env_steps < self.config.total_steps:
                    previous_steps = self.total_env_steps
                    episode_summary = self.collect_step()
                    if self._progress_bar is not None:
                        self._progress_bar.update(max(self.total_env_steps - previous_steps, 0))
                        self._update_progress_postfix()
                    if episode_summary is not None:
                        self._progress_write(self._format_episode_summary(episode_summary))
                        self._log_episode(episode_summary)

                    if len(self.replay) >= self.config.batch_size and self.total_env_steps >= self.config.start_steps:
                        for _ in range(self.config.updates_per_step):
                            stats = self.update_step()
                            for key, value in stats.items():
                                rolling[key].append(value)
                        self._update_progress_postfix()

                    if self.config.log_interval > 0 and self.total_env_steps > 0 and self.total_env_steps % self.config.log_interval == 0 and rolling:
                        summary = {key: float(np.mean(values[-100:])) for key, values in rolling.items()}
                        summary["env_steps"] = float(self.total_env_steps)
                        summary["updates"] = float(self.total_updates)
                        self._progress_write("[train] " + " ".join(f"{key}={value:.4f}" for key, value in sorted(summary.items())))
                        self._log_train_summary(summary)

                    if self.config.eval_interval > 0 and self.total_env_steps > 0 and self.total_env_steps % self.config.eval_interval == 0:
                        metrics = self.evaluate(self.total_env_steps)
                        self._progress_write(f"[eval] step={self.total_env_steps} {json.dumps(metrics)}")
                        self._log_eval_summary(metrics)

                    if self.config.save_interval > 0 and self.total_env_steps > 0 and self.total_env_steps % self.config.save_interval == 0:
                        self.save(self.total_env_steps)
            finally:
                if self._progress_bar is not None:
                    self._progress_bar.close()
                    self._progress_bar = None

            self.save(self.total_env_steps)
        finally:
            self._finish_wandb()

    def __del__(self) -> None:
        self._finish_wandb()
        for env_name in ("env", "eval_env"):
            if hasattr(self, env_name):
                try:
                    getattr(self, env_name).close()
                except Exception:
                    pass


BeliefConditionedConstrainedTrainer = LatentConstrainedMoETrainer
