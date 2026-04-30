from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

try:
    import gymnasium as gym
except ModuleNotFoundError:  # pragma: no cover - compatibility with older Gym stacks
    import gym
import numpy as np
import torch

EPS = 1e-8


@dataclass
class EnvConfig:
    env_id: str
    budget: float = 0.0
    constraint_indices: Sequence[int] = field(default_factory=list)
    action_cost_coef: float = 0.0
    seed: int = 0


@dataclass
class EnvInfo:
    env_id: str
    state_dim: int
    action_dim: int
    reward_dim: int
    action_scale: np.ndarray
    action_bias: np.ndarray
    action_high: np.ndarray
    action_low: np.ndarray
    objective_mask: np.ndarray
    action_mask: np.ndarray
    budget: float
    max_episode_steps: int
    constraint_indices: tuple[int, ...]
    action_cost_coef: float


@dataclass
class ReplayBatch:
    states: torch.Tensor
    next_states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    preferences: torch.Tensor
    hidden_preferences: torch.Tensor
    constraints: torch.Tensor
    budgets: torch.Tensor
    hidden_budgets: torch.Tensor
    histories: torch.Tensor
    next_histories: torch.Tensor
    history_lengths: torch.Tensor
    next_history_lengths: torch.Tensor
    transition_features: torch.Tensor
    objective_masks: torch.Tensor
    action_masks: torch.Tensor
    weights: torch.Tensor
    indices: np.ndarray


def bootstrap_becon_envs() -> None:
    try:
        from . import environments  # noqa: F401
    except ImportError:
        try:
            import environments  # type: ignore # noqa: F401
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Could not register BECON environments. "
                "Expected the local `BECON/environments` package to be importable."
            ) from exc


def make_env(env_id: str, workspace_root: Optional[object] = None, seed: Optional[int] = None) -> gym.Env:
    del workspace_root
    bootstrap_becon_envs()
    try:
        env = gym.make(env_id, disable_env_checker=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to create BECON environment {env_id!r}. "
            "This usually means the local environment registry or MuJoCo dependencies "
            "are not installed correctly for the current Gym/Gymnasium stack."
        ) from exc
    if seed is not None:
        try:
            env.reset(seed=seed)
        except Exception:
            pass
        try:
            env.action_space.seed(seed)
        except Exception:
            pass
    return env


def build_env_info(env: gym.Env, config: EnvConfig) -> EnvInfo:
    base_env = getattr(env, "unwrapped", env)
    action_high = np.asarray(env.action_space.high, dtype=np.float32)
    action_low = np.asarray(env.action_space.low, dtype=np.float32)
    action_scale = (action_high - action_low) / 2.0
    action_scale = np.where(np.abs(action_scale) < EPS, 1.0, action_scale)
    action_bias = (action_high + action_low) / 2.0
    reward_dim = getattr(base_env, "reward_num", getattr(base_env, "obj_dim", 1))
    max_episode_steps = getattr(base_env, "max_episode_steps", getattr(env.spec, "max_episode_steps", 1000))
    return EnvInfo(
        env_id=config.env_id,
        state_dim=int(env.observation_space.shape[0]),
        action_dim=int(env.action_space.shape[0]),
        reward_dim=int(reward_dim),
        action_scale=action_scale.astype(np.float32),
        action_bias=action_bias.astype(np.float32),
        action_high=action_high.astype(np.float32),
        action_low=action_low.astype(np.float32),
        objective_mask=np.ones((reward_dim,), dtype=np.float32),
        action_mask=np.ones((env.action_space.shape[0],), dtype=np.float32),
        budget=float(config.budget),
        max_episode_steps=int(max_episode_steps),
        constraint_indices=tuple(int(idx) for idx in config.constraint_indices),
        action_cost_coef=float(config.action_cost_coef),
    )


def sample_preference(rng: np.random.Generator, reward_dim: int, env_id: str) -> np.ndarray:
    if env_id in {"MO-Ant-v5", "MO-Ant-5d"} and reward_dim == 5:
        head = rng.dirichlet(np.ones(2, dtype=np.float32)).astype(np.float32)
        tail = rng.dirichlet(np.ones(4, dtype=np.float32)).astype(np.float32)
        return np.array(
            [head[0], head[1] * tail[0], head[1] * tail[1], head[1] * tail[2], head[1] * tail[3]],
            dtype=np.float32,
        )
    return rng.dirichlet(np.ones(reward_dim, dtype=np.float32)).astype(np.float32)


def extract_reward_vector(reward, info, reward_dim: int) -> np.ndarray:
    if isinstance(info, dict) and "obj" in info:
        reward_vec = np.asarray(info["obj"], dtype=np.float32)
    else:
        reward_vec = np.asarray(reward, dtype=np.float32)
        if reward_vec.ndim == 0:
            reward_vec = np.asarray([reward_vec], dtype=np.float32)
    reward_vec = reward_vec.reshape(-1)
    if reward_vec.shape[0] != reward_dim:
        padded = np.zeros((reward_dim,), dtype=np.float32)
        padded[: min(reward_dim, reward_vec.shape[0])] = reward_vec[:reward_dim]
        reward_vec = padded
    return reward_vec.astype(np.float32)


def extract_constraint_value(
    reward_vec: np.ndarray,
    info,
    action: np.ndarray,
    env_info: EnvInfo,
) -> float:
    if isinstance(info, dict):
        for key in ("constraint", "cost", "violation"):
            if key in info:
                value = np.asarray(info[key], dtype=np.float32).reshape(-1)
                if value.size > 0:
                    return float(value[0])
    if env_info.constraint_indices:
        selected = [idx for idx in env_info.constraint_indices if 0 <= idx < reward_vec.shape[0]]
        if selected:
            return float(np.maximum(-reward_vec[selected], 0.0).sum())
    if env_info.action_cost_coef > 0.0:
        return float(env_info.action_cost_coef * np.square(action).mean())
    return 0.0


def normalize_action(action: np.ndarray, env_info: EnvInfo) -> np.ndarray:
    return ((action - env_info.action_bias) / env_info.action_scale).astype(np.float32)


def denormalize_action(action: np.ndarray, env_info: EnvInfo) -> np.ndarray:
    clipped = np.asarray(action, dtype=np.float32).reshape(-1)[: env_info.action_dim]
    return (clipped * env_info.action_scale + env_info.action_bias).astype(np.float32)


class OnlineReplayBuffer:
    def __init__(
        self,
        capacity: int,
        env_info: EnvInfo,
        device: torch.device,
        prioritized: bool = False,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100000,
        history_length: int = 8,
        history_feature_dim: int = 0,
    ) -> None:
        self.capacity = int(capacity)
        self.env_info = env_info
        self.device = device
        self.prioritized = prioritized
        self.alpha = float(alpha)
        self.beta_start = float(beta_start)
        self.beta_frames = int(max(beta_frames, 1))
        self.history_length = int(max(history_length, 1))
        self.history_feature_dim = int(max(history_feature_dim, 1))
        self._beta_step = 0
        self._n = 0
        self._p = 0
        self._max_priority = 1.0

        self.states = np.zeros((self.capacity, env_info.state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, env_info.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, env_info.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, env_info.reward_dim), dtype=np.float32)
        self.preferences = np.zeros((self.capacity, env_info.reward_dim), dtype=np.float32)
        self.hidden_preferences = np.zeros((self.capacity, env_info.reward_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self.constraints = np.zeros((self.capacity, 1), dtype=np.float32)
        self.budgets = np.zeros((self.capacity, 1), dtype=np.float32)
        self.hidden_budgets = np.zeros((self.capacity, 1), dtype=np.float32)
        self.histories = np.zeros((self.capacity, self.history_length, self.history_feature_dim), dtype=np.float32)
        self.next_histories = np.zeros((self.capacity, self.history_length, self.history_feature_dim), dtype=np.float32)
        self.history_lengths = np.zeros((self.capacity, 1), dtype=np.int64)
        self.next_history_lengths = np.zeros((self.capacity, 1), dtype=np.int64)
        self.transition_features = np.zeros((self.capacity, self.history_feature_dim), dtype=np.float32)
        self.priorities = np.ones((self.capacity,), dtype=np.float32)

    def __len__(self) -> int:
        return self._n

    def append(
        self,
        state: np.ndarray,
        preference: np.ndarray,
        hidden_preference: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        next_state: np.ndarray,
        done: float,
        constraint: float,
        budget: float,
        hidden_budget: float,
        history: np.ndarray,
        next_history: np.ndarray,
        history_length: int,
        next_history_length: int,
        transition_feature: np.ndarray,
    ) -> None:
        self.states[self._p] = np.asarray(state, dtype=np.float32)
        self.preferences[self._p] = np.asarray(preference, dtype=np.float32)
        self.hidden_preferences[self._p] = np.asarray(hidden_preference, dtype=np.float32)
        self.actions[self._p] = np.asarray(action, dtype=np.float32)
        self.rewards[self._p] = np.asarray(reward, dtype=np.float32)
        self.next_states[self._p] = np.asarray(next_state, dtype=np.float32)
        self.dones[self._p] = float(done)
        self.constraints[self._p] = float(constraint)
        self.budgets[self._p] = float(budget)
        self.hidden_budgets[self._p] = float(hidden_budget)
        self.histories[self._p] = np.asarray(history, dtype=np.float32)
        self.next_histories[self._p] = np.asarray(next_history, dtype=np.float32)
        self.history_lengths[self._p] = int(history_length)
        self.next_history_lengths[self._p] = int(next_history_length)
        self.transition_features[self._p] = np.asarray(transition_feature, dtype=np.float32)
        self.priorities[self._p] = self._max_priority
        self._n = min(self._n + 1, self.capacity)
        self._p = (self._p + 1) % self.capacity

    def _beta(self) -> float:
        progress = min(1.0, self._beta_step / float(self.beta_frames))
        return self.beta_start + progress * (1.0 - self.beta_start)

    def sample(self, batch_size: int) -> ReplayBatch:
        if self.prioritized and self._n > 0:
            scaled = np.power(self.priorities[: self._n], self.alpha)
            probs = scaled / np.clip(scaled.sum(), EPS, None)
            indices = np.random.choice(self._n, size=batch_size, p=probs)
            beta = self._beta()
            self._beta_step += 1
            weights = np.power(self._n * probs[indices], -beta)
            weights /= np.clip(weights.max(), EPS, None)
        else:
            indices = np.random.randint(0, self._n, size=batch_size)
            weights = np.ones((batch_size,), dtype=np.float32)

        objective_masks = np.repeat(self.env_info.objective_mask[None, :], batch_size, axis=0)
        action_masks = np.repeat(self.env_info.action_mask[None, :], batch_size, axis=0)
        return ReplayBatch(
            states=torch.tensor(self.states[indices], dtype=torch.float32, device=self.device),
            next_states=torch.tensor(self.next_states[indices], dtype=torch.float32, device=self.device),
            actions=torch.tensor(self.actions[indices], dtype=torch.float32, device=self.device),
            rewards=torch.tensor(self.rewards[indices], dtype=torch.float32, device=self.device),
            dones=torch.tensor(self.dones[indices], dtype=torch.float32, device=self.device),
            preferences=torch.tensor(self.preferences[indices], dtype=torch.float32, device=self.device),
            hidden_preferences=torch.tensor(self.hidden_preferences[indices], dtype=torch.float32, device=self.device),
            constraints=torch.tensor(self.constraints[indices], dtype=torch.float32, device=self.device),
            budgets=torch.tensor(self.budgets[indices], dtype=torch.float32, device=self.device),
            hidden_budgets=torch.tensor(self.hidden_budgets[indices], dtype=torch.float32, device=self.device),
            histories=torch.tensor(self.histories[indices], dtype=torch.float32, device=self.device),
            next_histories=torch.tensor(self.next_histories[indices], dtype=torch.float32, device=self.device),
            history_lengths=torch.tensor(self.history_lengths[indices], dtype=torch.long, device=self.device),
            next_history_lengths=torch.tensor(self.next_history_lengths[indices], dtype=torch.long, device=self.device),
            transition_features=torch.tensor(self.transition_features[indices], dtype=torch.float32, device=self.device),
            objective_masks=torch.tensor(objective_masks, dtype=torch.float32, device=self.device),
            action_masks=torch.tensor(action_masks, dtype=torch.float32, device=self.device),
            weights=torch.tensor(weights[:, None], dtype=torch.float32, device=self.device),
            indices=indices,
        )

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        if not self.prioritized:
            return
        values = np.asarray(priorities, dtype=np.float32).reshape(-1)
        values = np.maximum(values, 1e-6)
        self.priorities[indices] = values
        self._max_priority = max(self._max_priority, float(values.max(initial=self._max_priority)))
