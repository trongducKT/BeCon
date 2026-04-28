from __future__ import annotations

from pathlib import Path
import os
import sys
from typing import Callable
import warnings

import numpy as np

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

try:
    import gymnasium as gym
    from gymnasium.envs.registration import register
    from gymnasium.spaces import Box
except ModuleNotFoundError:  # pragma: no cover - compatibility fallback
    import gym
    from gym.envs.registration import register
    from gym.spaces import Box


ROOT_DIR = Path(__file__).resolve().parents[1]


def _uses_new_gym_api() -> bool:
    if getattr(gym, "__name__", "").startswith("gymnasium"):
        return True
    version = getattr(gym, "__version__", "0.0")
    parts = version.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:  # pragma: no cover - defensive
        return False
    return (major, minor) >= (0, 26)


USE_NEW_GYM_API = _uses_new_gym_api()


def _import_mo_gymnasium():
    try:
        import mo_gymnasium as mo_gym  # type: ignore
        return mo_gym
    except ModuleNotFoundError:
        local_pkg_root = ROOT_DIR / "C-MORL"
        if str(local_pkg_root) not in sys.path:
            sys.path.insert(0, str(local_pkg_root))
        import mo_gymnasium as mo_gym  # type: ignore
        return mo_gym


def _proxy_episode_limit(max_episode_steps: int | None, env_limit: int | None) -> int:
    override = os.getenv("GAME_PROXY_MAX_EPISODE_STEPS")
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass
    return int(max_episode_steps or env_limit or 1000)


def _flatten_vector_obs(observation: np.ndarray) -> np.ndarray:
    return np.asarray(observation, dtype=np.float32).reshape(-1)


def _downsample_mario_obs(observation: np.ndarray) -> np.ndarray:
    image = np.asarray(observation, dtype=np.float32)
    if image.ndim != 3:
        return image.reshape(-1).astype(np.float32)
    # Keep Mario observations reasonably informative for MLP-based agents while
    # avoiding the full 240x256x3 image tensor.
    gray = image.mean(axis=-1)
    downsampled = gray[::4, ::4] / 255.0  # (60, 64)
    return downsampled.astype(np.float32).reshape(-1)


class ContinuousDiscreteMOProxyEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        source_env_id: str,
        observation_fn: Callable[[np.ndarray], np.ndarray],
        max_episode_steps: int | None = None,
        action_dim: int = 1,
        **_gym_kwargs,
    ) -> None:
        super().__init__()
        mo_gym = _import_mo_gymnasium()
        self.base_env = mo_gym.make(source_env_id)
        unwrapped_env = getattr(self.base_env, "unwrapped", self.base_env)
        self.source_env_id = source_env_id
        self._observation_fn = observation_fn

        raw_obs_space = self.base_env.observation_space
        if not isinstance(raw_obs_space, Box):
            raise TypeError(f"{source_env_id} must expose a Box observation space, got {type(raw_obs_space)!r}.")
        if not hasattr(self.base_env.action_space, "n"):
            raise TypeError(
                f"{source_env_id} must expose a discrete action space for the continuous proxy, "
                f"got {type(self.base_env.action_space)!r}."
            )

        sample_reset = self.base_env.reset()
        sample_obs = sample_reset[0] if isinstance(sample_reset, tuple) else sample_reset
        processed_obs = self._observation_fn(np.asarray(sample_obs))
        obs_low = np.full(processed_obs.shape, -np.inf, dtype=np.float32)
        obs_high = np.full(processed_obs.shape, np.inf, dtype=np.float32)
        if processed_obs.min() >= 0.0 and processed_obs.max() <= 1.0:
            obs_low.fill(0.0)
            obs_high.fill(1.0)
        elif processed_obs.min() >= 0.0 and processed_obs.max() <= 255.0:
            obs_low.fill(0.0)
            obs_high.fill(255.0)

        self.observation_space = Box(low=obs_low, high=obs_high, dtype=np.float32)
        self.action_space = Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)
        reward_dim = getattr(unwrapped_env, "reward_dim", None)
        if reward_dim is None:
            reward_space = getattr(unwrapped_env, "reward_space", None)
            reward_shape = getattr(reward_space, "shape", None)
            reward_dim = int(np.prod(reward_shape)) if reward_shape is not None else 1
        self.reward_num = int(reward_dim)
        self.obj_dim = self.reward_num
        env_limit = getattr(getattr(unwrapped_env, "spec", None), "max_episode_steps", None)
        self.max_episode_steps = _proxy_episode_limit(max_episode_steps, env_limit)
        self._max_episode_steps = self.max_episode_steps
        self._elapsed_steps = 0

    def _action_to_discrete(self, action) -> int:
        scalar = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        scalar = float(np.clip(scalar, -1.0, 1.0))
        n = int(self.base_env.action_space.n)
        scaled = (scalar + 1.0) * 0.5 * max(n - 1, 1)
        return int(np.clip(np.rint(scaled), 0, n - 1))

    def reset(self, *, seed=None, options=None):
        self._elapsed_steps = 0
        reset_output = self.base_env.reset(seed=seed, options=options)
        if isinstance(reset_output, tuple):
            observation, info = reset_output
        else:
            observation, info = reset_output, {}
        processed = self._observation_fn(np.asarray(observation))
        if USE_NEW_GYM_API:
            return processed, info
        return processed

    def step(self, action):
        discrete_action = self._action_to_discrete(action)
        transition = self.base_env.step(discrete_action)
        if isinstance(transition, tuple) and len(transition) == 5:
            observation, reward, terminated, truncated, info = transition
        else:
            observation, reward, done, info = transition
            terminated = bool(done)
            truncated = False
        self._elapsed_steps += 1
        if not terminated and not truncated and self._elapsed_steps >= self._max_episode_steps:
            truncated = True
        reward_vec = np.asarray(reward, dtype=np.float32).reshape(-1)
        info = dict(info)
        info.setdefault("obj", reward_vec)
        processed = self._observation_fn(np.asarray(observation))
        if USE_NEW_GYM_API:
            return processed, reward_vec, terminated, truncated, info
        return processed, reward_vec, bool(terminated or truncated), info

    def render(self):
        return self.base_env.render()

    def close(self):
        return self.base_env.close()


class MinecartContinuousProxyEnv(ContinuousDiscreteMOProxyEnv):
    def __init__(self, **kwargs):
        # Minecart has only 6 discrete actions, so expose one logit per action
        # instead of imposing an arbitrary scalar ordering on unrelated controls.
        super().__init__("minecart-v0", _flatten_vector_obs, action_dim=6, **kwargs)

    def _action_to_discrete(self, action) -> int:
        logits = np.asarray(action, dtype=np.float32).reshape(-1)
        if logits.size != int(self.base_env.action_space.n):
            raise ValueError(
                f"Minecart proxy expected {self.base_env.action_space.n} action logits, got shape {logits.shape!r}."
            )
        return int(np.argmax(logits))


class MOSuperMarioContinuousProxyEnv(ContinuousDiscreteMOProxyEnv):
    def __init__(self, **kwargs):
        # Mario has a large discrete action set. Expose one logit per action so
        # all continuous-control codepaths can select among the native actions
        # without imposing an arbitrary scalar ordering.
        super().__init__(
            "mo-supermario-v0",
            _downsample_mario_obs,
            max_episode_steps=1000,
            action_dim=256,
            **kwargs,
        )

    def _action_to_discrete(self, action) -> int:
        logits = np.asarray(action, dtype=np.float32).reshape(-1)
        if logits.size != int(self.base_env.action_space.n):
            raise ValueError(
                f"Mario proxy expected {self.base_env.action_space.n} action logits, got shape {logits.shape!r}."
            )
        return int(np.argmax(logits))


def _register_if_needed(env_id: str, entry_point: str, max_episode_steps: int) -> None:
    try:
        gym.spec(env_id)
        return
    except Exception:
        pass
    try:
        register(id=env_id, entry_point=entry_point, max_episode_steps=max_episode_steps)
    except Exception:
        pass


def register_game_proxy_envs() -> None:
    _register_if_needed(
        "Minecart-ContinuousProxy-v0",
        "comparison.game_envs:MinecartContinuousProxyEnv",
        1000,
    )
    _register_if_needed(
        "MO-SuperMarioBros-ContinuousProxy-v0",
        "comparison.game_envs:MOSuperMarioContinuousProxyEnv",
        1000,
    )
