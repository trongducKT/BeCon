from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable
import warnings
import os
import importlib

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


def _is_repo_local_mo_gymnasium(module) -> bool:
    module_file = getattr(module, "__file__", None)
    if module_file is None:
        return False
    try:
        return (ROOT_DIR / "C-MORL").resolve() in Path(module_file).resolve().parents
    except OSError:  # pragma: no cover - defensive for unusual import loaders
        return False


def _import_mo_gymnasium():
    """Import the external MO-Gymnasium package, not the local C-MORL shim.

    C-MORL ships a compatibility package named ``mo_gymnasium``.  If that shim is
    already imported, using it here would recursively call back into these proxy
    envs and fail for standard ids such as ``minecart-v0``.  The discrete proxy
    envs should be backed by the real benchmark implementations when available.
    """
    try:
        import mo_gymnasium as mo_gym  # type: ignore
        if not _is_repo_local_mo_gymnasium(mo_gym):
            return mo_gym
    except ModuleNotFoundError:
        mo_gym = None

    local_pkg_root = (ROOT_DIR / "C-MORL").resolve()
    removed_modules = {}
    for name, module in list(sys.modules.items()):
        if name == "mo_gymnasium" or name.startswith("mo_gymnasium."):
            if _is_repo_local_mo_gymnasium(module):
                removed_modules[name] = module
                sys.modules.pop(name, None)
    original_path = list(sys.path)
    sys.path = [
        path_entry
        for path_entry in sys.path
        if not _same_path(path_entry, local_pkg_root)
    ]
    try:
        return importlib.import_module("mo_gymnasium")
    except ModuleNotFoundError:
        sys.modules.update(removed_modules)
        if str(local_pkg_root) not in sys.path:
            sys.path.insert(0, str(local_pkg_root))
        import mo_gymnasium as mo_gym  # type: ignore
        return mo_gym
    finally:
        sys.path = original_path


def _same_path(path_entry: str, target: Path) -> bool:
    try:
        return Path(path_entry).resolve() == target
    except OSError:  # pragma: no cover - defensive for non-filesystem path hooks
        return False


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


def _to_new_step(observation: np.ndarray, reward: np.ndarray, terminated: bool, truncated: bool, info: dict):
    if USE_NEW_GYM_API:
        return observation, reward, terminated, truncated, info
    return observation, reward, bool(terminated or truncated), info


class ContinuousDiscreteMOProxyEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        source_env_id: str,
        observation_fn: Callable[[np.ndarray], np.ndarray],
        max_episode_steps: int | None = None,
        action_dim: int | None = None,
        **_gym_kwargs,
    ) -> None:
        super().__init__()
        mo_gym = _import_mo_gymnasium()
        try:
            self.base_env = mo_gym.make(source_env_id, disable_env_checker=True)
        except TypeError:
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
        self.discrete_action_dim = int(self.base_env.action_space.n)
        continuous_action_dim = self.discrete_action_dim if action_dim is None else int(action_dim)
        self.action_space = Box(low=-1.0, high=1.0, shape=(continuous_action_dim,), dtype=np.float32)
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
        values = np.asarray(action, dtype=np.float32).reshape(-1)
        n = int(self.base_env.action_space.n)
        if values.size == n:
            return int(np.argmax(values))
        if values.size != 1:
            raise ValueError(
                f"{self.source_env_id} proxy expected either {n} action logits or one scalar action, "
                f"got shape {values.shape!r}."
            )
        scalar = float(values[0])
        scalar = float(np.clip(scalar, -1.0, 1.0))
        scaled = (scalar + 1.0) * 0.5 * max(n - 1, 1)
        return int(np.clip(np.rint(scaled), 0, n - 1))

    def reset(self, *, seed=None, options=None):
        self._elapsed_steps = 0
        try:
            reset_output = self.base_env.reset(seed=seed, options=options)
        except TypeError:
            if seed is not None and hasattr(self.base_env, "seed"):
                self.base_env.seed(seed)
            reset_output = self.base_env.reset()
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
        super().__init__(
            source_env_id="minecart-v0",
            observation_fn=_flatten_vector_obs,
            action_dim=6,
            **kwargs,
        )


class FruitTreeContinuousProxyEnv(ContinuousDiscreteMOProxyEnv):
    def __init__(self, **kwargs):
        super().__init__(
            source_env_id="fruit-tree-v0",
            observation_fn=_flatten_vector_obs,
            action_dim=2,
            **kwargs,
        )


class MOSuperMarioContinuousProxyEnv(ContinuousDiscreteMOProxyEnv):
    def __init__(self, **kwargs):
        super().__init__(
            source_env_id="mo-supermario-v0",
            observation_fn=_downsample_mario_obs,
            action_dim=256,
            **kwargs,
        )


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
        "FruitTree-ContinuousProxy-v0",
        "comparison.game_envs:FruitTreeContinuousProxyEnv",
        1000,
    )
    _register_if_needed(
        "Fruit-Tree-ContinuousProxy-v0",
        "comparison.game_envs:FruitTreeContinuousProxyEnv",
        1000,
    )
    _register_if_needed(
        "MO-SuperMarioBros-ContinuousProxy-v0",
        "comparison.game_envs:MOSuperMarioContinuousProxyEnv",
        1000,
    )
