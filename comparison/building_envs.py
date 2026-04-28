from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

try:
    import gymnasium as gym
except ModuleNotFoundError:  # pragma: no cover - compatibility fallback
    import gym


ROOT_DIR = Path(__file__).resolve().parents[1]
CMORL_BUILDING_DIR = ROOT_DIR / "C-MORL" / "environments" / "building"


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


def _load_module(module_name: str, module_path: Path):
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"Could not load module {module_name!r} from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


@lru_cache(maxsize=1)
def _building_modules():
    utils_module = _load_module(
        "comparison._cmorl_building_utils",
        CMORL_BUILDING_DIR / "utils_building.py",
    )
    env_module = _load_module(
        "comparison._cmorl_building_env",
        CMORL_BUILDING_DIR / "env_building.py",
    )
    return utils_module, env_module


class BuildingEnv9dProxy(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, **_gym_kwargs):
        utils_module, env_module = _building_modules()
        params = utils_module.ParameterGenerator(
            Building="OfficeLarge",
            Weather="Warm_Marine",
            Location="ElPaso",
        )
        self._env = env_module.BuildingEnv_9d(params)
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space
        self.reward_num = 9
        self.obj_dim = 9
        self.max_episode_steps = int(getattr(self._env, "_max_episode_steps", 480))
        self._max_episode_steps = self.max_episode_steps

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        reset_output = self._env.reset(seed=seed, options=options)
        if isinstance(reset_output, tuple):
            observation, info = reset_output
        else:
            observation, info = reset_output, {}
        if USE_NEW_GYM_API:
            return observation, info
        return observation

    def step(self, action):
        transition = self._env.step(action)
        if isinstance(transition, tuple) and len(transition) == 5:
            observation, reward, terminated, truncated, info = transition
        else:
            observation, reward, done, info = transition
            terminated = bool(done)
            truncated = False
        if USE_NEW_GYM_API:
            return observation, reward, terminated, truncated, info
        return observation, reward, bool(terminated or truncated), info

    def render(self):
        return self._env.render()

    def close(self):
        return self._env.close()

    def seed(self, seed):
        if hasattr(self._env, "seed"):
            return self._env.seed(seed)
        return None

    def __getattr__(self, name: str):
        return getattr(self._env, name)


def register_building_proxy_envs() -> None:
    try:
        import gymnasium as gymnasium_lib
        from gymnasium.envs.registration import register
    except ModuleNotFoundError:
        try:
            import gym as gymnasium_lib
            from gym.envs.registration import register
        except ModuleNotFoundError:  # pragma: no cover - runtime env must provide gym or gymnasium
            return

    for env_id in ("building_9d", "Building-9d", "Building-9d-v0"):
        try:
            gymnasium_lib.spec(env_id)
            continue
        except Exception:
            pass
        try:
            register(
                id=env_id,
                entry_point="comparison.building_envs:BuildingEnv9dProxy",
                max_episode_steps=480,
            )
        except Exception:
            pass
