from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

try:
    import gymnasium as gym
except ModuleNotFoundError:  # pragma: no cover - compatibility fallback
    import gym


ROOT_DIR = Path(__file__).resolve().parents[1]
QP_ENV_DIR = ROOT_DIR / "Q-Pensieve" / "environments"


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


def _classic_max_episode_steps() -> int:
    raw_value = os.environ.get("CLASSIC_MAX_EPISODE_STEPS", "1000")
    try:
        max_steps = int(raw_value)
    except ValueError:  # pragma: no cover - defensive
        max_steps = 1000
    return max(1, max_steps)


def _load_module(module_name: str, module_path: Path):
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"Could not load module {module_name!r} from {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    original_register = None
    gym_registration = None
    try:
        try:
            import gymnasium.envs.registration as gym_registration

            original_register = gym_registration.register
            gym_registration.register = lambda *args, **kwargs: None
        except Exception:
            gym_registration = None
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        if original_register is not None and gym_registration is not None:
            gym_registration.register = original_register
    return module


@lru_cache(maxsize=1)
def _classic_modules():
    lunar4_module = _load_module(
        "comparison._qp_mo_lunar_lander4d",
        QP_ENV_DIR / "MO_lunar_lander.py",
    )
    lunar5_module = _load_module(
        "comparison._qp_mo_lunar_lander5d",
        QP_ENV_DIR / "MO_lunar_lander5d.py",
    )
    return lunar4_module, lunar5_module


class _BaseLunarLanderProxy(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    reward_num: int

    def __init__(self, reward_num: int, **_gym_kwargs):
        lunar4_module, lunar5_module = _classic_modules()
        module = lunar4_module if reward_num == 4 else lunar5_module
        self._env = module.LunarLanderContinuous()
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space
        self.reward_num = reward_num
        self.obj_dim = reward_num
        self.max_episode_steps = _classic_max_episode_steps()
        self._max_episode_steps = self.max_episode_steps
        # The wrapped Q-Pensieve env calls `step()` once during reset to build
        # the initial observation, so reset() below clears that bookkeeping
        # step. The inner env times out on `steps > _max_episode_steps`.
        self._env.max_episode_steps = self.max_episode_steps
        self._env._max_episode_steps = self.max_episode_steps - 1
        self._elapsed_steps = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._elapsed_steps = 0
        reset_output = self._env.reset(seed=seed, options=options)
        if isinstance(reset_output, tuple):
            observation, info = reset_output
        else:
            observation, info = reset_output, {}
        if hasattr(self._env, "steps"):
            self._env.steps = 0
        if USE_NEW_GYM_API:
            return observation, info
        return observation

    def step(self, action):
        transition = self._env.step(action)
        self._elapsed_steps += 1
        if isinstance(transition, tuple) and len(transition) == 5:
            observation, reward, terminated, truncated, info = transition
        else:
            observation, reward, done, info = transition
            terminated = bool(done)
            truncated = False
        if not terminated and not truncated and self._elapsed_steps >= self._max_episode_steps:
            truncated = True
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


class MOLunarLander4dProxy(_BaseLunarLanderProxy):
    def __init__(self, **kwargs):
        super().__init__(reward_num=4, **kwargs)


class MOLunarLander5dProxy(_BaseLunarLanderProxy):
    def __init__(self, **kwargs):
        super().__init__(reward_num=5, **kwargs)


def register_classic_proxy_envs() -> None:
    try:
        import gymnasium as gymnasium_lib
        from gymnasium.envs.registration import register
    except ModuleNotFoundError:
        try:
            import gym as gymnasium_lib
            from gym.envs.registration import register
        except ModuleNotFoundError:  # pragma: no cover - runtime env must provide gym or gymnasium
            return

    specs = (
        ("MO-LunarLander-4d", "comparison.classic_envs:MOLunarLander4dProxy"),
        ("MO-Lunar-Lander-4d", "comparison.classic_envs:MOLunarLander4dProxy"),
        ("MO-LunarLander-4d-v0", "comparison.classic_envs:MOLunarLander4dProxy"),
        ("MO-Lunar-Lander-4d-v0", "comparison.classic_envs:MOLunarLander4dProxy"),
        ("MO-LunarLander-5d", "comparison.classic_envs:MOLunarLander5dProxy"),
        ("MO-LunarLander-5d-v0", "comparison.classic_envs:MOLunarLander5dProxy"),
    )
    for env_id, entry_point in specs:
        try:
            gymnasium_lib.spec(env_id)
            continue
        except Exception:
            pass
        try:
            register(
                id=env_id,
                entry_point=entry_point,
                max_episode_steps=_classic_max_episode_steps(),
            )
        except Exception:
            pass
