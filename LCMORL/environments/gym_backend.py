try:
    import gymnasium as gym
    from gymnasium import utils
    from gymnasium.envs.registration import register
    from gymnasium.spaces import Box
    _BACKEND = "gymnasium"
except ModuleNotFoundError:  # pragma: no cover - compatibility with older Gym stacks
    import gym
    from gym import utils
    from gym.envs.registration import register
    from gym.spaces import Box
    _BACKEND = "gym"


class _LazyMujocoModule:
    def __init__(self) -> None:
        self._module = None

    def _load(self):
        if self._module is None:
            if _BACKEND == "gymnasium":
                from gymnasium.envs.mujoco import mujoco_env as module
            else:
                from gym.envs.mujoco import mujoco_env as module
            self._module = module
        return self._module

    def __getattr__(self, name):
        return getattr(self._load(), name)


mujoco_env = _LazyMujocoModule()


def is_registered(env_id: str) -> bool:
    try:
        gym.spec(env_id)
        return True
    except Exception:
        return False


__all__ = ["gym", "utils", "mujoco_env", "register", "Box", "is_registered"]
