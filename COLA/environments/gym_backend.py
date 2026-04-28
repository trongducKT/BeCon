try:
    import gymnasium as gym
    from gymnasium import utils
    from gymnasium.envs.mujoco import mujoco_env
    from gymnasium.envs.registration import register
    from gymnasium.spaces import Box
except ModuleNotFoundError:  # pragma: no cover - compatibility with older Gym stacks
    import gym
    from gym import utils
    from gym.envs.mujoco import mujoco_env
    from gym.envs.registration import register
    from gym.spaces import Box

__all__ = ["gym", "utils", "mujoco_env", "register", "Box"]
