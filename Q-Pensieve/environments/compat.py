import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
from gymnasium.envs.registration import register
from gymnasium.spaces import Box


def infinite_box(shape):
    return Box(low=-np.inf, high=np.inf, shape=(shape,), dtype=np.float64)
