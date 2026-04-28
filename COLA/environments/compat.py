import numpy as np
from os import path

from environments.gym_backend import Box


def create_metadata(render_fps):
    return {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": render_fps,
    }


def init_legacy_mujoco_env(env, mujoco_env_module, asset_file, frame_skip, obs_shape):
    observation_space = Box(
        low=-np.inf,
        high=np.inf,
        shape=(obs_shape,),
        dtype=np.float64,
    )
    mujoco_env_module.MujocoEnv.__init__(
        env,
        model_path=path.join(path.abspath(path.dirname(__file__)), "assets", asset_file),
        frame_skip=frame_skip,
        observation_space=observation_space,
    )
