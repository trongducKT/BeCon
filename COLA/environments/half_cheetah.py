# HalfCheetah-v2 env
# two objectives
# running speed, energy efficiency

import numpy as np
from environments.gym_backend import utils, mujoco_env
from environments.compat import create_metadata, init_legacy_mujoco_env

class HalfCheetahEnv(mujoco_env.MujocoEnv, utils.EzPickle):
    metadata = create_metadata(20)

    def __init__(self):
        self.obj_dim = 2
        self.reward_num = 2
        self.max_episode_steps = 500
        self._max_episode_steps = 500
        self.steps = 0
        init_legacy_mujoco_env(self, mujoco_env, "half_cheetah.xml", frame_skip=5, obs_shape=17)
        utils.EzPickle.__init__(self)


    def step(self, action):
        self.steps +=1
        xposbefore = self.data.qpos[0]
        action = np.clip(action, -1.0, 1.0)
        self.do_simulation(action, self.frame_skip)
        xposafter, ang = self.data.qpos[0], self.data.qpos[2]
        ob = self._get_obs()
        alive_bonus = 1.0

        reward_run = (xposafter - xposbefore)/self.dt
        reward_run = min(4.0, reward_run) + alive_bonus
        reward_energy = 4.0 - 1.0 * np.square(action).sum() + alive_bonus

        done = not (abs(ang) < np.deg2rad(50))
        # if self.steps > self._max_episode_steps:
        #     done = True
        return ob, np.array([reward_run, reward_energy]), done, False, {'obj': np.array([reward_run, reward_energy])}
    
    def _get_obs(self):
        return np.concatenate([
            self.data.qpos.flat[1:],
            self.data.qvel.flat,
        ])
    
    def reset_model(self):
        self.steps = 0
        self.set_state(self.init_qpos, self.init_qvel)
        return self._get_obs()
    
    def viewer_setup(self):
        self.viewer.cam.distance = self.model.stat.extent * 0.5
