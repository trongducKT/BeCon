# Walker2d-v3 env
# three objectives
# forward speed, energy efficiency, balance stability

import numpy as np
from environments.gym_backend import utils, mujoco_env
from environments.compat import create_metadata, init_legacy_mujoco_env


class Walker2dEnv(mujoco_env.MujocoEnv, utils.EzPickle):
    metadata = create_metadata(125)

    def __init__(self):
        self.obj_dim = 3
        self.reward_num = 3
        self.max_episode_steps = 500
        self._max_episode_steps = 500
        self.steps = 0
        utils.EzPickle.__init__(self)
        init_legacy_mujoco_env(self, mujoco_env, "walker2d.xml", frame_skip=4, obs_shape=17)

    def step(self, action):
        self.steps += 1
        posbefore = self.data.qpos[0]
        action = np.clip(action, -1.0, 1.0)
        self.do_simulation(action, self.frame_skip)
        posafter, height, ang = self.data.qpos[0:3]
        alive_bonus = 1.0

        reward_speed = (posafter - posbefore) / self.dt + alive_bonus
        reward_energy = 4.0 - 1.0 * np.square(action).sum() + alive_bonus
        reward_balance = 2.0 - 3.0 * abs(float(ang)) + alive_bonus

        done = not (
            height > 0.8
            and height < 2.0
            and ang > -1.0
            and ang < 1.0
        )
        observation = self._get_obs()
        rewards = np.array([reward_speed, reward_energy, reward_balance], dtype=np.float32)
        return observation, rewards, done, False, {"obj": rewards}

    def _get_obs(self):
        qpos = self.data.qpos
        qvel = self.data.qvel
        return np.concatenate([qpos[1:], np.clip(qvel, -10, 10)]).ravel()

    def reset_model(self):
        self.steps = 0
        self.set_state(self.init_qpos, self.init_qvel)
        return self._get_obs()

    def viewer_setup(self):
        self.viewer.cam.trackbodyid = 2
        self.viewer.cam.distance = self.model.stat.extent * 0.5
        self.viewer.cam.lookat[2] = 1.15
        self.viewer.cam.elevation = -20
