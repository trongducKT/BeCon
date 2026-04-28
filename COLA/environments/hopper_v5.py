# Hopper-v3 env
# three objectives
# running speed, jumping height, energy efficiency

import numpy as np
from environments.gym_backend import utils, mujoco_env
from environments.compat import create_metadata, init_legacy_mujoco_env

class HopperEnv(mujoco_env.MujocoEnv, utils.EzPickle):
    metadata = create_metadata(100)

    def __init__(self):
        self.obj_dim = 5
        self.reward_num = 5
        self.max_episode_steps = 500
        self._max_episode_steps = 500
        self.steps = 0
        init_legacy_mujoco_env(self, mujoco_env, "hopper.xml", frame_skip=5, obs_shape=11)
        utils.EzPickle.__init__(self)


    def step(self, a):
        self.steps +=1
        posbefore = self.data.qpos[0]
        a = np.clip(a, [-2.0, -2.0, -4.0], [2.0, 2.0, 4.0])
        self.do_simulation(a, self.frame_skip)
        posafter, height, ang = self.data.qpos[0:3]
        alive_bonus = 1.0
        reward_energy_1 = 4.0 - 3.0 * np.square([a[0]]).mean() + alive_bonus
        reward_energy_2 = 4.0 - 3.0 * np.square([a[1]]).mean() + alive_bonus
        reward_energy_3 = 4.0 - 3.0 * np.square([a[2]]).mean() + alive_bonus

        reward_run = 1.5 * (posafter - posbefore) / self.dt + alive_bonus
        reward_jump = 12. * (height - self.init_qpos[1]) + alive_bonus
        s = self.state_vector()
        done = not((s[1] > 0.4) and abs(s[2]) < np.deg2rad(90) and abs(s[3]) < np.deg2rad(90) and abs(s[4]) < np.deg2rad(90) and abs(s[5]) < np.deg2rad(90))
        # if self.steps > self._max_episode_steps:
        #     done = True
        ob = self._get_obs()
        return ob, np.array([reward_run, reward_jump, reward_energy_1, reward_energy_2, reward_energy_3]), done, False, {'obj': np.array([reward_run, reward_jump,  reward_energy_1, reward_energy_2, reward_energy_3])}

    def _get_obs(self):
        return np.concatenate([
            self.data.qpos.flat[1:],
            np.clip(self.data.qvel.flat, -10, 10)
        ])

    def reset_model(self):
        self.steps = 0
        self.set_state(self.init_qpos, self.init_qvel)
        return self._get_obs()

    def viewer_setup(self):
        self.viewer.cam.trackbodyid = 2
        self.viewer.cam.distance = self.model.stat.extent * 0.75
        self.viewer.cam.lookat[2] = 1.15
        self.viewer.cam.elevation = -20
