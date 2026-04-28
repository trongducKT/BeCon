# Walker2d-v3 env
# Three objectives: forward speed, energy efficiency, balance stability
# Balance stability = penalty for large torso angle deviation

import numpy as np
from .gym_backend import utils, mujoco_env
from .compat import create_metadata, init_legacy_mujoco_env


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

    def step(self, a):
        self.steps += 1
        posbefore = self.data.qpos[0]
        a = np.clip(a, -1.0, 1.0)
        self.do_simulation(a, self.frame_skip)
        posafter, height, ang = self.data.qpos[0:3]
        alive_bonus = 1.0

        # Objective 1: forward speed
        reward_speed = (posafter - posbefore) / self.dt + alive_bonus

        # Objective 2: energy efficiency (negative action cost)
        reward_energy = 4.0 - 1.0 * np.square(a).sum() + alive_bonus

        # Objective 3: balance stability (penalise torso angular deviation)
        # ang near 0 → upright; scale to roughly same magnitude as other objs
        reward_balance = 2.0 - 3.0 * abs(float(ang)) + alive_bonus

        done = not (
            height > 0.8
            and height < 2.0
            and ang > -1.0
            and ang < 1.0
        )
        ob = self._get_obs()
        objs = np.array([reward_speed, reward_energy, reward_balance], dtype=np.float32)
        return ob, objs, done, False, {"obj": objs}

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
