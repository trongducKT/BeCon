import numpy as np

from environments.compat import MujocoEnv, infinite_box, register, utils


class BenchmarkAntEnv(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": 20,
    }

    def __init__(self, xml_file="ant.xml"):
        utils.EzPickle.__init__(self, xml_file=xml_file)
        self.reward_num = 2
        self.obj_dim = 2
        self.max_episode_steps = 500
        self._max_episode_steps = 500
        self.steps = 0

        MujocoEnv.__init__(
            self,
            xml_file,
            5,
            observation_space=infinite_box(27),
        )

    def step(self, action):
        self.steps += 1
        action = np.clip(action, -1.0, 1.0)
        xpos_before, ypos_before = self.get_body_com("torso")[:2].copy()
        self.do_simulation(action, self.frame_skip)
        xpos_after, ypos_after = self.get_body_com("torso")[:2].copy()

        ctrl_cost = 0.5 * np.square(action).sum()
        survive_reward = 1.0
        other_reward = survive_reward - ctrl_cost

        vx_reward = (xpos_after - xpos_before) / self.dt + other_reward
        vy_reward = (ypos_after - ypos_before) / self.dt + other_reward
        obj = np.asarray([vx_reward, vy_reward], dtype=np.float32)

        state = self.state_vector()
        terminated = not np.isfinite(state).all()
        truncated = self.steps >= self._max_episode_steps

        return self._get_obs(), obj, terminated, truncated, {"obj": obj}

    def _get_obs(self):
        return np.concatenate(
            [
                self.data.qpos.flat[2:],
                self.data.qvel.flat,
            ]
        )

    def reset_model(self):
        self.steps = 0
        self.set_state(self.init_qpos, self.init_qvel)
        return self._get_obs()

    def viewer_setup(self):
        if hasattr(self, "viewer") and self.viewer is not None:
            self.viewer.cam.distance = self.model.stat.extent * 0.5


def _safe_register(env_id):
    try:
        register(id=env_id, entry_point="environments.benchmark_ant:BenchmarkAntEnv")
    except Exception:
        pass


_safe_register("MO-Ant-v2")
_safe_register("MO-Ant-2d")
