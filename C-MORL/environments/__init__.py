try:
    import gymnasium as gym
except ModuleNotFoundError:  # pragma: no cover - compatibility fallback
    import gym

from gym.envs.registration import register


def register_if_missing(env_id, entry_point, max_episode_steps):
    try:
        gym.spec(env_id)
        return
    except Exception:
        pass
    register(
        id=env_id,
        entry_point=entry_point,
        max_episode_steps=max_episode_steps,
    )

register_if_missing(
    env_id='MO-Ant-v2',
    entry_point='environments.ant:AntEnv',
    max_episode_steps=500,
)

register_if_missing(
    env_id='MO-Hopper-v2',
    entry_point='environments.hopper:HopperEnv',
    max_episode_steps=500,
)

register_if_missing(
    env_id='MO-Hopper-v3',
    entry_point='environments.hopper_v3:HopperEnv',
    max_episode_steps=500,
)

register_if_missing(
    env_id='MO-HalfCheetah-v2',
    entry_point='environments.half_cheetah:HalfCheetahEnv',
    max_episode_steps=500,
)

register_if_missing(
    env_id='MO-Walker2d-v2',
    entry_point='environments.walker2d:Walker2dEnv',
    max_episode_steps=500,
)

register_if_missing(
    env_id='MO-Swimmer-v2',
    entry_point='environments.swimmer:SwimmerEnv',
    max_episode_steps=500,
)

register_if_missing(
    env_id='MO-Humanoid-v2',
    entry_point='environments.humanoid:HumanoidEnv',
    max_episode_steps=1000,
)
