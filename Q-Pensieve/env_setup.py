from __future__ import annotations

from comparison.building_envs import register_building_proxy_envs
from comparison.classic_envs import register_classic_proxy_envs
from comparison.game_envs import register_game_proxy_envs


def register_standardized_benchmark_envs() -> None:
    try:
        import gymnasium as gym
        from gymnasium.envs.registration import register
    except ModuleNotFoundError:  # pragma: no cover - runtime env must provide gymnasium
        return

    specs = (
        ("MO-HalfCheetah-2d", "LCMORL.environments.half_cheetah:HalfCheetahEnv", 500),
        ("MO-Hopper-2d", "LCMORL.environments.hopper:HopperEnv", 500),
        ("MO-Ant-2d", "LCMORL.environments.ant:AntEnv", 500),
        ("MO-Swimmer-2d", "LCMORL.environments.swimmer:SwimmerEnv", 500),
        ("MO-Humanoid-2d", "LCMORL.environments.humanoid:HumanoidEnv", 1000),
        ("MO-Hopper-3d", "LCMORL.environments.hopper_v3:HopperEnv", 500),
        ("MO-Ant-3d", "LCMORL.environments.ant_v3:AntEnv", 500),
        ("MO-Walker2d-3d", "LCMORL.environments.walker2d_v3:Walker2dEnv", 500),
        ("MO-Ant-4d", "LCMORL.environments.ant_v4:AntEnv", 500),
        ("MO-HalfCheetah-5d", "LCMORL.environments.half_cheetah_v5:HalfCheetahEnv", 500),
        ("MO-Hopper-5d", "LCMORL.environments.hopper_v5:HopperEnv", 500),
        ("MO-Ant-5d", "LCMORL.environments.ant_v5:AntEnv", 500),
    )
    for env_id, entry_point, max_episode_steps in specs:
        try:
            gym.spec(env_id)
            continue
        except Exception:
            pass
        try:
            register(
                id=env_id,
                entry_point=entry_point,
                max_episode_steps=max_episode_steps,
            )
        except Exception:
            pass


def ensure_envs_registered() -> None:
    from environments.dst_d import DeepSeaTreasure  # noqa: F401

    try:  # pragma: no cover - optional Box2D dependency
        from environments.MO_lunar_lander import LunarLanderContinuous  # noqa: F401
    except ModuleNotFoundError:
        pass

    try:  # pragma: no cover - optional Box2D dependency
        from environments.MO_lunar_lander5d import LunarLanderContinuous  # noqa: F401
    except ModuleNotFoundError:
        pass

    from environments import (  # noqa: F401
        ant3d_v3,
        ant_v3,
        benchmark_ant,
        half_cheetah_v3,
        hopper3d_v3,
        hopper5d_v3,
        hopper_v3,
        walker2d_v3,
    )

    register_standardized_benchmark_envs()
    register_classic_proxy_envs()
    register_game_proxy_envs()
    register_building_proxy_envs()
