"""Register Dust Infantry v0.1 tasks with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import infantry_flat_env_cfg, infantry_stair_env_cfg
from .rl_cfg import infantry_ppo_runner_cfg

register_mjlab_task(
    task_id="Dust-Infantry-Flat-Mjlab-v0",
    env_cfg=infantry_flat_env_cfg(play=False),
    play_env_cfg=infantry_flat_env_cfg(play=True),
    rl_cfg=infantry_ppo_runner_cfg(
        experiment_name="dust_infantry_flat_mjlab",
        max_iterations=1000,
    ),
)

register_mjlab_task(
    task_id="Dust-Infantry-Stair-Mjlab-v0",
    env_cfg=infantry_stair_env_cfg(play=False),
    play_env_cfg=infantry_stair_env_cfg(play=True),
    rl_cfg=infantry_ppo_runner_cfg(
        experiment_name="dust_infantry_stair_mjlab",
        max_iterations=1500,
    ),
)
