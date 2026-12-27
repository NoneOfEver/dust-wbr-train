"""Dedicated flat-ground mjlab environment factory for SuperMimic World Model RL."""

from __future__ import annotations

import math

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .. import mdp
from ..env_cfgs import DustInfantryRlEnvCfg, infantry_flat_env_cfg
from ..robot_cfg import get_infantry_robot_cfg


def make_supermimic_flat_env_cfg(
    num_envs: int = 512,
    play: bool = False,
) -> DustInfantryRlEnvCfg:
    """Flat-ground Dust Infantry env tuned for Markovian Differentiable World Model learning.

    Key differences from noisy blind PPO flat cfg:
    - Zero random actuator lag & nominal 300 N gas springs (`play=True` robot cfg) so the
      single-step physics transition (s_t, a_t) -> s_{t+1} is cleanly Markovian and the
      world model's blue ghost matches MuJoCo physics with near-zero drift.
    - Mild initial pose & velocity randomization during training so the world model sees
      diverse lean/velocity/height states and learns rock-solid balance recovery.
    - Full-range flat driving (vx in [-1.5, 1.5]), crisp in-place turning (wz in [-2.5, 2.5]),
      and smooth height tracking (height in [0.155, 0.255] m).
    """
    cfg = infantry_flat_env_cfg(play=play)
    cfg.scene.num_envs = num_envs

    # Deterministic zero-delay actuators & nominal gas springs -> razor-sharp world model!
    cfg.scene.entities["robot"] = get_infantry_robot_cfg(play=True)

    # Remove DR & random pushes that break single-step Markovianity
    for k in ("push_robot", "wheel_friction", "encoder_bias", "base_com"):
        cfg.events.pop(k, None)

    if not play:
        # Mild initial state diversity so world model learns recovery & full height envelope
        cfg.events["reset_base"] = EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.25, 0.25),
                    "y": (-0.25, 0.25),
                    "z": (-0.015, 0.010),
                    "roll": (-0.08, 0.08),
                    "pitch": (-0.12, 0.12),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {
                    "x": (-0.25, 0.25),
                    "y": (-0.10, 0.10),
                    "z": (-0.10, 0.10),
                    "yaw": (-0.4, 0.4),
                },
            },
        )
        cfg.events["reset_robot_joints"] = EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        )

    # Command ranges matching flat walk + in-place spin + smooth height
    cmd_cfg = cfg.commands["infantry_cmd"]
    cmd_cfg.lin_vel_x_range = (-1.5, 1.5)
    cmd_cfg.ang_vel_z_range = (-2.5, 2.5)
    cmd_cfg.height_range = (0.155, 0.255)
    cmd_cfg.rel_standing_envs = 0.0 if play else 0.15

    # Clean flat terrain + faster simulation (no raycast needed on flat plane, keep sensors for contact term)
    cfg.episode_length_s = 12.0 if not play else 60.0
    return cfg
