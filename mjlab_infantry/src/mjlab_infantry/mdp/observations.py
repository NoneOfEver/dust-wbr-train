"""Blind actor & privileged critic observations for Dust Infantry v0.1."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from .stair_state import get_stair_sm

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


def command_4d(env: ManagerBasedRlEnv, command_name: str = "infantry_cmd") -> torch.Tensor:
    """[vx, vy, wz, height_cmd * 5.0] matching wheeled-legged_RL scale."""
    cmd = env.command_manager.get_command(command_name).clone()
    cmd[:, 3] = cmd[:, 3] * 5.0
    return cmd


def leg_joint_pos(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    biased: bool = False,
) -> torch.Tensor:
    """Relative joint positions of the 4 actuated leg drive joints."""
    asset: Entity = env.scene[asset_cfg.name]
    pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
    return pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]


def actuated_joint_vel(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Joint velocities of the 4 leg drives + 2 wheels."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids]


def actuated_joint_torque(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Motor actuator torques of the 4 leg drives + 2 wheels (real CAN current feedback!)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.qfrc_actuator[:, asset_cfg.joint_ids]


def relative_base_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Privileged roll-invariant height of base centerline above local ground [B, 1]."""
    sm = get_stair_sm(env)
    rel_h = sm.base_center_z - sm.ground_z
    return rel_h.unsqueeze(-1)


def wheel_contact_obs(
    env: ManagerBasedRlEnv,
    sensor_name: str = "wheel_ground_contact",
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Binary left/right wheel contact indicators [B, 2] for critic."""
    cs: ContactSensor = env.scene[sensor_name]
    if cs.data.force is not None:
        return (torch.linalg.norm(cs.data.force, dim=-1) > force_threshold).float()
    if cs.data.found is not None:
        return (cs.data.found > 0).float()
    return torch.zeros((env.num_envs, 2), device=env.device)


def stair_state_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Privileged stair state indicator + step height delta [B, 2] for critic."""
    sm = get_stair_sm(env)
    step_delta = torch.where(sm.active, sm.ref_step_z - sm.ground_z, torch.zeros_like(sm.ground_z))
    return torch.stack([sm.active.float(), step_delta], dim=-1)
