"""Battle-tested rewards for Dust Infantry v0.1 in mjlab.

Ports all verified lessons from our Isaac Lab runs:
- Full-extension height tracking (`height_sigma=0.008`, `vel_height_gate` linear band)
- Zero yaw drift (`track_ang_vel_z_exp` + `track_ang_vel_z_sq` + `stand_still`)
- Level pitch (~0 deg) + level roll
- STRICT two-wheel synchronization (`no_fork_x` + `no_fork_z` boosted 1.5x in stair_state!)
- Synchronized two-wheel stair climbing (`min_blend` wheel-above-step + both-wheels-on-step jackpot)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from .stair_state import get_stair_sm

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


def _stair_scale(env: ManagerBasedRlEnv, in_stair_scale: float) -> torch.Tensor:
    sm = get_stair_sm(env)
    return 1.0 + sm.active.float() * (float(in_stair_scale) - 1.0)


def _wheel_positions_b(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Left and right wheel site positions in base body frame [B, 2, 3]."""
    sm = get_stair_sm(env)
    robot: Entity = env.scene["robot"]
    wheel_pos_w = robot.data.site_pose_w[:, sm._wheel_site_ids, :3]  # [B, 2, 3]
    base_pos_w = robot.data.root_link_pos_w.unsqueeze(1)             # [B, 1, 3]
    base_quat_w = robot.data.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
    return quat_apply_inverse(base_quat_w, wheel_pos_w - base_pos_w)


def track_lin_vel_x_gated(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    sigma: float = 0.25,
    vel_height_gate_full_err: float = 0.015,
    vel_height_gate_zero_err: float = 0.060,
) -> torch.Tensor:
    """Forward velocity tracking gated by height accuracy (never trades height for speed!)."""
    sm = get_stair_sm(env)
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    vx_err_sq = torch.square(cmd[:, 0] - robot.data.root_link_lin_vel_b[:, 0])
    rew = torch.exp(-vx_err_sq / sigma)

    # Linear band height gate (disabled during active stair climb)
    rel_h = sm.base_center_z - sm.ground_z
    h_err = torch.abs(rel_h - cmd[:, 3])
    band = max(vel_height_gate_zero_err - vel_height_gate_full_err, 1e-4)
    gate = torch.clamp(1.0 - (h_err - vel_height_gate_full_err) / band, min=0.0, max=1.0)
    gate = torch.where(sm.active, torch.ones_like(gate), gate)
    return rew * gate


def track_lin_vel_x_sq(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    in_stair_scale: float = 0.0,
) -> torch.Tensor:
    """Quadratic forward velocity error penalty (0 inside stair_state).

    Prevents pit-braking reward hacking (refusing to approach stairs to farm passive
    height/pitch/yaw rewards without risking stair_failure termination).
    """
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    vx_err_sq = torch.square(cmd[:, 0] - robot.data.root_link_lin_vel_b[:, 0])
    return vx_err_sq * _stair_scale(env, in_stair_scale)


def track_ang_vel_z_exp(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    sigma: float = 0.25,
    in_stair_scale: float = 1.0,
) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    wz_err_sq = torch.square(cmd[:, 2] - robot.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-wz_err_sq / sigma) * _stair_scale(env, in_stair_scale)


def track_ang_vel_z_sq(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    in_stair_scale: float = 0.6,
) -> torch.Tensor:
    """Direct quadratic yaw error penalty (eliminates subtle high-stance right drift)."""
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    wz_err_sq = torch.square(cmd[:, 2] - robot.data.root_link_ang_vel_b[:, 2])
    return wz_err_sq * _stair_scale(env, in_stair_scale)


def stand_still_vel_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    in_stair_scale: float = 0.35,
) -> torch.Tensor:
    """Penalizes linear/yaw drift when velocity command is near zero."""
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    is_still = (torch.abs(cmd[:, 0]) < 0.05) & (torch.abs(cmd[:, 2]) < 0.05)
    drift = (
        torch.square(robot.data.root_link_lin_vel_b[:, 0])
        + 0.5 * torch.square(robot.data.root_link_ang_vel_b[:, 2])
    )
    return torch.where(is_still, drift, torch.zeros_like(drift)) * _stair_scale(env, in_stair_scale)


def base_height_track_exp(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    sigma: float = 0.008,
    in_stair_scale: float = 1.0,
) -> torch.Tensor:
    """Full-extension roll-invariant height tracking (relative to step top when climbing, else local ground)."""
    sm = get_stair_sm(env)
    cmd = env.command_manager.get_command(command_name)
    ref_z = torch.where(sm.active, sm.ref_step_z, sm.ground_z)
    rel_h = sm.base_center_z - ref_z
    err_sq = torch.square(rel_h - cmd[:, 3])
    return torch.exp(-err_sq / sigma) * _stair_scale(env, in_stair_scale)


def base_height_track_tight(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    sigma: float = 0.001,
    in_stair_scale: float = 0.15,
) -> torch.Tensor:
    """Razor-tight roll-invariant height lock on flat (relaxed to 0.15x in stair_state for 1.1+ rad swing)."""
    sm = get_stair_sm(env)
    cmd = env.command_manager.get_command(command_name)
    ref_z = torch.where(sm.active, sm.ref_step_z, sm.ground_z)
    rel_h = sm.base_center_z - ref_z
    err_sq = torch.square(rel_h - cmd[:, 3])
    return torch.exp(-err_sq / sigma) * _stair_scale(env, in_stair_scale)


def flat_orientation_pitch_l2(
    env: ManagerBasedRlEnv,
    in_stair_scale: float = 1.0,
) -> torch.Tensor:
    """Penalizes pitch tilt (projected_gravity_b[:, 0]^2)."""
    robot: Entity = env.scene["robot"]
    return torch.square(robot.data.projected_gravity_b[:, 0]) * _stair_scale(env, in_stair_scale)


def flat_orientation_pitch_exp(
    env: ManagerBasedRlEnv,
    sigma: float = 0.02,
    in_stair_scale: float = 1.0,
) -> torch.Tensor:
    """Positive reward for keeping chassis pitch tightly near 0 deg."""
    robot: Entity = env.scene["robot"]
    return torch.exp(-torch.square(robot.data.projected_gravity_b[:, 0]) / sigma) * _stair_scale(
        env, in_stair_scale
    )


def flat_orientation_roll(
    env: ManagerBasedRlEnv,
    in_stair_scale: float = 0.5,
) -> torch.Tensor:
    """Penalizes roll tilt (projected_gravity_b[:, 1]^2)."""
    robot: Entity = env.scene["robot"]
    return torch.square(robot.data.projected_gravity_b[:, 1]) * _stair_scale(env, in_stair_scale)


def no_fork_x(
    env: ManagerBasedRlEnv,
    threshold: float = 0.05,
    in_stair_scale: float = 1.5,
) -> torch.Tensor:
    """Penalizes fore-aft left/right wheel desynchronization (> 5 cm) — boosted 1.5x in stair_state!"""
    w_b = _wheel_positions_b(env)
    dx = torch.abs(w_b[:, 0, 0] - w_b[:, 1, 0])
    over = torch.clamp(dx - threshold, min=0.0)
    return (over + (dx > threshold).float() * 0.25) * _stair_scale(env, in_stair_scale)


def no_fork_z(
    env: ManagerBasedRlEnv,
    threshold: float = 0.05,
    in_stair_scale: float = 1.5,
) -> torch.Tensor:
    """Penalizes vertical left/right wheel split (> 5 cm) — eliminates one-wheel-on-step twist!"""
    w_b = _wheel_positions_b(env)
    dz = torch.abs(w_b[:, 0, 2] - w_b[:, 1, 2])
    over = torch.clamp(dz - threshold, min=0.0)
    return (over + (dz > threshold).float() * 0.25) * _stair_scale(env, in_stair_scale)


def undesired_body_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str = "body_ground_contact",
    force_threshold: float = 1.0,
    in_stair_scale: float = 0.05,
) -> torch.Tensor:
    """Penalizes chassis/thigh/shin/bumper scraping ground (relaxed during step climb)."""
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    cs: ContactSensor = env.scene[sensor_name]
    if cs.data.force is not None:
        in_contact = (torch.linalg.norm(cs.data.force, dim=-1) > force_threshold).float().sum(dim=-1)
    elif cs.data.found is not None:
        in_contact = (cs.data.found > 0).float().sum(dim=-1)
    else:
        in_contact = torch.zeros(env.num_envs, device=env.device)
    return in_contact * _stair_scale(env, in_stair_scale)


def action_rate_stair_aware(
    env: ManagerBasedRlEnv,
    in_stair_scale: float = 0.05,
) -> torch.Tensor:
    diff = env.action_manager.action - env.action_manager.prev_action
    return torch.sum(torch.square(diff), dim=-1) * _stair_scale(env, in_stair_scale)


def leg_joint_vel_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    in_stair_scale: float = 0.05,
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1) * _stair_scale(
        env, in_stair_scale
    )


def leg_joint_acc_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    in_stair_scale: float = 0.05,
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.joint_acc[:, asset_cfg.joint_ids]), dim=-1) * _stair_scale(
        env, in_stair_scale
    )


def wheel_torque_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    qfrc = robot.data.qfrc_actuator[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(qfrc), dim=-1)


# --- Stair State Machine Rewards ---

def stair_wheel_above_ref(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Shaping reward encouraging BOTH wheels above step top (80% min + 20% mean)."""
    sm = get_stair_sm(env)
    cfg = sm.cfg
    robot: Entity = env.scene["robot"]
    wheel_pos_w = robot.data.site_pose_w[:, sm._wheel_site_ids, :3]
    wheel_bottom_z = wheel_pos_w[:, :, 2] - cfg.wheel_radius
    err = wheel_bottom_z - sm.ref_step_z.unsqueeze(-1) - cfg.wheel_margin

    per_wheel = torch.exp(-torch.square(torch.clamp(err, max=0.0)) / cfg.wheel_sigma)
    above_bonus = torch.clamp(torch.clamp(err, min=0.0) / cfg.above_bonus_margin, max=cfg.above_bonus_max)
    per_wheel = per_wheel + cfg.above_bonus_scale * above_bonus

    w_min = cfg.min_blend_weight
    score = w_min * per_wheel.amin(dim=1) + (1.0 - w_min) * per_wheel.mean(dim=1)
    return sm.active.float() * score


def stair_height_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    sm = get_stair_sm(env)
    prog = torch.clamp(sm.body_rel_h_progress, min=0.0, max=sm.cfg.max_progress)
    return sm.active.float() * (prog / sm.cfg.max_progress)


def stair_success_event(env: ManagerBasedRlEnv) -> torch.Tensor:
    sm = get_stair_sm(env)
    return sm.success_event.float()


def stair_fast_success_event(env: ManagerBasedRlEnv) -> torch.Tensor:
    sm = get_stair_sm(env)
    return sm.success_event.float() * torch.exp(-sm.fast_success_time / sm.cfg.fast_success_time_sigma)


def stair_failure_event(env: ManagerBasedRlEnv) -> torch.Tensor:
    sm = get_stair_sm(env)
    return sm.failure_reset.float()
