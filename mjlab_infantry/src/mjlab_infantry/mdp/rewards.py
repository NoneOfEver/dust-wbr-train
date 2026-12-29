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


def _phase1_scale(env: ManagerBasedRlEnv, phase1_scale: float) -> torch.Tensor:
    """Scale active ONLY inside the slide zone (front bumper at/over step lip, before both wheels are up).
    Before reaching the edge (0.4m->0.2m) keeps 1.0x full height so belly clears 20cm lip!
    Snaps back to 1.0x immediately once both wheels reach the upper step (Phase 2)."""
    sm = get_stair_sm(env)
    return 1.0 + sm.in_slide_zone.float() * (float(phase1_scale) - 1.0)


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


def _effective_wz_target(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Target yaw rate: operator cmd[:, 2] normally, or smooth step-normal self-alignment inside stair_state!

    - Head-on approach (heading_err == 0): target wz == 0.0 (locks dead straight, zero twist!).
    - Oblique approach (heading_err != 0): target wz = clamp(-2.0 * heading_err, -1.0, +1.0) so
      track_ang_vel_z works WITH stair_heading_align instead of fighting it!
    """
    sm = get_stair_sm(env)
    cmd = env.command_manager.get_command(command_name)
    cmd_wz = cmd[:, 2]
    straight_climb = sm.active & (torch.abs(cmd_wz) < 0.25)
    align_wz = torch.clamp(-2.0 * sm.heading_err_rad, min=-1.0, max=1.0)
    return torch.where(straight_climb, align_wz, cmd_wz)


def track_ang_vel_z_exp(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    sigma: float = 0.25,
    in_stair_scale: float = 1.0,
) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    wz_tgt = _effective_wz_target(env, command_name)
    wz_err_sq = torch.square(wz_tgt - robot.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-wz_err_sq / sigma) * _stair_scale(env, in_stair_scale)


def track_ang_vel_z_sq(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    in_stair_scale: float = 0.6,
) -> torch.Tensor:
    """Direct quadratic yaw error penalty (eliminates subtle high-stance right drift & stair spin-out)."""
    robot: Entity = env.scene["robot"]
    wz_tgt = _effective_wz_target(env, command_name)
    wz_err_sq = torch.square(wz_tgt - robot.data.root_link_ang_vel_b[:, 2])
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
    in_stair_scale: float = 0.0,
) -> torch.Tensor:
    """Full-extension roll-invariant height tracking (muted in Phase 1 slide; snaps to 1.0 once wheels are on step)."""
    sm = get_stair_sm(env)
    cmd = env.command_manager.get_command(command_name)
    ref_z = torch.where(sm.active, sm.ref_step_z, sm.ground_z)
    rel_h = sm.base_center_z - ref_z
    err_sq = torch.square(rel_h - cmd[:, 3])
    return torch.exp(-err_sq / sigma) * _phase1_scale(env, in_stair_scale)


def base_height_track_tight(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    sigma: float = 0.001,
    in_stair_scale: float = 0.0,
) -> torch.Tensor:
    """Razor-tight roll-invariant height lock on flat & Phase 2 stand-up (muted in Phase 1 slide)."""
    sm = get_stair_sm(env)
    cmd = env.command_manager.get_command(command_name)
    ref_z = torch.where(sm.active, sm.ref_step_z, sm.ground_z)
    rel_h = sm.base_center_z - ref_z
    err_sq = torch.square(rel_h - cmd[:, 3])
    return torch.exp(-err_sq / sigma) * _phase1_scale(env, in_stair_scale)


def flat_orientation_pitch_l2(
    env: ManagerBasedRlEnv,
    in_stair_scale: float = 0.10,
) -> torch.Tensor:
    """Penalizes pitch tilt (relaxed in Phase 1 to let chassis lean & slide maximally onto step; 1.0 in Phase 2)."""
    robot: Entity = env.scene["robot"]
    return torch.square(robot.data.projected_gravity_b[:, 0]) * _phase1_scale(env, in_stair_scale)


def flat_orientation_pitch_exp(
    env: ManagerBasedRlEnv,
    sigma: float = 0.02,
    in_stair_scale: float = 0.10,
) -> torch.Tensor:
    """Positive reward for keeping chassis pitch tightly near 0 deg (relaxed in Phase 1 slide; 1.0 in Phase 2)."""
    robot: Entity = env.scene["robot"]
    return torch.exp(-torch.square(robot.data.projected_gravity_b[:, 0]) / sigma) * _phase1_scale(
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

def _head_on_sync_mult(
    env: ManagerBasedRlEnv,
    leg_joint_ids: list[int] | slice | None = None,
    sigma_q: float = 0.12,
    sigma_z: float = 0.0064,
) -> torch.Tensor:
    """Smooth positive [0, 1] sync multiplier weighted by sm.head_on_weight (1.0 head-on, 0.25 oblique).

    Eliminates both negative-penalty fear and the hard +-12 deg cliff so synchronized two-leg climbs
    consistently earn full positive reward while split-leg cheats earn a fraction.
    """
    sm = get_stair_sm(env)
    w_b = _wheel_positions_b(env)
    dz_sq = torch.square(w_b[:, 0, 2] - w_b[:, 1, 2])
    mult = torch.exp(-dz_sq / sigma_z)
    if leg_joint_ids is not None:
        robot: Entity = env.scene["robot"]
        q_leg = robot.data.joint_pos[:, leg_joint_ids] - robot.data.default_joint_pos[:, leg_joint_ids]
        q_asym_sq = torch.square(q_leg[:, 0] - q_leg[:, 2]) + torch.square(q_leg[:, 1] - q_leg[:, 3])
        mult = mult * torch.exp(-q_asym_sq / sigma_q)
    return 1.0 - sm.head_on_weight * (1.0 - mult)


def stair_slide_progress(
    env: ManagerBasedRlEnv,
    command_name: str = "infantry_cmd",
    max_vel: float = 1.6,
) -> torch.Tensor:
    """Slide-zone reward: maximize forward chassis slide onto the step tread (sync-gated on head-on)."""
    sm = get_stair_sm(env)
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    direction = torch.sign(cmd[:, 0])
    fwd_vel = torch.clamp(robot.data.root_link_lin_vel_b[:, 0] * direction, min=0.0, max=max_vel)
    return sm.in_slide_zone.float() * (fwd_vel / max(max_vel, 1e-4)) * _head_on_sync_mult(env)


def stair_leg_backswing(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "infantry_cmd",
    target_rad: float = 1.34,
) -> torch.Tensor:
    """Slide-zone reward: punch past the 300N gas-spring barrier (69 deg) to full 93-96 deg backswing!

    Multiplied by _head_on_sync_mult on head-on climbs so ONLY simultaneous two-leg backswing earns full reward!
    """
    sm = get_stair_sm(env)
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    direction = torch.sign(cmd[:, 0])
    q_leg = robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    # asset_cfg order: (left_rear, left_front, right_rear, right_front)
    left_q = q_leg[:, 0:2].mean(dim=-1) * direction
    right_q = q_leg[:, 2:4].mean(dim=-1) * direction
    left_s = torch.clamp(left_q / max(target_rad, 0.1), min=0.0, max=1.0)
    right_s = torch.clamp(right_q / max(target_rad, 0.1), min=0.0, max=1.0)
    w_min = 0.70 + 0.25 * sm.head_on_weight
    score = w_min * torch.minimum(left_s, right_s) + (1.0 - w_min) * 0.5 * (left_s + right_s)
    past_barrier = (torch.minimum(left_q, right_q) >= 1.15).float()
    sync_m = _head_on_sync_mult(env, asset_cfg.joint_ids)
    return sm.in_slide_zone.float() * (score + 0.5 * past_barrier) * sync_m


def head_on_leg_sym(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Strict left-right leg joint & action symmetry penalty ONLY on head-on stair climbs (+-12 deg).

    Inactive (0.0) on oblique approaches (>12 deg) so the robot can still stagger legs naturally when oblique!
    """
    sm = get_stair_sm(env)
    robot: Entity = env.scene["robot"]
    q_leg = robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    # Order: (left_rear, left_front, right_rear, right_front)
    q_diff_sq = torch.square(q_leg[:, 0] - q_leg[:, 2]) + torch.square(q_leg[:, 1] - q_leg[:, 3])
    act = env.action_manager.action
    a_diff_sq = torch.square(act[:, 0] - act[:, 2]) + torch.square(act[:, 1] - act[:, 3])
    return sm.head_on_active.float() * (q_diff_sq + 0.25 * a_diff_sq)


def head_on_wheel_sync_z(
    env: ManagerBasedRlEnv,
    threshold: float = 0.02,
) -> torch.Tensor:
    """Strict vertical left-right wheel sync penalty (2cm deadzone) ONLY on head-on stair climbs."""
    sm = get_stair_sm(env)
    w_b = _wheel_positions_b(env)
    dz = torch.abs(w_b[:, 0, 2] - w_b[:, 1, 2])
    over = torch.clamp(dz - threshold, min=0.0)
    return sm.head_on_active.float() * (over + (dz > threshold).float() * 0.20)


def stair_heading_align(env: ManagerBasedRlEnv, sigma: float = 0.08) -> torch.Tensor:
    """Positive reward for holding straight heading (head-on) or squaring up to step normal (oblique).

    Using a positive exp bonus (instead of a negative penalty) ensures zero fear of approaching stairs
    while strongly rewarding 0-deg head-on alignment (+1.0) and giving ~0 credit to 45-deg twist cheats!
    """
    sm = get_stair_sm(env)
    return sm.active.float() * torch.exp(-torch.square(sm.heading_err_rad) / sigma)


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

    w_min = cfg.min_blend_weight + (0.95 - cfg.min_blend_weight) * sm.head_on_weight
    score = w_min * per_wheel.amin(dim=1) + (1.0 - w_min) * per_wheel.mean(dim=1)
    return sm.active.float() * score * _head_on_sync_mult(env)


def stair_height_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Phase 2 stand-up reward: lift base cleanly ONLY after both wheels are on upper step (no early leg drop!)."""
    sm = get_stair_sm(env)
    prog = torch.clamp(sm.body_rel_h_progress, min=0.0, max=sm.cfg.max_progress)
    return (sm.active & sm.both_wheels_on_step).float() * (prog / sm.cfg.max_progress)


def stair_success_event(env: ManagerBasedRlEnv) -> torch.Tensor:
    sm = get_stair_sm(env)
    return sm.success_event.float() * sm.success_align_factor


def stair_fast_success_event(env: ManagerBasedRlEnv) -> torch.Tensor:
    sm = get_stair_sm(env)
    return (
        sm.success_event.float()
        * sm.success_align_factor
        * torch.exp(-sm.fast_success_time / sm.cfg.fast_success_time_sigma)
    )


def stair_failure_event(env: ManagerBasedRlEnv) -> torch.Tensor:
    sm = get_stair_sm(env)
    return sm.failure_reset.float()
