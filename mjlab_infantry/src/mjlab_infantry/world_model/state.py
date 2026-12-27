"""Compact body-frame state representation, differentiable rewards, and pose integration.

State layout (STATE_DIM = 26, translation- & yaw-invariant on flat ground):
  [0:1]   base_center_z        (1)  roll-invariant centerline height above z=0 [m]
  [1:4]   projected_gravity_b  (3)  unit gravity vector in body frame (nominal [0,0,-1])
  [4:7]   lin_vel_b            (3)  root linear velocity in body frame [m/s]
  [7:10]  ang_vel_b            (3)  root angular velocity in body frame [rad/s]
  [10:14] leg_q                (4)  actuated leg drive angles [LR, LF, RR, RF] [rad]
  [14:18] leg_qd               (4)  actuated leg drive velocities [rad/s]
  [18:20] wheel_qd             (2)  wheel angular velocities [L, R] [rad/s]
  [20:26] wheel_pos_b          (6)  left & right wheel site positions in body frame [m]

Normalized action space (ACTION_DIM = 6, in [-1, 1]):
  [0:4]   leg position targets (mapped to env raw action * 4.5 -> +/-0.675 rad)
  [4:6]   wheel torques        (mapped to env raw action * 1.187 -> +/-4.748 Nm)

Command space (CMD_DIM = 4):
  [0] vx_cmd     [-1.5, 1.5] m/s
  [1] vy_cmd     0.0
  [2] wz_cmd     [-2.5, 2.5] rad/s
  [3] height_cmd [0.155, 0.255] m
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from mjlab.utils.lab_api.math import quat_apply_inverse

from ..robot_cfg import DUST_LEG_ACT_JOINTS, DUST_WHEEL_JOINTS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

STATE_DIM = 26
ACTION_DIM = 6
CMD_DIM = 4
PASSIVE_DIM = 20

# Raw mjlab action multipliers mapping normalized [-1, 1] -> mjlab env action
# leg_pos scale=0.15, clip=+/-0.70 -> 4.5 * 0.15 = 0.675 rad
# wheel_effort scale=4.0, clip=+/-4.7489855 -> 1.187 * 4.0 = 4.748 Nm
ENV_ACTION_SCALE = (4.5, 4.5, 4.5, 4.5, 1.187, 1.187)

# Safe physical state clamps inside imagined rollouts to prevent early-training blowups
STATE_CLAMP_MIN = (
    0.04,                    # base_center_z
    -1.0, -1.0, -1.0,        # projected_gravity_b
    -4.5, -3.0, -3.0,        # lin_vel_b
    -12.0, -12.0, -12.0,     # ang_vel_b
    -1.5, -1.5, -1.5, -1.5,  # leg_q
    -25.0, -25.0, -25.0, -25.0,  # leg_qd
    -80.0, -80.0,            # wheel_qd
    -0.5, -0.5, -0.5, -0.5, -0.5, -0.5,  # wheel_pos_b
)
STATE_CLAMP_MAX = (
    0.42,                    # base_center_z
    1.0, 1.0, 1.0,           # projected_gravity_b
    4.5, 3.0, 3.0,           # lin_vel_b
    12.0, 12.0, 12.0,        # ang_vel_b
    1.5, 1.5, 1.5, 1.5,      # leg_q
    25.0, 25.0, 25.0, 25.0,  # leg_qd
    80.0, 80.0,              # wheel_qd
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5,  # wheel_pos_b
)

# Exact local IMU site offset in `base` frame (from infantry_mjlab.xml)
IMU_LOCAL_POS = (0.07957585095, 0.1359027546, 0.0606479444)

# Exact ordered list of the 20 passive joint names in infantry_mjlab.xml
PASSIVE_JOINT_NAMES: tuple[str, ...] = (
    "left_first_pivot",
    "left_first_second",
    "left_second_third",
    "left_third_fourth",
    "left_thigh_pivot",
    "left_knee",
    "left_bumper1_spin",
    "left_bumper2_spin",
    "left_spring_upper",
    "left_spring_slide",
    "right_first_pivot",
    "right_first_second",
    "right_second_third",
    "right_third_fourth",
    "right_thigh_pivot",
    "right_knee",
    "right_bumper1_spin",
    "right_bumper2_spin",
    "right_spring_upper",
    "right_spring_slide",
)


def denormalize_action_for_env(action_norm: torch.Tensor) -> torch.Tensor:
    """Map normalized action in [-1, 1]^6 to mjlab ManagerBasedRlEnv raw action."""
    scale = torch.tensor(ENV_ACTION_SCALE, device=action_norm.device, dtype=action_norm.dtype)
    return action_norm * scale


def normalize_action_from_env(action_env: torch.Tensor) -> torch.Tensor:
    """Map mjlab raw action back to [-1, 1]^6."""
    scale = torch.tensor(ENV_ACTION_SCALE, device=action_env.device, dtype=action_env.dtype)
    return (action_env / scale).clamp(-1.0, 1.0)


def clamp_wm_state(state: torch.Tensor) -> torch.Tensor:
    """Clamp predicted state to sane physical bounds and re-normalize projected gravity."""
    lo = torch.tensor(STATE_CLAMP_MIN, device=state.device, dtype=state.dtype)
    hi = torch.tensor(STATE_CLAMP_MAX, device=state.device, dtype=state.dtype)
    s = torch.clamp(state, min=lo, max=hi)
    g = s[..., 1:4]
    g_norm = g / (torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6))
    return torch.cat([s[..., :1], g_norm, s[..., 4:]], dim=-1)


class SuperMimicStateExtractor:
    """Extracts 26D body-frame WM state & 20D passive qpos directly from a mjlab env."""

    def __init__(self, env: ManagerBasedRlEnv):
        self.env = env
        self.device = env.device
        robot = env.scene["robot"]

        leg_ids, _ = robot.find_joints(DUST_LEG_ACT_JOINTS, preserve_order=True)
        wheel_ids, _ = robot.find_joints(DUST_WHEEL_JOINTS, preserve_order=True)
        passive_ids, _ = robot.find_joints(PASSIVE_JOINT_NAMES, preserve_order=True)
        site_ids, _ = robot.find_sites(("left_wheel_site", "right_wheel_site"), preserve_order=True)
        imu_ids, _ = robot.find_sites(("imu",), preserve_order=True)

        self.leg_ids = torch.tensor(leg_ids, dtype=torch.long, device=self.device)
        self.wheel_ids = torch.tensor(wheel_ids, dtype=torch.long, device=self.device)
        self.passive_ids = torch.tensor(passive_ids, dtype=torch.long, device=self.device)
        self.wheel_site_ids = torch.tensor(site_ids, dtype=torch.long, device=self.device)
        self.imu_site_id = int(imu_ids[0])
        self.imu_z_offset = float(
            env.sim.mj_model.site_pos[robot.indexing.site_ids[self.imu_site_id].item(), 2]
        )

    @torch.no_grad()
    def extract_state(self) -> torch.Tensor:
        """Return [B, 26] compact flat-ground world-model state."""
        r = self.env.scene["robot"].data
        base_center_z = (r.site_pose_w[:, self.imu_site_id, 2] - self.imu_z_offset).unsqueeze(-1)
        g_b = r.projected_gravity_b                                 # [B, 3]
        lin_vel_b = r.root_link_lin_vel_b                           # [B, 3]
        ang_vel_b = r.root_link_ang_vel_b                           # [B, 3]
        leg_q = r.joint_pos[:, self.leg_ids]                        # [B, 4]
        leg_qd = r.joint_vel[:, self.leg_ids]                       # [B, 4]
        wheel_qd = r.joint_vel[:, self.wheel_ids]                   # [B, 2]

        w_pos_w = r.site_pose_w[:, self.wheel_site_ids, :3]         # [B, 2, 3]
        b_pos_w = r.root_link_pos_w.unsqueeze(1)                    # [B, 1, 3]
        b_quat_w = r.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
        w_pos_b = quat_apply_inverse(b_quat_w, w_pos_w - b_pos_w).reshape(-1, 6)

        return torch.cat(
            [base_center_z, g_b, lin_vel_b, ang_vel_b, leg_q, leg_qd, wheel_qd, w_pos_b],
            dim=-1,
        )

    @torch.no_grad()
    def extract_passive_qpos(self) -> torch.Tensor:
        """Return [B, 20] passive closed-chain joint angles for FK decoder training."""
        r = self.env.scene["robot"].data
        return r.joint_pos[:, self.passive_ids].clone()

    @torch.no_grad()
    def extract_world_pose(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (root_pos_w [B,3], root_quat_w [B,4], wheel_q [B,2])."""
        r = self.env.scene["robot"].data
        return (
            r.root_link_pos_w.clone(),
            r.root_link_quat_w.clone(),
            r.joint_pos[:, self.wheel_ids].clone(),
        )


def sample_flat_commands(
    batch_size: int,
    device: torch.device | str,
    vx_range: tuple[float, float] = (-1.5, 1.5),
    wz_range: tuple[float, float] = (-2.5, 2.5),
    height_range: tuple[float, float] = (0.155, 0.255),
) -> torch.Tensor:
    """Sample diverse flat-ground commands [B, 4]:
      - 15% pure standing (vx=0, wz=0, full height range)
      - 25% pure straight driving (wz=0, vx!=0, full height range)
      - 25% pure in-place spinning (vx=0, wz!=0, full height range)
      - 35% combined walk + spin + height
    """
    cmd = torch.zeros((batch_size, CMD_DIM), device=device, dtype=torch.float32)
    cmd[:, 0].uniform_(*vx_range)
    cmd[:, 2].uniform_(*wz_range)
    cmd[:, 3].uniform_(*height_range)

    mode = torch.rand(batch_size, device=device)
    stand = mode < 0.15
    straight = (mode >= 0.15) & (mode < 0.40)
    spin = (mode >= 0.40) & (mode < 0.65)

    cmd[stand, 0] = 0.0
    cmd[stand, 2] = 0.0
    cmd[straight, 2] = 0.0
    cmd[spin, 0] = 0.0
    return cmd


def compute_differentiable_reward(
    s_next: torch.Tensor,
    action_norm: torch.Tensor,
    prev_action_norm: torch.Tensor,
    cmd: torch.Tensor,
    s_curr: torch.Tensor | None = None,
    prev_prev_action_norm: torch.Tensor | None = None,
) -> torch.Tensor:
    """100% analytic, smooth differentiable reward for flat walk + in-place spin + height.

    Includes strong leg action-rate, 2nd-order jerk, leg joint velocity/acceleration damping,
    and zero-deadzone two-wheel synchronization so legs move with hydraulic-like smoothness.
    """
    h = s_next[..., 0]
    gx = s_next[..., 1]
    gy = s_next[..., 2]
    gz = s_next[..., 3]
    vx = s_next[..., 4]
    vy = s_next[..., 5]
    vz = s_next[..., 6]
    wx = s_next[..., 7]
    wy = s_next[..., 8]
    wz = s_next[..., 9]
    leg_qd = s_next[..., 14:18]
    w_pos_b = s_next[..., 20:26]

    cmd_vx = cmd[..., 0]
    cmd_wz = cmd[..., 2]
    cmd_h = cmd[..., 3]

    # 1. Height tracking (smooth exp + razor-tight exp + quadratic for long-range gradient)
    h_err = h - cmd_h
    h_err_sq = h_err * h_err
    rew_h = (
        2.8 * torch.exp(-h_err_sq / 0.008)
        + 3.2 * torch.exp(-h_err_sq / 0.001)
        - 25.0 * h_err_sq
    )

    # Smooth height gate on linear velocity so policy never sacrifices height for speed
    h_abs = torch.sqrt(h_err_sq + 1e-6)
    gate = torch.clamp(1.0 - (h_abs - 0.015) / 0.055, min=0.25, max=1.0)

    # 2. Forward/backward linear velocity tracking
    vx_err_sq = (vx - cmd_vx) ** 2
    rew_vx = 5.5 * torch.exp(-vx_err_sq / 0.25) * gate - 1.2 * vx_err_sq

    # 3. In-place & turning yaw rate tracking (crisp spin + zero drift)
    wz_err_sq = (wz - cmd_wz) ** 2
    rew_wz = 4.0 * torch.exp(-wz_err_sq / 0.25) - 1.5 * wz_err_sq

    # 4. Stand-still zero-drift penalty
    is_still = ((cmd_vx.abs() < 0.05) & (cmd_wz.abs() < 0.05)).float()
    rew_still = -2.5 * is_still * (vx * vx + 0.5 * wz * wz)

    # 5. Level pitch & roll + smooth upright barrier (prevents falling inside imagination)
    rew_orient = (
        3.0 * torch.exp(-(gx * gx) / 0.02)
        - 10.0 * (gx * gx)
        - 14.0 * (gy * gy)
        + 2.0 * (-gz)
    )
    # Soft tilt barrier above ~22 deg (gz > -0.927)
    tilt_excess = F.softplus((gz + 0.927) * 20.0) / 20.0
    rew_upright_barrier = -35.0 * tilt_excess

    # Soft floor clearance barrier (never let base sink below 0.11 m)
    low_excess = F.softplus((0.12 - h) * 40.0) / 40.0
    rew_floor_barrier = -40.0 * low_excess

    # 6. Lateral slip & vertical bounce damping
    rew_damp = -1.5 * (vy * vy) - 0.8 * (vz * vz) - 0.20 * (wx * wx + wy * wy)

    # 7. Zero-deadzone two-wheel synchronization (eliminates alternating leg twitching!)
    dx = w_pos_b[..., 0] - w_pos_b[..., 3]
    dz = w_pos_b[..., 2] - w_pos_b[..., 5]
    rew_sync = -50.0 * (dx * dx) - 80.0 * (dz * dz)

    # 8. Strong leg smoothness, 2nd-order jerk, and joint velocity/acceleration damping
    da_leg = action_norm[..., :4] - prev_action_norm[..., :4]
    da_wheel = action_norm[..., 4:6] - prev_action_norm[..., 4:6]
    rew_smooth = (
        -5.0 * torch.sum(da_leg * da_leg, dim=-1)
        - 0.30 * torch.sum(da_wheel * da_wheel, dim=-1)
        - 0.12 * torch.sum(leg_qd * leg_qd, dim=-1)
        - 0.05 * torch.sum(action_norm[..., 4:6] ** 2, dim=-1)
    )
    if prev_prev_action_norm is not None:
        dda_leg = action_norm[..., :4] - 2.0 * prev_action_norm[..., :4] + prev_prev_action_norm[..., :4]
        rew_smooth = rew_smooth - 8.0 * torch.sum(dda_leg * dda_leg, dim=-1)
    if s_curr is not None:
        d_leg_qd = leg_qd - s_curr[..., 14:18]
        rew_smooth = rew_smooth - 0.15 * torch.sum(d_leg_qd * d_leg_qd, dim=-1)

    total = (
        rew_h
        + rew_vx
        + rew_wz
        + rew_still
        + rew_orient
        + rew_upright_barrier
        + rew_floor_barrier
        + rew_damp
        + rew_sync
        + rew_smooth
    )
    # Scale to match ~0.02s step_dt return scale (keeps critic targets ~ O(10..50))
    return total * 0.02


# --- Exact World-Frame Pose Integration & Full 33-DoF qpos Reconstruction (for Blue Ghost Rendering) ---

def _quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _euler_zyx_to_quat_np(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    q = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def quat_to_yaw_np(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def integrate_world_pose_step(
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    wheel_angles: np.ndarray,
    s_curr: np.ndarray,
    s_next: np.ndarray,
    dt: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate world-frame (root_pos, root_quat, wheel_angles) by one dt step from WM states.

    Uses trapezoidal integration in world XY & yaw, and exact roll/pitch/z from predicted
    `projected_gravity_b` and `base_center_z` (zero vertical drift!).
    """
    R_curr = _quat_to_rotmat_np(root_quat)
    yaw_curr = quat_to_yaw_np(root_quat)

    # Angular velocity in world frame -> integrate yaw
    omega_w_curr = R_curr @ s_curr[7:10].astype(np.float64)
    # Approximate R_next with yaw_curr + omega_z * dt and predicted roll/pitch
    gb_next = s_next[1:4].astype(np.float64)
    gb_next = gb_next / (np.linalg.norm(gb_next) + 1e-8)
    pitch_next = math.asin(float(np.clip(gb_next[0], -0.999, 0.999)))
    roll_next = math.atan2(-float(gb_next[1]), -float(gb_next[2]))

    yaw_est = yaw_curr + float(omega_w_curr[2]) * dt
    q_est = _euler_zyx_to_quat_np(roll_next, pitch_next, yaw_est)
    R_est = _quat_to_rotmat_np(q_est)
    omega_w_next = R_est @ s_next[7:10].astype(np.float64)
    yaw_next = yaw_curr + 0.5 * (float(omega_w_curr[2]) + float(omega_w_next[2])) * dt

    q_next = _euler_zyx_to_quat_np(roll_next, pitch_next, yaw_next)
    R_next = _quat_to_rotmat_np(q_next)

    # Linear velocity in world frame -> trapezoidal XY integration
    v_w_curr = R_curr @ s_curr[4:7].astype(np.float64)
    v_w_next = R_next @ s_next[4:7].astype(np.float64)
    pos_next = root_pos.astype(np.float64).copy()
    pos_next[0] += 0.5 * (v_w_curr[0] + v_w_next[0]) * dt
    pos_next[1] += 0.5 * (v_w_curr[1] + v_w_next[1]) * dt

    # Exact root z from base_center_z and rotated IMU offset:
    # base_center_z = (root_z + (R @ imu_local)[2]) - imu_local[2]
    imu_local = np.array(IMU_LOCAL_POS, dtype=np.float64)
    imu_rot_z = float((R_next @ imu_local)[2])
    pos_next[2] = float(s_next[0]) + imu_local[2] - imu_rot_z

    # Integrate wheel spin angles so tires visually rotate on the blue ghost
    wheel_next = wheel_angles.astype(np.float64) + 0.5 * (
        s_curr[18:20].astype(np.float64) + s_next[18:20].astype(np.float64)
    ) * dt

    return pos_next, q_next, wheel_next
