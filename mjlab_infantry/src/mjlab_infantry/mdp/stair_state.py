"""GPU-native Height-Gated Synchronized Two-Wheel Stair State Machine for mjlab.

Ports all verified fixes from our Isaac Lab runs:
1. Single-step `common_step_counter` guard (never double-updates or wipes 1-step events).
2. Strict operator height-cmd gate (`height_cmd >= 0.225 m`): zero false climb triggers in low stance.
3. Strict BOTH-WHEELS-ON-STEP success check (`all(wheel_bottom_z >= ref_step_z - 0.03)`):
   prevents single-wheel climb & yaw-twist reward hacking.
4. `min_blend` (`0.8 * min + 0.2 * mean`) wheel-above-step shaping across left/right wheels.
5. Immediate `failure_reset` pulse on 5s timeout or drop-back (no 20-step filter bug).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor, RayCastSensor

from ..robot_cfg import DUST_WHEEL_RADIUS_M

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class StairStateConfig:
    enabled: bool = True
    command_name: str = "infantry_cmd"
    terrain_scan_sensor: str = "terrain_scan"
    wheel_contact_sensor: str = "wheel_ground_contact"
    wheel_radius: float = DUST_WHEEL_RADIUS_M

    # Strict operator height gate
    min_height_cmd: float = 0.225

    # Step detection thresholds from forward raycast hits relative to current ground z
    step_height_min: float = 0.065
    step_height_max: float = 0.25

    # Success condition (BOTH wheels must be on upper step + in contact + base high enough)
    contact_force_threshold: float = 1.0
    wheel_z_tolerance: float = 0.03
    body_height_error: float = 0.06
    success_duration_s: float = 0.25

    # Failure / timeout condition
    drop_threshold: float = 0.14
    min_drop_check_time_s: float = 2.0
    timeout_duration_s: float = 5.0

    # Wheel-above-reference shaping
    wheel_margin: float = 0.01
    wheel_sigma: float = 0.015
    min_blend_weight: float = 0.80
    above_bonus_scale: float = 0.5
    above_bonus_margin: float = 0.04
    above_bonus_max: float = 1.0

    # Progress shaping
    max_progress: float = 0.03
    fast_success_time_sigma: float = 1.5


class StairStateMachine:
    """Per-env GPU state machine attached to ManagerBasedRlEnv."""

    def __init__(self, env: ManagerBasedRlEnv, cfg: StairStateConfig):
        self.env = env
        self.cfg = cfg
        n = env.num_envs
        dev = env.device

        self.active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ref_step_z = torch.zeros(n, dtype=torch.float32, device=dev)
        self.ground_z = torch.zeros(n, dtype=torch.float32, device=dev)
        self.state_time = torch.zeros(n, dtype=torch.float32, device=dev)
        self.success_time = torch.zeros(n, dtype=torch.float32, device=dev)
        self.prev_body_rel_h = torch.zeros(n, dtype=torch.float32, device=dev)
        self.body_rel_h_progress = torch.zeros(n, dtype=torch.float32, device=dev)

        # Single-step pulses read by rewards & terminations
        self.success_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fast_success_time = torch.zeros(n, dtype=torch.float32, device=dev)
        self.failure_reset = torch.zeros(n, dtype=torch.bool, device=dev)

        self._last_step_counter: int = -1

        # Cache wheel site indices (left_wheel_site, right_wheel_site) and centerline IMU site
        robot = env.scene["robot"]
        site_ids, _ = robot.find_sites(("left_wheel_site", "right_wheel_site"), preserve_order=True)
        self._wheel_site_ids = torch.tensor(site_ids, dtype=torch.long, device=dev)
        imu_ids, _ = robot.find_sites(("imu",), preserve_order=True)
        self._imu_site_id = int(imu_ids[0])
        # Vertical offset of `imu` site above `base` origin in body frame (verified from infantry_mjlab.xml)
        self._imu_z_offset = float(env.sim.mj_model.site_pos[robot.indexing.site_ids[self._imu_site_id].item(), 2])

    @property
    def base_center_z(self) -> torch.Tensor:
        """Roll-invariant base height measured at robot lateral centerline (imu site z - imu_z_offset)."""
        robot = self.env.scene["robot"]
        return robot.data.site_pose_w[:, self._imu_site_id, 2] - self._imu_z_offset

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.active[env_ids] = False
        self.ref_step_z[env_ids] = 0.0
        self.state_time[env_ids] = 0.0
        self.success_time[env_ids] = 0.0
        self.prev_body_rel_h[env_ids] = 0.0
        self.body_rel_h_progress[env_ids] = 0.0
        self.success_event[env_ids] = False
        self.fast_success_time[env_ids] = 0.0
        self.failure_reset[env_ids] = False

    def _compute_ground_and_ahead_z(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract current ground Z under robot and max step Z ahead in travel direction."""
        robot = self.env.scene["robot"]
        wheel_pos_w = robot.data.site_pose_w[:, self._wheel_site_ids, :3]  # [B, 2, 3]
        wheel_bottom_z = wheel_pos_w[:, :, 2] - self.cfg.wheel_radius      # [B, 2]
        fallback_ground_z = wheel_bottom_z.amin(dim=1)

        if self.cfg.terrain_scan_sensor not in self.env.scene.sensors:
            self.ground_z.copy_(fallback_ground_z)
            return fallback_ground_z, fallback_ground_z

        scan: RayCastSensor = self.env.scene[self.cfg.terrain_scan_sensor]
        hit_pos = scan.data.hit_pos_w  # [B, N, 3]
        dist = scan.data.distances     # [B, N]
        valid = dist >= 0.0            # [B, N]

        # Grid layout: 5 x-samples [-0.4, -0.2, 0.0, +0.2, +0.4] x 3 y-samples [-0.25, 0.0, +0.25]
        # indexing="xy" in GridPatternCfg -> shape [B, 3, 5] -> center col x=0 is indices 2, 7, 12
        n_rays = hit_pos.shape[1]
        if n_rays == 15:
            hz = hit_pos[:, :, 2].view(-1, 3, 5)
            hv = valid.view(-1, 3, 5)
            # Center column (under robot)
            center_z = torch.where(hv[:, :, 2], hz[:, :, 2], fallback_ground_z.unsqueeze(-1))
            ground_z = center_z.median(dim=1).values

            # Travel direction from vx command (+X cols 3,4; -X cols 0,1)
            cmd = self.env.command_manager.get_command(self.cfg.command_name)
            vx_cmd = cmd[:, 0]
            fwd_z = torch.where(hv[:, :, 3:5], hz[:, :, 3:5], torch.full_like(hz[:, :, 3:5], -1e6)).amax(dim=(1, 2))
            bwd_z = torch.where(hv[:, :, 0:2], hz[:, :, 0:2], torch.full_like(hz[:, :, 0:2], -1e6)).amax(dim=(1, 2))
            ahead_z = torch.where(vx_cmd >= 0.0, fwd_z, bwd_z)
            ahead_z = torch.where(ahead_z > -1e5, ahead_z, ground_z)
        else:
            # Generic fallback: min valid hit = ground, max valid hit = ahead
            hz = hit_pos[:, :, 2]
            ground_z = torch.where(valid, hz, torch.full_like(hz, 1e6)).amin(dim=1)
            ground_z = torch.where(ground_z < 1e5, ground_z, fallback_ground_z)
            ahead_z = torch.where(valid, hz, torch.full_like(hz, -1e6)).amax(dim=1)
            ahead_z = torch.where(ahead_z > -1e5, ahead_z, ground_z)

        self.ground_z.copy_(ground_z)
        return ground_z, ahead_z

    def update(self) -> None:
        """Advance state machine at most once per RL control step."""
        cur_step = int(self.env.common_step_counter)
        if cur_step == self._last_step_counter:
            return
        self._last_step_counter = cur_step

        # Clear newly reset envs (episode_length_buf == 0)
        just_reset = self.env.episode_length_buf == 0
        if torch.any(just_reset):
            self.reset_envs(torch.nonzero(just_reset, as_tuple=False).squeeze(-1))

        self.success_event.zero_()
        self.fast_success_time.zero_()
        self.failure_reset.zero_()

        ground_z, ahead_z = self._compute_ground_and_ahead_z()
        if not self.cfg.enabled:
            self.active.zero_()
            return

        robot = self.env.scene["robot"]
        cmd = self.env.command_manager.get_command(self.cfg.command_name)
        vx_cmd = cmd[:, 0]
        height_cmd = cmd[:, 3]

        # 1. Step detection with strict height gate (height_cmd >= 0.225 m & moving)
        step_diff = ahead_z - ground_z
        step_detected = (
            (step_diff >= self.cfg.step_height_min)
            & (step_diff <= self.cfg.step_height_max)
            & (height_cmd >= self.cfg.min_height_cmd)
            & (torch.abs(vx_cmd) >= 0.25)
        )

        enter = step_detected & (~self.active)
        if torch.any(enter):
            self.ref_step_z[enter] = ahead_z[enter]
            self.state_time[enter] = 0.0
            self.success_time[enter] = 0.0
            body_rel = self.base_center_z - self.ref_step_z
            self.prev_body_rel_h[enter] = body_rel[enter]

        prev_active = self.active.clone()
        active = self.active | enter
        dt = float(self.env.step_dt)
        self.state_time = torch.where(active, self.state_time + dt, torch.zeros_like(self.state_time))

        # 2. Body progress relative to step surface
        body_rel_h = self.base_center_z - self.ref_step_z
        self.body_rel_h_progress = torch.where(
            prev_active,
            torch.clamp(body_rel_h - self.prev_body_rel_h, min=0.0),
            torch.zeros_like(body_rel_h),
        )
        self.prev_body_rel_h = torch.where(active, body_rel_h, torch.zeros_like(body_rel_h))

        # 3. Wheel contact + STRICT BOTH-WHEELS-ON-STEP check!
        wheel_pos_w = robot.data.site_pose_w[:, self._wheel_site_ids, :3]
        wheel_bottom_z = wheel_pos_w[:, :, 2] - self.cfg.wheel_radius  # [B, 2]
        both_wheels_on_step = torch.all(
            wheel_bottom_z >= (self.ref_step_z.unsqueeze(-1) - self.cfg.wheel_z_tolerance),
            dim=1,
        )

        if self.cfg.wheel_contact_sensor in self.env.scene.sensors:
            cs: ContactSensor = self.env.scene[self.cfg.wheel_contact_sensor]
            if cs.data.force is not None:
                f_norm = torch.linalg.norm(cs.data.force, dim=-1)  # [B, 2]
                both_wheel_contact = torch.all(f_norm > self.cfg.contact_force_threshold, dim=1)
            elif cs.data.found is not None:
                both_wheel_contact = torch.all(cs.data.found > 0, dim=1)
            else:
                both_wheel_contact = torch.ones_like(active)
        else:
            both_wheel_contact = torch.ones_like(active)

        success_cond = (
            active
            & both_wheel_contact
            & both_wheels_on_step
            & (body_rel_h >= (height_cmd - self.cfg.body_height_error))
        )
        self.success_time = torch.where(
            success_cond, self.success_time + dt, torch.zeros_like(self.success_time)
        )
        success_exit = active & (self.success_time >= self.cfg.success_duration_s)

        # 4. Failure / timeout exit
        drop_exit = (
            active
            & (self.state_time >= self.cfg.min_drop_check_time_s)
            & (ahead_z < (self.ref_step_z - self.cfg.drop_threshold))
        )
        timeout_exit = active & (self.state_time >= self.cfg.timeout_duration_s)
        failure_exit = (drop_exit | timeout_exit) & (~success_exit)

        self.success_event.copy_(success_exit)
        self.fast_success_time = torch.where(
            success_exit,
            torch.clamp(self.state_time - self.cfg.success_duration_s, min=0.0),
            torch.zeros_like(self.state_time),
        )
        self.failure_reset.copy_(failure_exit)

        next_active = active & (~success_exit) & (~failure_exit)
        self.active.copy_(next_active)
        cleared = success_exit | failure_exit
        if torch.any(cleared):
            self.state_time[cleared] = 0.0
            self.success_time[cleared] = 0.0
            self.ref_step_z[cleared] = 0.0
            self.prev_body_rel_h[cleared] = 0.0


def get_stair_sm(env: ManagerBasedRlEnv) -> StairStateMachine:
    """Lazy-initialize and update the per-env StairStateMachine once per control step."""
    sm = getattr(env, "_infantry_stair_sm", None)
    if sm is None:
        cfg = getattr(env.cfg, "stair_state_cfg", None)
        if cfg is None:
            cfg = StairStateConfig(enabled=False)
        sm = StairStateMachine(env, cfg)
        setattr(env, "_infantry_stair_sm", sm)
    sm.update()
    return sm
