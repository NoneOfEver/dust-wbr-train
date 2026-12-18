"""Fallen/belly-down recovery to balanced standing and driving task."""
import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, quat_mul

from .flat import InfantryFlatEnv, InfantryWheelbipeFlatCfg


@configclass
class InfantryRecoverCfg(InfantryWheelbipeFlatCfg):
    observe_forward_speed: bool = True
    motion_commands: bool = True
    leg_theta_weight: float = 0.25
    max_speed_m_s: float = 1.5
    max_yaw_rate_rad_s: float = 1.5
    episode_length_s: float = 10.0
    fallen_spawn_prob: float = 0.70
    settle_duration_s: float = 1.0


class InfantryRecoverEnv(InfantryFlatEnv):
    cfg: InfantryRecoverCfg

    def __init__(self, cfg: InfantryRecoverCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._settle_steps = max(1, round(cfg.settle_duration_s / self.step_dt))
        self.settle_steps_remaining = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        legs_act = self.robot.actuators["legs"]
        self._saved_leg_stiffness = legs_act.stiffness.clone()
        self._saved_leg_damping = legs_act.damping.clone()

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        settling = self.settle_steps_remaining > 0
        if settling.any():
            self.actions[settling] = 0.0
            self.settle_steps_remaining = (self.settle_steps_remaining - 1).clamp(min=0)
            just_finished = settling & (self.settle_steps_remaining == 0)
            if just_finished.any():
                legs_act = self.robot.actuators["legs"]
                legs_act.stiffness[just_finished] = self._saved_leg_stiffness[just_finished]
                legs_act.damping[just_finished] = self._saved_leg_damping[just_finished]

    def _apply_action(self):
        super()._apply_action()
        settling = self.settle_steps_remaining > 0
        if settling.any():
            # Zero wheel torque; leg PD gains are already zeroed while settling.
            self.robot.set_joint_effort_target(
                torch.zeros((int(settling.sum().item()), len(self.wheels)), device=self.device),
                joint_ids=self.wheels,
                env_ids=torch.nonzero(settling, as_tuple=False).squeeze(-1),
            )

    def _get_wheelbipe_rewards(self):
        data = self.robot.data
        speed = self._forward_speed()
        command = self.command[:, 0]
        speed_error = (speed - command).square()
        pitch_sine, roll_sine = data.projected_gravity_b[:, :2].unbind(dim=1)
        upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
        height_error = data.root_pos_w[:, 2] - data.default_root_state[:, 2]
        is_standing = (upright > 0.88) & (height_error > -0.08)
        stand_gate = upright.square()

        wheel_span = data.body_pos_w[:, self.wheel_bodies[0]] - data.body_pos_w[:, self.wheel_bodies[1]]
        stagger = quat_apply_inverse(data.root_quat_w, wheel_span)[:, 0]
        action_rate = self.actions - self.previous_actions
        action_acc = action_rate - (self.previous_actions - self.older_actions)
        wheel_power = (data.applied_torque[:, self.wheels] * data.joint_vel[:, self.wheels]).abs().sum(dim=-1)

        axis = self._leg_axis_w()
        yaw_error = data.root_ang_vel_b[:, 2] - self.yaw_rate_command[:, 0]
        length_error = axis.norm(dim=-1) - self.leg_length_command

        # Always-on recovery rewards: get upright and lift chassis to nominal height.
        recovery = (
            3.0 * upright
            + 2.0 * torch.exp(-pitch_sine.square() / 0.04)
            + 1.5 * torch.exp(-roll_sine.square() / 0.02)
            + 3.0 * torch.exp(-height_error.square() / 0.02)
            - 2.0 * height_error.square()
            + 2.0 * data.root_lin_vel_w[:, 2].clamp(0.0, 1.0) * (~is_standing).float()
        )
        # Driving & balance rewards gated by uprightness so recovery isn't blocked.
        locomotion = stand_gate * (
            2.5 * torch.exp(-speed_error / 0.25)
            + 1.5 * torch.exp(-speed_error / 0.04)
            - 0.5 * speed_error.clamp(max=4.0)
            - speed.square() * (command.abs() < 0.1)
            + 1.5 * torch.exp(-yaw_error.square() / 0.25)
            - 0.25 * yaw_error.square().clamp(max=4.0)
            + 0.5 * torch.exp(-(length_error / 0.04).square()).mean(dim=-1)
            - (3.0 * stagger).square()
        )
        regularization = (
            - 0.005 * data.joint_vel[:, self.legs].square().sum(dim=-1)
            - 0.0001 * data.applied_torque[:, self.legs].square().sum(dim=-1)
            - 0.0001 * wheel_power
            - 0.01 * action_rate.square().sum(dim=-1)
            - 0.05 * action_acc[:, :4].square().sum(dim=-1)
            - 0.01 * action_acc[:, 4:].square().sum(dim=-1)
        )
        reward = recovery + locomotion + regularization
        if self.cfg.leg_theta_weight > 0.0:
            theta = torch.atan2(axis[..., :2].norm(dim=-1), axis[..., 2])
            normalized_theta = theta / self.cfg.leg_theta_scale_rad
            theta_cost = torch.where(normalized_theta <= 1.0, normalized_theta.square(), 2.0 * normalized_theta - 1.0)
            reward -= self.cfg.leg_theta_weight * is_standing.float() * theta_cost.mean(dim=-1)
        # Do not reward or penalize while motors are disabled during the ground-settle phase.
        active = self.settle_steps_remaining == 0
        reward = torch.where(active, reward, torch.zeros_like(reward))

        if self.common_step_counter % 24 == 0:
            active_f = active.float()
            active_count = active_f.sum().clamp(min=1.0)
            self.extras["log"] = {
                "recover/standing_fraction": (is_standing.float() * active_f).sum() / active_count,
                "recover/base_height_m": (data.root_pos_w[:, 2] * active_f).sum() / active_count,
                "flat/pitch_abs_deg": torch.rad2deg(pitch_sine.clamp(-1, 1).asin()).abs().mean(),
                "flat/speed_mae_m_s": speed_error.sqrt().mean(),
                "flat/yaw_mae_rad_s": yaw_error.abs().mean(),
                "flat/leg_length_mae_m": length_error.abs().mean(),
            }
            if self.cfg.leg_theta_weight > 0.0:
                theta_deg = torch.rad2deg(theta).mean(dim=0)
                self.extras["log"]["flat/left_axle_to_hip_theta_deg"] = theta_deg[0]
                self.extras["log"]["flat/right_axle_to_hip_theta_deg"] = theta_deg[1]
        else:
            self.extras.pop("log", None)
        return reward * self.step_dt

    def _get_dones(self):
        data = self.robot.data
        fallen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        local_xy = data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        cell_limit = 11.5 if self.cfg.spatial_isolation else 1.5
        left_cell = local_xy.abs().amax(dim=-1) > cell_limit
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        self.extras["termination_causes"] = {"fallen": fallen, "left_cell": left_cell, "timeout": timeout}
        return left_cell, timeout

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super(InfantryFlatEnv, self)._reset_idx(env_ids)
        count = len(env_ids)
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()

        fallen_mask = torch.rand(count, device=self.device) < self.cfg.fallen_spawn_prob
        # Normal upright spawns (30%): small tilt.
        limit = self.cfg.reset_tilt_rad
        roll = torch.empty(count, device=self.device).uniform_(-limit, limit)
        pitch = torch.empty(count, device=self.device).uniform_(-limit, limit)
        if fallen_mask.any():
            n_fallen = int(fallen_mask.sum().item())
            # Spawn above ground with guaranteed forward/backward tip-over (±40 to ±89 deg), no side-roll flip.
            root[fallen_mask, 2] = 0.35
            sign = torch.where(torch.rand(n_fallen, device=self.device) < 0.5, -1.0, 1.0)
            pitch[fallen_mask] = sign * torch.empty(n_fallen, device=self.device).uniform_(0.70, 1.55)
            roll[fallen_mask] = torch.empty(n_fallen, device=self.device).uniform_(-0.20, 0.20)
        rotation = quat_from_euler_xyz(roll, pitch, torch.zeros_like(roll))
        root[:, 3:7] = quat_mul(root[:, 3:7], rotation)

        # Save post-reset randomized leg gains, then disable leg motors during ground-settle for fallen envs.
        legs_act = self.robot.actuators["legs"]
        self._saved_leg_stiffness[env_ids] = legs_act.stiffness[env_ids]
        self._saved_leg_damping[env_ids] = legs_act.damping[env_ids]
        self.settle_steps_remaining[env_ids] = torch.where(
            fallen_mask,
            torch.full((count,), self._settle_steps, dtype=torch.long, device=self.device),
            torch.zeros(count, dtype=torch.long, device=self.device),
        )
        if fallen_mask.any():
            fallen_env_ids = env_ids[fallen_mask]
            legs_act.stiffness[fallen_env_ids] = 0.0
            legs_act.damping[fallen_env_ids] = 0.0

        self.previous_actions[env_ids] = 0.0
        self.older_actions[env_ids] = 0.0
        self.wheel_effort_scale[env_ids] = torch.empty((count, 2), device=self.device).uniform_(
            *self.cfg.wheel_effort_scale_range
        )
        self.robot.write_root_state_to_sim(root, env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.actions[env_ids] = 0.0

        yaw = torch.empty_like(self.yaw_rate_command[env_ids]).uniform_(
            -self.cfg.max_yaw_rate_rad_s, self.cfg.max_yaw_rate_rad_s,
        )
        yaw[torch.rand_like(yaw) < 0.3] = 0.0
        speed = torch.empty_like(self.command[env_ids]).uniform_(
            -self.cfg.max_speed_m_s, self.cfg.max_speed_m_s,
        )
        speed[torch.rand_like(speed) < 0.3] = 0.0
        # Half of fallen spawns get pure zero-velocity stand-up & balance commands.
        pure_stand = fallen_mask & (torch.rand(count, device=self.device) < 0.5)
        speed[pure_stand] = 0.0
        yaw[pure_stand] = 0.0
        self.command[env_ids] = speed
        self.yaw_rate_command[env_ids] = yaw
        self.leg_length_command[env_ids] = self.nominal_leg_length
