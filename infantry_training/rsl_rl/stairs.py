"""End-to-end 6-dim RL policy for 0.20m stair climbing + wall/17mm-bump robustness."""
import math

import torch

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, quat_mul

from .flat import InfantryFlatEnv, InfantryWheelbipeFlatCfg


# 0.20 flat | 0.25 17mm projectile bumps | 0.35 fixed 0.20m stairs | 0.20 0.60m walls
STAIRS_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(10.0, 10.0),
    border_width=20.0,
    num_rows=1,
    num_cols=512,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.10),
        "balls_17mm": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.10,
            noise_range=(0.0, 0.017),
            noise_step=0.005,
            downsampled_scale=0.12,
            border_width=0.5,
        ),
        "stair_20cm": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.70,
            step_height_range=(0.10, 0.10),
            step_width=1.2,
            platform_width=2.5,
            border_width=0.5,
            holes=False,
        ),
        "wall_60cm": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.10,
            step_height_range=(0.60, 0.60),
            step_width=1.5,
            platform_width=3.5,
            border_width=0.5,
            holes=False,
        ),
    },
)


@configclass
class InfantryStairsCfg(InfantryWheelbipeFlatCfg):
    action_space: int = 6
    observe_forward_speed: bool = True
    motion_commands: bool = True
    leg_offset_rad: float = 0.45
    leg_theta_weight: float = 0.25
    max_speed_m_s: float = 1.5
    max_yaw_rate_rad_s: float = 1.5
    episode_length_s: float = 12.0
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=STAIRS_TERRAIN_CFG,
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
        debug_vis=False,
    )


class InfantryStairsEnv(InfantryFlatEnv):
    cfg: InfantryStairsCfg

    def __init__(self, cfg: InfantryStairsCfg, render_mode=None, **kwargs):
        cfg.spatial_isolation = False
        cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = max(
            cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity, 2 * 1024 * 1024,
        )
        if cfg.terrain.terrain_generator is not None:
            cfg.terrain.terrain_generator.num_cols = max(
                cfg.terrain.terrain_generator.num_cols, cfg.scene.num_envs,
            )
        super().__init__(cfg, render_mode, **kwargs)
        wheel_z = self.robot.data.body_pos_w[0, self.wheel_bodies, 2].mean()
        self._nominal_base_above_wheel = (self.robot.data.default_root_state[0, 2] - wheel_z).clamp(min=0.15)
        cols = torch.arange(self.num_envs, device=self.device, dtype=torch.float32) / max(
            1, cfg.terrain.terrain_generator.num_cols,
        )
        self._is_flat = cols < 0.10
        self._is_balls = (cols >= 0.10) & (cols < 0.20)
        self._is_stair = (cols >= 0.20) & (cols < 0.90)
        self._is_wall = cols >= 0.90

    def _setup_scene(self):
        self.robot = self.cfg.robot.class_type(self.cfg.robot)
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)
        self.scene.clone_environments(copy_from_source=True)
        # Preserve the USD's authored self-collision deny lists by giving each env its own terrain patch.
        self._set_tire_material()
        self.scene.articulations["robot"] = self.robot

    def _get_wheelbipe_rewards(self):
        data = self.robot.data
        speed = self._forward_speed()
        command = self.command[:, 0]
        speed_error = (speed - command).square()
        pitch_sine, roll_sine = data.projected_gravity_b[:, :2].unbind(dim=1)
        tilt_weight = 2.0 * torch.exp(-command.square() / 3.0) + 2.0

        wheel_span = data.body_pos_w[:, self.wheel_bodies[0]] - data.body_pos_w[:, self.wheel_bodies[1]]
        stagger = quat_apply_inverse(data.root_quat_w, wheel_span)[:, 0]
        wheel_z = data.body_pos_w[:, self.wheel_bodies, 2].mean(dim=-1)
        height_error = (data.root_pos_w[:, 2] - wheel_z) - self._nominal_base_above_wheel
        action_rate = self.actions - self.previous_actions
        action_acc = action_rate - (self.previous_actions - self.older_actions)
        wheel_power = (data.applied_torque[:, self.wheels] * data.joint_vel[:, self.wheels]).abs().sum(dim=-1)

        axis = self._leg_axis_w()
        yaw_error = data.root_ang_vel_b[:, 2] - self.yaw_rate_command[:, 0]
        length_error = axis.norm(dim=-1) - self.leg_length_command

        blocked = (command > 0.3) & (speed < 0.5 * command)
        climbing_stair = self._is_stair & blocked
        blocked_wall = self._is_wall & blocked
        strict_posture = (~climbing_stair).float()

        # Strong reward for actually climbing up onto the stair; penalize stalling in front of it.
        z_gain = (data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2] - data.default_root_state[:, 2]).clamp(0.0, 0.50)
        on_higher_step = (z_gain > 0.07).float()
        stair_progress = self._is_stair.float() * (
            30.0 * z_gain + 5.0 * on_higher_step - 3.0 * climbing_stair.float()
        )

        orientation = (
            strict_posture * (torch.exp(-pitch_sine.square() / 0.03) + torch.exp(-roll_sine.square() / 0.015))
            - (0.3 + 1.5 * strict_posture) * tilt_weight.square() * (pitch_sine.square() + roll_sine.square())
        )
        speed_track = (
            2.5 * torch.exp(-speed_error / 0.25)
            + 1.5 * torch.exp(-speed_error / 0.04)
            - 0.5 * speed_error.clamp(max=4.0)
        ) * (~blocked_wall).float()

        reward = (
            speed_track
            + orientation
            + stair_progress
            - speed.square() * (command.abs() < 0.1)
            + strict_posture * (torch.exp(-height_error.square() / 0.02) - height_error.square())
            - (1.0 + 4.0 * strict_posture) * stagger.square()
            + 1.5 * torch.exp(-yaw_error.square() / 0.25) - 1.5 * yaw_error.square().clamp(max=4.0)
            + 0.5 * strict_posture * torch.exp(-(length_error / 0.04).square()).mean(dim=-1)
            - 0.5 * strict_posture * data.root_lin_vel_b[:, 2].square()
            - 0.05 * data.root_ang_vel_b[:, :2].square().sum(dim=-1)
            - 0.01 * data.joint_vel[:, self.legs].square().sum(dim=-1)
            - 2e-6 * data.joint_acc[:, self.legs].square().sum(dim=-1)
            - 0.0003 * data.applied_torque[:, self.legs].square().sum(dim=-1)
            - 0.0001 * wheel_power
            - 0.05 * strict_posture * action_rate.square().sum(dim=-1)
            - 0.15 * strict_posture * action_acc[:, :4].square().sum(dim=-1)
            - 0.02 * strict_posture * action_acc[:, 4:].square().sum(dim=-1)
            - 50.0 * self.extras["termination_causes"]["fallen"]
        )
        if self.cfg.leg_theta_weight > 0.0:
            theta = torch.atan2(axis[..., :2].norm(dim=-1), axis[..., 2])
            normalized_theta = theta / self.cfg.leg_theta_scale_rad
            theta_cost = torch.where(normalized_theta <= 1.0, normalized_theta.square(), 2.0 * normalized_theta - 1.0)
            reward -= self.cfg.leg_theta_weight * strict_posture * theta_cost.mean(dim=-1)

        if self.common_step_counter % 24 == 0:
            self.extras["log"] = {
                "flat/pitch_abs_deg": torch.rad2deg(pitch_sine.clamp(-1, 1).asin()).abs().mean(),
                "flat/speed_mae_m_s": speed_error.sqrt().mean(),
                "flat/yaw_mae_rad_s": yaw_error.abs().mean(),
                "stairs/climb_active_frac": climbing_stair.float().mean(),
                "stairs/stair_z_gain_m": z_gain[self._is_stair].mean() if self._is_stair.any() else torch.tensor(0.0, device=self.device),
                "stairs/climbed_20cm_frac": (z_gain[self._is_stair] > 0.14).float().mean() if self._is_stair.any() else torch.tensor(0.0, device=self.device),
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
        fallen = data.projected_gravity_b[:, 2] > -0.26
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        self.extras["termination_causes"] = {"fallen": fallen, "left_cell": torch.zeros_like(fallen), "timeout": timeout}
        return fallen, timeout

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super(InfantryFlatEnv, self)._reset_idx(env_ids)
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.terrain.env_origins[env_ids]
        limit = self.cfg.reset_tilt_rad
        tilt = torch.empty_like(root[:, :2]).uniform_(-limit, limit)
        yaw_init = torch.empty_like(tilt[:, 0]).uniform_(-math.pi, math.pi)
        rotation = quat_from_euler_xyz(tilt[:, 0], tilt[:, 1], yaw_init)
        root[:, 3:7] = quat_mul(root[:, 3:7], rotation)
        self.previous_actions[env_ids] = 0.0
        self.older_actions[env_ids] = 0.0
        self.wheel_effort_scale[env_ids] = torch.empty_like(tilt).uniform_(*self.cfg.wheel_effort_scale_range)
        self.robot.write_root_state_to_sim(root, env_ids)
        self.robot.write_joint_state_to_sim(
            self.robot.data.default_joint_pos[env_ids],
            self.robot.data.default_joint_vel[env_ids], env_ids=env_ids,
        )
        self.actions[env_ids] = 0.0
        yaw = torch.empty_like(self.yaw_rate_command[env_ids]).uniform_(
            -self.cfg.max_yaw_rate_rad_s, self.cfg.max_yaw_rate_rad_s,
        )
        yaw[torch.rand_like(yaw) < 0.8] = 0.0
        self.yaw_rate_command[env_ids] = yaw
        self.leg_length_command[env_ids] = self.nominal_leg_length
        speed = torch.empty_like(self.command[env_ids]).uniform_(0.3, self.cfg.max_speed_m_s)
        speed[torch.rand_like(speed) < 0.1] = 0.0
        self.command[env_ids] = speed
