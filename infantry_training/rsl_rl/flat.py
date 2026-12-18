"""Flat-ground balance and longitudinal velocity tracking."""
import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul

from .robot import INFANTRY_CFG, LEG_JOINTS, WHEEL_JOINTS


@configclass
class InfantryFlatCfg(DirectRLEnvCfg):
    decimation = 20
    episode_length_s = 10.0
    action_space = 6
    observation_space = 23
    state_space = 0
    sim = sim_utils.SimulationCfg(
        dt=0.001, render_interval=decimation,
        physx=sim_utils.PhysxCfg(gpu_found_lost_aggregate_pairs_capacity=262144),
    )
    scene = InteractiveSceneCfg(num_envs=256, env_spacing=3.0, replicate_physics=False)
    robot = INFANTRY_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    leg_offset_rad: float = 0.10
    wheel_effort_nm: float = 4.0
    max_speed_m_s: float = 0.35
    max_yaw_rate_rad_s: float = 2.0
    spatial_isolation: bool = False
    observe_forward_speed: bool = False
    wheelbipe_rewards: bool = False
    motion_commands: bool = False


@configclass
class WheelbipeFlatEvents:
    base_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "mass_distribution_params": (0.9, 1.1), "operation": "scale"},
    )
    base_com = EventTermCfg(
        func=mdp.randomize_rigid_body_com, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {"x": (-0.01, 0.01), "y": (-0.005, 0.005), "z": (-0.01, 0.01)}},
    )
    leg_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains, mode="reset", min_step_count_between_reset=720,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINTS)),
                "stiffness_distribution_params": (0.75, 1.25),
                "damping_distribution_params": (0.75, 1.25), "operation": "scale"},
    )


@configclass
class InfantryWheelbipeFlatCfg(InfantryFlatCfg):
    wheelbipe_rewards: bool = True
    max_speed_m_s: float = 2.0
    max_yaw_rate_rad_s: float = 2.0
    leg_theta_weight: float = 0.0
    leg_theta_scale_rad: float = math.radians(15.0)
    events = WheelbipeFlatEvents()
    tire_friction_range: tuple[float, float] = (1.02, 1.38)
    reset_tilt_rad: float = 0.08
    wheel_effort_scale_range: tuple[float, float] = (0.9, 1.1)


class InfantryFlatEnv(DirectRLEnv):
    cfg: InfantryFlatCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        cfg.observation_space = (24 if cfg.observe_forward_speed else 23) + (3 if cfg.motion_commands else 0)
        # The closed-chain asset exceeded the default aggregate-pair capacity at 256 clones.
        if str(cfg.sim.device).startswith("cuda"):
            capacity = 1 << (1024 * cfg.scene.num_envs - 1).bit_length()
            cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = max(
                cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity, capacity,
            )
            cfg.sim.physx.gpu_max_rigid_patch_count = max(
                cfg.sim.physx.gpu_max_rigid_patch_count, capacity // 2,
            )
        if cfg.spatial_isolation:
            cfg.scene.env_spacing = max(cfg.scene.env_spacing, 24.0 if cfg.motion_commands else 6.0)
        super().__init__(cfg, render_mode, **kwargs)
        self.legs, _ = self.robot.find_joints(LEG_JOINTS, preserve_order=True)
        self.wheels, _ = self.robot.find_joints(WHEEL_JOINTS, preserve_order=True)
        self.actions = torch.zeros((self.num_envs, 6), device=self.device)
        self.command = torch.zeros((self.num_envs, 1), device=self.device)
        if cfg.wheelbipe_rewards:
            self.previous_actions = torch.zeros_like(self.actions)
            self.older_actions = torch.zeros_like(self.actions)
            self.wheel_effort_scale = torch.ones_like(self.actions[:, 4:])
            self.wheel_bodies, _ = self.robot.find_bodies(sorted(self._wheel_body_names), preserve_order=True)
            if len(self.wheel_bodies) != 2:
                raise RuntimeError("Wheelbipe rewards require two wheel bodies.")
        if cfg.motion_commands or (cfg.wheelbipe_rewards and cfg.leg_theta_weight > 0.0):
            self._resolve_leg_theta_anchors()
        if cfg.motion_commands:
            self.nominal_leg_length = self._leg_axis_w()[0].norm(dim=-1).mean()
            self.yaw_rate_command = torch.zeros_like(self.command)
            self.leg_length_command = torch.full_like(self.command, self.nominal_leg_length.item())


    def _setup_scene(self):
        self.robot = self.cfg.robot.class_type(self.cfg.robot)
        ground_size = max(100.0, (math.ceil(math.sqrt(self.cfg.scene.num_envs)) + 2) * self.cfg.scene.env_spacing)
        ground = sim_utils.GroundPlaneCfg(
            size=(ground_size, ground_size),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
            ),
        )
        ground.func("/World/Ground", ground)
        self.scene.clone_environments(copy_from_source=True)
        # Isaac's cloner inverts the scene's group rules. Spatial isolation
        # preserves the USD's authored deny lists for robot self-contact.
        if not self.cfg.spatial_isolation:
            self.scene.filter_collisions(global_prim_paths=["/World/Ground"])
        self._set_tire_material()
        self.scene.articulations["robot"] = self.robot

    def _set_tire_material(self):
        from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

        stage = self.scene.stage
        coefficients = [1.2]
        if self.cfg.wheelbipe_rewards:
            coefficients = torch.linspace(*self.cfg.tire_friction_range, steps=32).tolist()
        materials = []
        for index, coefficient in enumerate(coefficients):
            material = UsdShade.Material.Define(stage, f"/World/InfantryTire_{index}")
            physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            physics.CreateStaticFrictionAttr(coefficient)
            physics.CreateDynamicFrictionAttr(coefficient)
            PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("max")
            materials.append(material)
        buckets = None
        if len(materials) > 1:
            buckets = torch.randint(len(materials), (self.cfg.scene.num_envs,)).tolist()
        self._wheel_body_names = set()
        paths = [
            prim.GetPath() for prim in stage.Traverse(Usd.TraverseInstanceProxies())
            if prim.GetName().endswith("_wheel_tire_collision") and prim.HasAPI(UsdPhysics.CollisionAPI)
        ]
        if len(paths) != self.cfg.scene.num_envs * 2:
            raise RuntimeError(f"Expected two Infantry tire colliders per environment, found {len(paths)}")
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            while prim.IsInstanceProxy():
                owner = prim.GetParent()
                while owner.IsInstanceProxy():
                    owner = owner.GetParent()
                owner.SetInstanceable(False)
                prim = stage.GetPrimAtPath(path)
            material = materials[0]
            if buckets is not None:
                env_name = path.pathString.split("/")[3]
                material = materials[buckets[int(env_name.removeprefix("env_"))]]
            if self.cfg.motion_commands or buckets is not None:
                body = prim.GetParent()
                while body.IsValid() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    body = body.GetParent()
                if not body.IsValid():
                    raise RuntimeError(f"No rigid body for wheel collider {path}")
                self._wheel_body_names.add(body.GetName())
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")

    def _resolve_leg_theta_anchors(self):
        from pxr import Usd, UsdPhysics

        robot_prim = self.scene.stage.GetPrimAtPath("/World/envs/env_0/Robot")
        names = [f"{side}_{joint}" for side in ("left", "right") for joint in ("thigh_pivot", "wheel_spin")]
        joints = {
            prim.GetName(): UsdPhysics.Joint(prim)
            for prim in Usd.PrimRange(robot_prim)
            if prim.GetName() in names and prim.IsA(UsdPhysics.Joint)
        }
        body_names = []
        anchors = []
        for name in names:
            joint = joints[name]
            endpoints = {
                joint.GetBody0Rel().GetTargets()[0].name: joint.GetLocalPos0Attr().Get(),
                joint.GetBody1Rel().GetTargets()[0].name: joint.GetLocalPos1Attr().Get(),
            }
            candidates = {"base"} if name.endswith("_thigh_pivot") else self._wheel_body_names
            (body_name,) = endpoints.keys() & candidates
            body_names.append(body_name)
            anchors.append(tuple(endpoints[body_name]))
        self.leg_theta_bodies = [self.robot.body_names.index(name) for name in body_names]
        self.leg_theta_anchors_b = torch.tensor(anchors, dtype=torch.float32, device=self.device)

    def _leg_axis_w(self):
        data = self.robot.data
        rotation = data.body_link_quat_w[:, self.leg_theta_bodies]
        offset = quat_apply(rotation, self.leg_theta_anchors_b.expand(self.num_envs, -1, -1))
        anchors_w = data.body_link_pos_w[:, self.leg_theta_bodies] + offset
        # Each pair is the chassis hip anchor and the wheel axle anchor.
        return anchors_w[:, ::2] - anchors_w[:, 1::2]

    def set_motion_commands(self, commands):
        """Set per-environment [forward m/s, yaw rad/s, leg length m] after reset."""
        if not self.cfg.motion_commands or commands.shape != (self.num_envs, 3):
            raise ValueError("Motion commands require an enabled task and shape (num_envs, 3).")
        self.command.copy_(commands[:, 0:1])
        self.yaw_rate_command.copy_(commands[:, 1:2])
        self.leg_length_command.copy_(commands[:, 2:3])

    def _pre_physics_step(self, actions):
        if self.cfg.wheelbipe_rewards:
            self.older_actions.copy_(self.previous_actions)
            self.previous_actions.copy_(self.actions)
        self.actions[:] = actions.clamp(-1.0, 1.0)

    def _apply_action(self):
        neutral = self.robot.data.default_joint_pos[:, self.legs]
        self.robot.set_joint_position_target(
            neutral + self.cfg.leg_offset_rad * self.actions[:, :4], joint_ids=self.legs,
        )
        effort = self.cfg.wheel_effort_nm * self.actions[:, 4:]
        if self.cfg.wheelbipe_rewards:
            effort = effort * self.wheel_effort_scale
        self.robot.set_joint_effort_target(effort, joint_ids=self.wheels)

    def _forward_speed(self):
        # The CAD base frame points opposite the vehicle's forward direction.
        return -self.robot.data.root_lin_vel_b[:, 0]

    def _get_observations(self):
        data = self.robot.data
        features = (
            data.projected_gravity_b, data.root_ang_vel_b,
            data.joint_pos[:, self.legs] - data.default_joint_pos[:, self.legs],
            data.joint_vel[:, self.legs + self.wheels], self.command, self.actions,
        )
        if self.cfg.observe_forward_speed:
            features += (self._forward_speed()[:, None],)
        if self.cfg.motion_commands:
            mean_length = self._leg_axis_w().norm(dim=-1).mean(dim=-1, keepdim=True)
            features += (self.yaw_rate_command, self.leg_length_command, mean_length)
        return {"policy": torch.cat(features, dim=-1)}

    def _get_rewards(self):
        if self.cfg.wheelbipe_rewards:
            return self._get_wheelbipe_rewards()
        data = self.robot.data
        speed_error = self._forward_speed() - self.command[:, 0]
        upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
        return (torch.exp(-speed_error.square() / 0.09) + upright
                - 0.03 * data.root_ang_vel_b.square().sum(dim=-1)
                - 0.01 * self.actions.square().sum(dim=-1)) * self.step_dt

    def _get_wheelbipe_rewards(self):
        data = self.robot.data
        speed = self._forward_speed()
        command = self.command[:, 0]
        speed_error = (speed - command).square()
        pitch_sine, roll_sine = data.projected_gravity_b[:, :2].unbind(dim=1)
        tilt_weight = 2.0 * torch.exp(-command.square() / 3.0) + 2.0
        orientation = (
            torch.exp(-pitch_sine.square() / 0.02) + torch.exp(-roll_sine.square() / 0.01)
            - 2.0 * tilt_weight.square() * (pitch_sine.square() + roll_sine.square())
        )
        wheel_span = data.body_pos_w[:, self.wheel_bodies[0]] - data.body_pos_w[:, self.wheel_bodies[1]]
        stagger = quat_apply_inverse(data.root_quat_w, wheel_span)[:, 0]
        height_error = data.root_pos_w[:, 2] - data.default_root_state[:, 2]
        action_rate = self.actions - self.previous_actions
        action_acc = action_rate - (self.previous_actions - self.older_actions)
        wheel_power = (data.applied_torque[:, self.wheels] * data.joint_vel[:, self.wheels]).abs().sum(dim=-1)
        reward = (
            2.5 * torch.exp(-speed_error / 0.25)
            + 1.5 * torch.exp(-speed_error / 0.04)
            - 0.5 * speed_error.clamp(max=4.0)
            + orientation
            - speed.square() * (command.abs() < 0.1)
            + torch.exp(-height_error.square() / 0.01) - height_error.square()
            - (5.0 * stagger).square()
            - 0.5 * data.root_lin_vel_b[:, 2].square()
            - 0.05 * data.root_ang_vel_b[:, :2].square().sum(dim=-1)
            - 0.005 * data.joint_vel[:, self.legs].square().sum(dim=-1)
            - 0.0001 * data.applied_torque[:, self.legs].square().sum(dim=-1)
            - 0.0001 * wheel_power
            - 0.01 * action_rate.square().sum(dim=-1)
            - 0.05 * action_acc[:, :4].square().sum(dim=-1)
            - 0.01 * action_acc[:, 4:].square().sum(dim=-1)
            - 200.0 * self.extras["termination_causes"]["fallen"]
        )
        if self.cfg.motion_commands or self.cfg.leg_theta_weight > 0.0:
            axis = self._leg_axis_w()
        if self.cfg.motion_commands:
            yaw_error = data.root_ang_vel_b[:, 2] - self.yaw_rate_command[:, 0]
            length_error = axis.norm(dim=-1) - self.leg_length_command
            reward += 1.5 * torch.exp(-yaw_error.square() / 0.25) - 0.25 * yaw_error.square().clamp(max=4.0)
            reward += 0.5 * torch.exp(-(length_error / 0.03).square()).mean(dim=-1)
        if self.cfg.leg_theta_weight > 0.0:
            theta = torch.atan2(axis[..., :2].norm(dim=-1), axis[..., 2])
            normalized_theta = theta / self.cfg.leg_theta_scale_rad
            theta_cost = torch.where(normalized_theta <= 1.0, normalized_theta.square(), 2.0 * normalized_theta - 1.0)
            reward -= self.cfg.leg_theta_weight * theta_cost.mean(dim=-1)
        if self.common_step_counter % 24 == 0:
            self.extras["log"] = {
                "flat/pitch_abs_deg": torch.rad2deg(pitch_sine.clamp(-1, 1).asin()).abs().mean(),
                "flat/speed_mae_m_s": speed_error.sqrt().mean(),
                "flat/wheel_stagger_abs_m": stagger.abs().mean(),
            }
            if self.cfg.motion_commands:
                self.extras["log"]["flat/yaw_mae_rad_s"] = yaw_error.abs().mean()
                self.extras["log"]["flat/leg_length_mae_m"] = length_error.abs().mean()
            if self.cfg.leg_theta_weight > 0.0:
                theta_deg = torch.rad2deg(theta).mean(dim=0)
                self.extras["log"]["flat/left_axle_to_hip_theta_deg"] = theta_deg[0]
                self.extras["log"]["flat/right_axle_to_hip_theta_deg"] = theta_deg[1]
        else:
            self.extras.pop("log", None)
        return reward * self.step_dt

    def _get_dones(self):
        data = self.robot.data
        fallen = (data.projected_gravity_b[:, 2] > -0.5) | (data.root_pos_w[:, 2] < 0.10)
        local_xy = data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        cell_limit = 11.5 if self.cfg.motion_commands and self.cfg.spatial_isolation else 1.5
        left_cell = local_xy.abs().amax(dim=-1) > cell_limit
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        self.extras["termination_causes"] = {"fallen": fallen, "left_cell": left_cell, "timeout": timeout}
        return fallen | left_cell, timeout

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        if self.cfg.wheelbipe_rewards:
            limit = self.cfg.reset_tilt_rad
            tilt = torch.empty_like(root[:, :2]).uniform_(-limit, limit)
            rotation = quat_from_euler_xyz(tilt[:, 0], tilt[:, 1], torch.zeros_like(tilt[:, 0]))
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
        if self.cfg.motion_commands:
            yaw = torch.empty_like(self.yaw_rate_command[env_ids]).uniform_(
                -self.cfg.max_yaw_rate_rad_s, self.cfg.max_yaw_rate_rad_s,
            )
            yaw[torch.rand_like(yaw) < 0.2] = 0.0
            self.yaw_rate_command[env_ids] = yaw
            self.leg_length_command[env_ids] = self.nominal_leg_length
        speed = torch.empty_like(self.command[env_ids]).uniform_(
            -self.cfg.max_speed_m_s, self.cfg.max_speed_m_s,
        )
        speed[torch.rand_like(speed) < 0.1] = 0.0
        self.command[env_ids] = speed
