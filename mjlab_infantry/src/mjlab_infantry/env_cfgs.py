"""Environment configurations for Dust Infantry v0.1 in mjlab.

Provides:
- `infantry_flat_env_cfg(play=...)`: Stage 1 flat + full-range height tracking + zero yaw drift.
- `infantry_stair_env_cfg(play=...)`: Stage 2 height-gated synchronized two-wheel 12->20 cm stair climb.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mjlab.terrains as terrain_gen
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointEffortActionCfg, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    RayCastSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import mdp
from .robot_cfg import (
    BODY_COLLISION_REGEX,
    DUST_LEG_ACT_JOINTS,
    DUST_WHEEL_JOINTS,
    WHEEL_GEOM_REGEX,
    get_infantry_robot_cfg,
)


@dataclass
class DustInfantryRlEnvCfg(ManagerBasedRlEnvCfg):
    """ManagerBasedRlEnvCfg carrying our GPU-native StairStateConfig."""

    stair_state_cfg: mdp.StairStateConfig = field(default_factory=mdp.StairStateConfig)


def _make_stair_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
    """Mixed primitive-box stair + flat + rough + slope terrain matching Isaac Lab Stage 2B."""
    if play:
        # Exact fixed-height evaluation stairs: 12.5cm, 17.0cm, 20.0cm + flat
        return TerrainGeneratorCfg(
            size=(9.0, 9.0),
            border_width=4.0,
            num_rows=1,
            num_cols=4,
            curriculum=False,
            sub_terrains={
                "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.25),
                "stairs_12_5cm": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
                    proportion=0.25,
                    step_height_range=(0.125, 0.125),
                    step_width=1.2,
                    platform_width=2.0,
                    border_width=0.25,
                ),
                "stairs_17cm": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
                    proportion=0.25,
                    step_height_range=(0.17, 0.17),
                    step_width=1.2,
                    platform_width=2.0,
                    border_width=0.25,
                ),
                "stairs_20cm": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
                    proportion=0.25,
                    step_height_range=(0.20, 0.20),
                    step_width=1.2,
                    platform_width=2.0,
                    border_width=0.25,
                ),
            },
        )

    return TerrainGeneratorCfg(
        size=(9.0, 9.0),
        border_width=8.0,
        num_rows=8,
        num_cols=8,
        # Uniform coverage across all 8 rows (10.0 -> 20.0 cm): prevents low-stance anti-false-trigger
        # envs from demoting stairs_climb back to Level 0!
        curriculum=False,
        sub_terrains={
            "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.125),
            # Primitive-box uneven terrain (zero HFIELD multi-contact overflow -> 2-3x faster Warp!)
            "random_rough": terrain_gen.BoxRandomGridTerrainCfg(
                proportion=0.200,
                grid_width=0.45,
                grid_height_range=(0.01, 0.04),
                platform_width=2.0,
            ),
            "stairs_descend": terrain_gen.BoxPyramidStairsTerrainCfg(
                proportion=0.125,
                step_height_range=(0.06, 0.20),
                step_width=1.2,
                platform_width=2.0,
                border_width=0.25,
            ),
            # 55% of batch: 16.5 -> 20.5 cm ladder on FIXED cylinder rollers (concentrates all power on 17-20.5 cm!)
            "stairs_climb": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
                proportion=0.550,
                step_height_range=(0.165, 0.205),
                step_width=1.2,
                platform_width=2.0,
                border_width=0.25,
            ),
        },
    )


def _make_base_infantry_env_cfg(
    *,
    stair_mode: bool,
    play: bool,
) -> DustInfantryRlEnvCfg:
    # --- Sensors ---
    # Compact 5x3 (15-ray) yaw-aligned downward scan centered on base (raised +0.5m)
    # Used ONLY for privileged critic & training-only StairStateMachine (actor is 100% blind!)
    terrain_scan = RayCastSensorCfg(
        name="terrain_scan",
        frame=ObjRef(type="site", name="scan_origin", entity="robot"),
        ray_alignment="yaw",
        pattern=GridPatternCfg(
            size=(1.0, 0.5),
            resolution=0.25,
        ),
        max_distance=2.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),  # Terrain only
        debug_vis=False,
    )

    wheel_contact = ContactSensorCfg(
        name="wheel_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=("left_wheel_tire_collision", "right_wheel_tire_collision"),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=False,
    )

    body_contact = ContactSensorCfg(
        name="body_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=(BODY_COLLISION_REGEX,),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )

    leg_cfg = SceneEntityCfg("robot", joint_names=DUST_LEG_ACT_JOINTS, preserve_order=True)
    wheel_cfg = SceneEntityCfg("robot", joint_names=DUST_WHEEL_JOINTS, preserve_order=True)
    all_act_cfg = SceneEntityCfg(
        "robot",
        joint_names=DUST_LEG_ACT_JOINTS + DUST_WHEEL_JOINTS,
        preserve_order=True,
    )

    # --- Observations (100% blind proprioceptive 5-frame history for actor!) ---
    obs_delay_max = 0 if play else 1
    actor_terms: dict[str, ObservationTermCfg] = {
        "command": ObservationTermCfg(
            func=mdp.command_4d,
            params={"command_name": "infantry_cmd"},
        ),
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.2, n_max=0.2),
            scale=0.25,
            delay_min_lag=0,
            delay_max_lag=obs_delay_max,
        ),
        "base_lin_acc": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_acc"},
            noise=Unoise(n_min=-0.3, n_max=0.3),
            scale=0.1,
            delay_min_lag=0,
            delay_max_lag=obs_delay_max,
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            delay_min_lag=0,
            delay_max_lag=obs_delay_max,
        ),
        "leg_joint_pos": ObservationTermCfg(
            func=mdp.leg_joint_pos,
            params={"asset_cfg": leg_cfg, "biased": not play},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            delay_min_lag=0,
            delay_max_lag=obs_delay_max,
        ),
        "actuated_joint_vel": ObservationTermCfg(
            func=mdp.actuated_joint_vel,
            params={"asset_cfg": all_act_cfg},
            noise=Unoise(n_min=-1.5, n_max=1.5),
            scale=0.05,
            delay_min_lag=0,
            delay_max_lag=obs_delay_max,
        ),
        "actuated_joint_torque": ObservationTermCfg(
            func=mdp.actuated_joint_torque,
            params={"asset_cfg": all_act_cfg},
            noise=Unoise(n_min=-0.5, n_max=0.5),
            scale=0.05,
            delay_min_lag=0,
            delay_max_lag=obs_delay_max,
        ),
        "last_action": ObservationTermCfg(func=mdp.last_action),
    }

    critic_terms: dict[str, ObservationTermCfg] = {
        "command": ObservationTermCfg(
            func=mdp.command_4d,
            params={"command_name": "infantry_cmd"},
        ),
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_vel"},
            scale=0.5,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            scale=0.25,
        ),
        "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
        "leg_joint_pos": ObservationTermCfg(
            func=mdp.leg_joint_pos,
            params={"asset_cfg": leg_cfg, "biased": False},
        ),
        "actuated_joint_vel": ObservationTermCfg(
            func=mdp.actuated_joint_vel,
            params={"asset_cfg": all_act_cfg},
            scale=0.05,
        ),
        "last_action": ObservationTermCfg(func=mdp.last_action),
        "relative_base_height": ObservationTermCfg(func=mdp.relative_base_height, scale=5.0),
        "wheel_contact": ObservationTermCfg(
            func=mdp.wheel_contact_obs,
            params={"sensor_name": "wheel_ground_contact"},
        ),
        "stair_state": ObservationTermCfg(func=mdp.stair_state_obs),
        "terrain_scan": ObservationTermCfg(
            func=envs_mdp.height_scan,
            params={"sensor_name": "terrain_scan"},
            scale=0.5,
        ),
    }

    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=not play,
            history_length=3,
            flatten_history_dim=True,
            nan_policy="sanitize",
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
            history_length=1,
            flatten_history_dim=True,
            nan_policy="sanitize",
        ),
    }

    # --- Actions: 4 leg position PD targets (lim=1.80 punches past 300N spring barrier to full 95-96 deg!) + 2 wheels ---
    leg_lim = 1.80 if stair_mode else 0.75
    actions: dict[str, ActionTermCfg] = {
        "leg_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=DUST_LEG_ACT_JOINTS,
            scale=0.30,
            use_default_offset=True,
            preserve_order=True,
            clip={".*": (-leg_lim, leg_lim)},
        ),
        "wheel_effort": JointEffortActionCfg(
            entity_name="robot",
            actuator_names=DUST_WHEEL_JOINTS,
            scale=4.0,
            preserve_order=True,
            clip={".*": (-4.7489855, 4.7489855)},
        ),
    }

    # --- Commands ---
    commands: dict[str, CommandTermCfg] = {
        "infantry_cmd": mdp.InfantryCommandCfg(
            entity_name="robot",
            resampling_time_range=(1000.0, 1000.0) if play else (5.0, 10.0),
            rel_standing_envs=0.0 if play else 0.15,
            bimodal_stair_height=stair_mode and (not play),
            high_height_prob=0.72,
            low_height_range=(0.165, 0.175),
            high_height_range=(0.250, 0.258),
            stair_min_abs_vx=1.2,
            stair_max_abs_vx=1.8,
            lin_vel_x_range=(-1.8, 1.8),
            ang_vel_z_range=(-2.0, 2.0),
            height_range=(0.15, 0.258),
            default_height=0.21,
        )
    }

    # --- Events & Domain Randomization ---
    reset_base_params: dict[str, object] = {
        "pose_range": {
            "x": (-0.25, 0.25),
            "y": (-0.25, 0.25),
            "z": (0.002, 0.015),
            "yaw": (0.0, 0.0) if play else (-math.pi, math.pi),
        },
        "velocity_range": {},
    }
    if stair_mode and not play:
        reset_base_params["cardinal_prob"] = 0.65
        reset_base_params["cardinal_jitter_rad"] = 0.20

    events: dict[str, EventTermCfg] = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_cardinal_biased
            if (stair_mode and not play)
            else mdp.reset_root_state_uniform,
            mode="reset",
            params=reset_base_params,
        ),
        "reset_robot_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }
    if not play:
        events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 10.0),
            params={
                "velocity_range": {
                    "x": (-0.4, 0.4),
                    "y": (-0.2, 0.2),
                    "yaw": (-0.4, 0.4),
                },
            },
        )
        events["wheel_friction"] = EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(WHEEL_GEOM_REGEX,)),
                "operation": "abs",
                "axes": [0],
                "ranges": (0.6, 1.4),
                "shared_random": True,
            },
        )
        events["encoder_bias"] = EventTermCfg(
            mode="startup",
            func=dr.encoder_bias,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": (-0.01, 0.01),
            },
        )
        events["base_com"] = EventTermCfg(
            mode="startup",
            func=dr.body_com_offset,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "operation": "add",
                "ranges": {0: (-0.015, 0.015), 1: (-0.01, 0.01), 2: (-0.015, 0.015)},
            },
        )

    # --- Rewards (anti-pit-braking balance: driving + climbing >> sitting in pit!) ---
    rewards: dict[str, RewardTermCfg] = {
        "track_lin_vel_x": RewardTermCfg(
            func=mdp.track_lin_vel_x_gated,
            weight=5.0 if not stair_mode else 6.0,
            params={"command_name": "infantry_cmd", "sigma": 0.25},
        ),
        "track_lin_vel_x_sq": RewardTermCfg(
            func=mdp.track_lin_vel_x_sq,
            weight=0.0 if not stair_mode else -3.0,
            params={"command_name": "infantry_cmd", "in_stair_scale": 0.0},
        ),
        "track_ang_vel_z": RewardTermCfg(
            func=mdp.track_ang_vel_z_exp,
            weight=3.0 if not stair_mode else 2.5,
            params={"command_name": "infantry_cmd", "sigma": 0.25, "in_stair_scale": 1.2},
        ),
        "track_ang_vel_z_sq": RewardTermCfg(
            func=mdp.track_ang_vel_z_sq,
            weight=-1.5,
            params={"command_name": "infantry_cmd", "in_stair_scale": 1.5},
        ),
        "stand_still": RewardTermCfg(
            func=mdp.stand_still_vel_penalty,
            weight=-2.0,
            params={"command_name": "infantry_cmd", "in_stair_scale": 0.35},
        ),
        "track_height_exp": RewardTermCfg(
            func=mdp.base_height_track_exp,
            weight=2.5 if not stair_mode else 2.0,
            params={"command_name": "infantry_cmd", "sigma": 0.008, "in_stair_scale": 0.0},
        ),
        "track_height_exp_tight": RewardTermCfg(
            func=mdp.base_height_track_tight,
            weight=3.0 if not stair_mode else 1.8,
            params={"command_name": "infantry_cmd", "sigma": 0.001, "in_stair_scale": 0.0},
        ),
        "flat_orientation_pitch_l2": RewardTermCfg(
            func=mdp.flat_orientation_pitch_l2,
            weight=-6.0 if not stair_mode else -4.0,
            params={"in_stair_scale": 0.08},
        ),
        "flat_orientation_pitch_exp": RewardTermCfg(
            func=mdp.flat_orientation_pitch_exp,
            weight=3.0 if not stair_mode else 1.2,
            params={"sigma": 0.02, "in_stair_scale": 0.08},
        ),
        "flat_orientation_roll": RewardTermCfg(
            func=mdp.flat_orientation_roll,
            weight=-10.0,
            params={"in_stair_scale": 1.2},
        ),
        # Balanced two-wheel sync: keeps head-on climbs synchronized while allowing natural slight
        # leg stagger (5cm deadzone) when squaring up on oblique approaches!
        "no_fork_x": RewardTermCfg(
            func=mdp.no_fork_x,
            weight=-2.0,
            params={"threshold": 0.05, "in_stair_scale": 1.5},
        ),
        "no_fork_z": RewardTermCfg(
            func=mdp.no_fork_z,
            weight=-4.5 if stair_mode else -3.0,
            params={"threshold": 0.04 if stair_mode else 0.05, "in_stair_scale": 1.8},
        ),
        "undesired_contact": RewardTermCfg(
            func=mdp.undesired_body_contact,
            weight=-5.0 if not stair_mode else -2.5,
            params={"sensor_name": "body_ground_contact", "in_stair_scale": 0.0},
        ),
        "action_rate": RewardTermCfg(
            func=mdp.action_rate_stair_aware,
            weight=-0.04 if not stair_mode else -0.02,
            params={"in_stair_scale": 0.02},
        ),
        "leg_joint_vel": RewardTermCfg(
            func=mdp.leg_joint_vel_l2,
            weight=-1e-3,
            params={"asset_cfg": leg_cfg, "in_stair_scale": 0.05},
        ),
        "leg_joint_acc": RewardTermCfg(
            func=mdp.leg_joint_acc_l2,
            weight=-2.5e-7,
            params={"asset_cfg": leg_cfg, "in_stair_scale": 0.05},
        ),
        "wheel_torque": RewardTermCfg(
            func=mdp.wheel_torque_l2,
            weight=-1e-4,
            params={"asset_cfg": wheel_cfg},
        ),
    }

    if stair_mode and not play:
        rewards["stair_slide_progress"] = RewardTermCfg(
            func=mdp.stair_slide_progress,
            weight=8.0,
            params={"command_name": "infantry_cmd", "max_vel": 1.6},
        )
        rewards["stair_leg_backswing"] = RewardTermCfg(
            func=mdp.stair_leg_backswing,
            weight=14.0,
            params={"asset_cfg": leg_cfg, "command_name": "infantry_cmd", "target_rad": 1.34},
        )
        rewards["stair_heading_align"] = RewardTermCfg(
            func=mdp.stair_heading_align,
            weight=2.5,
            params={"sigma": 0.08},
        )
        rewards["stair_wheel_above_ref"] = RewardTermCfg(
            func=mdp.stair_wheel_above_ref, weight=3.5
        )
        rewards["stair_height_progress"] = RewardTermCfg(
            func=mdp.stair_height_progress, weight=10.0
        )
        rewards["stair_success_event"] = RewardTermCfg(
            func=mdp.stair_success_event, weight=1800.0
        )
        rewards["stair_fast_success"] = RewardTermCfg(
            func=mdp.stair_fast_success_event, weight=1000.0
        )
        rewards["stair_failure_event"] = RewardTermCfg(
            func=mdp.stair_failure_event, weight=-350.0
        )

    # --- Terminations ---
    terminations: dict[str, TerminationTermCfg] = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "nan_detection": TerminationTermCfg(func=mdp.nan_detection),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation,
            params={"limit_angle": math.radians(75.0 if stair_mode else 35.0)},
        ),
    }
    if not stair_mode:
        # Strict two-wheel balance on Stage 1 Flat: resting chassis/legs on floor dies immediately!
        terminations["illegal_contact"] = TerminationTermCfg(
            func=mdp.illegal_body_contact_termination,
            params={"sensor_name": "body_ground_contact", "force_threshold": 5.0},
        )
    if stair_mode:
        terminations["out_of_terrain_bounds"] = TerminationTermCfg(
            func=mdp.out_of_terrain_bounds,
            time_out=True,
        )
        if not play:
            terminations["stair_failure"] = TerminationTermCfg(
                func=mdp.stair_failure_termination,
            )

    # --- Curriculum ---
    # Uniform terrain coverage (max_init_terrain_level=7) keeps all 8 stair rows (10-20cm) active
    # without low-stance anti-false-trigger envs demoting stairs_climb back to Level 0.
    curriculum: dict[str, CurriculumTermCfg] = {}

    # --- Terrain ---
    if stair_mode:
        terrain_cfg = TerrainEntityCfg(
            terrain_type="generator",
            terrain_generator=_make_stair_terrain_cfg(play=play),
            max_init_terrain_level=0 if play else 7,
        )
    else:
        terrain_cfg = TerrainEntityCfg(terrain_type="plane")

    stair_sm_cfg = mdp.StairStateConfig(enabled=(stair_mode and not play))

    return DustInfantryRlEnvCfg(
        stair_state_cfg=stair_sm_cfg,
        scene=SceneCfg(
            terrain=terrain_cfg,
            entities={"robot": get_infantry_robot_cfg(play=play)},
            sensors=(terrain_scan, wheel_contact, body_contact),
            num_envs=1 if play else 512,
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum=curriculum,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base",
            distance=2.2,
            elevation=-15.0,
            azimuth=135.0,
        ),
        # 500 Hz physics (dt=0.002, decimation=10 -> 50 Hz policy) matching closed-chain stability
        sim=SimulationCfg(
            nconmax=96 if stair_mode else 48,
            njmax=384 if stair_mode else 256,
            mujoco=MujocoCfg(
                timestep=0.002,
                iterations=20,
                ls_iterations=30,
                impratio=5,
                cone="elliptic",
            ),
        ),
        decimation=10,
        episode_length_s=20.0,
    )


def infantry_flat_env_cfg(play: bool = False) -> DustInfantryRlEnvCfg:
    """Stage 1: Flat-ground driving + full height tracking + zero yaw drift."""
    return _make_base_infantry_env_cfg(stair_mode=False, play=play)


def infantry_stair_env_cfg(play: bool = False) -> DustInfantryRlEnvCfg:
    """Stage 2: Height-gated synchronized two-wheel 12->20 cm stair climbing."""
    return _make_base_infantry_env_cfg(stair_mode=True, play=play)
