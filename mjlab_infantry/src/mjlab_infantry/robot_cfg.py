"""Dust Infantry v0.1 robot EntityCfg for mjlab (MuJoCo Warp)."""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinMotorActuatorCfg, BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from .actuators import GasSpringActuatorCfg

INFANTRY_XML: Path = Path(__file__).parent / "assets" / "infantry_mjlab.xml"

# Exact joint groups matching infantry_mjlab.xml & infantry-v0.1.usd
DUST_LEG_ACT_JOINTS: tuple[str, ...] = (
    "left_rear_drive",
    "left_front_drive",
    "right_rear_drive",
    "right_front_drive",
)
DUST_WHEEL_JOINTS: tuple[str, ...] = (
    "left_wheel_spin",
    "right_wheel_spin",
)
DUST_SPRING_JOINTS: tuple[str, ...] = (
    "left_spring_slide",
    "right_spring_slide",
)

# Physical constants (verified against infantry-v0.1.usd & chassis3_params.yaml)
DUST_WHEEL_RADIUS_M: float = 0.058
DUST_WHEEL_EFFORT_LIMIT_NM: float = 4.748985507246377  # M3508 max torque
DUST_LEG_EFFORT_LIMIT_NM: float = 40.0                 # DM-8009 torque limit
DUST_NOMINAL_BASE_HEIGHT_M: float = 0.255              # Slight +2 mm drop cushion above 0.2531 m
DUST_BASE_BOTTOM_OFFSET_M: float = -0.0433             # base_lower bottom minus base origin
DM8009_ARMATURE: float = 1.95e-4 * 9.0 * 9.0           # Reflected rotor inertia J * 9^2
M3508_ARMATURE: float = 0.001


def get_spec() -> mujoco.MjSpec:
    assert INFANTRY_XML.exists(), (
        f"Missing {INFANTRY_XML}. Run scripts/build_mjcf.py first."
    )
    return mujoco.MjSpec.from_file(str(INFANTRY_XML))


WHEEL_GEOM_REGEX = r"^(left|right)_wheel_tire_collision$"
ROLLER_GEOM_REGEX = r"^(left|right)_bumper[12]_g001_collision$"
BODY_COLLISION_REGEX = r"^(base_(lower|upper)|.*_(thigh|shin))_collision$"

INFANTRY_COLLISION = CollisionCfg(
    geom_names_expr=(WHEEL_GEOM_REGEX, ROLLER_GEOM_REGEX, BODY_COLLISION_REGEX),
    contype=0,
    conaffinity=1,
    condim=3,
    priority={WHEEL_GEOM_REGEX: 1, ROLLER_GEOM_REGEX: 1, ".*": 0},
    friction={
        WHEEL_GEOM_REGEX: (1.0, 5e-3, 5e-4),
        ROLLER_GEOM_REGEX: (0.2, 5e-3, 5e-4),
        ".*": (0.4, 5e-3, 5e-4),
    },
    solref=(0.008, 1.0),
    solimp=(0.9, 0.95, 0.001),
)

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, DUST_NOMINAL_BASE_HEIGHT_M),
    rot=(1.0, 0.0, 0.0, 0.0),
    joint_pos={".*": 0.0},
    joint_vel={".*": 0.0},
)


def get_infantry_robot_cfg(play: bool = False) -> EntityCfg:
    """Create a fresh Dust Infantry v0.1 EntityCfg for training or evaluation."""
    delay_min = 0 if play else 1
    delay_max = 0 if play else 3
    spring_rand = (0.0, 0.0) if play else (-30.0, 30.0)

    leg_actuator = BuiltinPositionActuatorCfg(
        target_names_expr=DUST_LEG_ACT_JOINTS,
        stiffness=60.0,
        damping=2.0,
        effort_limit=DUST_LEG_EFFORT_LIMIT_NM,
        armature=DM8009_ARMATURE,
        delay_min_lag=delay_min,
        delay_max_lag=delay_max,
    )
    wheel_actuator = BuiltinMotorActuatorCfg(
        target_names_expr=DUST_WHEEL_JOINTS,
        effort_limit=DUST_WHEEL_EFFORT_LIMIT_NM,
        gear=1.0,
        armature=M3508_ARMATURE,
        delay_min_lag=delay_min,
        delay_max_lag=delay_max,
    )
    spring_actuator = GasSpringActuatorCfg(
        target_names_expr=DUST_SPRING_JOINTS,
        nominal_force_n=300.0,
        random_range_n=spring_rand,
        effort_limit=400.0,
    )

    articulation = EntityArticulationInfoCfg(
        actuators=(leg_actuator, wheel_actuator, spring_actuator),
        soft_joint_pos_limit_factor=0.95,
    )
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(INFANTRY_COLLISION,),
        spec_fn=get_spec,
        articulation=articulation,
    )
