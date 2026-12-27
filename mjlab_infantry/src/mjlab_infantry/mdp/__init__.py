"""MDP components for Dust Infantry v0.1 in mjlab."""

from mjlab.envs.mdp import *  # noqa: F401, F403
from mjlab.tasks.velocity.mdp import *  # noqa: F401, F403

from .commands import InfantryCommand, InfantryCommandCfg
from .observations import (
    actuated_joint_vel,
    command_4d,
    leg_joint_pos,
    relative_base_height,
    stair_state_obs,
    wheel_contact_obs,
)
from .rewards import (
    action_rate_stair_aware,
    base_height_track_exp,
    base_height_track_tight,
    flat_orientation_roll,
    flat_orientation_pitch_exp,
    flat_orientation_pitch_l2,
    leg_joint_acc_l2,
    leg_joint_vel_l2,
    no_fork_x,
    no_fork_z,
    stair_failure_event,
    stair_fast_success_event,
    stair_height_progress,
    stair_success_event,
    stair_wheel_above_ref,
    stand_still_vel_penalty,
    track_ang_vel_z_exp,
    track_ang_vel_z_sq,
    track_lin_vel_x_gated,
    track_lin_vel_x_sq,
    undesired_body_contact,
    wheel_torque_l2,
)
from .stair_state import StairStateConfig, StairStateMachine, get_stair_sm
from .terminations import illegal_body_contact_termination, stair_failure_termination

__all__ = [
    "InfantryCommand",
    "InfantryCommandCfg",
    "StairStateConfig",
    "StairStateMachine",
    "get_stair_sm",
    "command_4d",
    "leg_joint_pos",
    "actuated_joint_vel",
    "relative_base_height",
    "wheel_contact_obs",
    "stair_state_obs",
    "track_lin_vel_x_gated",
    "track_lin_vel_x_sq",
    "track_ang_vel_z_exp",
    "track_ang_vel_z_sq",
    "stand_still_vel_penalty",
    "base_height_track_exp",
    "base_height_track_tight",
    "flat_orientation_pitch_l2",
    "flat_orientation_pitch_exp",
    "flat_orientation_roll",
    "no_fork_x",
    "no_fork_z",
    "undesired_body_contact",
    "action_rate_stair_aware",
    "leg_joint_vel_l2",
    "leg_joint_acc_l2",
    "wheel_torque_l2",
    "stair_wheel_above_ref",
    "stair_height_progress",
    "stair_success_event",
    "stair_fast_success_event",
    "stair_failure_event",
    "stair_failure_termination",
]
