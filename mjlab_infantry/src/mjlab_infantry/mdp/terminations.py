"""Custom terminations for Dust Infantry v0.1 in mjlab."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor

from .stair_state import get_stair_sm

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def stair_failure_termination(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Immediate termination on 5s stair stall or drop-back (zero duration filter bug)."""
    sm = get_stair_sm(env)
    return sm.failure_reset


def illegal_body_contact_termination(
    env: ManagerBasedRlEnv,
    sensor_name: str = "body_ground_contact",
    force_threshold: float = 5.0,
) -> torch.Tensor:
    """Immediate termination if chassis/thigh/shin/bumper rests on the ground (prevents kickstand cheating)."""
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    cs: ContactSensor = env.scene[sensor_name]
    if cs.data.force is not None:
        return torch.any(torch.linalg.norm(cs.data.force, dim=-1) > force_threshold, dim=-1)
    if cs.data.found is not None:
        return torch.any(cs.data.found > 0, dim=-1)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
