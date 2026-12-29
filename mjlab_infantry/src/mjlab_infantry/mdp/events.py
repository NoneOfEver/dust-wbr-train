"""Custom reset events for Dust Infantry v0.1 in mjlab."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.events import _DEFAULT_ASSET_CFG, _sample_se3_range, resolve_env_ids
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


def reset_root_state_cardinal_biased(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]] | None = None,
    cardinal_prob: float = 0.65,
    cardinal_jitter_rad: float = 0.20,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Reset floating-base root state with cardinal-normal biased yaw sampling.

    With probability `cardinal_prob`, samples yaw around one of the 4 stair-wall normals
    {0, +-pi/2, pi} +- `cardinal_jitter_rad` so head-on two-wheel stair climbs make up
    ~75% of training approaches instead of 26.7%, while the remaining `1 - cardinal_prob`
    uniformly covers all oblique angles (-pi, pi).
    """
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    if n == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]
    pose_samples = _sample_se3_range(pose_range, (n, 6), env.device)

    if cardinal_prob > 0.0:
        use_cardinal = torch.rand(n, device=env.device) < float(cardinal_prob)
        cardinal_idx = torch.randint(0, 4, (n,), device=env.device, dtype=torch.float32)
        cardinal_base = cardinal_idx * (0.5 * math.pi) - math.pi
        jitter = torch.empty(n, device=env.device).uniform_(
            -float(cardinal_jitter_rad), float(cardinal_jitter_rad)
        )
        cardinal_yaw = torch.atan2(
            torch.sin(cardinal_base + jitter), torch.cos(cardinal_base + jitter)
        )
        pose_samples[:, 5] = torch.where(use_cardinal, cardinal_yaw, pose_samples[:, 5])

    default_root_state = asset.data.default_root_state
    assert default_root_state is not None
    root_states = default_root_state[env_ids].clone()

    positions = root_states[:, 0:3] + pose_samples[:, 0:3] + env.scene.env_origins[env_ids]
    orientations_delta = quat_from_euler_xyz(
        pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5]
    )
    orientations = quat_mul(root_states[:, 3:7], orientations_delta)

    vel_samples = _sample_se3_range(velocity_range, (n, 6), env.device)
    velocities = root_states[:, 7:13] + vel_samples

    asset.write_root_link_pose_to_sim(
        torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )
    asset.write_root_link_velocity_to_sim(velocities, env_ids=env_ids)
