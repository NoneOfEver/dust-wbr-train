"""Custom constant-force gas spring actuator for Dust Infantry v0.1 in mjlab."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd
from mjlab.utils.spec import create_motor_actuator

if TYPE_CHECKING:
    from mjlab.entity import Entity


@dataclass(kw_only=True)
class GasSpringActuatorCfg(ActuatorCfg):
    """Constant-force gas spring modeled as a native MuJoCo <motor> on slide joints.

    Applies `nominal_force_n + U(random_range_n[0], random_range_n[1])` at every
    physics substep (500 Hz) with zero policy action dimensions.
    Positive generalized force extends the CAD cylinder/rod assembly (verified in MuJoCo).
    """

    nominal_force_n: float = 300.0
    random_range_n: tuple[float, float] = (-30.0, 30.0)
    effort_limit: float = 400.0
    gear: float = 1.0

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> GasSpringActuator:
        return GasSpringActuator(self, entity, target_ids, target_names)


class GasSpringActuator(Actuator[GasSpringActuatorCfg]):
    """GPU-native constant gas spring actuator with per-episode force randomization."""

    def __init__(
        self,
        cfg: GasSpringActuatorCfg,
        entity: Entity,
        target_ids: list[int],
        target_names: list[str],
    ) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self._force: torch.Tensor | None = None

    def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
        for target_name in target_names:
            actuator = create_motor_actuator(
                spec,
                target_name,
                effort_limit=self.cfg.effort_limit,
                gear=self.cfg.gear,
                armature=self.cfg.armature,
                frictionloss=self.cfg.frictionloss,
                viscous_damping=self.cfg.viscous_damping,
                transmission_type=self.cfg.transmission_type,
            )
            self._mjs_actuators.append(actuator)

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mjwarp.Model,
        data: mjwarp.Data,
        device: str,
    ) -> None:
        super().initialize(mj_model, model, data, device)
        nenvs = data.nworld
        ntargets = len(self._target_ids_list)
        self._force = torch.full(
            (nenvs, ntargets),
            float(self.cfg.nominal_force_n),
            dtype=torch.float32,
            device=device,
        )
        self._sample_force(torch.arange(nenvs, dtype=torch.long, device=device))

    def _sample_force(self, env_ids: torch.Tensor) -> None:
        assert self._force is not None
        lo, hi = float(self.cfg.random_range_n[0]), float(self.cfg.random_range_n[1])
        if hi > lo and len(env_ids) > 0:
            # Shared symmetric offset across left/right + small per-side manufacturing tolerance
            # (prevents unrealistic 60 N left-right imbalance on 20 cm stairs while keeping full ±30 N DR)
            n_envs = len(env_ids)
            n_targets = self._force.shape[1]
            common = torch.empty(
                (n_envs, 1), dtype=torch.float32, device=self._force.device
            ).uniform_(lo, hi)
            diff_lim = min(7.5, 0.25 * 0.5 * (hi - lo))
            diff = torch.empty(
                (n_envs, n_targets), dtype=torch.float32, device=self._force.device
            ).uniform_(-diff_lim, diff_lim)
            delta = torch.clamp(common + diff, min=lo, max=hi)
            self._force[env_ids] = float(self.cfg.nominal_force_n) + delta
        elif len(env_ids) > 0:
            self._force[env_ids] = float(self.cfg.nominal_force_n)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if self._force is None:
            return
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self._force.shape[0], dtype=torch.long, device=self._force.device)
        else:
            ids = env_ids
        self._sample_force(ids)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        assert self._force is not None
        reset_ids = getattr(cmd, "reset_env_ids", None)
        if reset_ids is not None and len(reset_ids) > 0:
            self._sample_force(reset_ids)
        return self._force
