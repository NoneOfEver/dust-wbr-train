"""4D velocity + height command generator with height-gated bimodal stair sampling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    import viser

    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class InfantryCommandCfg(CommandTermCfg):
    """Command generator producing [vx, vy=0, wz, height_cmd].

    Supports two modes:
    - Flat mode (`bimodal_stair_height=False`): uniform height in `height_range`.
    - Height-gated stair mode (`bimodal_stair_height=True`): samples high climb-ready
      stance `high_height_range` with probability `high_height_prob` (enabling stair
      climbing) and low cruise stance `low_height_range` otherwise (gate OFF, zero false
      triggers).
    """

    entity_name: str = "robot"
    lin_vel_x_range: tuple[float, float] = (-1.8, 1.8)
    ang_vel_z_range: tuple[float, float] = (-2.0, 2.0)
    height_range: tuple[float, float] = (0.15, 0.258)
    default_height: float = 0.21

    rel_standing_envs: float = 0.15

    # Height-gated stair mode options
    bimodal_stair_height: bool = False
    high_height_prob: float = 0.70
    low_height_range: tuple[float, float] = (0.165, 0.175)
    high_height_range: tuple[float, float] = (0.240, 0.258)
    stair_min_abs_vx: float = 0.7
    stair_max_abs_vx: float = 1.6
    stair_ang_vel_z_range: tuple[float, float] = (-0.05, 0.05)
    stair_full_turn_prob: float = 0.25

    def build(self, env: ManagerBasedRlEnv) -> InfantryCommand:
        return InfantryCommand(self, env)


class InfantryCommand(CommandTerm):
    """Generates [vx, vy=0, wz, height_cmd] commands with optional Viser GUI sliders."""

    cfg: InfantryCommandCfg

    def __init__(self, cfg: InfantryCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        # [vx, vy, wz, height_cmd]
        self._cmd = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.float32)
        self._cmd[:, 3] = float(cfg.default_height)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Compatibility attributes for mjlab terrain_levels_vel curriculum
        self.commanded_displacement_w = torch.zeros(self.num_envs, 2, device=self.device)
        self.episode_start_pos_w = torch.zeros(self.num_envs, 2, device=self.device)

        self.metrics["error_vel_x"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["cmd_height"] = torch.zeros(self.num_envs, device=self.device)

        self._gui_override = False
        self._gui_sliders: dict[str, Any] = {}

    @property
    def command(self) -> torch.Tensor:
        """Full 4D command tensor [vx, vy, wz, height_cmd]."""
        return self._cmd

    @property
    def vel_command_b(self) -> torch.Tensor:
        """3D velocity view [vx, vy, wz]."""
        return self._cmd[:, :3]

    @property
    def height_cmd(self) -> torch.Tensor:
        """1D target base height above ground [m]."""
        return self._cmd[:, 3]

    def _update_metrics(self) -> None:
        max_steps = max(self.cfg.resampling_time_range[1] / self._env.step_dt, 1.0)
        err_vx = torch.abs(self._cmd[:, 0] - self.robot.data.root_link_lin_vel_b[:, 0])
        err_wz = torch.abs(self._cmd[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
        self.metrics["error_vel_x"] += err_vx / max_steps
        self.metrics["error_vel_yaw"] += err_wz / max_steps
        self.metrics["cmd_height"] = self._cmd[:, 3].clone()

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0 or self._gui_override:
            return
        r = torch.empty(n, device=self.device)

        if self.cfg.bimodal_stair_height:
            # 75%: Bimodal high/low height-gating for straight stair climbing
            is_high = r.uniform_(0.0, 1.0) < self.cfg.high_height_prob
            h_low = torch.empty(n, device=self.device).uniform_(*self.cfg.low_height_range)
            h_high = torch.empty(n, device=self.device).uniform_(*self.cfg.high_height_range)
            self._cmd[env_ids, 3] = torch.where(is_high, h_high, h_low)

            mag = torch.empty(n, device=self.device).uniform_(
                self.cfg.stair_min_abs_vx, self.cfg.stair_max_abs_vx
            )
            sign = torch.where(
                torch.empty(n, device=self.device).uniform_(0.0, 1.0) < 0.5, -1.0, 1.0
            )
            self._cmd[env_ids, 0] = mag * sign
            self._cmd[env_ids, 1] = 0.0
            self._cmd[env_ids, 2] = torch.empty(n, device=self.device).uniform_(
                *self.cfg.stair_ang_vel_z_range
            )

            # 25%: Preserve full-range turning & velocity/height control so yaw turning never regresses
            full_turn_mask = torch.empty(n, device=self.device).uniform_(0.0, 1.0) < self.cfg.stair_full_turn_prob
            ft_ids = env_ids[full_turn_mask]
            if len(ft_ids) > 0:
                nf = len(ft_ids)
                self._cmd[ft_ids, 0] = torch.empty(nf, device=self.device).uniform_(*self.cfg.lin_vel_x_range)
                self._cmd[ft_ids, 1] = 0.0
                self._cmd[ft_ids, 2] = torch.empty(nf, device=self.device).uniform_(*self.cfg.ang_vel_z_range)
                self._cmd[ft_ids, 3] = torch.empty(nf, device=self.device).uniform_(*self.cfg.height_range)
        else:
            self._cmd[env_ids, 0] = r.uniform_(*self.cfg.lin_vel_x_range)
            self._cmd[env_ids, 1] = 0.0
            self._cmd[env_ids, 2] = torch.empty(n, device=self.device).uniform_(
                *self.cfg.ang_vel_z_range
            )
            self._cmd[env_ids, 3] = torch.empty(n, device=self.device).uniform_(
                *self.cfg.height_range
            )

        # Standing envs (zero velocity, full height range -> enforces zero yaw drift!)
        standing = torch.empty(n, device=self.device).uniform_(0.0, 1.0) < self.cfg.rel_standing_envs
        self.is_standing_env[env_ids] = standing
        stand_ids = env_ids[standing]
        if len(stand_ids) > 0:
            self._cmd[stand_ids, :3] = 0.0
            self._cmd[stand_ids, 3] = torch.empty(len(stand_ids), device=self.device).uniform_(
                *self.cfg.height_range
            )

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        if self._gui_override and self._gui_sliders:
            ids = slice(None) if env_ids is None else env_ids
            self._cmd[ids, 0] = float(self._gui_sliders["vx"].value)
            self._cmd[ids, 1] = 0.0
            self._cmd[ids, 2] = float(self._gui_sliders["wz"].value)
            self._cmd[ids, 3] = float(self._gui_sliders["height"].value)

        # Track integrated displacement for curriculum compatibility (only on per-step update)
        if env_ids is None:
            heading = self.robot.data.heading_w
            vx = self._cmd[:, 0]
            vel_w = torch.stack([torch.cos(heading) * vx, torch.sin(heading) * vx], dim=-1)
            self.commanded_displacement_w += vel_w * self._env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        extras = super().reset(env_ids)
        self.commanded_displacement_w[env_ids] = 0.0
        self.episode_start_pos_w[env_ids] = self.robot.data.root_link_pos_w[env_ids, :2]
        return extras

    def create_gui(
        self,
        name: str,
        server: viser.ViserServer,
        get_env_idx: Callable[[], int],
        on_change: Callable[[], None] | None = None,
        request_action: Callable[[str, Any], None] | None = None,
    ) -> None:
        del get_env_idx, request_action
        with server.gui.add_folder(f"Infantry Control ({name})"):
            toggle = server.gui.add_checkbox("Manual Override", initial_value=False)
            vx_s = server.gui.add_slider("vx (m/s)", min=-1.8, max=1.8, step=0.05, initial_value=0.0)
            wz_s = server.gui.add_slider("wz (rad/s)", min=-2.0, max=2.0, step=0.05, initial_value=0.0)
            h_s = server.gui.add_slider(
                "height (m) [>=0.225 climb]", min=0.15, max=0.258, step=0.002, initial_value=0.21
            )
            self._gui_sliders = {"vx": vx_s, "wz": wz_s, "height": h_s}

            @toggle.on_update
            def _(_):
                self._gui_override = bool(toggle.value)
                if on_change is not None:
                    on_change()
