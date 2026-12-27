"""Neural architectures for SuperMimic-style Differentiable World Model RL.

Includes:
- RunningNormalizer: differentiable streaming/EMA feature normalizer
- DifferentiableWorldModel: 5-layer Pre-LN Residual MLP (SuperMimic style) predicting
  residual next-state delta + termination logit with unit-sphere gravity projection
- ClosedChainFKDecoder: lightweight MLP reconstructing all 20 passive 4-bar linkage
  & gas-spring joint angles from the 4 actuated leg drives (for seamless ghost rendering)
- SuperMimicActor: deterministic tanh-bounded policy trained via analytic BPTT gradients
- TwinCritic: twin value networks with EMA target networks for SHAC bootstrapping
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .state import ACTION_DIM, CMD_DIM, PASSIVE_DIM, STATE_DIM, clamp_wm_state


class RunningNormalizer(nn.Module):
    """Differentiable feature normalizer updated via batch statistics."""

    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.05):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("initialized", torch.tensor(False))
        self.eps = eps
        self.momentum = momentum

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[0] < 2:
            return
        b_mean = flat.mean(dim=0)
        b_var = flat.var(dim=0, unbiased=False).clamp(min=1e-6)
        if not bool(self.initialized.item()):
            self.mean.copy_(b_mean)
            self.var.copy_(b_var)
            self.initialized.fill_(True)
        else:
            m = self.momentum
            self.mean.mul_(1.0 - m).add_(b_mean, alpha=m)
            self.var.mul_(1.0 - m).add_(b_var, alpha=m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps)


class _ResMLPBlock(nn.Module):
    """Pre-LayerNorm Residual MLP block with smooth SiLU activations (clean BPTT gradients)."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        h = self.fc2(h)
        return x + h


class DifferentiableWorldModel(nn.Module):
    """Single compact differentiable world model predicting (s_{t+1}, term_logit)."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 512,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.state_norm = RunningNormalizer(state_dim)
        self.delta_norm = RunningNormalizer(state_dim)

        self.in_proj = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.delta_head = nn.Linear(hidden_dim, state_dim)
        self.term_head = nn.Linear(hidden_dim, 1)

        # Initialize delta head near zero so initial rollouts start smoothly near identity
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.constant_(self.term_head.bias, -4.0)

    def forward(
        self,
        state: torch.Tensor,
        action_norm: torch.Tensor,
        clamp: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict (next_state, term_logit) from (state, normalized_action)."""
        s_n = self.state_norm(state)
        h = self.in_proj(torch.cat([s_n, action_norm], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        delta_n = self.delta_head(h)
        # Unnormalize residual delta
        delta = delta_n * self.delta_norm.std() + self.delta_norm.mean
        next_state = state + delta
        if clamp:
            next_state = clamp_wm_state(next_state)
        else:
            g = next_state[..., 1:4]
            g = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
            next_state = torch.cat([next_state[..., :1], g, next_state[..., 4:]], dim=-1)
        term_logit = self.term_head(h).squeeze(-1)
        return next_state, term_logit

    def rollout_open_loop(
        self,
        s0: torch.Tensor,
        actions: torch.Tensor,
        clamp: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively roll out [B, T, A] actions from s0 [B, S].

        Returns:
            pred_states: [B, T, S] (states s_1 .. s_T)
            term_logits: [B, T]
        """
        T = actions.shape[1]
        s = s0
        states = []
        logits = []
        for t in range(T):
            s, logit = self.forward(s, actions[:, t], clamp=clamp)
            states.append(s)
            logits.append(logit)
        return torch.stack(states, dim=1), torch.stack(logits, dim=1)


class ClosedChainFKDecoder(nn.Module):
    """Maps 4 actuated leg drive angles -> 20 passive 4-bar & gas-spring joint angles."""

    def __init__(self, in_dim: int = 4, out_dim: int = PASSIVE_DIM, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, leg_q: torch.Tensor) -> torch.Tensor:
        return self.net(leg_q)


def _format_cmd(cmd: torch.Tensor) -> torch.Tensor:
    """Scale command [vx, vy, wz, height_cmd] so all channels are O(1)."""
    # height_cmd is around 0.205 +/- 0.05 -> center & scale to ~[-1, 1]
    c = cmd.clone()
    c[..., 3] = (c[..., 3] - 0.205) * 10.0
    return c


class SuperMimicActor(nn.Module):
    """Deterministic tanh-bounded tracking policy trained via BPTT through the world model.

    Applies an optional differentiable 1st-order low-pass EMA filter on the 4 leg channels
    (`leg_ema_alpha < 1.0`) while keeping the 2 wheel torque channels unfiltered for crisp
    50 Hz upright balancing.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        cmd_dim: int = CMD_DIM,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
        leg_ema_alpha: float = 0.28,
    ):
        super().__init__()
        self.state_norm = RunningNormalizer(state_dim)
        self.leg_ema_alpha = float(leg_ema_alpha)
        in_dim = state_dim + action_dim + cmd_dim
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(prev, action_dim)
        # Small initial weights so initial actions start gently near neutral stance
        nn.init.uniform_(self.head.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        cmd: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([self.state_norm(state), prev_action, _format_cmd(cmd)], dim=-1)
        raw = torch.tanh(self.head(self.trunk(x)))
        if self.leg_ema_alpha < 1.0:
            a = self.leg_ema_alpha
            leg_out = (1.0 - a) * prev_action[..., :4] + a * raw[..., :4]
            return torch.cat([leg_out, raw[..., 4:6]], dim=-1)
        return raw


class _ValueMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...] = (256, 256, 128)):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TwinCritic(nn.Module):
    """Twin value networks + EMA target networks for low-variance SHAC value bootstrapping."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        cmd_dim: int = CMD_DIM,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
    ):
        super().__init__()
        self.state_norm = RunningNormalizer(state_dim)
        in_dim = state_dim + action_dim + cmd_dim
        self.v1 = _ValueMLP(in_dim, hidden_dims)
        self.v2 = _ValueMLP(in_dim, hidden_dims)
        self.target_v1 = copy.deepcopy(self.v1)
        self.target_v2 = copy.deepcopy(self.v2)
        for p in self.target_v1.parameters():
            p.requires_grad_(False)
        for p in self.target_v2.parameters():
            p.requires_grad_(False)

    def _encode(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        cmd: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([self.state_norm(state), prev_action, _format_cmd(cmd)], dim=-1)

    def forward(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        cmd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._encode(state, prev_action, cmd)
        return self.v1(x), self.v2(x)

    def target_min(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        cmd: torch.Tensor,
    ) -> torch.Tensor:
        x = self._encode(state, prev_action, cmd)
        return torch.minimum(self.target_v1(x), self.target_v2(x))

    @torch.no_grad()
    def ema_update(self, tau: float = 0.005) -> None:
        for p, tp in zip(self.v1.parameters(), self.target_v1.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, tp in zip(self.v2.parameters(), self.target_v2.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
