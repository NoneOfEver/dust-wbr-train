"""GPU-native contiguous trajectory ring buffer for multi-step World Model & SHAC training."""

from __future__ import annotations

import torch

from .state import ACTION_DIM, PASSIVE_DIM, STATE_DIM


class TrajectoryBuffer:
    """Fixed-capacity per-env ring buffer storing contiguous simulator transitions on GPU.

    Shape per field: [capacity_steps, num_envs, dim].
    Guarantees O(1) push and fast vectorized k-step subsequence sampling without crossing
    either the ring wrap-around boundary or episode termination boundaries.
    """

    def __init__(
        self,
        num_envs: int,
        capacity_steps: int = 512,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        passive_dim: int = PASSIVE_DIM,
        device: torch.device | str = "cuda:0",
    ):
        self.num_envs = num_envs
        self.capacity = capacity_steps
        self.device = torch.device(device)

        self.states = torch.zeros((capacity_steps, num_envs, state_dim), device=self.device)
        self.next_states = torch.zeros((capacity_steps, num_envs, state_dim), device=self.device)
        self.actions = torch.zeros((capacity_steps, num_envs, action_dim), device=self.device)
        self.prev_actions = torch.zeros((capacity_steps, num_envs, action_dim), device=self.device)
        self.passive_q = torch.zeros((capacity_steps, num_envs, passive_dim), device=self.device)
        # terminated: true physical failure (fell over / illegal contact), used to train term_head
        self.terminated = torch.zeros((capacity_steps, num_envs), device=self.device)
        # done: terminated OR timeout (breaks temporal continuity in the ring buffer)
        self.done = torch.zeros((capacity_steps, num_envs), device=self.device)

        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        next_state: torch.Tensor,
        terminated: torch.Tensor,
        done: torch.Tensor,
        passive_q: torch.Tensor,
    ) -> None:
        idx = self.ptr
        self.states[idx].copy_(state)
        self.actions[idx].copy_(action)
        self.prev_actions[idx].copy_(prev_action)
        self.next_states[idx].copy_(next_state)
        self.terminated[idx].copy_(terminated.float())
        self.done[idx].copy_(done.float())
        self.passive_q[idx].copy_(passive_q)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    @property
    def total_transitions(self) -> int:
        return self.size * self.num_envs

    @torch.no_grad()
    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int = 8,
    ) -> dict[str, torch.Tensor]:
        """Sample contiguous k-step subsequences [B, k, ...] respecting wrap-around & resets."""
        assert self.size >= seq_len + 1, f"Buffer size {self.size} < seq_len+1 ({seq_len + 1})"

        # Valid starting offsets in logical chronological order [0 .. size - seq_len]
        max_start = self.size - seq_len
        logical_t = torch.randint(0, max_start, (batch_size,), device=self.device)
        # Convert logical time to physical ring indices
        oldest = self.ptr if self.size == self.capacity else 0
        offsets = torch.arange(seq_len, device=self.device).unsqueeze(0)  # [1, k]
        t_idx = (oldest + logical_t.unsqueeze(1) + offsets) % self.capacity  # [B, k]
        e_idx = torch.randint(0, self.num_envs, (batch_size, 1), device=self.device).expand(
            -1, seq_len
        )

        s0 = self.states[t_idx[:, 0], e_idx[:, 0]]           # [B, S]
        actions = self.actions[t_idx, e_idx]                 # [B, k, A]
        next_states = self.next_states[t_idx, e_idx]         # [B, k, S]
        terminated = self.terminated[t_idx, e_idx]           # [B, k]
        done = self.done[t_idx, e_idx]                       # [B, k]
        passive_q = self.passive_q[t_idx[:, 0], e_idx[:, 0]]  # [B, 20]

        # term_valid: valid up to & including the first done step (so term_head sees terminated=1)
        # dyn_valid : strictly before any done step (since mjlab auto-resets done envs in-place!)
        term_valid = torch.ones((batch_size, seq_len), device=self.device)
        if seq_len > 1:
            cum_done_prev = torch.cumsum(done[:, :-1], dim=1)
            term_valid[:, 1:] = (cum_done_prev == 0).float()
        dyn_valid = term_valid * (1.0 - done)

        return {
            "s0": s0,
            "actions": actions,
            "next_states": next_states,
            "terminated": terminated,
            "dyn_valid": dyn_valid,
            "term_valid": term_valid,
            "passive_q": passive_q,
        }

    @torch.no_grad()
    def sample_start_states(
        self,
        batch_size: int,
        recent_steps: int = 48,
        recent_frac: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (s0, prev_action) pairs for SHAC imagined rollouts (mix of recent + replay)."""
        assert self.size >= 2
        n_recent = int(batch_size * recent_frac)
        n_replay = batch_size - n_recent

        oldest = self.ptr if self.size == self.capacity else 0
        rec_window = min(recent_steps, self.size)
        rec_start = self.size - rec_window

        t_rec = (
            oldest + torch.randint(rec_start, self.size, (n_recent,), device=self.device)
        ) % self.capacity
        t_rep = (
            oldest + torch.randint(0, self.size, (n_replay,), device=self.device)
        ) % self.capacity
        t_idx = torch.cat([t_rec, t_rep], dim=0)
        e_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)

        return self.states[t_idx, e_idx].clone(), self.prev_actions[t_idx, e_idx].clone()
