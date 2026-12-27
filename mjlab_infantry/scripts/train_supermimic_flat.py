#!/usr/bin/env python3
"""SuperMimic-style Differentiable World Model + SHAC/BPTT Trainer for Dust Infantry Flat.

Trains:
  1. A single compact Differentiable World Model (5-layer Pre-LN Residual MLP) on real
     mjlab (MuJoCo Warp) transitions via k=8 multi-step autoregressive rollout loss.
  2. A Closed-Chain FK Decoder (4 leg drive angles -> 20 passive 4-bar linkage angles)
     so predicted blue ghosts render with exact closed-chain geometry.
  3. A deterministic tracking policy (Actor) + Twin Critic trained via analytic BPTT
     gradients over H-step imagined rollouts inside the frozen differentiable world model
     (SHAC / SuperMimic paradigm).

Task: Flat-ground walking (vx in [-1.5, 1.5]), in-place turning (wz in [-2.5, 2.5]),
and smooth full-range body height control (height in [0.155, 0.255] m).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import mjlab_infantry  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv

from mjlab_infantry.world_model import (
    ACTION_DIM,
    PASSIVE_DIM,
    STATE_DIM,
    ClosedChainFKDecoder,
    DifferentiableWorldModel,
    SuperMimicActor,
    SuperMimicStateExtractor,
    TrajectoryBuffer,
    TwinCritic,
    compute_differentiable_reward,
    denormalize_action_for_env,
    make_supermimic_flat_env_cfg,
    sample_flat_commands,
)

# Per-dimension loss weights for world model (prioritize height, gravity, lin/ang vel, leg_q)
WM_STATE_WEIGHTS = (
    8.0,                     # base_center_z
    6.0, 6.0, 6.0,           # projected_gravity_b
    4.0, 3.0, 3.0,           # lin_vel_b
    3.0, 3.0, 5.0,           # ang_vel_b (wz extra crisp for in-place spin!)
    4.0, 4.0, 4.0, 4.0,      # leg_q
    1.5, 1.5, 1.5, 1.5,      # leg_qd
    1.5, 1.5,                # wheel_qd
    3.0, 2.0, 3.0, 3.0, 2.0, 3.0,  # wheel_pos_b
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SuperMimic Differentiable World Model RL on Flat Infantry.")
    p.add_argument("--num-envs", type=int, default=512, help="Parallel mjlab environments.")
    p.add_argument("--max-iters", type=int, default=350, help="Total training iterations.")
    p.add_argument("--warmup-iters", type=int, default=6, help="Initial data collection + WM warmup iters.")
    p.add_argument("--collect-steps", type=int, default=16, help="Real simulator steps per iter.")
    p.add_argument("--buffer-steps", type=int, default=512, help="Ring buffer length per env.")
    p.add_argument("--wm-seq-len", type=int, default=8, help="Autoregressive rollout length k for WM loss.")
    p.add_argument("--wm-batch-size", type=int, default=1024, help="WM training batch size.")
    p.add_argument("--wm-updates", type=int, default=12, help="WM gradient steps per iter.")
    p.add_argument("--wm-warmup-updates", type=int, default=250, help="WM gradient steps after warmup.")
    p.add_argument("--imag-batch-size", type=int, default=2048, help="Parallel imagined rollouts for BPTT.")
    p.add_argument("--imag-horizon-start", type=int, default=16, help="Initial SHAC imagination horizon H.")
    p.add_argument("--imag-horizon-max", type=int, default=28, help="Target SHAC imagination horizon H.")
    p.add_argument("--actor-updates", type=int, default=4, help="Actor BPTT steps per iter.")
    p.add_argument("--critic-updates", type=int, default=8, help="Critic TD(lambda) steps per iter.")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--wm-lr", type=float, default=5e-4)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--leg-ema-alpha", type=float, default=0.28, help="1st-order EMA filter on leg actions (1.0=off).")
    p.add_argument("--amp", action="store_true", help="Enable BF16 Tensor Core autocast on CUDA.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output-dir",
        type=str,
        default="/root/dust-wbr-train/mjlab_infantry/logs/supermimic_flat/run_latest",
    )
    p.add_argument(
        "--snapshot-iters",
        type=int,
        nargs="+",
        default=[10, 30, 80, 160, 260, 350],
        help="Iterations to save evolution snapshots.",
    )
    return p.parse_args()


def save_checkpoint(
    path: Path,
    *,
    iteration: int,
    wall_time_s: float,
    real_steps: int,
    imagined_steps: int,
    world_model: DifferentiableWorldModel,
    fk_decoder: ClosedChainFKDecoder,
    actor: SuperMimicActor,
    critic: TwinCritic,
    metrics: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iteration": iteration,
            "wall_time_s": wall_time_s,
            "real_steps": real_steps,
            "imagined_steps": imagined_steps,
            "world_model": world_model.state_dict(),
            "fk_decoder": fk_decoder.state_dict(),
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "leg_ema_alpha": actor.leg_ema_alpha,
            "metrics": metrics,
        },
        path,
    )


def update_world_model(
    world_model: DifferentiableWorldModel,
    fk_decoder: ClosedChainFKDecoder,
    wm_opt: torch.optim.Optimizer,
    fk_opt: torch.optim.Optimizer,
    buf: TrajectoryBuffer,
    state_weights: torch.Tensor,
    *,
    num_steps: int,
    batch_size: int,
    seq_len: int,
    use_amp: bool = False,
) -> tuple[float, float, float]:
    """Train Differentiable World Model with k-step autoregressive loss + FK decoder."""
    world_model.train()
    fk_decoder.train()
    wm_loss_acc = 0.0
    term_loss_acc = 0.0
    fk_loss_acc = 0.0

    # Refresh normalizer statistics from continuous (non-reset) transitions
    sample_norm = buf.sample_sequences(min(batch_size * 2, 8192), seq_len=2)
    world_model.state_norm.update(sample_norm["s0"])
    cont_mask = sample_norm["dyn_valid"][:, 0] > 0.5
    if cont_mask.sum() > 16:
        deltas = sample_norm["next_states"][cont_mask, 0] - sample_norm["s0"][cont_mask]
        world_model.delta_norm.update(deltas)
    inv_std = 1.0 / world_model.state_norm.std().clamp(min=1e-3)

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    for _ in range(num_steps):
        batch = buf.sample_sequences(batch_size, seq_len=seq_len)
        s0 = batch["s0"]                      # [B, S]
        actions = batch["actions"]            # [B, k, A]
        targets = batch["next_states"]        # [B, k, S]
        term_gt = batch["terminated"]         # [B, k]
        dyn_valid = batch["dyn_valid"]        # [B, k]
        term_valid = batch["term_valid"]      # [B, k]
        passive_gt = batch["passive_q"]       # [B, 20]

        with amp_ctx:
            pred_states, term_logits = world_model.rollout_open_loop(s0, actions, clamp=False)

            # Normalized weighted SmoothL1 over all continuous (non-reset) steps
            err = (pred_states.float() - targets) * inv_std.view(1, 1, -1)
            step_loss = (F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=0.5) * state_weights.view(1, 1, -1)).mean(dim=-1)
            dyn_loss = (step_loss * dyn_valid).sum() / dyn_valid.sum().clamp(min=1.0)

            # Termination probability BCE loss (valid up to & including the terminal step)
            pos_weight = torch.tensor(6.0, device=s0.device)
            t_loss_elem = F.binary_cross_entropy_with_logits(
                term_logits.float(), term_gt, reduction="none", pos_weight=pos_weight
            )
            t_loss = (t_loss_elem * term_valid).sum() / term_valid.sum().clamp(min=1.0)

            wm_loss = dyn_loss + 0.15 * t_loss
        wm_opt.zero_grad(set_to_none=True)
        wm_loss.backward()
        torch.nn.utils.clip_grad_norm_(world_model.parameters(), 2.0)
        wm_opt.step()

        # Train Closed-Chain FK Decoder (4 leg drive angles -> 20 passive joint angles)
        pred_passive = fk_decoder(s0[:, 10:14])
        fk_loss = F.mse_loss(pred_passive, passive_gt)
        fk_opt.zero_grad(set_to_none=True)
        fk_loss.backward()
        torch.nn.utils.clip_grad_norm_(fk_decoder.parameters(), 2.0)
        fk_opt.step()

        wm_loss_acc += float(dyn_loss.item())
        term_loss_acc += float(t_loss.item())
        fk_loss_acc += float(fk_loss.item())

    return wm_loss_acc / num_steps, term_loss_acc / num_steps, fk_loss_acc / num_steps


def update_actor_critic_shac(
    world_model: DifferentiableWorldModel,
    actor: SuperMimicActor,
    critic: TwinCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    buf: TrajectoryBuffer,
    *,
    horizon: int,
    batch_size: int,
    actor_updates: int,
    critic_updates: int,
    gamma: float,
    lam: float,
    use_amp: bool = False,
) -> tuple[float, float, int]:
    """SuperMimic / SHAC policy & critic updates via BPTT over frozen world-model imagination."""
    world_model.eval()
    for p in world_model.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)

    # Sync normalizer from world model so actor/critic share identical clean feature scaling
    actor.state_norm.mean.copy_(world_model.state_norm.mean)
    actor.state_norm.var.copy_(world_model.state_norm.var)
    actor.state_norm.initialized.copy_(world_model.state_norm.initialized)
    critic.state_norm.mean.copy_(world_model.state_norm.mean)
    critic.state_norm.var.copy_(world_model.state_norm.var)
    critic.state_norm.initialized.copy_(world_model.state_norm.initialized)

    actor_ret_acc = 0.0
    imagined_steps_total = 0

    # Store last imagined trajectory (detached) for TD(lambda) critic updates
    traj_states = None
    traj_prev_acts = None
    traj_cmds = None
    traj_rewards = None
    traj_alives = None

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    actor.train()
    for _ in range(actor_updates):
        s, a_prev = buf.sample_start_states(batch_size, recent_steps=48, recent_frac=0.55)
        cmd = sample_flat_commands(batch_size, device=s.device)

        alive = torch.ones(batch_size, device=s.device)
        ret = torch.zeros(batch_size, device=s.device)
        gamma_pow = 1.0

        s_list = [s.detach()]
        ap_list = [a_prev.detach()]
        r_list = []
        alive_list = [alive.detach()]
        a_prev2 = a_prev

        with amp_ctx:
            for _t in range(horizon):
                a = actor(s, a_prev, cmd)
                s_next, term_logit = world_model(s, a, clamp=True)
                r = compute_differentiable_reward(
                    s_next.float(),
                    a.float(),
                    a_prev.float(),
                    cmd,
                    s_curr=s.float(),
                    prev_prev_action_norm=a_prev2.float() if _t > 0 else None,
                )

                # Soft continuation probability (smoothly steers policy away from falls)
                term_prob = torch.sigmoid(term_logit.float())
                ret = ret + gamma_pow * alive * r
                alive = (alive * (1.0 - term_prob)).clamp(0.0, 1.0)
                gamma_pow *= gamma

                a_prev2 = a_prev
                s = s_next.float()
                a_prev = a.float()

                s_list.append(s.detach())
                ap_list.append(a_prev.detach())
                r_list.append(r.detach())
                alive_list.append(alive.detach())

            v_end = critic.target_min(s, a_prev, cmd).float()
            ret = ret + gamma_pow * alive * v_end

        actor_loss = -ret.mean()
        if torch.isfinite(actor_loss):
            actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            actor_opt.step()

        actor_ret_acc += float(ret.mean().item())
        imagined_steps_total += batch_size * horizon

        traj_states = torch.stack(s_list, dim=0)        # [H+1, B, S]
        traj_prev_acts = torch.stack(ap_list, dim=0)    # [H+1, B, A]
        traj_cmds = cmd.unsqueeze(0).expand(horizon + 1, -1, -1)
        traj_rewards = torch.stack(r_list, dim=0)       # [H, B]
        traj_alives = torch.stack(alive_list, dim=0)    # [H+1, B]

    # Re-enable critic grads and train Twin Critic via TD(lambda) on imagined trajectory
    for p in critic.v1.parameters():
        p.requires_grad_(True)
    for p in critic.v2.parameters():
        p.requires_grad_(True)

    assert traj_states is not None and traj_rewards is not None and traj_alives is not None
    with torch.no_grad():
        flat_s = traj_states.reshape(-1, STATE_DIM)
        flat_ap = traj_prev_acts.reshape(-1, ACTION_DIM)
        flat_c = traj_cmds.reshape(-1, 4)
        v_target_all = critic.target_min(flat_s, flat_ap, flat_c).view(horizon + 1, batch_size)

        # Compute per-step survival ratio cont_t = alive_{t+1} / max(alive_t, 1e-4)
        cont = (traj_alives[1:] / traj_alives[:-1].clamp(min=1e-4)).clamp(0.0, 1.0)
        td_targets = torch.zeros_like(traj_rewards)
        next_val = v_target_all[-1]
        for t in reversed(range(horizon)):
            td_targets[t] = traj_rewards[t] + gamma * cont[t] * next_val
            next_val = (1.0 - lam) * v_target_all[t] + lam * td_targets[t]

        c_states = traj_states[:-1].reshape(-1, STATE_DIM)
        c_prev_a = traj_prev_acts[:-1].reshape(-1, ACTION_DIM)
        c_cmds = traj_cmds[:-1].reshape(-1, 4)
        c_targets = td_targets.reshape(-1)
        c_weights = traj_alives[:-1].reshape(-1).clamp(min=0.05)

    n_total = c_states.shape[0]
    mb_size = min(16384, n_total)
    critic_loss_acc = 0.0
    critic.train()
    for _ in range(critic_updates):
        idx = torch.randint(0, n_total, (mb_size,), device=c_states.device)
        with amp_ctx:
            v1, v2 = critic(c_states[idx], c_prev_a[idx], c_cmds[idx])
        w = c_weights[idx]
        t = c_targets[idx]
        loss_v1 = (F.smooth_l1_loss(v1.float(), t, reduction="none", beta=1.0) * w).mean()
        loss_v2 = (F.smooth_l1_loss(v2.float(), t, reduction="none", beta=1.0) * w).mean()
        c_loss = loss_v1 + loss_v2
        critic_opt.zero_grad(set_to_none=True)
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(critic.v1.parameters()) + list(critic.v2.parameters()), 2.0)
        critic_opt.step()
        critic.ema_update(tau=0.01)
        critic_loss_acc += float(c_loss.item())

    # Restore world model grads for next iteration
    for p in world_model.parameters():
        p.requires_grad_(True)

    return actor_ret_acc / actor_updates, critic_loss_acc / critic_updates, imagined_steps_total


@torch.no_grad()
def evaluate_policy_and_wm(
    env: ManagerBasedRlEnv,
    extractor: SuperMimicStateExtractor,
    world_model: DifferentiableWorldModel,
    actor: SuperMimicActor,
    eval_steps: int = 80,
) -> dict[str, float]:
    """Quick real-sim eval of tracking accuracy & 25-step (0.5s) open-loop WM accuracy."""
    world_model.eval()
    actor.eval()
    env.reset()
    n = env.num_envs
    dev = env.device
    cmd = sample_flat_commands(n, device=dev)
    # Force structured test slices on first 4 quartiles
    q = max(n // 4, 1)
    cmd[:q] = torch.tensor([1.2, 0.0, 0.0, 0.21], device=dev)         # Forward drive
    cmd[q:2*q] = torch.tensor([0.0, 0.0, 2.0, 0.21], device=dev)      # Pure in-place spin
    cmd[2*q:3*q] = torch.tensor([0.0, 0.0, 0.0, 0.165], device=dev)   # Low crouch stand
    cmd[3*q:] = torch.tensor([1.0, 0.0, -1.2, 0.250], device=dev)     # High walk + turn

    s = extractor.extract_state()
    a_prev = torch.zeros((n, ACTION_DIM), device=dev)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)

    vx_errs, wz_errs, h_errs, pitch_degs = [], [], [], []
    # Record a 25-step real rollout window (steps 30..55) to test open-loop WM accuracy
    wm_s0 = None
    wm_actions = []
    wm_gt_states = []
    wm_valid = torch.ones(n, dtype=torch.bool, device=dev)

    for step in range(eval_steps):
        a = actor(s, a_prev, cmd)
        if step == 30:
            wm_s0 = s.clone()
            wm_valid = ~fell
        if 30 <= step < 55:
            wm_actions.append(a.clone())

        _, _, terminated, truncated, _ = env.step(denormalize_action_for_env(a))
        s_next = extractor.extract_state()
        fell |= terminated.bool()
        done = terminated.bool() | truncated.bool()

        if 30 <= step < 55:
            wm_valid &= ~done
            wm_gt_states.append(s_next.clone())

        if step >= 30:
            alive = ~fell
            if alive.any():
                vx_errs.append((s_next[alive, 4] - cmd[alive, 0]).abs().mean().item())
                wz_errs.append((s_next[alive, 9] - cmd[alive, 2]).abs().mean().item())
                h_errs.append((s_next[alive, 0] - cmd[alive, 3]).abs().mean().item())
                g = s_next[alive, 1:4]
                p = torch.rad2deg(torch.asin(g[:, 0].clamp(-1.0, 1.0))).abs().mean().item()
                pitch_degs.append(p)

        a_prev = torch.where(done.unsqueeze(-1), torch.zeros_like(a), a)
        s = s_next

    # Compute 25-step (0.5s) open-loop WM rollout error
    wm_h_err_cm = 0.0
    wm_vx_err = 0.0
    wm_wz_err = 0.0
    if wm_s0 is not None and wm_valid.any():
        acts_t = torch.stack(wm_actions, dim=1)[wm_valid]     # [M, 25, 6]
        gt_t = torch.stack(wm_gt_states, dim=1)[wm_valid]     # [M, 25, 26]
        pred_t, _ = world_model.rollout_open_loop(wm_s0[wm_valid], acts_t, clamp=True)
        wm_h_err_cm = float((pred_t[:, :, 0] - gt_t[:, :, 0]).abs().mean().item() * 100.0)
        wm_vx_err = float((pred_t[:, :, 4] - gt_t[:, :, 4]).abs().mean().item())
        wm_wz_err = float((pred_t[:, :, 9] - gt_t[:, :, 9]).abs().mean().item())

    return {
        "survive_rate": float((~fell).float().mean().item()),
        "vx_mae": float(sum(vx_errs) / max(len(vx_errs), 1)),
        "wz_mae": float(sum(wz_errs) / max(len(wz_errs), 1)),
        "h_mae_cm": float(sum(h_errs) / max(len(h_errs), 1) * 100.0),
        "pitch_mae_deg": float(sum(pitch_degs) / max(len(pitch_degs), 1)),
        "wm25_h_mae_cm": wm_h_err_cm,
        "wm25_vx_mae": wm_vx_err,
        "wm25_wz_mae": wm_wz_err,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_set = set(args.snapshot_iters)

    print(f"[SuperMimic-Flat] Initializing mjlab env (num_envs={args.num_envs}, device={device})...")
    env_cfg = make_supermimic_flat_env_cfg(num_envs=args.num_envs, play=False)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    extractor = SuperMimicStateExtractor(env)

    world_model = DifferentiableWorldModel(STATE_DIM, ACTION_DIM, hidden_dim=512, num_blocks=4).to(device)
    fk_decoder = ClosedChainFKDecoder(4, PASSIVE_DIM, hidden_dim=128).to(device)
    actor = SuperMimicActor(
        STATE_DIM, ACTION_DIM, 4, hidden_dims=(256, 256, 128), leg_ema_alpha=args.leg_ema_alpha
    ).to(device)
    critic = TwinCritic(STATE_DIM, ACTION_DIM, 4, hidden_dims=(256, 256, 128)).to(device)

    wm_opt = torch.optim.AdamW(world_model.parameters(), lr=args.wm_lr, weight_decay=1e-5)
    fk_opt = torch.optim.AdamW(fk_decoder.parameters(), lr=1e-3, weight_decay=1e-5)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.actor_lr, weight_decay=1e-5)
    critic_opt = torch.optim.AdamW(
        list(critic.v1.parameters()) + list(critic.v2.parameters()),
        lr=args.critic_lr,
        weight_decay=1e-5,
    )

    state_weights = torch.tensor(WM_STATE_WEIGHTS, device=device, dtype=torch.float32)
    buf = TrajectoryBuffer(
        num_envs=args.num_envs,
        capacity_steps=args.buffer_steps,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        passive_dim=PASSIVE_DIM,
        device=device,
    )

    # Initial reset
    env.reset()
    s_curr = extractor.extract_state()
    a_prev = torch.zeros((args.num_envs, ACTION_DIM), device=device)
    env_cmds = sample_flat_commands(args.num_envs, device=device)
    cmd_age = torch.zeros(args.num_envs, dtype=torch.long, device=device)

    real_steps_total = 0
    imagined_steps_total = 0
    t_start = time.perf_counter()
    history: list[dict] = []

    print(
        f"[SuperMimic-Flat] Starting training: max_iters={args.max_iters}, "
        f"warmup={args.warmup_iters}, H={args.imag_horizon_start}->{args.imag_horizon_max}, "
        f"wm_seq_len={args.wm_seq_len}"
    )

    for it in range(1, args.max_iters + 1):
        t_it = time.perf_counter()

        # Exploration noise schedule (keeps diverse data flowing into the world model)
        frac = min(max((it - args.warmup_iters) / max(args.max_iters - args.warmup_iters, 1), 0.0), 1.0)
        base_noise = 0.35 if it <= args.warmup_iters else (0.22 * (1.0 - frac) + 0.05 * frac)

        # --- 1. Collect Real Physics Transitions from mjlab (MuJoCo Warp) ---
        actor.eval()
        with torch.no_grad():
            for _ in range(args.collect_steps):
                # Periodically resample commands mid-episode (every ~3-5s = 150-250 steps)
                cmd_age += 1
                resamp = cmd_age >= 180
                if resamp.any():
                    r_ids = torch.nonzero(resamp, as_tuple=False).squeeze(-1)
                    env_cmds[r_ids] = sample_flat_commands(len(r_ids), device=device)
                    cmd_age[r_ids] = 0

                if it <= args.warmup_iters:
                    # Smooth correlated random excitation across full leg height & wheel torques
                    a_raw = 0.85 * a_prev + 0.35 * torch.randn_like(a_prev)
                    a_norm = a_raw.clamp(-1.0, 1.0)
                else:
                    a_det = actor(s_curr, a_prev, env_cmds)
                    # 15% envs use higher noise so WM stays sharp on tilt recovery;
                    # scale leg exploration noise by leg_ema_alpha so leg trajectories stay smooth
                    noise_scale = torch.full((args.num_envs, 1), base_noise, device=device)
                    high_n = int(args.num_envs * 0.15)
                    noise_scale[:high_n] = max(base_noise * 2.0, 0.25)
                    noise = noise_scale * torch.randn_like(a_det)
                    noise[:, :4] *= max(actor.leg_ema_alpha, 0.25)
                    a_norm = (a_det + noise).clamp(-1.0, 1.0)

                passive_curr = extractor.extract_passive_qpos()
                _, _, terminated, truncated, _ = env.step(denormalize_action_for_env(a_norm))
                s_next = extractor.extract_state()
                done = terminated.bool() | truncated.bool()

                # Note: on reset, mjlab's env.step returns post-reset obs, so s_next for done envs
                # is the reset state; mark done=1 so TrajectoryBuffer masks transitions past done!
                buf.add(
                    state=s_curr,
                    action=a_norm,
                    prev_action=a_prev,
                    next_state=s_next,
                    terminated=terminated.bool(),
                    done=done,
                    passive_q=passive_curr,
                )

                # Reset per-env action memory & resample commands on done
                if done.any():
                    d_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
                    a_prev[d_ids] = 0.0
                    env_cmds[d_ids] = sample_flat_commands(len(d_ids), device=device)
                    cmd_age[d_ids] = 0
                a_prev = torch.where(done.unsqueeze(-1), torch.zeros_like(a_norm), a_norm)
                s_curr = s_next
                real_steps_total += args.num_envs

        # --- 2. Update Differentiable World Model & Closed-Chain FK Decoder ---
        wm_steps = args.wm_warmup_updates if it == args.warmup_iters else (
            0 if it < args.warmup_iters else args.wm_updates
        )
        wm_loss, term_loss, fk_loss = 0.0, 0.0, 0.0
        if wm_steps > 0 and buf.size >= args.wm_seq_len + 1:
            wm_loss, term_loss, fk_loss = update_world_model(
                world_model,
                fk_decoder,
                wm_opt,
                fk_opt,
                buf,
                state_weights,
                num_steps=wm_steps,
                batch_size=args.wm_batch_size,
                seq_len=args.wm_seq_len,
                use_amp=args.amp,
            )

        # --- 3. SHAC / BPTT Policy & Critic Updates inside Frozen World Model ---
        actor_ret, critic_loss = 0.0, 0.0
        cur_horizon = args.imag_horizon_start
        if it > args.warmup_iters:
            ramp = min((it - args.warmup_iters) / 50.0, 1.0)
            cur_horizon = int(round(args.imag_horizon_start + ramp * (args.imag_horizon_max - args.imag_horizon_start)))
            actor_ret, critic_loss, imag_steps = update_actor_critic_shac(
                world_model,
                actor,
                critic,
                actor_opt,
                critic_opt,
                buf,
                horizon=cur_horizon,
                batch_size=args.imag_batch_size,
                actor_updates=args.actor_updates,
                critic_updates=args.critic_updates,
                gamma=args.gamma,
                lam=args.lam,
                use_amp=args.amp,
            )
            imagined_steps_total += imag_steps

        iter_dt = time.perf_counter() - t_it
        wall_s = time.perf_counter() - t_start

        # --- 4. Periodic Real-Sim Evaluation & Evolution Snapshots ---
        eval_metrics: dict[str, float] = {}
        need_eval = (it in snap_set) or (it % 25 == 0) or (it == args.max_iters)
        if need_eval and it >= args.warmup_iters:
            eval_metrics = evaluate_policy_and_wm(env, extractor, world_model, actor, eval_steps=80)
            # Re-sync s_curr cleanly after eval reset
            env.reset()
            s_curr = extractor.extract_state()
            a_prev.zero_()
            env_cmds = sample_flat_commands(args.num_envs, device=device)
            cmd_age.zero_()

        if it % 10 == 0 or need_eval or it == args.warmup_iters:
            imag_sps = (imagined_steps_total / max(wall_s, 1e-3)) / 1e3
            msg = (
                f"[Iter {it:3d}/{args.max_iters}] t={wall_s:5.1f}s ({iter_dt:.2f}s/it) | "
                f"H={cur_horizon:2d} | wm={wm_loss:.4f} term={term_loss:.3f} fk={fk_loss:.2e} | "
                f"ret={actor_ret:+6.2f} vloss={critic_loss:.4f} | "
                f"real={real_steps_total/1e6:.2f}M imag={imagined_steps_total/1e6:.1f}M ({imag_sps:.0f}k/s)"
            )
            if eval_metrics:
                msg += (
                    f"\n   -> EVAL: survive={eval_metrics['survive_rate']*100:5.1f}% | "
                    f"vx_err={eval_metrics['vx_mae']:.3f}m/s wz_err={eval_metrics['wz_mae']:.3f}rad/s "
                    f"h_err={eval_metrics['h_mae_cm']:.2f}cm pitch={eval_metrics['pitch_mae_deg']:.1f}deg | "
                    f"WM-25step: h={eval_metrics['wm25_h_mae_cm']:.2f}cm vx={eval_metrics['wm25_vx_mae']:.3f} wz={eval_metrics['wm25_wz_mae']:.3f}"
                )
            print(msg, flush=True)

        rec = {
            "iter": it,
            "wall_time_s": round(wall_s, 2),
            "real_steps": real_steps_total,
            "imagined_steps": imagined_steps_total,
            "wm_loss": wm_loss,
            "fk_loss": fk_loss,
            "actor_ret": actor_ret,
            "critic_loss": critic_loss,
            **eval_metrics,
        }
        history.append(rec)

        if it in snap_set or it == args.max_iters:
            ckpt_path = out_dir / f"model_iter_{it:04d}.pt"
            save_checkpoint(
                ckpt_path,
                iteration=it,
                wall_time_s=wall_s,
                real_steps=real_steps_total,
                imagined_steps=imagined_steps_total,
                world_model=world_model,
                fk_decoder=fk_decoder,
                actor=actor,
                critic=critic,
                metrics=rec,
            )
            print(f"   [Saved snapshot] {ckpt_path}", flush=True)

    # Save final symlink/copy and training log
    save_checkpoint(
        out_dir / "model_final.pt",
        iteration=args.max_iters,
        wall_time_s=time.perf_counter() - t_start,
        real_steps=real_steps_total,
        imagined_steps=imagined_steps_total,
        world_model=world_model,
        fk_decoder=fk_decoder,
        actor=actor,
        critic=critic,
        metrics=history[-1] if history else {},
    )
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    env.close()
    print(f"[SuperMimic-Flat] Training complete! Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
