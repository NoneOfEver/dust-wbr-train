#!/usr/bin/env python3
"""Multi-mode SuperMimic Translucent Blue-Ghost Promo Video Renderer for Dust Infantry.

Supports all 3 visualization modes + full combined showcase reel:
  - future_trail : Real robot + 4 fading translucent blue ghosts predicting +0.12s..+0.48s
                   ahead via closed-loop differentiable world-model imagination.
  - wm_overlay   : Real MuJoCo physics robot + 1:1 translucent blue ghost running purely
                   inside the neural world model (Physics OFF) with live error readout.
  - evolution    : 2x2 synchronized grid comparing 4 training-time snapshots (e.g. 15s ->
                   45s -> 2min -> final) with solid robot + blue world-model ghost.
  - all          : Renders all 3 modes individually + stitches a complete showcase MP4
                   with sleek chapter title cards.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw" if os.environ.get("DISPLAY") else "egl")

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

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
    denormalize_action_for_env,
    integrate_world_pose_step,
    make_supermimic_flat_env_cfg,
)
from mjlab_infantry.world_model.renderer import (
    SuperMimicGhostRenderer,
    _load_font,
    _load_regular_font,
    draw_promo_hud,
    make_title_card,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render SuperMimic Blue-Ghost promo videos.")
    p.add_argument(
        "--mode",
        choices=("future_trail", "wm_overlay", "evolution", "all"),
        default="all",
    )
    p.add_argument(
        "--run-dir",
        type=str,
        default="/root/dust-wbr-train/mjlab_infantry/logs/supermimic_flat/run_latest",
        help="Training run directory containing model_final.pt and model_iter_*.pt snapshots.",
    )
    p.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path (overrides run-dir/model_final.pt).")
    p.add_argument(
        "--evolution-ckpts",
        type=str,
        nargs="+",
        default=None,
        help="4 checkpoints for 2x2 evolution mode (auto-selected from run-dir if omitted).",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="/root/dust-wbr-train/mjlab_infantry/logs/supermimic_flat/videos",
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=25, help="Output video FPS (25 = every 2nd 50Hz step, 50 = every step).")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--resync-steps", type=int, default=75, help="Resync interval (steps @ 50Hz) for wm_overlay mode.")
    return p.parse_args()


def load_bundle(ckpt_path: Path, device: torch.device) -> dict:
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm = DifferentiableWorldModel(STATE_DIM, ACTION_DIM, hidden_dim=512, num_blocks=4).to(device)
    fk = ClosedChainFKDecoder(4, PASSIVE_DIM, hidden_dim=128).to(device)
    leg_ema = float(raw.get("leg_ema_alpha", 1.0))
    actor = SuperMimicActor(
        STATE_DIM, ACTION_DIM, 4, hidden_dims=(256, 256, 128), leg_ema_alpha=leg_ema
    ).to(device)
    wm.load_state_dict(raw["world_model"])
    fk.load_state_dict(raw["fk_decoder"])
    actor.load_state_dict(raw["actor"])
    wm.eval()
    fk.eval()
    actor.eval()
    return {
        "wm": wm,
        "fk": fk,
        "actor": actor,
        "iteration": int(raw.get("iteration", 0)),
        "wall_time_s": float(raw.get("wall_time_s", 0.0)),
        "real_steps": int(raw.get("real_steps", 0)),
        "imagined_steps": int(raw.get("imagined_steps", 0)),
        "metrics": raw.get("metrics", {}),
    }


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def choreography_command(step: int, short: bool = False) -> tuple[float, float, float, str]:
    """Return (vx, wz, height_cmd, phase_label) at 50 Hz step."""
    t = step * 0.02
    if short:
        # 6.0s compact choreography for 2x2 evolution grid
        if t < 1.8:
            vx = 1.25 * _smoothstep(t / 0.4)
            h = 0.210 + 0.035 * math.sin(math.pi * max(0.0, t - 0.5) / 1.3)
            return vx, 0.0, float(np.clip(h, 0.165, 0.248)), "Flat Sprint + Height Control"
        if t < 2.4:
            vx = 1.25 * (1.0 - _smoothstep((t - 1.8) / 0.4))
            return vx, 0.0, 0.175, "Crisp Braking + Crouch"
        if t < 4.4:
            wz = 2.2 * _smoothstep((t - 2.4) / 0.35)
            h = 0.175 + 0.070 * _smoothstep((t - 2.6) / 1.5)
            return 0.0, wz, h, "In-Place 360° Spin + Rise"
        vx = 1.1 * _smoothstep((t - 4.4) / 0.4)
        wz = -1.2 * _smoothstep((t - 4.4) / 0.4)
        h = 0.245 - 0.055 * _smoothstep((t - 4.6) / 1.2)
        return vx, wz, h, "Dynamic Curve + Lower"

    # Full 9.0s showcase choreography (450 steps @ 50Hz)
    if t < 1.6:
        vx = 1.35 * _smoothstep(t / 0.45)
        return vx, 0.0, 0.210, "Phase 1 · Flat-Ground Acceleration"
    if t < 3.4:
        # Smooth rise to high stance -> crouch to low stance while cruising
        u = (t - 1.6) / 1.8
        h = 0.210 + 0.042 * math.sin(2.0 * math.pi * u)
        return 1.25, 0.0, float(np.clip(h, 0.162, 0.252)), "Phase 2 · Dynamic Height Modulation"
    if t < 4.1:
        vx = 1.25 * (1.0 - _smoothstep((t - 3.4) / 0.45))
        return vx, 0.0, 0.170, "Phase 3 · Zero-Drift Braking & Low Stance"
    if t < 6.0:
        wz = 2.35 * _smoothstep((t - 4.1) / 0.35)
        h = 0.170 + 0.078 * _smoothstep((t - 4.3) / 1.4)
        return 0.0, wz, h, "Phase 4 · In-Place 360° Spin (CCW) + Extend"
    if t < 7.5:
        u = (t - 6.0) / 0.35
        wz = 2.35 * (1.0 - _smoothstep(u)) - 2.35 * _smoothstep(u)
        h = 0.248 - 0.072 * _smoothstep((t - 6.2) / 1.1)
        return 0.0, wz, h, "Phase 5 · High-Speed Reverse Spin (CW) + Crouch"
    vx = 1.20 * _smoothstep((t - 7.5) / 0.4)
    wz = 1.15 * _smoothstep((t - 7.5) / 0.4)
    h = 0.176 + 0.064 * _smoothstep((t - 7.6) / 1.2)
    return vx, wz, h, "Phase 6 · Combined Walk + Turn + Rise"


def _make_play_env(device: torch.device) -> tuple[ManagerBasedRlEnv, SuperMimicStateExtractor]:
    cfg = make_supermimic_flat_env_cfg(num_envs=1, play=True)
    env = ManagerBasedRlEnv(cfg=cfg, device=str(device))
    extractor = SuperMimicStateExtractor(env)
    return env, extractor


def _reset_clean_origin(env: ManagerBasedRlEnv) -> None:
    env.reset()
    robot = env.scene["robot"]
    rs = robot.data.default_root_state.clone()
    rs[:, :3] = torch.tensor([[0.0, 0.0, 0.255]], device=env.device)
    rs[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device)
    rs[:, 7:] = 0.0
    robot.write_root_state_to_sim(rs)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    env.sim.forward()


@torch.no_grad()
def render_mode_future_trail(
    bundle: dict,
    device: torch.device,
    *,
    width: int,
    height: int,
    fps: int,
    total_steps: int = 450,
    short: bool = False,
) -> list[np.ndarray]:
    """Mode 1: Real robot + 4 translucent neon-blue world-model ghosts predicting future trajectory."""
    env, extractor = _make_play_env(device)
    _reset_clean_origin(env)
    wm: DifferentiableWorldModel = bundle["wm"]
    fk: ClosedChainFKDecoder = bundle["fk"]
    actor: SuperMimicActor = bundle["actor"]

    ghost_offsets = [8, 16, 24]  # +0.16s, +0.32s, +0.48s (clean visual separation)
    ghost_alphas = [0.30, 0.20, 0.11]
    ghost_rgbs = [
        (0.05, 0.58, 1.0),
        (0.08, 0.50, 1.0),
        (0.14, 0.42, 1.0),
    ]

    renderer = SuperMimicGhostRenderer(num_ghosts=len(ghost_offsets), width=width, height=height)
    stride = max(1, int(round(50 / fps)))

    s = extractor.extract_state()
    a_prev = torch.zeros((1, ACTION_DIM), device=device)
    frames: list[np.ndarray] = []

    for step in range(total_steps):
        vx_c, wz_c, h_c, phase = choreography_command(step, short=short)
        cmd = torch.tensor([[vx_c, 0.0, wz_c, h_c]], device=device, dtype=torch.float32)

        a = actor(s, a_prev, cmd)
        _, _, terminated, truncated, _ = env.step(denormalize_action_for_env(a))
        s = extractor.extract_state()
        a_prev = a
        if bool(terminated[0]) or bool(truncated[0]):
            _reset_clean_origin(env)
            s = extractor.extract_state()
            a_prev.zero_()

        if step % stride != 0:
            continue

        # Set real solid robot exact MuJoCo pose
        root_pos_t, root_quat_t, wheel_q_t = extractor.extract_world_pose()
        passive_q_t = extractor.extract_passive_qpos()
        r_pos = root_pos_t[0].cpu().numpy()
        r_quat = root_quat_t[0].cpu().numpy()
        r_leg = s[0, 10:14].cpu().numpy()
        r_wheel = wheel_q_t[0].cpu().numpy()
        r_pass = passive_q_t[0].cpu().numpy()
        renderer.set_real_pose(r_pos, r_quat, r_leg, r_wheel, r_pass)

        # Roll out differentiable world model + policy forward for H=24 steps (zero physics calls!)
        g_s = s.clone()
        g_ap = a_prev.clone()
        g_pos = r_pos.copy()
        g_quat = r_quat.copy()
        g_wheel = r_wheel.copy()
        max_h = max(ghost_offsets)
        snap_idx = 0
        for h_step in range(1, max_h + 1):
            vx_f, wz_f, h_f, _ = choreography_command(min(step + h_step, total_steps - 1), short=short)
            cmd_f = torch.tensor([[vx_f, 0.0, wz_f, h_f]], device=device, dtype=torch.float32)
            a_f = actor(g_s, g_ap, cmd_f)
            g_s_next, _ = wm(g_s, a_f, clamp=True)

            g_pos, g_quat, g_wheel = integrate_world_pose_step(
                g_pos,
                g_quat,
                g_wheel,
                g_s[0].cpu().numpy(),
                g_s_next[0].cpu().numpy(),
                dt=0.02,
            )
            g_s = g_s_next
            g_ap = a_f

            if snap_idx < len(ghost_offsets) and h_step == ghost_offsets[snap_idx]:
                g_leg = g_s[0, 10:14]
                g_pass = fk(g_leg.unsqueeze(0))[0].cpu().numpy()
                renderer.set_ghost_pose(
                    snap_idx,
                    g_pos,
                    g_quat,
                    g_leg.cpu().numpy(),
                    g_wheel,
                    g_pass,
                    alpha=ghost_alphas[snap_idx],
                    rgb=ghost_rgbs[snap_idx],
                )
                snap_idx += 1

        # Smooth side-3/4 camera keeping solid robot cleanly visible beside future ghosts
        az = -52.0 + 16.0 * math.sin(step * 0.008)
        renderer.update_camera(r_pos, distance=2.20, elevation=-17.0, azimuth=az, smooth=0.12)
        rgb = renderer.render_frame()

        vx_real = float(s[0, 4].item())
        wz_real = float(s[0, 9].item())
        h_real = float(s[0, 0].item())
        imag_rate_k = (bundle["imagined_steps"] / max(bundle["wall_time_s"], 1.0)) / 1e3
        hud = draw_promo_hud(
            rgb,
            title="SuperMimic Differentiable World Model · Future Imagination Trail",
            subtitle=f"{phase}  |  Blue Ghosts = World-Model Rollout (+0.16s -> +0.48s, Physics OFF)",
            badge_right=f"RTX 4090 · {imag_rate_k:.0f}k/s · {bundle['imagined_steps']/1e6:.0f}M Imagined",
            footer_left=(
                f"t={step*0.02:4.2f}s  |  vx: {vx_real:+.2f} (cmd {vx_c:+.2f}) m/s  |  "
                f"wz: {wz_real:+.2f} (cmd {wz_c:+.2f}) rad/s  |  height: {h_real*100:4.1f} (cmd {h_c*100:4.1f}) cm"
            ),
            legend=True,
        )
        frames.append(hud)

    renderer.close()
    env.close()
    return frames


@torch.no_grad()
def render_mode_wm_overlay(
    bundle: dict,
    device: torch.device,
    *,
    width: int,
    height: int,
    fps: int,
    resync_steps: int = 75,
    total_steps: int = 450,
) -> list[np.ndarray]:
    """Mode 2: Solid real-physics robot vs 1:1 pure neural world-model rollout (Physics OFF)."""
    env, extractor = _make_play_env(device)
    _reset_clean_origin(env)
    wm: DifferentiableWorldModel = bundle["wm"]
    fk: ClosedChainFKDecoder = bundle["fk"]
    actor: SuperMimicActor = bundle["actor"]

    renderer = SuperMimicGhostRenderer(num_ghosts=1, width=width, height=height)
    stride = max(1, int(round(50 / fps)))

    s_real = extractor.extract_state()
    a_prev_real = torch.zeros((1, ACTION_DIM), device=device)

    # Pure neural world-model ghost state (no physics engine!)
    s_wm = s_real.clone()
    a_prev_wm = a_prev_real.clone()
    r_pos0, r_quat0, r_wheel0 = extractor.extract_world_pose()
    wm_pos = r_pos0[0].cpu().numpy()
    wm_quat = r_quat0[0].cpu().numpy()
    wm_wheel = r_wheel0[0].cpu().numpy()
    steps_since_sync = 0

    frames: list[np.ndarray] = []

    for step in range(total_steps):
        vx_c, wz_c, h_c, phase = choreography_command(step, short=False)
        cmd = torch.tensor([[vx_c, 0.0, wz_c, h_c]], device=device, dtype=torch.float32)

        # Periodic resync to start a fresh long-horizon pure-WM window
        if steps_since_sync >= resync_steps:
            s_wm = s_real.clone()
            a_prev_wm = a_prev_real.clone()
            rp, rq, rw = extractor.extract_world_pose()
            wm_pos = rp[0].cpu().numpy()
            wm_quat = rq[0].cpu().numpy()
            wm_wheel = rw[0].cpu().numpy()
            steps_since_sync = 0

        # Step 1: Real MuJoCo physics step
        a_real = actor(s_real, a_prev_real, cmd)
        _, _, terminated, truncated, _ = env.step(denormalize_action_for_env(a_real))
        s_real = extractor.extract_state()
        a_prev_real = a_real
        if bool(terminated[0]) or bool(truncated[0]):
            _reset_clean_origin(env)
            s_real = extractor.extract_state()
            a_prev_real.zero_()
            steps_since_sync = resync_steps
            continue

        # Step 2: Closed-loop Neural World Model step (Physics Engine completely OFF!)
        a_wm = actor(s_wm, a_prev_wm, cmd)
        s_wm_next, _ = wm(s_wm, a_wm, clamp=True)
        wm_pos, wm_quat, wm_wheel = integrate_world_pose_step(
            wm_pos,
            wm_quat,
            wm_wheel,
            s_wm[0].cpu().numpy(),
            s_wm_next[0].cpu().numpy(),
            dt=0.02,
        )
        s_wm = s_wm_next
        a_prev_wm = a_wm
        steps_since_sync += 1

        if step % stride != 0:
            continue

        rp, rq, rw = extractor.extract_world_pose()
        r_pos = rp[0].cpu().numpy()
        r_quat = rq[0].cpu().numpy()
        r_leg = s_real[0, 10:14].cpu().numpy()
        r_wheel = rw[0].cpu().numpy()
        r_pass = extractor.extract_passive_qpos()[0].cpu().numpy()
        renderer.set_real_pose(r_pos, r_quat, r_leg, r_wheel, r_pass)

        wm_leg = s_wm[0, 10:14]
        wm_pass = fk(wm_leg.unsqueeze(0))[0].cpu().numpy()
        renderer.set_ghost_pose(
            0,
            wm_pos,
            wm_quat,
            wm_leg.cpu().numpy(),
            wm_wheel,
            wm_pass,
            alpha=0.32,
            rgb=(0.05, 0.58, 1.0),
        )

        # Compute live 1:1 physical agreement metrics
        pos_err_cm = float(np.linalg.norm(wm_pos[:2] - r_pos[:2]) * 100.0)
        h_err_cm = float(abs(s_wm[0, 0].item() - s_real[0, 0].item()) * 100.0)
        p_real = math.degrees(math.asin(float(np.clip(s_real[0, 1].item(), -1.0, 1.0))))
        p_wm = math.degrees(math.asin(float(np.clip(s_wm[0, 1].item(), -1.0, 1.0))))
        pitch_err = abs(p_wm - p_real)

        az = -52.0 + 14.0 * math.cos(step * 0.008)
        renderer.update_camera(0.5 * (r_pos + wm_pos), distance=2.05, elevation=-17.0, azimuth=az, smooth=0.12)
        rgb = renderer.render_frame()

        hud = draw_promo_hud(
            rgb,
            title="Real Physics vs. Pure Differentiable World Model (1:1 Overlay)",
            subtitle=(
                f"{phase}  |  Blue Ghost runs 100% on Neural World Model "
                f"(Window: {steps_since_sync*0.02:4.2f}s / {resync_steps*0.02:.2f}s)"
            ),
            badge_right="PHYSICS OFF FOR BLUE GHOST",
            footer_left=(
                f"Live Agreement -> XY Err: {pos_err_cm:4.1f} cm  |  Height Err: {h_err_cm:4.2f} cm  |  "
                f"Pitch Err: {pitch_err:3.1f}°"
            ),
            legend=True,
        )
        frames.append(hud)

    renderer.close()
    env.close()
    return frames


@torch.no_grad()
def _render_evolution_panel(
    ckpt_path: Path,
    device: torch.device,
    *,
    panel_w: int,
    panel_h: int,
    fps: int,
    total_steps: int = 300,
) -> list[np.ndarray]:
    """Render one quadrant panel for the 2x2 training evolution comparison."""
    bundle = load_bundle(ckpt_path, device)
    env, extractor = _make_play_env(device)
    _reset_clean_origin(env)
    wm: DifferentiableWorldModel = bundle["wm"]
    fk: ClosedChainFKDecoder = bundle["fk"]
    actor: SuperMimicActor = bundle["actor"]

    ghost_offsets = [8, 16, 24]
    ghost_alphas = [0.30, 0.19, 0.10]
    renderer = SuperMimicGhostRenderer(num_ghosts=len(ghost_offsets), width=panel_w, height=panel_h)
    stride = max(1, int(round(50 / fps)))

    s = extractor.extract_state()
    a_prev = torch.zeros((1, ACTION_DIM), device=device)
    fell_count = 0
    frames: list[np.ndarray] = []

    wall_s = bundle["wall_time_s"]
    it = bundle["iteration"]
    imag_m = bundle["imagined_steps"] / 1e6
    time_label = f"{wall_s:.0f}s" if wall_s < 60 else f"{wall_s/60.0:.1f} min"

    f_lbl = _load_font(max(14, int(panel_h * 0.048)))
    f_stat = _load_regular_font(max(11, int(panel_h * 0.036)))

    for step in range(total_steps):
        vx_c, wz_c, h_c, _ = choreography_command(step, short=True)
        cmd = torch.tensor([[vx_c, 0.0, wz_c, h_c]], device=device, dtype=torch.float32)

        a = actor(s, a_prev, cmd)
        _, _, terminated, truncated, _ = env.step(denormalize_action_for_env(a))
        s = extractor.extract_state()
        a_prev = a
        if bool(terminated[0]):
            fell_count += 1
            _reset_clean_origin(env)
            s = extractor.extract_state()
            a_prev.zero_()
            renderer.reset_camera()

        if step % stride != 0:
            continue

        rp, rq, rw = extractor.extract_world_pose()
        r_pos = rp[0].cpu().numpy()
        r_quat = rq[0].cpu().numpy()
        r_leg = s[0, 10:14].cpu().numpy()
        r_wheel = rw[0].cpu().numpy()
        r_pass = extractor.extract_passive_qpos()[0].cpu().numpy()
        renderer.set_real_pose(r_pos, r_quat, r_leg, r_wheel, r_pass)

        # Future trail ghosts
        g_s = s.clone()
        g_ap = a_prev.clone()
        g_pos = r_pos.copy()
        g_quat = r_quat.copy()
        g_wheel = r_wheel.copy()
        snap_idx = 0
        for h_step in range(1, max(ghost_offsets) + 1):
            vx_f, wz_f, h_f, _ = choreography_command(min(step + h_step, total_steps - 1), short=True)
            cmd_f = torch.tensor([[vx_f, 0.0, wz_f, h_f]], device=device, dtype=torch.float32)
            a_f = actor(g_s, g_ap, cmd_f)
            g_s_next, _ = wm(g_s, a_f, clamp=True)
            g_pos, g_quat, g_wheel = integrate_world_pose_step(
                g_pos, g_quat, g_wheel, g_s[0].cpu().numpy(), g_s_next[0].cpu().numpy(), dt=0.02
            )
            g_s = g_s_next
            g_ap = a_f
            if snap_idx < len(ghost_offsets) and h_step == ghost_offsets[snap_idx]:
                g_leg = g_s[0, 10:14]
                g_pass = fk(g_leg.unsqueeze(0))[0].cpu().numpy()
                renderer.set_ghost_pose(
                    snap_idx,
                    g_pos,
                    g_quat,
                    g_leg.cpu().numpy(),
                    g_wheel,
                    g_pass,
                    alpha=ghost_alphas[snap_idx],
                )
                snap_idx += 1

        renderer.update_camera(r_pos, distance=2.20, elevation=-18.0, azimuth=-52.0, smooth=0.14)
        rgb = renderer.render_frame()

        # Subtle corner label inside quadrant
        img = Image.fromarray(rgb).convert("RGBA")
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        d.rounded_rectangle([10, 10, panel_w - 10, 56], radius=6, fill=(12, 18, 28, 195))
        d.text((20, 14), f"Iter {it}  ·  {time_label}", fill=(245, 249, 255, 255), font=f_lbl)
        d.text(
            (20, 35),
            f"Imagined: {imag_m:.1f}M steps  |  Falls: {fell_count}  |  vx={s[0,4].item():+.2f} wz={s[0,9].item():+.2f}",
            fill=(135, 205, 255, 255),
            font=f_stat,
        )
        frames.append(np.asarray(Image.alpha_composite(img, ov).convert("RGB")))

    renderer.close()
    env.close()
    return frames


def render_mode_evolution(
    ckpt_paths: list[Path],
    device: torch.device,
    *,
    width: int,
    height: int,
    fps: int,
) -> list[np.ndarray]:
    """Mode 3: 2x2 synchronized training-evolution comparison."""
    assert len(ckpt_paths) == 4, f"Evolution mode needs 4 checkpoints, got {len(ckpt_paths)}"
    top_bar_h = int(height * 0.10)
    grid_h = height - top_bar_h
    pw = width // 2
    ph = grid_h // 2

    panel_lists = [
        _render_evolution_panel(p, device, panel_w=pw, panel_h=ph, fps=fps, total_steps=300)
        for p in ckpt_paths
    ]
    n_frames = min(len(pl) for pl in panel_lists)
    frames: list[np.ndarray] = []

    f_title = _load_font(max(18, int(height * 0.028)))
    f_sub = _load_regular_font(max(13, int(height * 0.019)))

    for i in range(n_frames):
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:top_bar_h] = (12, 18, 28)
        canvas[top_bar_h - 2 : top_bar_h] = (20, 148, 255)
        canvas[top_bar_h : top_bar_h + ph, 0:pw] = panel_lists[0][i]
        canvas[top_bar_h : top_bar_h + ph, pw : 2 * pw] = panel_lists[1][i]
        canvas[top_bar_h + ph : top_bar_h + 2 * ph, 0:pw] = panel_lists[2][i]
        canvas[top_bar_h + ph : top_bar_h + 2 * ph, pw : 2 * pw] = panel_lists[3][i]

        # Crisp 2px divider lines between quadrants
        canvas[top_bar_h + ph - 1 : top_bar_h + ph + 1, :] = (20, 148, 255)
        canvas[top_bar_h:, pw - 1 : pw + 1] = (20, 148, 255)

        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
        _, _, _, phase = choreography_command(i * max(1, int(round(50 / fps))), short=True)
        d.text(
            (int(width * 0.018), int(top_bar_h * 0.14)),
            "SuperMimic Differentiable World Model · Training Evolution (Single RTX 4090)",
            fill=(245, 249, 255),
            font=f_title,
        )
        d.text(
            (int(width * 0.018), int(top_bar_h * 0.56)),
            f"Synchronized Evaluation: {phase}  |  Solid = MuJoCo Physics  ·  Blue = World Model Rollout",
            fill=(155, 205, 248),
            font=f_sub,
        )
        frames.append(np.asarray(img))
    return frames


def _pick_evolution_ckpts(run_dir: Path, explicit: list[str] | None) -> list[Path]:
    if explicit:
        paths = [Path(x) for x in explicit]
        if len(paths) == 4:
            return paths
    snaps = sorted(run_dir.glob("model_iter_*.pt"))
    if len(snaps) >= 4:
        # Pick earliest, ~25%, ~60%, and latest
        idxs = [0, len(snaps) // 3, (2 * len(snaps)) // 3, len(snaps) - 1]
        return [snaps[i] for i in idxs]
    final = run_dir / "model_final.pt"
    return (snaps + [final] * 4)[:4]


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), frames, fps=fps, macro_block_size=1)
    print(f"[Saved MP4] {path} ({len(frames)} frames, {len(frames)/fps:.1f}s @ {fps} fps)", flush=True)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    run_dir = Path(args.run_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    main_ckpt = Path(args.checkpoint) if args.checkpoint else (run_dir / "model_final.pt")
    assert main_ckpt.exists(), f"Checkpoint not found: {main_ckpt}"
    bundle = load_bundle(main_ckpt, device)

    showcase_frames: list[np.ndarray] = []
    card_frames = int(args.fps * 1.6)

    if args.mode in ("future_trail", "all"):
        print("[Render] Mode 1: Future Imagination Trail...", flush=True)
        f1 = render_mode_future_trail(
            bundle, device, width=args.width, height=args.height, fps=args.fps
        )
        _write_mp4(out_dir / "supermimic_mode1_future_trail.mp4", f1, args.fps)
        if args.mode == "all":
            card = make_title_card(
                args.width,
                args.height,
                "01 · Future Imagination Trail",
                "Real-time Differentiable World Model predicting +0.12s to +0.48s ahead",
            )
            showcase_frames.extend([card] * card_frames)
            showcase_frames.extend(f1)

    if args.mode in ("wm_overlay", "all"):
        print("[Render] Mode 2: 1:1 Real Physics vs. Pure World Model Overlay...", flush=True)
        f2 = render_mode_wm_overlay(
            bundle,
            device,
            width=args.width,
            height=args.height,
            fps=args.fps,
            resync_steps=args.resync_steps,
        )
        _write_mp4(out_dir / "supermimic_mode2_wm_overlay.mp4", f2, args.fps)
        if args.mode == "all":
            card = make_title_card(
                args.width,
                args.height,
                "02 · Real Physics vs. Pure World Model",
                "Blue Ghost runs 100% on the neural world model (Physics Engine OFF)",
            )
            showcase_frames.extend([card] * card_frames)
            showcase_frames.extend(f2)

    if args.mode in ("evolution", "all"):
        evo_ckpts = _pick_evolution_ckpts(run_dir, args.evolution_ckpts)
        print(f"[Render] Mode 3: 2x2 Training Evolution ({[p.name for p in evo_ckpts]})...", flush=True)
        f3 = render_mode_evolution(
            evo_ckpts, device, width=args.width, height=args.height, fps=args.fps
        )
        _write_mp4(out_dir / "supermimic_mode3_evolution.mp4", f3, args.fps)
        if args.mode == "all":
            card = make_title_card(
                args.width,
                args.height,
                "03 · Rapid Training Evolution",
                "Minutes-scale convergence on a single GPU via analytic BPTT gradients",
            )
            showcase_frames.extend([card] * card_frames)
            showcase_frames.extend(f3)

    if args.mode == "all" and showcase_frames:
        _write_mp4(out_dir / "supermimic_infantry_showcase.mp4", showcase_frames, args.fps)


if __name__ == "__main__":
    main()
