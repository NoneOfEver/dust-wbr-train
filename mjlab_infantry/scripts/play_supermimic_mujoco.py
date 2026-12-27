#!/usr/bin/env python3
"""Live interactive MuJoCo viewer for SuperMimic Differentiable World Model + Blue Ghosts.

Pops up a real-time MuJoCo GUI window (on DISPLAY) showing:
  - Solid white/titanium Dust Infantry robot driven by real mjlab physics
  - Translucent glowing electric-blue ghost(s) driven 100% by the Differentiable World Model

Modes (`--mode`):
  - future_trail : 3 fading blue ghosts predicting +0.16s, +0.32s, +0.48s ahead
  - wm_overlay   : 1:1 blue ghost running purely inside the neural world model (Physics OFF)
  - cycle        : Alternates automatically between `future_trail` and `wm_overlay` each loop

Mouse controls in the MuJoCo window:
  - Left-drag: orbit camera | Right-drag: pan | Scroll: zoom (robot XY auto-tracked)
  - Close window (or Ctrl+C) to exit.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("DISPLAY", ":20")
os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import mujoco.viewer
import numpy as np
import torch

import mjlab_infantry  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv

from mjlab_infantry.robot_cfg import DUST_LEG_ACT_JOINTS, DUST_WHEEL_JOINTS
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
from mjlab_infantry.world_model.renderer import _build_studio_scene_xml
from mjlab_infantry.world_model.state import PASSIVE_JOINT_NAMES


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = (
    REPO_ROOT / "mjlab_infantry/logs/supermimic_flat/run_smooth_4090/model_final.pt"
    if (REPO_ROOT / "mjlab_infantry/logs/supermimic_flat/run_smooth_4090/model_final.pt").exists()
    else REPO_ROOT / "checkpoints/supermimic_promo/supermimic_flat_smooth.pt"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live MuJoCo viewer with SuperMimic translucent blue ghosts.")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CKPT),
    )
    p.add_argument(
        "--mode",
        choices=("future_trail", "wm_overlay", "cycle"),
        default="cycle",
        help="Visualization mode (default: cycle between future_trail and wm_overlay).",
    )
    p.add_argument("--resync-steps", type=int, default=75, help="Resync interval for wm_overlay (steps @ 50Hz).")
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (1.0 = real-time 50Hz).")
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def choreography_command(step: int) -> tuple[float, float, float, str]:
    """9.0s (450-step @ 50Hz) flat walk + height modulation + in-place 360° spin choreography."""
    t = (step % 450) * 0.02
    if t < 1.6:
        vx = 1.35 * _smoothstep(t / 0.45)
        return vx, 0.0, 0.210, "Flat Acceleration"
    if t < 3.4:
        u = (t - 1.6) / 1.8
        h = 0.210 + 0.042 * math.sin(2.0 * math.pi * u)
        return 1.25, 0.0, float(np.clip(h, 0.162, 0.252)), "Dynamic Height Modulation"
    if t < 4.1:
        vx = 1.25 * (1.0 - _smoothstep((t - 3.4) / 0.45))
        return vx, 0.0, 0.170, "Zero-Drift Braking"
    if t < 6.0:
        wz = 2.35 * _smoothstep((t - 4.1) / 0.35)
        h = 0.170 + 0.078 * _smoothstep((t - 4.3) / 1.4)
        return 0.0, wz, h, "In-Place 360° Spin (CCW) + Rise"
    if t < 7.5:
        u = (t - 6.0) / 0.35
        wz = 2.35 * (1.0 - _smoothstep(u)) - 2.35 * _smoothstep(u)
        h = 0.248 - 0.072 * _smoothstep((t - 6.2) / 1.1)
        return 0.0, wz, h, "Reverse Spin (CW) + Crouch"
    vx = 1.20 * _smoothstep((t - 7.5) / 0.4)
    wz = 1.15 * _smoothstep((t - 7.5) / 0.4)
    h = 0.176 + 0.064 * _smoothstep((t - 7.6) / 1.2)
    return vx, wz, h, "Combined Walk + Turn + Rise"


def _index_robot_qpos(model: mujoco.MjModel, prefix: str) -> dict[str, int | list[int]]:
    root_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root_free")
    leg_adrs = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{name}")])
        for name in DUST_LEG_ACT_JOINTS
    ]
    wheel_adrs = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{name}")])
        for name in DUST_WHEEL_JOINTS
    ]
    passive_adrs = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{name}")])
        for name in PASSIVE_JOINT_NAMES
    ]
    return {
        "root": int(model.jnt_qposadr[root_jid]),
        "leg": leg_adrs,
        "wheel": wheel_adrs,
        "passive": passive_adrs,
    }


def _set_pose(
    data: mujoco.MjData,
    qmap: dict[str, int | list[int]],
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    leg_q: np.ndarray,
    wheel_q: np.ndarray,
    passive_q: np.ndarray,
) -> None:
    r0 = int(qmap["root"])  # type: ignore[arg-type]
    data.qpos[r0 : r0 + 3] = root_pos
    data.qpos[r0 + 3 : r0 + 7] = root_quat
    for adr, val in zip(qmap["leg"], leg_q):  # type: ignore[arg-type]
        data.qpos[adr] = float(val)
    for adr, val in zip(qmap["wheel"], wheel_q):  # type: ignore[arg-type]
        data.qpos[adr] = float(val)
    for adr, val in zip(qmap["passive"], passive_q):  # type: ignore[arg-type]
        data.qpos[adr] = float(val)


def _reset_origin(env: ManagerBasedRlEnv) -> None:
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
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    ckpt_path = Path(args.checkpoint)
    assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"

    print(f"[SuperMimic-Live] Loading checkpoint {ckpt_path}...", flush=True)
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

    # Build studio MuJoCo visual model (1 solid white robot + 3 translucent glowing-blue ghosts)
    num_ghosts = 3
    xml_str, _ = _build_studio_scene_xml(num_ghosts=num_ghosts)
    vis_model = mujoco.MjModel.from_xml_string(xml_str)
    vis_data = mujoco.MjData(vis_model)
    real_map = _index_robot_qpos(vis_model, "real_")
    ghost_maps = [_index_robot_qpos(vis_model, f"ghost{k}_") for k in range(num_ghosts)]
    ghost_mat_ids = [
        mujoco.mj_name2id(vis_model, mujoco.mjtObj.mjOBJ_MATERIAL, f"ghost_mat_{k}")
        for k in range(num_ghosts)
    ]

    def hide_ghost(k: int) -> None:
        r0 = int(ghost_maps[k]["root"])  # type: ignore[arg-type]
        vis_data.qpos[r0 : r0 + 3] = [0.0, 0.0, -50.0]
        vis_data.qpos[r0 + 3 : r0 + 7] = [1.0, 0.0, 0.0, 0.0]
        vis_model.mat_rgba[ghost_mat_ids[k], 3] = 0.0

    # Build real physics mjlab flat env (num_envs=1)
    env_cfg = make_supermimic_flat_env_cfg(num_envs=1, play=True)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    extractor = SuperMimicStateExtractor(env)
    _reset_origin(env)

    s_real = extractor.extract_state()
    a_prev_real = torch.zeros((1, ACTION_DIM), device=device)

    # Pure neural world-model ghost state for wm_overlay mode
    s_wm = s_real.clone()
    a_prev_wm = a_prev_real.clone()
    rp0, rq0, rw0 = extractor.extract_world_pose()
    wm_pos = rp0[0].cpu().numpy()
    wm_quat = rq0[0].cpu().numpy()
    wm_wheel = rw0[0].cpu().numpy()
    steps_since_sync = 0

    ghost_offsets = [8, 16, 24]  # +0.16s, +0.32s, +0.48s
    ghost_alphas = [0.32, 0.21, 0.12]
    ghost_rgbs = [
        (0.05, 0.58, 1.0),
        (0.08, 0.50, 1.0),
        (0.14, 0.42, 1.0),
    ]

    dt_target = 0.02 / max(args.speed, 0.1)
    step = 0
    loop_idx = 0
    smooth_lookat = np.array([0.0, 0.0, 0.24], dtype=np.float64)

    print(f"[SuperMimic-Live] Launching MuJoCo viewer on DISPLAY={os.environ.get('DISPLAY')} (mode={args.mode})...", flush=True)
    with mujoco.viewer.launch_passive(vis_model, vis_data) as viewer:
        # Clean studio view: floor + visual meshes only (hide colliders/sites)
        viewer.opt.geomgroup[:] = 0
        viewer.opt.geomgroup[0] = 1
        viewer.opt.geomgroup[2] = 1
        viewer.opt.sitegroup[:] = 0
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.distance = 2.25
        viewer.cam.elevation = -17.0
        viewer.cam.azimuth = -52.0
        viewer.cam.lookat[:] = smooth_lookat

        print("[SuperMimic-Live] MuJoCo window is LIVE! Drag to orbit, scroll to zoom.", flush=True)

        while viewer.is_running():
            t0 = time.perf_counter()

            # Reset cleanly to origin every full 9.0s loop so robot stays near studio center
            if step > 0 and step % 450 == 0:
                loop_idx += 1
                _reset_origin(env)
                s_real = extractor.extract_state()
                a_prev_real.zero_()
                steps_since_sync = args.resync_steps
                smooth_lookat = np.array([0.0, 0.0, 0.24], dtype=np.float64)

            active_mode = (
                ("future_trail" if loop_idx % 2 == 0 else "wm_overlay")
                if args.mode == "cycle"
                else args.mode
            )

            vx_c, wz_c, h_c, phase = choreography_command(step)
            cmd = torch.tensor([[vx_c, 0.0, wz_c, h_c]], device=device, dtype=torch.float32)

            # 1. Step real physics
            a_real = actor(s_real, a_prev_real, cmd)
            _, _, terminated, truncated, _ = env.step(denormalize_action_for_env(a_real))
            s_real = extractor.extract_state()
            a_prev_real = a_real
            if bool(terminated[0]) or bool(truncated[0]):
                _reset_origin(env)
                s_real = extractor.extract_state()
                a_prev_real.zero_()
                steps_since_sync = args.resync_steps

            rp, rq, rw = extractor.extract_world_pose()
            r_pos = rp[0].cpu().numpy()
            r_quat = rq[0].cpu().numpy()
            r_leg = s_real[0, 10:14].cpu().numpy()
            r_wheel = rw[0].cpu().numpy()
            r_pass = extractor.extract_passive_qpos()[0].cpu().numpy()

            with viewer.lock():
                _set_pose(vis_data, real_map, r_pos, r_quat, r_leg, r_wheel, r_pass)

                if active_mode == "future_trail":
                    g_s = s_real.clone()
                    g_ap = a_prev_real.clone()
                    g_pos = r_pos.copy()
                    g_quat = r_quat.copy()
                    g_wheel = r_wheel.copy()
                    snap_idx = 0
                    for h_step in range(1, max(ghost_offsets) + 1):
                        vx_f, wz_f, h_f, _ = choreography_command(step + h_step)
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
                            _set_pose(vis_data, ghost_maps[snap_idx], g_pos, g_quat, g_leg.cpu().numpy(), g_wheel, g_pass)
                            mid = ghost_mat_ids[snap_idx]
                            vis_model.mat_rgba[mid, :3] = ghost_rgbs[snap_idx]
                            vis_model.mat_rgba[mid, 3] = ghost_alphas[snap_idx]
                            snap_idx += 1
                else:
                    # 1:1 pure neural world-model overlay (Physics OFF for blue ghost!)
                    if steps_since_sync >= args.resync_steps:
                        s_wm = s_real.clone()
                        a_prev_wm = a_prev_real.clone()
                        wm_pos = r_pos.copy()
                        wm_quat = r_quat.copy()
                        wm_wheel = r_wheel.copy()
                        steps_since_sync = 0
                    else:
                        a_wm = actor(s_wm, a_prev_wm, cmd)
                        s_wm_next, _ = wm(s_wm, a_wm, clamp=True)
                        wm_pos, wm_quat, wm_wheel = integrate_world_pose_step(
                            wm_pos, wm_quat, wm_wheel, s_wm[0].cpu().numpy(), s_wm_next[0].cpu().numpy(), dt=0.02
                        )
                        s_wm = s_wm_next
                        a_prev_wm = a_wm
                        steps_since_sync += 1

                    wm_leg = s_wm[0, 10:14]
                    wm_pass = fk(wm_leg.unsqueeze(0))[0].cpu().numpy()
                    _set_pose(vis_data, ghost_maps[0], wm_pos, wm_quat, wm_leg.cpu().numpy(), wm_wheel, wm_pass)
                    vis_model.mat_rgba[ghost_mat_ids[0], :3] = (0.05, 0.58, 1.0)
                    vis_model.mat_rgba[ghost_mat_ids[0], 3] = 0.34
                    for k in range(1, num_ghosts):
                        hide_ghost(k)

                mujoco.mj_kinematics(vis_model, vis_data)
                # Gently follow robot XY without overriding user's orbit/zoom!
                smooth_lookat = 0.88 * smooth_lookat + 0.12 * np.array([r_pos[0], r_pos[1], 0.24])
                viewer.cam.lookat[:] = smooth_lookat

            viewer.sync()

            if step % 50 == 0:
                print(
                    f"[{active_mode:12s}] {phase:32s} | vx={s_real[0,4].item():+.2f}({vx_c:+.2f}) "
                    f"wz={s_real[0,9].item():+.2f}({wz_c:+.2f}) h={s_real[0,0].item()*100:4.1f}cm",
                    flush=True,
                )

            step += 1
            elapsed = time.perf_counter() - t0
            if elapsed < dt_target:
                time.sleep(dt_target - elapsed)

    env.close()
    print("[SuperMimic-Live] Viewer closed cleanly.", flush=True)


if __name__ == "__main__":
    main()
