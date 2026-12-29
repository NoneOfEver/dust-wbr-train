#!/usr/bin/env python3
"""Blind stair evaluation & MP4 demo video recorder for mjlab Dust Infantry policies.

Evaluates on exact fixed-height stairs (6.0, 8.5, 10.0, 12.5, 14.0, 16.0, 17.0, 20.0 cm):
- Flat stability & zero yaw drift (8 cases)
- Low-stance anti-false-trigger check (h=0.17, vx=+1.2)
- High-stance synchronized two-wheel climb (h=0.255, vx=+1.2 and vx=+1.5)
  reporting exact max_dz, steps, belly clearance, pitch, roll, yaw drift (wz), and |z_L - z_R| sync!
- Optional MP4 demo recording via MuJoCo OffscreenRenderer with live HUD overlay.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw
import imageio
import mujoco
import numpy as np
import torch

import mjlab_infantry  # noqa: F401
import mjlab.terrains as terrain_gen
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab_infantry.mdp.stair_state import get_stair_sm
from mjlab_infantry.robot_cfg import DUST_BASE_BOTTOM_OFFSET_M, DUST_WHEEL_RADIUS_M

EVAL_STEP_HEIGHTS_CM = [6.0, 8.5, 10.0, 12.5, 14.0, 16.0, 17.0, 20.0]


def _make_fixed_eval_terrain() -> TerrainGeneratorCfg:
    subs = {}
    for h_cm in EVAL_STEP_HEIGHTS_CM:
        h = h_cm / 100.0
        subs[f"stairs_{h_cm:.1f}cm"] = terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
            proportion=1.0 / len(EVAL_STEP_HEIGHTS_CM),
            step_height_range=(h, h),
            step_width=1.2,
            platform_width=2.0,
            border_width=0.25,
        )
    return TerrainGeneratorCfg(
        size=(9.0, 9.0),
        border_width=4.0,
        num_rows=1,
        num_cols=len(EVAL_STEP_HEIGHTS_CM),
        curriculum=True,
        sub_terrains=subs,
    )


def _load_policy(wenv: RslRlVecEnvWrapper, ckpt: str):
    rl_cfg = load_rl_cfg("Dust-Infantry-Stair-Mjlab-v0")
    runner = MjlabOnPolicyRunner(wenv, asdict(rl_cfg), log_dir=None, device="cuda:0")
    runner.load(ckpt, map_location="cuda:0")
    return runner.get_inference_policy(device="cuda:0")


def run_flat_eval(ckpt: str) -> None:
    cfg = load_env_cfg("Dust-Infantry-Flat-Mjlab-v0", play=True)
    cfg.scene.num_envs = 8
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    wenv = RslRlVecEnvWrapper(env, clip_actions=10.0)
    policy = _load_policy(wenv, ckpt)

    cmd_term = env.command_manager.get_term("infantry_cmd")
    tests = [
        ("FLAT_STAND_LOW",  0.0, 0.0, 0.160),
        ("FLAT_STAND_MID",  0.0, 0.0, 0.200),
        ("FLAT_STAND_HIGH", 0.0, 0.0, 0.255),
        ("FLAT_FWD_MID",    1.2, 0.0, 0.200),
        ("FLAT_BWD_MID",   -1.2, 0.0, 0.200),
        ("FLAT_TURN_MID",   0.0, 1.5, 0.200),
        ("FLAT_FWD_LOW",    1.2, 0.0, 0.170),
        ("FLAT_FWD_HIGH",   1.2, 0.0, 0.255),
    ]
    obs, _ = wenv.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    cmd_term._gui_override = True
    sm = get_stair_sm(env)
    vxs, wzs, hs, ps, rs = [], [], [], [], []
    fell = torch.zeros(8, dtype=torch.bool, device="cuda:0")
    with torch.no_grad():
        for step in range(250):
            for i, (_, vx, wz, h) in enumerate(tests):
                cmd_term._cmd[i, 0] = vx
                cmd_term._cmd[i, 2] = wz
                cmd_term._cmd[i, 3] = h
            obs, _, done, _ = wenv.step(policy(obs))
            if hasattr(policy, "reset") and torch.any(done.bool()):
                policy.reset(done.bool())
            fell |= done.bool() & (env.episode_length_buf < env.max_episode_length)
            if step >= 100:
                r = env.scene["robot"].data
                sm.update()
                vxs.append(r.root_link_lin_vel_b[:, 0].clone())
                wzs.append(r.root_link_ang_vel_b[:, 2].clone())
                hs.append((sm.base_center_z - sm.ground_z).clone())
                g = r.projected_gravity_b
                ps.append(torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2])))
                rs.append(torch.rad2deg(torch.atan2(g[:, 1], -g[:, 2])))

    vx_m = torch.stack(vxs).mean(0)
    wz_m = torch.stack(wzs).mean(0)
    h_m = torch.stack(hs).mean(0)
    p_m = torch.stack(ps).mean(0)
    r_m = torch.stack(rs).mean(0)
    print("\n================ [TEST A] FLAT DRIVING & YAW STABILITY (MJLAB) ================")
    print("Case             cmd_vx cmd_wz  cmd_h | real_vx real_wz  real_h  belly  pitch°  roll°  fell")
    for i, (name, vx, wz, h) in enumerate(tests):
        belly = (h_m[i].item() + DUST_BASE_BOTTOM_OFFSET_M) * 100.0
        print(
            f"{name:15s} {vx:+6.2f} {wz:+6.2f} {h:6.3f} | "
            f"{vx_m[i]:+7.3f} {wz_m[i]:+7.3f} {h_m[i]:7.3f} {belly:5.1f}c "
            f"{p_m[i]:+7.1f} {r_m[i]:+6.1f}  {bool(fell[i])}"
        )
    env.close()


def run_stair_eval(ckpt: str) -> list[tuple[float, float]]:
    n = len(EVAL_STEP_HEIGHTS_CM)
    cfg = load_env_cfg("Dust-Infantry-Stair-Mjlab-v0", play=True)
    cfg.scene.num_envs = n
    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=_make_fixed_eval_terrain(),
        max_init_terrain_level=0,
    )
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    wenv = RslRlVecEnvWrapper(env, clip_actions=10.0)
    policy = _load_policy(wenv, ckpt)

    cmd_term = env.command_manager.get_term("infantry_cmd")
    sm = get_stair_sm(env)
    robot = env.scene["robot"]
    leg_ids, _ = robot.find_joints(
        ("left_rear_drive", "left_front_drive", "right_rear_drive", "right_front_drive"),
        preserve_order=True,
    )
    leg_ids_t = torch.tensor(leg_ids, dtype=torch.long, device="cuda:0")
    terrain = env.scene.terrain
    assert terrain is not None

    best_high_results: list[tuple[float, float]] = []

    for label, cmd_h, cmd_vx in [
        ("[TEST B1] STAIRS - LOW STANCE (h=0.17, vx=+1.2, Should NOT false climb)", 0.170, 1.2),
        ("[TEST B2] STAIRS - HIGH STANCE (h=0.255, vx=+1.2)", 0.255, 1.2),
        ("[TEST B3] STAIRS - HIGH STANCE (h=0.255, vx=+1.5)", 0.255, 1.5),
    ]:
        # Place env i cleanly at exact center of column i, facing +X
        obs, _ = wenv.reset()
        if hasattr(policy, "reset"):
            policy.reset()
        origins = terrain.terrain_origins[0, :n].clone()  # [n, 3]
        root_state = robot.data.default_root_state.clone()
        root_state[:, :3] = origins + torch.tensor([0.0, 0.0, 0.255], device="cuda:0")
        root_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
        root_state[:, 7:] = 0.0
        robot.write_root_state_to_sim(root_state)
        robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
        env.sim.forward()

        cmd_term._gui_override = True
        cmd_term._cmd[:, 0] = cmd_vx
        cmd_term._cmd[:, 1] = 0.0
        cmd_term._cmd[:, 2] = 0.0
        cmd_term._cmd[:, 3] = cmd_h

        start_floor_z = origins[:, 2].clone()
        max_both_dz = torch.zeros(n, device="cuda:0")
        fin_both_dz_acc = torch.zeros(n, device="cuda:0")
        fin_cnt = 0
        max_abs_wz = torch.zeros(n, device="cuda:0")
        mean_abs_wz = torch.zeros(n, device="cuda:0")
        max_wheel_dz = torch.zeros(n, device="cuda:0")
        max_q = torch.zeros(n, device="cuda:0")
        hs, ps, rs = [], [], []
        fell = torch.zeros(n, dtype=torch.bool, device="cuda:0")

        with torch.no_grad():
            for step in range(300):
                cmd_term._cmd[:, 0] = cmd_vx
                cmd_term._cmd[:, 2] = 0.0
                cmd_term._cmd[:, 3] = cmd_h
                obs, _, done, _ = wenv.step(policy(obs))
                if hasattr(policy, "reset") and torch.any(done.bool()):
                    policy.reset(done.bool())
                sm.update()
                fell |= done.bool() & (env.episode_length_buf < env.max_episode_length)
                w_pos = robot.data.site_pose_w[:, sm._wheel_site_ids, :3]
                w_bot_z = w_pos[:, :, 2] - DUST_WHEEL_RADIUS_M
                both_dz = w_bot_z.amin(dim=1) - start_floor_z
                mean_dz = w_bot_z.mean(dim=1) - start_floor_z
                wheel_split = torch.abs(w_bot_z[:, 0] - w_bot_z[:, 1])

                active = ~fell
                max_both_dz = torch.where(active, torch.maximum(max_both_dz, both_dz), max_both_dz)
                if step >= 275:
                    fin_both_dz_acc += torch.where(active, both_dz, torch.zeros_like(both_dz))
                    fin_cnt += 1
                wz = torch.abs(robot.data.root_link_ang_vel_b[:, 2])
                max_abs_wz = torch.where(active, torch.maximum(max_abs_wz, wz), max_abs_wz)
                mean_abs_wz += torch.where(active, wz, torch.zeros_like(wz))
                max_wheel_dz = torch.where(active, torch.maximum(max_wheel_dz, wheel_split), max_wheel_dz)
                q_abs = torch.abs(robot.data.joint_pos[:, leg_ids_t]).amax(dim=1)
                max_q = torch.where(active, torch.maximum(max_q, q_abs), max_q)

                hs.append((sm.base_center_z - sm.ground_z).clone())
                g = robot.data.projected_gravity_b
                ps.append(torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2])))
                rs.append(torch.rad2deg(torch.atan2(g[:, 1], -g[:, 2])))

        h_m = torch.stack(hs).mean(0)
        p_m = torch.stack(ps).mean(0)
        r_m = torch.stack(rs).mean(0)
        mean_abs_wz /= 300.0

        fin_both_dz = fin_both_dz_acc / max(fin_cnt, 1)
        print(f"\n================ {label} ================")
        print("Col Step(cm) | max_dz(cm) fin_dz(cm) steps  mean|wz| max|zL-zR|  belly  pitch°  roll°  max|q|  fell")
        cur_res = []
        for i, h_cm in enumerate(EVAL_STEP_HEIGHTS_CM):
            bdz = max_both_dz[i].item() * 100.0
            fdz = fin_both_dz[i].item() * 100.0
            steps = int(round(fdz / h_cm)) if fdz >= h_cm * 0.75 else 0
            belly = (h_m[i].item() + DUST_BASE_BOTTOM_OFFSET_M) * 100.0
            cur_res.append((h_cm, fdz))
            print(
                f"{i:3d} {h_cm:8.1f} | {bdz:10.1f} {fdz:10.1f} {steps:5d} {mean_abs_wz[i]:9.3f} "
                f"{max_wheel_dz[i]*100:8.1f}cm {belly:5.1f}c {p_m[i]:+7.1f} {r_m[i]:+6.1f} "
                f"{max_q[i]:7.3f}  {bool(fell[i])}"
            )
        if cmd_vx == 1.5:
            best_high_results = cur_res

    env.close()
    return best_high_results


def record_demo_video(ckpt: str, step_heights_cm: list[float], output_mp4: str, cmd_vx: float = 1.5) -> None:
    print(f"\n[DEMO] Recording MP4 for stairs {step_heights_cm} cm -> {output_mp4}")
    frames = []
    for clip_idx, h_cm in enumerate(step_heights_cm):
        h = h_cm / 100.0
        cfg = load_env_cfg("Dust-Infantry-Stair-Mjlab-v0", play=True)
        cfg.scene.num_envs = 1
        cfg.scene.terrain = TerrainEntityCfg(
            terrain_type="generator",
            terrain_generator=TerrainGeneratorCfg(
                size=(9.0, 9.0),
                border_width=4.0,
                num_rows=1,
                num_cols=1,
                curriculum=False,
                sub_terrains={
                    "stairs": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
                        proportion=1.0,
                        step_height_range=(h, h),
                        step_width=1.2,
                        platform_width=2.0,
                        border_width=0.25,
                    )
                },
            ),
            max_init_terrain_level=0,
        )
        cfg.viewer.width = 1280
        cfg.viewer.height = 720
        cfg.viewer.distance = 2.3
        cfg.viewer.elevation = -18.0
        cfg.viewer.azimuth = 140.0

        env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
        wenv = RslRlVecEnvWrapper(env, clip_actions=10.0)
        policy = _load_policy(wenv, ckpt)

        obs, _ = wenv.reset()
        if hasattr(policy, "reset"):
            policy.reset()
        robot = env.scene["robot"]
        origin = env.scene.terrain.terrain_origins[0, 0].clone()
        root_state = robot.data.default_root_state.clone()
        root_state[:, :3] = origin + torch.tensor([0.0, 0.0, 0.255], device="cuda:0")
        root_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
        root_state[:, 7:] = 0.0
        robot.write_root_state_to_sim(root_state)
        robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
        env.sim.forward()

        cmd_term = env.command_manager.get_term("infantry_cmd")
        cmd_term._gui_override = True
        sm = get_stair_sm(env)
        start_z = origin[2].item()
        max_climb_cm = 0.0

        with torch.no_grad():
            for step in range(250):
                cmd_term._cmd[0, 0] = cmd_vx
                cmd_term._cmd[0, 1] = 0.0
                cmd_term._cmd[0, 2] = 0.0
                cmd_term._cmd[0, 3] = 0.255
                obs, _, done, _ = wenv.step(policy(obs))
                if hasattr(policy, "reset") and torch.any(done.bool()):
                    policy.reset(done.bool())
                sm.update()
                if step % 2 == 0:  # 25 FPS video (50 Hz policy / 2)
                    rgb = env.render()
                    if rgb is None:
                        continue
                    img = Image.fromarray(np.array(rgb, copy=True))
                    draw = ImageDraw.Draw(img)
                    w_pos = robot.data.site_pose_w[0, sm._wheel_site_ids, :3]
                    w_bot = w_pos[:, 2] - DUST_WHEEL_RADIUS_M
                    both_cm = (w_bot.min().item() - start_z) * 100.0
                    split_cm = abs(w_bot[0].item() - w_bot[1].item()) * 100.0
                    max_climb_cm = max(max_climb_cm, both_cm)
                    vx = robot.data.root_link_lin_vel_b[0, 0].item()
                    wz = robot.data.root_link_ang_vel_b[0, 2].item()
                    belly = (sm.base_center_z[0].item() - sm.ground_z[0].item() + DUST_BASE_BOTTOM_OFFSET_M) * 100.0
                    g = robot.data.projected_gravity_b[0]
                    pitch = float(torch.rad2deg(torch.atan2(-g[0], -g[2])).item())

                    draw.rectangle([0, 0, img.width, 64], fill=(25, 25, 25))
                    title = (
                        f"Clip {clip_idx+1}/{len(step_heights_cm)}: {h_cm:.1f} cm Stairs "
                        f"(mjlab Synchronized Two-Wheel, vx={cmd_vx:+.1f}, h=0.255)"
                    )
                    stats = (
                        f"t={step*0.02:4.2f}s | BothWheelsClimb: {both_cm:+5.1f}cm (max {max_climb_cm:+5.1f}) "
                        f"| |zL-zR|={split_cm:4.1f}cm | vx={vx:+.2f} wz={wz:+.2f} | belly={belly:4.1f}cm pitch={pitch:+4.1f}d"
                    )
                    draw.text((18, 12), title, fill=(255, 220, 60))
                    draw.text((18, 36), stats, fill=(240, 240, 240))
                    frames.append(np.asarray(img))
        print(f"[DEMO] Clip {clip_idx+1}: {h_cm:.1f} cm -> max both-wheel climb = +{max_climb_cm:.1f} cm")
        env.close()

    imageio.mimsave(output_mp4, frames, fps=25)
    print(f"[DEMO] Saved {len(frames)} frames ({len(frames)/25:.1f}s) to {output_mp4}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--record", default=None, help="Output MP4 path")
    parser.add_argument("--record-heights", type=float, nargs="+", default=[14.0, 17.0, 20.0])
    parser.add_argument("--record-vx", type=float, default=1.5)
    args = parser.parse_args()

    run_flat_eval(args.checkpoint)
    run_stair_eval(args.checkpoint)
    if args.record:
        record_demo_video(args.checkpoint, args.record_heights, args.record, cmd_vx=args.record_vx)


if __name__ == "__main__":
    main()
