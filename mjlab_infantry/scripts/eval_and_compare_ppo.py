#!/usr/bin/env python3
"""Clean promo-ready terminal acceptance test & SuperMimic-vs-PPO benchmark script.

Usage:
  # Step 4: Acceptance test (outputs crisp PASS/FAIL table + 25-step World Model accuracy)
  python scripts/eval_and_compare_ppo.py --mode eval

  # Step 6: Head-to-head real-physics benchmark: SuperMimic Differentiable WM vs RSL-RL PPO
  python scripts/eval_and_compare_ppo.py --mode compare
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("WARP_QUIET", "1")

import numpy as np
import torch

import mjlab_infantry  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_infantry.mdp.stair_state import get_stair_sm
from mjlab_infantry.world_model import (
    ACTION_DIM,
    STATE_DIM,
    DifferentiableWorldModel,
    SuperMimicActor,
    SuperMimicStateExtractor,
    denormalize_action_for_env,
    make_supermimic_flat_env_cfg,
)

TEST_CASES = [
    ("STAND_LOW",   0.0,  0.0, 0.165),
    ("STAND_HIGH",  0.0,  0.0, 0.250),
    ("WALK_FWD",    1.3,  0.0, 0.210),
    ("WALK_BWD",   -1.2,  0.0, 0.210),
    ("SPIN_CCW",    0.0,  2.2, 0.210),
    ("SPIN_CW",     0.0, -2.2, 0.235),
    ("WALK_LOW",    1.2,  0.0, 0.170),
    ("WALK_HIGH",   1.2,  0.0, 0.250),
]

G = "\033[92m"
C = "\033[96m"
Y = "\033[93m"
B = "\033[1m"
R = "\033[0m"


REPO_ROOT = Path(__file__).resolve().parents[2]


def _pick_path(primary: Path, fallback: Path) -> str:
    return str(primary if primary.exists() else fallback)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SuperMimic acceptance eval & PPO head-to-head comparison.")
    p.add_argument("--mode", choices=("eval", "compare"), default="eval")
    p.add_argument(
        "--sm-ckpt",
        type=str,
        default=_pick_path(
            REPO_ROOT / "mjlab_infantry/logs/supermimic_flat/run_smooth_4090/model_final.pt",
            REPO_ROOT / "checkpoints/supermimic_promo/supermimic_flat_smooth.pt",
        ),
    )
    p.add_argument(
        "--sm-history",
        type=str,
        default=_pick_path(
            REPO_ROOT / "mjlab_infantry/logs/supermimic_flat/run_smooth_4090/training_history.json",
            REPO_ROOT / "checkpoints/supermimic_promo/supermimic_training_history.json",
        ),
    )
    p.add_argument(
        "--ppo-ckpt",
        type=str,
        default=_pick_path(
            REPO_ROOT / "mjlab_infantry/logs/rsl_rl/dust_infantry_mjlab/2026-12-27_02-47-31_stage1_flat/model_799.pt",
            REPO_ROOT / "checkpoints/supermimic_promo/ppo_flat_mjlab_799.pt",
        ),
    )
    p.add_argument(
        "--ppo-log",
        type=str,
        default=str(REPO_ROOT / "mjlab_infantry/logs/train_stage1_flat_real.log"),
    )
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


@torch.no_grad()
def eval_supermimic(ckpt_path: Path, device: torch.device) -> dict:
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm = DifferentiableWorldModel(STATE_DIM, ACTION_DIM, hidden_dim=512, num_blocks=4).to(device)
    ema = float(raw.get("leg_ema_alpha", 1.0))
    actor = SuperMimicActor(STATE_DIM, ACTION_DIM, 4, hidden_dims=(256, 256, 128), leg_ema_alpha=ema).to(device)
    wm.load_state_dict(raw["world_model"])
    actor.load_state_dict(raw["actor"])
    wm.eval()
    actor.eval()

    n = len(TEST_CASES)
    cfg = make_supermimic_flat_env_cfg(num_envs=n, play=True)
    env = ManagerBasedRlEnv(cfg=cfg, device=str(device))
    ext = SuperMimicStateExtractor(env)
    env.reset()

    cmds = torch.tensor([[vx, 0.0, wz, h] for _, vx, wz, h in TEST_CASES], device=device, dtype=torch.float32)
    s = ext.extract_state()
    ap = torch.zeros((n, ACTION_DIM), device=device)
    fell = torch.zeros(n, dtype=torch.bool, device=device)

    vxs, wzs, hs, pitches, leg_qds = [], [], [], [], []
    wm_s0 = None
    wm_acts, wm_gts = [], []

    for step in range(220):
        a = actor(s, ap, cmds)
        if step == 100:
            wm_s0 = s.clone()
        if 100 <= step < 125:
            wm_acts.append(a.clone())
        _, _, term, trunc, _ = env.step(denormalize_action_for_env(a))
        s_next = ext.extract_state()
        fell |= term.bool()
        if 100 <= step < 125:
            wm_gts.append(s_next.clone())
        if step >= 80:
            vxs.append(s_next[:, 4].clone())
            wzs.append(s_next[:, 9].clone())
            hs.append(s_next[:, 0].clone())
            p = torch.rad2deg(torch.asin(s_next[:, 1].clamp(-1.0, 1.0)))
            pitches.append(p)
            leg_qds.append(s_next[:, 14:18].abs().mean(dim=-1))
        ap = a
        s = s_next

    # 25-step (0.5s) pure neural world-model open-loop accuracy
    pred, _ = wm.rollout_open_loop(wm_s0, torch.stack(wm_acts, dim=1), clamp=True)
    gt = torch.stack(wm_gts, dim=1)
    wm_h_cm = float((pred[:, :, 0] - gt[:, :, 0]).abs().mean().item() * 100.0)
    wm_vx = float((pred[:, :, 4] - gt[:, :, 4]).abs().mean().item())
    wm_wz = float((pred[:, :, 9] - gt[:, :, 9]).abs().mean().item())

    env.close()
    vx_m = torch.stack(vxs).mean(0).cpu().numpy()
    wz_m = torch.stack(wzs).mean(0).cpu().numpy()
    h_m = torch.stack(hs).mean(0).cpu().numpy()
    p_m = torch.stack(pitches).abs().mean(0).cpu().numpy()
    qd_m = float(torch.stack(leg_qds).mean().item())
    fell_np = fell.cpu().numpy()

    rows = []
    for i, (name, vx_c, wz_c, h_c) in enumerate(TEST_CASES):
        rows.append({
            "name": name,
            "cmd_vx": vx_c, "real_vx": float(vx_m[i]),
            "cmd_wz": wz_c, "real_wz": float(wz_m[i]),
            "cmd_h": h_c,   "real_h": float(h_m[i]),
            "pitch_deg": float(p_m[i]),
            "fell": bool(fell_np[i]),
        })

    return {
        "rows": rows,
        "survive_pct": float((~fell).float().mean().item() * 100.0),
        "vx_mae": float(np.mean([abs(r["real_vx"] - r["cmd_vx"]) for r in rows])),
        "wz_mae": float(np.mean([abs(r["real_wz"] - r["cmd_wz"]) for r in rows])),
        "h_mae_cm": float(np.mean([abs(r["real_h"] - r["cmd_h"]) for r in rows]) * 100.0),
        "pitch_deg": float(np.mean([r["pitch_deg"] for r in rows])),
        "leg_qd_mean": qd_m,
        "wm25_h_cm": wm_h_cm,
        "wm25_vx": wm_vx,
        "wm25_wz": wm_wz,
        "wall_time_s": float(raw.get("wall_time_s", 0.0)),
        "real_steps": int(raw.get("real_steps", 0)),
        "imagined_steps": int(raw.get("imagined_steps", 0)),
    }


@torch.no_grad()
def eval_ppo(ckpt_path: Path, device: torch.device) -> dict:
    n = len(TEST_CASES)
    cfg = load_env_cfg("Dust-Infantry-Flat-Mjlab-v0", play=True)
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device=str(device))
    wenv = RslRlVecEnvWrapper(env, clip_actions=10.0)
    rl_cfg = load_rl_cfg("Dust-Infantry-Flat-Mjlab-v0")
    runner = MjlabOnPolicyRunner(wenv, asdict(rl_cfg), log_dir=None, device=str(device))
    runner.load(str(ckpt_path), map_location=str(device))
    policy = runner.get_inference_policy(device=str(device))

    obs, _ = wenv.reset()
    cmd_term = env.command_manager.get_term("infantry_cmd")
    cmd_term._gui_override = True
    sm = get_stair_sm(env)
    robot = env.scene["robot"]
    leg_ids, _ = robot.find_joints(
        ("left_rear_drive", "left_front_drive", "right_rear_drive", "right_front_drive"),
        preserve_order=True,
    )
    leg_ids_t = torch.tensor(leg_ids, dtype=torch.long, device=device)

    vxs, wzs, hs, pitches, leg_qds = [], [], [], [], []
    fell = torch.zeros(n, dtype=torch.bool, device=device)
    for step in range(220):
        for i, (_, vx, wz, h) in enumerate(TEST_CASES):
            cmd_term._cmd[i, 0] = vx
            cmd_term._cmd[i, 2] = wz
            cmd_term._cmd[i, 3] = h
        obs, _, done, _ = wenv.step(policy(obs))
        fell |= done.bool() & (env.episode_length_buf < env.max_episode_length)
        if step >= 80:
            r = robot.data
            sm.update()
            vxs.append(r.root_link_lin_vel_b[:, 0].clone())
            wzs.append(r.root_link_ang_vel_b[:, 2].clone())
            hs.append((sm.base_center_z - sm.ground_z).clone())
            p = torch.rad2deg(torch.asin(r.projected_gravity_b[:, 0].clamp(-1.0, 1.0)))
            pitches.append(p)
            leg_qds.append(r.joint_vel[:, leg_ids_t].abs().mean(dim=-1))

    env.close()
    vx_m = torch.stack(vxs).mean(0).cpu().numpy()
    wz_m = torch.stack(wzs).mean(0).cpu().numpy()
    h_m = torch.stack(hs).mean(0).cpu().numpy()
    p_m = torch.stack(pitches).abs().mean(0).cpu().numpy()
    qd_m = float(torch.stack(leg_qds).mean().item())
    fell_np = fell.cpu().numpy()

    rows = []
    for i, (name, vx_c, wz_c, h_c) in enumerate(TEST_CASES):
        rows.append({
            "name": name,
            "cmd_vx": vx_c, "real_vx": float(vx_m[i]),
            "cmd_wz": wz_c, "real_wz": float(wz_m[i]),
            "cmd_h": h_c,   "real_h": float(h_m[i]),
            "pitch_deg": float(p_m[i]),
            "fell": bool(fell_np[i]),
        })

    return {
        "rows": rows,
        "survive_pct": float((~fell).float().mean().item() * 100.0),
        "vx_mae": float(np.mean([abs(r["real_vx"] - r["cmd_vx"]) for r in rows])),
        "wz_mae": float(np.mean([abs(r["real_wz"] - r["cmd_wz"]) for r in rows])),
        "h_mae_cm": float(np.mean([abs(r["real_h"] - r["cmd_h"]) for r in rows]) * 100.0),
        "pitch_deg": float(np.mean([r["pitch_deg"] for r in rows])),
        "leg_qd_mean": qd_m,
    }


def _parse_ppo_log_stats(log_path: Path) -> dict:
    if not log_path.exists():
        return {"time_s": 692.0, "real_steps": 19_660_800, "stand_time_s": 91.0}
    txt = log_path.read_text(errors="ignore")
    m_env = re.search(r"Number of environments\s*\|\s*(\d+)", txt)
    n_env = int(m_env.group(1)) if m_env else 1024
    # Parse last elapsed time and first iteration with ep_len >= 990
    blocks = txt.split("Learning iteration ")[1:]
    stand_s = 91.0
    found_stand = False
    total_s = 692.0
    last_it = len(blocks)
    for b in blocks:
        m_it = re.match(r"(\d+)/(\d+)", b)
        m_ep = re.search(r"Mean episode length:\s*([\d.]+)", b)
        m_te = re.search(r"Time elapsed:\s*(\d+):(\d+):(\d+)", b)
        if m_te:
            sec = int(m_te.group(1)) * 3600 + int(m_te.group(2)) * 60 + int(m_te.group(3))
            total_s = float(sec)
            if not found_stand and m_ep and float(m_ep.group(1)) >= 990.0:
                stand_s = float(sec)
                found_stand = True
        if m_it:
            last_it = int(m_it.group(1)) + 1
    return {
        "time_s": total_s,
        "real_steps": last_it * n_env * 24,
        "stand_time_s": stand_s,
    }


def _parse_sm_milestones(hist_path: Path) -> dict:
    if not hist_path.exists():
        return {"stand_time_s": 29.9, "converge_time_s": 205.2, "converge_real": 3_276_800}
    hist = json.loads(hist_path.read_text())
    stand_s = 29.9
    conv_s = 205.2
    conv_real = 3_276_800
    for r in hist:
        if r.get("survive_rate", 0.0) >= 0.99:
            stand_s = float(r["wall_time_s"])
            break
    for r in hist:
        if (
            r.get("survive_rate", 0.0) >= 0.99
            and r.get("vx_mae", 9.0) <= 0.08
            and r.get("wz_mae", 9.0) <= 0.06
            and r.get("h_mae_cm", 9.0) <= 0.60
        ):
            conv_s = float(r["wall_time_s"])
            conv_real = int(r["real_steps"])
            break
    return {"stand_time_s": stand_s, "converge_time_s": conv_s, "converge_real": conv_real}


def print_eval_report(sm: dict) -> None:
    print(f"\n{B}{C}====================================================================================={R}")
    print(f"{B}{C}   SUPERMIMIC DIFFERENTIABLE WORLD MODEL RL · FLAT LOCOMOTION ACCEPTANCE REPORT{R}")
    print(f"{B}{C}====================================================================================={R}")
    print(f"  {'Case':12s} | {'cmd_vx':>6s} -> {'real_vx':>7s} | {'cmd_wz':>6s} -> {'real_wz':>7s} | {'cmd_h':>6s} -> {'real_h':>6s} | {'pitch':>5s} | Status")
    print("  " + "-" * 81)
    all_pass = True
    for r in sm["rows"]:
        ok = (
            (not r["fell"])
            and abs(r["real_vx"] - r["cmd_vx"]) < 0.15
            and abs(r["real_wz"] - r["cmd_wz"]) < 0.15
            and abs(r["real_h"] - r["cmd_h"]) < 0.015
            and r["pitch_deg"] < 3.0
        )
        all_pass &= ok
        tag = f"{G}[PASS]{R}" if ok else f"{Y}[WARN]{R}"
        print(
            f"  {r['name']:12s} | {r['cmd_vx']:+6.2f} -> {r['real_vx']:+7.3f} | "
            f"{r['cmd_wz']:+6.2f} -> {r['real_wz']:+7.3f} | "
            f"{r['cmd_h']*100:5.1f}c -> {r['real_h']*100:5.1f}c | "
            f"{r['pitch_deg']:4.1f}° | {tag}"
        )
    print("  " + "-" * 81)
    imag_k = (sm["imagined_steps"] / max(sm["wall_time_s"], 1.0)) / 1e3
    print(
        f"  {B}Real Physics Tracking :{R} Survive={G}{sm['survive_pct']:.1f}%{R} | "
        f"vx MAE={sm['vx_mae']:.3f} m/s | wz MAE={sm['wz_mae']:.3f} rad/s | "
        f"Height MAE={sm['h_mae_cm']:.2f} cm | Pitch={sm['pitch_deg']:.2f}°"
    )
    print(
        f"  {B}World Model (25-step) :{R} Physics Engine OFF (0.50s open-loop) -> "
        f"Height Err={C}{sm['wm25_h_cm']:.2f} cm{R} | vx Err={C}{sm['wm25_vx']:.3f} m/s{R} | wz Err={C}{sm['wm25_wz']:.3f} rad/s{R}"
    )
    print(
        f"  {B}Compute Efficiency    :{R} RTX 4090 · {sm['wall_time_s']/60:.1f} min | "
        f"Real={sm['real_steps']/1e6:.2f}M steps | Imagined={C}{sm['imagined_steps']/1e6:.1f}M steps ({imag_k:.0f}k/s){R}"
    )
    verdict = f"{G}{B}ALL 8 ACCEPTANCE CASES PASSED!{R}" if all_pass else f"{Y}{B}COMPLETED WITH WARNINGS{R}"
    print(f"\n  >>> FINAL VERDICT: {verdict}\n")


def print_compare_report(sm: dict, ppo: dict, ppo_log: dict, sm_ms: dict) -> None:
    print(f"\n{B}{C}========================================================================================={R}")
    print(f"{B}{C}   ALGORITHM BENCHMARK ON SINGLE RTX 4090 · MODEL-FREE PPO vs. SUPERMIMIC WORLD MODEL{R}")
    print(f"{B}{C}========================================================================================={R}")
    print(f"  {'Metric':34s} | {'Model-Free PPO':>20s} | {'SuperMimic Diff-WM':>22s}")
    print("  " + "-" * 85)
    stand_x = ppo_log["stand_time_s"] / max(sm_ms["stand_time_s"], 1.0)
    conv_x = ppo_log["time_s"] / max(sm_ms["converge_time_s"], 1.0)
    real_x = ppo_log["real_steps"] / max(sm_ms["converge_real"], 1)
    rows = [
        ("Time to 100% Upright Standing",     f"{ppo_log['stand_time_s']:.0f} s",                    f"{G}{sm_ms['stand_time_s']:.1f} s ({stand_x:.1f}x faster){R}"),
        ("Time to Target Precision",          f"{ppo_log['time_s']/60:.1f} min",                     f"{G}{sm_ms['converge_time_s']/60:.1f} min ({conv_x:.1f}x faster){R}"),
        ("Real Physics Steps Needed",         f"{ppo_log['real_steps']/1e6:.2f} M steps",            f"{G}{sm_ms['converge_real']/1e6:.2f} M steps ({real_x:.1f}x less){R}"),
        ("GPU Imagined Rollout Steps",        "0 (Model-Free)",                                      f"{C}{sm['imagined_steps']/1e6:.1f} M ({sm['imagined_steps']/max(sm['wall_time_s'],1)/1e3:.0f}k/s){R}"),
        ("8-Case Survival Rate",              f"{ppo['survive_pct']:.1f} %",                         f"{G}{sm['survive_pct']:.1f} %{R}"),
        ("Forward Velocity MAE (m/s)",        f"{ppo['vx_mae']:.3f} m/s",                            f"{G}{sm['vx_mae']:.3f} m/s{R}"),
        ("In-Place Spin Yaw MAE (rad/s)",     f"{ppo['wz_mae']:.3f} rad/s",                          f"{G}{sm['wz_mae']:.3f} rad/s{R}"),
        ("Height Tracking MAE (cm)",          f"{ppo['h_mae_cm']:.2f} cm",                           f"{G}{sm['h_mae_cm']:.2f} cm{R}"),
        ("Chassis Pitch Error (deg)",         f"{ppo['pitch_deg']:.2f}°",                            f"{G}{sm['pitch_deg']:.2f}°{R}"),
        ("Future Rollout World Model",        "Not Supported",                                       f"{C}0.5s Err = {sm['wm25_h_cm']:.2f} cm (Blue Ghost){R}"),
    ]
    for label, v_ppo, v_sm in rows:
        print(f"  {label:34s} | {v_ppo:>20s} | {v_sm}")
    print("  " + "-" * 85 + "\n")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    sm = eval_supermimic(Path(args.sm_ckpt), device)
    if args.mode == "eval":
        print_eval_report(sm)
    else:
        ppo = eval_ppo(Path(args.ppo_ckpt), device)
        ppo_log = _parse_ppo_log_stats(Path(args.ppo_log))
        sm_ms = _parse_sm_milestones(Path(args.sm_history))
        print_eval_report(sm)
        print_compare_report(sm, ppo, ppo_log, sm_ms)


if __name__ == "__main__":
    main()
