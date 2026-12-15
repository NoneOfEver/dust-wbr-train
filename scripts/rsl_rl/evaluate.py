"""Evaluate saved Infantry PPO policies on fixed flat-ground speed commands."""
import argparse
import json
from pathlib import Path
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoints", metavar="CHECKPOINT", type=Path, nargs="+")
parser.add_argument("--zero-action", action="store_true", help="also evaluate a zero-action baseline")
parser.add_argument("--num-envs-per-command", type=int, default=16)
parser.add_argument("--speeds", type=float, nargs="+", default=[-0.25, 0.0, 0.25])
parser.add_argument("--seconds", type=float, default=4.0)
parser.add_argument("--spatial-isolation", action="store_true",
                    help="match checkpoints trained with spatial collision isolation")
parser.add_argument("--physics-dt-ms", type=int, choices=(1, 2), default=1)
parser.add_argument("--observe-forward-speed", action="store_true",
                    help="include measured forward velocity in the policy observation")
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--motion-commands", action="store_true", help="enable yaw and leg length commands")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs_per_command < 1 or args.seconds < 0.02:
    parser.error("Use at least one environment per command and a horizon of at least 20 ms.")
if any(not path.is_file() for path in args.checkpoints):
    parser.error("Each checkpoint must be an existing file.")
if len({path.name for path in args.checkpoints}) != len(args.checkpoints):
    parser.error("Checkpoint filenames must be distinct.")
app = AppLauncher(args).app


def evaluate(env, policy, speeds, steps):
    import torch

    base = env.unwrapped
    env.reset()
    if base.cfg.motion_commands:
        base.set_motion_commands(torch.stack((speeds, torch.zeros_like(speeds),
                                               base.nominal_leg_length.expand_as(speeds)), dim=-1))
    else:
        base.command[:, 0] = speeds
    obs = env.get_observations()
    survived = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    alive_steps = torch.zeros_like(speeds)
    error_sum = torch.zeros_like(speeds)
    velocity = torch.zeros_like(speeds)
    pitch_sum = torch.zeros_like(speeds)
    pitch_peak = torch.zeros_like(speeds)
    saturated = torch.zeros_like(speeds)
    start_xy = base.robot.data.root_pos_w[:, :2].clone()
    from isaaclab.utils.math import quat_apply
    forward_b = start_xy.new_tensor([-1.0, 0.0, 0.0]).expand(base.num_envs, -1)
    forward_xy = quat_apply(base.robot.data.root_link_quat_w, forward_b)[:, :2]
    forward_xy = torch.nn.functional.normalize(forward_xy, dim=-1)
    lateral_xy = torch.stack((-forward_xy[:, 1], forward_xy[:, 0]), dim=-1)
    travelled_xy = torch.zeros_like(start_xy)
    yaw_turn = torch.zeros_like(speeds)
    yaw_abs_turn = torch.zeros_like(speeds)
    wheel_velocity_sum = torch.zeros_like(start_xy)
    wheel_action_sum = torch.zeros((base.num_envs, 2), device=base.device)
    terminations = {name: torch.zeros_like(survived) for name in ("fallen", "left_cell", "timeout")}

    with torch.no_grad():
        for _ in range(steps):
            actions = policy(obs)
            obs, _, done, info = env.step(actions)
            for name, mask in info["termination_causes"].items():
                terminations[name] |= survived & mask.bool()
            survived &= ~done.bool().reshape(-1)
            velocity = base._forward_speed()
            error_sum += torch.where(survived, (velocity - speeds).abs(), 0.0)
            pitch_deg = torch.rad2deg(base.robot.data.projected_gravity_b[:, 0].clamp(-1, 1).asin()).abs()
            pitch_deg = torch.where(survived, pitch_deg, 0.0)
            pitch_sum += pitch_deg
            pitch_peak = torch.maximum(pitch_peak, pitch_deg)
            alive_steps += survived
            wheel_action_sum += actions[:, 4:].clamp(-1, 1) * survived[:, None]
            saturated += torch.where(survived, (actions[:, 4:].abs() >= 0.999).float().mean(dim=-1), 0.0)
            data = base.robot.data
            travelled_xy = torch.where(survived[:, None], data.root_pos_w[:, :2] - start_xy, travelled_xy)
            yaw_step = torch.where(survived, data.root_ang_vel_w[:, 2] * base.step_dt, 0.0)
            yaw_turn += yaw_step
            yaw_abs_turn += yaw_step.abs()
            wheel_velocity_sum += torch.where(survived[:, None], data.joint_vel[:, base.wheels], 0.0)
            # The environment samples a new command after reset. Metrics use only the first episode.
            if not survived.any():
                break

    results = []
    for value in args.speeds:
        group = speeds == value
        final = group & survived
        sample_count = int(alive_steps[group].sum())
        results.append({
            "command_m_s": value,
            "episodes": int(group.sum()),
            "survived": int(final.sum()),
            "termination_causes": {name: int(mask[group].sum()) for name, mask in terminations.items()},
            "mean_wheel_action": (wheel_action_sum[group].sum(dim=0) / sample_count).tolist() if sample_count else None,
            "mean_observed_time_s": round(float(alive_steps[group].mean()) * base.step_dt, 4),
            "mean_abs_pitch_deg": float(pitch_sum[group].sum()) / sample_count if sample_count else None,
            "peak_abs_pitch_deg": float(pitch_peak[group].max()) if sample_count else None,
            "tracking_mae_m_s": float(error_sum[group].sum()) / sample_count if sample_count else None,
            "wheel_action_saturation_fraction": float(saturated[group].sum()) / sample_count if sample_count else None,
            "survivor_final_speed_m_s": float(velocity[final].mean()) if final.any() else None,
            "mean_x_displacement_m": float(travelled_xy[group, 0].mean()),
            "mean_y_displacement_m": float(travelled_xy[group, 1].mean()),
            "mean_initial_forward_displacement_m": float((travelled_xy[group] * forward_xy[group]).sum(dim=-1).mean()),
            "mean_abs_initial_lateral_displacement_m": float((travelled_xy[group] * lateral_xy[group]).sum(dim=-1).abs().mean()),
            "mean_yaw_turn_deg": float(torch.rad2deg(yaw_turn[group].mean())),
            "mean_abs_yaw_travel_deg": float(torch.rad2deg(yaw_abs_turn[group].mean())),
            "mean_wheel_velocity_rad_s": (wheel_velocity_sum[group].sum(dim=0) / sample_count).tolist() if sample_count else None,
        })
    return results


def main():
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from infantry_training.rsl_rl import TASK_ID
    from infantry_training.rsl_rl.agents.rsl_rl_ppo_cfg import InfantryFlatPPORunnerCfg
    from infantry_training.rsl_rl.flat import InfantryFlatCfg

    cfg = InfantryFlatCfg()
    cfg.motion_commands = args.motion_commands
    cfg.sim.device = args.device
    cfg.scene.num_envs = len(args.speeds) * args.num_envs_per_command
    cfg.seed = args.seed
    cfg.observe_forward_speed = args.observe_forward_speed
    cfg.spatial_isolation = args.spatial_isolation
    cfg.sim.dt = args.physics_dt_ms / 1000
    cfg.decimation = 20 // args.physics_dt_ms
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = args.seconds + 1.0
    env = RslRlVecEnvWrapper(gym.make(TASK_ID, cfg=cfg), clip_actions=1.0)
    try:
        agent = InfantryFlatPPORunnerCfg()
        runner = OnPolicyRunner(env, agent.to_dict(), None, device=args.device)
        speeds = torch.tensor(args.speeds, device=env.device).repeat_interleave(args.num_envs_per_command)
        steps = round(args.seconds / env.unwrapped.step_dt)
        results = {}
        for path in args.checkpoints:
            runner.load(str(path), load_optimizer=False, map_location=args.device)
            policy = runner.get_inference_policy(device=env.device)
            results[path.name] = evaluate(env, policy, speeds, steps)
        if args.zero_action:
            def zero_policy(obs):
                return torch.zeros((obs.batch_size[0], 6), device=env.device)
            results["zero_action"] = evaluate(env, zero_policy, speeds, steps)
        report = {"seed": args.seed, "duration_s": steps * env.unwrapped.step_dt,
                  "physics_dt_ms": args.physics_dt_ms, "spatial_isolation": args.spatial_isolation,
                  "observe_forward_speed": args.observe_forward_speed, "checkpoints": results}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    finally:
        env.close()


try:
    main()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
