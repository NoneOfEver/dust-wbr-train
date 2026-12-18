"""Replay an Infantry flat checkpoint in the Isaac Sim viewport."""
import argparse
from pathlib import Path
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--speeds", type=float, nargs="+", default=[0.25, 0.0, -0.25])
parser.add_argument("--seconds", type=float, default=4.0)
parser.add_argument("--physics-dt-ms", type=int, choices=(1, 2), default=2)
parser.add_argument("--observe-forward-speed", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--spatial-isolation", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--motion-commands", action="store_true", help="enable 27-dim yaw and leg length commands")
parser.add_argument("--stairs", action="store_true", help="replay on the stair terrain")
parser.add_argument("--recover", action="store_true", help="replay fallen/belly-down stand-up recovery")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.checkpoint.is_file() or args.seconds < 0.02:
    parser.error("Provide an existing checkpoint and a duration of at least 20 ms.")
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from infantry_training.rsl_rl import RECOVER_TASK_ID, STAIRS_TASK_ID, TASK_ID
    from infantry_training.rsl_rl.agents.rsl_rl_ppo_cfg import InfantryFlatPPORunnerCfg
    from infantry_training.rsl_rl.flat import InfantryFlatCfg
    from infantry_training.rsl_rl.recover import InfantryRecoverCfg
    from infantry_training.rsl_rl.stairs import InfantryStairsCfg

    if args.recover:
        task_id = RECOVER_TASK_ID
        cfg = InfantryRecoverCfg()
        cfg.fallen_spawn_prob = 1.0
        cfg.spatial_isolation = args.spatial_isolation
        args.motion_commands = True
    elif args.stairs:
        task_id = STAIRS_TASK_ID
        cfg = InfantryStairsCfg()
        cfg.terrain.terrain_generator.num_rows = 5
        cfg.terrain.terrain_generator.num_cols = 5
        cfg.terrain.max_init_terrain_level = 3
        args.motion_commands = True
    else:
        task_id = TASK_ID
        cfg = InfantryFlatCfg()
        cfg.observe_forward_speed = args.observe_forward_speed
        cfg.motion_commands = args.motion_commands
        cfg.spatial_isolation = args.spatial_isolation
    cfg.sim.device = args.device
    cfg.scene.num_envs = 1
    cfg.seed = 123
    cfg.sim.dt = args.physics_dt_ms / 1000
    cfg.decimation = 20 // args.physics_dt_ms
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = args.seconds + 1.0
    cfg.viewer.eye = (1.7, -2.1, 1.15)
    cfg.viewer.lookat = (0.0, 0.0, 0.25)
    env = RslRlVecEnvWrapper(gym.make(task_id, cfg=cfg), clip_actions=1.0)
    try:
        runner = OnPolicyRunner(env, InfantryFlatPPORunnerCfg().to_dict(), None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=env.device)
        base = env.unwrapped
        steps = round(args.seconds / base.step_dt)
        with torch.no_grad():
            while app.is_running():
                for speed in args.speeds:
                    env.reset()
                    if args.motion_commands:
                        commands = torch.tensor(
                            [[speed, 0.0, base.nominal_leg_length.item()]], device=base.device
                        )
                        base.set_motion_commands(commands)
                    else:
                        base.command.fill_(speed)
                    obs = env.get_observations()
                    print(f"PLAY_COMMAND {speed:+.2f} m/s", flush=True)
                    for _ in range(steps):
                        if not app.is_running():
                            return
                        start = time.monotonic()
                        obs, _, done, _ = env.step(policy(obs))
                        if done.any():
                            break
                        time.sleep(max(0.0, base.step_dt - (time.monotonic() - start)))
    finally:
        env.close()


try:
    main()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
