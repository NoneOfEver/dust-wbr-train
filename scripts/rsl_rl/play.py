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

    from infantry_training.rsl_rl import TASK_ID
    from infantry_training.rsl_rl.agents.rsl_rl_ppo_cfg import InfantryFlatPPORunnerCfg
    from infantry_training.rsl_rl.flat import InfantryFlatCfg

    cfg = InfantryFlatCfg()
    cfg.sim.device = args.device
    cfg.scene.num_envs = 1
    cfg.seed = 123
    cfg.observe_forward_speed = args.observe_forward_speed
    cfg.spatial_isolation = args.spatial_isolation
    cfg.sim.dt = args.physics_dt_ms / 1000
    cfg.decimation = 20 // args.physics_dt_ms
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = args.seconds + 1.0
    cfg.viewer.eye = (1.7, -2.1, 1.15)
    cfg.viewer.lookat = (0.0, 0.0, 0.25)
    env = RslRlVecEnvWrapper(gym.make(TASK_ID, cfg=cfg), clip_actions=1.0)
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
