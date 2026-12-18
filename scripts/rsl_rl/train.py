"""Run an Infantry pipeline check or explicitly launch PPO."""
import argparse
from datetime import datetime
from pathlib import Path
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--train", action="store_true")
mode.add_argument("--check-ppo", action="store_true", help="initialize PPO without collecting training rollouts")
parser.add_argument("--num-envs", type=int)
parser.add_argument("--wheelbipe-flat", action="store_true",
                    help="use Wheelbipe V14.2-inspired rewards and domain randomization")
parser.add_argument("--stairs", action="store_true",
                    help="train on the blind stair-climbing curriculum task")
parser.add_argument("--stair-height", type=float, default=0.05,
                    help="fixed stair height in meters for staged stair training")
parser.add_argument("--recover", action="store_true",
                    help="train fallen/belly-down recovery to balanced standing")
parser.add_argument("--leg-theta-weight", type=float, default=0.0,
                    help="weight of the shin-to-world-vertical penalty in Wheelbipe flat")
parser.add_argument("--smoke-steps", type=int, default=12)
parser.add_argument("--iterations", type=int, help="number of additional PPO updates")
checkpoint_mode = parser.add_mutually_exclusive_group()
checkpoint_mode.add_argument("--warm-start", type=Path, metavar="CHECKPOINT",
                             help="load network weights with a fresh optimizer and update counter")
checkpoint_mode.add_argument("--resume", type=Path, metavar="CHECKPOINT",
                    help="restore policy and optimizer from a local training checkpoint")
parser.add_argument("--save-interval", type=int, help="PPO checkpoint interval in updates")
parser.add_argument("--spatial-isolation", action=argparse.BooleanOptionalAction, default=None,
                    help="space robots apart while preserving the USD self-contact filters")
parser.add_argument("--physics-dt-ms", type=int, choices=(1, 2),
                    help="physics step in milliseconds while retaining a 20 ms policy step")
parser.add_argument("--observe-forward-speed", action="store_true",
                    help="include measured forward velocity in the policy observation")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--motion-commands", action="store_true", help="enable yaw and leg length commands")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.leg_theta_weight != 0.0 and (not (args.wheelbipe_flat or args.stairs or args.recover) or not 0.0 < args.leg_theta_weight < float("inf")):
    parser.error("--leg-theta-weight must be finite and positive and requires --wheelbipe-flat, --stairs, or --recover.")
if args.smoke_steps < 4 or (args.num_envs is not None and args.num_envs < 1):
    parser.error("Provide at least four smoke steps and one environment.")
if args.iterations is not None and (not args.train or args.iterations < 1):
    parser.error("--iterations requires --train and a positive value.")
if args.save_interval is not None and (not args.train or args.save_interval < 1):
    parser.error("--save-interval requires --train and a positive value.")
if args.resume is not None and (not args.train or not args.resume.is_file()):
    parser.error("--resume requires --train and an existing checkpoint.")
if args.warm_start is not None and (not args.train or not args.warm_start.is_file()):
    parser.error("--warm-start requires --train and an existing checkpoint.")
if args.motion_commands and not args.wheelbipe_flat:
    parser.error("--motion-commands requires --wheelbipe-flat for training.")
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    import torch

    from infantry_training.rsl_rl import RECOVER_TASK_ID, STAIRS_TASK_ID, TASK_ID
    from infantry_training.rsl_rl.flat import InfantryFlatCfg, InfantryWheelbipeFlatCfg
    from infantry_training.rsl_rl.recover import InfantryRecoverCfg
    from infantry_training.rsl_rl.stairs import InfantryStairsCfg

    if args.recover:
        task_id = RECOVER_TASK_ID
        cfg = InfantryRecoverCfg()
        if args.leg_theta_weight != 0.0:
            cfg.leg_theta_weight = args.leg_theta_weight
    elif args.stairs:
        task_id = STAIRS_TASK_ID
        cfg = InfantryStairsCfg()
        cfg.terrain.terrain_generator.sub_terrains["stair_20cm"].step_height_range = (
            args.stair_height, args.stair_height,
        )
        if args.leg_theta_weight != 0.0:
            cfg.leg_theta_weight = args.leg_theta_weight
    else:
        task_id = TASK_ID
        cfg = InfantryWheelbipeFlatCfg() if args.wheelbipe_flat else InfantryFlatCfg()
        if args.wheelbipe_flat:
            cfg.leg_theta_weight = args.leg_theta_weight
        cfg.motion_commands = args.motion_commands
        cfg.observe_forward_speed = args.observe_forward_speed
    cfg.sim.device = args.device
    cfg.seed = args.seed
    use_gpu_training_defaults = args.train and str(args.device).startswith("cuda")
    physics_dt_ms = args.physics_dt_ms or (2 if use_gpu_training_defaults else 1)
    cfg.spatial_isolation = (
        False if args.stairs else (use_gpu_training_defaults if args.spatial_isolation is None else args.spatial_isolation)
    )
    cfg.sim.dt = physics_dt_ms / 1000
    cfg.decimation = 20 // physics_dt_ms
    cfg.sim.render_interval = cfg.decimation
    if args.stairs:
        default_envs = 2048 if use_gpu_training_defaults else (256 if args.train else 4)
    else:
        default_envs = 7168 if use_gpu_training_defaults and cfg.spatial_isolation else (256 if args.train else 4)
    cfg.scene.num_envs = args.num_envs or default_envs
    if not args.train:
        cfg.episode_length_s = 0.06

    env = gym.make(task_id, cfg=cfg)
    try:
        if args.train or args.check_ppo:
            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
            from rsl_rl.runners import OnPolicyRunner
            from infantry_training.rsl_rl.agents.rsl_rl_ppo_cfg import InfantryFlatPPORunnerCfg

            agent = InfantryFlatPPORunnerCfg()
            if args.recover:
                agent.experiment_name = agent.experiment_name.replace("-flat", "-recover")
            elif args.stairs:
                agent.experiment_name = agent.experiment_name.replace("-flat", "-stairs")
            elif args.wheelbipe_flat:
                agent.experiment_name += "-wheelbipe"
            if not (args.stairs or args.recover) and args.motion_commands:
                agent.experiment_name += "-motion"
            agent.seed = args.seed
            agent.device = args.device
            if args.save_interval is not None:
                agent.save_interval = args.save_interval
            log_dir = Path("logs") / agent.experiment_name / datetime.now().strftime("%Y%m%d_%H%M%S")
            runner = OnPolicyRunner(
                RslRlVecEnvWrapper(env, clip_actions=1.0),
                agent.to_dict(),
                str(log_dir) if args.train else None,
                device=agent.device,
            )
            if args.train:
                from isaaclab.utils.io import dump_yaml

                agent.max_iterations = args.iterations or agent.max_iterations
                dump_yaml(str(log_dir / "params" / "env.yaml"), cfg)
                dump_yaml(str(log_dir / "params" / "agent.yaml"), agent)
                if args.resume is not None:
                    checkpoint = args.resume.resolve()
                    runner.load(str(checkpoint), load_optimizer=True, map_location=args.device)
                    # Checkpoints record the last completed, zero-indexed update.
                    runner.current_learning_iteration += 1
                    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
                    (log_dir / "params" / "resume.txt").write_text(f"{checkpoint}\n")
                    print(f"Resumed from {checkpoint}, next update {runner.current_learning_iteration}", flush=True)
                if args.warm_start is not None:
                    checkpoint = args.warm_start.resolve()
                    runner.load(str(checkpoint), load_optimizer=False, map_location=args.device)
                    if args.stairs:
                        with torch.no_grad():
                            if cfg.leg_offset_rad > 0.10 and "stairs" not in str(checkpoint):
                                scale = 0.10 / cfg.leg_offset_rad
                                last = runner.alg.policy.actor[-1]
                                last.weight[:4].mul_(scale)
                                last.bias[:4].mul_(scale)
                                print(f"Scaled warm-start leg outputs by {scale:.3f}", flush=True)
                            runner.alg.policy.std.data.fill_(0.25)
                        print("Reset warm-start exploration std=0.25", flush=True)
                    runner.current_learning_iteration = 0
                    (log_dir / "params" / "warm_start.txt").write_text(f"{checkpoint}\n")
                    print(f"Warm-started from {checkpoint}", flush=True)
                runner.learn(num_learning_iterations=agent.max_iterations)
                return
            print("INFANTRY_PPO_INIT_OK", flush=True)

        obs, _ = env.reset()
        base = env.unwrapped
        actions = torch.zeros((base.num_envs, cfg.action_space), device=base.device)
        if cfg.action_space >= 6:
            actions[:, (0, 2)] = 0.25
            actions[:, (1, 3)] = -0.25
            actions[:, 4:] = 0.2
        resets = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
        for _ in range(args.smoke_steps):
            obs, reward, terminated, timeout, _ = env.step(actions)
            assert obs["policy"].shape == (base.num_envs, cfg.observation_space)
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
            resets |= terminated | timeout
        assert resets.all()
        print(f"INFANTRY_SMOKE_OK envs={base.num_envs} observations={cfg.observation_space} all_reset=True",
              flush=True)
    finally:
        env.close()


try:
    main()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
