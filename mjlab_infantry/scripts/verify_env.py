#!/usr/bin/env python3
"""End-to-end verification and GPU throughput benchmark for Dust Infantry mjlab tasks."""

from __future__ import annotations

import time
import torch

import mjlab_infantry  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg


def test_task(task_id: str, num_envs: int, steps: int = 100) -> float:
    print(f"\n=== Testing {task_id} (num_envs={num_envs}, steps={steps}) ===")
    cfg = load_env_cfg(task_id, play=False)
    cfg.scene.num_envs = num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    obs, _ = env.reset()
    actor_shape = tuple(obs["actor"].shape)
    critic_shape = tuple(obs["critic"].shape)
    act_dim = env.action_manager.total_action_dim
    print(f"  obs['actor']={actor_shape}, obs['critic']={critic_shape}, action_dim={act_dim}")

    # Warmup (compiles Warp kernels)
    zero_act = torch.zeros((num_envs, act_dim), device="cuda:0")
    for _ in range(10):
        obs, rew, term, trunc, info = env.step(zero_act)
    torch.cuda.synchronize()

    # Timed rollout with small random actions
    t0 = time.perf_counter()
    nan_count = 0
    for i in range(steps):
        act = torch.randn((num_envs, act_dim), device="cuda:0") * 0.2
        obs, rew, term, trunc, info = env.step(act)
        if not torch.isfinite(obs["actor"]).all() or not torch.isfinite(rew).all():
            nan_count += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    sps = (num_envs * steps) / dt
    base_z = env.scene["robot"].data.root_link_pos_w[:, 2].mean().item()
    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(
        f"  OK! throughput={sps:,.0f} env-steps/s ({dt:.2f}s for {num_envs*steps:,} steps), "
        f"mean_base_z={base_z:.4f} m, nan_steps={nan_count}, peak_torch_vram={vram_mb:.0f} MiB"
    )
    env.close()
    assert nan_count == 0, f"Detected NaN in {task_id}!"
    return sps


def main() -> None:
    tasks = [t for t in list_tasks() if "Dust-Infantry" in t]
    print("Registered Dust-Infantry mjlab tasks:", tasks)
    assert "Dust-Infantry-Flat-Mjlab-v0" in tasks
    assert "Dust-Infantry-Stair-Mjlab-v0" in tasks

    test_task("Dust-Infantry-Flat-Mjlab-v0", num_envs=64, steps=50)
    test_task("Dust-Infantry-Flat-Mjlab-v0", num_envs=1024, steps=100)
    test_task("Dust-Infantry-Stair-Mjlab-v0", num_envs=256, steps=100)
    test_task("Dust-Infantry-Stair-Mjlab-v0", num_envs=1024, steps=100)
    print("\nALL MJLAB VERIFICATION & BENCHMARKS PASSED!")


if __name__ == "__main__":
    main()
