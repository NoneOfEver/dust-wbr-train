# Dust Infantry v0.1 — mjlab (MuJoCo Warp) Migration

GPU-accelerated training stack for **Dust Infantry v0.1** (`12.054 kg` closed-chain 4-bar + `300 N` gas-spring wheel-legged robot) powered by `mjlab 1.6.0` + `mujoco_warp 4.2.0`.

## Environment
Installed cleanly in persistent `/root/gpufree-data/mjlab-venv` (zero impact on `/isaac-sim` or root `/` disk):
```bash
export MJLAB_PY=/root/gpufree-data/mjlab-venv/bin/python
export MJLAB_BIN=/root/gpufree-data/mjlab-venv/bin
```

## Registered Tasks
- **`Dust-Infantry-Flat-Mjlab-v0`**: Stage 1 flat-ground driving + full-range height tracking (`0.15 ~ 0.258 m`) + zero yaw drift.
- **`Dust-Infantry-Stair-Mjlab-v0`**: Stage 2 height-gated (`height_cmd >= 0.225 m`) synchronized two-wheel `12 → 20 cm` stair climbing (primitive box stairs + flat + rough + slope, `no_fork_x` + `no_fork_z` two-wheel sync, `both_wheels_on_step` success rule, `min_blend` wheel shaping, level pitch `≈ 0°`, belly clearance `> 20 cm`).

## Quick Commands

### 1. List registered tasks
```bash
$MJLAB_BIN/list-envs | grep Dust-Infantry
```

### 2. Verify physics & benchmark GPU throughput
```bash
$MJLAB_PY /root/dust-wbr-train/mjlab_infantry/scripts/verify_env.py
```

### 3. Train Stage 1 (Flat)
```bash
$MJLAB_BIN/train Dust-Infantry-Flat-Mjlab-v0 --env.scene.num-envs 1024 --agent.max-iterations 1000
```

### 4. Train Stage 2 (Height-Gated Synchronized 12→20 cm Stairs, warm-start from Stage 1)
```bash
$MJLAB_BIN/train Dust-Infantry-Stair-Mjlab-v0 --env.scene.num-envs 1024 --agent.max-iterations 1500 \
  --agent.resume True --agent.load-run <FLAT_RUN_DIR>
```

### 5. Interactive Play (Viser web viewer with live `vx / wz / height` sliders)
```bash
$MJLAB_BIN/play Dust-Infantry-Stair-Mjlab-v0 --checkpoint-file <PATH_TO_MODEL.pt>
```
