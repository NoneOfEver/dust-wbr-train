# Infantry 训练工程

当前机器人版本为 **`infantry-v0.1`**。工程使用 Isaac Lab 和上游 RSL-RL。

| 目录 | 内容 |
| --- | --- |
| `infantry_training/rsl_rl/` | RSL-RL 训练配置、Isaac Lab 平地任务和机器人驱动 |
| `scripts/rsl_rl/train.py` | 训练入口和 PPO 初始化检查 |
| `scripts/check_pd.py` | PD 驱动检查 |
| `resources/robots/infantry-v0.1/` | 当前版本的训练 USD |
| `resources/isaac/` | 历史仿真对照及原始记录 |
| `referring-projects/` | 调研用参考工程 |

机器人版本同时标记资产和训练记录。首个任务 ID 为 `infantry-v0.1-Flat-v0`。`v0.1` 是机器人版本，末尾的 `v0` 是 Gymnasium 平地任务版本。

平地任务使用 1 ms 物理步和 20 ms 策略步。策略输出四路腿关节位置偏移和两路轮力矩。腿部使用 Ideal PD，两侧气弹簧每个物理步各施加 300 N。需要替换训练 USD 时，可设置 `INFANTRY_USD` 指向对应文件。

## 运行

在已配置 Isaac Sim 5.1、Isaac Lab 2.3.2 和 RSL-RL 3.1.2 的 Python 环境，从仓库根目录执行。

```bash
python -m pip install -e .
python scripts/rsl_rl/train.py --headless --device cuda:0 --num-envs 16 --check-ppo
```

默认运行短仿真，检查六路动作、23 维观测和自动重置。`--check-ppo` 同时验证 PPO runner 能否初始化。可用 `scripts/check_pd.py` 单独验证驱动。

PPO 参数位于 `infantry_training/rsl_rl/agents/rsl_rl_ppo_cfg.py`。显式加 `--train` 才开始训练。CUDA 训练默认启用空间隔离，使用 7168 个环境和 2 ms 物理步，策略周期为 20 ms。可用 `--num-envs`、`--physics-dt-ms` 和 `--no-spatial-isolation` 显式覆盖。

```bash
python scripts/rsl_rl/train.py --headless --device cuda:0 --train
```

训练后可以用固定速度指令复测一个或多个检查点。评估只统计各环境的首个回合，输出存活数、跟速误差和轮端动作饱和比例。

```bash
python scripts/rsl_rl/evaluate.py <checkpoint.pt> --headless --device cuda:0 --spatial-isolation --physics-dt-ms 2 --output <eval.json>
```

`--physics-dt-ms 2` 可用于吞吐对照。它把每个策略步内的物理步数从 20 降至 10，策略周期仍是 20 ms。无头检查和 CPU 路径仍默认使用 1 ms。增加环境数时，任务会按批量调整 PhysX 的 GPU 聚合配对和刚体接触补丁缓冲区。

旧版克隆过滤模式的 RTX 4090 容量测试使用 2 ms 物理步和 20 ms 策略步。2048 环境完成两次采样与 PPO 更新，平均约 2391 环境步/秒，整卡显存峰值 7506 MiB。2304、2560、3072、4096 环境均未完成验收，故该模式实测最高通过档位是 2048。原始报告位于 `logs/capacity/`。该结果覆盖短程容量测试，正式 1 ms 训练的 2048 档位仍需单独验证。

若需保留机器人 USD 的原始自碰撞组，可使用 `--spatial-isolation`。此模式以至少 6 m 的中心间距分布机器人，根位姿超出本地 ±1.5 m 区域时重置环境。它不调用会反转整个场景碰撞组的克隆过滤函数。评估检查点时应使用与训练相同的 `--spatial-isolation` 和 `--physics-dt-ms` 参数。

`scripts/rsl_rl/inspect_collision_pairs.py` 可导出场景碰撞范围与重置前后机器人根位姿，诊断结果位于 `logs/pair-probe/`。

空间隔离模式在相同 2 ms 物理步和 20 ms 策略步下，已通过 2304 和 4096 环境的两个 PPO rollout。4096 环境的实测吞吐为 7379–7686 环境步/秒。

空间隔离的更大批量复测在 RTX 4090 上完成两轮 PPO 更新。6144 环境为 7924–8444 环境步/秒，显存峰值 10170 MiB，容器活跃内存峰值 42.25 GiB。7168 环境为 7958–8777 环境步/秒，显存峰值 10878 MiB，容器活跃内存峰值 42.94 GiB。本次测到 7168 环境，长期训练稳定性尚待验证。原始数据位于 `logs/pair-probe/spatial-capacity/`。

`--observe-forward-speed` 用于平地观测对照。它在原有 23 维观测末尾加入奖励所用的机体纵向速度，单位为 m/s。训练和评估 24 维检查点时都须传入该参数。旧检查点使用原本的 23 维观测。
