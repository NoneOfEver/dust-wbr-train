# Chassis3 训练前跨仿真验证

其中依赖 dust-wbr-sim 的命令用于复现历史实验，需要另行准备原控制器源码与运行环境。当前 Chassis3 PD 入口见训练计划。

本轮使用 `dust_controlled.usd`、MuJoCo 运行态 Chassis3、相同的 dust 控制器和 1 ms 物理步长。Isaac 闭环回放使用 Fabric、4 个物理线程、匹配的链轮阻尼和主轮摩擦。台阶前缘 X=1.50 m、高 0.20 m、宽 1.10 m、中心 Y=0.137 m，进深分别为 0.60 m 和 1.00 m。原有刚性 TPU 限位保留。

## 已核对的结果

- **刚体与关节。** 55 个刚体的总质量为 12.054 kg。逐体最大质量误差 0.023 mg，最大质心误差 6.3 nm，最大惯量张量相对误差约 0.000069%。52 条单自由度轴方向一致，静态锚点最大误差约 0.14 µm。USD 中六条闭链约束的静态锚点间隙不超过 5.4 nm。零重力、无碰撞时逐路施加 ±0.5 Nm、持续 8 ms，六路方向一致。双轮速度响应相差不到 0.01%，四路腿驱动的 Isaac 响应为 MuJoCo 的约 2.4 倍。四组腿传动的最大角差分别约为 Isaac 0、MuJoCo 0.51 mrad，说明两者约束柔顺性存在差异。正负脉冲数值见结果文件。
- **台阶前缘。** Isaac 首个有正法向冲量的主轮接触为左轮 3.894 s，右轮 3.914 s。MuJoCo 双轮均在 3.831 s。首个接触点高度都约 57–59 mm，法向约为世界 −X。Isaac 随后在 3.928 s 由导轮碰台面。逐点冲量取各接触对首个有载荷物理步中的一个接触点，采样和分配方式不同，适合定位接触事件。
- **触发门槛。** 在同发前进指令的 1 m 台阶上，Isaac 的速度不足累计满足 15 拍后自动触发。MuJoCo 触发窗口中估计速度仍约 1.66–1.79 m/s，目标 1.60 m/s，同时髋高很快低于 0.30 m。两个触发分支的计数都未满足门槛。两端抑制自动请求并在 4.047 s 同步注入一次，均完成上下阶。注入时 Isaac 根 X≈1.55 m，MuJoCo ≈1.62 m。
- **下阶。** 双轮触地以每侧实测竖向力 ≥8 N 持续 5 ms 的首拍定义。表中时间从脚本起点算起，俯仰取对应控制器观测。

| 20 cm 台阶 | 工况 | 双轮触地 | 触地俯仰 | 回到 Balance | 触地至 Balance |
|---|---|---:|---:|---:|---:|
| 0.60 m | Isaac 自动 | 5.700 s | +3.2° | 6.047 s | 347 ms |
| 0.60 m | MuJoCo 注入 | 4.859 s | −42.2° | 5.157 s | 298 ms |
| 1.00 m | Isaac 自动 | 6.039 s | +2.3° | 6.070 s | 31 ms |
| 1.00 m | MuJoCo 注入 | 5.699 s | +3.4° | 6.141 s | 442 ms |

- **跳跃。** 平地静止时在 3.001 s 发出请求，MuJoCo 在 4.130 s 回到 Balance。Isaac 从 3.200 s 进入推蹬，相同控制器要求双腿都达到 0.320 m 才结束推蹬，至 3.500 s 推蹬超时，下一拍进入 ActionFault。1 m 台面在 7.409 s 发请求，两边都失败。Isaac 仍卡在推蹬，MuJoCo 已进入空中收腿并在该阶段超时。
- **批量重置。** 用 Isaac Sim 无头 PhysX 对实际 USD 做重置检查。每环境 20 次，每次在重置后推进 8 个物理步并检查关节状态、根位姿有限性和根位移。吞吐包括批量写入、物理和检查，内存是进程峰值 RSS。这是物理重置检查，课程环境和策略还未接入。

| PhysX | 环境数 | 无效重置 | 环境步/秒 | 峰值 RSS |
|---|---:|---:|---:|---:|
| CPU | 1 | 0/20 | 336 | 5.00 GiB |
| CPU | 16 | 0/320 | 1328 | 5.08 GiB |
| CPU | 64 | 0/1280 | 1720 | 5.34 GiB |
| CPU | 256 | 0/5120 | 1327 | 6.52 GiB |
| GPU | 1 | 0/20 | 28 | 5.11 GiB |

## 复现

从仓库根目录执行。MuJoCo 环境需能加载项目的 `dust_mj_bridge` 原生模块。Isaac 闭环回放用 `DUST_TICK_PYTHONPATH` 给原生控制器子进程传依赖。

```bash
D=resources/isaac
I=/root/isaacsim/python.sh

python3 "$D/preflight/mujoco_reference.py" dust-wbr-sim /tmp/chassis3-reference.json
"$I" "$D/preflight/isaac_asset_audit.py" "$D/dust_sim/dust_controlled.usd" \
    /tmp/chassis3-reference.json /tmp/chassis3-asset-audit.json
"$I" "$D/preflight/reset_smoke.py" 1 /tmp/chassis3-pulse.json \
    --pulse-reference /tmp/chassis3-reference.json
for n in 1 16 64 256; do
    "$I" "$D/preflight/reset_smoke.py" "$n" "/tmp/chassis3-cpu-$n.json"
done
"$I" "$D/preflight/reset_smoke.py" 1 /tmp/chassis3-gpu-1.json --gpu

python3 "$D/traction/dust_sim_replay.py" capture dust-wbr-sim /tmp/chassis3-capture.json
python3 "$D/traction/dust_mujoco_climb.py" dust-wbr-sim /tmp/chassis3-mj \
    --step-depth 1 --steps 8000
"$I" "$D/traction/dust_sim_replay.py" replay "$D/dust_sim/dust_controlled.usd" \
    /tmp/chassis3-capture.json /tmp/chassis3-isaac.json --controller-repo dust-wbr-sim \
    --fabric --physics-workers 4 --matched-contacts --matched-step-material \
    --climb-test --step-depth 1 --steps 8000
python3 "$D/preflight/summarize_replay.py" /tmp/chassis3-compare.json \
    isaac=/tmp/chassis3-isaac.json mujoco=/tmp/chassis3-mj/mj_step_auto.json
```

同步请求使用 `--force-climb-at 4046`，两端在该次试验中抑制自动攀爬。MuJoCo 脚本会分别输出自动和注入记录。平地跳跃用 `--jump-at 3000`，MuJoCo 另加 `--flat`。台面停车跳跃用 `--jump-at 7408`，分别指定 Isaac 的 `--climb-stop-at 4.9` 和 MuJoCo 的 `--stop-at 4900`。

训练前仍需从匹配的完整构型做接触起步，定量校准摩擦、回弹和滚动衰减，并补齐稳态速度准入、多次地形通过率和 GPU 批量闭环验收。同步输入实验中两台机器人按各自轨迹接近前缘，完整根与关节状态尚未跨引擎同步。

## 接触参数复测

从相同名义构型执行 220 ms 的无控制器探针。下落高度 4 cm。滑移、滚动和撞阶初始前进速度为 0.50 m/s。

| 探针 | MuJoCo 双轮竖向力峰值 | Isaac 原配置 | Isaac 主轮顺应性 |
|---|---:|---:|---:|
| 下落 | 447 N | 921 N | 507 N |
| 滑移 | 198 N | 369 N | 234 N |
| 滚动 | 195 N | 352 N | — |
| 撞阶 | 444 N | 365 N | — |

主轮试验使用 `--tire-compliance 80000 180`。1.00 m 台面下阶在 6.366 s 回到 Balance，0.60 m 台面在 6.327 s 报 ActionFault，平地跳跃仍在推蹬阶段超时。这组参数作为可选实验保留，默认回放使用已验证的原配置。

平地跳跃推蹬期间，原 Isaac 配置的 TPU 每侧单步峰值法向冲量约 14.4 N·s，MuJoCo 约 5.3 N·s。冲量按各引擎接触报告计算。该差异将下一轮排查范围缩小到 TPU 接触与闭链求解，推蹬失败的因果关系仍需通过单变量复测确认。

额外腿部等效转动惯量将隔离脉冲的腿驱动响应误差降至约 6% 以内，仍出现平地推蹬超时，并使 0.60 m 下阶进入 ActionFault。250 rad/s 链轮柔顺性试验中，平地启动直接进入 ActionFault。两组配置均未纳入基线。

同发 0.25 前进指令时，7–8 s 的基座平均纵向速度为 MuJoCo 0.319 m/s、Isaac 0.341 m/s，差值 0.022 m/s。Isaac 日志末拍的控制器目标为 0.337 m/s。

GPU PhysX 的 16、64 环境分别完成 320、1280 次有效重置，实测约 869、1055 环境步/秒。单环境外部控制器进入 Balance。256 环境的初次运行出现碰撞配对缓冲区溢出，首轮重置数值因此不能作为验收依据。

将 GPU 聚合配对缓冲区增至 262144 后，256 环境复测完成 5120 次重置，无无效位姿，日志没有再出现配对溢出。测得约 7272 环境步/秒，进程峰值 RSS 约 6.70 GiB。该结果对应短步物理重置检查，GPU 多环境闭环吞吐仍待验收。

## 撞阶重复性与 TPU 单变量验证

撞阶脚本在 3.750 s、轮子接触阶面前记录状态。MuJoCo 写出原生积分状态，Isaac 写出根位姿、速度、全部可读关节位置和速度以及上一拍执行器扭矩。比较摘要保留每次快照的哈希。通过要求依次进入 Climb、Flight 并回到 Balance，终点位于台面后缘至少 0.25 m 处。每个工况从确定性启动重放相同输入。完整跨引擎状态恢复仍需单独解决。两端闭链自由度定义不同，当前同一引擎的台面变体可核对快照，跨引擎可核对物理量和控制序列。

TPU 平地跳跃实验仅过滤 Isaac 场景中两对 TPU 与限位面之间的碰撞。基线在 3.200 s 进入推蹬，在 3.501 s 报 ActionFault。起跳时或推蹬开始时关闭接触，开关前的逐步记录分别与基线完全一致。两次都将开关后的限位冲量降为零，分别在 3.279 s 和 3.275 s 进入收腿，随后进入空中阶段。两次至 4.800 s 均未返回 Balance。这个对照确认了当前刚性限位接触导致本工况的推蹬超时，落地恢复需独立验收。试验入口为 `--jump-at 3000 --disable-tpu-stops --tpu-filter-tick 3199`。

GPU 闭环测试入口使用 `reset_smoke.py 256 OUTPUT --gpu --controller-repo dust-wbr-sim`。一个原生工作进程为每个物理环境持有独立控制器。前 3 秒执行启动和平衡，随后向交错环境分别发送正负 0.25 前进指令，通过实时反馈逐步更新六路驱动。测得吞吐包含原生控制器、反馈转换、进程通讯和 GPU 物理步。

| 台面 | Isaac 自动请求 | MuJoCo 自动请求 | MuJoCo 注入请求 |
|---|---:|---:|---:|
| 0.60 m | 3/3 | 0/3 | 3/3 |
| 1.00 m | 3/3 | 0/3 | 3/3 |

每个引擎的六次自动试验在 3.750 s 的快照哈希各自一致。MuJoCo 的注入请求试验在同一时刻也与其自动试验一致。此时 MuJoCo 根 X 约 1.250 m，Isaac 约 1.110 m。通过率描述重复性，未覆盖初始状态扰动。

MuJoCo 此模型使用 67 个位置坐标、64 个速度坐标，膝关节具有显式铰链坐标。Isaac 的张量视图则提供 58 个关节坐标，并把膝关节作为闭环约束处理。逐坐标复制会漏掉闭链状态。跨引擎同态验收需要基于刚体位姿和速度映射、检查约束残差，再通过相同反馈历史预热控制器。

GPU 256 环境完成 4000 步闭环运行，256/256 进入并保持 Balance，无 ActionFault。最后 1 秒全部向指定方向行驶，最小和中位位移分别为 0.188 m 和 0.202 m。端到端吞吐为 2694 环境步/秒，日志未出现 PhysX 碰撞容量错误。
