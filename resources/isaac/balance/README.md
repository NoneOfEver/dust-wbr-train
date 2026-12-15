# chassis3 自由平衡与直行

MuJoCo 4.1.0 和 Isaac Sim 5.1.0 从各自的名义零关节姿态、零速度和相同基座高度出发，仿真及控制步长均为 2 ms。四路腿电机沿用原位置 PD，Kp 为 55 N·m/rad，Kd 为 3 N·m·s/rad，限幅 ±45 N·m。

轮控制器使用基座俯仰、IMU 等效的世界角速度，以及左右轮轴中点的世界 X 位移差分。俯仰、俯仰角速度、速度误差和速度积分控制两轮的共同牵引，航向误差生成小幅差动。轮轴反馈速度的一阶滤波系数为 0.14。参考俯仰为 −0.162 rad，轮扭矩限幅 ±6 N·m。两边使用同一套参数。MuJoCo 侧用于初步选参，Isaac Sim 使用同一套最终参数完成验证。所有逐步记录的外加俯仰力矩均为零。

工况一持续 10 秒，速度指令始终为零。工况二总长 11 秒，先自由稳姿 3 秒，随后用 0.8 秒将指令从零升到 +0.25 m/s，从第 7 秒开始用 0.8 秒降到零。巡航平均速度在 4.4–7 秒计算，刹停后速度取最后一秒的绝对均值。

Isaac Sim 的 TPU 限位采用固定在大腿上的刚性碰撞体，仅保留原定的两组 TPU—小腿接触对。MuJoCo 使用原始刚体网格和原有接触求解参数。试验没有添加 TPU 顺应材料。平衡状态使用仿真真值，数值只覆盖名义起步和平地速度工况。

## 复现

在 `resources/isaac/traction` 目录执行以下命令。用本机的 Isaac Sim Python 启动器路径替换示例路径。

```bash
python3 chassis3_traction_mj.py ../.. /tmp/chassis3_balance --balance
/root/isaacsim/python.sh chassis3_traction_isaac.py ../.. /tmp/chassis3_balance --balance
python3 chassis3_balance_report.py /tmp/chassis3_balance ../balance/results.json --plot ../balance/comparison.png
```

`traces.zip` 保存每步的电机扭矩、基座位姿和轮地、小腿与 TPU 冲量。

## 已测结果

| 指标 | MuJoCo | Isaac Sim |
|---|---:|---:|
| 10 s 自由站立，最后 1 s 平均绝对轮轴速度 | 2.48 mm/s | 0.05 mm/s |
| 第 3–10 s 站立基座纵向位移 | −32.5 mm | −0.8 mm |
| +0.25 m/s 指令下的平均巡航速度 | 0.2566 m/s | 0.2616 m/s |
| 第 3 秒起至工况结束的基座纵向位移 | 0.991 m | 1.025 m |
| 速度试验全过程最大横向偏移 | 0.31 mm | 3.19 mm |
| 停车后最后 1 s 平均绝对轮轴速度 | 7.35 mm/s | 5.35 mm/s |

四次试验均完成。起步找平时存在约 0.42 m/s 的短暂轮轴速度峰值，之后车体收敛到约 −9.4° 俯仰。四次试验的小腿地面冲量和其他非轮碰撞体地面冲量均为零，轮扭矩峰值为 1.296 N·m。TPU 只在名义起步的前 40 ms（MuJoCo）和前 28 ms（Isaac Sim）报告法向冲量。巡航过程没有检测到 TPU 承载。
