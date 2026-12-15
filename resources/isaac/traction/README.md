# chassis3 双轮直行对照

## 试验设置

MuJoCo 4.1.0 和 Isaac Sim 5.1 使用同一份控制代码、2 ms 步长和名义零角度。四路腿电机使用位置 PD，Kp 为 55 N·m/rad，Kd 为 3 N·m·s/rad，限幅 ±45 N·m。单靠该腿部控制、轮电机零扭矩时，两边都低位着地，俯仰约 39°。

为了在同一姿态下测量轮地牵引，隔离试验仅在基座施加世界 Y 轴俯仰力矩。支撑不施加平移力，也不改变重力。静置 0.6 s 后，参考基座高度分别为 212.9 mm 和 212.4 mm，俯仰为 1.44° 和 1.46°。随后轮扭矩在 100 ms 内从零升至左 −1、右 +1 N·m，继续积分至驱动阶段 600 ms。支撑是诊断用的，尚未验证自由轮腿平衡控制。

开环复跑从名义姿态、零速度开始，无腿部控制和俯仰支撑，双轮扭矩从首步直接施加，共 500 ms。Isaac Sim 本次显式重置关节和基座状态，因此开环结果与前一轮默认重置记录略有差异。统计时间从记录到的首个样本算起。

## 观察结果

| 工况 | MuJoCo 基座 X 位移 | Isaac Sim 基座 X 位移 |
|---|---:|---:|
| 腿部 PD + 俯仰支撑，正向轮扭矩 | +429.8 mm | +426.3 mm |
| 从稳态撤销俯仰支撑，保留腿部 PD | +252.8 mm | +266.7 mm |
| 原始开环双轮输入 | −9.4 mm | −113.4 mm |
| 开环关闭两组 TPU 接触 | +8.5 mm | −111.3 mm |
| 开环使用实验性 PhysX 软接触材料 | — | −81.9 mm |

稳姿正向工况的轮地纵向冲量分别为 +18.67 和 +18.57 N·s，驱动阶段没有非车轮地面冲量。Isaac Sim 的报告冲量与质心动量变化约 18.54 N·s 相符。关闭 TPU，或在 PhysX 的两片 TPU 上使用 50 kN/m、120 N·s/m 的实验性顺应材料，对该工况的位移影响小于 0.1 mm。

原始开环中，Isaac Sim 的轮地纵向冲量先累积到 +2.79 N·s。约 130 ms 出现明显的小腿触地载荷，150 ms 后车轮没有再提供可观的地面纵向冲量。150–200 ms 内小腿沿 −X 的冲量约为 −6.76 N·s，Isaac Sim 质心速度从 150 ms 的 +0.20 m/s 变成 180 ms 的 −0.33 m/s。MuJoCo 也受反向冲击，但在 200–300 ms，非轮碰撞体合计提供 +5.17 N·s 的恢复冲量，Isaac Sim 同期仍为 −1.10 N·s。

半秒时 Isaac Sim 的轮轴中点仍前移约 121 mm，基座后移约 113 mm，整机质心后移约 88 mm。按各接触冲量的发生时间积分，非轮接地对质心位移的贡献约为 Isaac Sim −185 mm、MuJoCo −95 mm，可解释约 90 mm 的后退差异。轮地冲量对两边质心位移的贡献都为正，分别约 +97 和 +113 mm。

MuJoCo 和 PhysX 报告的 TPU 接触瞬态有差异，关闭 TPU 后 Isaac Sim 的开环后退仍然存在。实验性软化让开环少退约 31 mm，接触材料参数尚未按 MuJoCo 的 solref/solimp 标定。报告中的 TPU 累计量用于观察各自求解器的接触时序，不能直接视为同一刚度测量。

## 复现

从此目录运行，输出目录可自行指定。MuJoCo 脚本需要 NumPy 和 MuJoCo，绘图另需 Matplotlib。

```bash
python3 chassis3_traction_mj.py ../.. /tmp/chassis3_traces
/root/isaacsim/python.sh chassis3_traction_isaac.py ../.. /tmp/chassis3_traces
python3 chassis3_traction_analyze.py /tmp/chassis3_traces results.json --plot comparison.png
```

`traces.zip` 包含每 2 ms 的位姿、速度、扭矩和接触冲量。轮地冲量含 PhysX 完整报告的摩擦锚点冲量。表格对应 `results.json`。所有材料和接触开关只应用于试验场景。
