# chassis3 扰动与台阶对照

两端使用同一套已验证的四路腿部 PD、双轮平衡参数和 2 ms 控制步长。Isaac Sim 使用固定在大腿上的刚性 TPU 碰撞体，MuJoCo 沿用刚体网格与参考接触参数。所有试验的外加俯仰支撑力矩均为零。

- 扰动试验在零速站立 3 s 后对基座施加世界 +X 方向 10 N，持续 100 ms，总冲量为 1 N·s。恢复要求轮轴速度绝对值 ≤0.04 m/s，并且俯仰距扰动前平均值 ≤2°，连续保持 250 ms。
- 台阶在 X=0.65 m 处起坡，宽 1.10 m，进深 0.60 m，分别设置 2、5、20 cm 高。从第 3 秒起将速度指令在 0.8 秒内升到 +0.25 m/s，记录到第 7 秒。跨阶判据要求两个轮轴都越过边缘一个轮半径，并达到台阶顶面加近似轮半径的高度。
- 冲量从首次障碍接触计至试验结束。小腿撞台阶使用接触法向冲量，小腿触平地使用竖向冲量。TPU 统计排除起步阶段，另记录最大连续 10 ms 累积量。地面摩擦的计算仍由各后端求解器处理。

在 `isaac/traction` 目录复现：

```bash
python3 chassis3_traction_mj.py ../.. /tmp/chassis3_challenge --challenge
/root/isaacsim/python.sh chassis3_traction_isaac.py ../.. /tmp/chassis3_challenge --challenge
python3 chassis3_challenge_report.py /tmp/chassis3_challenge ../challenges/results.json
```

## 本轮结果

1 N·s 推扰释放后，MuJoCo 在 262 ms、Isaac Sim 在 280 ms 进入恢复范围，最大俯仰偏差均约 1.78°。两端均没有小腿触地。三种台阶在 7 秒试验窗口内均未达双轮跨阶判据。

| 台阶 | 小腿撞阶冲量，MuJoCo / Isaac Sim | 小腿触地冲量，MuJoCo / Isaac Sim | 碰撞后峰值俯仰偏差 |
|---|---:|---:|---:|
| 2 cm | 22.89 / 14.54 N·s | 0.01 / 21.67 N·s | 36.9° / 42.8° |
| 5 cm | 28.88 / 38.42 N·s | 11.34 / 8.60 N·s | 21.7° / 21.3° |
| 20 cm | 0 / 0 N·s | 0 / 0 N·s | 7.3° / 8.2° |

20 cm 工况中，两轮轴中较靠后的一只最远到达 X=0.430 / 0.437 m，台阶边缘为 X=0.65 m。扰动和台阶事件后均未报告 TPU 法向冲量。本轮载荷没有触发 TPU 限位，因而未测出两端刚性限位的峰值冲击差。

完整指标见 `results.json`，八组 2 ms 逐步记录见 `traces.zip`。
