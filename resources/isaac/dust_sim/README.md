# dust-wbr-sim 到 Isaac Sim 的平地力矩回放

其中依赖 dust-wbr-sim 的命令用于复现历史实验，需要另行准备原控制器源码与运行环境。当前 Chassis3 PD 入口见训练计划。

本次基准使用 `dust-wbr-sim` 提交 `976fbfc163d78f57bb9074bf3b793a7b4f8df816`、`dust-control` 提交 `ab3bf491800caba091f0590f52c3667ca98a59fa`、MuJoCo 4.0.1 与 Isaac Sim 5.1。MuJoCo 调用仓库的 `adapter.Simulation.step` 和正式 C++ 控制器，记录从落地初始化开始的 1 ms 真实执行器指令。从第 3 秒起给 MuJoCo 控制器 +0.25 前进输入。

Isaac 候选资产来自仓库运行态模型，保留旋转 180° 的车头、质心配平、CAD 凸包和圆柱被动轮。导入后恢复机械闭环与链轮传动；按完整碰撞体路径生成过滤列表，以保留重复使用同一网格的碰撞体。回放读入相同初始姿态、六路实际扭矩，以及左右各 300 N 的气弹簧力。Isaac 当前以开环回放这些指令，MuJoCo 才运行完整的传感器反馈与控制状态机。

匹配试验在 Isaac 场景中将主轮摩擦设置为 1.2，并以 `-0.2 × 关节角速度(rad/s)` 显式计算四路链轮阻尼，同时关闭导入的对应 USD drive 阻尼。基础候选 USD 可独立打开，这些试验参数由回放脚本应用。参考仓库的 21 项契约测试在匹配的 MuJoCo 4.0.1 环境中通过。

## 复现

以下从训练仓库根目录运行。需将 `PYTHONPATH` 指向已构建的 `dust_sim_control` 和 MuJoCo 4.0.1 环境。

```bash
T=resources/isaac/traction
python3 "$T/export_dust_profile.py" dust-wbr-sim /tmp/dust_profile/robot.xml
/root/isaacsim/python.sh resources/isaac/build_candidate.py /tmp/dust_profile/robot.usd --mjcf /tmp/dust_profile/robot.xml
python3 "$T/dust_sim_replay.py" capture dust-wbr-sim /tmp/dust_profile/capture.json
/root/isaacsim/python.sh "$T/dust_sim_replay.py" replay /tmp/dust_profile/robot.usd /tmp/dust_profile/capture.json /tmp/dust_profile/replay.json
/root/isaacsim/python.sh "$T/dust_sim_replay.py" replay /tmp/dust_profile/robot.usd /tmp/dust_profile/capture.json /tmp/dust_profile/replay_matched_full.json --matched-contacts
/root/isaacsim/python.sh "$T/dust_sim_replay.py" replay /tmp/dust_profile/robot.usd /tmp/dust_profile/capture.json /tmp/dust_profile/replay_damping_only.json --damping-only --steps 1300
python3 "$T/dust_replay_report.py" /tmp/dust_profile/capture.json /tmp/dust_profile/results.json /tmp/dust_profile/replay*.json
```

## 回放结果

MuJoCo 首路非零电机输出在 331 ms，进入 Balance 在 1.288 s。按基座位置的欧氏距离比较：

| 回放 | 首次超过 10 mm | 330 ms 误差 | 1.3 s 误差与姿态差 |
|---|---:|---:|---:|
| 基础导入 | 177 ms | 47.3 mm | 252.0 mm、163.6° |
| 显式链轮阻尼 | 275 ms | 12.2 mm | 169.8 mm、10.1° |
| 显式链轮阻尼 + 主轮摩擦 | 277 ms | 7.2 mm | 142.0 mm、9.6° |

全程匹配参数的开环回放到 4 s 时位置差达到 870.5 mm、姿态差为 4.9°。早期误差改善主要来自阻尼；后续不能用同一批开环扭矩等价验证闭环控制。完整数据保存在 `results.json` 和 `replay_traces.zip`。尚需在 PhysX 侧接入真实控制器反馈，特别是六路电机坐标、IMU 比力与启动状态机，并使用相同指令对照闭环轨迹。

## 同一 Controller::Tick 的闭环对照

Isaac Sim 5.1 的 Python 3.11 进程每 1 ms 将六路关节角、角速度、上一拍的理想执行器力矩以及九维 IMU 样本发给 Python 3.12 控制器进程。IMU 使用正式 CAD 安装点，包含安装点速度差分得到的比力。关节编码器坐标变换、30 ms 落地等待、使能握手、回正、保护逻辑和输出限幅均走 `dust-wbr-sim/adapter.py`，C++ 控制器库与 MuJoCo 基准相同。使用 MuJoCo 原始反馈对外部入口做了 4000 拍等价检查，状态与六路力矩逐拍一致。

Isaac Sim 于 1.260 s 进入 Balance，MuJoCo 于 1.288 s 进入。两边在 3 s 时收到相同的 +0.25 前进输入，直到 4 s 均保持 Balance。前进段 X 位移分别为 Isaac Sim +192.1 mm 与 MuJoCo +171.6 mm，差 20.5 mm。基座终点三维位置差由同参数开环的 870.5 mm 降到闭环的 110.7 mm，减少约 87%。在前进指令前，Isaac Sim 已比 MuJoCo 落后约 131 mm（世界 X），说明终点位置差有相当部分来自回正阶段。

从训练仓库根目录执行，`DUST_TICK_PYTHONPATH` 只供控制器子进程使用，应包含 Python 3.12 的桥接扩展与 MuJoCo 依赖。Isaac 的 Python 环境应保留自身依赖。

```bash
T=resources/isaac/traction
DUST_TICK_PYTHONPATH=/path/to/controller-build:/path/to/python312-deps \
 /root/isaacsim/python.sh "$T/dust_sim_replay.py" replay \
 /tmp/dust_profile/robot.usd /tmp/dust_profile/capture.json /tmp/dust_profile/closed.json \
 --matched-contacts --controller-repo dust-wbr-sim --controller-python /usr/bin/python3
python3 "$T/dust_closed_report.py" /tmp/dust_profile/capture.json /tmp/dust_profile/closed.json \
 /tmp/dust_profile/replay_matched_full.json /tmp/dust_profile/closed_loop_results.json
```

闭环指标见 `closed_loop_results.json`，三组 1 ms 轨迹及 Isaac 的 IMU 和六路扭矩见 `closed_loop_traces.zip`。本轮只验证平地起步、回正和一秒前进。
