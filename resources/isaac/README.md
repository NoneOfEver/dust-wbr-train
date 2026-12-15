# chassis3 的 Isaac Sim 单机对照

使用本机 Isaac Sim 5.1.0 和 MuJoCo 4.1.0。两边以 2 ms 步长运行同样的八组半秒输入，包括零扭矩落地、六路各施加 +1 N·m，以及左右轮施加 −1/+1 N·m。每组重置后开始记录。Isaac Sim 的 `World.reset()` 会预步进，所以 JSON 中同时记录了试验开始时的实际基座位置。

## 导入与碰撞定位

原始 MJCF 的 `MJCFCreateAsset` 报 `basic_string::_M_construct null not valid`。将 site 形式的闭环连接改成 body/anchor 后，即使只保留这些闭环、去掉四条传动等式，仍报 `Used null prim`。移除等式约束后导入器可转换开链模型。

开链模型开启自碰撞时，零扭矩探针第一步的最大关节速度约为 658 rad/s，并在早期多试验运行中出现无效位姿及 PhysX 崩溃。关掉 articulation 自碰撞后，同一落地探针完成了 250 步。原 MJCF 的 778 个碰撞几何都使用 `contype=2`、`conaffinity=1`，这组掩码允许机器人与参考地面接触。机器人内部的两组 TPU 接触由显式碰撞对单独指定。

候选 USD 保留 778 个碰撞几何，使用碰撞组恢复两组自接触。4 组双锚点机械闭环转换为转轴，2 个单锚点转换为球铰，4 组链轮使用同向 1∶1 mimic 约束。PhysX 会过滤 articulation 的父子连杆接触。候选 USD 通过第四连杆转轴把小腿接入关节树，将膝关节作为树外闭环约束，并移除了这两对连杆的导入过滤关系。六路驱动仍可按原始关节名绑定，两个膝角需从对应连杆的相对位姿取得。mimic 驱动与从动轴采用 ±36,000° 的宽限位，以满足 PhysX 对 mimic 转轴的要求。

## 本地复现

在这个目录运行，按本机安装路径设置 Isaac Sim 的 Python 启动器。

```bash
python3 mujoco_baseline.py > mujoco_baseline.json
/root/isaacsim/python.sh build_candidate.py chassis3_candidate.usd
/root/isaacsim/python.sh isaac_comparison.py chassis3_candidate.usd ../chassis3_robot.xml mujoco_baseline.json isaac_comparison.json
```

生成脚本使用临时目录导入网格，原始交接包可继续用 `SHA256SUMS.txt` 校验。候选 USD 用于单机验证。TPU 软接触的刚度和阻尼、训练用扭矩限幅及并行重置仍需验证。当前试验使用无回弹、摩擦系数 1 的 PhysX 平地。

## 已测结果

八组试验全部跑满 250 步。每组都记录到左右轮接触地面，自接触报告只包含预期的两组 TPU 与小腿板。10 对原始闭环锚点的最大间距为 0.488 mm，四组传动的最大角度差为 0.178 mrad。

| 工况 | MuJoCo 末端基座 X / Z | Isaac Sim 末端基座 X / Z |
|---|---|---|
| 零扭矩落地 | +102.6 / 104.1 mm | +109.0 / 100.7 mm |
| 左右轮 −1/+1 N·m | −9.4 / 50.4 mm | −125.3 / 68.2 mm |

双轮扭矩输入后，Isaac Sim 第一采样点的轮轴角速度为左 −4.32 rad/s、右 +3.01 rad/s。两端在这组开环工况下都倒向低位，行进轨迹仍有明显差异。数据见 `mujoco_baseline.json` 和 `isaac_comparison.json`。
