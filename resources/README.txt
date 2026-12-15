底盘 3 仿真交接包

先选入口

  Isaac Sim / Isaac Lab：导入 chassis3_robot.xml，转成 USD 后再配置训练。
  MuJoCo：打开 chassis3_mujoco_scene.xml，可直接查看现有地面、灯光和 20 cm 台阶。
  两份 XML 均从相对路径 meshes/ 加载网格。移动或压缩时请保留整个目录结构。

机器人 XML 使用浮动基座，根位姿的默认位置是原点。若在平地复现当前 MuJoCo
场景的起始姿态，可将机器人基座初始位置设置为 (0, 0, 0.2535856213547) m。
训练环境的地形和灯光由目标环境提供。以世界 +Z 为上，参考场景的台阶在 +X。
向世界 +X 驱动时，在已核实的 MuJoCo 轴向下，轮扭矩取左负、右正。

控制通道

  MuJoCo ctrl[0]  left_front_drive_motor   -> left_front_drive    ±45 N·m
  MuJoCo ctrl[1]  left_rear_drive_motor    -> left_rear_drive     ±45 N·m
  MuJoCo ctrl[2]  right_front_drive_motor  -> right_front_drive   ±45 N·m
  MuJoCo ctrl[3]  right_rear_drive_motor   -> right_rear_drive    ±45 N·m
  MuJoCo ctrl[4]  left_wheel_motor         -> left_wheel_spin     ±6 N·m
  MuJoCo ctrl[5]  right_wheel_motor        -> right_wheel_spin    ±6 N·m

Isaac Lab 用关节名解析目标后端的控制索引。上表索引只表示 MuJoCo 的通道顺序。
轮电机通道接收轮轴输出扭矩，模型内的 gear 为 1。实际 M3508 减速比在控制代码中
计算一次。两侧前链轮带大腿、后链轮带一级连杆，均为 1∶1 同向传动。

导入后再验收

  1. 确认根为浮动，按关节名对照轴向，并逐个试动六路电机。
  2. 确认 6 个独立机械闭环保持闭合，4 组链轮传动仍为 1∶1，并核对扭矩限幅。
  3. 左右 TPU 分别与同侧小腿板接触，按目标后端复核碰撞过滤和软接触响应。
     当前 MuJoCo 模型未设置膝关节角度限位。solref、solimp 是 MuJoCo 参数。
  4. 验收单机器人后，再测试少量并行环境，最后扩大训练规模。

model_manifest.json 列出控制映射、各闭环的连接、各传动约束和 TPU 接触。
geom_names.tsv 将机器人 XML 的 ASCII 几何名映射到参考场景原有名称。
机器人模型仍共享网格、碰撞几何和约束，几何名称及引用已成对更新以便 USD 导入。

已用 MuJoCo 4.0.1 加载交接包内的两份 XML，核对全部网格和碰撞引用，
并验证六路单电机试动结果一致。参考场景另确认了两只主轮率先接触地面。
本包未包含 USD、Isaac Lab 训练代码或目标后端的实测结果。
SHA256SUMS.txt 用于打包和复制完成后核对文件是否齐全。
