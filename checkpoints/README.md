# Infantry v0.1 训练检查点

| 检查点 | 观测维数 | 阶段 |
| --- | ---: | --- |
| `flat-model_57.pt` | 24 | 原始 flat 跟速基线 |
| `wheelbipe-hip-theta-model_750.pt` | 24 | 加入轮轴到髋轴 θ 的姿态训练阶段。直行指令下会持续偏航 |
| `wheelbipe-motion-model_19.pt` | 27 | 加入偏航角速度与腿长指令后的第一阶段短训。前进与零速尚未通过验收 |

评估使用 `--spatial-isolation --physics-dt-ms 2 --observe-forward-speed`。评估 27 维检查点时另加 `--motion-commands`。
