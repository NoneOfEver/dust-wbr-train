# 算力平台宣传片完整剧本、零 AI 操作命令与环境部署全指南

> **宣传核心**：在算力平台上仅租用 **1 张 RTX 4090 (24 GB)**，从拉取轻量级 **`CUDA 12.8 + toolkit`** 镜像开始，零 AI 辅助、纯命令行开箱跑通 CoRL 2026 前沿算法 **SuperMimic 可微世界模型强化学习（Differentiable World Model RL + SHAC/BPTT）**；在 12.05 kg 闭链四连杆轮腿机器人（Dust Infantry v0.1）上实现**平地疾走 + 原地 360° 旋转 + 全行程丝滑升降**，并在经典纯黑天空 + 棋盘格 MuJoCo 窗口中实时可视化**半透明荧光蓝世界模型推演影子**，最后同卡实测对比传统无模型 PPO 算法。
>
> **建议成片时长**：90–120 秒（实操录屏约 15 分钟，训练阶段后期用 4×–8× 加速剪辑即可）。

---

## 一、从零部署全细节（面向全新 `CUDA 12.8 + toolkit` 镜像）

### 1.1 推荐平台配置与镜像选择
| 配置项 | 推荐值 | 说明 |
| --- | --- | --- |
| GPU 规格 | `1× NVIDIA GeForce RTX 4090 (24 GB)` | 满血训练显存峰值 ~13.3 GB，GPU 利用率可达 **100%** |
| 基础镜像 | **`CUDA 12.8 及 toolkit`**（Ubuntu 22.04 / 24.04） | 镜像轻量、拉取快，兼容 `PyTorch 2.6+` 与 `mujoco_warp` |
| 持久化数据盘 | 挂载至 `/root/gpufree-data`（建议 ≥ 30 GB） | 存放 `uv` 缓存与虚拟环境，避免占满系统根分区 |
| 桌面环境 | 平台自带 Web 桌面（如 Selkies / VNC，`DISPLAY=:20`） | 用于直接弹出硬件 OpenGL 加速的 MuJoCo 实时窗口 |

### 1.2 已验证的精确软件栈版本
本仓库与宣传片指标均在以下版本组合上完整实测通过：
- **CUDA Driver / Toolkit**：Driver `580.126` / CUDA `12.8+`
- **Python**：`3.12`（由 `uv` 自动管理）
- **核心包版本**：
  - `torch == 2.16.0`（支持 `torch>=2.6.0` CUDA 12.6/12.8）
  - `mjlab == 1.6.1`
  - `mujoco == 3.11.0`
  - `mujoco-warp == 3.11.0`
  - `warp-lang == 1.20.1`
  - `rsl-rl-lib == 5.4.2`（仅用于第六幕同卡对比 PPO）
  - `glfw == 2.11.1`、`imageio == 2.39.0`、`pillow == 13.0.0`

### 1.3 网络代理与国内镜像源配置（网络环境不佳时）
如果新实例直连 GitHub / PyPI 较慢，可按当前终端环境配置国内源或本地代理：

```bash
# （可选）若平台提供本地代理端口（如当前环境 17890），可按需启用：
export http_proxy=http://127.0.0.1:17890
export https_proxy=http://127.0.0.1:17890
export all_proxy=http://127.0.0.1:17890
export no_proxy=localhost,127.0.0.1,::1

# 国内 PyPI / uv 加速源（上海交大 / 阿里云）
export UV_DEFAULT_INDEX=https://mirror.sjtu.edu.cn/pypi/web/simple
```

### 1.4 一步到位安装命令（推荐录屏使用）
进入 Web 桌面终端后，拉取代码并执行一键安装脚本 [setup_env.sh](mjlab_infantry/scripts/setup_env.sh)：

```bash
# 1. 拉取仓库（若已在本地可跳过）
cd /root
git clone https://github.com/NoneOfEver/dust-wbr-train.git
cd /root/dust-wbr-train/mjlab_infantry

# 2. 一键安装系统 OpenGL/GLFW 依赖 + uv + Python 3.12 + mjlab + mujoco_warp + 本地包
bash scripts/setup_env.sh
```

### 1.5 手动拆解安装细节（备查 / 排错参考）
`scripts/setup_env.sh` 内部依次完成了以下 5 个关键步骤，若需手动排查可逐条核对：

1. **安装系统 OpenGL / GLFW 动态库**（全新精简 `CUDA 12.8` 镜像常缺此库，不装无法弹 MuJoCo 窗口）：
   ```bash
   apt-get update && apt-get install -y libgl1 libglfw3 git curl
   ```
2. **安装高速包管理器 `uv` 并将大文件缓存放到数据盘**：
   ```bash
   export DATA_ROOT=/root/gpufree-data
   mkdir -p "$DATA_ROOT/bin" "$DATA_ROOT/uv-cache" "$DATA_ROOT/tmp"
   export PATH="$DATA_ROOT/bin:$PATH"
   export UV_CACHE_DIR="$DATA_ROOT/uv-cache"
   export TMPDIR="$DATA_ROOT/tmp"
   curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$DATA_ROOT/bin" sh
   ```
3. **创建 Python 3.12 虚拟环境并安装 `mjlab` + `mujoco_warp` + `torch`**：
   ```bash
   uv venv --python 3.12 "$DATA_ROOT/mjlab-venv"
   uv pip install --python "$DATA_ROOT/mjlab-venv/bin/python" \
     --extra-index-url https://mirrors.aliyun.com/pypi/simple \
     --extra-index-url https://pypi.nvidia.com/ \
     --index-strategy unsafe-best-match \
     "torch>=2.6.0" "mjlab" "glfw" "imageio[ffmpeg]" "pillow"
   ```
4. **以可编辑模式安装本仓库 `mjlab_infantry` 包**：
   ```bash
   uv pip install --python "$DATA_ROOT/mjlab-venv/bin/python" --no-deps -e /root/dust-wbr-train/mjlab_infantry
   ```
5. **PyTorch 2.16+ 兼容垫片（重要！）**：
   PyTorch 2.16 移除了已废弃的 `torch.jit.script`，而上游 `mjlab` 部分数学工具仍带该装饰器。`setup_env.sh` 会自动在 `site-packages/` 写入 `_torch_jit_compat.py` 与 `_torch_jit_compat.pth` 透明兼容，无需改上游源码。

### 1.6 桌面弹窗与 OpenGL 渲染检查
录屏前确认当前 Web 桌面对应的 `DISPLAY` 编号（通常为 `:20` 或 `:0`）：
```bash
echo "当前 DISPLAY=$DISPLAY"
ls -la /tmp/.X11-unix/
# 若 DISPLAY 为空且存在 /tmp/.X11-unix/X20，则手动导出：
export DISPLAY=:20
export MUJOCO_GL=glfw
```
> **为什么强制用 `MUJOCO_GL=glfw`？** 在容器环境中 `MUJOCO_GL=egl` 容易回退到软件 Mesa 渲染（约 2000 ms/帧），而通过 Web 桌面的 `DISPLAY=:20` + `MUJOCO_GL=glfw` 可直接调用 RTX 4090 硬件 OpenGL（仅 **10 ms/帧**，丝滑 50–100 FPS）。

---

## 二、录屏前 30 秒准备工作（画面清爽无穿帮）

1. **终端美化**：将终端字号调至 **14–16 pt**，选用深色高对比主题，提前 `clear` 清空杂乱历史。
2. **预设便捷变量**（在录制用的两个终端里提前敲好，录屏时命令极简）：
   ```bash
   export PY=/root/gpufree-data/mjlab-venv/bin/python
   export DISPLAY=:20
   export MUJOCO_GL=glfw
   cd /root/dust-wbr-train/mjlab_infantry
   ```
3. **双终端分屏布局**：
   - **左屏**：执行环境体检、训练、验收与 PPO 对比脚本；
   - **右屏**：运行 `watch -n 1 nvidia-smi`，在训练阶段实时展示 **RTX 4090 利用率冲顶 100%**。
4. **预置已训练权重说明**：仓库 `checkpoints/supermimic_promo/` 内已随代码附带训好的丝滑版 SuperMimic 权重（`supermimic_flat_smooth.pt`）与同任务 PPO 基准权重（`ppo_flat_mjlab_799.pt`）。即使在全新容器上跳过完整 8 分钟训练，第四、五、六幕的所有指令也能**直接无缝运行**！

---

## 三、六幕宣传片完整分镜剧本 & 零 AI 操作指令

### 第一幕：平台选卡 & 拉取镜像（成片 ~12 秒）
- **画面内容**：浏览器打开算力平台网页控制台。
- **操作步骤**：
  1. 点击「创建实例 / 租用算力」，选中 **1× NVIDIA RTX 4090 (24 GB)**。
  2. 在镜像市场搜索并选择 **`CUDA 12.8 及 toolkit`**，挂载持久化数据盘 `/root/gpufree-data`。
  3. 点击「立即创建」→ 等待实例状态变为「运行中」→ 点击进入 **Web 桌面 / 终端**。
- **建议字幕 / 旁白**：
  > “传统具身智能强化学习动辄百卡集群跑一周；今天在【平台名】，我们只开 **1 张 RTX 4090**，直接拉取轻量级 `CUDA 12.8` 镜像开箱实战。”

---

### 第二幕：搭建环境 & 硬件吞吐体检（成片 ~15 秒）
- **画面内容**：单终端全屏，展示极速环境就绪与 GPU 物理引擎校验通过。
- **操作指令（依次输入）**：
  ```bash
  # 1. 确认 RTX 4090 硬件就绪
  nvidia-smi

  # 2. 进入项目目录并执行一键环境部署（若已挂载缓存盘，数秒完成）
  cd /root/dust-wbr-train/mjlab_infantry
  bash scripts/setup_env.sh

  # 3. 校验 Dust Infantry 闭链轮腿任务注册与 GPU 物理仿真吞吐
  $PY scripts/verify_env.py
  ```
- **剪辑特写点**：
  - `NVIDIA GeForce RTX 4090 | 24564 MiB`
  - 末尾输出：`ALL MJLAB VERIFICATION & BENCHMARKS PASSED!`

---

### 第三幕：启动 SuperMimic 可微世界模型满血训练（成片 ~20 秒，后期快进剪辑）
- **画面内容**：**左右分屏**——右侧实时监控 GPU 100% 满载，左侧滚动打印 SuperMimic 训练日志。
- **右屏先输入**：
  ```bash
  watch -n 1 nvidia-smi
  ```
- **左屏输入（单卡满血配置：2048 真实并行环境 + 16384 并行想象推演 + BF16 Tensor Core + 腿部低通平滑）**：
  ```bash
  cd /root/dust-wbr-train/mjlab_infantry
  PYTHONUNBUFFERED=1 $PY scripts/train_supermimic_flat.py \
    --num-envs 2048 \
    --buffer-steps 256 \
    --max-iters 240 \
    --warmup-iters 4 \
    --collect-steps 16 \
    --wm-seq-len 8 \
    --wm-batch-size 4096 \
    --wm-updates 16 \
    --wm-warmup-updates 200 \
    --imag-batch-size 16384 \
    --imag-horizon-start 16 \
    --imag-horizon-max 28 \
    --leg-ema-alpha 0.28 \
    --amp \
    --snapshot-iters 6 15 45 110 180 240 \
    --output-dir logs/supermimic_flat/run_smooth_4090
  ```
- **录屏与剪辑技巧**：
  - **前 35 秒用 1× 原速录**：让观众肉眼见证右屏 `GPU-Util` 飙至 **`100%`**，左屏仅 **29.9 秒（Iter 15）** 时 `EVAL: survive=100.0%`（不到半分钟直接站稳不倒！），同时想象推演吞吐冲上 **`700k–834k steps/s`**！
  - **后段用 6×–8× 快进**展示一路收敛至 `Iter 240 (8.3 min)`，累计完成 **4.14 亿步**可微世界模型推演（或录完前 1 分钟演示后直接衔接第四幕）。
- **建议字幕 / 旁白**：
  > “RTX 4090 瞬间吃满 **100% 算力**！依托可微世界模型与解析梯度 BPTT，单卡每秒推演 **83 万步**——不到 **30 秒**机器人就学会 100% 稳定站立，8 分钟在脑内完成 **4.14 亿步**训练！”

---

### 第四幕：一键自动化验收成功（成片 ~15 秒）
- **画面内容**：切回单终端，运行一键验收脚本，屏幕输出带绿色 `[PASS]` 标记的 8 工况完整报表。
- **操作指令**：
  ```bash
  cd /root/dust-wbr-train/mjlab_infantry
  $PY scripts/eval_and_compare_ppo.py --mode eval
  ```
  *(注：若要验收你刚新训的指定目录，可加 `--sm-ckpt logs/supermimic_flat/run_smooth_4090/model_final.pt`。)*
- **画面停顿 3–4 秒给特写（实测真实数据）**：
  - **8/8 标准工况全部 `[PASS]`**：低姿/高姿站立、平地前进/后退、顺/逆时针原地 360° 旋转、低姿/高姿疾走；
  - **真实物理控制精度**：存活率 **`100.0%`** · 速度误差 **`0.030 m/s`** · 偏航误差 **`0.021 rad/s`** · 高度误差 **`0.29 cm`** · 俯仰仅 **`0.99°`**；
  - **25 步（0.5s）纯神经网络世界模型开环误差（关闭物理引擎）**：高度误差仅 **`0.18 cm`**！

---

### 第五幕：经典 MuJoCo 实时效果演示 + 蓝色影子可视化（成片 ~30 秒，全片视觉高潮！）
- **画面内容**：桌面直接弹出 **经典纯黑天空 + 高对比棋盘格 MuJoCo 实时窗口**——白色/钛灰实体机器人丝滑执行平地加速、边走边 15–25 cm 升降、零漂移刹停、原地 360° 正反高速旋转，同时叠加**发光半透明荧光蓝世界模型影子**。
- **推荐分两段录制（节奏清晰、运镜优雅，每段录 10–12 秒）**：

  **镜头 5A · 未来多步想象残影（Future Imagination Trail）**
  ```bash
  DISPLAY=:20 MUJOCO_GL=glfw $PY scripts/play_supermimic_mujoco.py \
    --mode future_trail --speed 0.85
  ```
  - **展示亮点**：车身前方实时浮现 **3 帧透明度渐隐的蓝色影子**（纯世界模型预测未来 `+0.16s / +0.32s / +0.48s` 的姿态）。
  - **鼠标运镜**：直行冲刺 + 上下升降时，鼠标左键缓慢绕车旋转 30°–45°，特写四连杆如液压般丝滑无抖动；进入原地 360° 旋转时滚轮轻微拉近，拍蓝色影子呈扇形提前旋转展开！

  **镜头 5B · 1:1 纯神经网络世界模型叠影对照（Physics Engine OFF）**
  ```bash
  DISPLAY=:20 MUJOCO_GL=glfw $PY scripts/play_supermimic_mujoco.py \
    --mode wm_overlay --speed 0.85
  ```
  - **展示亮点**：蓝色影子**完全关闭 MuJoCo 物理引擎**，纯靠神经网络闭环推演 1.5 秒（周期重同步），在加速、急停、升降与原地 360° 旋转中与实体白车 1:1 严丝合缝贴合！
  - **鼠标运镜**：稍拉近距离，突出蓝白双车近乎重合的物理一致性。

  > **备选一镜到底模式**：如想一个窗口自动轮播两种模式，运行 `--mode cycle --speed 0.85` 即可（每 9 秒自动在 `future_trail` 与 `wm_overlay` 间无缝切换）。

- **建议字幕 / 旁白**：
  > “画面里白色的是真实 MuJoCo 物理机器人，而发光的**蓝色半透明影子**，是 AI 在完全关闭物理引擎的情况下，纯靠可微世界模型实时推演出的未来轨迹——平地疾走、丝滑升降、原地 360° 旋转，虚实预测误差不到 **2 毫米**！”

---

### 第六幕：同卡实测对比传统 PPO 算法 & 结尾收口（成片 ~20 秒）
- **画面内容**：切回终端运行同机对比命令，现场在同一张 RTX 4090、同一套 8 个标准工况上实测对比 **Model-Free PPO vs. SuperMimic 可微世界模型**，输出彩色横向对比表。
- **操作指令**：
  ```bash
  cd /root/dust-wbr-train/mjlab_infantry
  $PY scripts/eval_and_compare_ppo.py --mode compare
  ```
- **实测对比表（单卡 RTX 4090 · 同一 Dust Infantry 平地任务）**：

  | 对比指标 | 传统无模型 PPO (`model_799.pt`) | **SuperMimic 可微世界模型** | 核心优势 |
  | --- | --- | --- | --- |
  | 学会 100% 稳定站立耗时 | `67 s` | **`29.9 s`** | **快 2.2×** |
  | 达到高精度验收耗时 | `11.5 min` | **`3.4 min`** | **快 3.4×** |
  | 所需真实物理采样步数 | `19.66 M` 步 | **`3.28 M` 步** | **省 6.0× 真实样本** |
  | GPU 并行想象推演步数 | `0`（无世界模型） | **`413.8 M` 步（`829k/s`）** | 吃满 100% 4090 算力 |
  | 8 工况实测存活率 | `100.0 %` | **`100.0 %`** | 同样零跌倒 |
  | 原地旋转偏航误差 | `0.025 rad/s` | **`0.021 rad/s`** | **旋转更稳更准** |
  | 全行程高度跟踪误差 | `1.48 cm` | **`0.29 cm`** | **控高精准 5.1×** |
  | 未来轨迹蓝影推演 | 不支持 | **支持（0.5s 误差 `0.18 cm`）** | 独有可微世界模型能力 |

- **结尾收口旁白 / 字幕**：
  > “同一张 RTX 4090：少 **6 倍** 真实物理采样、快 **3.4 倍** 达标收敛、**5 倍** 控高精密度，还自带一颗能推演未来的可微物理大脑。前沿具身智能与世界模型训练，上【平台名】，单卡开箱即训！”

---

## 四、常见问题快速排错（录屏应急）

1. **`play_supermimic_mujoco.py` 报错无法打开窗口 / 找不到 DISPLAY**：
   - 检查 `ls /tmp/.X11-unix/`（例如看到 `X20` 则 `export DISPLAY=:20`），确认使用 `MUJOCO_GL=glfw`。
2. **新容器报错 `libglfw.so.3: cannot open shared object file`**：
   - 执行 `apt-get update && apt-get install -y libgl1 libglfw3`。
3. **新容器报错 `ImportError: cannot import name 'script' from 'torch.jit'`**：
   - 重新执行一次 `bash scripts/setup_env.sh` 即可自动写入 `_torch_jit_compat.pth` 垫片。
4. **想直接测试某一次新训练出来的权重**：
   - 验收：`--sm-ckpt <路径>/model_final.pt`
   - 弹窗演示：`--checkpoint <路径>/model_final.pt`
