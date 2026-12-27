#!/usr/bin/env bash
set -euo pipefail

# Portable one-shot installer for Dust Infantry mjlab + SuperMimic Differentiable World Model RL.
# Tested on fresh Ubuntu + CUDA 12.8 + toolkit containers with RTX 4090.
# Keeps all large wheels/venvs/caches on persistent DATA_ROOT (default: /root/gpufree-data if writable, else ~/.cache/mjlab).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(dirname "$SCRIPT_DIR")"

if [ -n "${MJLAB_DATA_ROOT:-}" ]; then
  DATA_ROOT="$MJLAB_DATA_ROOT"
elif [ -d "/root/gpufree-data" ] && [ -w "/root/gpufree-data" ]; then
  DATA_ROOT="/root/gpufree-data"
else
  DATA_ROOT="$HOME/.cache/mjlab-stack"
fi

VENV_DIR="$DATA_ROOT/mjlab-venv"
MJLAB_REPO="$DATA_ROOT/mjlab"

mkdir -p "$DATA_ROOT/bin" "$DATA_ROOT/uv-cache" "$DATA_ROOT/tmp"
export PATH="$DATA_ROOT/bin:$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$DATA_ROOT/uv-cache"
export UV_PROJECT_ENVIRONMENT="$VENV_DIR"
export TMPDIR="$DATA_ROOT/tmp"

# 1. Install minimal OpenGL / GLFW runtime libraries for live MuJoCo desktop viewer (if root & missing)
if [ "$(id -u)" = "0" ] && command -v apt-get >/dev/null 2>&1; then
  if ! ldconfig -p 2>/dev/null | grep -q "libglfw\.so\.3"; then
    echo "[setup_env] Installing OpenGL & GLFW runtime libraries (libgl1, libglfw3)..."
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libgl1 libglfw3 git curl
  fi
fi

# 2. Install uv (fast Python package & runtime manager)
if ! command -v uv >/dev/null 2>&1; then
  echo "[setup_env] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$DATA_ROOT/bin" sh
fi

# 3. Create or sync Python 3.12 virtual environment with mjlab + mujoco_warp + PyTorch CUDA
PY_BIN="3.12"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[setup_env] Creating Python $PY_BIN venv at $VENV_DIR..."
  uv venv --python "$PY_BIN" "$VENV_DIR" || uv venv --python /usr/bin/python3 "$VENV_DIR"
fi

if ! "$VENV_DIR/bin/python" -c "import torch, mjlab, mujoco, mujoco_warp, glfw, imageio, PIL" 2>/dev/null; then
  if [ ! -d "$MJLAB_REPO/.git" ]; then
    git clone --depth 1 https://github.com/mujocolab/mjlab.git "$MJLAB_REPO" || rm -rf "$MJLAB_REPO"
  fi

  if [ -d "$MJLAB_REPO/.git" ]; then
    (cd "$MJLAB_REPO" && uv sync --python "$VENV_DIR/bin/python" --extra cu126) || true
  fi

  # Ensure all runtime dependencies for SuperMimic WM + MuJoCo live viewer are installed
  uv pip install --python "$VENV_DIR/bin/python" \
    --extra-index-url https://mirrors.aliyun.com/pypi/simple \
    --extra-index-url https://pypi.nvidia.com/ \
    --index-strategy unsafe-best-match \
    "torch>=2.6.0" "mjlab" "glfw" "imageio[ffmpeg]" "pillow"
fi

# 4. Install local mjlab_infantry package in editable mode
uv pip install --python "$VENV_DIR/bin/python" --no-deps -e "$PKG_DIR"

# 5. PyTorch 2.16+ removed deprecated torch.jit.script; install lightweight .pth shim for mjlab math.py
SITE_PKGS=$("$VENV_DIR/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
cat <<'PYEOF' > "$SITE_PKGS/_torch_jit_compat.py"
import torch
if not hasattr(torch.jit, "script"):
    def _noop_script(obj=None, *args, **kwargs):
        return obj if obj is not None else (lambda fn: fn)
    torch.jit.script = _noop_script
PYEOF
echo "import _torch_jit_compat" > "$SITE_PKGS/_torch_jit_compat.pth"

echo "[setup_env] Done! Python: $VENV_DIR/bin/python"
