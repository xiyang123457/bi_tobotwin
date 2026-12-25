#!/usr/bin/env bash
# RoboTwin 2.0 云端 RTX 3090 / 4090 一键幂等装机脚本
# 已针对 Ubuntu 22.04 + CUDA 12.4 + PyTorch 2.5.1 + Python 3.10 容器镜像深度适配：
#   1. 自动复用容器自带 PyTorch 2.5.1+cu124，避免被 requirements.txt 降级重下 torch==2.4.1；
#   2. 强制锁死 numpy==1.26.4 (<2)，防止 sapien/mplib/open3d ABI 冲突；
#   3. 兼容 transformers>=4.49 所需的 huggingface_hub>=0.30 与 curobo v0.7.8 编译。
# 用法: bash deploy/01_bootstrap_cloud.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env_cn.sh"

echo "=== [1/6] 检查 GPU、磁盘与系统 Vulkan/FFmpeg 依赖 ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h "${DATA_ROOT}" | tail -n 1
if command -v apt-get >/dev/null 2>&1; then
  if ! dpkg -s libvulkan1 >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1 || ! command -v git-lfs >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq libvulkan1 vulkan-tools ffmpeg libgl1 libglib2.0-0 git-lfs unzip curl build-essential ninja-build
  fi
fi

echo "=== [2/6] 克隆或检查 RoboTwin 2.0 仓库 ==="
# 若直连 GitHub 慢，可提前 export GH_PROXY="https://ghfast.top/"
REPO_URL="${GH_PROXY:-}https://github.com/RoboTwin-Platform/RoboTwin.git"
if [[ ! -d "${ROBOTWIN_ROOT}/.git" ]]; then
  echo "[git] Cloning ${REPO_URL} -> ${ROBOTWIN_ROOT}"
  git clone --depth 1 "${REPO_URL}" "${ROBOTWIN_ROOT}"
else
  echo "[git] RoboTwin 已存在于 ${ROBOTWIN_ROOT}，跳过克隆"
fi

echo "=== [3/6] 选择或创建 Python 3.10 + CUDA PyTorch 环境 ==="
REUSING_SYSTEM_TORCH=0
activate_robotwin_python || true
if command -v python >/dev/null 2>&1 && python -c "import sys, torch; assert sys.version_info[:2] == (3, 10) and torch.cuda.is_available()" >/dev/null 2>&1; then
  REUSING_SYSTEM_TORCH=1
  echo "[python] 直接复用已有 Python 3.10 + CUDA PyTorch 环境: $(which python)"
  python -c "import torch; print('[python] torch=', torch.__version__, 'cuda=', torch.version.cuda)"
else
  if ! command -v conda >/dev/null 2>&1; then
    for p in /usr/local/miniconda3/etc/profile.d/conda.sh /root/miniconda3/etc/profile.d/conda.sh /opt/conda/etc/profile.d/conda.sh "${HOME}/miniconda3/etc/profile.d/conda.sh"; do
      [[ -f "$p" ]] && source "$p" && break
    done
  else
    eval "$(conda shell.bash hook)"
  fi
  if ! conda env list | awk '{print $1}' | grep -qx "${ROBOTWIN_CONDA_ENV}"; then
    conda create -n "${ROBOTWIN_CONDA_ENV}" python=3.10 -y
  fi
  conda activate "${ROBOTWIN_CONDA_ENV}"
fi

echo "=== [4/6] 安装 RoboTwin 2.0 依赖、Curobo 与仿真资产 ==="
cd "${ROBOTWIN_ROOT}"
python -m pip install -U pip wheel "setuptools==69.5.1" "numpy==1.26.4" "huggingface_hub>=0.30" hf_transfer pyyaml requests

if [[ "${SKIP_ROBOTWIN_INSTALL:-0}" != "1" ]]; then
  REQ_FILE=""
  if [[ -f "scripts/requirements.txt" ]]; then
    REQ_FILE="scripts/requirements.txt"
  elif [[ -f "script/requirements.txt" ]]; then
    REQ_FILE="script/requirements.txt"
  fi

  if [[ "${REUSING_SYSTEM_TORCH}" == "1" && -n "${REQ_FILE}" ]]; then
    echo "[install] 复用容器 PyTorch：过滤 ${REQ_FILE} 中的 torch/torchvision/旧版 huggingface_hub 并锁定 numpy==1.26.4"
    FILTERED_REQ="/tmp/robotwin_requirements_filtered.txt"
    grep -Ev '^[[:space:]]*(torch($|[=<>!~])|torchvision($|[=<>!~])|huggingface_hub($|[=<>!~]))' "${REQ_FILE}" > "${FILTERED_REQ}"
    python -m pip install -r "${FILTERED_REQ}" "numpy==1.26.4"

    # 安装 pytorch3d（若尚未安装）
    if ! python -c "import pytorch3d" >/dev/null 2>&1; then
      echo "[install] 安装 pytorch3d..."
      python -m pip install "git+${GH_PROXY:-}https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation || \
        echo "[warn] pytorch3d 安装失败（仅 pointcloud FPS 需要，head_camera RGB 模式不受影响）"
    fi

    # 执行 RoboTwin 官方 sapien / mplib 补丁
    SAPIEN_LOC="$(python -c 'import sapien, pathlib; print(pathlib.Path(sapien.__file__).resolve().parent)')"
    if [[ -f "${SAPIEN_LOC}/wrapper/urdf_loader.py" ]]; then
      sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "${SAPIEN_LOC}/wrapper/urdf_loader.py" || true
      sed -i 's/urdf_file\[:-4\] + "srdf"/urdf_file[:-4] + ".srdf"/g' "${SAPIEN_LOC}/wrapper/urdf_loader.py" || true
    fi
    MPLIB_LOC="$(python -c 'import mplib, pathlib; print(pathlib.Path(mplib.__file__).resolve().parent)')"
    if [[ -f "${MPLIB_LOC}/planner.py" ]]; then
      sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "${MPLIB_LOC}/planner.py" || true
    fi

    # 安装 Curobo v0.7.8（RoboTwin envs/robot/robot.py 必需）
    if ! python -c "import curobo" >/dev/null 2>&1; then
      echo "[install] 编译安装 Curobo v0.7.8..."
      CUROBO_DIR="${ROBOTWIN_ROOT}/envs/curobo"
      if [[ ! -d "${CUROBO_DIR}/.git" ]]; then
        git clone --branch v0.7.8 --depth 1 "${GH_PROXY:-}https://github.com/NVlabs/curobo.git" "${CUROBO_DIR}"
      fi
      python -m pip install -e "${CUROBO_DIR}" --no-build-isolation
      python -m pip install "warp-lang==1.12.0" "setuptools==69.5.1" "numpy==1.26.4"
    fi
  else
    if [[ -f "script/_install.sh" ]]; then
      bash script/_install.sh
    elif [[ -f "scripts/_install.sh" ]]; then
      bash scripts/_install.sh
    else
      python -m pip install -e . || true
    fi
  fi
fi

if [[ "${SKIP_DOWNLOAD_ASSETS:-0}" != "1" ]]; then
  if [[ -f "script/_download_assets.sh" ]]; then
    bash script/_download_assets.sh
  elif [[ -f "scripts/_download_assets.sh" ]]; then
    bash scripts/_download_assets.sh
  else
    echo "[warn] 未找到 _download_assets.sh，请按 RoboTwin 文档检查 assets/"
  fi
fi

echo "=== [5/6] 安装双模式 DP + System 2 (4-bit Qwen2.5-VL-3B) + Schema/NVML 审计依赖（锁死 numpy<2）==="
cd "${PROJECT_ROOT}"
python -m pip install -U \
  "numpy==1.26.4" \
  "huggingface_hub>=0.30,<1.0" \
  "transformers>=4.49,<5.0" \
  "bitsandbytes==0.45.5" \
  "accelerate>=1.0,<1.12" \
  qwen-vl-utils \
  "jsonschema>=4.20" \
  nvidia-ml-py \
  dill \
  hydra-core \
  omegaconf \
  diffusers \
  timm \
  einops \
  pillow \
  imageio \
  imageio-ffmpeg \
  pytest

# 强断言 NumPy 1.x ABI 未被覆盖
python -c "import numpy as np; v = tuple(int(x) for x in np.__version__.split('.')[:2]); assert v[0] == 1, f'NumPy must be 1.x, got {np.__version__}'; print('[check] numpy=', np.__version__)"

# 若新版 RoboTwin 目录不含 policy/DP，补装独立 diffusion_policy 模块以支持 Hydra .ckpt 直接加载
if [[ ! -d "${ROBOTWIN_ROOT}/policy/DP/diffusion_policy" ]]; then
  if ! python -c "import diffusion_policy" >/dev/null 2>&1; then
    echo "[dp] 未检测到 policy/DP，拉取独立 diffusion_policy 模块..."
    DP_VENDOR_DIR="${DATA_ROOT}/diffusion_policy"
    if [[ ! -d "${DP_VENDOR_DIR}/.git" ]]; then
      git clone --depth 1 "${GH_PROXY:-}https://github.com/real-stanford/diffusion_policy.git" "${DP_VENDOR_DIR}" || true
    fi
    if [[ -d "${DP_VENDOR_DIR}" ]]; then
      python -m pip install --no-deps -e "${DP_VENDOR_DIR}" || true
    fi
  fi
fi

echo "=== [6/6] 运行 10 秒开机自检 ==="
python "${SCRIPT_DIR}/preflight_check.py" --robotwin-root "${ROBOTWIN_ROOT}"
echo "✅ 云端环境初始化完成！下一步执行: bash deploy/02_download_ckpt_and_assets.sh"
