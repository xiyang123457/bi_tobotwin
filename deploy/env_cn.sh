#!/usr/bin/env bash
# 国内云 GPU（AutoDL / 算力云 RTX 3090 / 4090 / 4090D）环境变量与镜像加速配置
# 用法: source deploy/env_cn.sh
# 若在海外直连环境，可提前 export USE_DIRECT_HF=1 USE_DIRECT_PIP=1

# 1. 自动识别数据盘，避免撑爆 30GB 系统盘
if [[ -n "${DATA_ROOT:-}" ]]; then
  mkdir -p "${DATA_ROOT}"
elif [[ -d "/root/autodl-tmp" ]]; then
  export DATA_ROOT="/root/autodl-tmp"
elif [[ -d "/data" ]]; then
  export DATA_ROOT="/data"
else
  export DATA_ROOT="${HOME}/robotwin_workspace"
  mkdir -p "${DATA_ROOT}"
fi

export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/RoboTwin}"
export ROBOTWIN_CONDA_ENV="${ROBOTWIN_CONDA_ENV:-RoboTwin}"
# auto: 若容器自带 Python 3.10 + CUDA PyTorch（如 python310_torch251_cu124 镜像）则直接复用，免重装 PyTorch
export USE_SYSTEM_PYTHON="${USE_SYSTEM_PYTHON:-auto}"
export CKPT_DIR="${CKPT_DIR:-${DATA_ROOT}/ckpts}"
export DP_CKPT_PATH="${DP_CKPT_PATH:-${CKPT_DIR}/dp+dp3/handover_block/base_dp/300.ckpt}"

# 统一 Python 环境激活辅助函数（兼容容器自带 Python 3.10+Torch 2.5.1 与 Conda 双模式）
activate_robotwin_python() {
  local want="${USE_SYSTEM_PYTHON:-auto}"
  if [[ "${want}" == "1" ]]; then
    echo "[python] 强制复用当前容器 Python: $(which python) ($(python --version 2>&1))"
    return 0
  fi
  if [[ "${want}" == "auto" ]] && command -v python >/dev/null 2>&1; then
    if python -c "import sys, torch; assert sys.version_info[:2] == (3, 10) and torch.cuda.is_available()" >/dev/null 2>&1; then
      echo "[python] 检测到容器已内置 Python 3.10 + CUDA PyTorch，直接复用（免重复下载 PyTorch）: $(which python)"
      return 0
    fi
  fi
  if ! command -v conda >/dev/null 2>&1; then
    for p in /usr/local/miniconda3/etc/profile.d/conda.sh /root/miniconda3/etc/profile.d/conda.sh /opt/conda/etc/profile.d/conda.sh "${HOME}/miniconda3/etc/profile.d/conda.sh"; do
      [[ -f "$p" ]] && source "$p" && break
    done
  else
    eval "$(conda shell.bash hook)"
  fi
  if command -v conda >/dev/null 2>&1; then
    if conda env list | awk '{print $1}' | grep -qx "${ROBOTWIN_CONDA_ENV}"; then
      conda activate "${ROBOTWIN_CONDA_ENV}"
      echo "[python] 已激活 Conda 环境: ${ROBOTWIN_CONDA_ENV} ($(which python))"
      return 0
    fi
    if [[ "${want}" == "auto" ]] && conda env list | awk '{print $1}' | grep -qx "py310"; then
      conda activate py310
      if python -c "import sys, torch; assert sys.version_info[:2] == (3, 10) and torch.cuda.is_available()" >/dev/null 2>&1; then
        echo "[python] 已复用镜像内置 Conda 环境 py310: $(which python)"
        return 0
      fi
    fi
  fi
}

# 2. HuggingFace / Pip / Torch 缓存统一落数据盘
export HF_HOME="${DATA_ROOT}/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${DATA_ROOT}/.cache/torch"
export PIP_CACHE_DIR="${DATA_ROOT}/.cache/pip"
mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${PIP_CACHE_DIR}" "${CKPT_DIR}"

if [[ "${USE_DIRECT_HF:-0}" != "1" ]]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

if [[ "${USE_DIRECT_PIP:-0}" != "1" ]]; then
  export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  export PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}"
fi

# 3. 可选开启 AutoDL 学术加速（调用 Gemini API 或拉取 GitHub 时设为 ENABLE_AUTODL_TURBO=1）
if [[ "${ENABLE_AUTODL_TURBO:-0}" == "1" && -f "/etc/network_turbo" ]]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo
fi

# 4. SAPIEN / Vulkan 无头渲染与并行设置
export NVIDIA_DRIVER_CAPABILITIES="all"
export MUJOCO_GL="egl"
export TOKENIZERS_PARALLELISM="false"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

if [[ -f "/usr/share/vulkan/icd.d/nvidia_icd.json" ]]; then
  export VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json"
elif [[ -f "/etc/vulkan/icd.d/nvidia_icd.json" ]]; then
  export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
fi

# 2.5 自动检测本地只读共享盘 /model 预缓存的 Qwen2.5-VL-3B-Instruct
if [[ -z "${VLM_MODEL_PATH:-}" ]]; then
  for cand in \
    "/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct" \
    "/model/HuggingFace/Qwen/Qwen2.5-VL-3B-Instruct"; do
    if [[ -d "${cand}" && -f "${cand}/config.json" ]]; then
      export VLM_MODEL_PATH="${cand}"
      break
    fi
  done
fi

echo "[env_cn] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[env_cn] DATA_ROOT=${DATA_ROOT}"
echo "[env_cn] ROBOTWIN_ROOT=${ROBOTWIN_ROOT}"
echo "[env_cn] DP_CKPT_PATH=${DP_CKPT_PATH}"
echo "[env_cn] VLM_MODEL_PATH=${VLM_MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}"
echo "[env_cn] HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}"
