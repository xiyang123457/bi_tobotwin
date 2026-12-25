#!/usr/bin/env bash
# 课题组服务器 04（219.230.77.42 / yangxi）环境变量、零 sudo Vulkan EGL 与共享显存检卡脚本
# 用法：
#   source deploy/server04/env_server04.sh
#   pick_safe_gpu 16.0    # 自动从 GPU 0/1 挑选满足空闲显存 >=16GB 的卡并 export CUDA_VISIBLE_DEVICES；不够则拒绝启动！

# 1. 目录与缓存红线（严格落数据盘 /mnt/sda/students/yangxi，严禁塞爆系统盘 /）
export DATA_ROOT="${DATA_ROOT:-/mnt/sda/students/yangxi}"
export PIP_CACHE_DIR="${DATA_ROOT}/.cache/pip"
export HF_HOME="${DATA_ROOT}/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${DATA_ROOT}/.cache/torch"
export CONDA_PKGS_DIRS="${DATA_ROOT}/.cache/conda_pkgs"
export TMPDIR="${DATA_ROOT}/tmp"

export MINIFORGE_ROOT="${MINIFORGE_ROOT:-${DATA_ROOT}/miniforge3}"
export ROBOTWIN_CONDA_ENV="${ROBOTWIN_CONDA_ENV:-robotwin_mvp}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/RoboTwin}"
export CKPT_DIR="${CKPT_DIR:-${DATA_ROOT}/ckpts}"
export DATASET_DIR="${DATASET_DIR:-${DATA_ROOT}/datasets}"
export OUTPUTS_DIR="${OUTPUTS_DIR:-${DATA_ROOT}/outputs}"
export VULKAN_ICD_DIR="${DATA_ROOT}/vulkan"
export VULKAN_EGL_ICD_JSON="${VULKAN_ICD_DIR}/nvidia_icd_egl.json"

export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

mkdir -p \
  "${PIP_CACHE_DIR}" "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" \
  "${TORCH_HOME}" "${CONDA_PKGS_DIRS}" "${TMPDIR}" \
  "${CKPT_DIR}" "${DATASET_DIR}" "${OUTPUTS_DIR}" "${VULKAN_ICD_DIR}"

# 确保大体积实验输出（MP4/JSONL）软链到数据盘，严禁落盘 /home/yangxi
if [[ -d "${PROJECT_ROOT}/recovery_mvp" ]]; then
  if [[ -d "${PROJECT_ROOT}/recovery_mvp/outputs" && ! -L "${PROJECT_ROOT}/recovery_mvp/outputs" ]]; then
    if [[ -z "$(ls -A "${PROJECT_ROOT}/recovery_mvp/outputs" 2>/dev/null)" ]]; then
      rmdir "${PROJECT_ROOT}/recovery_mvp/outputs"
      ln -s "${OUTPUTS_DIR}" "${PROJECT_ROOT}/recovery_mvp/outputs"
    fi
  elif [[ ! -e "${PROJECT_ROOT}/recovery_mvp/outputs" ]]; then
    ln -s "${OUTPUTS_DIR}" "${PROJECT_ROOT}/recovery_mvp/outputs"
  fi
fi

# 2. 零 sudo 用户级 Vulkan EGL ICD（绕开系统 /usr/share/vulkan/icd.d/nvidia_icd.json 的 libGLX 问题）
if [[ ! -f "${VULKAN_EGL_ICD_JSON}" ]]; then
  cat > "${VULKAN_EGL_ICD_JSON}" <<'EOF'
{
    "file_format_version" : "1.0.1",
    "ICD": {
        "library_path": "libEGL_nvidia.so.0",
        "api_version" : "1.4.303"
    }
}
EOF
fi
export VK_ICD_FILENAMES="${VULKAN_EGL_ICD_JSON}"
export NVIDIA_DRIVER_CAPABILITIES="all"
export MUJOCO_GL="egl"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# 3. 国内镜像默认配置（支持 USE_DIRECT_HF=1 / USE_DIRECT_PIP=1 覆盖）
if [[ "${USE_DIRECT_HF:-0}" != "1" ]]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi
if [[ "${USE_DIRECT_PIP:-0}" != "1" ]]; then
  export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  export PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}"
fi

# 4. 激活 Miniforge 与 robotwin_mvp 环境，优先使用环境内匹配的 CUDA 12.4 工具链
activate_server04_env() {
  if [[ -f "${MINIFORGE_ROOT}/etc/profile.d/conda.sh" ]]; then
    local had_nounset=0
    if [[ $- == *u* ]]; then
      had_nounset=1
      set +u
    fi
    # shellcheck disable=SC1091
    source "${MINIFORGE_ROOT}/etc/profile.d/conda.sh"
    if conda env list | awk '{print $1}' | grep -qx "${ROBOTWIN_CONDA_ENV}"; then
      conda activate "${ROBOTWIN_CONDA_ENV}"
      if [[ "${had_nounset}" == "1" ]]; then
        set -u
      fi
      if [[ -x "${CONDA_PREFIX}/bin/nvcc" ]]; then
        export CUDA_HOME="${CONDA_PREFIX}"
        export PATH="${CONDA_PREFIX}/bin:${PATH}"
        if [[ -d "${CONDA_PREFIX}/targets/x86_64-linux/include" ]]; then
          export CPATH="${CONDA_PREFIX}/targets/x86_64-linux/include:${CPATH:-}"
          export CPLUS_INCLUDE_PATH="${CONDA_PREFIX}/targets/x86_64-linux/include:${CPLUS_INCLUDE_PATH:-}"
          export CUDA_INC_PATH="${CONDA_PREFIX}/targets/x86_64-linux/include"
        fi
        if [[ -d "${CONDA_PREFIX}/targets/x86_64-linux/lib" ]]; then
          export LIBRARY_PATH="${CONDA_PREFIX}/targets/x86_64-linux/lib:${LIBRARY_PATH:-}"
          export LD_LIBRARY_PATH="${CONDA_PREFIX}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
        fi
      elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
        export CUDA_HOME="/usr/local/cuda"
        export PATH="/usr/local/cuda/bin:${PATH}"
      fi
      return 0
    fi
    if [[ "${had_nounset}" == "1" ]]; then
      set -u
    fi
  fi
  echo "[env_server04] 未检测到 ${MINIFORGE_ROOT} / ${ROBOTWIN_CONDA_ENV}，请先执行 bash deploy/server04/setup_server04.sh" >&2
  return 1
}

# 5. 共享显卡硬门控：只检查允许的 GPU 0/1，空闲显存不足 min_free_gb 直接拒绝启动
pick_safe_gpu() {
  local min_free_gb="${1:-16.0}"
  local best_id=""
  local best_free_mb=0
  local req_mb
  req_mb=$(awk -v g="${min_free_gb}" 'BEGIN { printf "%d", g * 1024 }')

  echo "[gpu_guard] 检查服务器 04 允许卡（GPU 0 / 1）实时空闲显存（要求 >= ${min_free_gb} GB / ${req_mb} MiB）："
  while IFS=',' read -r idx name used free total; do
    idx="$(echo "${idx}" | xargs)"
    name="$(echo "${name}" | xargs)"
    used="$(echo "${used}" | xargs)"
    free="$(echo "${free}" | xargs)"
    total="$(echo "${total}" | xargs)"
    if [[ "${idx}" != "0" && "${idx}" != "1" ]]; then
      continue
    fi
    echo "  GPU ${idx} (${name}): used=${used} MiB, free=${free} MiB, total=${total} MiB"
    if (( free >= req_mb )) && (( free > best_free_mb )); then
      best_free_mb="${free}"
      best_id="${idx}"
    fi
  done < <(nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv,noheader,nounits)

  if [[ -z "${best_id}" ]]; then
    echo "[GPU_GUARD_BLOCKED] GPU 0 与 GPU 1 当前空闲显存均不足 ${min_free_gb} GB！严禁启动任务，请稍后重试。" >&2
    unset CUDA_VISIBLE_DEVICES
    return 1
  fi

  export CUDA_VISIBLE_DEVICES="${best_id}"
  echo "[gpu_guard] 已锁定安全空闲卡: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (free=${best_free_mb} MiB >= ${req_mb} MiB)"
  return 0
}
