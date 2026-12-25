#!/usr/bin/env bash
# 服务器 04（219.230.77.42 / yangxi）零 sudo 幂等装机脚本
# 所有环境、缓存、仓库、权重均严格写入 /mnt/sda/students/yangxi（严禁塞爆系统盘 /）
# 本脚本仅执行 CPU/网络/编译操作，不占用任何 GPU 显存。
#
# 用法：
#   bash deploy/server04/setup_server04.sh miniforge    # 1. 安装 Miniforge3 + Py3.10 + CUDA 12.4 toolkit + ffmpeg/aria2/ninja
#   bash deploy/server04/setup_server04.sh python_deps  # 2. 安装 PyTorch 2.5.1+cu124 + RoboTwin 依赖 + Curobo v0.7.8 + VLM/DP 栈
#   bash deploy/server04/setup_server04.sh assets       # 3. 通过 hf-mirror + aria2c 下载并解压 RoboTwin 2.0 资产
#   bash deploy/server04/setup_server04.sh all          # 顺序执行 1 -> 2 -> 3
set -euo pipefail

STEP="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env_server04.sh"

install_miniforge() {
  echo "=== [Step 1] 安装 Miniforge3 到 ${MINIFORGE_ROOT} 并创建 ${ROBOTWIN_CONDA_ENV} (Py3.10 + CUDA 12.4) ==="
  if [[ ! -x "${MINIFORGE_ROOT}/bin/conda" ]]; then
    local installer="${TMPDIR}/Miniforge3-Linux-x86_64.sh"
    echo "[miniforge] 从清华镜像下载 Miniforge3..."
    curl -fL --retry 3 -o "${installer}" \
      "https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-x86_64.sh"
    bash "${installer}" -b -p "${MINIFORGE_ROOT}"
    rm -f "${installer}"
  else
    echo "[miniforge] 已存在 ${MINIFORGE_ROOT}，跳过安装"
  fi

  # 配置用户级 .condarc 指向清华 conda-forge，pkgs_dirs 严格落数据盘
  cat > "${HOME}/.condarc" <<EOF
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
show_channel_urls: true
pkgs_dirs:
  - ${CONDA_PKGS_DIRS}
envs_dirs:
  - ${MINIFORGE_ROOT}/envs
EOF

  # shellcheck disable=SC1091
  source "${MINIFORGE_ROOT}/etc/profile.d/conda.sh"
  local solver="conda"
  if command -v mamba >/dev/null 2>&1; then
    solver="mamba"
  fi

  if ! conda env list | awk '{print $1}' | grep -qx "${ROBOTWIN_CONDA_ENV}"; then
    echo "[conda] 使用 ${solver} 创建环境 ${ROBOTWIN_CONDA_ENV} (Python 3.10 + 系统工具 + CUDA 12.4 toolkit)..."
    "${solver}" create -y -n "${ROBOTWIN_CONDA_ENV}" \
      -c "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/" \
      -c "nvidia/label/cuda-12.4.1" \
      python=3.10 pip wheel ffmpeg aria2 git-lfs ninja cmake unzip cuda-toolkit=12.4.1
  else
    echo "[conda] 环境 ${ROBOTWIN_CONDA_ENV} 已存在，校验核心工具..."
    conda activate "${ROBOTWIN_CONDA_ENV}"
    if ! command -v nvcc >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1 || ! command -v aria2c >/dev/null 2>&1; then
      "${solver}" install -y -n "${ROBOTWIN_CONDA_ENV}" \
        -c "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/" \
        -c "nvidia/label/cuda-12.4.1" \
        ffmpeg aria2 git-lfs ninja cmake unzip cuda-toolkit=12.4.1
    fi
  fi

  activate_server04_env
  echo "[check] python=$(which python) ($(python --version))"
  echo "[check] nvcc=$(which nvcc) ($(nvcc --version | tail -n 1))"
  echo "[check] ffmpeg=$(which ffmpeg), aria2c=$(which aria2c), ninja=$(which ninja)"
}

install_python_deps() {
  echo "=== [Step 2] 安装 PyTorch 2.5.1+cu124 + RoboTwin 依赖 + Curobo v0.7.8 + VLM/DP 栈 ==="
  activate_server04_env

  if [[ ! -d "${ROBOTWIN_ROOT}" ]]; then
    echo "[ERROR] 未找到 ${ROBOTWIN_ROOT}。因服务器 04 无法直连 GitHub，请先从本地运行 deploy/server04/sync_to_server04.ps1 推送 RoboTwin 与 curobo 源码。" >&2
    exit 1
  fi

  python -m pip install -U pip wheel "setuptools==69.5.1" "numpy==1.26.4"

  # 2.1 安装 PyTorch 2.5.1+cu124（优先走 SJTU 镜像，失败回退官方）
  if ! python -c "import torch; assert torch.__version__.startswith('2.5.1') and torch.version.cuda == '12.4'" >/dev/null 2>&1; then
    echo "[pip] 安装 PyTorch 2.5.1+cu124..."
    python -m pip install "torch==2.5.1+cu124" "torchvision==0.20.1+cu124" \
      --index-url "https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/" \
      --extra-index-url "${PIP_INDEX_URL}" || \
    python -m pip install "torch==2.5.1+cu124" "torchvision==0.20.1+cu124" \
      --index-url "https://download.pytorch.org/whl/cu124/" \
      --extra-index-url "${PIP_INDEX_URL}"
  else
    echo "[pip] PyTorch 2.5.1+cu124 已就位"
  fi

  # 2.2 安装 RoboTwin requirements（过滤 torch/torchvision/huggingface_hub，强锁 numpy==1.26.4）
  cd "${ROBOTWIN_ROOT}"
  local req_file=""
  if [[ -f "script/requirements.txt" ]]; then
    req_file="script/requirements.txt"
  elif [[ -f "scripts/requirements.txt" ]]; then
    req_file="scripts/requirements.txt"
  fi

  if [[ -n "${req_file}" ]]; then
    echo "[pip] 安装 RoboTwin 依赖 (${req_file})..."
    local filtered_req="${TMPDIR}/robotwin_req_filtered.txt"
    grep -Ev '^[[:space:]]*(torch($|[=<>!~])|torchvision($|[=<>!~])|torchaudio($|[=<>!~])|huggingface_hub($|[=<>!~])|pytorch3d($|[=<>!~]))' "${req_file}" > "${filtered_req}"
    python -m pip install -r "${filtered_req}" "numpy==1.26.4"
  fi

  # 2.3 执行 RoboTwin 官方 sapien / mplib 源码补丁
  local sapien_loc mplib_loc
  sapien_loc="$(python -c 'import sapien, pathlib; print(pathlib.Path(sapien.__file__).resolve().parent)')"
  if [[ -f "${sapien_loc}/wrapper/urdf_loader.py" ]]; then
    sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "${sapien_loc}/wrapper/urdf_loader.py" || true
    sed -i 's/urdf_file\[:-4\] + "srdf"/urdf_file[:-4] + ".srdf"/g' "${sapien_loc}/wrapper/urdf_loader.py" || true
  fi
  mplib_loc="$(python -c 'import mplib, pathlib; print(pathlib.Path(mplib.__file__).resolve().parent)')"
  if [[ -f "${mplib_loc}/planner.py" ]]; then
    sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "${mplib_loc}/planner.py" || true
  fi

  # 2.4 编译安装 Curobo v0.7.8（锁定 sm_89 RTX 5880 Ada 加速编译，使用 CONDA CUDA 12.4 零版本冲突）
  if ! python -c "import curobo" >/dev/null 2>&1; then
    local curobo_dir="${ROBOTWIN_ROOT}/envs/curobo"
    if [[ ! -d "${curobo_dir}" ]]; then
      echo "[ERROR] 未找到 ${curobo_dir}，请先由本地同步 curobo v0.7.8" >&2
      exit 1
    fi
    echo "[curobo] 使用 CUDA_HOME=${CUDA_HOME} + GCC 12 + TORCH_CUDA_ARCH_LIST=8.9 编译 Curobo v0.7.8..."
    if [[ ! -x "${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++" ]] || ! "${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++" --version | head -n 1 | grep -Eq " 1[12]\."; then
      local csolver="conda"
      command -v mamba >/dev/null 2>&1 && csolver="mamba"
      "${csolver}" install -y -n "${ROBOTWIN_CONDA_ENV}" \
        -c "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/" \
        "gcc_linux-64=12" "gxx_linux-64=12"
    fi
    export CC="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
    export CXX="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
    export CUDAHOSTCXX="${CXX}"
    export TORCH_CUDA_ARCH_LIST="8.9"
    export MAX_JOBS="${MAX_JOBS:-8}"
    python -m pip install -e "${curobo_dir}" --no-build-isolation
    python -m pip install "warp-lang==1.12.0" "setuptools==69.5.1" "numpy==1.26.4"
  else
    echo "[curobo] 已安装，跳过编译"
  fi

  # 2.5 安装 System 1 (DP) + System 2 (Qwen2.5-VL-3B 4-bit) + 审计依赖（强锁 numpy==1.26.4 & bitsandbytes==0.45.5）
  echo "[pip] 安装 DP / Qwen2.5-VL-3B / 审计依赖..."
  python -m pip install \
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
    zarr \
    numcodecs \
    pillow \
    imageio \
    imageio-ffmpeg \
    pyyaml \
    requests \
    pytest

  # 2.6 确保 diffusion_policy / XPolicyLab 包可导入
  local site_pkg
  site_pkg="$(python -c 'import site; print(site.getsitepackages()[0])')"
  if [[ -d "${ROBOTWIN_ROOT}/XPolicyLab/policy/DP/diffusion_policy" ]]; then
    echo "${ROBOTWIN_ROOT}/XPolicyLab/policy/DP" > "${site_pkg}/robotwin_dp_vendor.pth"
    echo "[dp] 已注册 ${ROBOTWIN_ROOT}/XPolicyLab/policy/DP 到 ${site_pkg}/robotwin_dp_vendor.pth"
  elif [[ -d "${ROBOTWIN_ROOT}/policy/DP/diffusion_policy" ]]; then
    echo "${ROBOTWIN_ROOT}/policy/DP" > "${site_pkg}/robotwin_dp_vendor.pth"
    echo "[dp] 已注册 ${ROBOTWIN_ROOT}/policy/DP 到 ${site_pkg}/robotwin_dp_vendor.pth"
  elif [[ -d "${DATA_ROOT}/diffusion_policy/diffusion_policy" ]]; then
    echo "${DATA_ROOT}/diffusion_policy" > "${site_pkg}/robotwin_dp_vendor.pth"
    echo "[dp] 已注册 ${DATA_ROOT}/diffusion_policy 到 ${site_pkg}/robotwin_dp_vendor.pth"
  fi
  if [[ -f "${ROBOTWIN_ROOT}/XPolicyLab/pyproject.toml" || -f "${ROBOTWIN_ROOT}/XPolicyLab/setup.py" ]]; then
    echo "[xpolicylab] 注册 XPolicyLab (editable, --no-deps 避免破坏锁定依赖)..."
    python -m pip install --no-deps -e "${ROBOTWIN_ROOT}/XPolicyLab" || true
  fi

  # 2.7 强断言 NumPy 1.x ABI 与 torch 2.5.1+cu124 未被暗升
  python -c "import numpy as np, torch; assert int(np.__version__.split('.')[0]) == 1, np.__version__; assert torch.__version__.startswith('2.5.1'), torch.__version__; print('[check] numpy=', np.__version__, 'torch=', torch.__version__, 'cuda=', torch.version.cuda)"
}

install_assets() {
  echo "=== [Step 3] 通过 hf-mirror + aria2c 下载并解压 RoboTwin 2.0 资产 ==="
  activate_server04_env
  cd "${ROBOTWIN_ROOT}"

  if [[ -f "assets/objects/objaverse/list.json" && -d "assets/embodiments/aloha-agilex" ]]; then
    echo "[assets] 已检测到核心资产（objaverse + aloha-agilex），跳过重复下载"
    return 0
  fi

  local dl_script=""
  if [[ -f "script/_download_assets.sh" ]]; then
    dl_script="script/_download_assets.sh"
  elif [[ -f "scripts/_download_assets.sh" ]]; then
    dl_script="scripts/_download_assets.sh"
  fi

  if [[ -n "${dl_script}" ]]; then
    echo "[assets] 发现官方资产脚本 ${dl_script}，使用 HF_ENDPOINT=${HF_ENDPOINT} 下载..."
    # 若官方脚本内用 huggingface-cli / hf 下载，HF_ENDPOINT 会自动走 hf-mirror.com
    # 先打印官方脚本便于确认，然后通过稳定 aria2c 下载核心压缩包
    mkdir -p "${ROBOTWIN_ROOT}/assets"
    local base_url="${HF_ENDPOINT}/datasets/TianxingChen/RoboTwin2.0/resolve/main"
    for pkg in "background_texture.zip" "embodiments.zip" "objects.zip"; do
      local target_zip="${TMPDIR}/${pkg}"
      echo "[assets] aria2c 下载 ${pkg}..."
      aria2c -c -x 16 -s 16 --max-tries=5 --retry-wait=5 -d "${TMPDIR}" -o "${pkg}" "${base_url}/${pkg}" || {
        echo "[warn] ${pkg} 直接路径未命中，回退执行官方 ${dl_script}"
        bash "${dl_script}"
        return 0
      }
      echo "[assets] 解压 ${pkg} -> ${ROBOTWIN_ROOT}/assets ..."
      unzip -q -o "${target_zip}" -d "${ROBOTWIN_ROOT}/assets"
      rm -f "${target_zip}"
    done
    if [[ -f "${ROBOTWIN_ROOT}/scripts/update_embodiment_config_path.py" ]]; then
      echo "[assets] 执行官方路径配置 scripts/update_embodiment_config_path.py..."
      python "${ROBOTWIN_ROOT}/scripts/update_embodiment_config_path.py"
    fi
  else
    echo "[ERROR] 未找到 RoboTwin 资产下载脚本，请检查 ${ROBOTWIN_ROOT}" >&2
    exit 1
  fi
}

case "${STEP}" in
  miniforge) install_miniforge ;;
  python_deps) install_python_deps ;;
  assets) install_assets ;;
  all)
    install_miniforge
    install_python_deps
    install_assets
    ;;
  *)
    echo "用法: bash deploy/server04/setup_server04.sh {miniforge|python_deps|assets|all}" >&2
    exit 1
    ;;
esac
echo "✅ setup_server04.sh (${STEP}) 完成！"
