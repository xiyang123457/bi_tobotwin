#!/usr/bin/env bash
# 拉取社区冻结 DP Checkpoint 与预缓存 Qwen2.5-VL-3B-Instruct
# 用法:
#   bash deploy/02_download_ckpt_and_assets.sh            # 默认拉取 mingchens/EnsembleVLA 300.ckpt
#   bash deploy/02_download_ckpt_and_assets.sh pact       # 备选拉取 thu-ml/PACT 600.ckpt
set -euo pipefail

SOURCE_MODE="${1:-ensemblevla}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env_cn.sh"

activate_robotwin_python

echo "=== [1/2] 拉取社区 DP Checkpoint (source=${SOURCE_MODE}) ==="
case "${SOURCE_MODE}" in
  ensemblevla)
    python - <<PY
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="mingchens/EnsembleVLA",
    repo_type="model",
    filename="dp+dp3/handover_block/base_dp/300.ckpt",
    local_dir="${CKPT_DIR}",
)
print("[ckpt] Downloaded:", path)
PY
    sha256sum "${CKPT_DIR}/dp+dp3/handover_block/base_dp/300.ckpt"
    ;;
  pact)
    python - <<PY
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id="thu-ml/PACT",
    repo_type="model",
    allow_patterns=["*handover_block*600.ckpt"],
    local_dir="${CKPT_DIR}/pact",
)
print("[ckpt] Downloaded into:", path)
PY
    find "${CKPT_DIR}/pact" -name "*.ckpt" -exec sha256sum {} +
    ;;
  *)
    echo "未知 source: ${SOURCE_MODE}（可选 ensemblevla | pact）" >&2
    exit 1
    ;;
esac

if [[ "${SKIP_PREFETCH_VLM:-0}" != "1" ]]; then
  if [[ -n "${VLM_MODEL_PATH:-}" && -d "${VLM_MODEL_PATH}" ]]; then
    echo "=== [2/2] 检测到本地已缓存 Qwen2.5-VL-3B-Instruct: ${VLM_MODEL_PATH}，跳过重复下载 ==="
  else
    echo "=== [2/2] 预拉取 Qwen/Qwen2.5-VL-3B-Instruct 至 ${HF_HOME} ==="
    python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct")
print("[vlm] Qwen/Qwen2.5-VL-3B-Instruct cached successfully.")
PY
  fi
fi

echo "✅ 权重拉取完成！下一步执行: bash deploy/run_stage.sh stage0"
