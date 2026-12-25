#!/usr/bin/env bash
# Stage 0–3 一键流水线入口（严格遵守红线，任何 HALT 返回码 2 立即中止）
# 用法:
#   bash deploy/run_stage.sh stage0         # 权重静态拆包 + 1帧探针 + 1-frame 标定 + 3 张 SoM 调试图
#   bash deploy/run_stage.sh stage1         # 10-seed demo_clean Baseline 裸跑 Sanity Check（[20%, 80%] 门控）
#   bash deploy/run_stage.sh stage2         # System 3 单次离线编译 + Tokenizer 校验 + 22GB 共驻显存检查
#   bash deploy/run_stage.sh stage3_id      # ID (demo_clean, 30 seeds) 同 seed 配对评测
#   bash deploy/run_stage.sh stage3_ood     # OOD (demo_randomized, 30 seeds) 同 seed 配对评测
#   bash deploy/run_stage.sh stage3_zone_c  # Zone C OOD 拒答 (10 seeds) 同 seed 配对评测
#   bash deploy/run_stage.sh stage3_all     # 顺序跑完 stage3_id -> stage3_ood -> stage3_zone_c
set -euo pipefail

STAGE="${1:-}"
if [[ -z "${STAGE}" ]]; then
  echo "用法: bash deploy/run_stage.sh {stage0|stage1|stage2|stage3_id|stage3_ood|stage3_zone_c|stage3_all}" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env_cn.sh"

activate_robotwin_python
cd "${PROJECT_ROOT}"

TASK_NAME="${TASK_NAME:-handover_block}"
ANCHOR_MODE="${ANCHOR_MODE:-sim_generic}"
PLAYBOOK_PATH="${PLAYBOOK_PATH:-playbooks/${TASK_NAME}_v1.json}"
MIN_FAIL_VIDEOS="${MIN_FAIL_VIDEOS:-3}"
MIN_SUCCESS_VIDEOS="${MIN_SUCCESS_VIDEOS:-2}"
FAST_FLAG=()
if [[ "${FAST_PAIRED_SUBSET:-0}" == "1" ]]; then
  FAST_FLAG+=("--fast-paired-subset")
fi
VLM_FLAG=()
if [[ -n "${VLM_MODEL_PATH:-}" ]]; then
  VLM_FLAG+=("--vlm-model-path" "${VLM_MODEL_PATH}")
fi

run_stage0() {
  echo "=== [Stage 0] 权重静态拆包 + 1 帧前向探针 ==="
  python scripts/inspect_ckpt.py \
    --ckpt "${DP_CKPT_PATH}" \
    --robotwin-root "${ROBOTWIN_ROOT}" \
    --task-name "${TASK_NAME}" \
    --run-forward-probe \
    --out-json "logs/stage0_ckpt_probe.json"

  echo "=== [Stage 0] 1-frame 底层标定 + 3 张 336x196 SoM 调试图导出 ==="
  python scripts/calibrate_workspace.py \
    --robotwin-root "${ROBOTWIN_ROOT}" \
    --task-name "${TASK_NAME}" \
    --ckpt-report "logs/stage0_ckpt_probe.json" \
    --dp-ckpt "${DP_CKPT_PATH}" \
    --update-manifest
  echo "✅ Stage 0 完成！请检查 configs/arm_workspace_calibration.yaml 与 debug_som/ 下的 3 张图。"
}

run_stage1() {
  echo "=== [Stage 1] 10-seed demo_clean Baseline 裸跑 Sanity Check ==="
  python scripts/eval_paired.py \
    --robotwin-root "${ROBOTWIN_ROOT}" \
    --dp-ckpt "${DP_CKPT_PATH}" \
    --task-name "${TASK_NAME}" \
    --split sanity_check_clean \
    --methods baseline_dp \
    --min-fail-videos "${MIN_FAIL_VIDEOS}" \
    --min-success-videos "${MIN_SUCCESS_VIDEOS}"
  echo "✅ Stage 1 绿灯通过！Baseline 成功率位于 [20.0%, 80.0%] 有效窗口。"
}

run_stage2() {
  echo "=== [Stage 2] System 3 离线编译 + Tokenizer 校验 + 单卡共驻显存压测 (<=22GB) ==="
  python scripts/compile_playbook.py \
    --robotwin-root "${ROBOTWIN_ROOT}" \
    --task-name "${TASK_NAME}" \
    --out-playbook "${PLAYBOOK_PATH}" \
    --verify-coresident-vram \
    --dp-ckpt "${DP_CKPT_PATH}" \
    --update-manifest \
    "${VLM_FLAG[@]}"
  echo "✅ Stage 2 绿灯通过！请人工确认 Stage 1–2 报告后再放行 Stage 3。"
}

run_stage3_split() {
  local split="$1"
  echo "=== [Stage 3] 同 Seed 配对评测: ${split} (anchor_mode=${ANCHOR_MODE}) ==="
  python scripts/eval_paired.py \
    --robotwin-root "${ROBOTWIN_ROOT}" \
    --dp-ckpt "${DP_CKPT_PATH}" \
    --playbook "${PLAYBOOK_PATH}" \
    --task-name "${TASK_NAME}" \
    --split "${split}" \
    --methods baseline_dp ours_frozen_v2 \
    --anchor-mode "${ANCHOR_MODE}" \
    --min-fail-videos "${MIN_FAIL_VIDEOS}" \
    --min-success-videos "${MIN_SUCCESS_VIDEOS}" \
    "${VLM_FLAG[@]}" \
    "${FAST_FLAG[@]}"
}

case "${STAGE}" in
  stage0) run_stage0 ;;
  stage1) run_stage1 ;;
  stage2) run_stage2 ;;
  stage3_id) run_stage3_split "id_demo_clean" ;;
  stage3_ood) run_stage3_split "ood_demo_randomized" ;;
  stage3_zone_c) run_stage3_split "ood_zone_c_refusal" ;;
  stage3_all)
    run_stage3_split "id_demo_clean"
    run_stage3_split "ood_demo_randomized"
    run_stage3_split "ood_zone_c_refusal"
    ;;
  *)
    echo "未知阶段: ${STAGE}" >&2
    exit 1
    ;;
esac
