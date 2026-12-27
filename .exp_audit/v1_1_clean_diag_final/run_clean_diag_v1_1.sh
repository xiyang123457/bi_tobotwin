#!/usr/bin/env bash
set -u
set -o pipefail
cd /home/yangxi/bi_tobotwin
source ~/.bashrc >/dev/null 2>&1 || true
source deploy/server04/env_server04.sh
activate_server04_env

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

TS="${1:-$(date +%Y%m%d_%H%M%S)}"
TMP_DIR="/mnt/sda/students/yangxi/tmp/clean_diag_v1_1"
OUT_ROOT="/mnt/sda/students/yangxi/outputs/clean_diag_v1_1"
LOG_DIR="/mnt/sda/students/yangxi/outputs/logs"
DP_CKPT="/mnt/sda/students/yangxi/RoboTwin/XPolicyLab/policy/DP/checkpoints/handover_block_demo_clean_mvp_100_3cam-42/200.ckpt"
SEEDS="1003,1005,1002,1006,1007,1008,1010,1013,1014,1015,1018"

rm -rf "${OUT_ROOT:?}/"*
mkdir -p "${OUT_ROOT}/raw" "${OUT_ROOT}/success" "${OUT_ROOT}/logs" "${OUT_ROOT}/compare" "${LOG_DIR}"

echo "[clean_diag_v1_1] START $(date -Iseconds) TS=${TS}"
echo "[clean_diag_v1_1] ENV: HF_HUB_OFFLINE=${HF_HUB_OFFLINE} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE} ROBOTWIN_ROOT=${ROBOTWIN_ROOT}"
nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits

FREE0_MB=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | xargs)
FREE1_MB=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits | xargs)
echo "[clean_diag_v1_1] GPU0 free=${FREE0_MB} MiB, GPU1 free=${FREE1_MB} MiB"

run_group() {
  local gpu_id="$1" grp="$2" title="$3" tag="$4" pb="$5"
  echo "[clean_diag_v1_1] Launching ${tag} (${grp}) on GPU ${gpu_id}, playbook=${pb}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python -u "${TMP_DIR}/record_clean_v1_1.py" \
    --group "${grp}" \
    --display_title "${title}" \
    --file_tag "${tag}" \
    --playbook "${pb}" \
    --out_dir "${OUT_ROOT}/raw/${tag}" \
    --success_dir "${OUT_ROOT}/success" \
    --logs_out_jsonl "${OUT_ROOT}/logs/${tag}_episodes.jsonl" \
    --dp_ckpt "${DP_CKPT}" \
    --robotwin_root "${ROBOTWIN_ROOT}" \
    --seeds "${SEEDS}" \
    --min_free_vram_gb 10.0 > "${LOG_DIR}/clean_diag_v1_1_${tag}_${TS}.log" 2>&1
}

RC1=0; RC2=0; RC3=0; RC4=0
if (( FREE0_MB >= 22528 && FREE1_MB >= 22528 )); then
  echo "[clean_diag_v1_1] Dual-GPU split mode: GPU 0 = CalibHardCut + CalibInpaint; GPU 1 = BaseDP + StaticHardCut"
  run_group 1 G1_frozen_dp "BaseDP" "BaseDP" "none" & PID_1=$!; sleep 5
  run_group 1 G2_static_blind_hardcut "Static+HardCut" "StaticHardCut" "recovery_mvp/playbooks/handover_block/v1_1/agentchord_static.json" & PID_2=$!; sleep 5
  run_group 0 G3_calibrated_hardcut "Calib+HardCut" "CalibHardCut" "recovery_mvp/playbooks/handover_block/v1_1/playbook_genK.json" & PID_3=$!; sleep 5
  run_group 0 G4_calibrated_inpainting "Calib+Inpaint" "CalibInpaint" "recovery_mvp/playbooks/handover_block/v1_1/playbook_genK.json" & PID_4=$!
  sleep 25
  echo "[clean_diag_v1_1] mid-run GPU sample:"
  nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits
  wait "${PID_1}" || RC1=$?
  wait "${PID_2}" || RC2=$?
  wait "${PID_3}" || RC3=$?
  wait "${PID_4}" || RC4=$?
else
  pick_safe_gpu 18.0 || exit 2
  echo "[clean_diag_v1_1] Fallback single-GPU 2-wave mode on GPU ${CUDA_VISIBLE_DEVICES}"
  run_group "${CUDA_VISIBLE_DEVICES}" G1_frozen_dp "BaseDP" "BaseDP" "none" & PID_1=$!; sleep 5
  run_group "${CUDA_VISIBLE_DEVICES}" G2_static_blind_hardcut "Static+HardCut" "StaticHardCut" "recovery_mvp/playbooks/handover_block/v1_1/agentchord_static.json" & PID_2=$!
  wait "${PID_1}" || RC1=$?
  wait "${PID_2}" || RC2=$?
  run_group "${CUDA_VISIBLE_DEVICES}" G3_calibrated_hardcut "Calib+HardCut" "CalibHardCut" "recovery_mvp/playbooks/handover_block/v1_1/playbook_genK.json" & PID_3=$!; sleep 5
  run_group "${CUDA_VISIBLE_DEVICES}" G4_calibrated_inpainting "Calib+Inpaint" "CalibInpaint" "recovery_mvp/playbooks/handover_block/v1_1/playbook_genK.json" & PID_4=$!
  wait "${PID_3}" || RC3=$?
  wait "${PID_4}" || RC4=$?
fi

echo "[clean_diag_v1_1] worker RCs: BaseDP=${RC1} StaticHardCut=${RC2} CalibHardCut=${RC3} CalibInpaint=${RC4}"

FINAL_RC=0
if [ "${RC1}" -ne 0 ] || [ "${RC2}" -ne 0 ] || [ "${RC3}" -ne 0 ] || [ "${RC4}" -ne 0 ]; then
  FINAL_RC=1
else
  echo "[clean_diag_v1_1] Composing 4-column side-by-side comparison videos..."
  python -u "${TMP_DIR}/compose_clean_compare_v1_1.py" || FINAL_RC=$?
fi

echo "=== GPU_STATUS_POST ==="
nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits
echo "=== MY_GPU_PROCS_POST ==="
ps -u yangxi -o pid,cmd | grep -E "[r]ecord_clean|[r]un_eval|[r]un_calibration" || echo "(none)"
echo "[clean_diag_v1_1] DONE $(date -Iseconds) rc=${FINAL_RC}"
echo "${FINAL_RC}" > "${OUT_ROOT}/DONE.rc"
exit "${FINAL_RC}"