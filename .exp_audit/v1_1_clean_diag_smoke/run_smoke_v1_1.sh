#!/usr/bin/env bash
set -u
set -o pipefail

TS="$1"
LOG_DIR="/mnt/sda/students/yangxi/outputs/logs"
OUT_ROOT="/mnt/sda/students/yangxi/outputs/clean_diag_v1_1_smoke"
TMP_DIR="/mnt/sda/students/yangxi/tmp/clean_diag_v1_1"
DP_CKPT="/mnt/sda/students/yangxi/RoboTwin/XPolicyLab/policy/DP/checkpoints/handover_block_demo_clean_mvp_100_3cam-42/200.ckpt"
SEEDS="1003,1005"

cd /home/yangxi/bi_tobotwin
source ~/.bashrc >/dev/null 2>&1 || true
source deploy/server04/env_server04.sh
activate_server04_env

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

rm -rf "${OUT_ROOT:?}/"*
mkdir -p "${OUT_ROOT}/BaseDP" "${OUT_ROOT}/CalibInpaint" "${OUT_ROOT}/success" "${LOG_DIR}"

echo "[clean_diag_v1_1_smoke] START $(date -Iseconds) TS=${TS}"
echo "[clean_diag_v1_1_smoke] ENV: HF_HUB_OFFLINE=${HF_HUB_OFFLINE} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE} ROBOTWIN_ROOT=${ROBOTWIN_ROOT}"
nvidia-smi

LOG_BASE="${OUT_ROOT}/BaseDP_${TS}.worker.log"
LOG_CALIB="${OUT_ROOT}/CalibInpaint_${TS}.worker.log"

echo "[clean_diag_v1_1_smoke] Launching BaseDP on GPU 0 (CUDA_VISIBLE_DEVICES=0)..."
CUDA_VISIBLE_DEVICES=0 python -u "${TMP_DIR}/record_clean_v1_1.py" \
  --group G1_frozen_dp \
  --display_title "BaseDP" \
  --file_tag "BaseDP" \
  --playbook none \
  --out_dir "${OUT_ROOT}/BaseDP" \
  --success_dir "${OUT_ROOT}/success" \
  --logs_out_jsonl "${OUT_ROOT}/BaseDP_episodes.jsonl" \
  --dp_ckpt "${DP_CKPT}" \
  --robotwin_root "${ROBOTWIN_ROOT}" \
  --seeds "${SEEDS}" \
  --min_free_vram_gb 10.0 > "${LOG_BASE}" 2>&1 &
PID_BASE=$!

sleep 3

echo "[clean_diag_v1_1_smoke] Launching CalibInpaint on GPU 1 (CUDA_VISIBLE_DEVICES=1)..."
CUDA_VISIBLE_DEVICES=1 python -u "${TMP_DIR}/record_clean_v1_1.py" \
  --group G4_calibrated_inpainting \
  --display_title "Calib+Inpaint" \
  --file_tag "CalibInpaint" \
  --playbook recovery_mvp/playbooks/handover_block/v1_1/playbook_genK.json \
  --out_dir "${OUT_ROOT}/CalibInpaint" \
  --success_dir "${OUT_ROOT}/success" \
  --logs_out_jsonl "${OUT_ROOT}/CalibInpaint_episodes.jsonl" \
  --dp_ckpt "${DP_CKPT}" \
  --robotwin_root "${ROBOTWIN_ROOT}" \
  --seeds "${SEEDS}" \
  --min_free_vram_gb 10.0 > "${LOG_CALIB}" 2>&1 &
PID_CALIB=$!

sleep 25
echo "[clean_diag_v1_1_smoke] mid-run nvidia-smi:"
nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits

RC_BASE=0
RC_CALIB=0
wait "${PID_BASE}" || RC_BASE=$?
wait "${PID_CALIB}" || RC_CALIB=$?

echo "================ BaseDP WORKER LOG (rc=${RC_BASE}) ================"
cat "${LOG_BASE}"
echo "================ CalibInpaint WORKER LOG (rc=${RC_CALIB}) ================"
cat "${LOG_CALIB}"
echo "================ POST-RUN CHECK ================"
nvidia-smi
ps -u yangxi -o pid,cmd | grep -E "[r]ecord_clean|[r]un_eval" || echo "(no residual python eval procs)"

FINAL_RC=0
if [ "${RC_BASE}" -ne 0 ] || [ "${RC_CALIB}" -ne 0 ]; then
  FINAL_RC=1
fi
echo "[clean_diag_v1_1_smoke] DONE $(date -Iseconds) RC_BASE=${RC_BASE} RC_CALIB=${RC_CALIB} FINAL_RC=${FINAL_RC}"
echo "${FINAL_RC}" > "${OUT_ROOT}/DONE.rc"
exit "${FINAL_RC}"