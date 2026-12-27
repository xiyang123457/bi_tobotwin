#!/usr/bin/env bash
set -uo pipefail
source /home/yangxi/bi_tobotwin/deploy/server04/env_server04.sh
activate_server04_env

echo "[LAUNCH] start_ts=$(date -Iseconds)" | tee "/mnt/sda/students/yangxi/outputs/logs/dp_anneal_ddp_bs128_ep150_20261226_134538.log"
echo "[LAUNCH] host=$(hostname) out_dir=/mnt/sda/students/yangxi/ckpts/dp_3cam_handover_block_anneal_ddp_bs128_ep150 log=/mnt/sda/students/yangxi/outputs/logs/dp_anneal_ddp_bs128_ep150_20261226_134538.log" | tee -a "/mnt/sda/students/yangxi/outputs/logs/dp_anneal_ddp_bs128_ep150_20261226_134538.log"

CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29589 \
  /home/yangxi/bi_tobotwin/deploy/server04/anneal_dp_from_ckpt.py \
  --resume-ckpt /mnt/sda/students/yangxi/RoboTwin/XPolicyLab/policy/DP/checkpoints/handover_block_demo_clean_mvp_100_3cam-42/200.ckpt \
  --output-dir "/mnt/sda/students/yangxi/ckpts/dp_3cam_handover_block_anneal_ddp_bs128_ep150" \
  --epochs 150 \
  --batch-size 64 \
  --num-workers 4 \
  --lr 5e-5 \
  --weight-decay 1e-6 \
  --betas 0.95 0.999 \
  --warmup-steps 200 \
  --ema-min-value 0.95 \
  --ema-max-value 0.9999 \
  --ema-init-step 100 \
  --save-every 50 \
  --val-every 1 \
  --seed 42 \
  --verify-runner \
  2>&1 | tee -a "/mnt/sda/students/yangxi/outputs/logs/dp_anneal_ddp_bs128_ep150_20261226_134538.log"

RC=${PIPESTATUS[0]}
echo "${RC}" > "/mnt/sda/students/yangxi/outputs/logs/dp_anneal_ddp_bs128_ep150_20261226_134538.rc"
echo "[LAUNCH] end_ts=$(date -Iseconds) exit_code=${RC}" | tee -a "/mnt/sda/students/yangxi/outputs/logs/dp_anneal_ddp_bs128_ep150_20261226_134538.log"
exit "${RC}"
