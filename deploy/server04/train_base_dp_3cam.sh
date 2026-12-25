#!/usr/bin/env bash
# Step 1.3：在服务器 04 上采集 demo_clean (100 条 RGB-D) 并训练官方三路相机 + EMA 冻结 DP 底座
# 严格遵守：
#   1. 启动前强制检查 GPU 0 / 1 空闲显存 >= 16 GB，不足直接拒绝启动；
#   2. 所有演示数据、zarr 与权重全部写入 /mnt/sda/students/yangxi（严禁写系统盘）；
#   3. 开启三路相机 (head_cam + left_cam + right_cam) + 14D agent_pos + EMA + horizon=16 / n_action_steps=8 / n_obs_steps=2；
#   4. 禁用 wandb 在线阻塞，batch_size=32 控制显存稳在 <= 15 GB。
#
# 用法（建议在 tmux 中运行）：
#   bash deploy/server04/train_base_dp_3cam.sh handover_block collect
#   bash deploy/server04/train_base_dp_3cam.sh handover_block train
set -euo pipefail

TASK_NAME="${1:-handover_block}"
MODE="${2:-all}"
NUM_DEMOS="${NUM_DEMOS:-100}"
EPOCHS="${EPOCHS:-800}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-42}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env_server04.sh"
activate_server04_env

# 硬显存门控：采集/训练均需检查 GPU 0/1 空闲显存 >= 16 GB
pick_safe_gpu 16.0

collect_demos() {
  echo "=== [Step 1.3a] 采集 ${TASK_NAME} ${NUM_DEMOS} 条 demo_clean (三路相机 + Depth) ==="
  cd "${ROBOTWIN_ROOT}"
  local cfg_name="demo_clean_mvp_${NUM_DEMOS}"
  local cfg_path="${ROBOTWIN_ROOT}/env_cfg/task_config/${cfg_name}.yml"
  cp "${ROBOTWIN_ROOT}/env_cfg/task_config/demo_clean.yml" "${cfg_path}"
  python - "${cfg_path}" "${NUM_DEMOS}" "${DATASET_DIR}/robotwin_raw" <<'PY'
import sys, yaml
p, n, save_root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with open(p, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["episode_num"] = n
cfg["camera"]["collect_head_camera"] = True
cfg["camera"]["collect_wrist_camera"] = True
cfg["data_type"]["rgb"] = True
cfg["data_type"]["depth"] = True
cfg["data_type"]["qpos"] = True
cfg["data_type"]["endpose"] = True
cfg["save_path"] = save_root
with open(p, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY

  PYTHONWARNINGS=ignore::UserWarning python scripts/collect_data.py "${TASK_NAME}" "${cfg_name}"
  echo "[OK] 演示采集完成: ${DATASET_DIR}/robotwin_raw/${cfg_name}/${TASK_NAME}"
}

train_dp() {
  echo "=== [Step 1.3b] 处理 Zarr 并训练三路相机 + EMA DP (${TASK_NAME}, epochs=${EPOCHS}, bs=${BATCH_SIZE}) ==="
  local dp_root="${ROBOTWIN_ROOT}/XPolicyLab/policy/DP"
  local cfg_name="demo_clean_mvp_${NUM_DEMOS}"
  local raw_dir="${DATASET_DIR}/robotwin_raw/${cfg_name}/${TASK_NAME}/aloha_agilex"
  local zarr_path="${DATASET_DIR}/zarr/${TASK_NAME}_${cfg_name}_3cam.zarr"
  local out_dir="${CKPT_DIR}/dp_3cam_${TASK_NAME}_seed${SEED}"
  mkdir -p "${DATASET_DIR}/zarr" "${out_dir}"

  if [[ ! -d "${zarr_path}" ]]; then
    echo "[zarr] 从 ${raw_dir} 打包三路相机 Zarr -> ${zarr_path}..."
    python - "${raw_dir}" "${zarr_path}" "${NUM_DEMOS}" <<'PY'
import glob, os, shutil, sys
import cv2, h5py, numpy as np, zarr

raw_dir, zarr_path, max_eps = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = sorted(glob.glob(os.path.join(raw_dir, "data", "episode_*.hdf5")))[:max_eps]
assert files, f"未在 {raw_dir}/data 找到 episode_*.hdf5"

def decode_img(raw):
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        arr = np.asarray(raw)
        if arr.ndim == 1:
            bgr = cv2.imdecode(arr.astype(np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = arr
    return cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)

heads, lefts, rights, states, actions, ends = [], [], [], [], [], []
total = 0
for idx, fp in enumerate(files):
    with h5py.File(fp, "r") as f:
        # 兼容 RoboTwin 2.0 / XPolicyLab hdf5 键结构
        if "joint_action" in f and "vector" in f["joint_action"]:
            q = np.asarray(f["joint_action"]["vector"], dtype=np.float32)
            st, act = q, q
        elif "state" in f and "action" in f:
            st = np.asarray(f["state"], dtype=np.float32)
            act = np.asarray(f["action"], dtype=np.float32)
        else:
            raise KeyError(f"无法识别 hdf5 关节键: {list(f.keys())}")

        if "observation" in f:
            h_ds = f["observation"]["head_camera"]["rgb"]
            l_ds = f["observation"]["left_camera"]["rgb"]
            r_ds = f["observation"]["right_camera"]["rgb"]
        else:
            h_ds = f["vision"]["cam_head"]["colors"]
            l_ds = f["vision"]["cam_left_wrist"]["colors"]
            r_ds = f["vision"]["cam_right_wrist"]["colors"]

        n = len(st)
        for j in range(n):
            heads.append(decode_img(h_ds[j]))
            lefts.append(decode_img(l_ds[j]))
            rights.append(decode_img(r_ds[j]))
            states.append(st[j])
            actions.append(act[j])
        total += n
        ends.append(total)
    print(f"[zarr] processed {idx + 1}/{len(files)} episodes (frames={total})", flush=True)

if os.path.exists(zarr_path):
    shutil.rmtree(zarr_path)
root = zarr.group(zarr_path)
g_data = root.create_group("data")
g_meta = root.create_group("meta")
comp = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)

for name, arr_list in (("head_camera", heads), ("left_camera", lefts), ("right_camera", rights)):
    arr = np.moveaxis(np.asarray(arr_list, dtype=np.uint8), -1, 1)  # NHWC -> NCHW
    g_data.create_dataset(name, data=arr, chunks=(100, *arr.shape[1:]), overwrite=True, compressor=comp)

st_arr = np.asarray(states, dtype=np.float32)
act_arr = np.asarray(actions, dtype=np.float32)
g_data.create_dataset("state", data=st_arr, chunks=(100, st_arr.shape[1]), dtype="float32", overwrite=True, compressor=comp)
g_data.create_dataset("action", data=act_arr, chunks=(100, act_arr.shape[1]), dtype="float32", overwrite=True, compressor=comp)
g_meta.create_dataset("episode_ends", data=np.asarray(ends, dtype=np.int64), dtype="int64", overwrite=True, compressor=comp)
print(f"[zarr] 完成: {zarr_path}, frames={total}, dim={act_arr.shape[1]}")
PY
  fi

  cd "${dp_root}"
  export HYDRA_FULL_ERROR=1
  python train.py --config-name="robot_dp.yaml" \
    task.name="${TASK_NAME}" \
    horizon=16 \
    n_obs_steps=2 \
    n_action_steps=8 \
    "task.shape_meta.action.shape=[14]" \
    "+task.shape_meta.obs.left_cam.shape=[3,240,320]" \
    "+task.shape_meta.obs.left_cam.type=rgb" \
    "+task.shape_meta.obs.right_cam.shape=[3,240,320]" \
    "+task.shape_meta.obs.right_cam.type=rgb" \
    "+task.shape_meta.obs.agent_pos.shape=[14]" \
    "+task.shape_meta.obs.agent_pos.type=low_dim" \
    task.dataset.zarr_path="${zarr_path}" \
    dataloader.batch_size="${BATCH_SIZE}" \
    val_dataloader.batch_size="${BATCH_SIZE}" \
    training.use_ema=True \
    training.num_epochs="${EPOCHS}" \
    training.checkpoint_every=200 \
    training.seed="${SEED}" \
    training.device="cuda:0" \
    logging.mode=disabled \
    hydra.run.dir="${out_dir}"
}

case "${MODE}" in
  collect) collect_demos ;;
  train) train_dp ;;
  all)
    collect_demos
    train_dp
    ;;
  *)
    echo "用法: bash deploy/server04/train_base_dp_3cam.sh <task_name> {collect|train|all}" >&2
    exit 1
    ;;
esac
