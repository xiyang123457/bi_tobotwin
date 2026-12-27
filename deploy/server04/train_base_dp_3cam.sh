#!/usr/bin/env bash
# Step 1.3：在服务器 04 上采集 demo_clean (默认 100 条 RGB-D) 并训练官方三路相机 + EMA 冻结 DP 底座
# 严格遵守：
#   1. 启动前强制检查 GPU 0 / 1 空闲显存 >= MIN_FREE_VRAM_GB (默认 24.0 GB)，不足直接拒绝启动；
#   2. 所有演示数据、zarr 与权重全部写入 /mnt/sda/students/yangxi（严禁写系统盘）；
#   3. 开启三路相机 (head_cam + left_cam + right_cam) + 14D agent_pos + EMA + horizon=16 / n_action_steps=8 / n_obs_steps=2；
#   4. 使用 XPolicyLab 官方 HDF5/图像解码接口打包 Zarr，禁用 wandb 在线阻塞，打印并验证峰值显存与 EMA checkpoint。
#
# 用法（建议在 tmux 中运行）：
#   CUDA_VISIBLE_DEVICES=0 bash deploy/server04/train_base_dp_3cam.sh handover_block collect
#   CUDA_VISIBLE_DEVICES=0 bash deploy/server04/train_base_dp_3cam.sh handover_block train
set -euo pipefail

TASK_NAME="${1:-handover_block}"
MODE="${2:-all}"
NUM_DEMOS="${NUM_DEMOS:-100}"
EPOCHS="${EPOCHS:-800}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-42}"
MIN_FREE_VRAM_GB="${MIN_FREE_VRAM_GB:-24.0}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-200}"
CFG_NAME="${CFG_NAME:-demo_clean_mvp_${NUM_DEMOS}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env_server04.sh"
activate_server04_env

# 硬显存门控：仅允许 GPU 0 / 1，空闲显存必须 >= MIN_FREE_VRAM_GB（默认 24.0 GB）
check_or_pick_gpu() {
  local min_gb="$1"
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    if [[ "${CUDA_VISIBLE_DEVICES}" != "0" && "${CUDA_VISIBLE_DEVICES}" != "1" ]]; then
      echo "[GPU_GUARD_BLOCKED] 服务器 04 仅允许使用 GPU 0 或 1，当前 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
      return 1
    fi
    local req_mb free_mb used_mb total_mb name
    req_mb=$(awk -v g="${min_gb}" 'BEGIN { printf "%d", g * 1024 }')
    IFS=',' read -r name used_mb free_mb total_mb < <(
      nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader,nounits
    )
    name="$(echo "${name}" | xargs)"
    used_mb="$(echo "${used_mb}" | xargs)"
    free_mb="$(echo "${free_mb}" | xargs)"
    total_mb="$(echo "${total_mb}" | xargs)"
    echo "[gpu_guard] 检验指定卡 GPU ${CUDA_VISIBLE_DEVICES} (${name}): used=${used_mb} MiB, free=${free_mb} MiB, total=${total_mb} MiB (要求 >= ${min_gb} GB / ${req_mb} MiB)"
    if (( free_mb < req_mb )); then
      echo "[GPU_GUARD_BLOCKED] 指定卡 GPU ${CUDA_VISIBLE_DEVICES} 空闲显存 ${free_mb} MiB < ${req_mb} MiB，拒绝启动！" >&2
      return 1
    fi
    export CUDA_VISIBLE_DEVICES
    echo "[gpu_guard] 已通过指定卡门控: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  else
    pick_safe_gpu "${min_gb}"
  fi
}

check_or_pick_gpu "${MIN_FREE_VRAM_GB}"

ZARR_PATH="${ZARR_PATH:-${DATASET_DIR}/zarr/${TASK_NAME}_${CFG_NAME}_3cam.zarr}"
OUT_DIR="${OUT_DIR:-${CKPT_DIR}/dp_3cam_${TASK_NAME}_seed${SEED}}"

collect_demos() {
  echo "=== [Step 1.3a] 采集 ${TASK_NAME} ${NUM_DEMOS} 条 ${CFG_NAME} (三路相机 RGB + Depth + 14D qpos) ==="
  cd "${ROBOTWIN_ROOT}"
  local cfg_path="${ROBOTWIN_ROOT}/env_cfg/task_config/${CFG_NAME}.yml"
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

  PYTHONWARNINGS=ignore::UserWarning python scripts/collect_data.py "${TASK_NAME}" "${CFG_NAME}"
  rm -rf "${DATASET_DIR}/robotwin_raw/${CFG_NAME}/${TASK_NAME}"/*/.cache
  echo "[OK] 演示采集完成: ${DATASET_DIR}/robotwin_raw/${CFG_NAME}/${TASK_NAME}"
}

train_dp() {
  echo "=== [Step 1.3b] 处理 Zarr 并训练三路相机 + EMA DP (${TASK_NAME}, cfg=${CFG_NAME}, epochs=${EPOCHS}, bs=${BATCH_SIZE}, ckpt_every=${CHECKPOINT_EVERY}) ==="
  local dp_root="${ROBOTWIN_ROOT}/XPolicyLab/policy/DP"
  local raw_dir="${DATASET_DIR}/robotwin_raw/${CFG_NAME}/${TASK_NAME}/aloha_agilex"
  mkdir -p "$(dirname "${ZARR_PATH}")" "${OUT_DIR}"

  if [[ ! -d "${ZARR_PATH}" ]]; then
    echo "[zarr] 从 ${raw_dir} 打包三路相机 Zarr -> ${ZARR_PATH}..."
    python - "${raw_dir}" "${ZARR_PATH}" "${NUM_DEMOS}" "${ROBOTWIN_ROOT}" <<'PY'
import glob, os, shutil, sys
import cv2, numpy as np, zarr

raw_dir, zarr_path, max_eps, robotwin_root = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, robotwin_root)
from XPolicyLab.utils.load_file import load_hdf5
from XPolicyLab.utils.process_data import (
    decode_image_bit,
    get_robot_action_dim_info,
    pack_robot_state,
)

files = sorted(glob.glob(os.path.join(raw_dir, "data", "episode_*.hdf5")))[:max_eps]
assert files, f"未在 {raw_dir}/data 找到 episode_*.hdf5"
assert len(files) >= max_eps, f"要求 {max_eps} 条 hdf5，仅找到 {len(files)} 条"

robot_action_dim_info = get_robot_action_dim_info("aloha_agilex")
heads, lefts, rights, states, actions, ends = [], [], [], [], [], []
total = 0

for idx, fp in enumerate(files):
    data = load_hdf5(fp)
    st = pack_robot_state(
        data, "joint", robot_action_dim_info, source_type="dataset", state_type="state"
    ).astype(np.float32)
    act = pack_robot_state(
        data, "joint", robot_action_dim_info, source_type="dataset", state_type="action"
    ).astype(np.float32)
    assert st.shape == act.shape and st.ndim == 2 and st.shape[1] == 14, (
        f"Unexpected state/action shape in {fp}: state={st.shape}, action={act.shape}"
    )

    h_bits = data["vision"]["cam_head"]["colors"]
    l_bits = data["vision"]["cam_left_wrist"]["colors"]
    r_bits = data["vision"]["cam_right_wrist"]["colors"]
    n = st.shape[0]
    assert len(h_bits) == n and len(l_bits) == n and len(r_bits) == n, (
        f"Frame mismatch in {fp}: state={n}, head={len(h_bits)}, left={len(l_bits)}, right={len(r_bits)}"
    )

    for j in range(n):
        for bit_buf, bucket in ((h_bits[j], heads), (l_bits[j], lefts), (r_bits[j], rights)):
            img = decode_image_bit(bit_buf)
            assert img.ndim == 3 and img.shape[-1] == 3, f"Expected HxWx3 RGB, got {img.shape}"
            img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
            assert img.shape == (240, 320, 3)
            bucket.append(img)
        states.append(st[j])
        actions.append(act[j])

    total += n
    ends.append(total)
    print(f"[zarr] processed {idx + 1}/{len(files)} episodes ({os.path.basename(fp)}, frames={n}, total={total})", flush=True)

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

# 落盘后只读校验
vroot = zarr.open(zarr_path, mode="r")
print(f"[zarr][verify] path={zarr_path}")
for k in sorted(vroot["data"].keys()):
    ds = vroot["data"][k]
    print(f"  data/{k}: shape={ds.shape}, dtype={ds.dtype}")
print(f"  meta/episode_ends: {vroot['meta']['episode_ends'][:].tolist()}")
for cam in ("head_camera", "left_camera", "right_camera"):
    assert cam in vroot["data"], f"Missing camera {cam}"
    assert vroot["data"][cam].shape == (total, 3, 240, 320), f"Bad shape for {cam}: {vroot['data'][cam].shape}"
assert vroot["data"]["state"].shape == (total, 14) and np.isfinite(vroot["data"]["state"][:]).all()
assert vroot["data"]["action"].shape == (total, 14) and np.isfinite(vroot["data"]["action"][:]).all()
print(f"[zarr][OK] verified frames={total}, dim={act_arr.shape[1]}, episodes={len(ends)}", flush=True)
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
    task.dataset.zarr_path="${ZARR_PATH}" \
    dataloader.batch_size="${BATCH_SIZE}" \
    val_dataloader.batch_size="${BATCH_SIZE}" \
    training.use_ema=True \
    training.num_epochs="${EPOCHS}" \
    training.checkpoint_every="${CHECKPOINT_EVERY}" \
    training.seed="${SEED}" \
    training.device="cuda:0" \
    logging.mode=disabled \
    hydra.run.dir="${OUT_DIR}"

  # 验证 EMA checkpoint 确实落盘且可读，并在 OUT_DIR 建立软链
  local zarr_stem ckpt_dir expected_ckpt
  zarr_stem="$(basename "${ZARR_PATH}" .zarr)"
  ckpt_dir="${dp_root}/checkpoints/${zarr_stem}-${SEED}"
  expected_ckpt="${ckpt_dir}/${EPOCHS}.ckpt"
  python - "${ckpt_dir}" "${expected_ckpt}" "${OUT_DIR}" <<'PY'
import glob, os, sys, dill, torch

ckpt_dir, expected_ckpt, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
ckpt_path = expected_ckpt if os.path.isfile(expected_ckpt) else None
if ckpt_path is None:
    cands = sorted(glob.glob(os.path.join(ckpt_dir, "*.ckpt")))
    assert cands, f"未在 {ckpt_dir} 找到任何 .ckpt 文件"
    ckpt_path = cands[-1]

with open(ckpt_path, "rb") as f:
    payload = torch.load(f, map_location="cpu", pickle_module=dill)

cfg = payload["cfg"]
sd_keys = sorted(payload["state_dicts"].keys())
assert "ema_model" in payload["state_dicts"], f"Checkpoint 缺少 ema_model! keys={sd_keys}"
assert bool(cfg.training.use_ema) is True, "cfg.training.use_ema != True"
obs_keys = sorted(cfg.task.shape_meta.obs.keys())
assert obs_keys == ["agent_pos", "head_cam", "left_cam", "right_cam"], f"Unexpected obs_keys={obs_keys}"
assert int(cfg.horizon) == 16 and int(cfg.n_obs_steps) == 2 and int(cfg.n_action_steps) == 8

size_mb = os.path.getsize(ckpt_path) / (1024 ** 2)
link_path = os.path.join(out_dir, "latest_ema.ckpt")
if os.path.lexists(link_path):
    os.unlink(link_path)
os.symlink(ckpt_path, link_path)
print(
    f"[DP][ckpt_verify][OK] path={ckpt_path} ({size_mb:.1f} MB), "
    f"state_dicts={sd_keys}, obs_keys={obs_keys}, "
    f"horizon={cfg.horizon}, n_obs_steps={cfg.n_obs_steps}, n_action_steps={cfg.n_action_steps}, "
    f"symlink={link_path}",
    flush=True,
)
PY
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
