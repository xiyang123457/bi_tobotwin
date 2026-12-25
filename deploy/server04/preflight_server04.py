#!/usr/bin/env python3
"""服务器 04（RTX 5880 Ada）零 sudo 环境、显存门控、SAPIEN 三路相机与 Curobo 体检脚本。

用法：
  source deploy/server04/env_server04.sh
  pick_safe_gpu 6.0
  python deploy/server04/preflight_server04.py --task handover_block
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recovery_mvp.vram_guard import GPUGuardError, VRAMMonitor, enforce_gpu_preflight


def report(name: str, ok: bool, detail: str) -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    return ok


def check_env_paths(data_root: Path) -> bool:
    ok = True
    for var in ("PIP_CACHE_DIR", "HF_HOME", "TORCH_HOME", "TMPDIR"):
        val = os.environ.get(var, "")
        inside = bool(val) and str(Path(val).resolve()).startswith(str(data_root.resolve()))
        ok &= report(f"Env:{var}", inside, val or "UNSET")

    vk = os.environ.get("VK_ICD_FILENAMES", "")
    vk_ok = False
    vk_detail = vk or "UNSET"
    if vk and Path(vk).is_file():
        txt = Path(vk).read_text(encoding="utf-8", errors="ignore")
        vk_ok = "libEGL_nvidia.so.0" in txt
        vk_detail = f"{vk} (libEGL={'yes' if vk_ok else 'no'})"
    ok &= report("Vulkan EGL ICD", vk_ok, vk_detail)
    return ok


def check_packages() -> bool:
    ok = True
    py_ok = sys.version_info[:2] == (3, 10)
    ok &= report("Python", py_ok, sys.version.split()[0])

    import numpy as np

    np_ok = int(np.__version__.split(".")[0]) == 1
    ok &= report("NumPy 1.x ABI", np_ok, np.__version__)

    import torch

    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        dev_name = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        ok &= report(
            "PyTorch/CUDA",
            True,
            f"torch={torch.__version__}, cuda={torch.version.cuda}, dev={dev_name} ({total_gb:.1f} GB)",
        )
    else:
        ok &= report("PyTorch/CUDA", False, f"torch={torch.__version__}, CUDA unavailable")

    for pkg, dist_name in (
        ("sapien", "sapien"),
        ("mplib", "mplib"),
        ("curobo", "nvidia-curobo"),
        ("transformers", "transformers"),
        ("bitsandbytes", "bitsandbytes"),
        ("accelerate", "accelerate"),
        ("diffusers", "diffusers"),
        ("dill", "dill"),
        ("hydra", "hydra-core"),
        ("jsonschema", "jsonschema"),
        ("imageio", "imageio"),
        ("pytest", "pytest"),
    ):
        try:
            mod = __import__(pkg)
            try:
                ver = importlib_metadata.version(dist_name)
            except Exception:
                ver = getattr(mod, "__version__", "installed")
            ok &= report(f"Pkg:{pkg}", True, str(ver))
        except Exception as exc:
            ok &= report(f"Pkg:{pkg}", False, f"{type(exc).__name__}: {exc}")
    return ok


def check_robotwin_sim(robotwin_root: Path, task_name: str, vram_mon: VRAMMonitor) -> bool:
    import importlib
    import numpy as np
    import yaml

    ok = True
    task_file = robotwin_root / "envs" / f"{task_name}.py"
    obj_list = robotwin_root / "assets" / "objects" / "objaverse" / "list.json"
    dp_dir = robotwin_root / "policy" / "DP"
    xpol_dir = robotwin_root / "XPolicyLab"
    ok &= report(
        "RoboTwin Repo",
        task_file.is_file(),
        f"task={task_file.is_file()}, objects={obj_list.is_file()}, XPolicyLab={xpol_dir.is_dir()}, policy/DP={dp_dir.is_dir()}",
    )
    if not task_file.is_file():
        return False

    orig_cwd = os.getcwd()
    env: Any = None
    try:
        sys.path.insert(0, str(robotwin_root))
        desc_utils = robotwin_root / "description" / "utils"
        if desc_utils.is_dir():
            sys.path.insert(0, str(desc_utils))
        os.chdir(robotwin_root)

        cfg_dir = robotwin_root / "task_config"
        if not cfg_dir.is_dir():
            cfg_dir = robotwin_root / "env_cfg" / "task_config"
        with (cfg_dir / "demo_clean.yml").open("r", encoding="utf-8") as f:
            args = yaml.safe_load(f)
        with (cfg_dir / "_embodiment_config.yml").open("r", encoding="utf-8") as f:
            emb_types = yaml.safe_load(f)
        with (cfg_dir / "_camera_config.yml").open("r", encoding="utf-8") as f:
            cam_args = yaml.safe_load(f)

        emb_list = args.get("embodiment", ["aloha-agilex"])
        if isinstance(emb_list, str):
            emb_list = [emb_list]
        if len(emb_list) == 1:
            lt = rt = emb_list[0]
            args["dual_arm_embodied"] = True
        else:
            lt, rt = emb_list[0], emb_list[1]
            args["dual_arm_embodied"] = False

        def _rpath(et: str) -> str:
            p = Path(emb_types[et]["file_path"])
            return str(p if p.is_absolute() else (robotwin_root / p))

        args["left_robot_file"] = _rpath(lt)
        args["right_robot_file"] = _rpath(rt)
        with (Path(args["left_robot_file"]) / "config.yml").open("r", encoding="utf-8") as f:
            args["left_embodiment_config"] = yaml.safe_load(f)
        with (Path(args["right_robot_file"]) / "config.yml").open("r", encoding="utf-8") as f:
            args["right_embodiment_config"] = yaml.safe_load(f)

        cam_sec = dict(args.get("camera", {}))
        head_type = cam_sec.get("head_camera_type", "D435")
        cam_sec["collect_head_camera"] = True
        cam_sec["collect_wrist_camera"] = True
        args["camera"] = cam_sec
        args["head_camera_w"] = cam_args[head_type]["w"]
        args["head_camera_h"] = cam_args[head_type]["h"]

        args["task_name"] = task_name
        args["eval_mode"] = True
        args["render_freq"] = 0
        args["need_plan"] = True
        args["eval_video_log"] = False
        args["collect_data"] = False

        dt = dict(args.get("data_type", {}))
        dt.update({"rgb": True, "depth": True, "qpos": True, "endpose": True})
        args["data_type"] = dt

        mod = importlib.import_module(f"envs.{task_name}")
        env = getattr(mod, task_name)()
        env.setup_demo(now_ep_num=0, seed=0, is_test=True, **args)

        raw_obs = env.get_obs()
        obs_cams = raw_obs.get("observation", {})
        cam_summary: dict[str, Any] = {}
        for cname in ("head_camera", "left_camera", "right_camera"):
            if cname in obs_cams:
                c = obs_cams[cname]
                cam_summary[cname] = {
                    "rgb": tuple(np.asarray(c["rgb"]).shape) if "rgb" in c and c["rgb"] is not None else None,
                    "depth": tuple(np.asarray(c["depth"]).shape) if "depth" in c and c["depth"] is not None else None,
                    "has_K": "intrinsic_cv" in c,
                    "has_E": "extrinsic_cv" in c,
                }
        has_3cam = all(
            cname in cam_summary and cam_summary[cname]["rgb"] is not None
            for cname in ("head_camera", "left_camera", "right_camera")
        )
        has_head_depth = "head_camera" in cam_summary and cam_summary["head_camera"]["depth"] is not None
        qpos_shape = tuple(np.asarray(raw_obs["joint_action"]["vector"]).shape)
        step_lim = getattr(env, "step_lim", None)

        ok &= report(
            "SAPIEN 3-Cam + Head Depth",
            has_3cam and has_head_depth and qpos_shape == (14,),
            f"step_lim={step_lim}, qpos={qpos_shape}, cams={json.dumps(cam_summary)}",
        )

        # Curobo 零副作用干跑校验（注意 float32）
        left_ee = np.asarray(raw_obs["endpose"]["left_endpose"], dtype=np.float64).reshape(7)
        target_pose = left_ee.copy()
        target_pose[2] += 0.05
        last_qpos = np.asarray(env.robot.left_entity.get_qpos(), dtype=np.float32)
        plan_res = env.robot.left_plan_path(target_pose=[float(x) for x in target_pose], last_qpos=last_qpos)
        plan_ok = isinstance(plan_res, dict) and plan_res.get("status") == "Success"
        ok &= report("Curobo Dry-Run IK", plan_ok, f"status={plan_res.get('status') if isinstance(plan_res, dict) else type(plan_res)}")

        peak_gb = vram_mon.sample("after_sim_and_curobo")
        ok &= report("Sim+Curobo Peak VRAM", peak_gb <= 6.0, f"peak={peak_gb:.2f} GB (preflight limit <= 6.0 GB)")
        return ok
    except Exception as exc:
        report("SAPIEN/RoboTwin Sim", False, f"{type(exc).__name__}: {exc}")
        return False
    finally:
        if env is not None:
            try:
                env.close_env()
            except Exception:
                pass
        os.chdir(orig_cwd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Server 04 零 sudo 体检（含强制显存门控）")
    parser.add_argument("--data-root", type=str, default=os.environ.get("DATA_ROOT", "/mnt/sda/students/yangxi"))
    parser.add_argument("--robotwin-root", type=str, default=os.environ.get("ROBOTWIN_ROOT", "/mnt/sda/students/yangxi/RoboTwin"))
    parser.add_argument("--task", type=str, default="handover_block")
    parser.add_argument("--min-free-vram-gb", type=float, default=6.0)
    parser.add_argument("--skip-sim", action="store_true")
    args = parser.parse_args()

    # 第 0 关：强制显存门控（严禁跳过！）
    try:
        checked = enforce_gpu_preflight(
            min_free_vram_gb=args.min_free_vram_gb,
            allowed_gpu_ids=(0, 1),
            require_single_gpu=True,
        )
        g = checked[0]
        report(
            "Shared GPU VRAM Gate",
            True,
            f"GPU {g.index} ({g.name}) free={g.free_gb:.2f} GB / total={g.total_gb:.2f} GB >= {args.min_free_vram_gb:.1f} GB",
        )
    except GPUGuardError as exc:
        report("Shared GPU VRAM Gate", False, str(exc))
        return 2

    vram_mon = VRAMMonitor(warning_gb=16.0, target_max_gb=15.0)
    vram_mon.reset()

    all_ok = True
    all_ok &= check_env_paths(Path(args.data_root))
    all_ok &= check_packages()
    if not args.skip_sim:
        all_ok &= check_robotwin_sim(Path(args.robotwin_root), args.task, vram_mon)

    print(f"\n=== Server04 Preflight: {'ALL READY' if all_ok else 'NEEDS ATTENTION'} (peak_vram={vram_mon.peak_gb:.2f} GB) ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
