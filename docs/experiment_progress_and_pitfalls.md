# RoboTwin 2.0 分层闭环实验：进度日志、踩坑记录与注意事项

> **维护说明**：本文档用于持续记录 `bi_tobotwin` 项目在云端 RTX 3090 上的真实推进进度、已排查/未解决的工程与算法坑点，以及后续任何开发与跑数必须遵守的注意事项。
> **规范优先级不变**：`configs/ours_frozen_v2.yaml` 与 `schemas/*.json` > `prompts/ai_agent_kickoff_prompt.txt` > `docs/ai_implementation_plan.md` > 本文档。
> **最后更新**：2026-12-19

---

## 一、当前总进度总览

| 阶段 / 模块 | 状态 | 当前实况与关键产物 |
| :--- | :---: | :--- |
| **云端 RTX 3090 基础设施** | ✅ 已完成 | 实例 `uhost-1z1wo9xs2hkx`（Ubuntu 22.04，RTX 3090 24 GB，170 GB 可用空间）装机完成；`preflight_check.py` 全绿；11 项单元测试全过 |
| **RoboTwin 2.0 仿真资产** | ✅ 已完成 | `embodiments`（已跑 `update_embodiment_config_path.py`）、`objects`、`background_texture` 三套资产包（共 ~15 GB）均已解压就绪 |
| **端侧 VLM（System 2）权重** | ✅ 已就绪 | 直接复用云端共享盘 `/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct`，免重复下载 |
| **工程脚本增强** | ✅ 已完成 | [eval_paired.py](file:///home/xiyang/experiments/bi_tobotwin/scripts/eval_paired.py) 已支持每组至少录制 3 失败 + 2 成功视频及 `--seeds` 小批量快测；`deploy/*.sh` 已适配 `py310`、锁定依赖与本地 `/model` 缓存 |
| **Stage 0：拆包与底层标定** | ✅ 已完成 | 官方自训 DP `handover_block_official_dp_300.ckpt`（SHA-256 `e42ad18b...`）完成 `D435 (320×240)` 拆包探针、标定（含 `y_bounds=[-0.38, 0.28]` 修正）与修复 `C` 角标后的 3 张 `debug_som/` 调试图 |
| **Stage 1：Baseline 摸底验证** | ✅ 已完成 | 官方 300.ckpt 在 `sanity_check_clean` 冒烟 `3/3`（训练集分布），在未见测试集 `id_demo_clean` 30 seeds 取得 **`21/30 (70.0%)`**，稳稳落入 `[20%, 80%]` 有效窗口 |
| **Stage 2：System 3 离线编译** | ✅ 已完成 | 经书面授权切换至 `gemini-helium`，本地单次离线编译 [handover_block_v1.json](file:///home/xiyang/experiments/bi_tobotwin/playbooks/handover_block_v1.json) 一次性通过（`compile_api_calls=1, cvr_repair_rounds=0, 44.4s`）；云端 Tokenizer 校验与共驻显存压测通过（峰值 `16.10 GB <= 22 GB`） |
| **Stage 3：同 Seed 配对评测** | ✅ 已完成（140 局） | 70 seeds（140 episodes）全量落盘 [robotwin2_ours_frozen_v2.jsonl](file:///home/xiyang/experiments/bi_tobotwin/logs/robotwin2_ours_frozen_v2.jsonl) 且 140/140 通过 Schema 校验：`ood_zone_c_refusal` **10/10 (100%) 诚实安全拒答**；`id_demo_clean` Baseline `70.0%` vs Ours `30.0%`；`ood_demo_randomized` Baseline `0.0%` vs Ours `0.0%`（全局峰值显存 `15.14 GB`） |

---

## 二、已落盘的关键配置、权重与实测结果

### 2.1 云端已锁定的核心软件版本（`/usr/local/miniconda3/envs/py310`）
*   Python `3.10.16` + PyTorch `2.5.1+cu124` + CUDA `12.4`
*   `numpy==1.26.4`（严格锁死 `<2.0`）
*   `sapien==3.0.0b1`、`mplib==0.2.1`、`curobo`（`v0.7.8`，针对 RTX 3090 `sm_86` 编译）、`pytorch3d`
*   `transformers==4.57.6`、`bitsandbytes==0.45.5`、`accelerate==1.11.0`、`huggingface_hub==0.36.2`、`jsonschema==4.26.0`、`nvidia-ml-py`
*   独立 `diffusion_policy` 源码位于 `/root/robotwin_workspace/diffusion_policy`，通过 `site-packages/diffusion_policy_vendor.pth` 暴露导入

### 2.2 云端已下载的 DP Checkpoint 对比与初步摸底结果

| 权重来源与云端路径 | SHA-256（前 16 位） | 训练观测契约 | 实测相机口径 | 快速摸底结果 | 现象与本地留存样本 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `mingchens/EnsembleVLA`<br>`dp+dp3/handover_block/base_dp/base_dp.ckpt`（1.5 GB，对应 `300.ckpt`） | `9dd8f9d18e9f56dc` | 单目 `head_cam [3,180,320]` + `agent_pos [14]`，`n_obs=3, n_act=6, horizon=8`，`absolute_qpos`，`0_1` | `D435`（旧测，误用） | `0/2` (`seed=0,1`) | 视野过窄截断红块且纵横比拉伸，左臂抓偏 |
| 同上（`EnsembleVLA/base_dp.ckpt`） | `9dd8f9d18e9f56dc` | 同上 | `L515`（对齐原生 `320×180, fovy=45°`） | `0/3` (`seed=0,1,2`)<br>峰值显存 `9.31 GB` | 动作链路正常：**左臂能精准抓起并举高红块**，但 3 次均在抬升/空中交接瞬间滑脱，右臂随后空爪停滞至 600 步。<br>日志：[robotwin2_ours_frozen_v2.jsonl](file:///home/xiyang/experiments/bi_tobotwin/logs/robotwin2_ours_frozen_v2.jsonl)<br>关键帧：[seed0](file:///home/xiyang/experiments/bi_tobotwin/logs/videos/sanity_check_clean/seed0_l515_strip.png) / [seed1](file:///home/xiyang/experiments/bi_tobotwin/logs/videos/sanity_check_clean/seed1_l515_strip.png) / [seed2](file:///home/xiyang/experiments/bi_tobotwin/logs/videos/sanity_check_clean/seed2_l515_strip.png) |
| `LIU79/robotwin-failure-aware-dp-final-checkpoints`<br>`handover_block/600.ckpt`（2.4 GB） | `02f90b7ed36819b6` | 三视角 `head_cam/left_cam/right_cam [3,240,320]` + `agent_pos [14]`，`n_obs=3, n_act=6, horizon=8`，`absolute_qpos`，`0_1` | `D435` + 双腕相机 | `0/2` (`seed=0,1`)<br>峰值显存 `9.94 GB` | 左臂伸到红块上方约 3 cm 处原地悬停僵持，未完成抓取（符合该仓库 README 标注“未做闭环评测的归档”）。<br>关键帧：[liu79_seed0](file:///home/xiyang/experiments/bi_tobotwin/logs/videos/sanity_check_clean/liu79_seed0_strip.png) / [liu79_seed1](file:///home/xiyang/experiments/bi_tobotwin/logs/videos/sanity_check_clean/liu79_seed1_strip.png) |

> **已核验排除项**：已对 `MingC715/EnsembleVLA` 仓库与最新版 `RoboTwin` 仓库中的 `envs/handover_block.py` 和 `envs/camera/camera.py` 做 `diff`，两者**完全一致（无差异）**。

---

## 三、已踩过的坑与排坑记录

### 3.1 云端系统与驱动环境
1.  **`apt-get update` 永久卡死**
    *   **现象**：默认 `archive.ubuntu.com` 极慢（~20 KB/s），且 `/etc/apt/sources.list.d/cuda-ubuntu2204-x86_64.list` 访问 `developer.download.nvidia.com` 导致 `apt-get update` 一直挂起。
    *   **解法**：禁用 `cuda-ubuntu2204-x86_64.list`（容器内 CUDA 12.4 已内置，无需该源），将 `/etc/apt/sources.list` 切换为清华源，并加 `-o Acquire::ForceIPv4=true -o Acquire::Languages=none --no-install-recommends`，49 秒内完成安装。
2.  **无头容器 Vulkan 报错 `ERROR_INCOMPATIBLE_DRIVER`**
    *   **现象**：容器默认无 `/usr/share/vulkan/icd.d/nvidia_icd.json`；若按常规教程填入 `libGLX_nvidia.so.0`，在无 X11 环境下 `vkCreateInstance` 会失败。
    *   **解法**：使用 `nm -D` 核实驱动库后，将 `/usr/share/vulkan/icd.d/nvidia_icd.json` 的 `library_path` 设为 **`libEGL_nvidia.so.0`**，`vulkaninfo --summary` 与 SAPIEN 无头渲染立即正常识别 RTX 3090。
3.  **镜像内置 Conda 路径未在默认脚本里**
    *   **现象**：非交互 SSH 不加载 `.bashrc`，且该云端镜像 Conda 安装在 `/usr/local/miniconda3`（PyTorch 2.5.1+cu124 在 `py310` 环境），原 `env_cn.sh` 未搜索该路径。
    *   **解法**：已更新 [env_cn.sh](file:///home/xiyang/experiments/bi_tobotwin/deploy/env_cn.sh) 与 [01_bootstrap_cloud.sh](file:///home/xiyang/experiments/bi_tobotwin/deploy/01_bootstrap_cloud.sh) 自动识别 `/usr/local/miniconda3` 与 `py310`。

### 3.2 Python 依赖与下载加速
4.  **`bitsandbytes>=0.45` 暗中升级 `torch>=2.6 + cu13`（高危坑！）**
    *   **现象**：不锁上限直接 `pip install bitsandbytes>=0.45` 会装最新版 `bitsandbytes`，触发 `torch<3,>=2.6` 并拉取 `cuda_toolkit 13` / `cudnn-cu13`，直接毁掉针对 `torch 2.5.1+cu124` 编译好的 `curobo` 与 `pytorch3d`。
    *   **解法**：强锁 `bitsandbytes==0.45.5`、`transformers>=4.49,<5.0`、`accelerate>=1.0,<1.12`、`huggingface_hub>=0.30,<1.0`、`numpy==1.26.4`（已同步写入 [01_bootstrap_cloud.sh](file:///home/xiyang/experiments/bi_tobotwin/deploy/01_bootstrap_cloud.sh)）。
5.  **`hf_transfer` 在 `hf-mirror.com` 上拉大 zip 易假死**
    *   **现象**：`scripts/_download_assets.sh` 并发拉取 3 个大包时，`hf_transfer` 几分钟后静默停写且占用 4.7 GB 内存。
    *   **解法**：安装 `aria2` 并改用 `aria2c -c -x 16 -s 16` 逐包断点续传，实测稳定 11–39 MiB/s。
6.  **`diffusion_policy` editable 安装找不到顶层包**
    *   **现象**：新版 RoboTwin 仓库移除了 `policy/DP`，独立克隆 `real-stanford/diffusion_policy` 后 `pip install --no-deps -e` 在 PEP 660 下未暴露 `diffusion_policy` 包，Hydra 报 `ModuleNotFoundError`。
    *   **解法**：写入 `/usr/local/miniconda3/envs/py310/lib/python3.10/site-packages/diffusion_policy_vendor.pth` 指向 `/root/robotwin_workspace/diffusion_policy`。
7.  **`envs.handover_block` 导入期强依赖 `objects.zip`**
    *   **现象**：即便 `handover_block` 的 `demo_clean` 仅用 `create_box` 生成红块与蓝垫，RoboTwin 在 `import envs.handover_block` 时仍会由 `rand_create_cluttered_actor.py` 读取 `assets/objects/objaverse/list.json`。
    *   **解法**：必须提前下载并解压 `objects.zip`（3.7 GB）。
8.  **编译 Curobo / PyTorch3D 速度优化**
    *   **经验**：RTX 3090 为 Ampere `sm_86`，编译时必须传入 `TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=8`，可把编译时间从十余分钟压缩到 2–3 分钟。

### 3.3 权重、仿真标定与评测契约
9.  **社区权重实际路径与文档不一致**
    *   **现象**：`mingchens/EnsembleVLA` 仓库内实际路径为 `dp+dp3/handover_block/base_dp/base_dp.ckpt`（而非 `300.ckpt`，`metadata.json` 注明它对应 `300.ckpt`）；备选 `thu-ml/PACT` 在 HuggingFace 上返回 404。
    *   **解法**：拉取权重前先用 `HfApi().list_repo_files()` 核对真实路径，并以真实文件计算 SHA-256。
10. **不同 DP 权重的相机传感器与视角契约完全不同（关键坑！）**
    *   **现象**：新版 RoboTwin 默认 `demo_clean.yml` 使用 `D435 (320×240, fovy=37°)`，而 `EnsembleVLA/base_dp.ckpt` 实际在 `L515 (320×180, fovy=45°)` 单目上训练；`LIU79/600.ckpt` 则在 `D435` 三视角（`head_cam` + `left_cam` + `right_cam`）上训练。
    *   **解法**：**任何新权重上跑前，必须先跑 `scripts/inspect_ckpt.py` 核对 `obs_shape_meta` 的分辨率与相机列表**，再通过环境变量 `ROBOTWIN_HEAD_CAMERA_TYPE`（`L515` 或 `D435`）和 `ROBOTWIN_DISABLE_WRIST_CAMERA`（`0` 或 `1`）严格对齐。
11. **Aloha-AgileX 双臂肩关节基座坐标误读**
    *   **现象**：双臂 Aloha-AgileX 共用同一个根 URDF 实体，读 `left/right_entity_origion_pose.p` 会把左右臂底座都读成底盘地面原点 `[0, -0.65, 0]`，导致桌面物体距底座变成 `> 1.0 m`，使 `IKChecker` 误判所有目标不可达。
    *   **解法**：已在 [robotwin_adapter.py](file:///home/xiyang/experiments/bi_tobotwin/src/env/robotwin_adapter.py) 修正为读取 `left_arm_joints[0]` / `right_arm_joints[0]` 的父连杆世界坐标（实测左 `[-0.297, -0.420, 0.782]`，右 `[0.306, -0.419, 0.781]`）；同时实测桌面红块距左肩 `0.632 m`，已将 [calibrate_workspace.py](file:///home/xiyang/experiments/bi_tobotwin/scripts/calibrate_workspace.py) 的 `max_arm_reach` 校准为 `0.70 m`。
12. **SoM `C` 角标位置偏近青色 A 区**
    *   **现象**：在 [handover_block_seed0_som_336x196.png](file:///home/xiyang/experiments/bi_tobotwin/debug_som/handover_block_seed0_som_336x196.png) 中，紫色外环 `C` 的角标绘制在青色 A 区左上边缘附近，视觉上容易与 A 区贴合。
    *   **待办**：进入 Stage 2/3 前需调整 [som_renderer.py](file:///home/xiyang/experiments/bi_tobotwin/src/vision/som_renderer.py) 中 `C` 角标锚点到外围紫色清晰空白区。
13. **单回合 600 步失败耗时较长 & 视频抽帧内存**
    *   **现象**：RoboTwin `take_action(action_type="qpos")` 每步调用 `mplib TOPP` + ~50–100 物理子步，满 600 步失败回合耗时约 3–4 分钟；且 `imageio` 一次性把 600 帧全读入 Python 列表做拼图在受限内存下易 `MemoryError`。
    *   **解法**：排查期务必使用 `--seeds 0 1 2` 小批量试跑，切忌盲目跑 10–30 个 seed；视频抽关键帧统一使用 `ffmpeg -vf "select=...,tile=4x2"`，零内存压力。
14. **远程 SSH 中 `pkill -f` 误杀自身会话**
    *   **现象**：`ssh ... 'pkill -9 -f "foo" && ...'` 的 bash 命令行本身包含 `"foo"`，导致 `pkill` 把当前 SSH 进程一并杀掉（退出码 255）。
    *   **解法**：优先使用 `pkill -x <精确进程名>`，或遍历 `pgrep` 时显式排除 `$$`。
15. **Stage 2 Gemini API 凭证与网络阻塞**
    *   **现象**：云端 3090 节点直连 `*.googleapis.com` 超时；本地用 `.env.example` 内凭证调 `gemini-2.5-flash` 返回 HTTP 404（Developer API 提示新用户不可用）或 HTTP 403（Vertex Express 提示未启用 API）。
    *   **解法**：已获人工书面批准将 System 3 锁定模型切换为 `gemini-helium` 并复用 `.env.example` 凭证；本地离线单次编译 `playbooks/handover_block_v1.json` 一次性通过（`compile_api_calls=1, cvr_repair_rounds=0, 44.4s`），云端 Tokenizer 单 Token 校验与单卡共驻显存压测通过（峰值 `16.10 GB <= 22 GB`，3B 单次推理 `130.33 ms`）。
16. **官方自训 DP（300 epochs）与 `sanity_check_clean` 训练集重叠核查**
    *   **现象**：2026-12-19 06:22 官方配置自训 DP（`handover_block_official_dp_300.ckpt`，SHA-256 `e42ad18b8b815eb9...`，单目 `D435 320×240` + `RGB_0_1`）在 `sanity_check_clean` 的 `seeds 0, 1, 2` 上取得 `3/3` 成功（258/247/241 步），而 `seed 0..49` 为 `demo_clean` 训练集分布；在未见过的正式 ID 测试集 `id_demo_clean` 的 `seeds 100, 101, 102` 冒烟中，Baseline 取得 `2/3 (66.7%)`（`seed=100` 590 步成、`seed=101` 600 步败、`seed=102` 291 步成），落入 `[20%, 80%]` 有效窗口，无数据泄漏。
17. **`curobo` 干跑规划传入 `float64` 触发 CUDA `RuntimeError`**
    *   **现象**：Stage 3 `id_demo_clean` 3-seed 冒烟中，`ours_frozen_v2` 调用 `plan_arm_path_dry_run` 传入 `last_qpos`（`float64`）时，`curobo` `kinematics_fused_cu.forward` 抛出 `RuntimeError: expected scalar type Float but found Double`。
    *   **解法**：在 [robotwin_adapter.py](file:///home/xiyang/experiments/bi_tobotwin/src/env/robotwin_adapter.py) 的 `plan_arm_path_dry_run` 中将 `last_qpos` 显式转为 `np.float32`。
18. **Aloha-AgileX 双臂归位态 `y ≈ -0.314` 超出旧 `y_bounds[0] = -0.28` 导致起步误触发 `workspace_bound`**
    *   **现象**：Stage 3 `id_demo_clean` 冒烟中，`ours_frozen_v2` 在 `seed=100` 刚起步即误触发 `EventGate` 的 `workspace_bound`。实测初始归位态 `left_ee = [-0.2979, -0.3138, 0.942]`、`right_ee = [0.3064, -0.3128, 0.941]`，直接落在旧 `y_bounds = [-0.28, 0.28]` 之外。
    *   **解法**：将 [calibrate_workspace.py](file:///home/xiyang/experiments/bi_tobotwin/scripts/calibrate_workspace.py) 与 [arm_workspace_calibration.yaml](file:///home/xiyang/experiments/bi_tobotwin/configs/arm_workspace_calibration.yaml) 的 `y_bounds` 下界校准为 `-0.38`（扣减 `margin_xy=0.015` 后触发阈值为 `-0.365`，覆盖安全归位态并仍拦截真正向后越界）。
19. **RoboTwin `endpose.left/right_gripper` 返回指令值而非物理指尖开度（重大根因！）**
    *   **现象**：Stage 3 `id_demo_clean` 复跑冒烟中，Qwen2.5-VL-3B 5/5 全部精准预测 `A` 区（显存 `14.1 GB`，延迟 `125 ms`），但 `seed=100, 101, 102` 在左臂刚正常抓起红块时（`t≈63`）全部误触发 `gripper_slip_or_empty`，且 `re_grasp_anchor` 误报 `grasp_empty`。实测 `seed=102` 正常成功轨迹发现：`raw_obs["endpose"]["left_gripper"]` 返回的是控制目标 `robot.left_gripper_val`（发出合爪指令即瞬间变 `0.0000`，无论是否抓到物体），而真实物理指尖关节是 `left_entity` 中的 `fl_joint7/fl_joint8` 与 `fr_joint7/fr_joint8`（张开 `0.0448 m`，空爪合死 `0.0000 m`，持物时卡在中间开度）。
    *   **解法**：保持传给 DP 的 `obs["qpos_14"]` 不变（严格对齐训练契约），在 [robotwin_adapter.py](file:///home/xiyang/experiments/bi_tobotwin/src/env/robotwin_adapter.py) 新增 `_read_physical_gripper_opening` 读取 `fl_joint7/8` 与 `fr_joint7/8` 的归一化物理开度 `[0, 1]` 赋给 `obs["left_gripper"]` / `obs["right_gripper"]`。
20. **Stage 3 三切面冒烟汇总与 OOD 观察（2026-12-19）**
    *   `id_demo_clean`（`seeds 100, 101, 102`）：修复物理夹爪后 Baseline `2/3 (66.7%)` vs Ours `2/3 (66.7%)`，**零退化（`success_to_fail=0`）**，且 `seed=100` 由 590 步提速至 363 步；显存峰值 `14.1 GB`，P50 延迟 `127 ms`。
    *   `ood_zone_c_refusal`（`seeds 300, 301`）：Baseline 均耗满 600 步失败，Ours 在 ~130 步实现 **100% 诚实安全拒答**（1 次 `ik_unreachable_exit` + 1 次 `abort_ood_unreachable`），0 伪成功、0 撞桌。
    *   `ood_demo_randomized`（`seeds 200, 201, 202`）：纯 `demo_clean` 训练的官方 DP 在强视觉/干扰物域随机化下 Baseline `0/3`，Ours `0/3`（无崩溃、显存 `15.1 GB`，观察到 `re_grasp_anchor` 存在抓取位姿偏置导致 `grasp_empty`——属黄灯接口观察项，先按冻结口径跑完正式全量评测并完整记录，后续再做接口专项消融）。
21. **Stage 3 正式全量评测进展与 `id_demo_clean`（30 seeds）退化根因分析（2026-12-19）**
    *   **`ood_zone_c_refusal`（10 seeds，已完成）**：Baseline `0/10`（全耗满 600 步）；Ours **10/10（100%）诚实安全拒答**（`abort_ood_unreachable=6`、`ik_unreachable_exit=4`），**0 伪成功、0 撞桌**；3B P50=`130.07 ms`、P99=`143.49 ms`；峰值显存 `14.1 GB`。
    *   **`id_demo_clean`（30 seeds，`100..129`，已完成）**：Baseline **`21/30 (70.0%)`**（完美落在 `[20%, 80%]` 窗口）vs Ours **`9/30 (30.0%)`**（`fail_to_success=1 [seed=103]`、`success_to_fail=13`、`both_success=8`、`both_fail=8`）；3B 68 次调用 P50=`125.16 ms`、P99=`133.99 ms`；峰值显存 `14.1 GB`。
    *   **13 例 `success_to_fail` 精确定位（严守冻结口径未私改参数）**：
        1. **10/13（77%）首发触发为 `step ≈ 112–131` 的 `stall`（`proprio=left_holding`）**：官方 DP 在左臂举高红块后会在交接前静默停顿 ~30 步等待右臂起手，触发冻结阈值 `stall_steps_threshold=25, stall_ee_disp_m=0.015`，进而执行 `resume_dp` 的 Flush+Re-seed（用 3 帧静止历史覆写观测队列）打断了 DP 原有的运动惯性，导致后续连续停滞或进入 `S2_handover` 破坏原轨迹。
        2. **3/13 首发触发为 `workspace_bound`**（`seeds 104, 112, 120`，其中 `seed=120` 因红柱上半截透视投影入紫色 `C` 区导致 3B 误判 `C` 并提前 `abort_ood_unreachable`）。
        3. **Go/No-Go 结论**：当前冻结参数在 `id_demo_clean` 下触发 `success_to_fail=13 > 2`，未通过 ID 零退化绿灯；后续需经人工批准后针对性调整 `stall_steps_threshold`（如放宽至 45–50 步或区分交接等待态）及 `re_grasp_anchor` 抓取 TCP 偏置。
22. **RoboTwin `demo_randomized` 极少数 seed 触发 `UnStableError` 导致评测中断**
    *   **现象**：`ood_demo_randomized` 全量评测在 `seed=205` 初始化随机杂物（`029_olive-oil`）时抛出 `envs.utils.create_actor.UnStableError`，导致评测进程中止。
    *   **解法**：在 [eval_paired.py](file:///home/xiyang/experiments/bi_tobotwin/scripts/eval_paired.py) 中增加单 seed 环境异常容错（非 `HaltConditionError` 时按 `episode_audit_log.schema.json` 合法枚举 `exit_reason="runtime_error"` 真实落盘并继续下一个 seed）与基于 JSONL 的断点续跑跳过逻辑，不增删任何固定 seed。

---

## 四、必须严格遵守的注意事项（红线与工程守则）

### 4.1 严禁私自修改的只读冻结文件
以下文件属于实验口径真理源，**未经人工明确书面批准，任何代码改动或调参都禁止修改它们**：
*   [configs/ours_frozen_v2.yaml](file:///home/xiyang/experiments/bi_tobotwin/configs/ours_frozen_v2.yaml)
*   [configs/eval_seeds_manifest.json](file:///home/xiyang/experiments/bi_tobotwin/configs/eval_seeds_manifest.json)（仅允许开跑前一次性回填 `environment_snapshot` 的路径与 SHA-256，**禁止增删任何 seed**）
*   `prompts/s3_compiler_meta_prompt.txt`、`prompts/s2_probe_system_prompt.txt`、`prompts/s2_probe_user_template.txt`、`prompts/s2_overlay_legends.json`
*   `schemas/stage_predicate_playbook.schema.json`、`schemas/episode_audit_log.schema.json`

### 4.2 五条不可突破的实验红线
1.  **System 3 严禁降级或伪造**：锁定 `gemini-helium`（已获人工书面批准由 `gemini-2.5-flash` 切换；`allow_model_fallback=False`、`cvr_max_repair_rounds=0`），API 重试耗尽必须停机汇报，**绝不切 `flash-lite`、绝不手写假 Playbook JSON、绝不生成自由 Python 代码**。
2.  **System 2 严禁多视角与自回归解码**：锁定单主视角 `head_camera` 裁切缩放 `336×196`（`min_pixels = max_pixels = 65856`），锁定 4-bit `Qwen/Qwen2.5-VL-3B-Instruct`，必须单次前向受限 logits 提取（**严禁 `model.generate()`**）。
3.  **零任务硬编码**：Python 业务源码中严禁写死 `red cube`、`blue pad` 等物体名、颜色或任务专属 `if` / Checker 补丁。
4.  **公平共享对比**：Baseline 与 Ours 必须共享**完全同一份冻结策略权重**（运行时校验 SHA-256 与 `requires_grad=False`）及**同一份 `EpisodeBudget(max_steps)`**（恢复原语每一步都真实计费）；交还控制权必须同时执行 **Flush Chunk + Re-seed Obs**。
5.  **真实审计与显存红线**：所有 JSONL 必须严格通过 `episode_audit_log.schema.json` 校验，记录真实 API 次数、真实 wall-clock 耗时与真实 NVML 进程显存（单卡共驻峰值须 `<= 22 GB`）。

### 4.3 录屏、调试与安全运维守则
*   **视频录制硬要求**：正式跑每一组（每个 `method × split`）时，**至少录制 3 条失败视频和 2 条成功视频**（已在 `scripts/eval_paired.py` 中默认设置 `--min-fail-videos 3 --min-success-videos 2`）。
*   **先小后大原则**：更换权重、修改适配器或排查 I/O 契约时，**一律先用 `--seeds 0 1 2` 跑 2–3 个 seed 并抽关键帧拼图目视核验**，确认行为正常后再放行 10-seed Sanity Check 或全量 30-seed 评测。
*   **凭据隔离**：SSH 密码、云平台 Token、`GEMINI_API_KEY` / `VERTEX_API_KEY` **严禁写入任何提交到 Git 的文档或脚本**，只保存在本地/云端被 `.gitignore` 忽略的 `.env` 中。
*   **文档语言规范**：本项目所有新建或更新文档一律使用中文撰写，代码标识符、路径、命令与通用缩写保留英文。

---

## 五、当前待排查与下一步决策清单

1.  **定位底层策略 `0/3` 根因（最高优先级）**：
    *   方向 A：排查我们的 `FrozenDPController` / `RoboTwinAdapter` 与 `MingC715/EnsembleVLA` 原版 `script/eval_policy.py`（含 `RGB/BGR`、`DPRunner` 观测更新时机、控制频率或 `seed` 分布）是否存在未发现的细微实现差异——最直接的方法是在云端 3090 上直接跑一遍 `/tmp/EnsembleVLA` 原生评测脚本对照 `seed=0, 1, 2`，立刻一锤定音区分“代码有 bug”还是“权重本身不行”。
    *   方向 B：若确认是社区 DP 权重本身弱/漂移，决策选择其一：
        *   用官方 `TianxingChen/RoboTwin2.0` 的 `aloha-agilex_clean_50.zip`（521 MB）在当前 3090 上重训同源 DP（200–300 epoch，约 1–1.8 小时）；
        *   或经书面确认后升级底层策略（如轻量 0.9B 基座 `2toINF/X-VLA-RoboTwin2`）或切换备选任务 `place_cans_plasticbox`（已有 `Arosy24/robotwin_dp` 600.ckpt）。
2.  **修复 SoM `C` 角标落点**：调整 [som_renderer.py](file:///home/xiyang/experiments/bi_tobotwin/src/vision/som_renderer.py) 后重新导出 `debug_som/` 目视确认。
3.  **打通 Stage 2 离线编译凭证**：已获书面批准切换至 `gemini-helium` 并复用 `.env.example` 凭证，完成 1 次离线编译与单卡 `<= 22 GB` 共驻显存压测。
