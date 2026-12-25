# RoboTwin 2.0 分层闭环实验：进度日志、历史复盘与排坑记录

> **维护说明**：本文档持续记录 `bi_tobotwin` 项目的真实实验进度、已验证的工程排坑经验，以及从上一代 v2.0 探路版本向 **IROS 2027 新版 MVP 计划**切换时的盘点清单。
> **当前最高规范**：以 [mvp_implementation_plan.md](mvp_implementation_plan.md) 为准（2026-12-25 替换旧版 v2.0 计划书）。
> **最后更新**：2026-12-25

---

## 一、历史 v2.0 探路实验总复盘（已完成，直接催生新版 MVP）

上一阶段（截至 2026-12-19）在云端单卡 RTX 3090 上完整跑通了 **v2.0 静态盲编 + 4 原子原语 + Flush/Re-seed 硬切** 闭环流程（`handover_block`，共 70 seeds / 140 episodes 全部落盘并通过 Schema 校验）。

### 1.1 v2.0 阶段完成情况

| 阶段 / 模块 | 状态 | 实测结果与关键产物 |
| :--- | :---: | :--- |
| **仿真与推理基础设施** | ✅ 已完成 | RoboTwin 2.0 / SAPIEN + `curobo` + `mplib` + 4-bit `Qwen2.5-VL-3B` + `diffusion_policy` 同卡共驻打通，11 项单元测试全绿，全局实测显存峰值 `15.14 GB` |
| **Stage 0：拆包与底层标定** | ✅ 已完成 | 官方自训单目 300 epoch DP（`handover_block_official_dp_300.ckpt`，SHA-256 `e42ad18b...`）完成 `D435 (320×240)` 拆包探针、工作空间标定（修正肩关节基座坐标与 `y_bounds=[-0.38, 0.28]`）与物理指尖夹爪读取修复 |
| **Stage 1：Baseline 摸底** | ✅ 已完成 | `id_demo_clean`（30 未见测试 seeds `100..129`）Baseline 取得 **`21/30 (70.0%)`**；`sanity_check_clean`（`seeds 0..2`）`3/3` |
| **Stage 2：v2.0 离线编译** | ✅ 已完成 | 离线单次静态编译 [playbooks/handover_block_v1.json](../playbooks/handover_block_v1.json)（`compile_api_calls=1, 44.4s`），云端 Tokenizer 校验与显存压测通过 |
| **Stage 3：140 局配对评测** | ✅ 已完成（触发反思升级） | 全量落盘 [logs/robotwin2_ours_frozen_v2.jsonl](../logs/robotwin2_ours_frozen_v2.jsonl)，3B 推理 P50 延迟 **`125–130 ms`**，但暴露 3 大核心瓶颈（见下表） |

### 1.2 v2.0 三切面核心实测数据（`handover_block`）

| 评测切面 | 配对种子数 | Baseline 成功率 | v2.0 Ours 成功率 | 状态转移（败→成 / 成→败 / 双成 / 双败） | 3B 延迟 P50 / P99 | 峰值显存 | 核心结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `id_demo_clean` | 30 (`100..129`) | **70.0%** (`21/30`) | **30.0%** (`9/30`) | `1 / 13 / 8 / 8` | `125.16 / 133.99 ms` | `14.1 GB` | **未过 ID 零退化**：`13` 例成→败中，`10/13` 由交接前正常停顿触发 `stall` + **硬切 Flush/Re-seed 破坏 DP 惯性**引起；`3/13` 由静态 `A/B/C` 透视误判/越界引起 |
| `ood_demo_randomized` | 30 (`200..229`) | **0.0%** (`0/30`) | **0.0%** (`0/30`) | `0 / 0 / 0 / 30` | `128.24 / 141.20 ms` | `15.1 GB` | 纯 `demo_clean` 单目 300 epoch DP 在强随机化下底线崩盘；v2.0 仅 `21` 次 `ik_unreachable_exit` + `4` 次 `abort_ood_unreachable` + `3` 次环境 `UnStableError`；`re_grasp_anchor` 存在抓取偏置 |
| `ood_zone_c_refusal` | 10 (`300..309`) | **0.0%** (`0/10`) | **100% 诚实安全拒答** | `0 / 0 / 0 / 10`（Baseline 全耗满 600 步） | `130.07 / 143.49 ms` | `14.1 GB` | **已验证优势保留项**：`abort_ood_unreachable=6` + `ik_unreachable_exit=4`，**0 伪成功、0 撞桌** |

### 1.3 从 v2.0 结论直接推导出的新版 MVP 改造方向
v2.0 的失败数据非常干净地指出了 4 个必须升级的根因，已全部吸收进 [mvp_implementation_plan.md](mvp_implementation_plan.md)：
1. **底座 DP 太弱且单视角**：单目 `head_camera` 300 epoch DP 在中间交接点会发呆 ~30 步且在 `demo_randomized` 下为 0% → **重训官方标准三路相机（顶视 + 双腕）+ EMA + 充分收敛的冻结 DP**。
2. **静态 `A/B/C` 盲编不知策略边界**：只看 1 张初始图编译既不知 DP 在哪翻车，也会把红块上半截透视误判入 C 区 → **升级为 System 3 策略接地编译（合法训练关键帧）+ 独立验证集失败校准补丁**。
3. **特权锚点与任务弱泛化**：旧版 `AnchorResolver` 默认 `sim_generic` 读取仿真 actor 位置且仅 4 个旧原语 → **严禁读取特权真值，改为 System 2 3B 语义谓词 + 深度图反投影真实 3D 坐标 + 5 个任务无关通用原语**。
4. **Flush + Re-seed 硬切导致 `10/13` 二次失败**：恢复后清空旧 chunk 并用静止帧覆盖 `obs_history` 严重打断 DP 速度流形 → **升级为不断流真实观测队列 + 锁住原语末尾前缀的扩散续写平滑交接（借鉴 RTC）**。

---

## 二、当前代码库 vs. 新版 MVP 计划书盘点（复用与待改造项）

| 模块 | 仓库现有实现（v2.0） | 面向新版 MVP 的状态 | 下一步改造动作 |
| :--- | :--- | :---: | :--- |
| **仿真适配与计费**<br>`src/env/robotwin_adapter.py` | 已有 `EpisodeBudget`、Aloha-AgileX 肩关节坐标修正、物理夹爪 `fl_joint7/8` 读取、`curobo float32` 干跑、Zone C 放置 | 🟡 **部分复用，需去特权化** | 移除/封禁 `discover_tabletop_actors()` 供策略与原语调用的路径；确保暴露三路 RGB + `head_camera` Depth + 相机内外参 + 14D 编码器 |
| **IK 安全门控**<br>`src/primitives/ik_checker.py` | 零副作用 IK 链预检已验证（Zone C 10/10 安全拒答） | 🟢 **高复用** | 保留并适配新版 5 通用原语的碰撞与可达性预检 |
| **底座 DP 控制器**<br>`src/policy/dp_handoff_controller.py` | 支持冻结断言与单步弹栈，但当前交接为 `Flush + Re-seed` 硬切且无多采样方差监控 | 🔴 **需核心升级** | 支持官方三路相机 + EMA 权重；保留硬切模式（作第 2/3 组对照），新增**不断流观测队列 + 末尾前缀续写平滑交接**（第 4 组）与**多采样方差异常触发** |
| **通用恢复原语**<br>`src/primitives/recovery_primitives.py` | 4 个旧原语（`retract_safe` / `re_grasp_anchor` / `release_and_align` / `resume_dp`）+ `sim_generic` 锚点 | 🔴 **需重构** | 升级为跨任务共享的 5 个参数化通用原语：`release_and_retreat`、`yield_to_safe`、`align_to_pose`、`push_to_region`、`grasp_target`；坐标仅来自 RGB-D 反投影 |
| **System 2 视觉与路由**<br>`src/vlm/qwen3b_probe.py`<br>`src/vision/som_renderer.py`<br>`src/router/playbook_router.py` | 4-bit Qwen2.5-VL-3B 单次前向受限 logits（~125 ms）+ 静态 3 区 SoM + `EventGate` | 🔴 **需升级** | 升级为：`是/否` 语义谓词判断 + 目标 2D 点/框定位 + 深度中位数反投影真实 3D 坐标；引入 DP 多采样方差触发条件 |
| **System 3 离线编译**<br>`src/vlm/s3_compiler.py`<br>`scripts/compile_playbook.py` | 仅支持单张初始图一次静态编译（`cvr_max_repair_rounds=0`） | 🔴 **需升级** | 接入 `Gemini 4 Neon (Medium)`；支持输入 DP 合法训练关键帧 + 校准集失败多帧切片生成通用规则补丁并固化只读版本 |
| **竞品基线**<br>*(新增)* | 暂无 | ⚪ **待新建** | 精读 `AgentChord`（`EDEM-AI/AgentChord`）并移植 `AgentChord-Adapted` 静态预编译与硬切换基线至 RoboTwin 2.0 |
| **种子隔离与审计**<br>`configs/eval_seeds_manifest.json`<br>`src/audit.py`<br>`scripts/eval_paired.py` | 已有配对评测、JSONL Schema 审计、NVML 显存监控、自动录屏、断点续跑 | 🟡 **复用并扩展** | 拆分为物理隔离的**校准种子集**与**独立测试种子集**（阶段 0：10/20；阶段 1：15/50 + 10 不可达）；新增**交接瞬间最大关节角加速度峰值**与**交接后 30 步存活率**指标 |

---

## 三、已验证的工程踩坑与排坑记录（跨版本通用经验）

### 3.1 系统、驱动与依赖环境
1. **`apt-get update` 卡死**：禁用容器内 `cuda-ubuntu2204-x86_64.list`，切换清华源并加 `-o Acquire::ForceIPv4=true -o Acquire::Languages=none --no-install-recommends`。
2. **无头容器 Vulkan 报错 `ERROR_INCOMPATIBLE_DRIVER`**：将 `/usr/share/vulkan/icd.d/nvidia_icd.json` 的 `library_path` 设为 **`libEGL_nvidia.so.0`**（而非 `libGLX_nvidia.so.0`）。
3. **`bitsandbytes>=0.45` 暗升 `torch>=2.6 + cu13`（高危）**：若复用 `torch 2.5.1+cu124` + 自编译 `curobo`/`pytorch3d`，需强锁 `bitsandbytes==0.45.5`、`numpy==1.26.4`、`transformers>=4.49,<5.0`、`accelerate>=1.0,<1.12`。
4. **`hf_transfer` 拉大 zip 假死**：改用 `aria2c -c -x 16 -s 16` 逐包断点续传。
5. **`diffusion_policy` editable 安装找不到顶层包**：通过 `site-packages/diffusion_policy_vendor.pth` 显式暴露源码目录。
6. **`envs.handover_block` 导入期强依赖 `objects.zip`**：即便 `demo_clean` 仅用基础几何体，导入环境仍读取 `assets/objects/objaverse/list.json`，需完整解压 `objects.zip`。

### 3.2 RoboTwin 2.0 / SAPIEN / 策略接口核心坑点
7. **不同 DP 权重的相机传感器与视角契约差异（高危）**：任何新权重上跑前，先跑 `scripts/inspect_ckpt.py` 核对 `obs_shape_meta` 分辨率、相机列表（单目 `L515` vs `D435` vs 三路相机）与图像值域。
8. **Aloha-AgileX 双臂肩关节基座坐标误读**：双臂共用根 URDF 实体，`left/right_entity_origion_pose.p` 返回底盘原点；必须读 `left_arm_joints[0]` / `right_arm_joints[0]` 的父连杆世界坐标（左 `[-0.297, -0.420, 0.782]`，右 `[0.306, -0.419, 0.781]`），桌面实测 `max_arm_reach ≈ 0.70 m`。
9. **Aloha-AgileX 初始归位态 `y ≈ -0.314`**：工作空间 `y_bounds` 下界需放宽至 `-0.38`，避免起步误触发越界。
10. **`curobo` 干跑规划 `float64` 报错**：调用 `plan_arm_path_dry_run` 前必须将 `last_qpos` 显式转为 `np.float32`。
11. **`endpose.left/right_gripper` 是控制指令值而非物理开度（重大根因！）**：发合爪指令即瞬间变 `0.0`，无论是否抓到物体；必须读取 `fl_joint7/8` 与 `fr_joint7/8` 归一化物理指尖开度判断是否真实抓持，同时保持喂给 DP 的 `qpos_14` 与训练契约一致。
12. **`demo_randomized` 极少数 seed 抛出 `UnStableError`**：初始化随机杂物偶发物理不稳定，评测框架已做单 seed `runtime_error` 容错落盘与断点续跑，不中断整批任务。
13. **长回合耗时与视频抽帧内存**：600 步失败回合含大量 `mplib TOPP` 计算，调试期先用 `--seeds` 小批量验证；拼关键帧使用 `ffmpeg` 避免 `imageio` 全帧载入 OOM。
14. **远程 SSH 中 `pkill -f` 误杀自身**：优先用 `pkill -x` 或显式排除 `$$`。

---

## 四、下一步行动（按新版 MVP 计划第 1 周启动）

1. **修复并锁定底座 DP（最高优先级）**：在共享 96 GB 显卡上遵守显存礼仪，按 RoboTwin 2.0 官方标准三路相机配置（顶视 + 左腕 + 右腕 + EMA + `horizon=16`）重训 `transfer`（`handover_block`）冻结 DP，在 `demo_clean` 验收稳定 **60%~80%+**（消除中间交接停滞）。
2. **移植头号竞品 `AgentChord-Adapted`**：精读 `arXiv:2605.11951` 与 `EDEM-AI/AgentChord`，不装 EmbodiChain，直接将其静态预编译与硬切换机制移植到 RoboTwin 2.0 与同一份冻结 DP 上。
3. **升级仓库代码骨架并跑通阶段 0 探路（30 个必败种子：10 校准 / 20 测试）**：完成无特权 RGB-D 3D 定位、5 个通用原语、System 3 关键帧+失败校准补丁、以及不断流观测+前缀续写平滑交接的 Go/Stop 验证。
