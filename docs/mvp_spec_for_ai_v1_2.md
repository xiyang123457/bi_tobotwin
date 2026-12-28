# AI 编程代理专用：`bi_tobotwin` 恢复编译框架 MVP 工程实施规范书（v1.2）

> [!CAUTION]
> **面向执行 AI 的最高指令（READ FIRST — NON-NEGOTIABLE）**：
> 1. **强制接管阅读顺序**：动手修改任何代码或执行远端命令前，必须依次通读 `AGENTS.md` → `EXP_LEDGER.md` → `EXP_PLAN.md` → `PITFALLS.md`（重点 #14、#24–#27）与本规范书。
> 2. **强契约锁定**：凡标注 `LOCKED` / `MUST` / `MUST NOT` 的条目为强约束，**严禁擅自更改模型、跳过门禁、删减防作弊守卫或堆砌未批准消融（如本轮严禁擅自引入 4B/7B/8B 对比）**。
> 3. **未知上游路径核验**：凡标注 `VERIFY_IN_GATE_0` 的上游脚本、字段名或点云格式（尤其是 RoboTwin 2.0 官方 `DP3` 代码路径与输入契约），**必须在 Gate 0 先实读代码核对**，严禁凭空猜测或硬编码。
> 4. **授权范围**：用户已明确授权升级至 **`v1.2`**，允许按本规范修改 `constants.yaml`、`tasks_mvp.yaml`、`run_eval.py`、`anomaly_detector.py`、`playbook_router.py`、`qwen3b_client.py`、`compiler_neon.py`、`agentchord_adapted.py`、`patch_validator.py`、`demo_keyframe_extractor.py`、`audit_anti_cheat.py` 并新增 `frozen_dp3_runner.py`；修改完成并通过全部审计与单测后，**必须立即生成并锁定 `.exp_audit/baseline_sha256_v1_2.txt`**，此后进入不可变契约锁死态。
> 5. **红线遇阻即停**：严禁偷读仿真特权真值、严禁 `try/except: pass` 静默吞错、严禁在测试集上调参或改规则；命中任何 `HARD STOP` 或未预料阻塞，立刻停止并附实测证据汇报人类。

---

## 0. 全局锁死常量表（Global Constants — `v1.2`）

与 [mvp_implementation_plan_v1_2.md](./mvp_implementation_plan_v1_2.md) 100% 对齐，禁止漂移：

| 约束项 | 锁死值（`LOCKED`） | 红线说明 |
| :--- | :--- | :--- |
| **MVP / Schema 版本** | `mvp_version: "v1.2"`，`schema_version: "1.2"` | 向下兼容旧 `v1.0`/`v1.1` 字段，但新编译手册强制输出 `schema_version: "1.2"` |
| **目标会议与平台** | IROS 2027（2027-03-01）；RoboTwin 2.0 / SAPIEN（Aloha-AgileX 14D） | 仅使用 `CleanObsWrapper` 白名单非特权观测 |
| **服务器 04 算力与路径** | `yangxi@219.230.77.42`，仅允许 **GPU 0 / GPU 1**；单进程在线峰值显存 **`<= 15.0 GB`** | 启动前必跑 `nvidia-smi` / `pick_safe_gpu` 并显式设 `CUDA_VISIBLE_DEVICES`；数据/权重/缓存一律在 `/mnt/sda/students/yangxi`，严禁写 `/home/yangxi` 大文件或 `/mnt/nvme0n1`，严禁 `sudo` |
| **System 3（云端离线）** | `gemini-4-neon`，`thinking_level: "MEDIUM"`，`allow_model_fallback: false` | **仅在可连外网的本地 Windows 端调用**，同步冻结 JSON 至服务器 04；严禁打印/提交 `.env` 密钥 |
| **System 2（本地边缘）** | **`Qwen/Qwen2.5-VL-3B-Instruct`（4-bit `bnb_nf4`）**，离线加载（`HF_HUB_OFFLINE=1`） | 沿用服务器已缓存模型，**不升级 `transformers` 防破坏 `curobo`**；目标端到端平均路由延迟 **`< 100.0 ms`**；本轮不做 4B/7B/8B 消融 |
| **System 1（阶段 0 主底座）** | **冻结 `DP3`（3D Diffusion Policy）** on **`stack_blocks_two`**（用 **`demo_randomized` 或 `clean+randomized` 混合数据**训练后权重 100% 冻结，DDIM 扩散） | 严禁“仅用 `demo_clean` 训 `DP3` 再直接测满桌杂物 `demo_randomized`”导致 `~5%` 失明抖动；保留 `FrozenDPRunner`；阶段 0 前必验纯 `DP3` 在未见 `demo_randomized` 种子上具备 **`35%–75%`** 有效 Basin |
| **阶段 0 数据切分** | `stack_blocks_two`（`demo_randomized` 全新未见种子）：**10 必败校准种子** + **20 必败独立测试种子** + **5 正常成功零误伤核验种子** | 物理隔离 JSON + SHA-256 校验；校准与规则修补严禁触碰 `test` 种子 |
| **阶段 1 与公开 VLA 底座** | 阶段 1（3 任务：15 calib / 50 test / 10 OOD 不可达）与公开现成 VLA 底座（`cotrain_ckpt` / `RDT-1B`）**均延后至阶段 0 过关后由人类拍板** | 本轮**不折腾公开 VLA 底座、不写 `RDT-1B` 适配代码**，100% 聚焦主线闭环 |
| **依赖版本防踩坑** | 严禁升级 `torch 2.5.1+cu124`、`bitsandbytes==0.45.5`、`numpy==1.26.4`、`transformers>=4.49,<5.0` | 防止暗升破坏 `curobo` / `pytorch3d`（见 `PITFALLS.md` #14） |

---

## 1. 强制仓库目录结构与 `v1.2` 变更范围

仅允许在既有 `recovery_mvp/` 骨架内按职责增量扩展，**严禁修改只读归档目录 `archive_v2/`、`logs/` 与历史冻结手册 `playbooks/handover_block/v1_1/`**：

```text
d:\experiments\bi_tobotwin\
├── AGENTS.md / EXP_PLAN.md / EXP_LEDGER.md / PITFALLS.md
├── .exp_audit/
│   ├── baseline_sha256_v1_1.txt          # [只读归档] v1.1 锁定快照
│   └── baseline_sha256_v1_2.txt          # [本轮新建并锁定] v1.2 全部不可变文件哈希
├── docs/
│   ├── mvp_implementation_plan_v1_2.md   # [已锁定] 人看版计划书 v1.2
│   └── mvp_spec_for_ai_v1_2.md           # [本文件] AI 工程规范书 v1.2
└── recovery_mvp/
    ├── configs/
    │   ├── constants.yaml                # [升级 v1.2] 新增振荡阈值、物理否决硬件常量、DP3 配置段
    │   ├── tasks_mvp.yaml                # [升级 v1.2] 注册 stack_blocks_two（核对官方 max_steps）
    │   └── seeds/
    │       ├── stack_blocks_two_stage0_calib.json   # 10 必败校准种子（锁 SHA-256）
    │       ├── stack_blocks_two_stage0_test.json    # 20 必败测试种子（锁 SHA-256）
    │       └── stack_blocks_two_stage0_clean_sanity.json # 5 正常成功零误伤核验种子
    ├── env_wrapper/
    │   ├── clean_obs_wrapper.py          # [谨慎扩展] 仅允许补充合法非特权相机深度/内外参（若 DP3 需要）
    │   ├── budgeted_env_wrapper.py       # 唯一全局步数计数器（不变）
    │   └── grounding_3d.py               # 合法 2D+Depth 3D 反投影 + FK 世界坐标→像素投影工具（新增）
    ├── system1/
    │   ├── frozen_dp_runner.py           # [保持兼容] 现有 2D-DP 适配器（严禁破坏）
    │   ├── frozen_dp3_runner.py          # [本轮新增] 冻结 DP3 适配器（与 FrozenDPRunner 同接口协议）
    │   ├── inpainting_handoff.py         # 兼容 DP 与 DP3 的 DDIM 前缀续写交接
    │   ├── ik_safety_gate.py             # IK + 碰撞安全预检（不变）
    │   └── universal_primitives.py       # 5 通用原语（零任务私货，严禁硬编码任务/颜色/坐标）
    ├── system2/
    │   ├── anomaly_detector.py           # [升级 v1.2] 新增持续低效振荡检测 + 真实标定 tau_var 接入
    │   ├── playbook_router.py            # [升级 v1.2] 模态分流 + 物理一票否决 + 腕部/FK-ROI + 惰性短路
    │   └── qwen3b_client.py              # [升级 v1.2] 支持 FK-ROI 裁剪输入与复用帧缓存
    ├── system3/
    │   ├── demo_keyframe_extractor.py    # [修复 v1.2] 按阶段主动臂/合法 RGB-D 统计提取 basin_center_xyz
    │   ├── compiler_neon.py              # [升级 v1.2] 输出 Schema v1.2 模态分流与物理否决声明
    │   ├── agentchord_adapted.py         # [公平对齐] 保持静态盲编基准公平性（同底座、同原语、同 3B）
    │   └── patch_validator.py            # [升级 v1.2] 校验 v1.2 Schema 字段与防物体尺寸硬编码约束
    ├── playbooks/
    │   └── stack_blocks_two/v1_2/        # 冻结 agentchord_static.json 与 playbook_genK.json（附 .sha256）
    ├── scripts/
    │   ├── audit_anti_cheat.py           # [升级 v1.2] 增加 DP3 零特权点云与 v1.2 Schema 静态审计
    │   ├── diag_3d_grounding.py          # 适配 stack_blocks_two 合法 3D 定位误差体检（< 2.5 cm）
    │   ├── run_calibration.py            # 仅读 calib 划分；支持 --policy_type dp|dp3 与 tau_var 演示标定
    │   ├── run_eval.py                   # [修复 v1.2] 补齐 random.seed(seed) 隔离；支持 --policy_type dp|dp3
    │   └── summarize_metrics.py          # 自动统计 5+2 项指标并输出 PASS / FIX / HARD STOP
    └── tests/
        └── test_v1_2_core_fixes.py       # [本轮新增] 覆盖振荡检测、物理否决、FK-ROI、主动臂锚点、DP3 点云守卫
```

---

## 2. 防作弊与防泄露代码守卫（Hard Guards — 代码级强制执行）

1. **Guard 1A · 零特权状态隔离（继承并强化）**：
   - `system1/`、`system2/`、`system3/` 仅允许接收经 `assert_clean_obs()` 校验的白名单字典；严禁调用 `get_privileged_eval_hooks()`、SAPIEN `actor.get_pose()`、物体碰撞盒真值或物理接触真值标签。
2. **Guard 1B · `DP3` 零特权点云铁律（`v1.2` 新增，最高危审查点）**：
   - `FrozenDP3Runner` 输入的 3D 点云 **MUST** 100% 仅由合法相机 RGB-D 深度图 + 标定相机内外参反投影 + 固定机器人工作空间包围盒裁剪 + FPS/随机下采样生成；
   - **MUST NOT** 使用仿真器生成的物体实例分割真值掩码（GT segmentation mask）、物体真值包围盒裁剪、或仿真器内部 mesh 采样点云。
   - 若上游 RoboTwin 2.0 官方 `DP3` 训练/推理代码存在特权点云分支（`VERIFY_IN_GATE_0`），必须确认并锁定在纯深度反投影非特权分支上；若发现官方配置默认依赖特权掩码，**立刻停机并附代码证据汇报人类拍板**。
3. **Guard 1C · 物理一票否决零特权真值铁律（`v1.2` 新增）**：
   - 物理否决仅允许使用以下 3 类真机合法信号：① 物理指尖开度编码器（`gripper_opening_left/right`）；② 关节编码器 + URDF 正运动学算出的末端世界坐标（`ee_pose_left/right`）；③ 由 `grounding_3d.py` 经合法 RGB 2D 定位 + 深度中位数反投影估计出的目标坐标 `p_obj_est`（严禁任何路径回退读取仿真器物体 GT 坐标）。
   - **单向否决原则**：`physical_veto` **ONLY** 用于将物理上绝不可能成立的接触谓词短路否决为 `False`，严禁跳过视觉直接肯定 `True`（除非谓词显式声明 `check_type == "proprio_only"` 且仅测纯粹机器人自身状态如“夹爪已完全张开”）。
4. **Guard 2 · 全局统一步数预算**：
   - `total_steps == dp_steps + primitive_steps <= task.max_steps`（`stack_blocks_two` 的 `max_steps` 必须在 Gate 0B 核对 RoboTwin 2.0 官方 `_eval_step_limit.yml`：`VERIFY_IN_GATE_0`）。
5. **Guard 3 · 数据/种子物理隔离与只读哈希锁**：
   - 断言 `set(calib) & set(test) == set()` 与 `set(sanity) & set(test) == set()`；
   - `run_eval.py` 强制校验手册 `"frozen": true` 及 `.sha256` 匹配；`tau_var` 标定仅允许读取冻结底座的合法训练演示（`demo_clean` 演示目录），严禁读取测试集。
6. **Guard 4 · AST 静态防硬编码与防物体尺寸作弊扫描（`audit_anti_cheat.py` 升级）**：
   - 扫描 `universal_primitives.py`、`playbook_router.py`、`anomaly_detector.py`、`frozen_dp3_runner.py`，禁止出现任务名字符串（`handover_block` / `stack_blocks_two` 等）、颜色硬编码、或 SAPIEN 特权 API；
   - `patch_validator.py` 校验 `physical_veto` 字段：**禁止**手册填写自定义 `min_object_width_m` 类物体尺寸阈值（空爪下限强制唯一绑定 `constants.yaml` 中的硬件机械死区常量 `d_empty_default_m`）；`max_ee_to_obj_dist_m` 仅允许宽松物理安全上界区间 `[0.10, 0.20]`。
7. **Guard 5 · 显存、随机性隔离与零漂移归因**：
   - 每次回合启动前**必须**同步重置 `random.seed(seed)`、`np.random.seed(seed)`、`torch.manual_seed(seed)`、`torch.cuda.manual_seed_all(seed)`；
   - `sample_action_chunks()`（含 `DP` 与 `DP3`）必须使用独立局部 `torch.Generator(device=device)`，严禁污染全局 CUDA RNG；
   - 统计有效救回率时，凡 `num_triggers == 0` 且 `primitive_steps == 0` 的成功局**必须标记为 `non_recovery_drift_success` 且严禁计入 Recovery 救回分子**。

---

## 3. 核心数据结构与接口契约（`v1.2` Locked Schemas & APIs）

### 3.1 Schema `v1.2`：模态分流谓词与物理一票否决契约

在 Playbook JSON 每个 `stage` 的 `visual_predicates` 数组中（保持键名兼容或别名读取），每条谓词遵循以下 `schema_version: "1.2"` 强校验结构：

```json
{
  "pred_id": "p_left_holding_target",
  "check_type": "veto_then_vlm",
  "physical_veto": {
    "arm": "left",
    "require_non_empty_gripper": true,
    "max_ee_to_obj_dist_m": 0.12
  },
  "camera": "left_wrist",
  "roi_mode": "full",
  "question_yn": "Is the target object visible between the gripper fingers?",
  "yes_threshold": 0.60
}
```

**字段强约束与校验规则（写入 `patch_validator.py` 与 `compiler_neon.py`）**：
- `check_type`（`LOCKED` 枚举，缺省兼容旧版为 `"vlm_only"`）：
  - `"proprio_only"`：仅依赖合法本体状态（如 `proprio_cond` 校验指定臂是否空闭/张开），`< 1 ms` 返回，**绝不调用 VLM**（此时允许省略 `question_yn`）。
  - `"veto_then_vlm"`：所有抓持/接触/携带类谓词**必须**声明为此类型；必须附带 `physical_veto` 对象，且 `camera` 优先绑定对应臂腕部相机（`"left_wrist"` / `"right_wrist"`）或 `roi_mode: "fk_ee_crop"`。
  - `"vlm_only"`：纯宏观视觉语义（倾倒、放歪、叠放偏离、卡边、双臂互挡等本体不可观测状态），允许用 `"head_camera"`、腕部相机或 `"fk_ee_crop"`。
- `physical_veto`（当 `check_type == "veto_then_vlm"` 时必填）：
  - `arm`: `"left" | "right"`（必填）。
  - `require_non_empty_gripper`: `bool`（默认 `true`）。判定逻辑：若 `gripper_width_m(arm) < d_empty_default_m`（硬件空闭死区，来自 `constants.yaml`）**且** `not steady_hold[arm]` → **立刻一票否决返回 `False`（`< 1 ms`，不调用 VLM，日志记录 `veto_reason="empty_gripper"`）**。
  - `max_ee_to_obj_dist_m`: `float | null`，若提供则**必须**落在 `[0.10, 0.20]`（宽松物理包络上界，严禁写死具体物体尺寸）。判定逻辑：仅当已有合法 RGB-D 反投影 `p_obj_est` 且 `||p_ee(arm) - p_obj_est||_2 > max_ee_to_obj_dist_m` → **立刻一票否决返回 `False`（日志记录 `veto_reason="ee_obj_far"`）**。
- `roi_mode`（`LOCKED` 枚举，默认 `"full"`）：
  - `"full"`：使用对应 `camera` 完整帧；
  - `"fk_ee_crop"`：使用 `grounding_3d.py` 新增函数 `project_world_point_to_pixel(ee_xyz, intrinsics, extrinsics)` 将指定臂末端世界坐标投影至 `head_camera` 像素 `(u, v)`，裁切以 `(u, v)` 为中心的正方形 ROI（如边长 `min(H, W) * 0.45`，边界安全裁剪并 resize），供 3B 近距判卡边/局部接触（**零额外检测器开销，`< 1 ms`**）。

**`PlaybookRouter.route()` 惰性短路执行顺序（`LOCKED` — 必须修复旧版顺序倒置问题）**：
1. 先检查 `retry_count_gte` 触发的 `SAFE_ABORT`（0 延迟）；
2. `sync_stage()` 优先用本体持物态 + 关节锚点距离同步阶段，仅在确需推进且未被物理否决时按需查视觉谓词；
3. 按 `priority` 从小到大扫描候选 `recovery_rules`（**惰性求值，绝不提前无脑全量跑完整个 stage 的所有谓词！**）：
   - 先过滤 `anomaly_types` 与 `retry_count_lt`；
   - 对命中规则实际引用的 `pred_id`：
     - **Step A**：先执行 `< 1 ms` 的 `require_non_empty_gripper` 物理否决（若否决为 `False`，直接短路，不调 3B、不跑 2D 定位）；
     - **Step B**：若规则本身或 `physical_veto.max_ee_to_obj_dist_m` 需要 `p_obj_est`，才按需执行一次 2D 定位 + 深度反投影（本帧缓存复用）并校验 `max_ee_to_obj_dist_m` 否决；
     - **Step C**：仅当物理未能否决（处于灰区）或 `check_type == "vlm_only"` 时，才调用 `Qwen3BClient.eval_yn_predicate()`（自动按 `camera` 与 `roi_mode` 取图并复用帧缓存）；
4. 全部谓词与 `geometry_cond` 满足即命中返回；日志完整记录 `vlm_calls_count`、`physical_veto_hits`、`latency_ms`。

### 3.2 持续低效振荡检测与真实 `tau_var` 标定契约（`anomaly_detector.py` & `constants.yaml`）

在 `DualSourceAnomalyDetector` 中新增任务无关的第 5 类异常 `anomaly_type = "oscillation"`：
- **滑动窗口定义**（全部写死进 `constants.yaml -> system2.anomaly_detector`）：
  - `osc_window_steps: 35`（关节角滑动窗口长度 $W$，仅看 12 维双臂关节 `arm_qpos`）；
  - 累计路程：$L_t = \sum_{i=t-W+1}^{t} \|q_i^{\text{arm}} - q_{i-1}^{\text{arm}}\|_2$；
  - 净位移：$D_t = \|q_t^{\text{arm}} - q_{t-W}^{\text{arm}}\|_2$；
  - 净位移效率：$\eta_t = D_t / \max(L_t, 10^{-6})$；
  - 单步判定条件：`L_t > osc_min_path_len_rad`（默认 `0.15`） **AND** `eta_t < osc_max_efficiency`（默认 `0.25`）；
  - **防误伤持续门槛**：上述条件必须**连续满足 `osc_consecutive_steps` 步**（默认 `55`，落在 `[50, 60]`，显著高于正常交接/减速瞬态的 `20–23` 步）才触发 `AnomalyEvent(triggered=True, anomaly_type="oscillation", ...)`；
  - 触发恢复交接后，通过既有 `on_handoff()` 清零振荡计数并遵守 `cooldown_steps` 保护。
- **真实标定 `tau_var`**：
  - 废除硬编码默认占位值 `0.12`；
  - `run_calibration.py` 新增 `--mode calibrate-tau-var`（或集成在 `mine-seeds` 前置步）：在冻结底座的合法训练演示（采样 `20` 条与底座训练同分布的合法演示关键帧）上调用 `runner.sample_action_chunks(n_samples=4)`，用既有 `calibrate_tau_var_from_demos(demo_sigmas, quantile=0.95, multiplier=1.25)` 计算真实 `tau_var`，写入 `playbooks/<task>/v1_2/calibrated_detector_params.json`（连同 `ckpt_sha256` 锁定），供 `G2 / G3 / G4` 公平共享！
- **Playbook 兼容**：`compiler_neon.py`、`agentchord_adapted.py`、`patch_validator.py` 的合法 `anomaly_types` 白名单同步扩展为 `["stall", "oscillation", "empty_grasp", "slip", "dp_high_variance"]`。

### 3.3 主动臂关键帧锚点提取契约（`demo_keyframe_extractor.py`）

修复现状只读取 `left_ee_poses` 的 Bug：
- 对每个检测到的关键帧索引 $k$（窗口 $[k-5, k+5]$）：
  1. 从合法本体轨迹统计左右臂各自在该阶段窗口内的关节运动量 $\Delta q_L, \Delta q_R$ 与夹爪闭合/变化活跃度，自动判定该阶段的**主动臂（`active_arm: "left" | "right" | "both"`）**；
  2. 若 `active_arm == "left"`，用合法 `left_ee_poses` 统计 `basin_center_xyz`；若 `active_arm == "right"`，用合法 `right_ee_poses` 统计；若为双臂协同交接（`both`），取双臂末端中点或带夹爪闭合侧末端统计（具体 HDF5 键名若 `stack_blocks_two` 演示格式有差异，标 `VERIFY_IN_GATE_0` 先检查真实 HDF5 结构）；
  3. 同步在 `StageKeyframeStats` 与导出 JSON 中记录 `active_arm` 与 `reference_qpos_mean_14d` / `std_14d`，供云端 System 3 与 `PlaybookRouter.sync_stage()` 使用。

### 3.4 `FrozenDP3Runner` 冻结底座适配器接口契约（`recovery_mvp/system1/frozen_dp3_runner.py`）

与现有 `FrozenDPRunner` 保持 **100% 同构协议**，使 `inpainting_handoff.py` 与 `run_eval.py` 通过 `--policy_type dp|dp3` 零侵入切换：

```python
class FrozenDP3Runner:
    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        robotwin_root: str | Path | None = None,
        require_ema: bool = True,
        device: str = "cuda:0",
    ) -> "FrozenDP3Runner": ...

    def assert_frozen(self) -> None: ...  # 断言全部参数 requires_grad == False 且 eval()
    def reset_episode(self, init_obs: dict[str, Any]) -> None: ...
    def push_obs(self, clean_obs: dict[str, Any]) -> None: ...
    def reseed_static_obs(self, obs: dict[str, Any]) -> None: ...
    def replace_action_queue(self, actions_k_x_14: np.ndarray) -> None: ...
    def build_point_cloud_from_clean_obs(self, clean_obs: dict[str, Any]) -> np.ndarray:
        """[Guard 1B] 仅从合法 depth + intrinsics/extrinsics + 固定工作空间框裁剪 + 下采样构建 (N, 3/6) 点云。
        具体相机组合、工作空间裁剪范围与点数 N 须在 Gate 0B 对齐 RoboTwin 官方 DP3 配置（VERIFY_IN_GATE_0）。"""
    def supports_internal_diffusion(self) -> bool: ...
    def get_ddim_scheduler(self) -> Any | None: ...
    def encode_global_cond(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor: ...
    def normalize_actions(self, actions_14d: np.ndarray) -> torch.Tensor: ...
    def unnormalize_actions(self, nactions: torch.Tensor) -> np.ndarray: ...
    def predict_action_chunk(self, *, generator: torch.Generator | None = None) -> np.ndarray: ...
    def sample_action_chunks(self, *, n_samples: int = 4, generator: torch.Generator | None = None) -> tuple[np.ndarray, float]:
        """必须使用独立局部 torch.Generator，严禁污染全局 CUDA RNG 流！"""
    def get_next_action(self, clean_obs: dict[str, Any], *, already_pushed: bool = False) -> tuple[np.ndarray, bool]: ...
```

---

## 4. 对照矩阵、统一 CLI、日志 Schema 与锁定指标公式

### 4.1 阶段 0 实验组映射表（与人看版完全一一对应）

| Group ID | 人看版中文名 | 唯一差异开关 | 严格共享锁定资产 |
| :--- | :--- | :--- | :--- |
| `G1_base_frozen` | 1. 原始冻结底座基准组 | `enable_recovery=False` | 锁定 `DP3` 权重 SHA-256、全局步数预算 |
| `G2_static_blind_hardcut` | 2. 静态盲编硬切组 *(AgentChord 移植)* | `playbook=agentchord_static.json`（静态盲编、纯俯视谓词）, `handoff=hard_cut` | 同 `DP3`、同 `tau_var`、同 5 原语、同 IK 门控、同 3B、同 `Gemini 4 Neon Medium` |
| `G3_calib_typed_hardcut` | 3. 校准分流硬切组 | `playbook=playbook_genK.json`（关键帧对齐 + 10 种子校准 + **`v1.2` 模态分流与物理否决/腕部聚焦**）, `handoff=hard_cut` | 同 `DP3`、同 `tau_var`、同 5 原语、同 IK 门控、同 3B |
| `G4_calib_typed_inpainting` | 4. 校准分流平滑交接组 *(完整 `v1.2`)* | **唯一改动**：`handoff=inpainting`（不断流观测队列 + `k_prefix=4` 软掩码 DDIM 续写） | 与 `G3` 100% 共享同一份冻结 `playbook_genK.json` 与全部组件 |

### 4.2 统一评测 CLI 与 JSONL 日志 Schema

```bash
# 服务器 04 远端评测（GPU 0/1 先选空闲卡）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=<0|1> \
python recovery_mvp/scripts/run_eval.py \
  --task stack_blocks_two \
  --policy_type dp3 \
  --ckpt /mnt/sda/students/yangxi/ckpts/<dp3_locked.ckpt> \
  --group <G1_base_frozen|G2_static_blind_hardcut|G3_calib_typed_hardcut|G4_calib_typed_inpainting> \
  --split <stage0_test|stage0_clean_sanity> \
  --playbook <frozen_json_or_none> \
  --detector_params recovery_mvp/playbooks/stack_blocks_two/v1_2/calibrated_detector_params.json \
  --out_dir /mnt/sda/students/yangxi/outputs/v1_2_stage0_stack_blocks_two
```

**每回合强制写入 JSONL 字段**（严禁缺项）：
`task`, `policy_type`, `group`, `split`, `seed`, `ckpt_sha256`, `playbook_sha256`, `seeds_sha256`, `success`, `effective_recovery_success`（仅当 `success and num_triggers > 0 and primitive_steps > 0`）, `non_recovery_drift_success`, `total_steps`, `dp_steps`, `primitive_steps`, `max_steps`, `num_triggers`, `trigger_types`, `vlm_calls_total`, `physical_veto_hits`, `mean_route_latency_ms`, `p95_route_latency_ms`, `peak_handoff_acc_rad_s2`, `survival_at_30`, `safe_abort`, `abort_reason`, `peak_vram_gb`, `runtime_error`。

### 4.3 锁定指标公式
1. **有效救回成功率（`Effective_SR`）**：$\frac{1}{N_{\text{test}}}\sum_{i=1}^{N_{\text{test}}} \mathbb{I}[\text{success}_i \land \text{num\_triggers}_i > 0 \land \text{primitive\_steps}_i > 0]$（彻底杜绝跨回合漂移混水摸鱼）。
2. **交接最大角加速度峰值（`PeakHandoffAcc`）**：交回控制权后前 5 步窗口内 $\max_{t \in [t_h, t_h+4]} \max_{j \in \text{arm}} \frac{|q_{t+1,j} - 2q_{t,j} + q_{t-1,j}|}{\Delta t^2}$（$\Delta t = 0.04\,\text{s}$）。
3. **交接后 30 步存活率（`Survival@30`）**：交接后连续 30 步内未再次触发异常、未发生二次碰撞、未安全中止的比例。
4. **本地路由耗时（`Latency_ms`）**：从 `PlaybookRouter.route()` 入口至返回绑定动作序列的墙钟毫秒数（含物理短路 `<1 ms` 与按需 3B/反投影耗时），同时报均值与 P95。
5. **零误伤保持率（`ZeroHarmRetention`）**：在原始底座原本成功的 `clean_sanity` 种子上，保持 `success == True` 且 `num_triggers == 0` 的比例（硬底线 `100%`）。

---

## 5. 串行自动化门禁流水线（`Gate 0A → Gate 0B → Gate 1 → Gate 2`）

### Gate 0A：远端扫测核查 + `v1.2` 3 项通用修复与回归（本地 + 小冒烟）
1. 登录服务器 04 执行 `nvidia-smi`，确认无残留进程，读取并汇报 `/mnt/sda/students/yangxi/tmp/dp_ckpt_sweep/` 最终 `50/100/150.ckpt` 20 种子汇总（归档至 `EXP_LEDGER.md`）。
2. 完成 `v1.2` 3 项通用修复（振荡检测 + 标定 `tau_var` + `random.seed(seed)` 隔离；Schema `v1.2` 模态分流 + 物理一票否决 + 腕部/FK-ROI + 惰性短路；`demo_keyframe_extractor.py` 主动臂纠偏）与 `test_v1_2_core_fixes.py`。
3. **PASS 门槛**：
   - `python recovery_mvp/scripts/audit_anti_cheat.py` → **`0 err / 0 warn`**；
   - `python -m pytest -q recovery_mvp/tests/` → **100% 全绿**；
   - 生成并锁定 `.exp_audit/baseline_sha256_v1_2.txt`；
   - `handover_block` 纯白桌面冒烟：`[1003, 1005]` 保持 **`2/2 (100%)` 成功、`0` 误触发**；`seed=1008` 验证左爪空闭（`4.1 mm`）被 `physical_veto` 在 `< 1 ms` 内拦截，**0 次持物幻觉**。

### Gate 0B：`DP3 + stack_blocks_two` 底座健康度、零特权点云审计与离线体检
1. 核查并拉取 RoboTwin 2.0 官方 `DP3` 实现与 `stack_blocks_two` 的 **`demo_randomized`（或 `clean + randomized` 混合）** 演示数据（`VERIFY_IN_GATE_0`：核实官方 `max_steps`、相机列表、点云构建代码是否 100% 无特权掩码；所有资产存 `/mnt/sda/students/yangxi`）。
2. 单卡（GPU 0 或 1 空闲卡，`tmux` 后台）用随机化演示数据训练并锁定一份 `DP3` 冻结权重；测试纯冻结 `DP3`（`G1`）在**全新未见随机种子 `demo_randomized`** 上的 20 种子原生成功率（避免空桌训→杂物测 `~5%` 失明抖动）。
3. 接入 `FrozenDP3Runner` 并跑通离线体检：
   - **底座健康度门槛（硬门禁）**：在未见 `demo_randomized` 种子上 `G1` 原生成功率满足 **`0.35 <= SR_G1 <= 0.75`**（若 `< 0.35` 或 `> 0.75`，立刻暂停汇报人类调整训练演示条数/收敛步数或评测扰动强度）；
   - **3D 定位离线精度**：`diag_3d_grounding.py --task stack_blocks_two` 平均误差 **`< 0.025 m`**（零深度偷看）；
   - **3B 延迟与显存**：`Qwen2.5-VL-3B (bnb_nf4)` + `DP3` + SAPIEN 单进程峰值显存 **`<= 15.0 GB`**，单次视觉谓词 **`< 100 ms`**，物理否决短路 **`< 1 ms`**。
   - *(注：公开预训练 VLA 底座如 `RDT-1B` / `cotrain_ckpt` 延后至 Gate 1 过关后再议，本阶段严禁分心摸底或写适配代码。)*

### Gate 1：阶段 0 四组严格盲测（`DP3 + stack_blocks_two`）
1. 在目标测试域用锁定 `DP3` 筛出 30 个必败种子 + 5 个正常成功种子，物理切分锁死为 `stage0_calib.json` (10)、`stage0_test.json` (20)、`stage0_clean_sanity.json` (5)，写 SHA-256。
2. 在**本地 Windows 端**调用 `Gemini 4 Neon (Medium)` 编译并冻结 `v1_2/agentchord_static.json`（G2）和经 10 校准种子校准 1 轮的 `v1_2/playbook_genK.json`（G3/G4，严禁触碰 test 集），同步至服务器 04。
3. 在服务器 04 一次性盲测 `G1 / G2 / G3 / G4` 并产出对比视频，由 `summarize_metrics.py --gate gate1` 自动判定：
   - **`PASS`（进入阶段 1 并拍板底座）**：
     - `Effective_SR(G4) - Effective_SR(G2) >= 0.20`（20 必败测试种子至少多救回 `>= 4` 个）
     - `PeakHandoffAcc(G4) <= 0.70 * PeakHandoffAcc(G3)`（抖动峰值下降 `>= 30%`）且 `Survival@30(G4) > Survival@30(G3)`
     - `MeanLatency(G4) < 100.0 ms` 且 `ZeroHarmRetention(G4, clean_sanity) == 1.00`（`5/5`）
     - `peak_vram_gb <= 15.0` 且 `fairness_warnings == []`
   - **`FIX`（局部排查不扩摊）**：物理否决与原语方向正确但推偏/抓偏频发（核查 3D 误差 `> 2.5 cm`），或平均延迟 `>= 100 ms`（核查帧缓存/短路逻辑）。
   - **`HARD STOP`（立刻停工汇报人类）**：`Effective_SR(G3) - Effective_SR(G2) <= 0.05`（多救回 `<= 1/20`）**OR** `G4` 与 `G3` 在抖动与 `Survival@30` 上均无明显优势。

### Gate 2：阶段 1 三任务正式对照（仅在 Gate 1 `PASS` 且人类拍板底座后解锁）
- 底座确认后（`DP3` 或结合 `RDT-1B` 评估拍板），扩至 3 任务（`stack_blocks_two` + `handover_block` + 第 3 容器/协作任务），每任务 `15 calib / 50 test / 10 OOD 不可达`；
- **`PASS`（冲刺 IROS 2027 写稿）**：`>= 2` 任务呈 `G4 > G3 > G2 > G1` 清晰阶梯；3 任务均值 `G4 - G1 >= +15 pp`、`G4 - G2 >= +8 pp`、`MeanLatency < 100 ms`、`SafeAbstentionRate >= 80%`；
- **`HARD STOP`**：3 任务均值 `G3 - G2 < +3 pp` 且 `G4 - G3 < +3 pp`。

---

## 6. AI 代理运行纪律与交接协议

1. **禁止静默兜底与掩盖异常**：3B 解码越界/截断、深度空洞、IK 无解、点云异常必须记录显式 `error_code` 并走规定安全回退或中止，严禁 `try/except: pass`、静默 clamp、NaN 替 0 或偷调特权接口兜底。
2. **严禁测完 `test` 后反向调参**：一旦 `stage0_test` 出分，任何阈值/规则修改必须升级手册版本号且仅允许读取 `stage0_calib` 日志。
3. **Checkpoint 强制汇报格式**：每通过或卡住一个 Gate（`0A / 0B / 1 / 2`），必须向人类输出：① 精确运行命令与 Git Commit；② 不可变文件 / 权重 / 手册 / 种子 SHA-256；③ 峰值显存与核心指标汇总表；④ 明确的 `PASS / FIX / HARD STOP` 判定，等待人类确认再推进下一 Gate。
4. **收尾维护**：每个里程碑分批原子提交 Git，同步刷新 `EXP_LEDGER.md` 与 `PITFALLS.md`，并确认服务器 04 GPU 0 / GPU 1 无残留占卡进程。
