# RoboTwin 2.0 分层闭环验证实施计划书（AI 执行专用版）

> **执行说明**：本文档为自动化编程与实验执行代理（AI Agent）的执行规范；全项目真理源优先级为：`configs/ours_frozen_v2.yaml` 与 `schemas/*.json` > `prompts/ai_agent_kickoff_prompt.txt` > `docs/ai_implementation_plan.md`。所有配置、接口口径、红线约束均已冻结。**严禁擅自更改模型、放宽约束、打单任务/单 seed 特判补丁或静默降级。**

---

## 1. 任务与硬件冻结口径（Frozen Spec）

*   **硬件环境**：单卡 NVIDIA RTX 4090（24GB VRAM），要求 `Qwen2.5-VL-3B (4-bit)` + 冻结 `Diffusion Policy` + `RoboTwin 2.0 (SAPIEN)` 同机常驻。
*   **主战任务**：`handover_block`（Aloha-AgileX 双臂，标准步长上限 `max_steps = 600`）。
*   **备选止损任务**：`place_cans_plasticbox`（仅在触发第 6 节止损条件并获得人工确认后切换）。
*   **评测矩阵（2 × 2 固定 Seed 配对评测）**：
    *   **Baseline**：冻结的 Diffusion Policy 裸跑。
    *   **Ours**：**完全同一份**冻结 DP（校验 SHA256 一致）+ System 3 离线编译 Playbook + System 2 本地 3B 路由 + System 1 原子恢复原语。
    *   **ID 切面**：`demo_clean`（固定 20–30 个 seed）。
    *   **OOD 切面**：`demo_randomized`（同 seed 列表）+ 空间外推/不可达 Zone C 样本。

---

## 2. 三层架构与核心参数（严禁偏离）

### 2.1 System 3：云端离线编译器（Offline Compiler）
*   **锁定模型**：`gemini-helium`（或人工指定的旗舰 Pro 模型）。
*   **硬性约束**：
    *   `allow_model_fallback = False`：**绝对禁止**在超时或限流时自动降级为 `flash-lite` 或其他弱模型。
    *   重试策略：指数退避重试（最多 5 次，间隔 2s / 4s / 8s / 16s / 32s）。
    *   输出格式：强制 `response_mime_type = "application/json"`，输出 **Stage-Predicate Playbook JSON**（包含动态阶段 `stages`、每阶段 `visual_overlay`、低熵单字母 `s2_probe` 及 `transitions` 路由表）。
    *   **任务无关性**：S3 的 Meta-Prompt 严禁硬编码 `red cube`、`blue pad` 等任务专属物体名；必须通过输入 `{task_instruction}` + `init_image` + 固定 4 原语 API 文档自动编译生成。
    *   **离线单次编译**：每个任务仅编译 1 次，落盘为 `playbooks/{task_name}_v1.json`，在线评测期间 S3 调用次数必须为 0。

### 2.2 System 2：端侧事件驱动监工（Local RTX 4090）
*   **事件门控（CPU，每步 $< 0.2\text{ ms}$）**：
    *   冷却期拦截：`cooldown_remaining > 0` 或 `recovery_calls >= 3` 时直接跳过。
    *   触发条件（满足任一即唤醒 3B）：
        1. `stall`：连续 25 步双臂末端最大位移均 $< 0.015\text{ m}$ 且夹爪状态无有效变化；
        2. `slip_or_empty`：闭合指令后夹爪开度 $< \text{grasp\_hold\_min}$，或持物态未发张爪指令却掉回 `both_empty`；
        3. `workspace_bound`：末端接近或越过 `ArmWorkspaceConfig` 边界。
*   **视觉预处理（Visual Preprocessor）**：
    *   **单主视角**：仅使用 `head_camera` RGB，严禁拼接左右腕部相机。
    *   **裁切与缩放**：裁掉桌外背景与黑边，双线性缩放到固定尺寸 **`$336 \times 196$`**（精确对齐 Qwen2.5-VL 的 `$28 \times 28$` patch，共 `$12 \times 7 = 84$` 个视觉 Token）。
    *   **3D-to-2D Shaded SoM 投影**：读取 SAPIEN 相机内参 `$K$` 与外参 `$T_{c \leftarrow w}$`，将真实桌面 3D 可达区投影到裁切缩放后的 2D 画面，叠绘半透明高对比度色块与黑底白字实心角标：
        *   `A`（青色 cyan）：左臂可达区；
        *   `B`（黄色 yellow）：中转与右臂可达区；
        *   `C`（紫色 purple）：不可达 OOD 禁区（刻意避开红/蓝防与红块、蓝垫撞色）。
*   **端侧 VLM（`Qwen/Qwen2.5-VL-3B-Instruct`, 4-bit）**：
    *   加载约束：`AutoProcessor` 必须锁死 `min_pixels = 336*196, max_pixels = 336*196`。
    *   **单次前向推理（严禁 `model.generate()`）**：仅执行 1 次 `model(**inputs)`，提取末位 logits 中 Playbook 指定的单字母 `choices`（如 `["A","B","C"]` 或 `["Y","N"]`）对应词表 ID，做 Softmax 输出离散预测与置信度。
*   **确定性查表**：按 `(current_stage, vlm_pred, proprio_state)` 查 Playbook JSON，映射出原语序列及 `resume_stage`（或 `abort_ood_unreachable`）。

### 2.3 System 1：高频执行与恢复原语（Shared Budget）
*   **共享步数账本（`EpisodeBudget`）**：Baseline 与 Ours 共享相同的 `max_steps`；原子原语每调用 1 次 `env.take_action`，必须真实累加 `env_steps` 与 `recovery_steps`，严禁白嫖步数。
*   **冻结 DP 控制器（`FrozenDPController`）**：
    *   强制 `eval()` 与 `requires_grad_(False)`。
    *   将 chunk 拆为单步弹栈队列；每步严格只压入 1 次最新帧（严禁双重 push）。
*   **零副作用 IK 链预检（`check_ik_chain`）**：
    *   执行任何恢复原语前，必须依次通过：Zone C 标记拦截 $\rightarrow$ AABB 与臂展半径（`$0.14\text{ m} \le d \le 0.58\text{ m}$`）预筛 $\rightarrow$ 整条路点链无副作用规划器干跑（`plan_arm_path`）。
    *   不可解时零步数返回 `status = "unreachable"`，严禁强行驱动撞桌。
*   **4 个冻结原子原语**：`retract_safe`、`re_grasp_anchor`（含夹爪开度真实抓取校验）、`release_and_align`、`resume_dp`。
*   **交还控制权协议（`handoff_after_recovery`）**：
    1. 执行 `resume_dp` 稳住 4–5 步（必要时撤回非活跃臂防遮挡）；
    2. **Flush Chunk**：清空 `action_queue` 中残留的旧动作块；
    3. **Re-seed Obs**：清空 DP 内部历史帧队列，将最新静止帧复制 `n_obs_steps` 份重新填满；
    4. 置 `cooldown_remaining = 20`，推进 `current_stage`。

---

## 3. 分阶段实施流程（Stage 0–3，严格按序推进）

0. **Stage 0：权重获取、三步探针校验与底层标定**
   *   拉取社区权重 `mingchens/EnsembleVLA` 的 `dp+dp3/handover_block/base_dp/300.ckpt`（备选 `thu-ml/PACT` 600.ckpt），计算并记录 `sha256`。
   *   执行静态 `.ckpt` 拆包脚本：核对 `shape_meta`、动作维度（14D）、绝对/增量模式与 `normalizer`。
   *   执行 1 帧离线前向探针：核对 `pred_action[0]` 与 `agent_pos` 跳变量级、盲测 RGB vs. BGR、标定夹爪开合数值区间。
   *   从 1 条 `demo_clean` 抓取帧读取并校准 `table_z`、`left/right_topdown_quat_wxyz`（SAPIEN `wxyz` 格式，严禁与 scipy `xyzw` 混用）、夹爪真实抓取开度区间，填充并冻结 `configs/arm_workspace_calibration.yaml`。
1. **Stage 1：10-seed Baseline 裸跑验证与视觉投影检查**
   *   执行 `sanity_check_clean` 的 10-seed `demo_clean` 裸跑 Sanity Check，确认成功率落在 `$20.0\% \sim 80.0\%$` 有效窗口（10-seed 中 $< 2/10$ 或 $> 8/10$ 即停机汇报）。
   *   保存 3 张 `336×196` 3D-to-2D Shaded SoM 渲染调试图至 `debug_som/`。
2. **Stage 2：System 3 离线编译、静态校验与单卡共驻显存验证**
   *   调用 `gemini-helium` 生成 `playbooks/handover_block_v1.json`。
   *   按 `schemas/stage_predicate_playbook.schema.json` 自动校验：JSON 合法性、原语白名单、所有 `choices` 在 Qwen2.5 tokenizer 中均为单 Token。
   *   验证单卡 4090/3090 上 4-bit Qwen2.5-VL-3B + 冻结 DP + SAPIEN 共驻进程显存峰值 $\le 22\text{ GB}$。
3. **Stage 3：同 Seed 配对评测与日志落盘**
   *   在确认 Stage 1–2 绿灯后，先跑完固定 seed 列表（`id_demo_clean`、`ood_demo_randomized`、`ood_zone_c_refusal`）的 Baseline，再在**完全相同 seed** 上跑 Ours（若时间紧，优先跑“全部 Baseline 失败 seed + 随机 10 个 Baseline 成功 seed”）。
   *   每回合按 `schemas/episode_audit_log.schema.json` 写入 1 行 JSONL 到 `logs/{experiment_tag}.jsonl`，保存 3–5 个 Ours 仍失败的 seed 关键帧/短视频。

---

## 4. AI 权限边界：自动执行 vs. 必须报错停机（核心铁律）

### 4.1 允许 AI 自动执行（AUTO-EXEC）
*   下载指定的社区 DP checkpoint 并计算 SHA256 校验和。
*   运行只读 `.ckpt` 元数据检查脚本、1 帧前向探针脚本和 3D-to-2D SoM 调试图导出。
*   对 `gemini-helium` 的临时网络错误（HTTP 429/500/503）执行最多 5 次指数退避重试。
*   按固定 seed 列表批量执行 Baseline 与 Ours 配对评测，写入 JSONL 日志，汇总配对状态转移矩阵（`败→成`、`成→败`、`双成`、`双败`）与 P50/P99 延迟统计。
*   在单个 episode 内遇到 `unreachable` 或 `grasp_empty` 时，按 Playbook 协议记录状态并正常结束该回合，继续跑下一个 seed。

### 4.2 必须立即报错并停机等待人工介入（HALT & ESCALATE）
触发以下任一条件时，AI **严禁自行绕过、猜测或修改实验口径**，必须立刻停止流程并输出结构化错误报告：

| 异常场景 | 触发判定条件 | 禁止行为 | 必须输出内容 |
| :--- | :--- | :--- | :--- |
| **API 持续不可用** | `gemini-helium` 经 5 次指数退避重试仍失败 | **严禁降级 `flash-lite` 或手写假 JSON 冒充编译结果** | HTTP 状态码、错误栈、请求耗时 |
| **社区 DP 权重不兼容** | 排查完 RGB/BGR、归一化与 14D 顺序后，10-seed `demo_clean` 裸跑仍 $< 20.0\%$ 或 $> 80.0\%$（即 $< 2/10$ 或 $> 8/10$） | **严禁擅自微调 DP 或偷偷更换任务** | 10-seed 成绩、step-0 跳变日志、1 条前 40 步视频路径 |
| **接口契约冲突** | `dp_wrapper.get_action()` 内部存在未知的 obs 双重入队，或 `robot.left_plan_path` 签名与适配器不匹配 | **严禁猜测性地删改 `policy/DP` 核心源码** | 报错行号、对象属性列表与函数签名 |
| **Tokenizer 校验失败** | Playbook 编译出的 `choices` 含多 Token 字符串或非法原语名 | **严禁在运行期强行 fallback 到 `model.generate()`** | 非法字段路径与原始 JSON 片段 |
| **显存溢出（OOM）** | 4090/3090 上同机加载 3B + DP + SAPIEN 触发 CUDA OOM，或单卡进程显存峰值 $> 22\text{ GB}$ | **严禁私自把 3B 改成 8-bit 以外的未授权模型或卸载到云端** | `nvidia-smi` 显存快照与各模块显存占用 |
| **四元数/坐标系异常** | 原语干跑或首帧测试出现腕部翻折、穿透桌面（$z < \text{table\_z}$） | **严禁硬改物理碰撞体或瞬移物体** | 当前 `ee_pose`、目标 `pose` 与规划器返回状态 |

---

## 5. 必须落盘的审计指标（严格遵循 `schemas/episode_audit_log.schema.json`）

每个 seed 必须输出严格通过 `schemas/episode_audit_log.schema.json`（含 `additionalProperties: false`）校验的单行 JSON（严禁使用估算值替代真实统计）：
*   基础快照：`experiment_tag`, `method`, `task_name`, `split`, `seed`, `dp_ckpt_sha256`, `playbook_sha256`, `playbook_model`, `compile_api_calls_shared`
*   结果与步数：`success`, `exit_reason`, `env_steps`, `max_steps`, `recovery_steps`, `recovery_calls`
*   真实开销：`s2_vlm_calls`, `s2_vlm_wall_ms_list`, `recovery_wall_ms_total`, `dp_infer_calls`, `handoff_count`, `peak_process_vram_mb`, `saved_video_path`
*   事件轨迹：`events[]`（含 `step`, `stage`, `trigger`, `proprio`, `vlm_pred`, `vlm_probs`, `s2_vlm_wall_ms`, `routed_fault`, `terminal_mode`, `primitives_status`, `next_stage`）

---

## 6. 实验 Go / No-Go 止损判据

*   **绿灯（Go）**：ID 下 `成 → 败` $\le 1\text{–}2$ 个 seed，且 OOD 下 `败 → 成` 带来 $\ge 15\%\text{–}20\%$ 的绝对成功率净提升 $\rightarrow$ 锁定方案，准备扩增至 `place_cans_plasticbox` 与完整消融。
*   **黄灯（Fix Interface）**：S2 触发与 3B 分类准确率高，但原子原语频繁报 `grasp_empty` / `plan_failed` $\rightarrow$ 仅排查夹爪阈值、锚点偏移与抓姿四元数，**不动三层核心架构**。
*   **红灯（Pivot）**：DP 裸跑低于 `$20.0\%$` 或高于 `$80.0\%$`（即 $< 2/10$ 或 $> 8/10$）$\rightarrow$ 人工确认后，切入官方 `demo_clean` 数据快速自训 DP 或切换备选任务 `place_cans_plasticbox`。