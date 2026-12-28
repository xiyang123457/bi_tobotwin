# EXP_PLAN.md — `bi_tobotwin` 研究假设、实验队列与止损门禁（v1.3）

> **完整设计依据**：
> - AI 专用工程规范书：[docs/mvp_spec_for_ai_v1_3.md](docs/mvp_spec_for_ai_v1_3.md)
> - 历史归档规范书：[docs/mvp_spec_for_ai_v1_2.md](docs/mvp_spec_for_ai_v1_2.md)
> - 目标会议：**IROS 2027**（截稿日期：**2027-03-01**）。
> 本文件面向新对话与 `/remote-exp-loop`，提供精简、可直接执行的 `v1.3` 实验队列与定量 Go / Fix / Stop 决策线。

---

## 1. 核心待验证假设（只攻 2 个致命点）
1. **假设一（策略接地校准 + 编译期模态分流与物理一票否决，能在 `< 100 ms` 边缘延迟下跨场景真实救活冻结底座）**：
   离线引入底座合法训练关键帧、按可观测模态输出“`< 1 ms` 物理一票否决 + 灰区腕部/FK 局部视觉”分流谓词（Schema `v1.2`）、并在独立校准集上修补通用逻辑规则后冻结手册；在**全新未见随机测试种子**上的有效救回成功率显著高于静态盲编硬切基线（`G2: AgentChord-Adapted`），同时根除 `Qwen2.5-VL-3B` 单目俯视接触幻觉并将本地平均路由延迟压在 `< 100 ms`。
2. **假设二（不断流观测 + 前缀续写平滑交接消除二次失败）**：
   恢复原语把物体/双臂送回冻结扩散底座熟悉的吸引域后，以“不断流真实观测队列 + 锁定原语末端 `k_prefix=4` 软掩码 DDIM 续写”（`G4`）替代“清空旧动作块硬切”（`G3`），显著降低交接瞬间关节角加速度峰值（`PeakHandoffAcc`）并提升交接后 30 步存活率（`Survival@30`）与最终有效救回率（`Effective_SR`）。

---

## 2. `v1.3` 串行实验执行队列（`Gate 0A → Gate 0B → Gate 1 → Gate 2`）

> **核心配置锁定（选项 A 立即止血）**：System 1 锁定冻结 **`DP3-XYZRGB`（6D 点云：XYZ + RGB `[0,1]`，1024 点纯 PyTorch FPS，动作切片 `full[2:8]` + EMA）** on **`stack_blocks_two`（`demo_clean` 100 条：复用已采 11 条 + 补采 89 条）**；System 2 锁定 **`Qwen/Qwen2.5-VL-3B-Instruct`（4-bit `bnb_nf4`，`HF_HUB_OFFLINE=1`）**；System 3 锁定本地 Windows 调用 **`Gemini 4 Neon (Medium)`**；单进程在线显存红线 **`<= 15.0 GB`**（服务器 04 仅 GPU 0 / GPU 1，大文件一律存 `/mnt/sda/students/yangxi`）。选项 C（公开 VLA 底座 `RDT-1B` / `cotrain_ckpt`）严格延后至 Gate 1 绿灯 PASS 后解锁。

### 队列 A（Gate 0A）：`v1.3` 最小增量与双口径延迟拆账（零返工继承 `v1.2`）
1. **继承已封板组件**：零返工继承 `v1.2` Gate 0A（`d04e678`）与 `FrozenDP3Runner`（`c616b5f`，Chamfer=`0.000000 m`）。
2. **最小增量落地**（契约见 `docs/mvp_spec_for_ai_v1_3.md` 第 3 节）：
   - `constants.yaml`：`mvp_version: "v1.3"`（保持 `schema_version: "1.2"`），锁定 `dp3.use_rgb: true`、`rgb_range: [0.0, 1.0]`、`action_slice: [2, 8]` 及 `grounding_2d_latency_obs_max_ms: 1200.0`；
   - `tasks_mvp.yaml`：`stack_blocks_two` Stage 0 切为 `demo_clean`（100 demos，20 种子健康度评估，10/20/5 切分）；
   - `playbook_router.py` / `run_eval.py` / `summarize_metrics.py`：落地双口径延迟透明拆账（`decision_latency_ms` vs `grounding_2d_latency_ms` / `grounding_2d_calls`）并独立判定；
   - 新增 `test_v1_3_latency_split.py`。
3. **Gate 0A 验收门槛**：双端 `audit_anti_cheat.py` 0 err / 0 warn、`pytest` 100% 全绿，由主控锁定 `.exp_audit/baseline_sha256_v1_3.txt`。

### 队列 B（Gate 0B）：1 小时止血 —— `demo_clean` 100 条 + 精训冻结 `DP3-XYZRGB` 与体检
- **评测口径（`v1.3` 选项 A）**：彻底剥离 `demo_randomized` 84% 杂物点云对 0.245M PointNet 的容量挤压，使用 **`demo_clean` 100 条**（复用已采 11 条 + 补采 89 条）训练并彻底冻结 `DP3-XYZRGB`，在全新未见 `demo_clean` 20 种子上跨过 `35%–75%` 健康 Basin 门槛。
- **Gate 0B 验收门槛**：
  1. 核实并复用已有 11 条合法 `demo_clean`，补采 89 条凑齐 100 条并生成零特权 RGB-D 1024 点 zarr；
  2. 单卡 `tmux` 精训 `DP3-XYZRGB`（保留中间 ckpt 择优锁定 1 份，锁 `ckpt_sha256`），纯冻结 `G1` 在全新未见 `demo_clean` 20 种子上满足 **`35% <= SR_G1 <= 75%`**（若 `75% < SR_G1 <= 90%` 扩种子池放行；`< 35%` 或 `> 90%` 停机汇报）；
  3. `diag_3d_grounding.py --task stack_blocks_two`（`demo_clean`，20 张）平均误差 **`< 2.5 cm`**；单进程峰值显存 **`<= 15.0 GB`**；物理否决短路 **`< 1 ms`**，Y/N 语义谓词 **`< 100 ms`**。

### 队列 C（Gate 1 / Stage 0）：`DP3-XYZRGB + stack_blocks_two`（`demo_clean`）四组严格盲测对照
- **数据切分（物理隔离 JSON + SHA-256 锁定）**：
  - `stack_blocks_two_stage0_calib.json`：**10 个必败校准种子**（`demo_clean`，仅本地 Windows 调 `Gemini 4 Neon Medium` 校准 1 轮后冻结手册，严禁触碰 test 集）；
  - `stack_blocks_two_stage0_test.json`：**20 个必败独立测试种子**（`demo_clean`，一次性盲测）；
  - `stack_blocks_two_stage0_clean_sanity.json`：**5 个原始成功种子**（`demo_clean`，专验零误伤保持率）。
- **4 组对照（每相邻两组严格只变 1 个变量，共享同一 `DP3-XYZRGB` 权重、5 原语、IK 门控与 800 步预算）**：
  - `G1_base_frozen`：1. 原始冻结底座基准组
  - `G2_static_blind_hardcut`：2. 静态盲编硬切组 *(AgentChord 移植基线，`v1_3/agentchord_static.json`)*
  - `G3_calib_typed_hardcut`：3. 校准分流硬切组 *（关键帧对齐 + 10 种子校准 + Schema `v1.2` 模态分流与物理否决，`v1_3/playbook_genK.json` + 硬切）*
  - `G4_calib_typed_inpainting`：4. 校准分流平滑交接组 *（完整 `v1.3`：与 G3 同冻结手册 + 不断流观测与前缀续写平滑交回）*

### 队列 D（Gate 2 / Stage 1）：跨底座升级 / 三任务正式对照（仅在 Gate 1 绿灯 PASS 后解锁）
- **升级路线 C1（推荐）**：引入公开预训练冻结 VLA 底座（`RDT-1B` / `cotrain_ckpt`）攻克 `demo_randomized`；
- **升级路线 C2（保底）**：沿用冻结 `DP3-XYZRGB` 扩展至 3 类互补双臂任务（`stack_blocks_two`、`handover_block`、容器放置/双臂协作），每任务 `15 calib / 50 test / 10 OOD 不可达`。

---

## 3. 统一评测指标与量化止损线（Go / Fix / Stop）

### 全部实验组必录核心指标
1. **有效救回成功率 `Effective_SR (%)`**（严格剔除 `num_triggers == 0` 且 `primitive_steps == 0` 的非恢复漂移成功局）
2. **共享总步数预算内完成率与平均步数**
3. **交接最大角加速度峰值 `PeakHandoffAcc`** 与 **交接后 30 步存活率 `Survival@30`**
4. **本地延迟双口径汇报（均值与 P95，透明拆分绝不掩盖）**：
   - `RouteDecisionLatency`（核心路由决策延迟 = 物理短路 + 按需 Y/N 语义谓词）：硬门禁 **`< 100 ms`**；
   - `Grounding2DLatency`（仅命中需 `$obj_3d_xyz` 推回原语时按需触发的 2D 框定位耗时）：单独记录均值与 P95，Stage 0 观测项 **`< 1200 ms`**（后续可压缩为单点中心坐标减 token）。
5. **零误伤保持率 `ZeroHarmRetention`**（正常成功种子硬底线 `100%`）与不可达死角安全中止率 `SafeAbstentionRate`（Stage 1）

### Gate 1（Stage 0）判定标准
- **🟢 PASS（放行进 Stage 1）**：`Effective_SR(G4) - Effective_SR(G2) >= +20%`（20 必败测试种子多救回 `>= 4` 个）；`PeakHandoffAcc(G4)` 较 `G3` 下降 `>= 30%` 且 `Survival@30(G4) > Survival@30(G3)`；`RouteDecisionLatency(G4) < 100 ms` 且 `Grounding2DLatency(G4) < 1200 ms`（观测项）；`ZeroHarmRetention == 100%`（`5/5`）；`peak_vram_gb <= 15.0`。
- **🟡 FIX（仅修局部不扩摊）**：路由与物理否决正确但推偏/抓偏频发（排查 3D 定位误差是否 `> 2.5 cm`），或平均延迟 `>= 100 ms`（排查帧缓存/短路逻辑）。
- **🔴 HARD STOP（立刻暂停汇报人类）**：`Effective_SR(G3) - Effective_SR(G2) <= +5%`（多救回 `<= 1/20`），或 `G4` 与 `G3` 在抖动与存活率上无明显差异。

### Gate 2（Stage 1）放行冲刺标准
- **🟢 放行冲刺 IROS 2027 写稿**：`>= 2` 任务呈现 `G4 > G3 > G2 > G1` 清晰阶梯；3 任务平均 `G4 - G1 >= +15–20 pp` 且 `G4 - G2 >= +8–10 pp`；延迟 `< 100 ms`，不可达安全中止率 `>= 80%`。
- **🔴 止损信号**：3 任务平均 `G3 - G2 < +3 pp` 且 `G4 - G3 < +3 pp` → 立刻停止扩任务并复盘。

---

## 4. `/remote-exp-loop` 默认预算配置
- 单次冒烟上限：`<= 10 分钟`（或 `<= 2–3 seeds`）
- 单次正式实验上限：`<= 4 小时`（`DP3` 训练等长任务放 `tmux` 单独追踪并落盘 `/mnt/sda/students/yangxi/outputs/logs/`）
- 同类 bug 自动修复上限：`3 轮`；`exp-auditor` 连续打回上限：`2 次`
