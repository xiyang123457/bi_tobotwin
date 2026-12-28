# EXP_PLAN.md — `bi_tobotwin` 研究假设、实验队列与止损门禁（v1.2）

> **完整设计依据**：
> - 人看版 MVP 计划书：[docs/mvp_implementation_plan_v1_2.md](docs/mvp_implementation_plan_v1_2.md)
> - AI 专用工程规范书：[docs/mvp_spec_for_ai_v1_2.md](docs/mvp_spec_for_ai_v1_2.md)
> - 目标会议：**IROS 2027**（截稿日期：**2027-03-01**）。
> 本文件面向新对话与 `/remote-exp-loop`，提供精简、可直接执行的 `v1.2` 实验队列与定量 Go / Fix / Stop 决策线。

---

## 1. 核心待验证假设（只攻 2 个致命点）
1. **假设一（策略接地校准 + 编译期模态分流与物理一票否决，能在 `< 100 ms` 边缘延迟下跨场景真实救活冻结底座）**：
   离线引入底座合法训练关键帧、按可观测模态输出“`< 1 ms` 物理一票否决 + 灰区腕部/FK 局部视觉”分流谓词（Schema `v1.2`）、并在独立校准集上修补通用逻辑规则后冻结手册；在**全新未见随机测试种子**上的有效救回成功率显著高于静态盲编硬切基线（`G2: AgentChord-Adapted`），同时根除 `Qwen2.5-VL-3B` 单目俯视接触幻觉并将本地平均路由延迟压在 `< 100 ms`。
2. **假设二（不断流观测 + 前缀续写平滑交接消除二次失败）**：
   恢复原语把物体/双臂送回冻结扩散底座熟悉的吸引域后，以“不断流真实观测队列 + 锁定原语末端 `k_prefix=4` 软掩码 DDIM 续写”（`G4`）替代“清空旧动作块硬切”（`G3`），显著降低交接瞬间关节角加速度峰值（`PeakHandoffAcc`）并提升交接后 30 步存活率（`Survival@30`）与最终有效救回率（`Effective_SR`）。

---

## 2. `v1.2` 串行实验执行队列（`Gate 0A → Gate 0B → Gate 1 → Gate 2`）

> **核心配置锁定**：System 2 锁定已缓存离线秒加载的 **`Qwen/Qwen2.5-VL-3B-Instruct`（4-bit `bnb_nf4`）**（暂不做 4B/7B/8B 对比）；System 3 锁定本地 Windows 调用 **`Gemini 4 Neon (Medium)`**；单进程在线显存红线 **`<= 15.0 GB`**（服务器 04 仅 GPU 0 / GPU 1，大文件一律存 `/mnt/sda/students/yangxi`）。公开现成 VLA 底座（`RDT-1B` / `cotrain_ckpt`）全部延后至 Gate 1 过关后再议。

### 队列 A（Gate 0A）：遗留扫测核查 + `v1.2` 3 项跨底座通用框架修复与回归
1. **核查远端状态**：服务器 04 先查 `nvidia-smi` 确认无残留进程，汇总 `/mnt/sda/students/yangxi/tmp/dp_ckpt_sweep/` 最终 `50/100/150.ckpt` 结果至 `EXP_LEDGER.md`。
2. **落地 3 项通用修复**（详细代码契约见 `docs/mvp_spec_for_ai_v1_2.md` 第 3 节）：
   - **修复 1**：`anomaly_detector.py` 新增持续低效振荡（`oscillation`）检测 + 真正启用演示集标定 `tau_var = Q95(demo_sigma_dp) * 1.25` + `run_eval.py` 补齐 `random.seed(seed)` 跨回合隔离；
   - **修复 2**：Schema `v1.2` 模态分流（`proprio_only` / `veto_then_vlm` / `vlm_only`）+ `< 1 ms` 物理一票否决（`require_non_empty_gripper` + `max_ee_to_obj_dist_m`）+ 腕部/`fk_ee_crop` 局部聚焦 + 路由器惰性短路；
   - **修复 3**：`demo_keyframe_extractor.py` 按阶段主动臂/合法 RGB-D 统计修正 `basin_center_xyz`。
3. **Gate 0A 验收门槛**：`audit_anti_cheat.py` 0 err / 0 warn、`pytest` 全绿、锁定 `.exp_audit/baseline_sha256_v1_2.txt`；`handover_block` 纯白桌冒烟 `[1003, 1005]` 保持 `2/2` 成功 `0` 误触发，`seed=1008` 空爪物理否决成功拦截 3B 持物幻觉。

### 队列 B（Gate 0B）：冻结 `DP3 + stack_blocks_two` 底座健康度、零特权点云审计与离线体检
- **评测口径（对齐 AgentChord / FLARE / FailSafe / ReCoVLA）**：主线 `DP3` 使用 **`clean + randomized` 混合共 100 条**演示数据（复用已采合法 `demo_clean` 分片 + 补采 `demo_randomized`）训练并彻底冻结，在**全新未见随机种子的 `demo_randomized`** 上测执行态 OOD 恢复（避免“空桌训 `DP3` → 杂物桌崩到 `5%` 失明抖动”）。
- **Gate 0B 验收门槛**：
  1. `FrozenDP3Runner` 点云构建通过 **Guard 1B 零特权审计**（100% 合法相机深度图 + 内外参 + 固定工作空间框裁剪下采样，严禁仿真 GT 掩码/位姿）；
  2. 纯冻结 `DP3`（`G1`）在全新未见 `demo_randomized` 20 种子上原生成功率落入 **`35% <= SR_G1 <= 75%`** 有效 Basin 区间；
  3. `diag_3d_grounding.py --task stack_blocks_two` 平均误差 **`< 2.5 cm`**；单进程峰值显存 **`<= 15.0 GB`**；`RouteDecisionLatency` **`< 100 ms`**（物理否决短路 **`< 1 ms`**），`Grounding2DLatency`（按需 2D 框定位）单独统计均值/P95（Stage 0 观测项 `< 1200 ms`）。

### 队列 C（Gate 1 / Stage 0）：`DP3 + stack_blocks_two` 四组严格盲测对照
- **数据切分（物理隔离 JSON + SHA-256 锁定）**：
  - `stack_blocks_two_stage0_calib.json`：**10 个必败校准种子**（仅本地 Windows 调 `Gemini 4 Neon Medium` 校准 1 轮后冻结手册，严禁触碰 test 集）；
  - `stack_blocks_two_stage0_test.json`：**20 个必败独立测试种子**（一次性盲测）；
  - `stack_blocks_two_stage0_clean_sanity.json`：**5 个原始成功种子**（专验零误伤保持率）。
- **4 组对照（每相邻两组严格只变 1 个变量，共享同一 `DP3` 权重、5 原语、IK 门控与全局步数预算）**：
  - `G1_base_frozen`：1. 原始冻结底座基准组
  - `G2_static_blind_hardcut`：2. 静态盲编硬切组 *(AgentChord 移植基线)*
  - `G3_calib_typed_hardcut`：3. 校准分流硬切组 *（关键帧对齐 + 10 种子校准 + Schema `v1.2` 模态分流与物理否决 + 硬切）*
  - `G4_calib_typed_inpainting`：4. 校准分流平滑交接组 *（完整 `v1.2`：与 G3 同冻结手册 + 不断流观测与前缀续写平滑交回）*

### 队列 D（Gate 2 / Stage 1）：三任务正式对照（仅在 Gate 1 绿灯且人类拍板底座后解锁）
- **任务池**：① `stack_blocks_two`（堆叠/立放类）；② `handover_block`（双臂交接类）；③ 容器放置/双臂协作类（卡边/互挡）。
- **每任务切分**：15 校准种子 + 50 独立测试种子 + 10 不可达死角安全种子。
- **底座与后续消融**：届时拍板沿用冻结 `DP3` 或评估公开 VLA 权重；主表跑通后再按需补跑“无 VLM 纯物理”、“无物理否决纯俯视”及 `Qwen3-VL-4B / 7B` 对比。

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
