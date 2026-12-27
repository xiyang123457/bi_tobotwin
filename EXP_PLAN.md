# EXP_PLAN.md — `bi_tobotwin` 研究假设、实验队列与止损门禁

> **完整设计依据**：[docs/mvp_implementation_plan.md](docs/mvp_implementation_plan.md)（目标会议：**IROS 2027**，截稿日期：**2027-03-01**）。
> 本文件面向新对话与 `/remote-exp-loop`，提供精简、可直接执行的实验队列与定量 Go / Fix / Stop 决策线。

---

## 1. 核心待验证假设（只攻 2 个致命点）
1. **假设一（策略接地编译 + 验证集规则校准可跨场景泛化）**：离线引入 DP 合法训练关键帧 + 在独立校准失败种子上修补通用逻辑规则 + 运行时用 3B 语义谓词与 RGB-D 深度反投影提供真实 3D 参数，冻结手册后在**未见测试集**上的成功率显著高于静态盲编（`G2: AgentChord-Adapted`）。
2. **假设二（不断流观测 + 前缀续写平滑交接消除二次失败）**：恢复原语收尾交回冻结 DP 时，以“不断流真实观测队列 + 锁定原语末端 `k_prefix=4` 软掩码 DDIM 续写”（`G4`）替代“清空旧 chunk 硬切”（`G3`），显著降低交接瞬间关节角加速度峰值（`PeakHandoffAcc`）并提升交接后 30 步存活率（`Survival@30`）与最终成功率（`SR`）。

---

## 2. 实验执行队列（可直接对接 `/remote-exp-loop`）

### 队列 A：Step 1.3 满血底座验收（当前进行中）
- **任务**：`handover_block`（别名 `transfer`），官方三路相机（`head` + `left` + `right`）+ 14D qpos + EMA + `horizon=16, n_obs_steps=2, n_action_steps=8`。
- **启动脚本**：`deploy/server04/train_base_dp_3cam.sh handover_block all`（已在远端 `tmux: dp_train_formal` 运行）。
- **验收标准**：在 `demo_clean`（20 seeds）上稳定达到 **SR >= 60%（目标 60%–80%+）** 且消除交接中点发呆；验收通过后彻底锁定权重文件，后续所有对照组共用同一权重。

### 队列 B：Gate 0 闭环收尾（基础设施已过，仅剩 G2 静态编译）
- **已完成（PASS）**：`audit_anti_cheat.py`、`pytest` 17/17、`diag_3d_grounding.py`（`mean_error_m = 0.00959 m < 0.025 m`）、`Qwen2.5-VL-3B (bnb_nf4)`（Y/N 延迟 `75.31 ms < 100 ms`，峰值显存 `4.85 GiB`）。
- **待完成**：
  1. 回流并提交远端 A3 修复（见 `EXP_LEDGER.md`）。
  2. 在可访问 `googleapis.com` 的本地 Windows 运行 `compile-g2`，冻结 `recovery_mvp/playbooks/handover_block/agentchord_static.json` 并同步到服务器 04。

### 队列 C：Stage 0（Gate 1）单任务极简探路（`handover_block`）
- **数据切分**：用锁定 3-cam EMA 权重在 `demo_randomized` 筛出 **30 个必败种子**，物理切分锁死为 **10 校准种子**（`*_stage0_calib.json`）与 **20 独立测试种子**（`*_stage0_test.json`）。
- **执行顺序**（完整 CLI 见 `READY_FOR_EXP.flag` 第 3 节）：
  1. `run_calibration.py --mode mine-seeds --stage 0`
  2. `run_calibration.py --mode calibrate --stage 0 --rounds 1`（**严禁触碰 test 集**；冻结 `playbook_genK.json`）
  3. 在 20 个独立测试种子上盲测 3 组对照（单步预算均为 800 步）：
     - `G2_static_blind_hardcut`（AgentChord 静态盲编 + 硬切）
     - `G3_calibrated_hardcut`（校准冻结手册 + 真实 3D 定位 + 硬切）
     - `G4_calibrated_inpainting`（与 G3 共用同一冻结手册 + 不断流前缀续写交接）
  4. `summarize_metrics.py --gate gate1` 自动产出 5 项指标与 Go / Fix / Stop 判定。

### 队列 D：Stage 1（Gate 2）三任务正式对照（仅在 Gate 1 绿灯后启用）
- **任务池**：① `handover_block`（双臂交接滑脱/停滞）；② 姿态/堆叠/立放类（倾倒/放歪）；③ 容器放置/双臂协作类（卡边/遮挡）。
- **每任务数据切分**：15 校准种子 + 50 独立测试种子 + 10 不可达死角安全种子。
- **对照组（每相邻两组严格只变 1 个变量）**：
  - `G1`: 纯冻结 DP 基准
  - `G2`: 静态盲编 + 5 通用原语 + 硬切（AgentChord 移植基线）
  - `G3`: 关键帧对齐 + 15 种子规则校准 + 3D 定位 + 硬切
  - `G4`: 校准手册 + 不断流观测 + 前缀续写平滑交接（完整 MVP）
  - `G4_no_vlm_ablation`: 去掉中间层 3B 语义谓词（仅靠本体 + 3D 质心阈值）消融

---

## 3. 统一评测指标与量化止损线（Go / Fix / Stop）

### 全部实验组必录 5 项指标
1. 独立测试集最终成功率 `SR (%)`
2. 共享步数预算内完成率与平均步数
3. 交接瞬间最大关节角加速度峰值 `PeakHandoffAcc` & 交接后 30 步存活率 `Survival@30`
4. 本地单次异常路由平均耗时 `Latency_ms`（目标 `< 100 ms`）
5. 不可达死角安全中止准确率 `SafeAbstentionRate (%)` 与二次碰撞率

### Gate 1（Stage 0）判定标准
- **🟢 PASS（进入 Stage 1）**：20 个必败测试种子上，校准手册比盲编多救回 **>= 4 个（绝对 SR +20% 以上）**；且 `G4` 相比 `G3` 交接抖动峰值下降 **>= 30%**、`Survival@30` 明显提升。
- **🟡 FIX（排查局部）**：视觉语义与原语方向正确但抓偏/推歪频繁 → 复查 3D 定位误差（应 `< 2.5 cm`）与深度中位数窗口。
- **🔴 HARD STOP（立刻暂停汇报人类）**：10 校准种子有效但 20 测试种子多救回 **<= 1 个**（疑似过拟合），或 `G4` 与 `G3` 在抖动与存活率上无明显差异。

### Gate 2（Stage 1）放行冲刺标准
- **🟢 放行扩至 5–6 任务写论文**：>= 2 个任务呈现 `G4 > G3 > G2 > G1` 清晰阶梯；3 任务平均 `G4 - G1 >= 15–20 pp` 且 `G4 - G2 >= 8–10 pp`；延迟 `< 100 ms`，不可达安全中止率 `>= 80%`。
- **🔴 止损信号**：`G3 - G2 < 3 pp` 且 `G4 - G3 < 3 pp` → 立刻复盘停止扩任务。

---

## 4. `/remote-exp-loop` 默认预算配置
- 单次冒烟上限：`<= 10 分钟`（或 `<= 2 epochs / 2–3 seeds`）
- 单次正式实验上限：`<= 4 小时`（底座训练等长任务放 `tmux` 单独追踪）
- 同类 bug 自动修复上限：`3 轮`；`exp-auditor` 连续打回上限：`2 次`
