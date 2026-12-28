# EXP_LEDGER.md — `bi_tobotwin` 实验账本与断点续传快照

> **用途**：本文件是新对话接管时的**唯一真实进度真相源（Single Source of Truth）**。每次阶段推进或对话结束前必须更新顶部快照，并严禁填写未经原始日志核验的估算数字。

---

## 1. 当前进度快照（Current Snapshot）

- **最后更新**：2026-12-29 07:10
- **当前阶段**：**`v1.3` Gate 0A → Gate 0B → Gate 1（`DP3-XYZRGB` + `stack_blocks_two` `demo_clean` 100 局严格盲测）全部完赛并通过 4 轮独立 `exp-auditor` 终审 → 触发 Gate 1 `HARD_STOP`（`G4 Effective_SR = 5.0% (1/20)`，其余子门禁全面达标）→ 仓库冻结等待人类拍板**
- **Git 分支状态**：
  - `main`：严格锁死在 **`2363346`**（完整封存 `handover_block + DP v1.1` 证据与 `.exp_audit/baseline_sha256_v1_1.txt`，零改动）
  - `exp/v1.2-dp3-stack-blocks`：保留在 **`c616b5f`** 不动（含 `v1.2` 规范书、3 项通用修复、`.exp_audit/baseline_sha256_v1_2.txt` 与零特权 `FrozenDP3Runner`）
  - 当前工作分支：**`exp/v1.3-dp3-clean`**（冻结于 Gate 1 终审归档 commit；20 项不可变资产由 `.exp_audit/gate1_locked_sha256_v1_3.txt` 双端逐字节锁定）
- **远端服务器 04（`yangxi@219.230.77.42`）实时状态**：
  1. **代码与哈希锁死**：20/20 不可变文件（14 基础 + 3 种子 + `tau_var` + 2 冻结手册）双端 `sha256sum` 逐字节一致。
  2. **GPU 与进程清零**：GPU 0 (`18 MiB / 48501 MiB free`)、GPU 1 (`18 MiB / 48502 MiB free`) 均空闲，无残留 `tmux`/进程。
  3. **已产出锁定资产**：100 条纯 `demo_clean` Zarr（`/mnt/sda/students/yangxi/datasets/zarr/stack_blocks_two_demo_clean_100_dp3_xyzrgb.zarr`，31,453 帧，`max_seed=711`）；锁定 `150.ckpt`（`/mnt/sda/students/yangxi/ckpts/dp3_xyzrgb_clean100/150.ckpt`，SHA-256 `30615242...`）；Gate 1 100 局盲测日志（`/mnt/sda/students/yangxi/outputs/v1_3_stage0_stack_blocks_two_clean/`）及本地对照视频（`outputs_local/v1_3_gate1_videos/`，24 个文件）。
- **最新锁定产物路径与哈希（`v1.3` 20/20 全一致）**：
  - 基础 14 项哈希：`.exp_audit/baseline_sha256_v1_3.txt`；Gate 1 20 项全量哈希：`.exp_audit/gate1_locked_sha256_v1_3.txt`
  - 基准公平性锚点：`.exp_audit/baseline_anchor_v1_3.md`
  - 全流程独立审计证据：`.exp_audit/gate0a_v1_3/`（`PASS`）、`.exp_audit/gate0b_v1_3/`（`PASS`）、`.exp_audit/gate1_v1_3_pre_eval/`（`PASS`）、`.exp_audit/gate1_v1_3_final/`（`PASS (Audit) / HARD_STOP`）

### Next Actions（`v1.3` Gate 1 `HARD_STOP` 停机复盘，等待人类拍板）
1. **`v1.3` Gate 1（`stack_blocks_two`, `demo_clean`, `150.ckpt`, 4 组 × 25 局 = 100 局）已证实正向结果**：
   - **底座健康度 ✅**：`150.ckpt` 在 74 个未见 `demo_clean` 种子上达 **`48.6%` (`36/74`)**（Gate 0B 20 种子 `55.0%`），彻底消除 `demo_randomized` 84% 杂物污染；
   - **零误伤保持率 ✅**：`G1/G2/G3/G4` 在 5 个 `clean_sanity` 种子全部 **`100% (5/5)`**，`0` 误触发；
   - **物理一票否决与 `< 100 ms` 核心路由 ✅**：`RouteDecisionLatency` 从 `G2 = 232.38 ms` 暴降至 `G3 = 87.97 ms`、`G4 = 82.36 ms`（`-64.6%`，`< 100 ms` ✅），`Grounding2DLatency = 747.42 ms`（`< 1200 ms` ✅），单进程峰值显存 `8.11 GB`（`<= 15.0 GB` ✅）；
   - **前缀续写平滑交接 ✅**：`PeakHandoffAcc` 由 `G2 = 498.76` → `G3 = 299.12` → `G4 = 141.37 rad/s²`（**`G4` 较 `G3` 下降 `-52.7%`**，远超 `-30%` 门禁），`Survival@30 = 100%`；
   - **触发覆盖与规则补全 ✅**：`G3` 较 `G2` 将 `NO_MATCHING_RULE` (`11 -> 0`) 与 `IK_UNREACHABLE_SAFE_ABORT` (`6 -> 0`) 全部清零，原语执行覆盖率达 `20/20 (100%)`。
2. **触发 `HARD_STOP` 的精确根因（详见 `PITFALLS.md` #31–#32）**：
   - **核心瓶颈**：`Effective_SR`: `G1=0%, G2=0%, G3=0%, G4=5.0% (1/20, seed 1080)`。根因在于 `Gen 0 -> Gen 1` 校准为躲避 `IK_UNREACHABLE_SAFE_ABORT`，将 6 条规则全部退化成了**纯机械臂关节复位（`release_and_retreat + align_to_pose($stage_anchor_qpos)`）而不对被碰移的方块执行物体位姿修正（`push_to_region` / `grasp_target`）**；交回确定性冻结 `DP3-XYZRGB` 后，底座面对未复位的方块连续 3 次重复 `empty_grasp` 触发 `max_retry_exceeded`（`G3 20/20`, `G4 12/13`）。
   - **跨回合 RNG 漂移**：`G4` 在 L1/L2 执行 `inpainting` 后自 L3(`1025`) 起出现 7 局 `non_recovery_drift_success=true`（已由 Guard 5 100% 剔除出 `Effective_SR`），需隔离 `inpainting_handoff.py` 的局部 `torch.Generator` 与进程级状态。
3. **等待人类拍板**：严格按规范书 §5 冻结仓库、暂不启动选项 C（VLA 底座），由人类基于 `outputs_local/v1_3_gate1_videos/` 与根因分析决定下一步修复路线（见汇报决策选项）。

---

## 2. `recovery_mvp` 正式实验与审计账本（同步自 `.exp_audit/ledger.md`）

| Exp ID | 阶段 | Commit / Diff 基线 | 关键配置 | 核心实测指标 / 结果 | Auditor 结论 | 原始证据与远端日志路径 |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| `step13_base_dp_smoke` | Step 1.3 冒烟 | `3845043` + 4 项远端已审修复 | `handover_block`, `demo_clean_smoke_3` (`NUM_DEMOS=3`, `EPOCHS=2`, `BS=16`, 3-cam RGB + 14D qpos, `horizon=16`, `n_obs=2`, `n_act=8`, `EMA=True`, `GPU 0`) | 3/3 demos (849 frames); `obs_feature_dim=1550`; `train_loss 1.0435 -> 0.9948`, `val_loss 1.0091 -> 0.9845`; `peak_alloc=7.26 GB`; EMA ckpt & inference OK | **PASS** | `.exp_audit/step13_base_dp_smoke/` ; `/mnt/sda/students/yangxi/outputs/logs/dp_smoke_20261226_013203.log` |
| `gate0_infra_precheck` | Gate 0 基础设施预检 | `20759d1` + `UnStableError` 跳过 | `GPU 1` (`CUDA_VISIBLE_DEVICES=1`): `audit_anti_cheat` + `pytest` + `Qwen2.5-VL-3B` (`bnb_nf4`) + `diag_3d_grounding` (20 imgs) + `compile-g2` | Audit `0 err/0 warn`, `pytest 17/17`; Qwen3B Y/N `96.34 ms`, peak `4.03 GiB`; 纯 3D 几何误差 `0.66–1.12 mm`（暴露杂物挑选与质心偏差问题）; `compile-g2` 因服务器 `googleapis.com` 超时受阻 | **PARTIAL / BLOCKED(NET)** | `.exp_audit/gate0_infra_precheck/` ; `/mnt/sda/students/yangxi/outputs/logs/gate0_*` |
| `gate0_a3_fixes` | Gate 0 A3 修复复验 | `20759d1` + 已审修复（`diag_3d_grounding.py`, `qwen3b_client.py`） | `GPU 1` (`CUDA_VISIBLE_DEVICES=1`): `audit_anti_cheat` + `pytest` + 20-img `diag_3d_grounding`（零深度偷看表面参考点）+ `Qwen2.5-VL-3B` (`bnb_nf4`, `max_new_tokens=32`) | Audit `0 err/0 warn`, `pytest 17/17`; 3D 20/20 有效 `mean_error_m=0.00959 m` (<0.025m), `median=0.00102 m`, `cv_vs_gl=0.0 m`; Qwen3B Y/N `75.31 ms` (<100ms), 3/3 2D bbox 完整, OOB/截断严格 `PARSE_FAIL`, peak `4.85 GiB` | **PASS** | `.exp_audit/gate0_a3_fixes/` ; `/mnt/sda/students/yangxi/outputs/logs/gate0_a3_*` |
| `gate0_g2_g4_smoke` | Gate 0 G2 编译与 G2/G4 冒烟 | `20759d1` + System 3 Prompt Schema 加固 | `compile-g2` (`gemini-4-neon`, `MEDIUM`); GPU 0 `G2` + GPU 1 `G4` 并行单回合冒烟 (`200.ckpt`, `seed=2000`) | 冻结 `agentchord_static.json` (`eac4799a...`, 4 stages); `G2` `7.735 GB`, `G4` `7.729 GB`; 0 报错 | **PASS** | `.exp_audit/gate0_g2_g4_smoke/` ; `/mnt/sda/students/yangxi/outputs/logs/gate0_*` |
| `gate1_mine_and_calibrate` | Gate 1 选种与 `Gen 0->1` 校准 | `20759d1` + `demo_keyframe_extractor.py` Group 兼容 | 10 路并行扫 `1000..1049`（排除 5 个 `UnStableError`）锁 `10 calib / 20 test`；仅在 `calib` 上完成 `Gen 0->1` 并冻结 `playbook_genK.json` (`1cb92a5f...`) | `G1` `0/45 = 0.0%`; 12/12 不可变契约锁死、0 泄露、0 硬编码 | **PASS** | `.exp_audit/gate1_mine_seeds/`, `.exp_audit/gate1_calibrate/` |
| `gate1_eval_final` | Gate 1 Stage 0 20 种子盲测（G2/G3/G4） | 零新增改动（12/12 不可变完整） | GPU 0+1 8 路并发，`200.ckpt`, `demo_randomized`, `stage0_test` (`[1012..1026,1028..1032]`), `bnb_nf4`, `tau_var=0.12` | **G2**: `SR=0.0%, Surv@30=30.0%, Acc=1865.41, Lat=924.5ms`; **G3**: `SR=0.0%, Surv@30=5.6%, Acc=1406.50, Lat=1379.8ms`; **G4**: `SR=0.0%, Surv@30=21.1%, Acc=1487.08, Lat=1352.7ms`; 峰值显存 `8.19 GB`; `fairness_warnings=[]` → **Gate 1 `HARD_STOP`** | **PASS (Audit) / HARD_STOP** | `.exp_audit/gate1_eval_final/` ; `/mnt/sda/students/yangxi/outputs/stage0_gate1_summary.json` |
| `clean_diag_11seeds` | 纯白桌面诊断对照与录屏（9 失败 + 2 成功种子） | 零改仓诊断脚本 | GPU 0 四路并发（避让 GPU 1 他人任务），`demo_clean`, `200.ckpt`, `bnb_nf4`, `tau_var=0.12` | 9 失败种子四组均 `0/9`；2 成功种子(`1003,1005`) 原始底座 `2/2`、三恢复组均 `0/2`（误触发+卡 Stage 0 误松爪）；前缀续写交接 `Surv@30=11/11 (100%)`、`Acc=682.8`（优于硬切 `805.6/2136.9`） | **DIAG COMPLETE** | `outputs_local/clean_diag_videos/` ; `/mnt/sda/students/yangxi/outputs/logs/clean_diag_master_20261226_202746.log` |
| `v1_1_clean_diag_smoke` | `v1.1` Stage 1 冒烟与 RNG 隔离验证（`[1003, 1005]`） | `20759d1` + `v1.1` 4 项修复 + `sample_action_chunks` RNG 隔离（14 项不可变锁定） | GPU 0 `BaseDP` + GPU 1 `CalibInpaint`，`demo_clean`, `200.ckpt`, `v1_1/playbook_genK.json` (`ba2f2053...`), `tau_var=0.12` | `BaseDP` 与 `CalibInpaint` 均 **`2/2` 成功、`0` 误触发、步数完全一致（`297` / `269` 步）**，峰值显存 `7.52 GB`；远端/本地 `audit_anti_cheat` 0 err / 0 warn，`pytest 22/22` | **PASS** | `.exp_audit/v1_1_clean_diag_smoke/` ; `/mnt/sda/students/yangxi/outputs/logs/clean_diag_v1_1_smoke_20261227_034506.log` |
| `v1_1_clean_diag_final` | `v1.1` Stage 3 纯白桌面 11 种子四组对照与四列录屏 | 零新增代码改动（14/14 不可变 + 8/8 脚本与核心模块 SHA-256 一致） | GPU 0 (`CalibHC+CalibInp`) + GPU 1 (`BaseDP+StaticHC`)，`demo_clean`, `200.ckpt`, `v1_1/agentchord_static.json` (`c284e997...`), `v1_1/playbook_genK.json` (`ba2f2053...`), `tau_var=0.12` | **门禁 1 PASS**：`[1003,1005]` 四组全 `2/2` 且 `0` 误触发；**门禁 2 PARTIAL (`n=1`, 仅 `1008`)**：`Acc 219.64` vs `296.49` (`-25.92%`), `Surv@30 0/1` vs `1/1`；**门禁 3 NOT MET**：四组有效救活均 **`0/9`**（8/9 静默 800 步 `trig=0`；`CalibInpaint` `1010` 为 `trig=0, prim=0` 非恢复跨回合漂移，不计入救活）；峰值显存 `7.54 GB` | **PASS (Audit) / GATE 2–3 NOT MET** | `.exp_audit/v1_1_clean_diag_final/` ; `outputs_local/clean_diag_v1_1_videos/` ; `/mnt/sda/students/yangxi/outputs/logs/clean_diag_v1_1_master_20261227_035610.log` |
| `dp_ckpt_sweep_readonly` | `v1.1` 历史扫测归档 | `2363346` (`main` 封存基线) | 2D-DP `handover_block` 20 种子原生扫测（`50.ckpt` / `100.ckpt` / `150.ckpt`） | `50.ckpt`: **10/20 (50.0%)**; `100.ckpt`: **7/20 (35.0%)**; `150.ckpt`: **9/20 (45.0%)** | **ARCHIVED** | `/mnt/sda/students/yangxi/tmp/dp_ckpt_sweep/ep{50,100,150}_{a,b}.jsonl` |
| `gate0a_v1_2_smoke` | `v1.2` Gate 0A 冒烟与物理否决实机验收 | `95bd152` (`exp/v1.2-dp3-stack-blocks`, 14/14 不可变一致) | GPU 0 (`HF_HUB_OFFLINE=1`), `handover_block` `demo_clean`, `200.ckpt` (`520c02c3...`), `bnb_nf4`, `tau_var=0.12`；`[1003,1005]` 零误伤回归 + `seed=1008` Schema `v1.2` 物理一票否决实机核验 | 双端 `audit 0/0`, `pytest 28/28`; `[1003,1005]` **`2/2 (100%)` 成功、`0` 触发、`297/269` 步逐帧一致**、`non_recovery_drift=false`; `seed=1008` `step=119` 触发 `oscillation`+`ee_obj_far` 拦截；`step=361` 自然空爪 `4.126 mm` 触发 `empty_grasp` 被 `empty_gripper` `<1 ms` 拦截（`vlm_ask_yes_no_calls=0` 零持物幻觉；后续 `$obj_3d_xyz` 绑定调 1 次 `locate_target_2d` 耗时 `958.37 ms`）；峰值显存 `7.544 GB` | **PASS** | `.exp_audit/gate0a_v1_2_smoke/` ; `/mnt/sda/students/yangxi/outputs/logs/gate0a_v1_2_{smoke,empty_veto}.log` |
| `v1_2_gate0b_root_cause` | `v1.2` Gate 0B 根因定案（`DP3` on `demo_randomized`） | `c616b5f` (`exp/v1.2-dp3-stack-blocks`) | `DP3-XYZRGB` (`0.245M` PointNet, 100 demos) 排雷：`normalizer['point_cloud']`、RGB `[0,1]` 通道顺序、动作切片 `full[2:8]`、EMA 权重差（`6.45e-4`）、在线 vs 离线点云 Chamfer | 零工程 Bug 已核实（在线 vs 离线 Chamfer = `0.000000 m`）；真正瓶颈：`demo_randomized` 杂物抢占 **84%** 点数（红/绿方块中位数仅 **96 / 66 点**），100 条演示下 `train_loss` 骤降至 `2e-6` 过拟合记忆背景；失败局 `b1` 被碰移 `2–5 cm`（差 `9 mm`，`L1=0.131 m` vs `0.140 m`）即触发 `empty_grasp` → 拍板切换 `v1.3` 选项 A（`demo_clean` 100 条） | **ROOT_CAUSE_LOCKED** | `docs/mvp_spec_for_ai_v1_3.md` §1.1 |
| `gate0a_v1_3` | `v1.3` Gate 0A 最小增量与锁哈希 | `242f694` / `22fc7a4` (`exp/v1.3-dp3-clean`) | 双口径延迟拆账（`decision_latency_ms` / `grounding_2d_latency_ms`）、`use_rgb=true`、`stack_blocks_two` 切 `demo_clean`；锁定 `.exp_audit/baseline_sha256_v1_3.txt` (14/14) | 双端 `audit 0 err/0 warn`、`pytest 33/33 passed`；14/14 不可变文件逐字节一致（仅改规范授权 4 项） | **PASS** | `.exp_audit/gate0a_v1_3/` |
| `gate0b_v1_3` | `v1.3` Gate 0B 100 `demo_clean` + `DP3-XYZRGB` 精训与体检 | `4de7002` (`exp/v1.3-dp3-clean`, 14/14 不可变一致) | 100 条纯 `demo_clean` (`max_seed=711<900`, 31,453 帧, 6D XYZRGB) 训 `200 ep` (`ckpt_every=50`)；未见 20 种子 `1000..1019` 择优 + 20 图 3D 体检 + 单进程显存/双口径延迟预检 | **`150.ckpt` `SR_G1 = 11/20 (55.0%)`**（锁定 `30615242...`），`200.ckpt` `14/20 (70.0%)`；3D 定位 `20/20` `mean_err=0.79 mm`；单进程峰值显存 `7.956 GB`；`veto=0.064 ms`, `yn p95=78.45 ms`, `g2d p95=635.67 ms` | **PASS** | `.exp_audit/gate0b_v1_3/` ; `/mnt/sda/students/yangxi/outputs/v1_3_gate0b/` |
| `gate1_v1_3_final` | `v1.3` Gate 1 四组严格盲测（`G1/G2/G3/G4` × 25 局 = 100 局） | `b543588` (`exp/v1.3-dp3-clean`, 20/20 不可变一致) | `stack_blocks_two` `demo_clean`, `150.ckpt` (`30615242...`), `tau_var=3e-5` (`bd7c8bb9...`), `20 test + 5 clean_sanity`, `G2`: `agentchord_static.json` (`f78e021b...`), `G3/G4`: `playbook_genK.json` (`579753dc...`, 仅 10 `calib` 1 轮校准) | **G1**: `Eff_SR=0%`, `ZeroHarm=100%`, `VRAM=5.68GB`; **G2**: `Eff_SR=0%`, `Acc=498.76`, `DecLat=232.4ms`, `G2D=852.5ms`, `ZeroHarm=100%`; **G3**: `Eff_SR=0%`, `Acc=299.12`, `Surv@30=100%`, `DecLat=88.0ms`, `G2D=779.9ms`, `ZeroHarm=100%` (`20/20 max_retry`); **G4**: `Eff_SR=5.0% (1/20, seed 1080)`, `drift=7`（已剔除）, `Acc=141.37 (-52.7%)`, `Surv@30=100%`, `DecLat=82.4ms`, `G2D=747.4ms`, `ZeroHarm=100%`, `VRAM=8.11GB`, `fairness_warnings=[]` → **`HARD_STOP`** | **PASS (Audit) / HARD_STOP** | `.exp_audit/gate1_v1_3_final/` ; `outputs_local/v1_3_gate1_videos/` ; `/mnt/sda/students/yangxi/outputs/v1_3_stage0_stack_blocks_two_clean/stage0_gate1_summary.json` |

---

## 3. 历史参考：`archive_v2` 探路基线结果（只读归档，不作新版主表）

> 单目 `head_camera` 300 epoch DP（`handover_block_official_dp_300.ckpt`）+ v2.0 静态盲编 + Flush/Re-seed 硬切，140 局配对实测（详见 `docs/experiment_progress_and_pitfalls.md`）：

| 评测切面 | 配对种子 | Baseline SR | v2.0 Ours SR | 3B P50 / P99 延迟 | 峰值显存 | 核心教训（已驱动新版 MVP） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `id_demo_clean` | 30 (`100..129`) | **70.0%** (`21/30`) | **30.0%** (`9/30`) | `125.16 / 133.99 ms` | `14.1 GB` | 13 例成→败中 `10/13` 因 Flush/Re-seed 硬切破坏 DP 惯性 → 升级为不断流 + 前缀续写交接 |
| `ood_demo_randomized` | 30 (`200..229`) | **0.0%** (`0/30`) | **0.0%** (`0/30`) | `128.24 / 141.20 ms` | `15.1 GB` | 单目 300 epoch 底座在强随机化下崩盘 → 升级为官方 3-cam + EMA 充分收敛底座 |
| `ood_zone_c_refusal` | 10 (`300..309`) | **0.0%** (`0/10`) | **100% 安全拒答** | `130.07 / 143.49 ms` | `14.1 GB` | 零伪成功、零撞桌；IK 零副作用预检优势完整保留进 `ik_safety_gate.py` |
