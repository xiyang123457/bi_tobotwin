# EXP_LEDGER.md — `bi_tobotwin` 实验账本与断点续传快照

> **用途**：本文件是新对话接管时的**唯一真实进度真相源（Single Source of Truth）**。每次阶段推进或对话结束前必须更新顶部快照，并严禁填写未经原始日志核验的估算数字。

---

## 1. 当前进度快照（Current Snapshot）

- **最后更新**：2026-12-28 18:40
- **当前阶段**：**`v1.3` Gate 0A 最小增量代码实现（选项 A：`DP3-XYZRGB + stack_blocks_two demo_clean` + 双口径延迟拆账）→ 双端 `audit` / `pytest` 验收与服务器 04 环境/存量 11 条 `demo_clean` 摸底**
- **Git 分支状态**：
  - `main`：严格锁死在 **`2363346`**（完整封存 `handover_block + DP v1.1` 证据与 `.exp_audit/baseline_sha256_v1_1.txt`，零改动）
  - `exp/v1.2-dp3-stack-blocks`：保留在 **`c616b5f`** 不动（含 `v1.2` 规范书、3 项通用修复、`.exp_audit/baseline_sha256_v1_2.txt` 与零特权 `FrozenDP3Runner`）
  - 当前工作分支：**`exp/v1.3-dp3-clean`**（基于 `c616b5f` 新建，含 `v1.3` 最小增量修改；`.exp_audit/baseline_sha256_v1_3.txt` 待主控亲自锁定）
- **远端服务器 04（`yangxi@219.230.77.42`）实时状态**：
  1. **代码同步与哈希一致**：远端 `/home/yangxi/bi_tobotwin` 已同步最新 `v1.2` 代码，14 项不可变文件 `sha256sum` 与 `.exp_audit/baseline_sha256_v1_2.txt` 逐字节 `14/14` 一致；远端 `audit_anti_cheat.py` 0 err / 0 warn，`pytest` **28/28 passed**。
  2. **GPU 与进程清零**：GPU 0 / GPU 1 均无 `yangxi` / `robotwin_mvp` 残留进程，`/mnt/sda` 余量 `2.1 TB`。
  3. **已核实 Gate 0B 前置事实**：官方 `_eval_step_limit.yml` L46 确认 `stack_blocks_two: 800`；`camera.py` `get_pcd()` 确认 100% 源自 `head_camera` 深度反投影 + 固定框 `[[-0.6, -0.35, 0.7401], [0.6, 0.35, 2.0]]` + 1024 点 FPS（零 GT mask）；`robotwin_mvp` 环境锁定 `torch 2.5.1+cu124 / transformers 4.57.6 / bnb 0.45.5 / numpy 1.26.4 / open3d 0.18.0`，缺失 `pytorch3d`（严禁升级 `torch`）。
- **最新锁定产物路径与哈希（`v1.2` 不可变契约：14/14 全一致）**：
  - `v1.2` 14 项不可变基准哈希：`.exp_audit/baseline_sha256_v1_2.txt`
  - Gate 0A 终审证据：`.exp_audit/gate0a_v1_2_smoke/`（`VERDICT: PASS`）

### Next Actions（等待人类拍板决定下一步路线）
1. **`v1.1` 纯白桌面（`demo_clean` 11 种子）实测核心结论（详见 `PITFALLS.md` #26–#27）**：
   - **门禁 1（零误伤）✅ PASS**：`[1003, 1005]` 四组全部 **`2/2 (100%)` 保持成功、`0` 次误触发**，步数与 `BaseDP` 逐帧一致（`297` / `269` 步）；对比 `v1.0`（`0/2` 全打坏）彻底根治误伤与误松爪。
   - **门禁 2（交接平滑）⚠️ PARTIAL (`n=1`)**：仅 `seed=1008` 触发恢复与交接；`CalibInpaint` `PeakHandoffAcc=219.64 rad/s²` 较 `CalibHardCut`（`296.49 rad/s²`）下降 **`25.92%`**（距 `-30%` 差 4.1%，且 `Surv@30=0/1` vs `1/1`，样本量 `n=1` 不具统计显著性）。
   - **门禁 3（真实救回）❌ NOT MET（有效救活 `0/9`）**：9 个失败种子中 **8/9** 全程 800 步 `num_triggers=0`（检测器漏报：`tau_var=0.12` 较 `200.ckpt` 实际 `sigma_dp~0.015–0.04` 高 ~6×、慢速徘徊逃过 `stall`），唯一触发的 `seed=1008` 重试 4 次仍 `max_retry_exceeded`。（注：`CalibInpaint` 在 `seed=1010` 的 `ok=True` 为 `trig=0, prim=0` 的跨回合状态漂移，经 `exp-auditor` 定性**严禁计为有效恢复救活**。）
2. **待人类拍板的 3 条分支路线**：
   - **路线 A（先攻触发盲区 `v1.2`）**：按 `mvp_spec_for_ai.md` 3.3 节公式从 `demo_clean_mvp_100` 演示真实标定 `tau_var = Q95(demo_sigma_dp) * 1.25` + 补齐阶段进展超时/低频语义心跳检测（仅基于合法观测），验证能否在纯白桌面唤醒那 8/9 静默徘徊局并真实救回 `>= 3/9`；
   - **路线 B（换更强冻结 VLA 底座如 `π0` / `RDT-1B` 攻克 `demo_randomized`）**：解决 `200.ckpt` 在花纹随机桌面 0% 视觉全盲与窄吸引域天花板；
   - **路线 C（A + B 并行）**：先用 1 天完成 `tau_var` 真实标定与静默徘徊触发验证纯白桌面救回上限，再无缝切换冻结 VLA 底座攻克 `demo_randomized`。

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

---

## 3. 历史参考：`archive_v2` 探路基线结果（只读归档，不作新版主表）

> 单目 `head_camera` 300 epoch DP（`handover_block_official_dp_300.ckpt`）+ v2.0 静态盲编 + Flush/Re-seed 硬切，140 局配对实测（详见 `docs/experiment_progress_and_pitfalls.md`）：

| 评测切面 | 配对种子 | Baseline SR | v2.0 Ours SR | 3B P50 / P99 延迟 | 峰值显存 | 核心教训（已驱动新版 MVP） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `id_demo_clean` | 30 (`100..129`) | **70.0%** (`21/30`) | **30.0%** (`9/30`) | `125.16 / 133.99 ms` | `14.1 GB` | 13 例成→败中 `10/13` 因 Flush/Re-seed 硬切破坏 DP 惯性 → 升级为不断流 + 前缀续写交接 |
| `ood_demo_randomized` | 30 (`200..229`) | **0.0%** (`0/30`) | **0.0%** (`0/30`) | `128.24 / 141.20 ms` | `15.1 GB` | 单目 300 epoch 底座在强随机化下崩盘 → 升级为官方 3-cam + EMA 充分收敛底座 |
| `ood_zone_c_refusal` | 10 (`300..309`) | **0.0%** (`0/10`) | **100% 安全拒答** | `130.07 / 143.49 ms` | `14.1 GB` | 零伪成功、零撞桌；IK 零副作用预检优势完整保留进 `ik_safety_gate.py` |
