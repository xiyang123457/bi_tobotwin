# AGENTS.md — `bi_tobotwin` 仓库接管指南与强制操作红线

> 本文件位于仓库根目录，由 AI Agent 自动加载。任何新对话在修改代码或操作远端服务器前，**必须先按下方顺序阅读交接包**，并严格遵守不可变契约与服务器规范。

## 1. 项目一句话定位
面向黑盒冻结双臂扩散策略（Frozen Diffusion Policy）的非侵入式恢复编译框架（**IROS 2027 MVP**，平台：RoboTwin 2.0 / SAPIEN，机器人：Aloha-AgileX 14D）：**System 3 离线策略接地编译与验证集校准 + System 2 本地 4-bit Qwen2.5-VL-3B 事件驱动路由与深度反投影 3D 定位 + System 1 冻结 DP、IK 安全门控、5 通用原语与前缀续写平滑交接**。

## 2. 新对话强制接管阅读顺序（先读再动）
1. **`AGENTS.md`**（本文件）：掌握红线、不可变文件、服务器路径与标准命令。
2. **`EXP_LEDGER.md`**：查看最新本地/远端快照（包括正在运行的 `tmux`、未回流的远端热修与下一步行动）。
3. **`EXP_PLAN.md`**：明确当前所处阶段、待执行实验队列与 Go / Fix / Stop 量化门禁（完整背景见 `docs/mvp_implementation_plan.md`）。
4. **`PITFALLS.md`**：避开已验证的驱动/仿真/策略/网络坑点，严禁重复踩坑或重跑已证伪方案。

## 3. 仓库核心目录地图

| 路径 | 角色与权限 |
| :--- | :--- |
| `recovery_mvp/` | **当前正式 MVP 代码库**（`env_wrapper/`、`system1/`、`system2/`、`system3/`、`configs/`、`scripts/`、`tests/`） |
| `deploy/server04/` | 课题组服务器 04 零 `sudo` 环境配置（`env_server04.sh`）、装机、同步（`sync_to_server04.ps1`）与 3-cam DP 训练脚本 |
| `docs/` | 正式计划书 `mvp_implementation_plan.md`、历史复盘 `experiment_progress_and_pitfalls.md` 与论文配图 |
| `.exp_audit/` | `/remote-exp-loop` 独立审查证据目录（含 `baseline_sha256.txt`、各阶段 `git_diff.patch` 与 `ledger.md`） |
| `READY_FOR_EXP.flag` | Step 2–4 全量模块就绪交付清单与 Gate 0/1 命令参考 |
| `archive_v2/`、`logs/` | 上一代 v2.0 探路基线**只读归档**，严禁修改，不参与当前 MVP 实验 |

## 4. 不可变文件契约（Immutable Contract — 严禁擅自修改）
以下文件由 `.exp_audit/baseline_sha256.txt` 锁定哈希，**任何优化或修 bug 均严禁擅自改动**；若怀疑其中存在 bug，必须立即停机并向人类汇报拍板：
- `recovery_mvp/configs/constants.yaml`
- `recovery_mvp/configs/tasks_mvp.yaml`
- `recovery_mvp/env_wrapper/clean_obs_wrapper.py`
- `recovery_mvp/env_wrapper/budgeted_env_wrapper.py`
- `recovery_mvp/system3/patch_validator.py`
- `recovery_mvp/scripts/audit_anti_cheat.py`
- `recovery_mvp/scripts/run_eval.py`
- `recovery_mvp/scripts/summarize_metrics.py`
- 所有已生成的物理隔离种子文件：`recovery_mvp/configs/seeds/*`
- 所有已冻结的 Playbook 版本：`recovery_mvp/playbooks/*/agentchord_static.json`、`playbook_genK.json`

## 5. 科研实验与代码防作弊铁律（Guard 1–6）
1. **零特权真值（Guard 1）**：策略、路由与原语仅允许使用 `CleanObsWrapper` 白名单观测（RGB-D、相机内外参、14D 本体与物理指尖编码器），严禁读取 SAPIEN 内部物体真值 6D 位姿或接触标签。
2. **统一全局步数预算（Guard 2）**：`total_steps == dp_steps + primitive_steps <= max_steps`（`handover_block = 800`），恢复原语绝不享受额外步数。
3. **校准/测试物理隔离（Guard 3）**：规则校准与阈值调试仅限 `*_calib.json`，冻结手册后才能对 `*_test.json` 一次性盲测。
4. **通用原语零私货（Guard 4）**：`universal_primitives.py` 跨任务共享，严禁出现 `if task == ...`、颜色硬编码或字面世界坐标。
5. **正当修 Bug 与公平对照**：严禁使用 `try/except: pass` 静默吞报错、替换 NaN 为 0、跳过难样本或削弱竞品基线（G2/G3/G4 必须共享同一冻结 DP、同一套原语、同一 IK 门控与同一档云端模型 `Gemini 4 Neon Medium`）。
6. **先冒烟，再全跑 & 证据可溯源**：任何新代码先过 `audit_anti_cheat.py` + `pytest` + 小规模冒烟；账本中的每个数字必须绑定 Git Commit 与远端原始日志路径。

## 6. 课题组服务器 04（`219.230.77.42` / `yangxi`）强约束
- **路径映射**：
  - 本地仓库：`d:\experiments\bi_tobotwin`
  - 远端轻量代码：`/home/yangxi/bi_tobotwin`（系统盘 `/` 仅放代码与轻量配置）
  - 远端数据盘（`DATA_ROOT`）：`/mnt/sda/students/yangxi`（所有数据集、权重 `ckpts/`、虚拟环境 `miniforge3/`、输出 `outputs/`、pip/HF/torch 缓存与 `tmp/` **一律放这里**）
  - 严禁写入 `/mnt/nvme0n1` 或访问他人目录；`yangxi` 无 `sudo` 权限，严禁尝试提权。
- **GPU 与显存礼仪**：
  - **仅允许 GPU 0 / GPU 1**（单卡 48 GB，与他人共享；2–7 号卡系统级禁止）。
  - 启动任何 GPU 任务前**必须**先 `source deploy/server04/env_server04.sh` 并执行 `pick_safe_gpu <min_gb>`（或先查 `nvidia-smi`），显式设置 `CUDA_VISIBLE_DEVICES`；在线评测单实例显存控制在 **<= 15 GB**。
  - 长程训练/评测必须在 `tmux` 中运行，并将 stdout/stderr 重定向至 `/mnt/sda/students/yangxi/outputs/logs/` 带时间戳日志文件。
- **凭证与网络红线**：
  - 严禁在代码、命令、日志或 Git 中写入/打印任何密码、私钥或 API Key；私有 `.env` 必须保持 `chmod 600` 且留在 `.gitignore`。
  - **服务器 04 无法直连 `googleapis.com`**：涉及 System 3 云端编译（`compile-g2` / `calibrate`）时，在本地 Windows 执行后仅同步冻结 Playbook JSON 至服务器 04。

## 7. 高频标准命令速查

```bash
# 本地静态防作弊审计 + 全部 17 项单测（改动代码后必跑）
python recovery_mvp/scripts/audit_anti_cheat.py
python -m pytest -q recovery_mvp/tests/

# 同步本地代码至服务器 04（运行前务必先核对 EXP_LEDGER.md 确认远端无未回流热修！）
.\deploy\server04\sync_to_server04.ps1

# 远端服务器 04 标准激活与安全选卡
cd /home/yangxi/bi_tobotwin
source deploy/server04/env_server04.sh
activate_server04_env
pick_safe_gpu 16.0
```

## 8. 会话收尾强制维护协议
每次完成实验阶段、修复关键 bug 或结束对话前，必须同步更新：
1. **`EXP_LEDGER.md`**：刷新顶部「当前进度快照（Current Snapshot）」与实验汇总表（附 Commit、指标、Auditor 结论与原始日志路径）。
2. **`PITFALLS.md`**：将新发现的环境/仿真/策略坑点或被证伪方案补录为编号条目。
3. **清理残留**：确认无遗留异常 GPU 进程长期占卡，确认 `git status` 干净或明确说明未提交变更。
