# bi_tobotwin：面向黑盒冻结双臂扩散策略的恢复编译框架（IROS 2027 MVP）

> **AI / 新对话快速接管入口**：请按顺序阅读 [AGENTS.md](AGENTS.md) → [EXP_LEDGER.md](EXP_LEDGER.md) → [EXP_PLAN.md](EXP_PLAN.md) → [PITFALLS.md](PITFALLS.md)
> **完整实施计划书**：[docs/mvp_implementation_plan.md](docs/mvp_implementation_plan.md)
> **历史 v2.0 复盘**：[docs/experiment_progress_and_pitfalls.md](docs/experiment_progress_and_pitfalls.md)

## 仓库目录总览

| 目录 | 职责 |
| :--- | :--- |
| `recovery_mvp/` | **当前正式 MVP 代码库**（严格隔离特权真值、统一全局步数账本、5 通用原语、平滑交接、校准/测试物理隔离、共享显卡显存门控） |
| `deploy/server04/` | 课题组服务器 04（`219.230.77.42 / yangxi`）零 `sudo` 装机、用户级 Vulkan EGL 配置、空闲显存检卡与开机体检脚本 |
| `archive_v2/` | 上一代 v2.0 静态盲编基线代码只读归档（仅供历史参考，不参与当前实验与审计） |
| `logs/` | 历史 v2.0 140 局配对评测记录与对照视频 |
| `docs/` | MVP 实施计划书、排坑日志与架构配图 |

## 最小化本地验证（Step 1.1）

```bash
python recovery_mvp/scripts/audit_anti_cheat.py
pytest -q recovery_mvp/tests/test_anti_cheat_and_guards.py
```
