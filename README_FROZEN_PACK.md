# RoboTwin 2.0 冻结实验产物包（v2.0）

本压缩包**不含具体 Python 业务代码**，只包含所有已定稿、可直接冻结的配置、任务无关 Prompt、严格 JSON Schema 与给 AI 编程助手的开工指令。直接解压到你本地已建好的 `project_root/` 目录即可与原有骨架无缝合并（不会覆盖 `docs/`、`scripts/`、`src/`）。

## 解压命令
```bash
unzip -o robotwin2_frozen_pack_v2.zip -d /path/to/your/project_root
```

## 文件清单与权限分级

| 压缩包路径 | 权限级别 | 用途说明 |
| :--- | :--- | :--- |
| `configs/ours_frozen_v2.yaml` | **只读冻结** | 全局唯一参数真理源（模型锁死、336×196 分辨率、青/黄/紫 SoM、事件门控阈值、共享步数与 Go/No-Go 判据） |
| `prompts/s3_compiler_meta_prompt.txt` | **只读冻结** | 任务无关的 System 3 离线编译 Meta-Prompt（零物体硬编码，仅吃 `{task_instruction}` + 初始图） |
| `prompts/s2_probe_system_prompt.txt` | **只读冻结** | 本地 4-bit Qwen2.5-VL-3B 单字母受限分类 System Prompt |
| `prompts/s2_probe_user_template.txt` | **只读冻结** | 本地 3B 动态槽位 User Prompt 模板（运行时由 Playbook 填入 `{question}` 和 `{choices_csv}`） |
| `prompts/s2_overlay_legends.json` | **只读冻结** | 两种系统级固定视觉模式（`som_3zone_reachability` / `clean_crop_336x196`）的图例文本 |
| `schemas/stage_predicate_playbook.schema.json` | **只读冻结** | System 3 编译产物 JSON Schema（程序化强校验，杜绝越权原语、非法多字符选项与漏写 `resume_dp`） |
| `schemas/episode_audit_log.schema.json` | **只读冻结** | 每 seed JSONL 审计日志 Schema（强制记录真实 API 调用、真实 wall-clock 与真实进程级 VRAM） |
| `prompts/ai_agent_kickoff_prompt.txt` | **直接复制使用** | 粘贴给 AI 编程助手的开工硬指令（含只读文件列表、五条红线、AUTO-EXEC 与 HALT 停机边界） |
| `configs/eval_seeds_manifest.json` | **填一次哈希后冻结** | 已锁定 10+30+30+10 个固定 seed；开跑前仅允许回填 `environment_snapshot` 中的路径与 SHA-256 |
| `configs/arm_workspace_calibration.template.yaml` | **标定一次后冻结** | 3 分钟 1-frame 标定模板；实测后另存为 `configs/arm_workspace_calibration.yaml` 并冻结 |

## 推荐启动姿势
1. 将之前生成的 `ai_implementation_plan.md` 和 `human_implementation_plan.md` 放进本地 `docs/`。
2. 将本 zip 解压进 `project_root/`。
3. 把 `prompts/ai_agent_kickoff_prompt.txt` 全文发给你的 AI 编程助手，先让它完成 **Stage 0（权重拆包 + 标定）** 和 **Stage 1（10-seed Baseline 裸跑验证）**，确认绿灯后再放行正式评测。
