# RoboTwin 2.0 双臂分层闭环实验总览（人类可读版）

> 本文档为开发与云端运维总览，规范真理源优先级固定为：`configs/ours_frozen_v2.yaml` 与 `schemas/*.json` > `prompts/ai_agent_kickoff_prompt.txt` > `docs/ai_implementation_plan.md`。

## 1. 系统三层架构

![三层架构总览](architecture_v2.jpg)

- **System 3（云端离线编译）**：锁定 `gemini-helium`（`allow_model_fallback=false`，指数退避最多 5 次），仅在离线阶段读取任务自然语言指令 + 初始 `head_camera` 图像 + 固定 4 原语 API 规范，编译出 1 份通过 `schemas/stage_predicate_playbook.schema.json` 校验的 `playbooks/{task_name}_v1.json`。在线评测期间 S3 调用次数为 0。
- **System 2（端侧事件驱动监工）**：单卡 24GB 显卡（RTX 3090/4090）常驻 4-bit `Qwen/Qwen2.5-VL-3B-Instruct`。CPU 事件门控（`stall` / `gripper_slip_or_empty` / `workspace_bound`，含 20 步冷却期与每回合最多 3 次上限）在异常时触发：`head_camera` 单主视角裁切并缩放至固定 `336x196`，按相机内外参 $K, T_{c\leftarrow w}$ 将桌面 3D 可达区投影为青/黄/紫 Shaded SoM，执行**单次前向受限 logits 提取**（严禁 `model.generate()`），再经确定性查表映射到恢复原语序列或安全拒答。
- **System 1（高频控制与原子恢复原语）**：Baseline 与 Ours 共享同一份冻结 Diffusion Policy（运行时校验 SHA-256 与 `requires_grad=False`）及共享 `EpisodeBudget(max_steps)`。恢复前执行零副作用 IK 链预检，仅允许 4 个冻结原子原语（`retract_safe`、`re_grasp_anchor`、`release_and_align`、`resume_dp`），交还控制权时强制清空旧动作块并用恢复后静止帧重填 `n_obs_steps` 份观测历史。

## 2. 仓库目录结构

```text
bi_tobotwin/
├── configs/
│   ├── ours_frozen_v2.yaml                       # 只读冻结全局参数
│   ├── eval_seeds_manifest.json                  # 固定 seed 清单（仅填哈希）
│   ├── arm_workspace_calibration.template.yaml   # 标定模板
│   └── arm_workspace_calibration.yaml            # Stage 0 实测生成后冻结
├── prompts/                                      # 只读冻结提示词与图例
├── schemas/                                      # 只读冻结 JSON Schema
├── docs/
│   ├── ai_implementation_plan.md                 # AI 执行规范（已与冻结包同步）
│   ├── human_implementation_plan.md              # 本文档
│   ├── experiment_progress_and_pitfalls.md       # 实验进度日志、踩坑记录与注意事项（持续维护）
│   └── architecture_v2.jpg                       # 三层架构图
├── deploy/                                       # 云端 3090/4090 一键装机与开机执行脚本
│   ├── env_cn.sh                                 # 国内镜像、数据盘与无头 Vulkan 配置
│   ├── 01_bootstrap_cloud.sh                     # 幂等装机（RoboTwin + DP + VLM 依赖）
│   ├── 02_download_ckpt_and_assets.sh            # 拉取社区 300.ckpt 与 Qwen3B 权重
│   ├── preflight_check.py                        # 10 秒开机硬件/依赖/显存自检
│   └── run_stage.sh                              # Stage 0–3 一键入口
├── scripts/
│   ├── inspect_ckpt.py                           # Stage 0 权重静态拆包 + 1帧前向探针
│   ├── calibrate_workspace.py                    # Stage 0 1-frame 标定 + SoM 调试图导出
│   ├── compile_playbook.py                       # Stage 2 System 3 离线编译 + Schema/Tokenizer 校验
│   └── eval_paired.py                            # Stage 1/3 裸跑与同 seed 配对评测 + JSONL 落盘
└── src/
    ├── config_loader.py                          # 只读配置/标定加载与冻结校验
    ├── audit.py                                  # JSONL 严格校验落盘、NVML 显存监控、配对统计
    ├── env/robotwin_adapter.py                   # RoboTwin 2.0 适配、Zone C OOD 放置、共享步数账本
    ├── policy/dp_handoff_controller.py           # 冻结 DP（双模式加载）、Chunk 队列与 Handoff 协议
    ├── primitives/ik_checker.py                  # 零副作用 IK 链预检（Zone C -> AABB/臂展 -> 干跑规划）
    ├── primitives/recovery_primitives.py         # 4 个冻结原子原语与可插拔 AnchorResolver
    ├── vision/som_renderer.py                    # 336x196 裁切缩放与 3D-to-2D 青/黄/紫 Shaded SoM
    ├── vlm/qwen3b_probe.py                       # 4-bit Qwen2.5-VL-3B 单次前向受限 Logits 探针
    ├── vlm/s3_compiler.py                        # System 3 Gemini 2.5 Flash 离线编译器（无降级）
    └── router/playbook_router.py                 # 事件门控（EventGate）与 Playbook 确定性查表路由器
```

## 3. 云端 RTX 3090 / 4090 开机一键执行流程

```bash
# 0. 在项目根目录准备 .env（含 GEMINI_API_KEY 或 VERTEX_API_KEY，供 Stage 2 离线编译使用）
# 1. 首次开机一键装机（AutoDL / 算力云自动识别 /root/autodl-tmp）
bash deploy/01_bootstrap_cloud.sh

# 2. 拉取社区 DP 权重 (mingchens/EnsembleVLA 300.ckpt) 并预缓存 Qwen2.5-VL-3B
bash deploy/02_download_ckpt_and_assets.sh

# 3. 按序推进 Stage 0 -> Stage 1 -> Stage 2 -> Stage 3
bash deploy/run_stage.sh stage0   # 权重拆包、1帧探针、标定与 3 张 SoM 调试图
bash deploy/run_stage.sh stage1   # 10-seed demo_clean Baseline 验证（要求 20%~80%）
bash deploy/run_stage.sh stage2   # System 3 单次离线编译 + Tokenizer 校验 + 共驻显存压测 (<=22GB)
bash deploy/run_stage.sh stage3   # 绿灯确认后运行 id/ood/zone_c 同 seed 配对评测
```
