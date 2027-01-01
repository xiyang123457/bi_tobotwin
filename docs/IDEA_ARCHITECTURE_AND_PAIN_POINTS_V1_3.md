# `bi_tobotwin`（System 3 → 中层 VLM System 2 → System 1）最新 Idea 架构与痛点总结（v1.3）

> **更新日期**：`2026-12-31`  
> **代码分支与快照**：`exp/v1.3-dp3-clean`（冻结于 `77ffe40`，`v1.3` Gate 1 100 局盲测终审归档）  
> **目标会议与平台**：**IROS 2027**；RoboTwin 2.0 / SAPIEN（Aloha-AgileX 14D 双臂），服务器 04（`GPU 0/1`，单进程在线峰值显存 `<= 15.0 GB`）  
> **关联真相源文档**：[EXP_LEDGER.md](../EXP_LEDGER.md) | [EXP_PLAN.md](../EXP_PLAN.md) | [PITFALLS.md](../PITFALLS.md) | [mvp_implementation_plan_v1_2.md](./mvp_implementation_plan_v1_2.md) | [mvp_spec_for_ai_v1_2.md](./mvp_spec_for_ai_v1_2.md) | [mvp_spec_for_ai_v1_3.md](./mvp_spec_for_ai_v1_3.md)

---

## 一、最新 Idea 核心架构（三层分层非侵入式恢复编译框架）

### 1. 一句话核心思想

**不改动底层冻结扩散策略（`DP` / `DP3-XYZRGB`）的任何权重**，在其外围构建一套**“顶层云端离线编译（System 3）+ 中层边缘 VLM 与物理一票否决毫秒路由（System 2）+ 底层通用原语与前缀续写平滑交接（System 1）”**的非侵入式失败恢复框架：
- 平时中层休眠零干扰，让冻结底座高速闭环运行；
- 一旦检出执行异常，中层先用 `< 1 ms` 物理不变量“一票否决”过滤小 VLM 的接触幻觉，仅在物理灰区或宏观语义判断时按需唤醒本地 4-bit **`Qwen2.5-VL-3B-Instruct`**（配合腕部相机 / FK 局部裁剪 + 合法 RGB-D 3D 反投影），匹配离线编译冻结的恢复手册；
- 底层经过 IK/碰撞安全门控后，调用 **5 个任务无关通用原语**将系统送回底座熟悉的吸引域（Basin），再通过**不断流观测队列 + 锁定原语末尾 `k_prefix=4` 步软掩码 DDIM 前缀续写**丝滑交回控制权。

---

### 2. 三层系统架构与闭环数据流

```mermaid
flowchart TD
    subgraph S3["System 3 · 顶层云端离线编译与校准 (本地 Windows, 0 GB 本地显存)"]
        KF["合法训练关键帧提取<br/>demo_keyframe_extractor.py<br/>(主动臂 basin_center_xyz + 14D 关节锚点)"] --> COMP["Gemini 4 Neon (Medium)<br/>compiler_neon.py<br/>编译 Schema v1.2 模态分流手册"]
        Calib["独立校准集失败切片<br/>(10 必败种子, 严禁触碰 test)"] --> COMP
        COMP --> VAL["patch_validator.py<br/>防硬编码/防物体尺寸作弊校验"] --> PB["冻结 Playbook JSON<br/>(frozen=true + SHA-256)"]
    end

    subgraph S2["System 2 · 中间层本地边缘诊断与 VLM 路由 (4-bit Qwen2.5-VL-3B, ~4.8 GB)"]
        DET["DualSourceAnomalyDetector<br/>双源异常检测:<br/>empty_grasp / slip / stall / oscillation / dp_high_variance"] -->|"触发异常"| ROUTER["PlaybookRouter (惰性短路)<br/>Step A: <1ms 物理一票否决<br/>(空爪编码器 + FK 臂物距)"]
        PB -.->|"只读挂载"| ROUTER
        ROUTER -->|"物理可确定 / 一票否决<br/>(proprio_only / veto=False)"| RULE["命中恢复规则与动作序列"]
        ROUTER -->|"物理灰区 / 宏观语义<br/>(veto_then_vlm / vlm_only)"| VLM["Qwen2.5-VL-3B (bnb_nf4)<br/>按手册切 left/right_wrist 或 fk_ee_crop<br/>Y/N 语义快判 (~75 ms) + 按需 2D 框定位"]
        VLM --> G3D["grounding_3d.py<br/>合法 2D+Depth 3D 反投影<br/>绑定 $obj_3d_xyz"] --> RULE
    end

    subgraph S1["System 1 · 底层高频冻结策略与平滑交接 (DP3-XYZRGB, ~2.5 GB)"]
        OBS["CleanObsWrapper<br/>白名单零特权观测 (RGB-D + 内外参 + 14D qpos)<br/>BudgetedEnvWrapper (统一 800 步预算)"] --> DP3["FrozenDP3Runner<br/>冻结 6D XYZRGB 1024点 DP3<br/>(纯 PyTorch FPS, full[2:8], EMA)"]
        OBS --> DET
        RULE --> IK["ik_safety_gate.py<br/>curobo 干跑 IK + 碰撞预检<br/>(不可达则 SAFE_ABORT)"]
        IK --> PRIM["universal_primitives.py<br/>5 个任务无关通用原语:<br/>release_and_retreat / yield_to_safe /<br/>align_to_pose / push_to_region / grasp_target"]
        PRIM --> INP["inpainting_handoff.py<br/>不断流观测队列 + k_prefix=4<br/>软掩码 DDIM 前缀续写平滑交回"]
        INP --> DP3
    end
```

---

### 3. 各层级核心模块与 `v1.2 / v1.3` 关键升级设计

| 层级 | 核心组件与源码 | 关键机制与演进亮点 |
| :--- | :--- | :--- |
| **System 3**<br>*(离线编译层)* | [demo_keyframe_extractor.py](../recovery_mvp/system3/demo_keyframe_extractor.py)<br>[compiler_neon.py](../recovery_mvp/system3/compiler_neon.py)<br>[agentchord_adapted.py](../recovery_mvp/system3/agentchord_adapted.py)<br>[patch_validator.py](../recovery_mvp/system3/patch_validator.py) | ① 按阶段主动臂提取合法 `basin_center_xyz` 与关节锚点；② 仅调用 `Gemini 4 Neon (Medium)` 3~5 次离线生成 **Schema `v1.2` 模态分流手册**（`proprio_only` / `veto_then_vlm` / `vlm_only`），在 10 个独立校准失败种子上做 1 轮规则修补后彻底冻结；③ 同步移植静态盲编基线 `agentchord_adapted.py` 保证公平对照。 |
| **System 2**<br>*(中层 VLM + 物理路由层)* | [anomaly_detector.py](../recovery_mvp/system2/anomaly_detector.py)<br>[playbook_router.py](../recovery_mvp/system2/playbook_router.py)<br>[qwen3b_client.py](../recovery_mvp/system2/qwen3b_client.py)<br>[grounding_3d.py](../recovery_mvp/env_wrapper/grounding_3d.py) | ① **5 类双源异常检测**：`empty_grasp`、`slip`、`stall`、持续低效振荡 `oscillation`（35 步窗路程 `>0.15 rad` 且效率 `<0.25` 连续 55 步）以及从训练演示真实标定 `tau_var = Q95 * 1.25` 的 `dp_high_variance`；<br>② **Schema `v1.2` 物理一票否决 + 惰性短路**：所有抓持/接触类谓词先走 `<1 ms` 硬件空爪编码器（`fl/fr_joint7/8`）与合法 3D 臂物距（`[0.10, 0.20] m`）单向否决，仅灰区才切腕部近景或 `fk_ee_crop` 唤醒 4-bit `Qwen2.5-VL-3B`；<br>③ **`v1.3` 双口径延迟透明拆账**：将核心路由决策耗时 `decision_latency_ms`（硬门禁 `< 100 ms`）与按需 2D 框定位耗时 `grounding_2d_latency_ms`（观测上限 `< 1200 ms`）分离统计，端到端总耗时同步留档。 |
| **System 1**<br>*(底层执行与交接层)* | [frozen_dp3_runner.py](../recovery_mvp/system1/frozen_dp3_runner.py)<br>[frozen_dp_runner.py](../recovery_mvp/system1/frozen_dp_runner.py)<br>[universal_primitives.py](../recovery_mvp/system1/universal_primitives.py)<br>[ik_safety_gate.py](../recovery_mvp/system1/ik_safety_gate.py)<br>[inpainting_handoff.py](../recovery_mvp/system1/inpainting_handoff.py) | ① 100% 冻结 `DP3-XYZRGB`（6D 点云仅由合法 `head_camera` 深度反投影 + 固定工作空间框裁剪 + 纯 PyTorch GPU 1024 点 FPS 生成，零 GT mask）；<br>② 全任务共享 5 个零硬编码通用原语 + `curobo` 干跑 IK 安全门控；<br>③ **不断流 + 前缀续写交接**：原语执行期间持续推送真实观测，收尾锁定末尾 `k_prefix=4` 步让冻结 DDIM 扩散模型顺着续写后续动作，消除硬切速度跳变。 |

---

### 4. 单变量四组对照矩阵与 7 道防作弊守卫

| Group ID | 中文名 | 唯一差异开关 | 验证目标 |
| :--- | :--- | :--- | :--- |
| **`G1_base_frozen`** | 原始冻结底座基准组 | `enable_recovery=False` | 核验原底座在测试必败集为 0% 且正常集零误伤基准 |
| **`G2_static_blind_hardcut`** | 静态盲编硬切组 *(AgentChord 移植)* | `agentchord_static.json`（纯俯视静态盲编）+ `hard_cut` | 强竞品基线：无策略接地校准、无物理分流、硬切交接 |
| **`G3_calib_typed_hardcut`** | 校准分流硬切组 | `playbook_genK.json`（关键帧对齐 + 10 种子校准 + 模态分流与物理否决）+ `hard_cut` | 独立验证 System 3 校准 + System 2 物理否决与低延迟路由净收益 |
| **`G4_calib_typed_inpainting`** | 校准分流平滑交接组 *(完整 `v1.3`)* | 同 `G3` 冻结手册 + **`inpainting` 前缀续写平滑交回** | 独立验证 System 1 平滑交接对抖动、存活率与救回率的净增量 |

**防作弊铁律（Guard 1A–5）**：白名单零 GT 状态隔离（1A）、DP3 零 GT 掩码点云（1B）、物理否决零 GT 坐标（1C）、全局共享 `800` 步预算零加时（2）、`calib/test/sanity` 物理隔离与 20 项不可变文件 SHA-256 锁定（3）、AST 静态防任务/颜色/尺寸硬编码扫描（4）、每回合 RNG 隔离与剔除零触发漂移局（5）。

---

### 5. 最新 `v1.3` Gate 1（100 局盲测）实测成绩单

> 测试配置：`stack_blocks_two` (`demo_clean`)，冻结 `DP3-XYZRGB` `150.ckpt`（74 未见种子原生 SR **`48.6%`**，20 种子 `55.0%`），`20 test + 5 clean_sanity` × 4 组 = 100 局，4 轮独立 `exp-auditor` 终审 **`PASS (Audit) / HARD_STOP`**。

| 核心维度 | `G1` 冻结底座 | `G2` 静态盲编硬切 | `G3` 校准分流硬切 | `G4` 完整 `v1.3` | 门禁结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **有效救回率 `Effective_SR`** | `0.0%` | `0.0%` | `0.0%` | **`5.0%` (`1/20`)** | ❌ **触发 `HARD_STOP`**（门槛 `G4-G2 >= +20%`） |
| **零误伤保持率 (`clean_sanity`)** | `100% (5/5)` | `100% (5/5)` | `100% (5/5)` | **`100% (5/5)`** | ✅ 达标（0 误触发） |
| **核心路由决策延迟 `RouteDecisionLatency`** | — | `232.38 ms` | `87.97 ms` | **`82.36 ms`** | ✅ 达标（较 G2 降 `-64.6%`，`< 100 ms`） |
| **按需 2D 定位延迟 `Grounding2DLatency`** | — | `852.5 ms` | `779.9 ms` | **`747.42 ms`** | ✅ 达标（`< 1200 ms` 观测项） |
| **交接抖动峰值 `PeakHandoffAcc`** | — | `498.76 rad/s²` | `299.12 rad/s²` | **`141.37 rad/s²`** | ✅ 达标（较 G3 降 **`-52.7%`**，远超 `-30%`） |
| **交接后 30 步存活率 `Survival@30`** | — | — | `100%` | **`100%`** | ✅ 达标 |
| **单进程峰值显存 `peak_vram_gb`** | `5.68 GB` | — | — | **`8.11 GB`** | ✅ 达标（`<= 15.0 GB`） |
| **非恢复漂移局 `non_recovery_drift`** | `0` | `0` | `0` | `7`（已剔除） | ⚠️ 暴露 `inpainting` 跨回合 RNG 污染 |

---

## 二、痛点全维度总结

经过 `v1.0 → v1.1 → v1.2 → v1.3` 四轮实机迭代与独立审计，该架构的所有痛点已全部用原始日志与视频实锤定位，按严重度分为四大类：

### 一、致命核心痛点（直接导致 `v1.3` Gate 1 触发 `HARD_STOP`）

1. **离线校准规则退化为“纯机械臂关节复位”，根本不修正被碰移的物体位姿（第一杀手）**
   - **实锤现象**：`v1.3` Gate 1 中，虽然 `G3/G4` 相比 `G2` 将 `NO_MATCHING_RULE`（`11 → 0`）和 `IK_UNREACHABLE_SAFE_ABORT`（`6 → 0`）全部清零、原语覆盖率达 `20/20 (100%)`，但 `Effective_SR` 仍只有 `G3 = 0%`、`G4 = 5.0% (1/20)`。
   - **精确根因**：`Gen 0 → Gen 1` 校准为了躲避 `push_to_region` / `grasp_target` 频繁触发的 `IK_UNREACHABLE_SAFE_ABORT`，把 6 条恢复规则全部收敛成了 **`release_and_retreat(L+R) + align_to_pose($stage_anchor_qpos)`**——只把空机械臂撤回锚点，**完全没有动桌面已经被碰偏 `2–5 cm` 的方块**；交回确定性冻结 `DP3-XYZRGB` 后，底座面对仍在原失败位置的方块连续 3 次重复 `empty_grasp`，最终全军覆没于 `max_retry_exceeded`（`G3 20/20`，`G4 12/13`）。
2. **通用恢复原语的 IK 可达性与抓取/推回物理精度不足（倒逼编译器退化的底层根源）**
   - `universal_primitives.py` 中，2D+Depth 反投影得到的是物体朝向相机的表面点而非细长/立方形积木质心，叠加锁死垂直顶抓 `topdown_quat`、固定 `grasp_yaw=0.0` 以及多路点强约束，导致 `grasp_target` / `push_to_region` 极易碰倒方块、夹偏或触发 `IK_UNREACHABLE_SAFE_ABORT`（`v1.0` 曾高达 `35%`）；而且刚性垂直顶抓末端姿态与 DP/DP3 的自然斜向抓握流形存在姿态错配。
3. **轻量冻结底座的视觉/点云容量天花板与窄吸引域（Basin）困境**
   - **2D-DP 域偏移归零**：`demo_clean` 100 条演示训出的 2D-DP `200.ckpt` 在花纹随机桌面 `demo_randomized` 上原生 SR 直接归零（`0/45`），恢复完交回全盲底座依旧无法续跑。
   - **`DP3-XYZRGB` 杂物点云过拟合**：`PointNetEncoderXYZRGB` 仅 `0.245M` 参数（无预训练骨干、无注意力），在 `demo_randomized` 中满桌杂物抢占 **84%** 点云（红/绿方块中位数仅 **96 / 66 点**），导致过拟合背景崩盘；即便切回 `demo_clean` 拿到 `48.6%` 健康 Basin，确定性冻结策略只要方块偏离演示流形 `2–5 cm`（甚至差 `9 mm`）就会反复空抓，对恢复原语把物体“精准送回窄吸引域”的要求极其苛刻。

---

### 二、中间层 VLM（System 2）专属痛点

4. **小尺寸边缘 VLM 在俯视遮挡下的“物理接触幻觉”（已通过 `v1.2` 机制根治，但属于架构固有短板）**
   - `v1.1` `seed=1008` 实锤：左爪编码器早已闭合到 `4.126 mm`（彻底空爪）、红块在 `23 cm` 外，但 `Qwen2.5-VL-3B` 看头顶俯视图仍连续 3 次断言“左爪牢牢抓着红块”；
   - 虽然 `v1.2` 通过 Schema 模态分流 + `< 1 ms` 物理一票否决（`empty_gripper` / `ee_obj_far`）彻底根除了空爪幻觉，但物理否决只能单向否决 `False`，对“宏观语义判别（卡边、倒塌、叠歪）”仍强依赖 3B 的视觉上限。
5. **VLM 2D 自回归定位延迟与 `< 100 ms` 实时路由目标的结构性张力**
   - 单次 Y/N 语义快判（`eval_yn_predicate`）仅 `~75 ms`，配合惰性短路后核心路由延迟已压至 `82.36 ms`（`< 100 ms` ✅）；
   - 但一旦命中需要物体坐标 `$obj_3d_xyz` 的推回/重抓原语，调用 `Qwen2.5-VL-3B` `locate_target_2d()` 自回归生成 2D 框（`max_new_tokens=32`，若设 `8` 会截断）仍耗时 **`747–975 ms`**，导致端到端延迟接近 1 秒，且任何截断或 OOB 都会直接触发 `PARSE_FAIL`。
6. **异常检测在“高频误报打断”与“静默徘徊漏报”之间的极窄边界**
   - **早期误报打坏成功局（`v1.0`）**：`slip` 把夹爪正常合拢当滑脱、`empty_grasp` 误报空闲待命臂、`stall` 15 步窗口打断慢速交接微调，叠加旧版 `playbook_router.py` `current_stage_idx` 永远卡在 Stage 0，导致空中误触发后直接松爪扔掉方块（纯白桌成功保持率曾跌到 `0/2`）。
   - **消误报后的静默漏报（`v1.1`）**：修完误报拿到 `100%` 零误伤后，9 个失败局里有 **8/9** 全程 800 步 `trig=0` 逃过检测——因 `tau_var=0.12` 占位值比真实 `sigma_dp`（`0.015–0.04`）高出 `3–6×`，且失败机械臂常在物体上方小幅徘徊骗过静止检测（`v1.2` 通过 `oscillation` 持续低效振荡检测 + 演示真实标定 `tau_var` 补齐）。

---

### 三、底层交接与随机性隔离痛点（System 1 & 评测可信度）

7. **前缀续写交接（`inpainting_handoff.py`）的跨回合 RNG 污染（未彻底根治的工程隐患）**
   - `v1.1` 曾发现 `FrozenDPRunner.sample_action_chunks()` 消耗全局 CUDA RNG 导致零触发局轨迹漂移（已通过局部 `torch.Generator` 修复）；
   - 但 `v1.3` Gate 1 中，`G4` 在执行 `inpainting_handoff.py` DDIM 续写后，自第 3 局起再次出现 **7 局 `non_recovery_drift_success=true`**（`num_triggers=0, primitive_steps=0` 却莫名跑通，其余三组均为 `0`）。虽然 Guard 5 已 100% 将其剔除出 `Effective_SR`，但仍需给 `inpainting_handoff.py` 彻底隔离局部 `torch.Generator` 或采用单局子进程隔离。
8. **历史交接硬切与时间轴错位坑（已显著改善）**
   - `v2.0` 实证 `Flush + Re-seed` 硬切直接造成 `10/13` 成功局转失败；早期前缀续写还存在把历史 4 步塞入未来 16 步预测窗造成前跳 3–4 步的问题。经 `v1.1–v1.3` 修复后，`G4` 已稳定实现 `PeakHandoffAcc` 下降 **`-52.7%`** 与 `Survival@30 = 100%`，但受限于上游恢复原语未修正物体位置，平滑交接的红利尚无法转化为最终 `Effective_SR`。

---

### 四、仿真平台、硬件与工程基建痛点

9. **RoboTwin 2.0 / Aloha-AgileX 物理仿真与接口坑**
   - **`endpose` 假夹爪开度**：合爪指令下发后 `endpose.left/right_gripper` 瞬间归 `0.0`，空抓也会误判抓住，必须读物理编码器 `fl/fr_joint7/8`；
   - **肩基座坐标与工作空间边界**：`entity_origion_pose.p` 返回底盘原点而非肩基座，初始归位态 `y ≈ -0.314` 易触发误越界；
   - **`curobo` 与环境不稳定**：`plan_arm_path_dry_run` 传入 `float64` 会报错；`demo_randomized` 偶发物理 `UnStableError`；
   - **3D 定位“可见表面 vs 物体质心”系统误差** + 杂物误选：需按可见碰撞盒表面中心评测（零深度偷看，实测压至 `0.79 mm`）；
   - **`run_calibration.py` DP3 读参漏项**：`elif has_vis:` 分支未读 `intrinsic_matrix` / `extrinsics_matrix`，DP3 模式下标定 `tau_var` 需额外补齐。
10. **服务器 04 环境、依赖与外网限制**
    - **外网断连**：服务器 04 无法直连 `googleapis.com`（代理上游亦会中途 `SSL_ERROR_SYSCALL`），System 3 云端编译必须切回本地 Windows 端执行后再同步 JSON；本地加载 `Qwen2.5-VL-3B` 必须强开 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。
    - **严苛依赖锁与缺 `pytorch3d`**：`robotwin_mvp` 锁死 `torch 2.5.1+cu124`、`bitsandbytes==0.45.5`（升级会暗升 `torch` 毁掉自编译 `curobo`），且无 `pytorch3d`（禁止调用 RoboTwin `camera.py` 内会直接 `exit()` 的 `fps()`，必须用纯 PyTorch GPU FPS）。
    - **无 `sudo` 与共享资源约束**：无头 Vulkan 需数据盘用户级 `nvidia_icd_egl.json`；严禁写爆 `/home/yangxi` 或碰 `/mnt/nvme0n1`；云端 System 3 Prompt 若不显式给足严格 JSON Schema 模板，极易被 `patch_validator` 拦截。

---

## 三、一句话破局总结（为什么从这里演进 / 若继续救这条线该动哪里）

- **已证明站得住的资产**：中层 System 2 的 **Schema `v1.2` 模态分流 + `<1 ms` 物理一票否决**（`82.36 ms` 路由、0 空爪幻觉、`100%` 零误伤）以及底层 System 1 的 **不断流 + `k_prefix=4` 前缀续写交接**（抖动 `-52.7%`、`Survival@30 = 100%`）均已在 100 局盲测中全部验证达标。
- **真正卡死整条线的唯一总闸门**：**恢复原语没有真正把出错的物体送回确定性冻结底座的窄吸引域内**（离线编译器因忌惮 IK 失败把规则全退化成空臂复位）。若要救活 `bi_tobotwin`，核心突破口只有两条：① 彻底重构 `push_to_region` / `grasp_target` 的局部点云姿态规划与 IK 可达性，并在校准器中约束“物体未回吸引域不得仅靠空臂复位过关”；② 在此基础上，再考虑对接更宽吸引域的强预训练 VLA 底座（或转向摆脱冻结 DP/DP3 依赖的新范式）。
