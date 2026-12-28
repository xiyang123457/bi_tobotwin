# AI 编程代理专用：`bi_tobotwin` 恢复编译框架 MVP 工程实施规范书（v1.3）

> [!CAUTION]
> **面向执行 AI 的最高指令（READ FIRST — NON-NEGOTIABLE）**：
> 1. **强制接管阅读顺序**：动手修改任何代码或执行远端命令前，必须依次通读 `AGENTS.md` → `EXP_LEDGER.md` → `EXP_PLAN.md` → `PITFALLS.md`（重点 #14、#24–#29）与本规范书。
> 2. **零返工继承红线**：`v1.2` Gate 0A（`d04e678`，3 项通用修复 + Schema `v1.2` 模态分流与物理一票否决 + 28/28 单测 + 实机零误伤与空爪 `<1 ms` 拦截）与 `FrozenDP3Runner`（`c616b5f`，零特权 RGB-D 点云与离线 Chamfer=`0.000000 m`、normalizer/RGB `[0,1]`/动作切片 `full[2:8]`/EMA 全部排雷无 Bug）**均已验证封板 PASS**。本轮 `v1.3` **严禁重写或回退上述已通过组件**！
> 3. **核心战略拍板（选项 A 立即止血，直奔 Gate 1 验真）**：
>    - **Stage 0 主战场锁定 `DP3-XYZRGB` + `stack_blocks_two`（`demo_clean`，100 条纯无杂物演示：复用已采 11 条 + 补采 89 条）**，彻底剥离 `demo_randomized` 中 84% 杂物点云对 0.245M PointNet 的容量挤压，以 ~1 小时极低成本跨过 `35%–75%` 底座健康度门槛，**当天进入 Gate 1 四组严格盲测**，第一时间检验核心恢复 Idea 是否成立。
>    - **明确禁止选项 B**：严禁在 `demo_randomized` 上扩采 300 条演示或魔改 DP3 编码器/网络架构（偏离论文核心贡献且架构容量受限）。
>    - **选项 C（公开预训练 VLA 底座，如 `RDT-1B` / 官方 `cotrain_ckpt` 攻 `demo_randomized`）严格延后至 Stage 0 Gate 1 绿灯 PASS 后再解锁**；在核心恢复机制尚未于健康底座上验真前，严禁分心下载 VLA 权重或编写 VLA 适配代码。
> 4. **授权变更范围（最小增量）**：本轮仅授权按本规范做最小增量修改——更新 `constants.yaml`、`tasks_mvp.yaml`、`playbook_router.py`（仅补充延迟双口径拆分字段）、`run_eval.py`、`summarize_metrics.py`、`test_v1_2_core_fixes.py`（或新增 `test_v1_3_latency_split.py`）以及 `EXP_PLAN.md` / `EXP_LEDGER.md`；通过 `audit_anti_cheat.py` 与全量 `pytest` 后**立刻锁定 `.exp_audit/baseline_sha256_v1_3.txt`**，此后进入不可变锁死态。
> 5. **红线遇阻即停**：严禁偷读仿真特权真值、严禁 `try/except: pass` 静默吞错、严禁在测试集上调参或改规则；命中任何 `HARD STOP` 或未预料阻塞，立刻停止并附实测证据汇报人类。

---

## 0. 全局锁死常量表（Global Constants — `v1.3`）

| 约束项 | 锁死值（`LOCKED`） | 红线说明 |
| :--- | :--- | :--- |
| **MVP / Schema 版本** | `mvp_version: "v1.3"`，`schema_version: "1.2"` | Playbook Schema 继续沿用已验通的 `1.2`（无需破坏性升级），仅将实验与规范版本号升至 `v1.3` |
| **目标会议与平台** | IROS 2027（截稿 **2027-03-01**，剩余约 8 周）；RoboTwin 2.0 / SAPIEN（Aloha-AgileX 14D） | 仅使用 `CleanObsWrapper` 白名单非特权观测 |
| **服务器 04 算力与路径** | `yangxi@219.230.77.42`，仅允许 **GPU 0 / GPU 1**；单进程在线峰值显存 **`<= 15.0 GB`** | 启动前必跑 `nvidia-smi` / `pick_safe_gpu` 并显式设 `CUDA_VISIBLE_DEVICES`；数据/权重/缓存一律在 `/mnt/sda/students/yangxi`，严禁写 `/home/yangxi` 大文件或 `/mnt/nvme0n1`，严禁 `sudo` |
| **System 3（云端离线）** | `gemini-4-neon`，`thinking_level: "MEDIUM"`，`allow_model_fallback: false` | **仅在可连外网的本地 Windows 端调用**，同步冻结 JSON 至服务器 04；严禁打印/提交 `.env` 密钥 |
| **System 2（本地边缘）** | **`Qwen/Qwen2.5-VL-3B-Instruct`（4-bit `bnb_nf4`）**，离线加载（`HF_HUB_OFFLINE=1`） | 沿用服务器已缓存模型，严禁升级 `transformers`；本轮不做 4B/7B/8B 对比；**延迟强制双口径拆账**（见第 3.1 / 4.3 节） |
| **System 1（Stage 0 主底座）** | **冻结 `DP3-XYZRGB`（6D 点云：XYZ + RGB `[0,1]`，1024 点纯 PyTorch FPS）** on **`stack_blocks_two`** | 仅用 **100 条 `demo_clean` 演示**（复用已采 11 条 + 补采 89 条）训练并 100% 冻结权重；动作切片锁定 `full[2:8]` + EMA；Stage 0 前必验纯 `DP3-XYZRGB` 在全新未见 `demo_clean` 20 种子上达到 **`35% <= SR_G1 <= 75%`** |
| **Stage 0 测试域与切分** | `stack_blocks_two`（`demo_clean` 全新未见种子，必要时按第 5 节规则叠加轻度受控初始扰动）：**10 必败校准种子** + **20 必败独立测试种子** + **5 正常成功零误伤核验种子** | 物理隔离 JSON + SHA-256 锁定；校准与规则修补严禁触碰 `test` 种子 |
| **Stage 1 与强 VLA 底座（选项 C）** | Stage 1（3 任务正式对照 + 10 不可达死角安全测试）与强预训练冻结 VLA 底座（`RDT-1B` / 官方 `cotrain_ckpt` 攻 `demo_randomized`）**仅在 Gate 1 绿灯 PASS 后解锁** | Stage 0 未绿灯前严禁投入时间摸底或适配 VLA |
| **依赖版本防踩坑** | 严禁升级 `torch 2.5.1+cu124`、`bitsandbytes==0.45.5`、`numpy==1.26.4`、`transformers>=4.49,<5.0`、`open3d==0.18.0` | 防止暗升破坏 `curobo`；缺失 `pytorch3d` 继续使用 `frozen_dp3_runner.py` 内置纯 PyTorch GPU FPS（见 `PITFALLS.md` #14, #29） |

---

## 1. 上一轮根因定案与 `v1.3` 变更范围

### 1.1 已核实归档的 `v1.2` Gate 0B 根因事实（禁止重复排雷）
- **零工程 Bug 已核实**：`normalizer['point_cloud']`、RGB `[0, 1]` 通道顺序、动作切片 `full[2:8]`、EMA 权重差异（`6.45e-4`）、在线 vs 离线点云一致性（Chamfer = `0.000000 m`）全部核验无误。
- **真正瓶颈定案**：`DP3` 的 `PointNetEncoderXYZRGB` 仅 `0.245M` 参数（无预训练骨干、无注意力），面对跨度 `56×13 cm` 的方块初始区域与 `demo_randomized` 满桌杂物（杂物抢占 **84%** 点数，红/绿方块中位数仅 **96 / 66 点**），100 条演示数据密度严重不足，`train_loss` 骤降至 `2e-6` 后过拟合记忆训练背景；失败局中 `b1` 被碰移 `2–5 cm`（仅差 `9 mm`，`L1=0.131 m` vs `0.140 m`）即触发 `empty_grasp`。
- **战略结论**：`b1` 碰移 `2–5 cm` → 触发 `empty_grasp` 恰好是本恢复框架的核心目标故障；只要先切回 `demo_clean` 消除 84% 杂物点云污染、让底座原生成功率回到 ~50%–65% 健康 Basin，即可立刻验证核心恢复闭环。

### 1.2 `v1.3` 强制仓库目录与最小变更范围

严禁修改只读归档目录 `archive_v2/`、`logs/`、历史冻结手册 `playbooks/handover_block/v1_1/` 以及历史基准哈希 `baseline_sha256_v1_{1,2}.txt`：

```text
d:\experiments\bi_tobotwin\
├── AGENTS.md / PITFALLS.md
├── EXP_PLAN.md                           # [同步更新] 对齐 v1.3 Stage 0 demo_clean 队列与双口径延迟门禁
├── EXP_LEDGER.md                         # [同步更新] 补录 Gate 0B 根因定案与 v1.3 进度快照
├── .exp_audit/
│   ├── baseline_sha256_v1_2.txt          # [只读归档] v1.2 锁定快照
│   └── baseline_sha256_v1_3.txt          # [本轮新建并锁定] v1.3 全部不可变文件哈希
├── docs/
│   ├── mvp_spec_for_ai_v1_2.md           # [只读归档] v1.2 规范书
│   └── mvp_spec_for_ai_v1_3.md           # [本文件] AI 工程规范书 v1.3
└── recovery_mvp/
    ├── configs/
    │   ├── constants.yaml                # [增量更新 v1.3] mvp_version="v1.3", dp3.use_rgb=true, 延迟双口径阈值
    │   ├── tasks_mvp.yaml                # [增量更新 v1.3] stack_blocks_two Stage 0 切为 demo_clean（100 demos）
    │   └── seeds/
    │       ├── stack_blocks_two_stage0_calib.json        # 10 必败校准种子（demo_clean, 锁 SHA-256）
    │       ├── stack_blocks_two_stage0_test.json         # 20 必败测试种子（demo_clean, 锁 SHA-256）
    │       └── stack_blocks_two_stage0_clean_sanity.json # 5 正常成功零误伤核验种子（demo_clean, 锁 SHA-256）
    ├── system1/
    │   └── frozen_dp3_runner.py          # [只读锁定] 已核实零工程 Bug（若需校验 use_rgb=True 契约仅加断言）
    ├── system2/
    │   └── playbook_router.py            # [最小增量] RouteOutcome 拆分 decision_latency_ms 与 grounding_2d_latency_ms
    ├── playbooks/
    │   └── stack_blocks_two/v1_3/        # 冻结 agentchord_static.json、playbook_genK.json 与 calibrated_detector_params.json（附 .sha256）
    ├── scripts/
    │   ├── run_eval.py                   # [最小增量] JSONL 记录双口径延迟与 grounding_2d_calls_total
    │   └── summarize_metrics.py          # [最小增量] Gate 1 按双口径延迟独立判定与透明汇报
    └── tests/
        └── test_v1_3_latency_split.py    # [新增单测] 校验双口径延迟拆账、use_rgb=true 配置契约与汇总门禁
```

---

## 2. 防作弊与防泄露代码守卫（Hard Guards — 全部继承并持续强制）

1. **Guard 1A · 零特权状态隔离**：`system1/`、`system2/`、`system3/` 仅允许接收经 `assert_clean_obs()` 校验的白名单字典；严禁调用 `get_privileged_eval_hooks()`、SAPIEN `actor.get_pose()`、物体碰撞盒真值或接触真值。
2. **Guard 1B · `DP3-XYZRGB` 零特权点云铁律**：
   - 100% 仅由合法 `head_camera` 的 RGB (`[0,1]`) + Depth + 标定内外参反投影 + 固定工作空间框 `[[-0.6, -0.35, 0.7401], [0.6, 0.35, 2.0]]` + 1024 点纯 PyTorch GPU FPS 生成；
   - **MUST NOT** 读取仿真器物体实例分割真值掩码（GT mask）、物体真值包围盒或未经 Guard 1B 核验的离线特权点云。
3. **Guard 1C · 物理一票否决零特权铁律**：
   - 仅允许使用真实物理指尖开度编码器（`fl_joint7/8`, `fr_joint7/8`）、关节编码器 + URDF FK 末端坐标、以及合法 `grounding_3d.py` 估计的 `p_obj_est`；
   - 严禁单向肯定跳过视觉（仅允许将物理不可能的接触谓词 `<1 ms` 否决为 `False`，除非谓词显式为 `proprio_only`）。
4. **Guard 2 · 全局统一步数预算**：`total_steps == dp_steps + primitive_steps <= 800`（`stack_blocks_two` 官方 `_eval_step_limit.yml` L46 已核实为 `800`），恢复原语零加时。
5. **Guard 3 · 数据/种子物理隔离与只读哈希锁**：
   - 断言 `set(calib) & set(test) == set()` 且 `set(sanity) & set(test) == set()`；
   - `tau_var` 标定仅允许读取冻结 `DP3-XYZRGB` 的合法 `demo_clean` 训练集演示，严禁读取 `stage0_test`；
   - 评测期强制校验 `frozen: true` 及 `.sha256`。
6. **Guard 4 · AST 静态防硬编码扫描**：`audit_anti_cheat.py` 必须保持 **`0 err / 0 warn`**；`universal_primitives.py`、`playbook_router.py`、`anomaly_detector.py`、`frozen_dp3_runner.py` 严禁出现任务名、颜色硬编码或物体尺寸硬编码。
7. **Guard 5 · 随机性隔离与非恢复漂移剔除**：
   - 每回合启动前同步重置 `random.seed(seed)` / `np.random.seed(seed)` / `torch.manual_seed(seed)` / `torch.cuda.manual_seed_all(seed)`；
   - `sample_action_chunks()` 保持独立局部 `torch.Generator`；
   - 凡 `num_triggers == 0` 且 `primitive_steps == 0` 的测试集成功局必须标记为 `non_recovery_drift_success=true` 且**严禁计入 `Effective_SR` 分子**。

---

## 3. `v1.3` 增量接口与配置契约（Locked Delta Contracts）

> 既有的 Schema `v1.2`（模态分流、`physical_veto`、`fk_ee_crop`、惰性短路）、持续低效振荡检测（`oscillation`）、主动臂关键帧提取及 `FrozenDP3Runner` 接口契约**100% 沿用 `v1.2` 规范，保持零破坏变更**。本节仅锁死 `v1.3` 新增的 2 项精准契约。

### 3.1 System 2 延迟双口径透明拆账契约（解决 `PITFALLS.md` #28）

Gate 0A 实测表明：`physical_veto` 耗时 `< 1 ms`，`Qwen2.5-VL-3B` 单次 Y/N 判别耗时 `~75 ms`，而按需触发 `$obj_3d_xyz` 的 2D 框自回归定位（`locate_target_2d`, `max_new_tokens=32`）耗时 `~958 ms`。为避免把低频按需定位耗时与高频核心路由决策耗时混为一谈（同时保持 100% 透明不隐瞒任何耗时），`v1.3` 强制拆分记录如下字段：

1. **`RouteOutcome`（`recovery_mvp/system2/playbook_router.py`）新增字段**（保留原 `latency_ms` 为总墙钟耗时）：
   ```python
   @dataclass
   class RouteOutcome:
       ...
       latency_ms: float = 0.0                  # 端到端单次 route() 总墙钟耗时（保持向下兼容）
       decision_latency_ms: float = 0.0         # 核心路由决策耗时 = latency_ms - grounding_2d_latency_ms（含物理否决 + Y/N 视觉谓词 + 规则匹配）
       grounding_2d_latency_ms: float = 0.0     # 本次 route() 内所有 locate_target_2d() + unproject 累计耗时（未触发定位时为 0.0）
       grounding_2d_calls: int = 0              # 本次 route() 实际调用 locate_target_2d() 的次数（0 或 1，本帧缓存复用）
   ```
   - **恒等式断言（单元测试强制校验）**：`decision_latency_ms >= 0.0`、`grounding_2d_latency_ms >= 0.0` 且 `abs((decision_latency_ms + grounding_2d_latency_ms) - latency_ms) <= 1.0`（毫秒级计时误差容忍）。
2. **`constants.yaml` 新增 `system2` 阈值锁定**：
   ```yaml
   system1:
     dp3:
       num_points: 1024
       pcd_crop: true
       pcd_crop_bbox: [[-0.6, -0.35, 0.7401], [0.6, 0.35, 2.0]]
       use_rgb: true                              # [v1.3 LOCKED] 显式锁定 XYZRGB (6D, RGB in [0,1])
       rgb_range: [0.0, 1.0]
       action_slice: [2, 8]                       # [v1.3 LOCKED] 核实无误的 6-step 执行切片
       point_cloud_source: "head_depth_unprojection_only"
   system2:
     latency_target_ms: 100.0                     # RouteDecisionLatency 硬门禁 (< 100 ms)
     grounding_2d_latency_obs_max_ms: 1200.0      # Grounding2DLatency Stage 0 观测上限 (< 1200 ms)
   ```

### 3.2 `tasks_mvp.yaml` Stage 0 配置切换契约（选项 A 锁定）

`stack_blocks_two` 在 `tasks_mvp.yaml` 中锁定如下配置（`handover_block` 保持原样供回归与 Stage 1 使用）：
- `demo_collection.env_mode: "demo_clean"`，`num_demos: 100`（复用服务器 04 已采的 11 条合法 `demo_clean` + 补采 89 条）
- `gate0_clean_eval.env_mode: "demo_clean"`，`num_seeds: 20`，`min_success_rate: 0.35`，`max_success_rate: 0.75`
- `stage0_splits.env_mode: "demo_clean"`，`calib_count: 10`，`test_count: 20`，`clean_sanity_count: 5`
- **边界应对条款（若 `SR_G1 > 0.75`）**：若 100 条 `demo_clean` 训出的 `DP3-XYZRGB` 原生成功率超过 `75%`（导致自然失败池偏小、凑齐 30 个必败种子需扫描更多种子），允许扩大种子扫描范围（如 `1000..1199`）收集 30 个自然必败种子，**无需重训底座**；仅当原生成功率 `> 90%` 几乎无失败可救时，停机汇报人类决定是否启用轻度受控初始扰动。

---

## 4. 对照矩阵、统一 CLI、日志 Schema 与锁定指标公式

### 4.1 阶段 0 实验组映射表（严格单变量控制）

| Group ID | 人看版中文名 | 唯一差异开关 | 严格共享锁定资产 |
| :--- | :--- | :--- | :--- |
| `G1_base_frozen` | 1. 原始冻结底座基准组 | `enable_recovery=False` | 锁定 `DP3-XYZRGB`（`demo_clean` 100 demos）权重 SHA-256、800 步预算 |
| `G2_static_blind_hardcut` | 2. 静态盲编硬切组 *(AgentChord 移植)* | `playbook=v1_3/agentchord_static.json`（静态盲编、纯俯视谓词）, `handoff=hard_cut` | 同 `DP3-XYZRGB`、同 `tau_var`、同 5 原语、同 IK 门控、同 3B、同 `Gemini 4 Neon Medium` |
| `G3_calib_typed_hardcut` | 3. 校准分流硬切组 | `playbook=v1_3/playbook_genK.json`（关键帧对齐 + 10 校准种子校准 + Schema `v1.2` 模态分流与物理否决）, `handoff=hard_cut` | 同 `DP3-XYZRGB`、同 `tau_var`、同 5 原语、同 IK 门控、同 3B |
| `G4_calib_typed_inpainting` | 4. 校准分流平滑交接组 *(完整 `v1.3`)* | **唯一改动**：`handoff=inpainting`（不断流观测队列 + `k_prefix=4` 软掩码 DDIM 续写） | 与 `G3` 100% 共享同一份冻结 `v1_3/playbook_genK.json` 与全部组件 |

### 4.2 统一评测 CLI 与 JSONL 日志 Schema

```bash
# 服务器 04 远端评测（先 pick_safe_gpu 选 GPU 0/1 空闲卡）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=<0|1> \
python recovery_mvp/scripts/run_eval.py \
  --task stack_blocks_two \
  --policy_type dp3 \
  --ckpt /mnt/sda/students/yangxi/ckpts/<dp3_xyzrgb_clean100_locked.ckpt> \
  --group <G1_base_frozen|G2_static_blind_hardcut|G3_calib_typed_hardcut|G4_calib_typed_inpainting> \
  --split <stage0_test|stage0_clean_sanity> \
  --playbook <frozen_json_or_none> \
  --detector_params recovery_mvp/playbooks/stack_blocks_two/v1_3/calibrated_detector_params.json \
  --out_dir /mnt/sda/students/yangxi/outputs/v1_3_stage0_stack_blocks_two_clean
```

**每回合强制写入 JSONL 字段**（在 `v1.2` 基础上新增 5 个双口径延迟透明字段，严禁缺项）：
- 原有必录字段：`task`, `policy_type`, `group`, `split`, `seed`, `ckpt_sha256`, `playbook_sha256`, `seeds_sha256`, `success`, `effective_recovery_success`, `non_recovery_drift_success`, `total_steps`, `dp_steps`, `primitive_steps`, `max_steps`, `num_triggers`, `trigger_types`, `vlm_calls_total`, `physical_veto_hits`, `mean_route_latency_ms`, `p95_route_latency_ms`, `peak_handoff_acc_rad_s2`, `survival_at_30`, `safe_abort`, `abort_reason`, `peak_vram_gb`, `runtime_error`。
- **`v1.3` 新增必录字段**：
  - `mean_decision_latency_ms`、`p95_decision_latency_ms`（所有触发次数的核心路由决策耗时统计）；
  - `mean_grounding_2d_latency_ms`、`p95_grounding_2d_latency_ms`（仅统计实际触发 2D 定位的调用耗时；0 次定位时记 `0.0`）；
  - `grounding_2d_calls_total`（本回合总 2D 框定位调用次数）。

### 4.3 锁定指标公式
1. **有效救回成功率（`Effective_SR`）**：$\frac{1}{N_{\text{test}}}\sum_{i=1}^{N_{\text{test}}} \mathbb{I}[\text{success}_i \land \text{num\_triggers}_i > 0 \land \text{primitive\_steps}_i > 0]$。
2. **交接最大角加速度峰值（`PeakHandoffAcc`）**：交回控制权后前 5 步窗口内 $\max_{t \in [t_h, t_h+4]} \max_{j \in \text{arm}} \frac{|q_{t+1,j} - 2q_{t,j} + q_{t-1,j}|}{\Delta t^2}$（$\Delta t = 0.04\,\text{s}$）。
3. **交接后 30 步存活率（`Survival@30`）**：交接后连续 30 步内未再次触发异常、未发生二次碰撞、未安全中止的比例。
4. **双口径本地延迟**：
   - `RouteDecisionLatency`（`mean_decision_latency_ms` / `p95_decision_latency_ms`）：硬门禁 **`< 100.0 ms`**；
   - `Grounding2DLatency`（`mean_grounding_2d_latency_ms` / `p95_grounding_2d_latency_ms`）：Stage 0 观测项 **`< 1200.0 ms`**；
   - 端到端总延迟 `mean_route_latency_ms` / `p95_route_latency_ms` 同步打印留档。
5. **零误伤保持率（`ZeroHarmRetention`）**：在 `stage0_clean_sanity` 5 个原成功种子上保持 `success == True` 且 `num_triggers == 0` 的比例（硬底线 **`100%`**）。

---

## 5. 串行自动化门禁流水线（`Gate 0A → Gate 0B → Gate 1 → Gate 2`）

### Gate 0A（增量补丁与哈希重锁，预计 10 分钟；严禁返工已过组件）
1. 仅合入 `v1.3` 最小增量（`constants.yaml`、`tasks_mvp.yaml`、双口径延迟字段与 `test_v1_3_latency_split.py`），同步 `EXP_PLAN.md` 与 `EXP_LEDGER.md`。
2. **PASS 门槛**：
   - 本地与远端 `audit_anti_cheat.py` → **`0 err / 0 warn`**；
   - 本地与远端 `pytest -q recovery_mvp/tests/` → **100% 全绿**；
   - 生成并锁定 `.exp_audit/baseline_sha256_v1_3.txt`（双端逐字节一致）。

### Gate 0B（1 小时止血：`demo_clean` 100 条 + 精训冻结 `DP3-XYZRGB` 与体检）
1. **数据补采（~15–20 分钟）**：在服务器 04（`/mnt/sda/students/yangxi`）保留已采 11 条合法 `demo_clean`（`VERIFY_IN_GATE_0B`：核实已有 11 条 HDF5/zarr 路径与字段完整度），补采 89 条无杂物 `demo_clean` 凑齐 **100 条**，按既有零特权 RGB-D 点云链路生成 1024 点 XYZRGB 训练 zarr。
2. **底座精训与冻结（~30–45 分钟）**：单卡（GPU 0 或 1 空闲卡，`tmux` 后台）按既定 `DP3-XYZRGB` 配置训练至收敛（关注合理 epoch 防过度过拟合，保留中间 ckpt 供择优，如 `1000 / 2000 / 3000` epoch 择优锁定 1 份），计算并锁定 `ckpt_sha256`。
3. **底座健康度与离线体检（PASS 门槛）**：
   - **健康 Basin 门槛**：纯冻结 `DP3-XYZRGB`（`G1`）在 **20 个全新未见 `demo_clean` 种子**（如 `1000..1019`）上原生成功率满足 **`0.35 <= SR_G1 <= 0.75`**；
     - 若 `0.75 < SR_G1 <= 0.90`：放行进入 Gate 1（仅扩大种池扫描范围凑足 30 个自然必败种子）；
     - 若 `SR_G1 < 0.35` 或 `SR_G1 > 0.90`：立刻停机附实测日志汇报人类拍板。
   - **3D 定位离线精度**：`diag_3d_grounding.py --task stack_blocks_two`（`demo_clean`，20 张）平均误差 **`< 0.025 m`**（零深度偷看）。
   - **单进程显存与路由预检**：`DP3-XYZRGB` + `Qwen2.5-VL-3B (bnb_nf4)` + SAPIEN 单进程峰值显存 **`<= 15.0 GB`**；物理否决短路 **`< 1 ms`**，Y/N 语义谓词 **`< 100 ms`**。

### Gate 1（核心 Idea 终极验真：Stage 0 四组严格盲测）
1. **锁死数据切分**：在 `demo_clean` 未见种子池中筛出 **30 个冻结 `DP3-XYZRGB` 必败种子** + **5 个正常成功种子**，物理切分锁死为：
   - `stack_blocks_two_stage0_calib.json`（10 必败校准种子）
   - `stack_blocks_two_stage0_test.json`（20 必败测试种子）
   - `stack_blocks_two_stage0_clean_sanity.json`（5 正常成功零误伤核验种子）
   - 全部写入 SHA-256。
2. **真实标定 `tau_var`**：仅在 100 条 `demo_clean` 训练集演示中抽样 20 条运行 `calibrate-tau-var`（`Q95 * 1.25`），写入并锁死 `playbooks/stack_blocks_two/v1_3/calibrated_detector_params.json`（G2/G3/G4 公平共享）。
3. **本地 Windows 云端编译与 1 轮校准**：调用 `Gemini 4 Neon (Medium)` 编译并冻结 `v1_3/agentchord_static.json`（G2），以及基于合法训练关键帧 + 10 校准种子校准 1 轮冻结的 `v1_3/playbook_genK.json`（G3/G4，**严禁触碰 20 test 种子**），同步至服务器 04 并核验 SHA-256。
4. **一次性四组盲测与自动判定**（`G1 / G2 / G3 / G4` on 20 `stage0_test` + 5 `stage0_clean_sanity`，录制并列对比视频）：
   - **🟢 `PASS`（核心 Idea 验证成立 → 解锁 Stage 1 与选项 C 评估）**：
     - `Effective_SR(G4) - Effective_SR(G2) >= 0.20`（20 必败测试种子至少多救回 `>= 4` 个）
     - `PeakHandoffAcc(G4) <= 0.70 * PeakHandoffAcc(G3)`（抖动峰值下降 `>= 30%`）且 `Survival@30(G4) > Survival@30(G3)`
     - `RouteDecisionLatency(G4) < 100.0 ms` 且 `Grounding2DLatency(G4) < 1200.0 ms`
     - `ZeroHarmRetention(G4, clean_sanity) == 1.00`（`5/5`）
     - `peak_vram_gb <= 15.0` 且 `fairness_warnings == []`
   - **🟡 `FIX`（仅修局部执行精度，不扩摊、不换底座）**：
     - 物理否决与原语方向全部正确，但 `push_to_region` / `grasp_target` 推偏抓偏导致救回差临门一脚 → 复查 3D 定位误差是否 `> 2.5 cm` 或原语通用抓取高度/避碰裕量（必须保持零任务硬编码）；
     - 或 `RouteDecisionLatency >= 100 ms` → 检查帧缓存复用与惰性短路顺序；
     - 修完后升级手册版本号并重跑（严禁根据 test 集直接打补丁）。
   - **🔴 `HARD STOP`（立刻停工汇报人类 — 严禁在核心机制未验真前启动选项 C！）**：
     - 在底座已具备 `35%–75%` 健康 Basin 的前提下，仍出现 `Effective_SR(G3) - Effective_SR(G2) <= 0.05`（多救回 `<= 1/20`），**OR** `Effective_SR(G4) < 0.15`（救活 `< 3/20`），**OR** `G4` 与 `G3` 在抖动与 `Survival@30` 上均无明显优势。
     - **强制动作**：冻结仓库，立即拉取四列对比视频回传人类，逐帧定位是“触发器漏报/误判”、“5 通用原语拉不回吸引域”还是“前缀续写交接失效”，在算法层彻底修通前绝不扩任务、绝不换 VLA。

### Gate 2（Stage 1 正式扩展与跨底座升级 — 仅在 Gate 1 `PASS` 后由人类拍板解锁）
一旦 Gate 1 绿灯验证核心 Idea 成立，由人类在以下两条明确路线中拍板推进（面向 IROS 2027 截稿倒排）：
- **升级路线 C1（推荐，论文上限最高）**：引入公开预训练冻结 VLA 底座（如 `RDT-1B` 或 RoboTwin 2.0 官方 `cotrain_ckpt`，先过 15 GB 显存与 `demo_randomized` 健康度体检）攻克满桌杂物 `demo_randomized`，与 Stage 0 冻结 `DP3` 共同构成 **“3D 轻量扩散 + 强预训练 VLA 跨架构通用恢复”** 论文主表。
- **升级路线 C2（最稳妥保底）**：沿用冻结 `DP3-XYZRGB` 扩展至 3 类互补双臂任务（① `stack_blocks_two` 堆叠、② `handover_block` 双臂交接、③ 容器放置/双臂协作），每任务 `15 calib / 50 test / 10 OOD 不可达`，并叠加受控执行态扰动（碰偏/滑脱）增强 OOD 说服力。
- **Stage 1 冲刺写稿标准**：`>= 2` 任务呈 `G4 > G3 > G2 > G1` 清晰阶梯；3 任务均值 `G4 - G1 >= +15 pp`、`G4 - G2 >= +8 pp`、`RouteDecisionLatency < 100 ms`、`SafeAbstentionRate >= 80%`。

---

## 6. AI 代理运行纪律与交接协议

1. **禁止静默兜底与掩盖异常**：3B 越界/截断、深度空洞、IK 无解、点云异常必须记录显式 `error_code` 并走安全回退或中止，严禁 `try/except: pass`、静默 clamp、NaN 替 0 或偷调特权接口兜底。
2. **严禁测完 `test` 后反向调参**：一旦 `stage0_test` 出分，任何阈值或规则修改必须升级手册版本号且仅允许读取 `stage0_calib` 日志。
3. **Checkpoint 强制汇报格式**：每通过或卡住一个 Gate（`0A / 0B / 1 / 2`），必须向人类输出：① 精确运行命令与 Git Commit；② 不可变文件 / 权重 / 手册 / 种子 SHA-256；③ 峰值显存、双口径延迟与核心指标汇总表；④ 明确的 `PASS / FIX / HARD STOP` 判定，等待人类确认再推进下一 Gate。
4. **收尾维护**：每个里程碑分批原子提交 Git，同步刷新 `EXP_LEDGER.md` 与 `PITFALLS.md`，并确认服务器 04 GPU 0 / GPU 1 无残留占卡进程。
