# PITFALLS.md — `bi_tobotwin` 已验证排坑记录与关键设计决策

> **维护规则**：凡是在环境、仿真、模型接口、网络或实验设计上踩过的真实坑，以及已证伪的路线，均按编号追加到此处。新对话动工前必须通读，避免重踩旧坑。

---

## 一、服务器 04、网络与工作流坑点（最新 MVP 阶段）

1. **服务器 04 无法直连 `googleapis.com`（网络阻塞）**
   - 现象：在服务器 04 上调用 `run_calibration.py --mode compile-g2` / `compiler_neon.py` 访问 Gemini API 会超时。
   - 解法：在可联网的本地 Windows 端配置私有 `.env` 并运行 System 3 云端编译，生成冻结 Playbook JSON 后再同步到服务器 04；严禁在无网环境反复死等或私自降级/硬编码手册。
2. **远端已通过审计的热修未回流前，严禁盲目运行 `sync_to_server04.ps1`**
   - 现象：`sync_to_server04.ps1` 会打包本地 `recovery_mvp/` 覆盖远端 `/home/yangxi/bi_tobotwin/recovery_mvp/`。
   - 解法：每次同步前先核对 `EXP_LEDGER.md` 与 `.exp_audit/*/git_diff.patch`；若远端存在已 PASS 的修复（如 `gate0_a3_fixes` 对 `diag_3d_grounding.py` 与 `qwen3b_client.py` 的改动），先回流合入本地 Git 再执行同步。
3. **共享显卡 OOM 与系统盘爆满风险**
   - 规则：服务器 04 仅允许 GPU 0 / GPU 1，且与其他成员共享；任何 GPU 任务前必须执行 `pick_safe_gpu <min_gb>`，在线推理单进程显存压在 `<= 15 GB`；数据集、zarr、权重、日志、conda 与所有 cache 必须位于 `/mnt/sda/students/yangxi`，严禁写入 `/home/yangxi` 或 `/mnt/nvme0n1`。
4. **远端 SSH 清理进程 `pkill -f` 误杀自身**
   - 解法：优先使用 `pkill -x` 或显式排除当前 shell PID `$$`。

---

## 二、视觉定位、VLM 与系统接口坑点

5. **`diag_3d_grounding.py` 选目标误选杂物与“质心 vs 表面”系统误差**
   - 现象：`demo_randomized` 场景中 `gt_objs[0]` 可能是 `^\d{3}_` 命名的背景随机杂物；此外深度图测到的是物体朝向相机的表面，而物体 GT `pose.p` 是质心，直接对比会引入半厚度系统偏差。
   - 解法：已通过 `gate0_a3_fixes` 修复——按任务核心属性优先过滤背景杂物，并仅利用物体碰撞盒与相机外参计算面向主相机的表面参考点（**零深度偷看**），实测 20/20 平均误差 `0.00959 m`（`< 0.025 m`）。
6. **`Qwen2.5-VL-3B` 2D 坐标输出被 `max_new_tokens=8` 截断**
   - 现象：输出完整 2D bbox 坐标时 `max_new_tokens=8` 容易截断。
   - 解法：`gate0_a3_fixes` 将定位解码长度调整为 `max_new_tokens=32`，并对越界（OOB）与截断输出严格返回 `PARSE_FAIL`（严禁静默 clamp 掩盖错误）；`bnb_nf4` 实测 Y/N 延迟 `75.31 ms`、峰值显存 `4.85 GiB`。
7. **`endpose.left/right_gripper` 是控制指令而非物理开度（重大根因）**
   - 现象：下发合爪指令后 `endpose` 夹爪值瞬间变 `0.0`，即使根本没抓到物体，导致空抓/滑脱误判。
   - 解法：必须读取 `fl_joint7/8` 与 `fr_joint7/8` 归一化物理指尖开度判断真实抓持，同时保持喂给 DP 的 `qpos_14` 严格符合训练契约。
8. **不同 DP 权重的相机传感器与视角契约差异（高危）**
   - 解法：任何新权重启用前必须核对 `obs_shape_meta` 分辨率、相机列表（单目 `L515`/`D435` vs 三路相机）、`n_obs_steps` 与图像值域。

---

## 三、RoboTwin 2.0 / SAPIEN 与物理标定坑点

9. **Aloha-AgileX 双臂肩关节基座坐标误读**
   - 现象：双臂共用根 URDF，`left/right_entity_origion_pose.p` 返回底盘原点。
   - 解法：必须读 `left_arm_joints[0]` / `right_arm_joints[0]` 父连杆世界坐标（左 `[-0.297, -0.4195, 0.782]`，右 `[0.3063, -0.4185, 0.781]`），桌面实测 `max_arm_reach ≈ 0.70 m`。
10. **Aloha-AgileX 初始归位态 `y ≈ -0.314`**
    - 解法：工作空间 `y_bounds` 下界放宽至 `-0.38`，避免起步误触发越界。
11. **`curobo` 干跑规划 `float64` 报错**
    - 解法：调用 `plan_arm_path_dry_run` 前必须将 `last_qpos` 显式转为 `np.float32`。
12. **`demo_randomized` 偶发 `UnStableError`**
    - 现象：随机杂物初始化偶发物理不稳定抛异常。
    - 解法：评测与诊断框架做单 seed `runtime_error` 显式记录与跳过/断点续跑，严禁静默吞错或把异常局算作成功。
13. **无头环境 Vulkan 报错 `ERROR_INCOMPATIBLE_DRIVER`（零 `sudo` 解法）**
    - 解法：`deploy/server04/env_server04.sh` 已自动在数据盘生成用户级 `${DATA_ROOT}/vulkan/nvidia_icd_egl.json`（指定 `libEGL_nvidia.so.0`）并导出 `VK_ICD_FILENAMES` 与 `MUJOCO_GL=egl`，无需 `sudo` 改系统文件。

---

## 四、依赖安装与资源坑点

14. **`bitsandbytes>=0.45` 暗升 `torch>=2.6 + cu13`（高危）**
    - 若复用 `torch 2.5.1+cu124` + 自编译 `curobo`/`pytorch3d`，强锁 `bitsandbytes==0.45.5`、`numpy==1.26.4`、`transformers>=4.49,<5.0`、`accelerate>=1.0,<1.12`。
15. **`envs.handover_block` 导入期强依赖 `objects.zip`**
    - 即便 `demo_clean` 仅用基础几何体，导入环境仍读取 `assets/objects/objaverse/list.json`，需完整解压 `objects.zip`。
16. **国内镜像与大文件拉取**
    - `hf_transfer` 拉大 zip 易假死，优先用 `aria2c -c -x 16 -s 16` 断点续传；`diffusion_policy` editable 安装找不到顶层包时通过 `site-packages/diffusion_policy_vendor.pth` 显式暴露源码目录。
17. **长回合与录屏 OOM**
    - 600–800 步失败回合含大量 `mplib TOPP` 计算，调试先用小 `--seeds` 冒烟；关键帧拼图优先用 `ffmpeg` 避免 `imageio` 全帧载入 OOM。

---

## 五、已证伪方案与关键架构决策（勿走回头路）

18. **已证伪：恢复后 `Flush + Re-seed` 硬切回 DP**
    - 证据：v2.0 `id_demo_clean` 13 例成→败中 `10/13` 由交接停顿触发 `stall` + 硬切破坏 DP 速度流形引起。
    - 决策：硬切仅保留给 `G2`/`G3` 作对照组；主方案 `G4` 采用不断流观测队列 + `k_prefix=4` 软掩码前缀续写交接。
19. **已证伪：仅看 1 张初始图的静态 `A/B/C` 框盲编 + 单目 300 epoch DP**
    - 证据：v2.0 在 `ood_demo_randomized` 上 Baseline 与 Ours 均为 `0/30`；静态框存在透视误判且不知 DP 真实边界。
    - 决策：重训官方三路相机 + EMA 底座，并升级为 System 3 关键帧对齐 + 验证集失败校准 + RGB-D 真实 3D 定位。
20. **设计决策：不安装 EmbodiChain 复现 AgentChord**
    - 理由：为保持同平台、同 DP、同步数预算公平对照且节省 9 周 IROS 排期，直接提取 AgentChord Composer→Arranger→Conductor 机制移植到 RoboTwin 2.0（`system3/agentchord_adapted.py`）。

---

## 六、Gate 0 / Gate 1 实测新坑点与核心瓶颈归因（2026-12-26）

21. **System 3 Prompt 缺少显式 JSON Schema 模板导致被 `patch_validator` 拦截**
    - 现象：原 `_conductor_prompt` 写 `workspace_center_offset_range_m in [0.08, 0.25]` 未强调单个 float，且未给出 `pred_id` / `action_sequence` 完整结构，导致模型输出列表和 `primitive_plan`。
    - 解法：已在 `agentchord_adapted.py` 与 `compiler_neon.py` 对等补充与 `patch_validator.py` / `playbook_router.py` 完全对齐的 JSON Schema 模板后一次编译通过。
22. **`demo_clean_mvp_100` HDF5 中 `state` 为 `h5py.Group` 而非扁平 Dataset**
    - 现象：`demo_keyframe_extractor.py` 直接 `np.asarray(f["state"])` 报 `could not convert string to float: 'left_arm_joint_states'`。
    - 解法：已兼容读取分组本体键（`left/right_arm_joint_states`, `left/right_ee_joint_states`, `left_ee_poses`）与 `vision/cam_head/{colors,depths}`。
23. **服务器 04 外网代理稳定性（`clash-verge` 上游断线）与 HF 离线加载提速**
    - 现象：管理员 `ps` 的 `clash-verge`（`127.0.0.1:7897`）上游节点会在运行中途失效（`SSL_ERROR_SYSCALL`），同时 `transformers` 加载已缓存 Qwen3B 时会向 `hf-mirror.com` 发 HEAD 超时重试。
    - 解法：本地评测/校准务必导出 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 秒加载 Qwen3B；调用云端 System 3 前先用 `curl -I --max-time 5 https://aiplatform.googleapis.com` 探活。
24. **Gate 1 `HARD_STOP` 暴露的三大真实瓶颈（花纹随机桌面 60 局实测铁证）**
    - **视觉域偏移底座归零（主杀手）**：仅用 `demo_clean`（纯白桌）100 条演示训练的冻结 DP `200.ckpt`，在强花纹+杂物 `demo_randomized` 上 `G1 = 0/45 (0.0%)`。虽经 `Gen 1` 校准把 `NO_MATCHING_RULE` 从 `9/20` 清零到 `0/20`、恢复原语覆盖率翻倍（`10/20 -> 18–19/20`），但交回视觉编码器已全盲的冻结 DP 后仍无法完成后续任务（`9/20` 死于 `max_retry_exceeded`）。
    - **IK 安全门控拒止偏高**：`G3`/`G4` 各有 `7/20 (35%)` 死于 `IK_UNREACHABLE_SAFE_ABORT`，需排查 `universal_primitives.py` 目标姿态与 `ik_safety_gate.py` 约束。
    - **交接加速度尖峰与路由延迟**：`G4` 虽将 `Survival@30` 由 `5.6% (1/18)` 提至 `21.1% (4/19)`，但 `PeakHandoffAcc` 均值仍高达 `1487 rad/s²`（`G3=1406`），且单次多谓词+2D bbox 解码导致 `Latency_ms ~ 1.35s`（目标 `<100 ms`）。
25. **纯白桌面（`demo_clean` 11 种子）诊断暴露的 4 条代码级致命根因（2026-12-26 视频 + 源码实锤）**
    - **实验事实**：在纯白桌面（底座 `200.ckpt` 看得懂画面）下测试 9 个底座失败种子（`1002,1006,1007,1008,1010,1013,1014,1015,1018`）+ 2 个底座原本流畅成功种子（`1003` 297 步, `1005` 269 步），三组恢复系统不仅 **0/9 救回**，还将 2 个原本成功局全部打坏（保持率 **0/2**）；但脱离视觉全盲后，前缀续写交接在纯白桌面实现了 **`11/11 (100%)` 30 步存活率**与更低加速度峰值（`682.8` vs 硬切 `805.6 / 2136.9 rad/s²`），验证了交接方向本身正向。
    - **根因 A — 异常检测器疯狂误触发（`recovery_mvp/system2/anomaly_detector.py:162-219`）**：
      1. `slip` 滑脱检测在夹爪**正常从张开（~4.5 cm）合拢夹住方块（~2.5 cm）的闭合过程**中，只要 10 步内宽度缩小 `> 0.008 m` 就会直接误报 `slip`（把正常抓握当滑脱强行打断）；
      2. `empty_grasp` 不区分主动臂和空闲待命臂，非工作臂闭爪待命持续 5 步即误报；
      3. `stall` 停滞窗口仅 15 步（0.6 s），双臂交接慢速微调易误触发（铁证：`seed=1003` 原 297 步成功，静态组第 157 步误触发打断）。
    - **根因 B — 路由器阶段永远卡死在 Stage 0（`recovery_mvp/system2/playbook_router.py:118-130`, `run_eval.py:229-234`）**：
      - 全仓库无任何代码调用 `router.set_stage(...)` 或自动推进阶段，`current_stage_idx` 永远停在 `0`（左臂抓块阶段）。一旦在空中交接或放置阶段触发异常，路由器按第 1 阶段规则第一条执行 `release_and_retreat(arm="left", open_gripper=True)`，**当场松爪把已抓在半空中的方块直接扔掉**（直接导致 `seed=1003`/`1005` 由成变败）。
    - **根因 C — 通用原语抓握错配与交回姿态偏离 DP 轨迹流形（`recovery_mvp/system1/universal_primitives.py:260-370`）**：
      - 2D+Depth 反投影得到的是物体朝向相机的表面点而非细长红块质心，叠加锁死垂直顶抓 `topdown_quat` 与固定 `grasp_yaw=0.0`，易碰倒方块或夹偏；多路点强约束致 `IK_UNREACHABLE_SAFE_ABORT` 频发；即便原语执行完毕，其刚性垂直顶抓末端姿态仍偏离 DP 自然斜向抓握流形，交回后 DP 无法续跑直至 800 步超时。
    - **根因 D — 前缀续写时间轴错位（`recovery_mvp/system1/inpainting_handoff.py:179-194`）**：
      - 当前将“已执行过的原语末尾 4 步”直接塞进 DP 面向未来预测的 16 步窗口前 4 帧，去噪后再丢弃前 4 帧执行 `full_action[4:12]`，相对当前最新观测凭空跳前 3–4 步，叠加夹爪离散 `0.0/1.0` 一帧跳变造成交接加速度尖峰。
    - **明确修复优先级（先纯白桌面闭环，再攻复杂随机桌面）**：① 修复 `anomaly_detector.py` 防误报（保证 `demo_clean` 原本成功局 100% 不被打断）→ ② 补齐合法本体+视觉的阶段自动推进机制（杜绝已持物时误松爪）→ ③ 校准原语抓取深度补偿、IK 可达裕量与前缀续写时间轴对齐。

---

## 七、`v1.1` 通用修复与纯白桌面 11 种子复测新坑点（2026-12-27）

26. **OOD 方差探测污染主策略全局 RNG 流 & 跨回合非确定性状态漂移（重大隐蔽工程坑）**
    - **现象 A（已彻底修复）**：`v1.1` 首轮 Stage 1 冒烟中，`BaseDP` 在 `seed=1005` 269 步成功，而 `CalibInpaint` 全程 `num_triggers=0, primitive_steps=0` 却在同种子跑满 800 步失败！根因是 `FrozenDPRunner.sample_action_chunks()` 每隔 4 个动作块调用 `torch.randn((4, H, Da))` 时直接消耗了 PyTorch 全局 CUDA RNG 流，哪怕零触发也会把冻结底座 DP 推入完全不同的随机轨迹。
    - **解法 A**：已在 `recovery_mvp/system1/frozen_dp_runner.py` 中为 `sample_action_chunks()` 隔离独立局部 `torch.Generator(device=self.device)` 并新增防污染单测，重跑后 `BaseDP` 与 `CalibInpaint` 在 `[1003, 1005]` 实现逐帧一致的 `297 / 269` 步与 `2/2` 零误伤。
    - **现象 B（`seed=1010` 跨回合漂移提醒）**：在 Stage 3 连续 11 种子评测中，紧跟在唯一触发恢复与 VLM/CuRobo 调用的 `seed=1008` 之后的 `seed=1010`，`CalibInpaint` 以 `num_triggers=0, primitive_steps=0` 跑出 260 步成功（其余三组均为 800 步失败），源于连续进程中未重置 Python `random.seed(seed)` / `cudnn.deterministic` 或 SAPIEN/PhysX 进程级浮点状态微小漂移。**红线**：任何 `num_triggers == 0` 且 `primitive_steps == 0` 的成功局**绝不能**计为有效 Recovery 救活，后续评测脚本须显式加注 `random.seed(seed)` 与跨回合隔离校验。
27. **稳态持物“相邻步 vs 整窗跨度”误判，以及 `v1.1` 纯白桌面暴露的“静默徘徊漏报”瓶颈**
    - **稳态持物窗口教训（已修复）**：若稳态持物仅检查相邻步变化 `|w[t] - w[t-1]| < 0.002 m`，慢速空抓合拢（如 `0.0018 m/step`）会在合爪中途误判进入稳态持物、随后立即误报 `slip` 并诱发阶段误跳。已升级为检查整个 6 步稳态窗跨度 `max(W) - min(W) < 0.002 m` + 阶段锚点关节距离保护，彻底消除慢速合爪误报。
    - **新暴露核心瓶颈（8/9 失败局静默超时 `trig=0`）**：消除所有误报后，`v1.1` 在 `demo_clean` 11 种子上实现了 `2/2 (100%)` 零误伤，但 9 个失败种子中有 **8/9** 全程 800 步 `num_triggers=0` 未触发一次恢复（四组有效救活均为 **`0/9`**）。根因有三：① `--tau_var 0.12` 沿用了经验占位值，从未按规范 `Q95(demo_sigma_dp) * 1.25` 从 `200.ckpt` 训练集真实标定（实测 `200.ckpt` 的 `sigma_dp` 约 `0.015–0.04`，`0.12` 偏高约 `3–6×` 导致 `dp_high_variance` 完全失聪）；② 底座 DP 失败时常表现为在物体/交接区微幅来回徘徊（整窗 `||dq||_inf > 0.015 rad`），既不完全静止也不空抓，逃过了全部纯本体硬规则；③ 唯一触发恢复的 `seed=1008` 虽使 `PeakHandoffAcc` 从 `296.49` 降至 `219.64 rad/s²`（`-25.92%`），但 4 次 Reset-to-Basin 后仍死于 `max_retry_exceeded`，提示 100 条演示训出的冻结 DP 自身吸引域窄，需在「真实标定 `tau_var` + 合法进展心跳触发」与「升级更强冻结 VLA 底座（如 `π0` / `RDT-1B`）」之间做架构决策。

---

## 八、`v1.2` Gate 0A 实测新发现与 Gate 0B 前置防雷（2026-12-28）

28. **`Qwen2.5-VL-3B` 2D 框自回归定位（`locate_target_2d`）单次耗时 `~958–975 ms`，与 `< 100 ms` 路由延迟目标的张力**
    - 现象：Gate 0A `seed=1008` 实机验证中，`empty_gripper` 物理否决本身在 `< 1 ms` 完成且 `vlm_ask_yes_no_calls=0`（彻底根除 4.126 mm 空爪持物幻觉）；但一旦命中规则需要 `geometry_cond` 或 `$obj_3d_xyz`（如 `push_to_region`），调用 `locate_target_2d()` 执行 `model.generate(max_new_tokens=32)` 仍耗时 `958–975 ms`。
    - 对策：Gate 0B 需分别实测 `eval_yn_predicate`（单次前向 `< 80 ms`）与 `locate_target_2d` 耗时，优先仅在必需推回物体时才触发 2D 定位，或在 Gate 0B 评估压缩 2D 定位生成长度/轻量合法定位优化，避免触碰 Gate 1 `< 100 ms` 延迟红线。
29. **服务器 04 `robotwin_mvp` 缺失 `pytorch3d` 与 `RoboTwin/envs/camera/camera.py` `fps()` 直接 `exit()` 坑**
    - 现象：`robotwin_mvp` 锁定 `torch 2.5.1+cu124`（防破坏 `curobo`）且未安装 `pytorch3d`；但 `camera.py` 第 39 行在无 `pytorch3d` 时调用 `fps()` 会直接 `exit()`。
    - 解法：采集 `stack_blocks_two` 演示与编写 `FrozenDP3Runner` 时，直接基于合法 `depth_head + cam_intrinsics_head + cam_extrinsics_head`（已审计 `camera.py` `get_pcd()` 零 GT mask）+ 固定工作空间框 `[[-0.6, -0.35, 0.7401], [0.6, 0.35, 2.0]]` + 纯 PyTorch GPU FPS 下采样实现 1024 点点云，严禁升级 `torch / bitsandbytes / numpy / transformers`，且严禁让 `FrozenDP3Runner` 读取未经 Guard 1B 核验的 HDF5 `demo_pointcloud`。

---

## 九、`v1.3` `demo_clean` Gate 0B / Gate 1 实测新发现与核心诊断（2026-12-29）

30. **`DP3-XYZRGB` 单 epoch 实测耗时与 `run_calibration.py` 标定读相机内外参漏项**
    - **Epoch 预算**：`DP3-XYZRGB`（100 demos, `bs=256`, `121 it/ep`, `262.6M` 参数）在 RTX 5880 Ada 上单 epoch 约 `20 s`，`200 epochs`（约 68 分钟）即收敛至 `train_loss ≈ 1.89e-6`（`150.ckpt` 在 74 个未见 `demo_clean` 种子达 `48.6%`，`200.ckpt` 在 20 种子达 `70.0%`）；严禁盲跑 `3000 epochs`（~17 小时且严重过拟合）。
    - **HDF5 读参坑**：`run_calibration.py` 的 `_load_demo_clean_obs_from_hdf5_dir` 在 `elif has_vis:` 分支未读取 `intrinsic_matrix` / `extrinsics_matrix`，导致 DP3 模式下 `calibrate-tau-var` 需额外补齐内外参读取；后续解冻代码时需在脚本内补齐。
31. **`v1.3` Gate 1 `HARD_STOP` 实测根因：校准规则退化为“纯关节复位”未修正物体位姿**
    - **正向实锤**：在健康 `DP3-XYZRGB`（`48.6%` 原生 SR）上，本框架的感知触发、物理一票否决（`DecLat 232.4 -> 82.4 ms`）、零误伤（`100% 5/5`）、显存（`8.11 GB`）与前缀续写平滑交接（`PeakHandoffAcc 299.12 -> 141.37 rad/s²`, `-52.7%`, `Surv@30 = 100%`）已全部验证达标。
    - **核心卡点**：`Effective_SR` 仅 `G4=5.0% (1/20, seed 1080)`、`G3=0%`、`G2=0%`。原因极其清晰：`Gen 0 -> Gen 1` 校准为了消除 `IK_UNREACHABLE_SAFE_ABORT`，把 6 条规则全部收敛成 **`release_and_retreat(L+R) + align_to_pose($stage_anchor_qpos)`**（仅复位空机械臂，根本不推回/重抓被碰移的方块）；交回确定性冻结 `DP3-XYZRGB` 后，面对仍在原失败位置的方块连续 3 次重复 `empty_grasp` 触发 `max_retry_exceeded`（`G3 20/20`, `G4 12/13`）。
    - **方向**：算法层必须让恢复动作真正改变**物体状态**（例如修复 `push_to_region` / `grasp_target` 的 IK 可达性与推回精度，使编译器不必为躲 IK 失败而退化回纯关节复位）。
32. **`G4` Inpainting 后跨回合 `non_recovery_drift_success=7` 现象（Guard 5 已 100% 拦截）**
    - 现象：`G4` 在单进程连续评测 20 个 `test` 种子时，前 2 局（`1023, 1024`）执行 `inpainting` 续写后，自第 3 局（`1025`）起出现 7 局 `num_triggers=0, primitive_steps=0` 却成功完成的非恢复漂移局（`G1/G2/G3` 均为 `0`）。
    - 原因与对策：Guard 5 已将这 7 局 100% 剔除出 `Effective_SR` 分子未造成指标虚增；后续修复需排查 `inpainting_handoff.py` DDIM 续写对全局 CUDA/Torch RNG 状态的污染，改为完全隔离的局部 `torch.Generator`（或每回合子进程隔离）。
