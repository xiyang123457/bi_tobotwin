# v1.3 Baseline Fairness Anchor (Gate 0B Locked)

- **Branch / Base Commit**: `exp/v1.3-dp3-clean` (`22fc7a4`)
- **Immutable Contract**: `.exp_audit/baseline_sha256_v1_3.txt` (14/14 verified)
- **Task / Env Mode**: `stack_blocks_two` / `demo_clean`
- **Global Step Budget**: `max_steps = 800` (`total_steps == dp_steps + primitive_steps <= 800`)
- **Locked Frozen System 1 Policy**:
  - Type: `dp3` (`DP3-XYZRGB`, 6D point cloud XYZ+RGB `[0,1]`, 1024 pts pure PyTorch GPU FPS, `action_slice=[2,8]`, EMA=True)
  - Training Data: `/mnt/sda/students/yangxi/datasets/zarr/stack_blocks_two_demo_clean_100_dp3_xyzrgb.zarr` (100 `demo_clean` episodes, 31453 frames, all seeds `< 900`, `max_seed=711`, zero overlap with `>=1000` eval seeds)
  - Locked Checkpoint: `/mnt/sda/students/yangxi/ckpts/dp3_xyzrgb_clean100/150.ckpt`
  - Checkpoint SHA-256: `30615242d5232c210b5e8a85ca4c675f0f9bfe05ada50b3f3134136d7877838d`
- **Gate 0B Verified Baseline Metrics (`G1_base_frozen`, unseen `demo_clean` seeds `1000..1019`)**:
  - `SR_G1 = 11/20 (55.0%)` (within `[35%, 75%]` healthy basin)
  - `diag_3d_grounding` (20 `demo_clean` imgs): `20/20 valid`, `mean_error_m = 0.00079 m` (`< 0.025 m`)
  - Single-process `DP3-XYZRGB + Qwen2.5-VL-3B (bnb_nf4, HF_HUB_OFFLINE=1) + SAPIEN`: `peak_vram_gb = 7.956 GB` (`<= 15.0 GB`), `physical_veto = 0.064 ms` (`< 1 ms`), `eval_yn_predicate p95 = 78.45 ms` (`< 100 ms`), `locate_target_2d p95 = 635.67 ms` (`< 1200 ms`)
- **Shared Assets Across G1 / G2 / G3 / G4**:
  - Same `150.ckpt` SHA-256, same 800-step budget, same 5 universal primitives, same IK safety gate, same `calibrated_detector_params.json` (`tau_var`), same `Qwen2.5-VL-3B (bnb_nf4)`, same `Gemini 4 Neon (Medium)` compiler.
