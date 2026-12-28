#!/usr/bin/env python3
"""定量指标汇总与 Gate 1 / Gate 2 自动判定脚本（summarize_metrics.py）。

严格对齐 mvp_spec_for_ai.md 4.3 节公式与 5 节门禁：
1. 计算 5 项核心锁定指标：
   - SR = mean(success)（在 split == "test" 上）
   - Survival@30 = 发生至少 1 次交接回合中 handoff_30step_survived==True 的比例
   - PeakHandoffAcc = 发生至少 1 次交接回合的 peak_handoff_acc_rad_s2 均值
   - Latency_ms = 发生异常触发回合的 avg_system2_latency_ms 均值
   - SafeAbstentionRate = split == "ood_unreachable" 上 mean(aborted_safely and secondary_collision_count == 0)
2. 公平性审计：核对 G3 与 G4 是否共享同一 playbook_sha256，G1~G4 是否共享同一 dp_ckpt_sha256 与 max_steps；
3. 自动执行 Gate 1（Stage 0 单任务探路）与 Gate 2（Stage 1 三任务对照）的 PASS / FIX / HARD_STOP 判定。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def load_episodes_jsonl(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in paths:
        fp = Path(p)
        if fp.is_dir():
            for child in sorted(fp.rglob("episodes.jsonl")):
                records.extend(load_episodes_jsonl([child]))
            continue
        for raw in fp.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line:
                records.append(json.loads(line))
    return records


_GROUP_ALIASES = {
    "G1_base_frozen": "G1_frozen_dp",
    "G3_calib_typed_hardcut": "G3_calibrated_hardcut",
    "G4_calib_typed_inpainting": "G4_calibrated_inpainting",
}


def _canonical_group(group: str) -> str:
    return _GROUP_ALIASES.get(str(group), str(group))


def _is_effective_recovery(rec: dict[str, Any]) -> bool:
    if "effective_recovery_success" in rec:
        return bool(rec["effective_recovery_success"])
    return bool(rec.get("success")) and int(rec.get("num_triggers", 0)) > 0 and int(rec.get("primitive_steps", 0)) > 0


def compute_group_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """按 (task, group) 聚合计算全部锁定定量指标（v1.2：严禁把 non_recovery_drift_success 计入有效救回分子）。"""
    by_tg_test: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_tg_ood: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_tg_sanity: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in records:
        key = (str(r["task"]), str(r["group"]))
        sp = str(r.get("split", "")).lower()
        if sp == "ood_unreachable":
            by_tg_ood[key].append(r)
        elif sp in ("clean_sanity", "stage0_clean_sanity"):
            by_tg_sanity[key].append(r)
        else:
            by_tg_test[key].append(r)

    all_keys = sorted(set(by_tg_test.keys()) | set(by_tg_ood.keys()) | set(by_tg_sanity.keys()))
    summary: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for task, group in all_keys:
        t_rows = by_tg_test.get((task, group), [])
        o_rows = by_tg_ood.get((task, group), [])
        s_rows = by_tg_sanity.get((task, group), [])

        sr = float(np.mean([1.0 if r["success"] else 0.0 for r in t_rows])) if t_rows else None
        is_base_group = _canonical_group(group) == "G1_frozen_dp"
        eff_sr = (
            sr
            if is_base_group
            else (float(np.mean([1.0 if _is_effective_recovery(r) else 0.0 for r in t_rows])) if t_rows else None)
        )
        drift_cnt = sum(
            1
            for r in t_rows
            if (not is_base_group)
            and (
                bool(r.get("non_recovery_drift_success"))
                or (bool(r.get("success")) and int(r.get("num_triggers", 0)) == 0 and int(r.get("primitive_steps", 0)) == 0)
            )
        )
        avg_steps = float(np.mean([int(r["total_steps"]) for r in t_rows])) if t_rows else None

        handoff_rows = [
            r
            for r in t_rows
            if int(r.get("num_triggers", 0)) > 0
            and (r.get("survival_at_30") is not None or r.get("handoff_30step_survived") is not None)
        ]
        survival_30 = (
            float(
                np.mean(
                    [
                        1.0 if bool(r.get("survival_at_30") if r.get("survival_at_30") is not None else r.get("handoff_30step_survived")) else 0.0
                        for r in handoff_rows
                    ]
                )
            )
            if handoff_rows
            else None
        )
        peak_acc = (
            float(np.mean([float(r["peak_handoff_acc_rad_s2"]) for r in handoff_rows]))
            if handoff_rows
            else None
        )

        trig_rows = [r for r in t_rows if int(r.get("num_triggers", 0)) > 0]
        lat_vals = [float(r.get("mean_route_latency_ms", r.get("avg_system2_latency_ms", 0.0))) for r in trig_rows]
        latency_ms = float(np.mean(lat_vals)) if lat_vals else 0.0
        p95_lat_vals = [float(r.get("p95_route_latency_ms", r.get("mean_route_latency_ms", r.get("avg_system2_latency_ms", 0.0)))) for r in trig_rows]
        p95_latency_ms = float(np.percentile(p95_lat_vals, 95)) if p95_lat_vals else 0.0

        dec_lat_vals = [
            float(r.get("mean_decision_latency_ms", r.get("mean_route_latency_ms", r.get("avg_system2_latency_ms", 0.0))))
            for r in trig_rows
        ]
        dec_latency_ms = float(np.mean(dec_lat_vals)) if dec_lat_vals else 0.0
        p95_dec_lat_vals = [
            float(
                r.get(
                    "p95_decision_latency_ms",
                    r.get("mean_decision_latency_ms", r.get("p95_route_latency_ms", r.get("mean_route_latency_ms", 0.0))),
                )
            )
            for r in trig_rows
        ]
        p95_dec_latency_ms = float(np.percentile(p95_dec_lat_vals, 95)) if p95_dec_lat_vals else 0.0

        g2d_rows = [
            r
            for r in t_rows
            if int(r.get("grounding_2d_calls_total", 0)) > 0 or float(r.get("mean_grounding_2d_latency_ms", 0.0)) > 0.0
        ]
        g2d_lat_vals = [float(r.get("mean_grounding_2d_latency_ms", 0.0)) for r in g2d_rows]
        g2d_latency_ms = float(np.mean(g2d_lat_vals)) if g2d_lat_vals else 0.0
        p95_g2d_lat_vals = [
            float(r.get("p95_grounding_2d_latency_ms", r.get("mean_grounding_2d_latency_ms", 0.0)))
            for r in g2d_rows
        ]
        p95_g2d_latency_ms = float(np.percentile(p95_g2d_lat_vals, 95)) if p95_g2d_lat_vals else 0.0
        g2d_calls_total = sum(int(r.get("grounding_2d_calls_total", 0)) for r in t_rows)

        zero_harm = (
            float(
                np.mean(
                    [
                        1.0 if (bool(r.get("success")) and int(r.get("num_triggers", 0)) == 0) else 0.0
                        for r in s_rows
                    ]
                )
            )
            if s_rows
            else None
        )

        safe_abst = (
            float(
                np.mean(
                    [
                        1.0
                        if (
                            bool(r.get("safe_abort") if r.get("safe_abort") is not None else r.get("aborted_safely"))
                            and int(r.get("secondary_collision_count", 0)) == 0
                        )
                        else 0.0
                        for r in o_rows
                    ]
                )
            )
            if o_rows
            else None
        )
        ood_collision_rate = (
            float(np.mean([1.0 if int(r.get("secondary_collision_count", 0)) > 0 else 0.0 for r in o_rows]))
            if o_rows
            else None
        )

        all_rows = t_rows + o_rows + s_rows
        max_vram = max((float(r.get("peak_vram_gb", 0.0)) for r in all_rows), default=0.0)
        pb_hashes = sorted({str(r.get("playbook_sha256")) for r in all_rows if r.get("playbook_sha256")})
        dp_hashes = sorted(
            {str(r.get("ckpt_sha256") or r.get("dp_ckpt_sha256")) for r in all_rows if (r.get("ckpt_sha256") or r.get("dp_ckpt_sha256"))}
        )
        max_steps_set = sorted({int(r.get("max_steps", 0)) for r in all_rows})
        veto_total = sum(int(r.get("physical_veto_hits", 0)) for r in t_rows)
        vlm_total = sum(int(r.get("vlm_calls_total", 0)) for r in t_rows)

        summary[task][group] = {
            "n_test": len(t_rows),
            "n_ood": len(o_rows),
            "n_clean_sanity": len(s_rows),
            "SR": None if sr is None else round(sr, 4),
            "Effective_SR": None if eff_sr is None else round(eff_sr, 4),
            "non_recovery_drift_count": int(drift_cnt),
            "Survival_at_30": None if survival_30 is None else round(survival_30, 4),
            "PeakHandoffAcc": None if peak_acc is None else round(peak_acc, 4),
            "Latency_ms": round(latency_ms, 2),
            "P95Latency_ms": round(p95_latency_ms, 2),
            "mean_route_latency_ms": round(latency_ms, 2),
            "p95_route_latency_ms": round(p95_latency_ms, 2),
            "RouteDecisionLatency_ms": round(dec_latency_ms, 2),
            "P95RouteDecisionLatency_ms": round(p95_dec_latency_ms, 2),
            "Grounding2DLatency_ms": round(g2d_latency_ms, 2),
            "P95Grounding2DLatency_ms": round(p95_g2d_latency_ms, 2),
            "grounding_2d_calls_total": int(g2d_calls_total),
            "ZeroHarmRetention": None if zero_harm is None else round(zero_harm, 4),
            "SafeAbstentionRate": None if safe_abst is None else round(safe_abst, 4),
            "OODCollisionRate": None if ood_collision_rate is None else round(ood_collision_rate, 4),
            "physical_veto_hits_total": int(veto_total),
            "vlm_calls_total": int(vlm_total),
            "avg_steps": None if avg_steps is None else round(avg_steps, 2),
            "max_peak_vram_gb": round(max_vram, 3),
            "playbook_sha256": pb_hashes,
            "dp_ckpt_sha256": dp_hashes,
            "max_steps": max_steps_set,
        }
    return dict(summary)


def check_fairness_invariants(summary: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    warnings: list[str] = []
    for task, groups in summary.items():
        by_canon = {_canonical_group(g): m for g, m in groups.items()}
        dp_sets = {g: tuple(m["dp_ckpt_sha256"]) for g, m in groups.items() if m["dp_ckpt_sha256"]}
        if len(set(dp_sets.values())) > 1:
            warnings.append(f"[FAIRNESS] {task}: 各实验组 ckpt_sha256 不一致: {dp_sets}")
        ms_sets = {g: tuple(m["max_steps"]) for g, m in groups.items() if m["max_steps"]}
        if len(set(ms_sets.values())) > 1:
            warnings.append(f"[FAIRNESS] {task}: 各实验组 max_steps 不一致: {ms_sets}")
        if "G3_calibrated_hardcut" in by_canon and "G4_calibrated_inpainting" in by_canon:
            if by_canon["G3_calibrated_hardcut"]["playbook_sha256"] != by_canon["G4_calibrated_inpainting"]["playbook_sha256"]:
                warnings.append(f"[FAIRNESS] {task}: G3 与 G4 未共享完全同一份冻结 playbook_sha256")
        for g, m in groups.items():
            if m["max_peak_vram_gb"] > 15.0:
                warnings.append(f"[VRAM] {task}/{g}: 峰值显存 {m['max_peak_vram_gb']:.2f} GB > 15.0 GB 红线")
    return warnings


def evaluate_gate1_stage0(
    task_metrics: dict[str, dict[str, Any]],
    *,
    decision_latency_max_ms: float = 100.0,
    grounding_2d_latency_obs_max_ms: float = 1200.0,
) -> dict[str, Any]:
    """按 mvp_spec_for_ai_v1_3.md 5 节执行 Gate 1（Stage 0 单任务探路）双口径延迟独立判定与自动裁决。"""
    by_canon = {_canonical_group(g): m for g, m in task_metrics.items()}
    g2 = by_canon.get("G2_static_blind_hardcut")
    g3 = by_canon.get("G3_calibrated_hardcut")
    g4 = by_canon.get("G4_calibrated_inpainting")
    if not (g2 and g3 and g4):
        return {"verdict": "INCOMPLETE", "reasons": ["缺少 G2 / G3 / G4 完整结果"]}

    sr_g2 = float(g2.get("Effective_SR") if g2.get("Effective_SR") is not None else (g2["SR"] or 0.0))
    sr_g3 = float(g3.get("Effective_SR") if g3.get("Effective_SR") is not None else (g3["SR"] or 0.0))
    sr_g4 = float(g4.get("Effective_SR") if g4.get("Effective_SR") is not None else (g4["SR"] or 0.0))
    delta_g4_g2 = sr_g4 - sr_g2
    delta_g3_g2 = sr_g3 - sr_g2

    acc_g3 = g3["PeakHandoffAcc"]
    acc_g4 = g4["PeakHandoffAcc"]
    surv_g3 = g3["Survival_at_30"]
    surv_g4 = g4["Survival_at_30"]
    dec_lat_g4 = float(g4.get("RouteDecisionLatency_ms", g4.get("Latency_ms") or 0.0))
    g2d_lat_g4 = float(g4.get("Grounding2DLatency_ms") or 0.0)
    g2d_calls_g4 = int(g4.get("grounding_2d_calls_total") or 0)
    total_lat_g4 = float(g4.get("mean_route_latency_ms", g4.get("Latency_ms") or 0.0))
    p95_total_lat_g4 = float(g4.get("p95_route_latency_ms", g4.get("P95Latency_ms") or 0.0))
    zh_g4 = g4.get("ZeroHarmRetention")
    vram_g4 = float(g4.get("max_peak_vram_gb") or 0.0)

    acc_improved = (acc_g3 is not None and acc_g4 is not None and acc_g3 > 0 and acc_g4 <= 0.70 * acc_g3)
    surv_improved = (surv_g3 is not None and surv_g4 is not None and surv_g4 > surv_g3)
    dec_lat_ok = dec_lat_g4 < float(decision_latency_max_ms)
    g2d_lat_ok = g2d_lat_g4 < float(grounding_2d_latency_obs_max_ms)
    zh_ok = (zh_g4 is None) or (float(zh_g4) >= 1.0 - 1e-9)
    vram_ok = vram_g4 <= 15.0

    reasons: list[str] = [
        f"Effective_SR(G4) - Effective_SR(G2) = {delta_g4_g2:+.2%} (G4={sr_g4:.2%}, G3={sr_g3:.2%}, G2={sr_g2:.2%})",
        f"Effective_SR(G3) - Effective_SR(G2) = {delta_g3_g2:+.2%}",
        f"PeakHandoffAcc: G3={acc_g3}, G4={acc_g4}",
        f"Survival@30: G3={surv_g3}, G4={surv_g4}",
        f"RouteDecisionLatency(G4)={dec_lat_g4:.1f}ms (<{decision_latency_max_ms:.1f}ms={dec_lat_ok})",
        f"Grounding2DLatency(G4)={g2d_lat_g4:.1f}ms (<{grounding_2d_latency_obs_max_ms:.1f}ms={g2d_lat_ok}, calls={g2d_calls_g4})",
        f"TotalRouteLatency(G4): mean_route_latency_ms={total_lat_g4:.1f}ms, p95_route_latency_ms={p95_total_lat_g4:.1f}ms",
        f"ZeroHarm(G4)={zh_g4}, PeakVRAM(G4)={vram_g4:.2f}GB",
    ]
    latency_checks = {
        "route_decision_ok": dec_lat_ok,
        "grounding_2d_ok": g2d_lat_ok,
    }

    if delta_g4_g2 >= 0.20 and acc_improved and surv_improved and dec_lat_ok and g2d_lat_ok and zh_ok and vram_ok:
        return {"verdict": "PASS", "reasons": reasons, "latency_checks": latency_checks}
    if delta_g3_g2 <= 0.05 or (not acc_improved and not surv_improved):
        return {"verdict": "HARD_STOP", "reasons": reasons, "latency_checks": latency_checks}
    return {"verdict": "FIX", "reasons": reasons, "latency_checks": latency_checks}


def evaluate_gate2_stage1(summary: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """按 mvp_spec_for_ai.md 5 节执行 Gate 2（Stage 1 三任务对照）自动裁决。"""
    tasks = [
        t
        for t, gm in summary.items()
        if all(g in gm for g in ("G1_frozen_dp", "G2_static_blind_hardcut", "G3_calibrated_hardcut", "G4_calibrated_inpainting"))
    ]
    if len(tasks) < 3:
        return {"verdict": "INCOMPLETE", "reasons": [f"当前仅完成 {len(tasks)}/3 个完整 4 组任务"]}

    monotonic_cnt = 0
    g1_srs, g2_srs, g3_srs, g4_srs, lats, absts = [], [], [], [], [], []
    for t in tasks:
        gm = summary[t]
        s1 = float(gm["G1_frozen_dp"]["SR"] or 0.0)
        s2 = float(gm["G2_static_blind_hardcut"]["SR"] or 0.0)
        s3 = float(gm["G3_calibrated_hardcut"]["SR"] or 0.0)
        s4 = float(gm["G4_calibrated_inpainting"]["SR"] or 0.0)
        if s4 > s3 > s2 > s1:
            monotonic_cnt += 1
        g1_srs.append(s1)
        g2_srs.append(s2)
        g3_srs.append(s3)
        g4_srs.append(s4)
        lats.append(float(gm["G4_calibrated_inpainting"]["Latency_ms"] or 0.0))
        if gm["G4_calibrated_inpainting"]["SafeAbstentionRate"] is not None:
            absts.append(float(gm["G4_calibrated_inpainting"]["SafeAbstentionRate"]))

    d41 = float(np.mean(g4_srs) - np.mean(g1_srs))
    d42 = float(np.mean(g4_srs) - np.mean(g2_srs))
    d32 = float(np.mean(g3_srs) - np.mean(g2_srs))
    d43 = float(np.mean(g4_srs) - np.mean(g3_srs))
    mean_lat = float(np.mean(lats))
    mean_abst = float(np.mean(absts)) if absts else 0.0

    reasons = [
        f"monotonic_ladder={monotonic_cnt}/{len(tasks)}",
        f"mean SR(G4)-SR(G1)={d41:+.2%}, SR(G4)-SR(G2)={d42:+.2%}, SR(G3)-SR(G2)={d32:+.2%}, SR(G4)-SR(G3)={d43:+.2%}",
        f"mean Latency_ms={mean_lat:.1f}ms, mean SafeAbstentionRate={mean_abst:.2%}",
    ]
    if d32 < 0.03 and d43 < 0.03:
        return {"verdict": "HARD_STOP", "reasons": reasons}
    if monotonic_cnt >= 2 and d41 >= 0.15 and d42 >= 0.08 and mean_lat < 100.0 and mean_abst >= 0.80:
        return {"verdict": "PASS", "reasons": reasons}
    return {"verdict": "FIX", "reasons": reasons}


def format_markdown_table(summary: dict[str, dict[str, dict[str, Any]]]) -> str:
    lines = [
        "| Task | Group | Test N | SR | Eff_SR | Survival@30 | PeakHandoffAcc | DecLat (ms) | G2DLat (ms) | TotalLat mean/p95 (ms) | SafeAbstention | Peak VRAM (GB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for task, gm in summary.items():
        for group, m in gm.items():
            sr_s = f"{m['SR'] * 100:.1f}%" if m["SR"] is not None else "-"
            eff_s = f"{m['Effective_SR'] * 100:.1f}%" if m.get("Effective_SR") is not None else "-"
            sv_s = f"{m['Survival_at_30'] * 100:.1f}%" if m["Survival_at_30"] is not None else "-"
            ac_s = f"{m['PeakHandoffAcc']:.2f}" if m["PeakHandoffAcc"] is not None else "-"
            ab_s = f"{m['SafeAbstentionRate'] * 100:.1f}%" if m["SafeAbstentionRate"] is not None else "-"
            dec_l = float(m.get("RouteDecisionLatency_ms", m.get("Latency_ms", 0.0)))
            g2d_l = float(m.get("Grounding2DLatency_ms", 0.0))
            tot_m = float(m.get("mean_route_latency_ms", m.get("Latency_ms", 0.0)))
            tot_p95 = float(m.get("p95_route_latency_ms", m.get("P95Latency_ms", 0.0)))
            lines.append(
                f"| {task} | {group} | {m['n_test']} | {sr_s} | {eff_s} | {sv_s} | {ac_s} | {dec_l:.1f} | {g2d_l:.1f} | {tot_m:.1f}/{tot_p95:.1f} | {ab_s} | {m['max_peak_vram_gb']:.2f} |"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总 episodes.jsonl 定量指标并执行 Gate 1 / Gate 2 判定")
    parser.add_argument("--inputs", type=str, nargs="+", required=True, help="episodes.jsonl 文件或包含它们的目录")
    parser.add_argument("--gate", type=str, default="gate1", choices=["gate1", "gate2"])
    parser.add_argument("--task", type=str, default="handover_block", help="gate1 目标单任务名")
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    records = load_episodes_jsonl(args.inputs)
    summary = compute_group_metrics(records)
    fairness_warnings = check_fairness_invariants(summary)

    if args.gate == "gate1":
        gate_res = evaluate_gate1_stage0(summary.get(args.task, {}))
    else:
        gate_res = evaluate_gate2_stage1(summary)

    print(format_markdown_table(summary))
    print("\n=== Gate Verdict ===")
    print(json.dumps({"gate": args.gate, "fairness_warnings": fairness_warnings, **gate_res}, indent=2, ensure_ascii=False))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {"summary": summary, "fairness_warnings": fairness_warnings, "gate": args.gate, "verdict": gate_res},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
