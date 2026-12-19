#!/usr/bin/env python3
"""Phase-2 P0-1: Wall-Clock & Step-Aligned Learning Curves, Time-to-Threshold,
and Bug-Fixed CPU MuJoCo Referee Audit for A2 (5-seed, N=16k) & B2 (3-seed, N=8k).

Reads verified dirty=False RTX 5880 Ada JSON artifacts:
  - ./outputs/runs/a2_g1_4topo_credible_rtx5880.json
  - ./outputs/runs/b2_ppo_locomotion_long_rtx5880.json
and optionally re-evaluates saved A2 Lagrange checkpoints under B2's bug-fixed
pure-CPU MuJoCo 4.1.0 referee (`still_alive` pre-reset guard, n_envs=8).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci


def interp_time_to_threshold(
    xs: Sequence[float],
    ys: Sequence[float],
    threshold: float,
    x0: float = 0.0,
    y0: float = 0.0,
) -> Optional[float]:
    """First crossing of `threshold` along piecewise-linear (x, y) starting at (x0, y0)."""
    px = [float(x0)] + [float(x) for x in xs]
    py = [float(y0)] + [float(y) for y in ys]
    for i in range(1, len(px)):
        if py[i] >= threshold:
            if py[i - 1] >= threshold:
                return px[i - 1]
            dy = py[i] - py[i - 1]
            if dy <= 1e-12:
                return px[i]
            frac = (threshold - py[i - 1]) / dy
            return px[i - 1] + frac * (px[i] - px[i - 1])
    return None


def interp_at_x(xs: Sequence[float], ys: Sequence[float], target_x: float, x0: float = 0.0, y0: float = 0.0) -> Optional[float]:
    """Piecewise-linear interpolation of y(target_x) inside [x0, xs[-1]]."""
    px = [float(x0)] + [float(x) for x in xs]
    py = [float(y0)] + [float(y) for y in ys]
    if target_x < px[0] or target_x > px[-1]:
        return None
    for i in range(1, len(px)):
        if px[i] >= target_x:
            dx = px[i] - px[i - 1]
            if dx <= 1e-12:
                return py[i]
            frac = (target_x - px[i - 1]) / dx
            return py[i - 1] + frac * (py[i] - py[i - 1])
    return py[-1]


def summarize_study_curves(
    db: Dict[str, Any],
    study_name: str,
    arm_keys: Dict[str, List[str]],
    thresholds: List[Tuple[str, str, float]],
    wall_grid_s: Sequence[float],
    stage1_cal_s: float,
) -> Dict[str, Any]:
    runs = db["runs"]
    out: Dict[str, Any] = {
        "study": study_name,
        "stage1_cal_s": round(stage1_cal_s, 2),
        "step_aligned": {},
        "wall_aligned": {},
        "time_to_threshold": {},
        "per_seed_clutter_trace": {},
    }

    # 1. Step-aligned curves (exact checkpoint iters)
    for arm, keys in arm_keys.items():
        recs = [runs[k] for k in keys if k in runs and runs[k].get("ok")]
        if not recs:
            continue
        iters = [int(pt["iter"]) for pt in recs[0]["curve"]]
        step_rows = []
        for idx, it in enumerate(iters):
            row: Dict[str, Any] = {
                "iter": it,
                "env_steps": int(recs[0]["curve"][idx]["env_steps"]),
                "train_wall_s": iqm_bootstrap_ci([r["curve"][idx]["train_wall_s"] for r in recs]),
            }
            if arm == "lagrange":
                row["cold_wall_s"] = iqm_bootstrap_ci([r["curve"][idx]["train_wall_s"] + stage1_cal_s for r in recs])
            for m in (
                "weighted_return",
                "weighted_survival_pct",
                "cart_goal_success_pct",
                "cart_disp_m",
                "clutter_traversal_success_pct",
            ):
                row[m] = iqm_bootstrap_ci([r["curve"][idx][m] for r in recs])
            step_rows.append(row)
        out["step_aligned"][arm] = step_rows

        # Per-seed clutter progression for transparent variance diagnosis
        out["per_seed_clutter_trace"][arm] = {
            k: [round(float(pt["clutter_traversal_success_pct"]), 1) for pt in runs[k]["curve"]]
            for k in keys
            if k in runs and runs[k].get("ok")
        }

        # 2. Wall-clock-aligned curves (interpolated at common wall_grid_s)
        wall_rows = []
        for t_s in wall_grid_s:
            w_row: Dict[str, Any] = {"wall_s": float(t_s)}
            for m in ("weighted_return", "cart_goal_success_pct", "clutter_traversal_success_pct"):
                vals = []
                vals_cold = []
                for r in recs:
                    xs = [pt["train_wall_s"] for pt in r["curve"]]
                    ys = [pt[m] for pt in r["curve"]]
                    v = interp_at_x(xs, ys, t_s, x0=0.0, y0=0.0)
                    if v is not None:
                        vals.append(v)
                    if arm == "lagrange":
                        xs_c = [pt["train_wall_s"] + stage1_cal_s for pt in r["curve"]]
                        vc = interp_at_x(xs_c, ys, t_s, x0=stage1_cal_s, y0=0.0) if t_s >= stage1_cal_s else 0.0
                        if vc is not None:
                            vals_cold.append(vc)
                if len(vals) == len(recs):
                    w_row[m] = iqm_bootstrap_ci(vals)
                if arm == "lagrange" and len(vals_cold) == len(recs):
                    w_row[f"{m}_cold"] = iqm_bootstrap_ci(vals_cold)
            wall_rows.append(w_row)
        out["wall_aligned"][arm] = wall_rows

    # 3. Time-to-Threshold (both amortized and cold-start including Stage-1 cal)
    for label, metric, thresh in thresholds:
        t_rec: Dict[str, Any] = {"metric": metric, "threshold": thresh}
        for arm, keys in arm_keys.items():
            recs = [runs[k] for k in keys if k in runs and runs[k].get("ok")]
            t_amort: List[float] = []
            t_cold: List[float] = []
            per_seed: Dict[str, Optional[float]] = {}
            for k, r in zip(keys, recs):
                xs = [pt["train_wall_s"] for pt in r["curve"]]
                ys = [pt[metric] for pt in r["curve"]]
                tx = interp_time_to_threshold(xs, ys, thresh, x0=0.0, y0=0.0)
                per_seed[k] = round(tx, 2) if tx is not None else None
                if tx is not None:
                    t_amort.append(tx)
                    t_cold.append(tx + (stage1_cal_s if arm == "lagrange" else 0.0))
            t_rec[arm] = {
                "reached_seeds": len(t_amort),
                "total_seeds": len(recs),
                "per_seed_s": per_seed,
                "amortized_s": iqm_bootstrap_ci(t_amort) if t_amort else None,
                "cold_start_s": iqm_bootstrap_ci(t_cold) if t_cold else None,
            }
        if (
            "lagrange" in t_rec
            and "unified" in t_rec
            and t_rec["lagrange"]["amortized_s"] is not None
            and t_rec["unified"]["amortized_s"] is not None
            and t_rec["lagrange"]["reached_seeds"] == t_rec["lagrange"]["total_seeds"]
            and t_rec["unified"]["reached_seeds"] == t_rec["unified"]["total_seeds"]
        ):
            t_rec["speedup_amortized_iqm"] = round(
                t_rec["unified"]["amortized_s"]["iqm"] / max(1e-6, t_rec["lagrange"]["amortized_s"]["iqm"]), 3
            )
            t_rec["speedup_cold_start_iqm"] = round(
                t_rec["unified"]["cold_start_s"]["iqm"] / max(1e-6, t_rec["lagrange"]["cold_start_s"]["iqm"]), 3
            )
        out["time_to_threshold"][label] = t_rec

    return out


def reeval_a2_checkpoints_fixed_cpu(
    ckpt_dir: Path,
    a2_db: Dict[str, Any],
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    """Re-evaluate saved A2 Lagrange checkpoints under B2's bug-fixed n_envs=8 CPU MuJoCo 4.1.0 referee."""
    import torch
    from run_a2_g1_4topo_credible import _resolve_g1_xml, make_rsl_cfg
    from run_b2_ppo_locomotion_long import eval_g1_4topo_cpu_referee_fixed
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    xml_path = _resolve_g1_xml()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    per_seed: Dict[str, Any] = {}
    for s in seeds:
        cp = ckpt_dir / f"a2_lagrange_g1_4topo_s{s}.pt"
        if not cp.exists():
            continue
        blob = torch.load(cp, map_location=dev, weights_only=False)
        rsl_cfg = blob.get("rsl_cfg") or make_rsl_cfg(s, 200)
        dummy_obs = TensorDict({"actor": torch.zeros((1, 115), device=dev)}, batch_size=[1], device=dev)
        ac_cfg = dict(rsl_cfg["actor"])
        ac_cfg.pop("class_name", None)
        actor = MLPModel(
            obs=dummy_obs,
            obs_groups={"actor": ["actor"]},
            obs_set="actor",
            output_dim=29,
            **ac_cfg,
        ).to(dev)
        actor.load_state_dict({k: v.to(dev) for k, v in blob["actor_state_dict"].items()})
        actor.eval()

        def _pol(td, _a=actor):
            with torch.no_grad():
                return _a(td, stochastic_output=False) if "stochastic_output" in _a.forward.__code__.co_varnames else _a(td)

        fixed_ref = eval_g1_4topo_cpu_referee_fixed(_pol, xml_path=xml_path, cmd_vx=0.65, horizon=250, n_envs=8)
        old_ref = a2_db["runs"].get(f"lagrange_s{s}", {}).get("cpu_mujoco_referee", {})
        per_seed[f"lagrange_s{s}"] = {
            "fixed_n8": fixed_ref,
            "old_n4_summary": {
                "flat_cmd": old_ref.get("flat", {}).get("cmd_achievement_ratio"),
                "rough_cmd": old_ref.get("rough", {}).get("cmd_achievement_ratio"),
                "cart_disp_m": old_ref.get("cart", {}).get("cart_disp_m"),
                "clutter_succ_pct": old_ref.get("clutter", {}).get("clutter_traversal_success_pct"),
            },
        }
        print(
            f"[A2 FIXED CPU REF s{s}] Flat={fixed_ref['flat']['cmd_achievement_ratio']*100:.1f}% "
            f"Rough={fixed_ref['rough']['cmd_achievement_ratio']*100:.1f}% (alive {fixed_ref['rough']['alive_pct']:.0f}%) "
            f"Cart={fixed_ref['cart']['cart_disp_m']:.2f}m ({fixed_ref['cart']['cart_goal_success_pct']:.0f}%) "
            f"Clut={fixed_ref['clutter']['clutter_traversal_success_pct']:.1f}%",
            flush=True,
        )

    recs = [v["fixed_n8"] for v in per_seed.values()]
    summary = {}
    if recs:
        summary = {
            "n_seeds": len(recs),
            "cpu_flat_cmd_ratio": iqm_bootstrap_ci([r["flat"]["cmd_achievement_ratio"] for r in recs]),
            "cpu_rough_cmd_ratio": iqm_bootstrap_ci([r["rough"]["cmd_achievement_ratio"] for r in recs]),
            "cpu_rough_alive_pct": iqm_bootstrap_ci([r["rough"]["alive_pct"] for r in recs]),
            "cpu_cart_disp_m": iqm_bootstrap_ci([r["cart"]["cart_disp_m"] for r in recs]),
            "cpu_cart_success_pct": iqm_bootstrap_ci([r["cart"]["cart_goal_success_pct"] for r in recs]),
            "cpu_clutter_success_pct": iqm_bootstrap_ci([r["clutter"]["clutter_traversal_success_pct"] for r in recs]),
        }
    return {"per_seed": per_seed, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2-json", type=str, default="./outputs/runs/a2_g1_4topo_credible_rtx5880.json")
    ap.add_argument("--b2-json", type=str, default="./outputs/runs/b2_ppo_locomotion_long_rtx5880.json")
    ap.add_argument("--a2-ckpt-dir", type=str, default="./outputs/runs/checkpoints_a2")
    ap.add_argument("--out-json", type=str, default="./outputs/runs/phase2_p0/p0_1_wallclock_analysis_rtx5880.json")
    ap.add_argument("--skip-cpu-reeval", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={"benchmark": "p0_1_wallclock_analysis", "a2_json": args.a2_json, "b2_json": args.b2_json},
        require_clean_git=(not args.allow_dirty),
    )

    a2_db = json.loads(Path(args.a2_json).read_text())
    b2_db = json.loads(Path(args.b2_json).read_text())

    a2_cal_s = float(a2_db.get("stage1_calibration", {}).get("calibration_wall_s", 37.9))
    b2_cal_s = float(b2_db.get("stage1_calibration", {}).get("calibration_wall_s", 37.9))

    a2_summary = summarize_study_curves(
        a2_db,
        study_name="A2_G1_4Topo_N16384_200it_5seed",
        arm_keys={
            "lagrange": [f"lagrange_s{s}" for s in (42, 43, 44, 45, 46)],
            "unified": [f"unified_s{s}" for s in (42, 43, 44, 45, 46)],
            "flat_only": [f"flat_only_s{s}" for s in (42, 43, 44)],
        },
        thresholds=[
            ("wRet>=20", "weighted_return", 20.0),
            ("wRet>=22", "weighted_return", 22.0),
            ("wRet>=24", "weighted_return", 24.0),
            ("Cart>=90%", "cart_goal_success_pct", 90.0),
            ("Clut>=50%", "clutter_traversal_success_pct", 50.0),
        ],
        wall_grid_s=[150.0, 250.0, 350.0, 450.0, 550.0, 590.0],
        stage1_cal_s=a2_cal_s,
    )

    b2_summary = summarize_study_curves(
        b2_db,
        study_name="B2_G1_4Topo_N8192_2000it_3seed",
        arm_keys={
            "lagrange": [f"lagrange_N8192_it2000_s{s}" for s in (42, 43, 44)],
            "unified": [f"unified_N8192_it2000_s{s}" for s in (42, 43, 44)],
        },
        thresholds=[
            ("wRet>=24", "weighted_return", 24.0),
            ("wRet>=26", "weighted_return", 26.0),
            ("Clut>=80%", "clutter_traversal_success_pct", 80.0),
            ("Clut>=90%", "clutter_traversal_success_pct", 90.0),
        ],
        wall_grid_s=[500.0, 1000.0, 1500.0, 2000.0, 3000.0, 4200.0],
        stage1_cal_s=b2_cal_s,
    )

    a2_fixed_cpu = None
    if not args.skip_cpu_reeval and Path(args.a2_ckpt_dir).exists():
        a2_fixed_cpu = reeval_a2_checkpoints_fixed_cpu(Path(args.a2_ckpt_dir), a2_db)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "provenance": prov,
        "a2_wallclock": a2_summary,
        "b2_wallclock": b2_summary,
        "a2_lagrange_fixed_cpu_referee": a2_fixed_cpu,
    }
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n=== P0-1 SAVED: {out_p} ===", flush=True)
    print("A2 Time-to-Threshold:", json.dumps(a2_summary["time_to_threshold"], indent=2), flush=True)
    print("B2 Time-to-Threshold:", json.dumps(b2_summary["time_to_threshold"], indent=2), flush=True)
    if a2_fixed_cpu:
        print("A2 Fixed CPU Referee (n=8):", json.dumps(a2_fixed_cpu["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
