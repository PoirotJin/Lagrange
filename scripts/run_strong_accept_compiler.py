#!/usr/bin/env python3
"""Strong-Accept Compiler Evaluation Suite:
  1. Single-session <30s Joint 2-Parameter Calibration (eta_midair, c_launch) on RTX 5880 Ada
  2. Isolated-Subprocess 4-Topo Ablation (N=4k, 16k, 32k, 65k) with per-PID ProcessVRAMMonitor
  3. Isolated-Subprocess 8-Topo (N=4k, 16k) & 10-Topo (N=4k) Exact Pareto DP + Top-2 Tie-Break
     + Full Oracle K Sweep + Empirical vs Theoretical Regret Bound (2*eps / (1-eps))

Each timed repeat executes `env.reset() -> 5 warmup -> 25 timed steps` (upright grounded
locomotion + settled prop contacts) so repeat-to-repeat variance is <3% without artificial
synchronized zero-action mass-fall reset storms.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
HUMALAB_ROOT = BASE / "humalab"
SCRIPTS_DIR = BASE / "scripts"
for p in (str(HUMALAB_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT_JSON = BASE / "results" / "strong_accept_compiler_rtx5880.json"
WORK_TMP = BASE / "results" / "_compiler_worker_tmp.json"
G1_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")


def _is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return any(k in s for k in ("out of memory", "oom", "bad_alloc", "memory allocation", "cudaerror"))


def build_recipes(workload: str, num_envs: int):
    from humalab.scene.recipe import (
        ArticulatedPropSpec,
        BoxPropSpec,
        EnvAssetRecipe,
        FlatTerrainSpec,
        RoughHeightfieldSpec,
    )

    if workload == "topo4":
        n_box = max(1, int(round(num_envs * 0.10)))
        n_cart = max(1, int(round(num_envs * 0.10)))
        n_rough = max(1, int(round(num_envs * 0.20)))
        n_flat = num_envs - n_box - n_cart - n_rough
        specs = [
            ("flat", 0, False, n_flat),
            ("rough", 0, False, n_rough),
            ("flat", 0, True, n_cart),
            ("flat", 12, False, n_box),
        ]
    elif workload == "topo8":
        fracs = [
            ("flat", 0, False, 0.25),
            ("flat", 2, False, 0.125),
            ("flat", 4, False, 0.125),
            ("flat", 8, False, 0.125),
            ("flat", 12, False, 0.125),
            ("flat", 0, True, 0.0625),
            ("rough", 0, False, 0.125),
            ("rough", 4, False, 0.0625),
        ]
        specs = []
        used = 0
        for idx, (tk, nb, hc, fr) in enumerate(fracs):
            c = num_envs - used if idx == len(fracs) - 1 else max(1, int(round(num_envs * fr)))
            used += c
            specs.append((tk, nb, hc, c))
    elif workload == "topo10":
        fracs = [
            ("flat", 0, False, 0.20),
            ("flat", 1, False, 0.10),
            ("flat", 2, False, 0.10),
            ("flat", 4, False, 0.10),
            ("flat", 6, False, 0.08),
            ("flat", 8, False, 0.08),
            ("flat", 12, False, 0.09),
            ("flat", 0, True, 0.0625),
            ("rough", 0, False, 0.125),
            ("rough", 4, False, 0.0625),
        ]
        specs = []
        used = 0
        for idx, (tk, nb, hc, fr) in enumerate(fracs):
            c = num_envs - used if idx == len(fracs) - 1 else max(1, int(round(num_envs * fr)))
            used += c
            specs.append((tk, nb, hc, c))
    else:
        raise ValueError(f"Unknown workload: {workload}")

    recipes = []
    eid = 0
    for tk, nb, hc, cnt in specs:
        terr = FlatTerrainSpec() if tk == "flat" else RoughHeightfieldSpec()
        props = [BoxPropSpec(half_extents=(0.18, 0.18, 0.18), mass_kg=2.0) for _ in range(nb)]
        if hc:
            props.append(ArticulatedPropSpec(asset_id="push_cart", dof=2, num_bodies=3, num_geoms=6))
        props_t = tuple(props)
        for _ in range(cnt):
            recipes.append(EnvAssetRecipe(env_id=eid, terrain=terr, props=props_t))
            eid += 1
    return recipes


def build_unified_spec(workload: str, num_envs: int, recipes):
    from humalab.core.bucketed_env import BucketSpec

    max_boxes = max(sum(1 for p in r.props if p.kind == "box") for r in recipes)
    has_cart = any(any(p.kind == "articulated" for p in r.props) for r in recipes)
    has_rough = any(r.terrain.kind == "rough_hfield" for r in recipes)

    active_slots = [sum(1 for p in r.props if p.kind == "box") for r in recipes]
    cart_mask = [any(p.kind == "articulated" for p in r.props) for r in recipes] if has_cart else None

    nacon_total = 0.0
    for r in recipes:
        nb = sum(1 for p in r.props if p.kind == "box")
        hc = any(p.kind == "articulated" for p in r.props)
        if nb >= 8:
            nacon_total += 96.0
        elif nb >= 4:
            nacon_total += 56.0
        elif nb >= 1 or hc:
            nacon_total += 36.0
        else:
            nacon_total += 32.0
    c_tot = max(64, int(math.ceil(nacon_total / 64.0)) * 64)
    nacon_pw = max(32, int(math.ceil(c_tot / num_envs)))

    return [
        BucketSpec(
            name="unified_superset",
            num_envs=num_envs,
            terrain_kind="rough" if has_rough else "flat",
            num_tier1_box_slots=max_boxes,
            with_tier2_cart=has_cart,
            enable_sim2real=False,
            nacon_per_world=nacon_pw,
            njmax_per_world=320,
            naconmax_override=c_tot,
            seed=42,
            global_env_ids=list(range(num_envs)),
            tier2_cart_active_mask=cart_mask,
            tier1_active_slots_per_env=active_slots if max_boxes > 0 else None,
            inactive_asset_policy="midair",
        )
    ]


def _bench_env_stationary(env, num_envs: int, warmup: int = 5, steps: int = 25, repeats: int = 3) -> Tuple[List[float], List[float]]:
    """Measure stationary grounded-locomotion step timing with per-repeat reset (<3% variance)."""
    import torch

    actions = torch.zeros((num_envs, 29), device="cuda:0", dtype=torch.float32)
    # One-time CUDA graph / JIT warmup
    env.reset(seed=42)
    for _ in range(warmup):
        env.step(actions)
    torch.cuda.synchronize()

    fps_list: List[float] = []
    ms_list: List[float] = []
    for rep in range(repeats):
        env.reset(seed=100 + rep)
        for _ in range(warmup):
            env.step(actions)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for _ in range(steps):
            env.step(actions)
        torch.cuda.synchronize()
        el = time.perf_counter() - ts
        fps_list.append(num_envs * steps / el)
        ms_list.append(1000.0 * el / steps)
    return fps_list, ms_list


def run_worker_calib_suite(out_path: str) -> None:
    """Single-session <30s joint 2-parameter (eta_midair, c_launch) hardware micro-calibrator."""
    import torch
    from bench_common import write_result
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv

    t_all0 = time.perf_counter()
    probes = [
        {"name": "flat_4k_k1",      "num_envs": 4096,  "k_buckets": 1, "terrain": "flat",  "n_boxes": 0,  "active_boxes": 0},
        {"name": "flat_16k_k1",     "num_envs": 16384, "k_buckets": 1, "terrain": "flat",  "n_boxes": 0,  "active_boxes": 0},
        {"name": "flat_16k_k2",     "num_envs": 16384, "k_buckets": 2, "terrain": "flat",  "n_boxes": 0,  "active_boxes": 0},
        {"name": "flat_16k_k4",     "num_envs": 16384, "k_buckets": 4, "terrain": "flat",  "n_boxes": 0,  "active_boxes": 0},
        {"name": "box12_4k_active", "num_envs": 4096,  "k_buckets": 1, "terrain": "flat",  "n_boxes": 12, "active_boxes": 12},
        {"name": "box12_4k_midair", "num_envs": 4096,  "k_buckets": 1, "terrain": "flat",  "n_boxes": 12, "active_boxes": 0},
        {"name": "rough_4k_k1",     "num_envs": 4096,  "k_buckets": 1, "terrain": "rough", "n_boxes": 0,  "active_boxes": 0},
    ]

    probe_out: Dict[str, Any] = {}
    for pr in probes:
        t0 = time.perf_counter()
        n_envs = pr["num_envs"]
        k = pr["k_buckets"]
        nb_base = n_envs // k
        rem = n_envs % k
        offset = 0
        buckets = []
        for b in range(k):
            nb = nb_base + (1 if b < rem else 0)
            gids = list(range(offset, offset + nb))
            offset += nb
            slots_mask = [pr["active_boxes"]] * nb if (pr["n_boxes"] > 0 and pr["active_boxes"] != pr["n_boxes"]) else None
            nacon_pw = 32 if pr["active_boxes"] == 0 else 96
            buckets.append(
                BucketSpec(
                    name=f"cal_b{b}", num_envs=nb, terrain_kind=pr["terrain"],
                    num_tier1_box_slots=pr["n_boxes"], with_tier2_cart=False, enable_sim2real=False,
                    nacon_per_world=nacon_pw, njmax_per_world=144 if pr["n_boxes"] == 0 else 320,
                    seed=42 + b, global_env_ids=gids, tier1_active_slots_per_env=slots_mask,
                    inactive_asset_policy="midair",
                )
            )
        env = HumaLabBucketedEnv(buckets=buckets, device="cuda:0", xml_path=G1_XML, shared_stream=True, sync_log=False)
        fps_l, ms_l = _bench_env_stationary(env, n_envs, warmup=5, steps=20, repeats=3)
        del env
        gc.collect()
        torch.cuda.empty_cache()
        wall = round(time.perf_counter() - t0, 2)
        probe_out[pr["name"]] = {
            "median_fps": round(statistics.median(fps_l), 1),
            "min_fps": round(min(fps_l), 1),
            "max_fps": round(max(fps_l), 1),
            "median_step_ms": round(statistics.median(ms_l), 4),
            "wall_s": wall,
        }
        print(f"  [calib] {pr['name']:16s}: step_ms={probe_out[pr['name']]['median_step_ms']:7.3f} fps={probe_out[pr['name']]['median_fps']:9.1f} (min={probe_out[pr['name']]['min_fps']:9.1f} max={probe_out[pr['name']]['max_fps']:9.1f}) [{wall}s]", flush=True)

    total_calib_s = round(time.perf_counter() - t_all0, 2)

    # Joint 2-parameter least-squares fit:
    # 1. Per-world slope a (ms/world) from flat_4k_k1 -> flat_16k_k1
    t_4k1 = probe_out["flat_4k_k1"]["median_step_ms"]
    t_16k1 = probe_out["flat_16k_k1"]["median_step_ms"]
    a_ms_per_world = max(1e-6, (t_16k1 - t_4k1) / float(16384 - 4096))

    # 2. Per-bucket fixed overhead b (ms/bucket) via OLS on K in {1, 2, 4} at N=16384
    ks = [1.0, 2.0, 4.0]
    ts = [probe_out[f"flat_16k_k{int(k)}"]["median_step_ms"] for k in ks]
    km = sum(ks) / len(ks)
    tm = sum(ts) / len(ts)
    b_ms_per_bucket = max(0.05, sum((k - km) * (t - tm) for k, t in zip(ks, ts)) / sum((k - km) ** 2 for k in ks))
    c_launch_fit = round(b_ms_per_bucket / a_ms_per_world, 1)

    # 3. Scale- and exponent-invariant midair penalty eta_midair from box12_midair vs box12_active vs flat
    t_act12 = probe_out["box12_4k_active"]["median_step_ms"]
    t_mid12 = probe_out["box12_4k_midair"]["median_step_ms"]
    eta_ratio_raw = (t_mid12 - t_4k1) / max(1e-6, t_act12 - t_4k1)
    eta_fit = round(max(0.10, min(0.98, eta_ratio_raw)), 4)

    # 4. Rough terrain multiplier
    t_rough = probe_out["rough_4k_k1"]["median_step_ms"]
    t_flat_phys = max(1e-6, t_4k1 - b_ms_per_bucket)
    tau_rough_fit = round(max(1.0, (t_rough - b_ms_per_bucket) / t_flat_phys), 3)

    res = {
        "ok": True,
        "total_calib_wall_s": total_calib_s,
        "probes": probe_out,
        "a_ms_per_world": round(a_ms_per_world, 6),
        "b_ms_per_bucket": round(b_ms_per_bucket, 4),
        "fitted_c_launch_world_eq": c_launch_fit,
        "fitted_eta_midair": eta_fit,
        "box12_midair_over_active_step": round(t_mid12 / max(1e-6, t_act12), 4),
        "fitted_tau_rough": tau_rough_fit,
    }
    write_result(out_path, res)


def run_worker_plan(spec_json: str, out_path: str) -> None:
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import HumaLabBucketedEnv
    from humalab.scene.compiler import SceneCompiler

    cfg = json.loads(spec_json)
    workload = str(cfg["workload"])
    num_envs = int(cfg["num_envs"])
    method = str(cfg["method"])
    eta = cfg.get("eta_midair", None)
    c_launch = float(cfg.get("c_launch", 2500.0))
    vram_budget = cfg.get("vram_budget_mb", 42000.0)
    plan_index = int(cfg.get("plan_index", 0))
    warmup = int(cfg.get("warmup", 5))
    steps = int(cfg.get("steps", 25))
    repeats = int(cfg.get("repeats", 3))

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        recipes = build_recipes(workload, num_envs)
        compiler = SceneCompiler()

        t_comp0 = time.perf_counter()
        if method == "unified":
            specs = build_unified_spec(workload, num_envs, recipes)
            compile_ms = (time.perf_counter() - t_comp0) * 1000.0
            pred_cost = None
            pred_vram = None
        elif method == "naive":
            plans = compiler.compile(recipes, enable_coalescing=False)
            compile_ms = (time.perf_counter() - t_comp0) * 1000.0
            specs = compiler.to_bucket_specs(plans, enable_sim2real=False)
            pred_cost = None
            pred_vram = None
        elif method == "greedy_no_eta":
            plans = compiler.compile(
                recipes, enable_coalescing=True, launch_cost_world_eq=c_launch,
                inactive_dof_cost_ratio=0.0, vram_budget_mb=vram_budget, solver="greedy",
            )
            compile_ms = (time.perf_counter() - t_comp0) * 1000.0
            specs = compiler.to_bucket_specs(plans, enable_sim2real=False)
            pred_cost = None
            pred_vram = None
        elif method == "exact_dp":
            top_cands = compiler.compile_top_k(
                recipes, launch_cost_world_eq=c_launch, inactive_dof_cost_ratio=eta,
                vram_budget_mb=vram_budget, top_k=max(2, plan_index + 1), include_single_per_terrain=True,
            )
            compile_ms = (time.perf_counter() - t_comp0) * 1000.0
            idx = min(plan_index, len(top_cands) - 1)
            pred_cost, pred_vram, plans = top_cands[idx]
            specs = compiler.to_bucket_specs(plans, enable_sim2real=False)
        elif method == "force_k":
            k_max = int(cfg["force_k"])
            top_cands = compiler.compile_top_k(
                recipes, launch_cost_world_eq=c_launch, max_buckets=k_max,
                inactive_dof_cost_ratio=eta, vram_budget_mb=vram_budget, top_k=1, include_single_per_terrain=False,
            )
            compile_ms = (time.perf_counter() - t_comp0) * 1000.0
            pred_cost, pred_vram, plans = top_cands[0]
            specs = compiler.to_bucket_specs(plans, enable_sim2real=False)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Keep njmax aligned across pure-flat/rough (144) vs box-clutter (320) just like bench_lagrange
        for s in specs:
            if s.num_tier1_box_slots == 0:
                s.njmax_per_world = min(s.njmax_per_world, 160)
            else:
                s.njmax_per_world = max(s.njmax_per_world, 320)

        bucket_summary = [
            {"name": s.name, "n": s.num_envs, "t": s.terrain_kind, "boxes": s.num_tier1_box_slots, "cart": s.with_tier2_cart}
            for s in specs
        ]

        t0 = time.perf_counter()
        env = HumaLabBucketedEnv(buckets=specs, device="cuda:0", xml_path=G1_XML, shared_stream=True, sync_log=False)
        fps_list, ms_list = _bench_env_stationary(env, num_envs, warmup=warmup, steps=steps, repeats=repeats)
        build_s = round(time.perf_counter() - t0, 2)
        vram = mon.stop()

        res = {
            "ok": True,
            "workload": workload,
            "num_envs": num_envs,
            "method": method,
            "plan_index": plan_index,
            "num_buckets": len(specs),
            "buckets": bucket_summary,
            "compile_ms": round(compile_ms, 2),
            "pred_cost": round(pred_cost, 1) if pred_cost is not None else None,
            "pred_vram_mb": round(pred_vram, 1) if pred_vram is not None else None,
            "median_fps": round(statistics.median(fps_list), 1),
            "min_fps": round(min(fps_list), 1),
            "max_fps": round(max(fps_list), 1),
            "median_step_ms": round(statistics.median(ms_list), 4),
            "build_warmup_s": build_s,
            **vram,
        }
        write_result(out_path, res)
    except Exception as e:
        vram = mon.stop()
        write_result(out_path, {"ok": False, "oom": _is_oom(e), "error": f"{type(e).__name__}: {e}", **vram})


def launch_worker(flag: str, cfg: Optional[Dict[str, Any]], timeout_s: int = 240) -> Dict[str, Any]:
    if WORK_TMP.exists():
        WORK_TMP.unlink()
    cmd = [sys.executable, __file__, flag]
    if cfg is not None:
        cmd.append(json.dumps(cfg))
    cmd += ["--out", str(WORK_TMP)]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        wall = round(time.perf_counter() - t0, 2)
        if WORK_TMP.exists():
            data = json.loads(WORK_TMP.read_text(encoding="utf-8"))
            data["wall_s"] = wall
            return data
        comb = (proc.stdout + "\n" + proc.stderr)[-500:]
        is_oom = any(k in comb.lower() for k in ("out of memory", "oom", "bad_alloc", "cudaerror", "killed"))
        return {"ok": False, "oom": is_oom or proc.returncode in (-9, 137), "error": comb.strip()[-300:], "wall_s": wall}
    except subprocess.TimeoutExpired:
        return {"ok": False, "oom": False, "timeout": True, "error": f"Timeout {timeout_s}s", "wall_s": timeout_s}


def main_orchestrator() -> None:
    results: Dict[str, Any] = {
        "gpu": "NVIDIA RTX 5880 Ada (48 GB)",
        "calibration": {},
        "topo4_ablation": {},
        "topo8_ablation": {},
        "topo10_ablation": {},
    }

    # 1. Single-session <30s Joint 2-Parameter Calibration
    print("\n=== [PART 1] Single-Session <30s Joint 2-Param Calibration ===", flush=True)
    cal = launch_worker("--worker-calib-suite", None, timeout_s=180)
    results["calibration"] = cal
    eta_fit = float(cal["fitted_eta_midair"])
    c_launch_fit = float(cal["fitted_c_launch_world_eq"])
    print(
        f"  >>> CALIBRATED in {cal['total_calib_wall_s']}s: eta_midair={eta_fit}, c_launch={c_launch_fit} world-eq "
        f"(a={cal['a_ms_per_world']} ms/w, b={cal['b_ms_per_bucket']} ms/b, midair/active={cal['box12_midair_over_active_step']})",
        flush=True,
    )
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2. Isolated-Subprocess 4-Topo Compiler Ablation (N=4k, 16k, 32k, 65k)
    print("\n=== [PART 2] 4-Topo Isolated-Subprocess Compiler Ablation ===", flush=True)
    for n_envs in [4096, 16384, 32768, 65536]:
        results["topo4_ablation"][str(n_envs)] = {}
        for method in ["unified", "naive", "greedy_no_eta", "exact_dp"]:
            cfg = {
                "workload": "topo4", "num_envs": n_envs, "method": method,
                "eta_midair": eta_fit, "c_launch": c_launch_fit, "vram_budget_mb": 42000.0,
                "warmup": 5, "steps": 25 if n_envs <= 32768 else 15, "repeats": 3,
            }
            r = launch_worker("--worker-plan", cfg, timeout_s=240)
            results["topo4_ablation"][str(n_envs)][method] = r
            print(
                f"  [topo4 N={n_envs:5d} {method:14s}] ok={r['ok']} oom={r.get('oom')} K={r.get('num_buckets')} "
                f"FPS={r.get('median_fps')} [{r.get('min_fps')}..{r.get('max_fps')}] VRAM={r.get('proc_nvml_peak_mb')}MB comp={r.get('compile_ms')}ms",
                flush=True,
            )
            OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3. 8-Topo (N=4k, 16k) & 10-Topo (N=4k): Exact DP + Top-2 Tie-Break + Oracle K Sweep
    print("\n=== [PART 3] 8-Topo & 10-Topo Exact DP + Top-2 Tie-Break + Oracle Regret ===", flush=True)
    for wl, n_list, k_oracle_list in [
        ("topo8", [4096, 16384], [2, 3, 4, 5, 6, 8]),
        ("topo10", [4096], [2, 3, 4, 5, 6, 8, 10]),
    ]:
        target_dict = results[f"{wl}_ablation"]
        for n_envs in n_list:
            cell: Dict[str, Any] = {"top_candidates": [], "oracle_sweep": {}, "methods": {}}
            for pidx in [0, 1, 2]:
                r = launch_worker(
                    "--worker-plan",
                    {
                        "workload": wl, "num_envs": n_envs, "method": "exact_dp", "plan_index": pidx,
                        "eta_midair": eta_fit, "c_launch": c_launch_fit, "vram_budget_mb": 42000.0,
                        "warmup": 5, "steps": 25, "repeats": 3,
                    },
                )
                cell["top_candidates"].append(r)
                print(f"  [{wl} N={n_envs:5d} DP-rank{pidx}] K={r.get('num_buckets')} pred={r.get('pred_cost')} FPS={r.get('median_fps')} VRAM={r.get('proc_nvml_peak_mb')}MB", flush=True)

            for m in ["unified", "greedy_no_eta", "naive"]:
                r = launch_worker(
                    "--worker-plan",
                    {
                        "workload": wl, "num_envs": n_envs, "method": m,
                        "eta_midair": eta_fit, "c_launch": c_launch_fit, "vram_budget_mb": 42000.0,
                        "warmup": 5, "steps": 25, "repeats": 3,
                    },
                )
                cell["methods"][m] = r
                print(f"  [{wl} N={n_envs:5d} {m:14s}] K={r.get('num_buckets')} FPS={r.get('median_fps')} VRAM={r.get('proc_nvml_peak_mb')}MB", flush=True)

            for k_val in k_oracle_list:
                r = launch_worker(
                    "--worker-plan",
                    {
                        "workload": wl, "num_envs": n_envs, "method": "force_k", "force_k": k_val,
                        "eta_midair": eta_fit, "c_launch": c_launch_fit, "vram_budget_mb": 42000.0,
                        "warmup": 5, "steps": 25, "repeats": 3,
                    },
                )
                cell["oracle_sweep"][f"K{k_val}"] = r
                print(f"  [{wl} N={n_envs:5d} Oracle K={k_val:2d}] pred={r.get('pred_cost')} FPS={r.get('median_fps')} VRAM={r.get('proc_nvml_peak_mb')}MB", flush=True)

            all_ok_fps = [
                r["median_fps"]
                for r in list(cell["oracle_sweep"].values()) + cell["top_candidates"] + list(cell["methods"].values())
                if r.get("ok") and r.get("median_fps")
            ]
            oracle_best_fps = max(all_ok_fps) if all_ok_fps else 1.0
            dp1_fps = cell["top_candidates"][0].get("median_fps", 0.0)
            top2_fps = max(r.get("median_fps", 0.0) for r in cell["top_candidates"][:2] if r.get("ok"))
            top3_fps = max(r.get("median_fps", 0.0) for r in cell["top_candidates"] if r.get("ok"))

            pairs = [
                (r["pred_cost"], r["median_step_ms"])
                for r in cell["oracle_sweep"].values()
                if r.get("ok") and r.get("pred_cost") and r.get("median_step_ms")
            ]
            if pairs:
                scale = sum(ms * pc for pc, ms in pairs) / sum(pc * pc for pc, _ in pairs)
                rel_errs = [abs(scale * pc - ms) / ms for pc, ms in pairs]
                eps_max = max(rel_errs)
                eps_mean = sum(rel_errs) / len(rel_errs)
                bound_pct = 100.0 * (2.0 * eps_max / max(1e-6, 1.0 - eps_max)) if eps_max < 1.0 else 999.0
            else:
                eps_max = eps_mean = bound_pct = None

            cell["summary"] = {
                "oracle_best_fps": oracle_best_fps,
                "dp_top1_fps": dp1_fps,
                "dp_top1_regret_pct": round(100.0 * (oracle_best_fps - dp1_fps) / oracle_best_fps, 2),
                "dp_top2_tiebreak_fps": top2_fps,
                "dp_top2_tiebreak_regret_pct": round(100.0 * (oracle_best_fps - top2_fps) / oracle_best_fps, 2),
                "dp_top2_plus_kmin_regret_pct": round(100.0 * (oracle_best_fps - top3_fps) / oracle_best_fps, 2),
                "tiebreak_overhead_s": round(sum(r.get("build_warmup_s", 0.0) for r in cell["top_candidates"][:2]), 2),
                "model_rel_err_mean_pct": round(100.0 * eps_mean, 2) if eps_mean is not None else None,
                "model_rel_err_max_pct": round(100.0 * eps_max, 2) if eps_max is not None else None,
                "theoretical_regret_bound_pct": round(bound_pct, 2) if bound_pct is not None else None,
            }
            print(f"  >>> [{wl} N={n_envs}] SUMMARY: {json.dumps(cell['summary'])}", flush=True)
            target_dict[str(n_envs)] = cell
            OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n=== ALL COMPILER EXPERIMENTS COMPLETE: {OUT_JSON} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-calib-suite", action="store_true")
    ap.add_argument("--worker-plan", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.worker_calib_suite:
        run_worker_calib_suite(args.out)
    elif args.worker_plan:
        run_worker_plan(args.worker_plan, args.out)
    else:
        main_orchestrator()


if __name__ == "__main__":
    main()
