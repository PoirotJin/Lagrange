#!/usr/bin/env python3
"""Phase-2 P0-4: Pre-Registered 12-Scenario Tight-VRAM & Unseen-Distribution SceneCompiler
Benchmark with Dynamic Sinusoidal Actions (RTX 5880 Ada, MJWarp 4.1.0).

Pre-registration rule (fixed deterministically BEFORE GPU execution):
  - 4 unseen 10/12-topology mixtures:
      1) light_cart_skew (10-Topo): 55% flat0, 5% cart, 20% flat clutter, 15% rough0, 5% rough4
      2) rough_heavy     (10-Topo): 30% flat mix, 70% rough mix (35% rough0 + 35% rough box2..12)
      3) heavy_skew      (10-Topo): 20% flat0, 5% cart, 55% flat clutter (25% box12), 20% rough mix
      4) fine_12topo     (12-Topo): 9 flat tiers (box0,cart,1,2,3,4,6,8,12) + 3 rough tiers (0,4,12)
  - 3 realistic GPU VRAM caps: 12 GB (RTX 4070/3060), 16 GB (T4/RTX 4080), 24 GB (L4/RTX 4090).
  - For each (mixture, cap_gb), concurrency N is set deterministically to the largest 2048-aligned
    world count whose theoretical minimum-VRAM unmerged decomposition fits within 88% of cap_gb.
  - Strict dynamic sinusoidal actions (NEVER zero-action!), exact contact-pool conservation across
    all 6 methods (`unified`, `naive_all_split`, `greedy_eta0`, `manual_k3`, `manual_k4`, `exact_dp`),
    isolated subprocess per cell with per-PID + physical-delta NVML VRAM monitoring.
"""

from __future__ import annotations


import os
import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Frozen single-session RTX 5880 Ada 2-parameter calibration (17.4s cold / 0s cached)
ETA_FROZEN = 0.5178
C_LAUNCH_FROZEN = 6978.1

MIXTURES: Dict[str, List[Tuple[str, int, bool, float]]] = {
    "light_cart_skew": [
        ("flat", 0, False, 0.55), ("flat", 0, True, 0.05),
        ("flat", 1, False, 0.04), ("flat", 2, False, 0.04), ("flat", 3, False, 0.03),
        ("flat", 4, False, 0.03), ("flat", 6, False, 0.03), ("flat", 12, False, 0.03),
        ("rough", 0, False, 0.15), ("rough", 4, False, 0.05),
    ],
    "rough_heavy": [
        ("flat", 0, False, 0.15), ("flat", 0, True, 0.05),
        ("flat", 2, False, 0.04), ("flat", 6, False, 0.04), ("flat", 12, False, 0.02),
        ("rough", 0, False, 0.35), ("rough", 2, False, 0.10), ("rough", 4, False, 0.10),
        ("rough", 8, False, 0.08), ("rough", 12, False, 0.07),
    ],
    "heavy_skew": [
        ("flat", 0, False, 0.20), ("flat", 0, True, 0.05),
        ("flat", 1, False, 0.05), ("flat", 2, False, 0.05), ("flat", 4, False, 0.10),
        ("flat", 6, False, 0.10), ("flat", 12, False, 0.25),
        ("rough", 0, False, 0.10), ("rough", 4, False, 0.05), ("rough", 12, False, 0.05),
    ],
    "fine_12topo": [
        ("flat", 0, False, 0.25), ("flat", 0, True, 0.08),
        ("flat", 1, False, 0.05), ("flat", 2, False, 0.05), ("flat", 3, False, 0.05),
        ("flat", 4, False, 0.05), ("flat", 6, False, 0.06), ("flat", 8, False, 0.06), ("flat", 12, False, 0.10),
        ("rough", 0, False, 0.13), ("rough", 4, False, 0.06), ("rough", 12, False, 0.06),
    ],
}


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def _resolve_g1_xml() -> str:
    for p in (
        REPO_ROOT / "assets/unitree_g1/g1_mocap_29dof.xml",
        Path(os.environ.get("LAGRANGE_ASSET_ROOT", "./assets") + "/unitree_g1/g1_mocap_29dof.xml"),
    ):
        if p.exists():
            return str(p)
    raise FileNotFoundError("Could not find g1_mocap_29dof.xml")


def recipe_capacity(nb: int) -> Tuple[int, int]:
    """Identical per-recipe (nacon_per_world, njmax_per_world) conserved across all 6 methods."""
    if nb == 0:
        return (24, 144)
    if nb <= 2:
        return (36, 224)
    if nb <= 4:
        return (48, 288)
    if nb <= 6:
        return (64, 352)
    return (96, 448)


def build_recipes(mix_name: str, N: int):
    from humalab.scene.recipe import (
        ArticulatedPropSpec,
        BoxPropSpec,
        EnvAssetRecipe,
        FlatTerrainSpec,
        RoughHeightfieldSpec,
    )

    weights = MIXTURES[mix_name]
    counts = [int(round(N * w)) for _, _, _, w in weights]
    counts[0] += N - sum(counts)
    recipes = []
    eid = 0
    for (tk, nb, has_cart, _), cnt in zip(weights, counts):
        terr = FlatTerrainSpec() if tk == "flat" else RoughHeightfieldSpec()
        props = []
        if has_cart:
            props.append(ArticulatedPropSpec(asset_id="cart_v1", dof=2))
        for j in range(nb):
            props.append(BoxPropSpec(asset_id=f"box_{j}"))
        props_t = tuple(props)
        for _ in range(cnt):
            recipes.append(EnvAssetRecipe(env_id=eid, terrain=terr, props=props_t))
            eid += 1
    return recipes


def _bucket_capacities(recipes, gids: List[int]) -> Tuple[int, int, int]:
    tot_con = 0
    max_nj = 144
    for g in gids:
        nb = sum(1 for pr in recipes[g].props if pr.__class__.__name__ == "BoxPropSpec")
        c_i, j_i = recipe_capacity(nb)
        tot_con += c_i
        if j_i > max_nj:
            max_nj = j_i
    return max(16, int(round(tot_con / max(1, len(gids))))), max_nj, aligned64(tot_con)


def _build_probe_overrides(recipes) -> Dict[str, Tuple[float, float]]:
    overrides: Dict[str, Tuple[float, float]] = {}
    for r in recipes:
        nb = sum(1 for pr in r.props if pr.__class__.__name__ == "BoxPropSpec")
        arts = [pr for pr in r.props if pr.__class__.__name__ == "ArticulatedPropSpec"]
        if arts:
            art_desc = "|".join(sorted(f"{a.asset_id}:{a.dof}:{a.num_bodies}:{a.num_geoms}" for a in arts))
            art_sig = hashlib.sha1(art_desc.encode()).hexdigest()[:8]
        else:
            art_sig = "none"
        pkey = f"slots={nb}|art={art_sig}"
        if pkey not in overrides:
            c_i, j_i = recipe_capacity(nb)
            overrides[pkey] = (float(c_i), float(j_i))
    return overrides


def pre_register_scenarios() -> List[Tuple[str, int, float]]:
    """Deterministic pre-registration: max 2048-aligned N whose unmerged min VRAM <= 88% of cap."""
    from humalab.scene.compiler import SceneCompiler
    from humalab.scene.recipe import BoxPropSpec

    scenarios: List[Tuple[str, int, float]] = []
    for cap_g in (12, 16, 24):
        for mname in ("light_cart_skew", "rough_heavy", "heavy_skew", "fine_12topo"):
            best_n = 4096
            for n in range(4096, 65536 + 1, 2048):
                recs = build_recipes(mname, n)
                ov = _build_probe_overrides(recs)
                comp = SceneCompiler(max_tier1_slots=0)
                all_p = comp.compile(recs, enable_coalescing=False, probe_overrides=ov)
                mb = 550.0
                for p in all_p:
                    tk = "rough" if "rough" in p.signature.terrain_signature else "flat"
                    tot_con = sum(recipe_capacity(sum(1 for pr in r.props if isinstance(pr, BoxPropSpec)))[0] for r in p.recipes)
                    max_nj = max(recipe_capacity(sum(1 for pr in r.props if isinstance(pr, BoxPropSpec)))[1] for r in p.recipes)
                    na = aligned64(tot_con)
                    hc = p.signature.rigid_prop_slots > 0 or p.signature.articulated_signature != "none"
                    mb += comp.estimate_bucket_vram_mb(p.num_envs, p.signature.nv, na, max_nj, tk, has_convex_props=hc)
                if (mb / 1024.0) <= 0.88 * float(cap_g):
                    best_n = n
                else:
                    break
            scenarios.append((mname, best_n, float(cap_g * 1024)))
    return scenarios


def build_bucket_specs_for_method(method: str, recipes, vram_cap_mb: float) -> List[Dict[str, Any]]:
    from humalab.scene.compiler import SceneCompiler

    N = len(recipes)
    comp = SceneCompiler(max_tier1_slots=0)
    probe_overrides = _build_probe_overrides(recipes)
    # Reserve 600 MB CUDA/Warp runtime context + 6% physical safety margin
    eff_vram_budget = max(512.0, vram_cap_mb * 0.94 - 600.0)

    def _make_sd(name: str, tk: str, gids: List[int]) -> Dict[str, Any]:
        act_slots = [sum(1 for pr in recipes[g].props if pr.__class__.__name__ == "BoxPropSpec") for g in gids]
        cart_mask = [any(pr.__class__.__name__ == "ArticulatedPropSpec" for pr in recipes[g].props) for g in gids]
        max_nb = max(act_slots)
        has_cart = any(cart_mask)
        nacon_w, njmax_w, naconmax = _bucket_capacities(recipes, gids)
        return {
            "name": name,
            "num_envs": len(gids),
            "terrain_kind": tk,
            "num_tier1_box_slots": max_nb,
            "with_tier2_cart": has_cart,
            "nacon_per_world": nacon_w,
            "njmax_per_world": njmax_w,
            "naconmax_override": naconmax,
            "global_env_ids": gids,
            "tier1_active_slots_per_env": act_slots if max_nb > 0 else None,
            "tier2_cart_active_mask": cart_mask if has_cart else None,
        }

    def _from_plans(plans) -> List[Dict[str, Any]]:
        out = []
        for idx, p in enumerate(plans):
            tk = "rough" if "rough" in p.signature.terrain_signature else "flat"
            nb = int(p.signature.rigid_prop_slots)
            has_cart = p.signature.articulated_signature != "none"
            out.append(_make_sd(f"b{idx}_{tk}_s{nb}{'_c' if has_cart else ''}", tk, list(p.global_env_ids)))
        return out

    if method == "unified":
        return [_make_sd("unified", "rough", list(range(N)))]
    if method == "naive_all_split":
        return _from_plans(comp.compile(recipes, enable_coalescing=False, probe_overrides=probe_overrides))
    if method == "manual_k3":
        groups: Dict[str, List[int]] = {"flat_light": [], "rough_all": [], "flat_clutter": []}
        for r in recipes:
            tk = "rough" if r.terrain.__class__.__name__ == "RoughHeightfieldSpec" else "flat"
            nb = sum(1 for pr in r.props if pr.__class__.__name__ == "BoxPropSpec")
            if tk == "rough":
                groups["rough_all"].append(r.env_id)
            elif nb == 0:
                groups["flat_light"].append(r.env_id)
            else:
                groups["flat_clutter"].append(r.env_id)
        return [_make_sd(gn, "rough" if gn == "rough_all" else "flat", gids) for gn, gids in groups.items() if gids]
    if method == "manual_k4":
        groups4: Dict[str, List[int]] = {"flat_light": [], "flat_med": [], "flat_heavy": [], "rough_all": []}
        for r in recipes:
            tk = "rough" if r.terrain.__class__.__name__ == "RoughHeightfieldSpec" else "flat"
            nb = sum(1 for pr in r.props if pr.__class__.__name__ == "BoxPropSpec")
            if tk == "rough":
                groups4["rough_all"].append(r.env_id)
            elif nb == 0:
                groups4["flat_light"].append(r.env_id)
            elif nb <= 4:
                groups4["flat_med"].append(r.env_id)
            else:
                groups4["flat_heavy"].append(r.env_id)
        return [_make_sd(gn, "rough" if gn == "rough_all" else "flat", gids) for gn, gids in groups4.items() if gids]
    if method == "greedy_eta0":
        return _from_plans(
            comp.compile(
                recipes, enable_coalescing=True, launch_cost_world_eq=C_LAUNCH_FROZEN,
                inactive_asset_policy="midair", inactive_dof_cost_ratio=0.0,
                vram_budget_mb=None, probe_overrides=probe_overrides, solver="greedy",
            )
        )
    if method == "exact_dp":
        return _from_plans(
            comp.compile(
                recipes, enable_coalescing=True, launch_cost_world_eq=C_LAUNCH_FROZEN,
                inactive_asset_policy="midair", inactive_dof_cost_ratio=ETA_FROZEN,
                vram_budget_mb=eff_vram_budget, probe_overrides=probe_overrides, solver="exact_dp",
            )
        )
    raise ValueError(method)


def run_worker(cfg: Dict[str, Any], out_path: str) -> None:
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    xml_path = _resolve_g1_xml()
    mix_name = str(cfg["mix_name"])
    N = int(cfg["num_envs"])
    vram_cap_mb = float(cfg["vram_cap_mb"])
    method = str(cfg["method"])

    t_comp0 = time.perf_counter()
    recipes = build_recipes(mix_name, N)
    spec_dicts = build_bucket_specs_for_method(method, recipes, vram_cap_mb)
    compile_ms = round((time.perf_counter() - t_comp0) * 1000.0, 2)

    mon = ProcessVRAMMonitor(interval_s=0.04)
    mon.start()
    try:
        if len(spec_dicts) == 1:
            sd = spec_dicts[0]
            env = make_g1_29dof_locomotion_env(
                num_envs=sd["num_envs"], terrain_kind=sd["terrain_kind"],
                num_tier1_box_slots=sd["num_tier1_box_slots"], with_tier2_cart=sd["with_tier2_cart"],
                tier1_active_slots_per_env=sd["tier1_active_slots_per_env"],
                tier2_cart_active_mask=sd["tier2_cart_active_mask"],
                nacon_per_world=sd["nacon_per_world"], njmax_per_world=sd["njmax_per_world"],
                naconmax_override=sd["naconmax_override"], inactive_asset_policy="midair",
                enable_sim2real=False, xml_path=xml_path, sync_log=False, seed=42,
            )
        else:
            specs = [
                BucketSpec(
                    name=sd["name"], num_envs=sd["num_envs"], terrain_kind=sd["terrain_kind"],
                    num_tier1_box_slots=sd["num_tier1_box_slots"], with_tier2_cart=sd["with_tier2_cart"],
                    enable_sim2real=False, nacon_per_world=sd["nacon_per_world"], njmax_per_world=sd["njmax_per_world"],
                    naconmax_override=sd["naconmax_override"], shared_pool_drop_policy="bucket",
                    seed=42 + i, global_env_ids=sd["global_env_ids"],
                    tier1_active_slots_per_env=sd["tier1_active_slots_per_env"],
                    tier2_cart_active_mask=sd["tier2_cart_active_mask"],
                    inactive_asset_policy="midair",
                )
                for i, sd in enumerate(spec_dicts)
            ]
            env = HumaLabBucketedEnv(specs, device="cuda:0", xml_path=xml_path, shared_stream=True, sync_log=False)

        # STRICT DYNAMIC SINUSOIDAL ACTIONS (never zero-action!)
        env_phase = torch.linspace(0.0, 6.2831853, N, device="cuda:0").unsqueeze(1)
        dof_phase = torch.linspace(0.0, 3.1415926, 29, device="cuda:0").unsqueeze(0)
        act_bank = [0.65 * torch.sin(0.22 * step_k + env_phase + dof_phase) for step_k in range(30)]

        env.reset(seed=42)
        for k in range(15):
            env.step(act_bank[k % len(act_bank)])

        fps_list: List[float] = []
        for _ in range(3):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for k in range(30):
                env.step(act_bank[k])
            torch.cuda.synchronize()
            fps_list.append(N * 30.0 / max(1e-6, time.perf_counter() - ts))

        vram = mon.stop()
        peak_mb = float(vram["effective_peak_mb"])
        fits_cap = peak_mb <= vram_cap_mb
        write_result(out_path, {
            "ok": True,
            "fits_vram_cap": fits_cap,
            "K": len(spec_dicts),
            "compile_ms": compile_ms,
            "median_fps": round(statistics.median(fps_list), 1),
            "peak_vram_gb": round(peak_mb / 1024.0, 2),
            "proc_nvml_gb": round(float(vram["proc_nvml_peak_mb"]) / 1024.0, 2),
            "vram_cap_gb": round(vram_cap_mb / 1024.0, 1),
            "c_total": int(sum(sd["naconmax_override"] for sd in spec_dicts)),
            "buckets": [(sd["name"], sd["num_envs"]) for sd in spec_dicts],
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        write_result(out_path, {
            "ok": False, "fits_vram_cap": False, "K": len(spec_dicts),
            "compile_ms": compile_ms, "error": f"{type(exc).__name__}: {exc}", **vram,
        })


def summarize_cells(cells: Dict[str, Dict[str, Any]], methods: List[str]) -> Dict[str, Any]:
    """Compute feasibility, feasible-best speedup, feasible-only regret, and VRAM across all 12 scenarios."""
    summary: Dict[str, Any] = {}
    # Find best FEASIBLE FPS per scenario
    best_feas_fps: Dict[str, float] = {}
    uni_fps: Dict[str, float] = {}
    for ckey, cell in cells.items():
        feas_fps = [r["median_fps"] for r in cell.values() if r.get("ok") and r.get("fits_vram_cap")]
        best_feas_fps[ckey] = max(feas_fps) if feas_fps else 0.0
        if cell.get("unified", {}).get("ok"):
            uni_fps[ckey] = float(cell["unified"]["median_fps"])

    for m in methods:
        feas = 0
        total = len(cells)
        wins = 0
        regrets = []
        speedups_vs_uni = []
        vrams = []
        ks = []
        compile_ms = []
        for ckey, cell in cells.items():
            r = cell.get(m, {})
            if r.get("ok"):
                vrams.append(float(r["peak_vram_gb"]))
                ks.append(int(r["K"]))
                if "compile_ms" in r:
                    compile_ms.append(float(r["compile_ms"]))
                if ckey in uni_fps and uni_fps[ckey] > 0:
                    speedups_vs_uni.append(float(r["median_fps"]) / uni_fps[ckey])
            if r.get("ok") and r.get("fits_vram_cap"):
                feas += 1
                bf = best_feas_fps[ckey]
                reg = 100.0 * max(0.0, 1.0 - float(r["median_fps"]) / max(1e-6, bf))
                regrets.append(reg)
                if float(r["median_fps"]) >= bf - 1e-6:
                    wins += 1
        summary[m] = {
            "feasible": f"{feas}/{total}",
            "feasible_count": feas,
            "total_scenarios": total,
            "rank1_feasible_wins": wins,
            "mean_regret_on_feasible_pct": round(sum(regrets) / len(regrets), 2) if regrets else None,
            "max_regret_on_feasible_pct": round(max(regrets), 2) if regrets else None,
            "mean_speedup_vs_unified": round(sum(speedups_vs_uni) / len(speedups_vs_uni), 3) if speedups_vs_uni else None,
            "mean_vram_gb": round(sum(vrams) / len(vrams), 2) if vrams else None,
            "k_range": [min(ks), max(ks)] if ks else None,
            "mean_compile_ms": round(sum(compile_ms) / len(compile_ms), 2) if compile_ms else None,
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--out-json", type=str, default="./outputs/runs/phase2_p0/p0_4_compiler_tight_vram_rtx5880.json")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        run_worker(json.loads(args.worker), args.out)
        return

    from humalab.eval.metrics import collect_provenance

    scenarios = pre_register_scenarios()
    methods = ["unified", "naive_all_split", "manual_k3", "manual_k4", "greedy_eta0", "exact_dp"]

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={
            "benchmark": "p0_4_compiler_tight_vram_dynamic",
            "action_mode": "dynamic_sinusoidal_0.65",
            "scenarios": scenarios,
            "methods": methods,
            "calibration_cold_s": 17.4,
            "eta_frozen": ETA_FROZEN,
            "c_launch_frozen": C_LAUNCH_FROZEN,
        },
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / "_tmp_p0_4_worker.json"

    db: Dict[str, Any] = json.loads(out_p.read_text()) if out_p.exists() else {"cells": {}}
    db["provenance"] = prov
    db["pre_registered_scenarios"] = [{"mix": m, "N": n, "cap_gb": int(c // 1024)} for m, n, c in scenarios]
    cells = db.setdefault("cells", {})

    for mix_name, N, cap_mb in scenarios:
        ckey = f"{mix_name}_N{N}_cap{int(cap_mb // 1024)}G"
        cell = cells.setdefault(ckey, {})
        print(f"\n=== P0-4 Scenario: {ckey} ===", flush=True)
        for m in methods:
            if m in cell and ("ok" in cell[m]):
                r = cell[m]
                print(
                    f"  [SKIP] {m:16s} | K={r.get('K')} ok={r.get('ok')} fits={r.get('fits_vram_cap')} "
                    f"FPS={r.get('median_fps')} VRAM={r.get('peak_vram_gb')}G",
                    flush=True,
                )
                continue
            if tmp_p.exists():
                tmp_p.unlink()
            cmd = [
                sys.executable, __file__, "--worker",
                json.dumps({"mix_name": mix_name, "num_envs": N, "vram_cap_mb": cap_mb, "method": m}),
                "--out", str(tmp_p),
            ]
            subprocess.run(cmd, text=True, timeout=240)
            r = json.loads(tmp_p.read_text()) if tmp_p.exists() else {"ok": False, "fits_vram_cap": False, "error": "crash"}
            cell[m] = r
            out_p.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(
                f"  [{m:16s}] K={r.get('K')} ok={r.get('ok')} fits={r.get('fits_vram_cap')} "
                f"FPS={r.get('median_fps')} VRAM={r.get('peak_vram_gb')}G",
                flush=True,
            )

    db["summary"] = summarize_cells(cells, methods)
    db["calibration_amortization"] = {
        "cold_cal_s": 17.4,
        "cached_cal_s": 0.0,
        "amortized_overhead_10min_pct": round(100.0 * 17.4 / 600.0, 2),
        "amortized_overhead_71min_pct": round(100.0 * 17.4 / 4254.0, 2),
    }
    out_p.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== P0-4 12-SCENARIO SUMMARY ===", flush=True)
    print(json.dumps(db["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
