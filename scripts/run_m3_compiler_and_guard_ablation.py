#!/usr/bin/env python3
"""Milestone 3: Controlled Ablations on RTX 5880 Ada (MJWarp 4.1.0).

Part 1 — Compiler Ablation on the EXACT 12 Pre-Registered Unseen 10/12-Topology Workloads
  from `scripts/run_p0_4_compiler_tight_vram.py`:
    1. `unified`        (K=1)
    2. `per_topo`       (K=M, unmerged)
    3. `greedy_ccd`     (Cost-Aware Greedy using the EXACT same CCD-aware VRAM + FPS cost model)
    4. `dp_no_ccd`      (Exact Pareto-DP with the CCD scratchpad VRAM term removed from the compiler model ONLY)
    5. `pareto_dp_full` (Full CCD-aware Exact Pareto-DP SceneCompiler)

  Reports BOTH offline comparison across all 12 workloads (K, compile_ms, predicted cost/VRAM,
  win/tie/loss) AND real-GPU NVML peak VRAM / dynamic-sinusoidal FPS / OOMs, deduplicating
  identical partitions across arms so every distinct plan is measured once on hardware.
  Paired averages are reported strictly on commonly feasible workloads (zero survivorship bias).

Part 2 — Guard Burst & Non-Monotonic Stress Mini-Table (G1-29DoF 12-box clutter bucket):
    Arms: `static_tight`, `static_peak`, `last_step_only_guard` (pre-fix #11 behavior),
          `cross_step_guard` (post-review MonotonicHighWaterGuard).
    Scenarios:
      1. `burst_in_window`        (transient mid-rollout spike that subsides before step 24)
      2. `non_monotonic`          (high -> low -> high: checks 0 redundant resizes & retained VRAM)
      3. `sustained_over_budget`  (strict max_vram_mb cap: checks refusals, 0 OOMs, ovf bounds)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_p0_4_compiler_tight_vram import (
    C_LAUNCH_FROZEN,
    ETA_FROZEN,
    _bucket_capacities,
    _build_probe_overrides,
    _resolve_g1_xml,
    aligned64,
    build_recipes,
    pre_register_scenarios,
    recipe_capacity,
)

COMPILER_METHODS = ["unified", "per_topo", "greedy_ccd", "dp_no_ccd", "pareto_dp_full"]


def _make_no_ccd_compiler():
    from humalab.scene.compiler import SceneCompiler

    class NoCCDSceneCompiler(SceneCompiler):
        """Identical SceneCompiler except CCD scratchpad VRAM term is forced OFF in planning."""

        def estimate_bucket_vram_mb(
            self,
            num_worlds: int,
            nv: int,
            naconmax: int,
            njmax: int,
            terrain_sig: str = "flat",
            has_convex_props: Optional[bool] = None,
        ) -> float:
            return super().estimate_bucket_vram_mb(
                num_worlds=num_worlds,
                nv=nv,
                naconmax=naconmax,
                njmax=njmax,
                terrain_sig=terrain_sig,
                has_convex_props=False,  # Strip CCD scratchpad term from cost model ONLY
            )

    return NoCCDSceneCompiler(max_tier1_slots=0)


def _spec_dicts_from_plans(recipes, plans) -> List[Dict[str, Any]]:
    out = []
    for idx, p in enumerate(plans):
        tk = "rough" if "rough" in p.signature.terrain_signature else "flat"
        nb = int(p.signature.rigid_prop_slots)
        has_cart = p.signature.articulated_signature != "none"
        gids = list(p.global_env_ids)
        act_slots = [sum(1 for pr in recipes[g].props if pr.__class__.__name__ == "BoxPropSpec") for g in gids]
        cart_mask = [any(pr.__class__.__name__ == "ArticulatedPropSpec" for pr in recipes[g].props) for g in gids]
        nacon_w, njmax_w, naconmax = _bucket_capacities(recipes, gids)
        out.append({
            "name": f"b{idx}_{tk}_s{nb}{'_c' if has_cart else ''}",
            "num_envs": len(gids),
            "terrain_kind": tk,
            "num_tier1_box_slots": max(act_slots),
            "with_tier2_cart": any(cart_mask),
            "nacon_per_world": nacon_w,
            "njmax_per_world": njmax_w,
            "naconmax_override": naconmax,
            "global_env_ids": gids,
            "tier1_active_slots_per_env": act_slots if max(act_slots) > 0 else None,
            "tier2_cart_active_mask": cart_mask if any(cart_mask) else None,
        })
    return out


def _partition_sig(spec_dicts: List[Dict[str, Any]]) -> str:
    key = sorted(
        (sd["terrain_kind"], int(sd["num_envs"]), int(sd["num_tier1_box_slots"]), bool(sd["with_tier2_cart"]), int(sd["naconmax_override"]))
        for sd in spec_dicts
    )
    return hashlib.sha1(json.dumps(key).encode()).hexdigest()[:10]


def _score_plan(recipes, spec_dicts: List[Dict[str, Any]], use_true_ccd: bool = True) -> Tuple[float, float]:
    """Evaluate (pred_cost_world_eq, pred_vram_mb) under the exact SceneCompiler formulas."""
    from humalab.scene.compiler import SceneCompiler

    comp = SceneCompiler(max_tier1_slots=0) if use_true_ccd else _make_no_ccd_compiler()
    total_cost = 0.0
    total_vram = 550.0  # Fixed CUDA/Warp runtime baseline matching pre_register_scenarios
    for sd in spec_dicts:
        n_w = int(sd["num_envs"])
        tk = sd["terrain_kind"]
        nb = int(sd["num_tier1_box_slots"])
        has_cart = bool(sd["with_tier2_cart"])
        nv = comp.humanoid.nv + 6 * nb + (2 if has_cart else 0)
        act_nvs = [
            comp.humanoid.nv
            + 6 * sum(1 for pr in recipes[g].props if pr.__class__.__name__ == "BoxPropSpec")
            + (2 if any(pr.__class__.__name__ == "ArticulatedPropSpec" for pr in recipes[g].props) else 0)
            for g in sd["global_env_ids"]
        ]
        total_cost += comp.estimate_bucket_cost(
            num_worlds=n_w,
            nv=nv,
            terrain_sig=tk,
            per_world_active_nvs=act_nvs,
            inactive_asset_policy="midair",
            inactive_dof_cost_ratio=ETA_FROZEN,
        ) + float(C_LAUNCH_FROZEN)
        has_convex = nb > 0 or has_cart
        total_vram += comp.estimate_bucket_vram_mb(
            num_worlds=n_w,
            nv=nv,
            naconmax=int(sd["naconmax_override"]),
            njmax=int(sd["njmax_per_world"]),
            terrain_sig=tk,
            has_convex_props=has_convex,
        )
    return round(total_cost, 1), round(total_vram, 1)


def compile_method(method: str, recipes, vram_cap_mb: float) -> Tuple[List[Dict[str, Any]], float]:
    from humalab.scene.compiler import SceneCompiler

    N = len(recipes)
    comp = SceneCompiler(max_tier1_slots=0)
    comp_no_ccd = _make_no_ccd_compiler()
    probe_overrides = _build_probe_overrides(recipes)
    eff_vram_budget = max(512.0, vram_cap_mb * 0.94 - 600.0)

    t0 = time.perf_counter()
    if method == "unified":
        gids = list(range(N))
        act_slots = [sum(1 for pr in recipes[g].props if pr.__class__.__name__ == "BoxPropSpec") for g in gids]
        cart_mask = [any(pr.__class__.__name__ == "ArticulatedPropSpec" for pr in recipes[g].props) for g in gids]
        nacon_w, njmax_w, naconmax = _bucket_capacities(recipes, gids)
        sds = [{
            "name": "unified",
            "num_envs": N,
            "terrain_kind": "rough",
            "num_tier1_box_slots": max(act_slots),
            "with_tier2_cart": any(cart_mask),
            "nacon_per_world": nacon_w,
            "njmax_per_world": njmax_w,
            "naconmax_override": naconmax,
            "global_env_ids": gids,
            "tier1_active_slots_per_env": act_slots if max(act_slots) > 0 else None,
            "tier2_cart_active_mask": cart_mask if any(cart_mask) else None,
        }]
    elif method == "per_topo":
        plans = comp.compile(recipes, enable_coalescing=False, probe_overrides=probe_overrides)
        sds = _spec_dicts_from_plans(recipes, plans)
    elif method == "greedy_ccd":
        plans = comp.compile(
            recipes,
            enable_coalescing=True,
            launch_cost_world_eq=C_LAUNCH_FROZEN,
            inactive_asset_policy="midair",
            inactive_dof_cost_ratio=ETA_FROZEN,
            vram_budget_mb=eff_vram_budget,
            probe_overrides=probe_overrides,
            solver="greedy",
        )
        sds = _spec_dicts_from_plans(recipes, plans)
    elif method == "dp_no_ccd":
        plans = comp_no_ccd.compile(
            recipes,
            enable_coalescing=True,
            launch_cost_world_eq=C_LAUNCH_FROZEN,
            inactive_asset_policy="midair",
            inactive_dof_cost_ratio=ETA_FROZEN,
            vram_budget_mb=eff_vram_budget,
            probe_overrides=probe_overrides,
            solver="exact_dp",
        )
        sds = _spec_dicts_from_plans(recipes, plans)
    elif method == "pareto_dp_full":
        plans = comp.compile(
            recipes,
            enable_coalescing=True,
            launch_cost_world_eq=C_LAUNCH_FROZEN,
            inactive_asset_policy="midair",
            inactive_dof_cost_ratio=ETA_FROZEN,
            vram_budget_mb=eff_vram_budget,
            probe_overrides=probe_overrides,
            solver="exact_dp",
        )
        sds = _spec_dicts_from_plans(recipes, plans)
    else:
        raise ValueError(f"Unknown method: {method}")
    compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return sds, compile_ms


def run_compiler_worker(cfg: Dict[str, Any], out_path: str) -> None:
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    xml_path = _resolve_g1_xml()
    mix_name = str(cfg["mix_name"])
    N = int(cfg["num_envs"])
    vram_cap_mb = float(cfg["vram_cap_mb"])
    method = str(cfg["method"])

    recipes = build_recipes(mix_name, N)
    spec_dicts, compile_ms = compile_method(method, recipes, vram_cap_mb)

    mon = ProcessVRAMMonitor(interval_s=0.04)
    mon.start()
    try:
        if len(spec_dicts) == 1:
            sd = spec_dicts[0]
            env = make_g1_29dof_locomotion_env(
                num_envs=sd["num_envs"],
                terrain_kind=sd["terrain_kind"],
                num_tier1_box_slots=sd["num_tier1_box_slots"],
                with_tier2_cart=sd["with_tier2_cart"],
                tier1_active_slots_per_env=sd["tier1_active_slots_per_env"],
                tier2_cart_active_mask=sd["tier2_cart_active_mask"],
                nacon_per_world=sd["nacon_per_world"],
                njmax_per_world=sd["njmax_per_world"],
                naconmax_override=sd["naconmax_override"],
                inactive_asset_policy="midair",
                enable_sim2real=False,
                xml_path=xml_path,
                sync_log=False,
                seed=42,
            )
        else:
            specs = [
                BucketSpec(
                    name=sd["name"],
                    num_envs=sd["num_envs"],
                    terrain_kind=sd["terrain_kind"],
                    num_tier1_box_slots=sd["num_tier1_box_slots"],
                    with_tier2_cart=sd["with_tier2_cart"],
                    enable_sim2real=False,
                    nacon_per_world=sd["nacon_per_world"],
                    njmax_per_world=sd["njmax_per_world"],
                    naconmax_override=sd["naconmax_override"],
                    shared_pool_drop_policy="bucket",
                    seed=42 + i,
                    global_env_ids=sd["global_env_ids"],
                    tier1_active_slots_per_env=sd["tier1_active_slots_per_env"],
                    tier2_cart_active_mask=sd["tier2_cart_active_mask"],
                    inactive_asset_policy="midair",
                )
                for i, sd in enumerate(spec_dicts)
            ]
            env = HumaLabBucketedEnv(specs, device="cuda:0", xml_path=xml_path, shared_stream=True, sync_log=False)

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
        write_result(out_path, {
            "ok": True,
            "oom": False,
            "fits_vram_cap": peak_mb <= vram_cap_mb,
            "K": len(spec_dicts),
            "compile_ms": compile_ms,
            "median_fps": round(statistics.median(fps_list), 1),
            "peak_vram_gb": round(peak_mb / 1024.0, 2),
            "proc_nvml_gb": round(float(vram["proc_nvml_peak_mb"]) / 1024.0, 2),
            "vram_cap_gb": round(vram_cap_mb / 1024.0, 1),
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        is_oom = "out of memory" in str(exc).lower()
        write_result(out_path, {
            "ok": False,
            "oom": is_oom,
            "fits_vram_cap": False,
            "K": len(spec_dicts),
            "compile_ms": compile_ms,
            "error": f"{type(exc).__name__}: {exc}",
            **vram,
        })


def run_compiler_ablation(tmp_p: Path) -> Dict[str, Any]:
    scenarios = pre_register_scenarios()
    offline: Dict[str, Any] = {}
    gpu: Dict[str, Any] = {}

    for mix_name, N, cap_mb in scenarios:
        ckey = f"{mix_name}_N{N}_cap{int(cap_mb // 1024)}G"
        recipes = build_recipes(mix_name, N)
        offline[ckey] = {}
        gpu[ckey] = {}
        sig_cache: Dict[str, Dict[str, Any]] = {}
        print(f"\n=== [COMPILER] {ckey} ===", flush=True)

        for m in COMPILER_METHODS:
            sds, comp_ms = compile_method(m, recipes, cap_mb)
            psig = _partition_sig(sds)
            cost_true, vram_true_mb = _score_plan(recipes, sds, use_true_ccd=True)
            _, vram_noccd_mb = _score_plan(recipes, sds, use_true_ccd=False)
            offline[ckey][m] = {
                "K": len(sds),
                "partition_sig": psig,
                "compile_ms": comp_ms,
                "pred_cost_world_eq": cost_true,
                "pred_vram_true_ccd_gb": round(vram_true_mb / 1024.0, 2),
                "pred_vram_no_ccd_gb": round(vram_noccd_mb / 1024.0, 2),
                "pred_fits_cap_true_ccd": vram_true_mb <= cap_mb,
                "buckets": [(sd["name"], sd["num_envs"]) for sd in sds],
            }

            if psig in sig_cache:
                r = dict(sig_cache[psig])
                r["reused_identical_partition"] = True
                r["compile_ms"] = comp_ms
            else:
                if tmp_p.exists():
                    tmp_p.unlink()
                cmd = [
                    sys.executable, __file__,
                    "--compiler-worker", json.dumps({"mix_name": mix_name, "num_envs": N, "vram_cap_mb": cap_mb, "method": m}),
                    "--out", str(tmp_p),
                ]
                subprocess.run(cmd, text=True, timeout=240)
                r = json.loads(tmp_p.read_text()) if tmp_p.exists() else {"ok": False, "oom": False, "fits_vram_cap": False, "error": "crash"}
                r["reused_identical_partition"] = False
                sig_cache[psig] = r

            gpu[ckey][m] = r
            print(
                f"  [{m:14s}] K={len(sds):2d} sig={psig} comp={comp_ms:5.2f}ms "
                f"predV={vram_true_mb/1024:.2f}G ok={r.get('ok')} fits={r.get('fits_vram_cap')} "
                f"oom={r.get('oom')} FPS={r.get('median_fps')} realV={r.get('peak_vram_gb')}G "
                f"{'(cached)' if r.get('reused_identical_partition') else ''}",
                flush=True,
            )

    # Summarize offline & GPU results + paired averages on commonly feasible workloads
    summary_offline: Dict[str, Any] = {}
    summary_gpu: Dict[str, Any] = {}
    for m in COMPILER_METHODS:
        off_fits = sum(1 for c in offline.values() if c[m]["pred_fits_cap_true_ccd"])
        summary_offline[m] = {
            "pred_feasible_true_ccd": f"{off_fits}/{len(offline)}",
            "mean_K": round(statistics.mean(c[m]["K"] for c in offline.values()), 2),
            "mean_compile_ms": round(statistics.mean(c[m]["compile_ms"] for c in offline.values()), 2),
            "mean_pred_cost": round(statistics.mean(c[m]["pred_cost_world_eq"] for c in offline.values()), 1),
            "mean_pred_vram_true_ccd_gb": round(statistics.mean(c[m]["pred_vram_true_ccd_gb"] for c in offline.values()), 2),
        }
        g_fits = sum(1 for c in gpu.values() if c[m].get("ok") and c[m].get("fits_vram_cap"))
        g_oom = sum(1 for c in gpu.values() if c[m].get("oom"))
        ok_fps = [float(c[m]["median_fps"]) for c in gpu.values() if c[m].get("ok")]
        ok_vram = [float(c[m]["peak_vram_gb"]) for c in gpu.values() if c[m].get("ok")]
        summary_gpu[m] = {
            "feasible": f"{g_fits}/{len(gpu)}",
            "feasible_count": g_fits,
            "oom_count": g_oom,
            "mean_fps_ok": round(statistics.mean(ok_fps), 1) if ok_fps else None,
            "mean_vram_ok_gb": round(statistics.mean(ok_vram), 2) if ok_vram else None,
        }

    # Win/Tie/Loss of pareto_dp_full vs greedy_ccd and dp_no_ccd
    def _wtl(ref_m: str) -> Dict[str, Any]:
        off_w = off_t = off_l = 0
        gpu_w = gpu_t = gpu_l = 0
        paired_keys = []
        dp_fps_p, ref_fps_p, dp_v_p, ref_v_p = [], [], [], []
        for ck in offline:
            odp, orf = offline[ck]["pareto_dp_full"], offline[ck][ref_m]
            if odp["pred_cost_world_eq"] < orf["pred_cost_world_eq"] - 1e-3:
                off_w += 1
            elif odp["pred_cost_world_eq"] > orf["pred_cost_world_eq"] + 1e-3:
                off_l += 1
            else:
                off_t += 1

            gdp, grf = gpu[ck]["pareto_dp_full"], gpu[ck][ref_m]
            dp_f = gdp.get("ok") and gdp.get("fits_vram_cap")
            rf_f = grf.get("ok") and grf.get("fits_vram_cap")
            if dp_f and rf_f:
                paired_keys.append(ck)
                dp_fps_p.append(float(gdp["median_fps"]))
                ref_fps_p.append(float(grf["median_fps"]))
                dp_v_p.append(float(gdp["peak_vram_gb"]))
                ref_v_p.append(float(grf["peak_vram_gb"]))
                if odp["partition_sig"] == orf["partition_sig"]:
                    gpu_t += 1
                elif float(gdp["median_fps"]) > float(grf["median_fps"]):
                    gpu_w += 1
                elif float(gdp["median_fps"]) < float(grf["median_fps"]):
                    gpu_l += 1
                else:
                    gpu_t += 1
            elif dp_f and not rf_f:
                gpu_w += 1
            elif rf_f and not dp_f:
                gpu_l += 1
            else:
                gpu_t += 1
        return {
            "offline_cost_wtl": f"{off_w}/{off_t}/{off_l}",
            "gpu_feas_fps_wtl": f"{gpu_w}/{gpu_t}/{gpu_l}",
            "commonly_feasible_n": len(paired_keys),
            "paired_mean_fps_dp": round(statistics.mean(dp_fps_p), 1) if dp_fps_p else None,
            "paired_mean_fps_ref": round(statistics.mean(ref_fps_p), 1) if ref_fps_p else None,
            "paired_mean_vram_dp_gb": round(statistics.mean(dp_v_p), 2) if dp_v_p else None,
            "paired_mean_vram_ref_gb": round(statistics.mean(ref_v_p), 2) if ref_v_p else None,
            "identical_partitions": sum(1 for ck in offline if offline[ck]["pareto_dp_full"]["partition_sig"] == offline[ck][ref_m]["partition_sig"]),
        }

    return {
        "scenarios": [{"mix": m, "N": n, "cap_gb": int(c // 1024)} for m, n, c in scenarios],
        "offline": offline,
        "gpu": gpu,
        "summary_offline": summary_offline,
        "summary_gpu": summary_gpu,
        "pareto_dp_vs_greedy_ccd": _wtl("greedy_ccd"),
        "pareto_dp_vs_dp_no_ccd": _wtl("dp_no_ccd"),
    }


def _sample_proc_vram_mb() -> float:
    import os
    import torch
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        pid = os.getpid()
        for pr in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
            if int(pr.pid) == pid and pr.usedGpuMemory:
                return round(float(pr.usedGpuMemory) / (1024.0 ** 2), 1)
    except Exception:
        pass
    return round(float(torch.cuda.memory_reserved(0)) / (1024.0 ** 2), 1)


def run_guard_ablation() -> Dict[str, Any]:
    """Part 2: Guard Burst & Non-Monotonic Stress Mini-Table on G1-29DoF 12-box clutter."""
    warnings.filterwarnings("ignore")
    import torch
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.core.bucketed_env import BucketSpec
    from lagrange.tasks.g1_interactive import InteractiveBucketedEnv, aligned64

    xml_path = _resolve_g1_xml()
    N = 1024
    steps_per_iter = 24
    results: Dict[str, Any] = {}

    def _run_case(scenario: str, arm: str) -> Dict[str, Any]:
        torch.manual_seed(42)
        init_nj = 512 if arm == "static_peak" else 128
        init_pw = 160 if arm == "static_peak" else 24
        specs = [
            BucketSpec(
                "b_clutter", N, "flat", 12, False, False, init_pw, init_nj,
                aligned64(N * init_pw), "bucket", seed=42,
                tier1_active_slots_per_env=[12] * N, inactive_asset_policy="midair",
            )
        ]
        raw = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=xml_path, shared_stream=True, clutter_mode="natural_rubble")
        b = raw.envs[0]
        raw.reset(seed=42)
        torch.cuda.synchronize()
        base_vram_mb = _sample_proc_vram_mb()

        max_vram_mb = (base_vram_mb + 10.0) if scenario == "sustained_over_budget" else None
        guard = None
        if arm in ("cross_step_guard", "last_step_only_guard"):
            guard = MonotonicHighWaterGuard(
                raw,
                bucket_names=["b_clutter"],
                fill_threshold=0.90,
                growth_factor=1.50,
                max_nacon_per_world=224,
                max_njmax=512,
                max_resizes_per_bucket=6,
                max_vram_mb=max_vram_mb,
                vram_headroom_mb=256.0,
            )

        if scenario == "burst_in_window":
            n_iters = 6
        elif scenario == "non_monotonic":
            n_iters = 9
        else:
            n_iters = 6

        env_phase = torch.linspace(0.0, 6.2831853, N, device="cuda:0").unsqueeze(1)
        dof_phase = torch.linspace(0.0, 3.1415926, 29, device="cuda:0").unsqueeze(0)
        high_acts = [1.2 * torch.sin(0.35 * k + env_phase + dof_phase) for k in range(steps_per_iter)]
        low_act = torch.zeros((N, 29), device="cuda:0")

        prev_ovf = 0
        total_ovf_steps = 0
        low_phase_vram_mb: List[float] = []
        iter_log = []

        for it in range(1, n_iters + 1):
            if scenario == "non_monotonic":
                if it == 4:
                    b._tier1_active_slots_t.fill_(2)
                    raw.reset(seed=42 + it)
                elif it == 7:
                    b._tier1_active_slots_t.fill_(12)
                    raw.reset(seed=42 + it)

            for s in range(steps_per_iter):
                if scenario == "burst_in_window":
                    # Transient spike ONLY during iter 2 steps 0..7, calm afterwards
                    is_burst = (it == 2 and s < 8)
                    act = high_acts[s] if is_burst else low_act
                elif scenario == "non_monotonic":
                    act = low_act if (4 <= it <= 6) else high_acts[s]
                else:
                    act = high_acts[s]

                # For last_step_only_guard, simulate pre-fix #11 bug by resetting peak counters right before final step
                if arm == "last_step_only_guard" and s == steps_per_iter - 1:
                    b._flush_gpu_counters()
                    b.reset_contact_peaks()

                raw.step(act)

            b._flush_gpu_counters()
            _, _, ovf_tot = b.get_contact_peaks_and_overflow()
            new_ovf = max(0, int(ovf_tot) - prev_ovf)
            prev_ovf = int(ovf_tot)
            total_ovf_steps += new_ovf

            vram_now = _sample_proc_vram_mb()
            if scenario == "non_monotonic" and 4 <= it <= 6:
                low_phase_vram_mb.append(vram_now)

            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(iteration=it)

            iter_log.append({
                "iter": it,
                "new_ovf_steps": new_ovf,
                "naconmax": int(b.naconmax),
                "njmax": int(b.njmax),
                "proc_vram_mb": vram_now,
            })

        gs = guard.audit_summary() if guard is not None else {"total_resizes": 0, "total_refused": 0, "total_resize_ms": 0.0, "events": []}
        tot_steps = n_iters * steps_per_iter
        out = {
            "scenario": scenario,
            "arm": arm,
            "N": N,
            "iters": n_iters,
            "total_steps": tot_steps,
            "total_ovf_steps": total_ovf_steps,
            "ovf_step_pct": round(100.0 * total_ovf_steps / max(1, tot_steps), 2),
            "upper_bound_ovf_transitions": int(total_ovf_steps * N),
            "total_transitions": int(tot_steps * N),
            "total_resizes": int(gs["total_resizes"]),
            "total_resize_ms": round(float(gs["total_resize_ms"]), 2),
            "total_refused": int(gs["total_refused"]),
            "final_naconmax": int(b.naconmax),
            "final_njmax": int(b.njmax),
            "base_vram_mb": base_vram_mb,
            "low_phase_mean_vram_mb": round(statistics.mean(low_phase_vram_mb), 1) if low_phase_vram_mb else None,
            "oom": False,
            "iter_log": iter_log,
        }
        del raw, b
        torch.cuda.empty_cache()
        print(
            f"  [GUARD {scenario:22s} | {arm:20s}] res={out['total_resizes']} ref={out['total_refused']} "
            f"ovf={out['total_ovf_steps']:3d}/{tot_steps} ({out['ovf_step_pct']:5.1f}%) "
            f"nj={init_nj}->{out['final_njmax']} vLow={out['low_phase_mean_vram_mb']}",
            flush=True,
        )
        return out

    for sc in ("burst_in_window", "non_monotonic", "sustained_over_budget"):
        results[sc] = {}
        print(f"\n=== [GUARD] {sc} ===", flush=True)
        for arm in ("static_tight", "static_peak", "last_step_only_guard", "cross_step_guard"):
            try:
                results[sc][arm] = _run_case(sc, arm)
            except Exception as exc:
                results[sc][arm] = {"ok": False, "oom": "out of memory" in str(exc).lower(), "error": f"{type(exc).__name__}: {exc}"}
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "compiler", "guard"], default="all")
    ap.add_argument("--compiler-worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--out-json", type=str, default="./outputs/m3_compiler_and_guard_ablation.json")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.compiler_worker:
        run_compiler_worker(json.loads(args.compiler_worker), args.out)
        return

    from humalab.eval.metrics import collect_provenance

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={"benchmark": "m3_compiler_and_guard_ablation", "part": args.part},
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / "_tmp_m3_compiler_worker.json"

    payload: Dict[str, Any] = {"provenance": prov}
    if args.part in ("all", "compiler"):
        payload["compiler_ablation"] = run_compiler_ablation(tmp_p)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.part in ("all", "guard"):
        payload["guard_ablation"] = run_guard_ablation()
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
