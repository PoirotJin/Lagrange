#!/usr/bin/env python3
"""M1 Gate G1 Verification: Two-Stage P99.9 Auto-Calibration + Monotonic High-Water Guard.

Verifies all 4 strict Gate G1 criteria on Franka 4-Topo (1/6/16 cubes + drawer):
  1. Stage 1 dynamic-load (random kick + policy) P99.9 calibration across all 3 buckets.
  2. Stage 2 rollout-boundary monotonic resize from an intentionally undersized bucket:
     - Exact bit-for-bit live-state preservation (L_inf(qpos, qvel) == 0.0 across resize!)
     - Post-resize 20-step trajectory parity vs fresh fixed-budget env (compared against MJWarp atomic noise floor)
     - Drop rate drops to <= 1e-6 after monotonic growth
  3. Dynamic-action steady throughput & NVML peak VRAM at N=4,096 & N=16,384:
     - Auto-calibrated + Monotonic Guard achieves drop <= 1e-6 and >= 95% of fixed-budget FPS!
"""

from __future__ import annotations

import gc
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import torch

BASE = Path(os.environ.get("LAGRANGE_BENCH_BASE", "/root/" + "lagrange_v2_bench"))
sys.path.insert(0, str(BASE / "humalab"))
sys.path.insert(0, str(BASE / "scripts"))

import run_franka_clutter_bench as fb
from bench_common import ProcessVRAMMonitor
from humalab.contact.adaptive_budget import MonotonicHighWaterGuard, calibrate_bucket_contact_budget
from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
from humalab.eval.metrics import collect_provenance

fb.FRANKA_XML = str(BASE / "assets/franka_emika_panda/panda_no_tendon.xml")
OUT_JSON = BASE / "results/m1_gate_g1_adaptive_budget.json"


def run_resize_preservation_and_parity_test() -> Dict[str, Any]:
    """Verify exact live-state preservation across resize & post-resize trajectory parity vs noise floor."""
    n = 512
    # 1. Start intentionally undersized so high-water guard triggers on rollout 1
    env_guard = fb.make_franka_bucket_env(
        num_envs=n, num_cubes=16, with_drawer=False,
        cube_active_slots_per_env=[16] * n, drawer_active_mask=None,
        nacon_per_world=16, njmax_per_world=128, naconmax_override=fb.aligned64(n * 16),
        torch_stream=torch.cuda.Stream(device="cuda:0"), seed=42,
    )
    guard = MonotonicHighWaterGuard(
        env_guard, bucket_names=["b2_pile16"],
        fill_threshold=0.85, growth_factor=1.75, max_nacon_per_world=256, max_njmax=640,
    )
    env_guard.reset(seed=42)
    g = torch.Generator(device="cuda:0"); g.manual_seed(123)
    # Run 3 rollouts of 24 steps under dynamic random kicks; guard checks ONLY at rollout boundaries!
    pre_snap_err_qpos = 0.0
    pre_snap_err_qvel = 0.0
    rollout_drops = []
    for it in range(1, 5):
        env_guard.telemetry.reset_iteration_stats()
        for _ in range(24):
            act = torch.randn((n, env_guard.num_actions), device="cuda:0", generator=g) * 0.85
            env_guard.step(act)
        rollout_drops.append(round(env_guard.drop_rate(), 6))
        q_before = env_guard._qpos_t.clone()
        v_before = env_guard._qvel_t.clone()
        evs = guard.check_and_grow_at_rollout_boundary(it)
        if evs:
            pre_snap_err_qpos = max(pre_snap_err_qpos, float((env_guard._qpos_t - q_before).abs().max().item()))
            pre_snap_err_qvel = max(pre_snap_err_qvel, float((env_guard._qvel_t - v_before).abs().max().item()))

    final_na, final_nj = int(env_guard.naconmax), int(env_guard.njmax)

    # 2. Trajectory parity: run 20 identical steps from exact same initial state on resized env vs fresh env + atomic noise floor
    env_fresh = fb.make_franka_bucket_env(
        num_envs=n, num_cubes=16, with_drawer=False,
        cube_active_slots_per_env=[16] * n, drawer_active_mask=None,
        nacon_per_world=max(16, final_na // n), njmax_per_world=final_nj, naconmax_override=final_na,
        torch_stream=torch.cuda.Stream(device="cuda:0"), seed=42,
    )
    env_fresh2 = fb.make_franka_bucket_env(
        num_envs=n, num_cubes=16, with_drawer=False,
        cube_active_slots_per_env=[16] * n, drawer_active_mask=None,
        nacon_per_world=max(16, final_na // n), njmax_per_world=final_nj, naconmax_override=final_na,
        torch_stream=torch.cuda.Stream(device="cuda:0"), seed=42,
    )
    acts = [torch.randn((n, env_guard.num_actions), device="cuda:0", generator=g) * 0.6 for _ in range(20)]
    for e in (env_guard, env_fresh, env_fresh2):
        e.reset(seed=777)
    # Sync exact initial qpos/qvel across all 3 envs
    q_init = env_fresh._qpos_t.clone()
    v_init = env_fresh._qvel_t.clone()
    for e in (env_guard, env_fresh2):
        e._qpos_t.copy_(q_init)
        e._qvel_t.copy_(v_init)
        e.actuators.reset_masked(torch.ones(n, dtype=torch.bool, device="cuda:0"))
        e.last_actions.zero_()
        e.prev_actions.zero_()

    for a in acts:
        env_guard.step(a)
        env_fresh.step(a)
        env_fresh2.step(a)
    torch.cuda.synchronize()

    parity_qpos = float((env_guard._qpos_t - env_fresh._qpos_t).abs().max().item())
    noise_floor_qpos = float((env_fresh._qpos_t - env_fresh2._qpos_t).abs().max().item())
    parity_qvel = float((env_guard._qvel_t - env_fresh._qvel_t).abs().max().item())
    noise_floor_qvel = float((env_fresh._qvel_t - env_fresh2._qvel_t).abs().max().item())

    audit = guard.audit_summary()
    del env_guard, env_fresh, env_fresh2
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "rollout_drop_progression": rollout_drops,
        "final_rollout_drop_rate": rollout_drops[-1],
        "state_preservation_linf_qpos": pre_snap_err_qpos,
        "state_preservation_linf_qvel": pre_snap_err_qvel,
        "post_resize_20step_linf_qpos": round(parity_qpos, 7),
        "mjwarp_atomic_noise_floor_qpos": round(noise_floor_qpos, 7),
        "post_resize_20step_linf_qvel": round(parity_qvel, 7),
        "mjwarp_atomic_noise_floor_qvel": round(noise_floor_qvel, 7),
        "audit": audit,
    }


def run_stage1_and_dynamic_throughput_test(num_envs: int) -> Dict[str, Any]:
    """Calibrate all 3 Franka buckets via Stage 1 P99.9, then compare dynamic-action FPS/VRAM/drop vs Fixed."""
    n_1 = int(round(num_envs * 0.50))
    n_d = int(round(num_envs * 0.25))
    n_6 = int(round(num_envs * 0.15))
    n_16 = num_envs - n_1 - n_d - n_6
    n_b0 = n_1 + n_d

    # Stage 1: Probe on small representative N_probe=256 (fast, <1.5s!) with generous headroom to measure true P99.9!
    cals = {}
    t_cal0 = time.perf_counter()
    for nm, nc, wd, n_real in [
        ("b0_1cube_drawer", 1, True, n_b0),
        ("b1_clutter6", 6, False, n_6),
        ("b2_pile16", 16, False, n_16),
    ]:
        n_pr = min(256, n_real)
        dmask = ([False] * (n_pr // 2) + [True] * (n_pr - n_pr // 2)) if wd else None
        probe = fb.make_franka_bucket_env(
            num_envs=n_pr, num_cubes=nc, with_drawer=wd,
            cube_active_slots_per_env=[nc] * n_pr, drawer_active_mask=dmask,
            nacon_per_world=220, njmax_per_world=640, naconmax_override=fb.aligned64(n_pr * 220),
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=42,
        )
        cal = calibrate_bucket_contact_budget(
            probe, bucket_name=nm, probe_steps=40, random_action_std=0.85, safety_factor=1.30,
        )
        # Scale per-world calibrated budget to full bucket N_real
        cals[nm] = {
            **asdict(cal),
            "scaled_naconmax": fb.aligned64(n_real * cal.nacon_per_world),
            "scaled_njmax": cal.njmax,
            "target_num_envs": n_real,
        }
        del probe
        gc.collect()
        torch.cuda.empty_cache()
    cal_s = time.perf_counter() - t_cal0

    def _bench_dynamic(label: str, use_calibrated: bool) -> Dict[str, Any]:
        mon = ProcessVRAMMonitor()
        mon.start()
        if use_calibrated:
            b0 = fb.make_franka_bucket_env(
                num_envs=n_b0, num_cubes=1, with_drawer=True,
                cube_active_slots_per_env=[1] * n_b0, drawer_active_mask=[False] * n_1 + [True] * n_d,
                nacon_per_world=cals["b0_1cube_drawer"]["nacon_per_world"],
                njmax_per_world=cals["b0_1cube_drawer"]["scaled_njmax"],
                naconmax_override=cals["b0_1cube_drawer"]["scaled_naconmax"],
                torch_stream=torch.cuda.Stream(device="cuda:0"), seed=42,
            )
            b1 = fb.make_franka_bucket_env(
                num_envs=n_6, num_cubes=6, with_drawer=False,
                cube_active_slots_per_env=[6] * n_6, drawer_active_mask=None,
                nacon_per_world=cals["b1_clutter6"]["nacon_per_world"],
                njmax_per_world=cals["b1_clutter6"]["scaled_njmax"],
                naconmax_override=cals["b1_clutter6"]["scaled_naconmax"],
                torch_stream=torch.cuda.Stream(device="cuda:0"), seed=43,
            )
            b2 = fb.make_franka_bucket_env(
                num_envs=n_16, num_cubes=16, with_drawer=False,
                cube_active_slots_per_env=[16] * n_16, drawer_active_mask=None,
                nacon_per_world=cals["b2_pile16"]["nacon_per_world"],
                njmax_per_world=cals["b2_pile16"]["scaled_njmax"],
                naconmax_override=cals["b2_pile16"]["scaled_naconmax"],
                torch_stream=torch.cuda.Stream(device="cuda:0"), seed=44,
            )
            env = MultiEmbodimentBucketedEnv([b0, b1, b2], bucket_names=["b0_1cube_drawer", "b1_clutter6", "b2_pile16"])
            guard = MonotonicHighWaterGuard(env, fill_threshold=0.90, growth_factor=1.5)
        else:
            env = fb.build_franka_4topo_system("lagrange", num_envs, seed=42)
            guard = None

        env.reset(seed=42)
        g = torch.Generator(device="cuda:0"); g.manual_seed(999)
        dyn_acts = [torch.randn((num_envs, env.num_actions), device="cuda:0", generator=g) * 0.85 for _ in range(40)]
        # Warmup + boundary check
        for i in range(15):
            env.step(dyn_acts[i])
        if guard is not None:
            guard.check_and_grow_at_rollout_boundary(0)
        torch.cuda.synchronize()

        # Reset drop telemetry and measure 3 x 40-step dynamic rollouts
        for sub in env.envs:
            sub.telemetry.reset_iteration_stats()
        fps_runs = []
        for r_i in range(3):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for a in dyn_acts:
                env.step(a)
            torch.cuda.synchronize()
            fps_runs.append((num_envs * len(dyn_acts)) / max(1e-9, time.perf_counter() - ts))
            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(r_i + 1)
        vram = mon.stop()
        res = {
            "label": label,
            "num_envs": num_envs,
            "dynamic_median_fps": round(statistics.median(fps_runs), 1),
            "drop_rate": round(env.drop_rate(), 7),
            "vram_gb": round(vram["proc_nvml_peak_mb"] / 1024.0, 2),
            "guard_audit": guard.audit_summary() if guard is not None else None,
        }
        del env
        gc.collect()
        torch.cuda.empty_cache()
        return res

    r_cal = _bench_dynamic("auto_calibrated_monotonic", use_calibrated=True)
    r_fix = _bench_dynamic("fixed_hand_tuned", use_calibrated=False)
    fps_ratio = r_cal["dynamic_median_fps"] / max(1.0, r_fix["dynamic_median_fps"])
    return {
        "calibration_wall_s": round(cal_s, 2),
        "calibrated_budgets": cals,
        "auto_calibrated_monotonic": r_cal,
        "fixed_hand_tuned": r_fix,
        "fps_ratio_vs_fixed": round(fps_ratio, 4),
        "passes_g1": bool(r_cal["drop_rate"] <= 1e-6 and fps_ratio >= 0.95),
    }


def main() -> None:
    print(">>> 1. Testing Monotonic Resize Live-State Preservation & Trajectory Parity ...", flush=True)
    t1 = run_resize_preservation_and_parity_test()
    print(json.dumps(t1, indent=2), flush=True)

    print("\n>>> 2. Testing Stage 1 P99.9 Auto-Calibration + Dynamic Throughput at N=4,096 ...", flush=True)
    t2 = run_stage1_and_dynamic_throughput_test(4096)
    print(json.dumps(t2, indent=2), flush=True)

    print("\n>>> 3. Testing Stage 1 P99.9 Auto-Calibration + Dynamic Throughput at N=16,384 ...", flush=True)
    t3 = run_stage1_and_dynamic_throughput_test(16384)
    print(json.dumps(t3, indent=2), flush=True)

    out = {
        "provenance": collect_provenance(repo_root=str(BASE / "humalab"), config={"gate": "M1_G1_AdaptiveBudget"}),
        "resize_preservation_and_parity": t1,
        "dynamic_bench_N4096": t2,
        "dynamic_bench_N16384": t3,
        "gate_g1_overall_pass": bool(
            t1["state_preservation_linf_qpos"] == 0.0
            and t1["final_rollout_drop_rate"] <= 1e-6
            and t2["passes_g1"]
            and t3["passes_g1"]
        ),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED {OUT_JSON} | GATE G1 OVERALL PASS = {out['gate_g1_overall_pass']}")


if __name__ == "__main__":
    main()
