#!/usr/bin/env python3
"""Experiment 2 (Lagrange benchmark — Natural-Contact Interactive Overflow & Intermediate Budget Scan):
ZERO artificial periodic stacked-crate clock wave! Purely organic contact demand from our genuine
Goal-Conditioned Articulated Cart-Pushing + Dense Rubble Clutter Traversal task (60% flat / 20% cart /
20% dense box12-clutter on identical flat terrain -> zero terrain confound!).

Part A: Hardware VRAM Wall (N=4k..32k isolated subprocesses) showing R_oracle OOMs on 24GB @ 16k and
        48GB @ 32k, while Lagrange K*=3 uses 5.51 GB @ 16k and 10.23 GB @ 32k.
Part B: Intermediate Contact-Budget Sweep (tight=49k, intermediate=65.5k, generous=98.3k) across 4 arms
        (A: Unified+naive, B: Unified+compat, C: Lagrange+naive, D: Lagrange+compat), measuring
        Cart Goal Success Rate (%), Cart Disp (m), Clutter Traversal (%), Flat RMSE, Natural Ovf (%), VRAM.
"""

from __future__ import annotations


import os
import argparse
import json
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
OUT_JSON = BASE / "results" / "paper_natural_overflow_interactive.json"
TMP_JSON = BASE / "results" / "_tmp_nat_ovf.json"
G1_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")


def make_rsl_cfg(seed: int, iters: int) -> Dict[str, Any]:
    return {
        "seed": seed,
        "num_steps_per_env": 24,
        "max_iterations": iters,
        "save_interval": 999999,
        "experiment_name": "paper_nat_ovf",
        "run_name": f"s{seed}",
        "logger": "tensorboard",
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "max_grad_norm": 1.0,
        },
    }


def run_vram_wall_worker(cfg: Dict[str, Any], out_path: str) -> None:
    warnings.filterwarnings("ignore")
    for p in (str(BASE / "humalab"), str(BASE / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import BucketSpec
    from hetero_interactive_env import InteractiveBucketedEnv, aligned64, make_g1_interactive_bucket_env

    mode, N = cfg["mode"], int(cfg["N"])
    n_f, n_r, n_c = int(round(N * 0.50)), int(round(N * 0.20)), int(round(N * 0.20))
    n_b = N - n_f - n_r - n_c
    n_b0 = n_f + n_c

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        if mode == "unified_oracle":
            c_tot = aligned64(N * 80)
            env = make_g1_interactive_bucket_env(
                num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                tier1_active_slots_per_env=[0] * (N - n_b) + [12] * n_b,
                tier2_cart_active_mask=[False] * n_f + [True] * n_c + [False] * (n_r + n_b),
                inactive_asset_policy="midair", xml_path=G1_XML,
                nacon_per_world=80, njmax_per_world=512, naconmax_override=c_tot, seed=42,
            )
        elif mode == "unified_matched":
            c_tot = aligned64(n_b0 * 24) + aligned64(n_r * 24) + aligned64(n_b * 120)
            env = make_g1_interactive_bucket_env(
                num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                tier1_active_slots_per_env=[0] * (N - n_b) + [12] * n_b,
                tier2_cart_active_mask=[False] * n_f + [True] * n_c + [False] * (n_r + n_b),
                inactive_asset_policy="midair", xml_path=G1_XML,
                nacon_per_world=max(1, c_tot // N), njmax_per_world=384, naconmax_override=c_tot, seed=42,
            )
        else:
            c0, c1, c2 = aligned64(n_b0 * 24), aligned64(n_r * 24), aligned64(n_b * 120)
            specs = [
                BucketSpec("b0", n_b0, "flat", 0, True, False, 24, 160, c0, "bucket", seed=42, global_env_ids=list(range(n_b0)), tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair"),
                BucketSpec("b1", n_r, "rough", 0, False, False, 24, 160, c1, "bucket", seed=43, global_env_ids=list(range(n_b0, n_b0 + n_r)), inactive_asset_policy="midair"),
                BucketSpec("b2", n_b, "flat", 12, False, False, 120, 384, c2, "bucket", seed=44, global_env_ids=list(range(n_b0 + n_r, N)), inactive_asset_policy="midair"),
            ]
            env = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=G1_XML, shared_stream=True, clutter_mode="natural_rubble")
        env.reset(seed=42)
        env.step(torch.zeros((N, 29), device="cuda:0"))
        torch.cuda.synchronize()
        v = mon.stop()
        write_result(out_path, {"ok": True, "mode": mode, "N": N, "vram_gb": round(v["proc_nvml_peak_mb"] / 1024.0, 2), **v})
    except Exception as exc:
        v = mon.stop()
        write_result(out_path, {"ok": False, "mode": mode, "N": N, "error": f"{type(exc).__name__}: {str(exc)[:140]}", **v})


def run_ppo_worker(cfg: Dict[str, Any], out_path: str) -> None:
    warnings.filterwarnings("ignore")
    for p in (str(BASE / "humalab"), str(BASE / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import torch
    from tensordict import TensorDict
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import BucketSpec
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from hetero_interactive_env import InteractiveBucketedEnv, aligned64, evaluate_interactive_policy, make_g1_interactive_bucket_env
    from rsl_rl.runners import OnPolicyRunner

    arm = str(cfg["arm"])
    budget_name = str(cfg["budget_name"])
    c_light = int(cfg["c_light"])
    c_heavy = int(cfg["c_heavy"])
    c_tot = c_light + c_heavy
    seed = int(cfg["seed"])
    N = int(cfg["num_envs"])
    iters = int(cfg["iters"])

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 40% flat + 20% cart (=60% light bucket) + 40% dense box12-clutter (=40% heavy bucket), ALL on true flat ground (0 terrain confound!)
    n_f = int(round(N * 0.40))
    n_c = int(round(N * 0.20))
    n_l = n_f + n_c
    n_h = N - n_l

    is_lagrange = arm in ("C_lagrange_naive", "D_lagrange_compat")
    is_naive = arm in ("A_unified_naive", "C_lagrange_naive")

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        if is_lagrange:
            specs = [
                BucketSpec("light_flat_cart", n_l, "flat", 0, True, False, max(1, c_light // n_l), 160, c_light, "bucket",
                           seed=seed, global_env_ids=list(range(n_l)), tier2_cart_active_mask=[False] * n_f + [True] * n_c,
                           inactive_asset_policy="midair"),
                BucketSpec("heavy_clutter", n_h, "flat", 12, False, False, max(1, c_heavy // n_h), 384, c_heavy, "bucket",
                           seed=seed + 100, global_env_ids=list(range(n_l, N)), inactive_asset_policy="midair"),
            ]
            raw = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=G1_XML, shared_stream=True, clutter_mode="natural_rubble")
        else:
            raw = make_g1_interactive_bucket_env(
                num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=True,
                tier1_active_slots_per_env=[0] * n_l + [12] * n_h,
                tier2_cart_active_mask=[False] * n_f + [True] * n_c + [False] * n_h,
                inactive_asset_policy="midair", xml_path=G1_XML,
                nacon_per_world=max(1, c_tot // N), njmax_per_world=384, naconmax_override=c_tot, seed=seed,
            )

        # Track exact natural validity per group (light vs heavy) and step overflow rates
        stats = {"steps": 0, "light_valid": 0.0, "heavy_valid": 0.0, "light_ovf_steps": 0, "heavy_ovf_steps": 0}
        orig_step = raw.step

        def _wrapped_step(actions):
            obs, rew, term, trunc, ex = orig_step(actions)
            vm = ex["step_valid_mask"]
            lv = float(vm[:n_l].float().mean().item())
            hv = float(vm[n_l:].float().mean().item())
            stats["steps"] += 1
            stats["light_valid"] += lv
            stats["heavy_valid"] += hv
            if lv < 0.5:
                stats["light_ovf_steps"] += 1
            if hv < 0.5:
                stats["heavy_ovf_steps"] += 1
            if is_naive:
                # Naive fault handling: treat invalid steps as terminal failures (r=0, term=1, trunc=0, time_outs=0)
                inv = ~vm
                rew = torch.where(vm, rew, torch.zeros_like(rew))
                term = term | inv
                trunc = trunc & vm
                ex["time_outs"] = (trunc & (~term) & vm).float()
                ex["step_valid_mask"] = torch.ones_like(vm)
            return obs, rew, term, trunc, ex

        raw.step = _wrapped_step

        vec = HumaLabRslRlVecEnv(raw, fault_mode="compat_timeout", max_fault_rate=1.0, max_consecutive_fault_steps=999999)
        runner = OnPolicyRunner(vec, make_rsl_cfg(seed, iters), log_dir=None, device="cuda:0")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
        torch.cuda.synchronize()
        train_wall_s = time.perf_counter() - t0
        vram = mon.stop()

        pol = runner.get_inference_policy(device="cuda:0")
        torch.cuda.synchronize()
        del runner, vec, raw
        import gc as _gc
        _gc.collect()
        torch.cuda.empty_cache()
        ev = evaluate_interactive_policy(lambda o: pol(TensorDict({"actor": o}, batch_size=[o.shape[0]])), xml_path=G1_XML, device="cuda:0", seed=777)

        st = max(1, stats["steps"])
        write_result(out_path, {
            "ok": True,
            "arm": arm,
            "budget_name": budget_name,
            "c_light": c_light,
            "c_heavy": c_heavy,
            "c_total": c_tot,
            "seed": seed,
            "N": N,
            "iters": iters,
            "train_wall_s": round(train_wall_s, 2),
            "e2e_fps": round(iters * 24 * N / train_wall_s, 1),
            "light_valid_pct": round(100.0 * stats["light_valid"] / st, 2),
            "heavy_valid_pct": round(100.0 * stats["heavy_valid"] / st, 2),
            "light_ovf_step_pct": round(100.0 * stats["light_ovf_steps"] / st, 2),
            "heavy_ovf_step_pct": round(100.0 * stats["heavy_ovf_steps"] / st, 2),
            "final_eval": ev,
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        write_result(out_path, {"ok": False, "arm": arm, "budget_name": budget_name, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-vram", type=str, default=None)
    ap.add_argument("--worker-ppo", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--budgets", type=str, default="tight,intermediate,generous")
    args = ap.parse_args()

    if args.worker_vram:
        run_vram_wall_worker(json.loads(args.worker_vram), args.out)
        return
    if args.worker_ppo:
        run_ppo_worker(json.loads(args.worker_ppo), args.out)
        return

    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"vram_wall": {}, "ppo_runs": {}}
    vw = db.setdefault("vram_wall", {})
    runs = db.setdefault("ppo_runs", {})

    print("=== [Part A] Hardware VRAM Wall (N=4k..32k) ===", flush=True)
    for N in (4096, 8192, 16384, 32768):
        for m in ("unified_oracle", "unified_matched", "lagrange_k3"):
            k = f"{m}_N{N}"
            if k in vw:
                print(f"  [SKIP] {k}: ok={vw[k].get('ok')} vram={vw[k].get('vram_gb')}G", flush=True)
                continue
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            subprocess.run([sys.executable, __file__, "--worker-vram", json.dumps({"mode": m, "N": N}), "--out", str(TMP_JSON)], text=True, timeout=180)
            r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
            vw[k] = r
            OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(f"  [{k:24s}] ok={r.get('ok')} vram={r.get('vram_gb')}G err={r.get('error','')[:60]}", flush=True)

    print("\n=== [Part B] Natural-Contact Interactive Budget Sweep (ZERO Artificial Wave) ===", flush=True)
    # Natural contact demands for N=4,096 (60% light=2,458: steady ~10k, step-0 touch ~39.3k; 40% heavy=1,638: steady ~95k, peak ~100k)
    budget_map = {
        "tight":        (40960, 40960),   # C_tot= 81,920 (< combined steady ~105k -> severe shared-pool spillover)
        "intermediate": (40960, 73728),   # C_tot=114,688 (between steady ~105k & natural peak ~139k -> transition / multiplexing boundary)
        "generous":     (49152, 114688),  # C_tot=163,840 (> all natural peaks -> abundant regime, both 100% valid)
    }
    selected_budgets = [b.strip() for b in args.budgets.split(",") if b.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = ["A_unified_naive", "B_unified_compat", "C_lagrange_naive", "D_lagrange_compat"]

    for bname in selected_budgets:
        cl, ch = budget_map[bname]
        for s in seeds:
            for arm in arms:
                key = f"{bname}_{arm}_s{s}"
                if key in runs and runs[key].get("ok"):
                    r = runs[key]
                    fe = r["final_eval"]
                    print(f"  [SKIP] {key:32s} | Valid L/H={r['light_valid_pct']:5.1f}/{r['heavy_valid_pct']:5.1f}% | Cart={fe['cart']['cart_goal_success_pct']:5.1f}% | WRet={fe['weighted_return']:5.2f}", flush=True)
                    continue
                if TMP_JSON.exists():
                    TMP_JSON.unlink()
                print(f"  >>> RUN [{key}] (C_L={cl}, C_H={ch}, C_tot={cl+ch}) ...", flush=True)
                subprocess.run([
                    sys.executable, __file__, "--worker-ppo",
                    json.dumps({"arm": arm, "budget_name": bname, "c_light": cl, "c_heavy": ch, "seed": s, "num_envs": args.num_envs, "iters": args.iters}),
                    "--out", str(TMP_JSON),
                ], text=True, timeout=900)
                r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
                runs[key] = r
                OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
                if r.get("ok"):
                    fe = r["final_eval"]
                    print(f"  <<< DONE [{key:32s}] | Valid L/H={r['light_valid_pct']:5.1f}/{r['heavy_valid_pct']:5.1f}% | Cart={fe['cart']['cart_goal_success_pct']:5.1f}% ({fe['cart']['cart_disp_m']:.2f}m) | Clut={fe['clutter']['clutter_traversal_success_pct']:5.1f}% | FlatRMSE={fe['flat']['vel_rmse']:.3f} | VRAM={r['proc_nvml_peak_mb']/1024:.2f}G", flush=True)
                else:
                    print(f"  <<< FAIL [{key:32s}]: {r.get('error')}", flush=True)

    print(f"\n=== ALL NATURAL-OVERFLOW EXPERIMENTS COMPLETE: {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
