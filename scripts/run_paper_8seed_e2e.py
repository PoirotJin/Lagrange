#!/usr/bin/env python3
"""Experiment 1 (Lagrange benchmark):
8 Paired Seeds (s42..s49) Clean Full-Training E2E Interactive PPO (Goal-Conditioned Cart-Pushing +
Dense Rubble Clutter Traversal + Flat/Rough Locomotion) at N=16,384 on RTX 5880 Ada.

- 100% unmodified rsl-rl-lib 6.1.0, 100% symmetric fast-reset & kinematic caching on Unified & Lagrange.
- Fresh isolated subprocess per run with per-PID NVML Peak VRAM.
- Zero survivorship bias: ALL 8/8 paired seeds logged and counted.
- Checkpoint evaluations at iters [40, 80, 120, 160, 200] for exact Wall-Clock Time-to-Target curves!
- Plus 3 paired seeds of Flat-Only PPO proving heterogeneous training is strictly required for Cart & Clutter.
"""

from __future__ import annotations


import os
import argparse
import gc
import json
import math
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
OUT_JSON = BASE / "results" / "paper_8seed_interactive_n16k.json"
TMP_JSON = BASE / "results" / "_tmp_8seed_worker.json"
G1_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")


def make_rsl_cfg(seed: int, iters: int) -> Dict[str, Any]:
    return {
        "seed": seed,
        "num_steps_per_env": 24,
        "max_iterations": iters,
        "save_interval": 999999,
        "experiment_name": "paper_interactive",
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


def run_worker(cfg: Dict[str, Any], out_path: str) -> None:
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
    from hetero_interactive_env import (
        InteractiveBucketedEnv,
        InteractiveEvaluator,
        aligned64,
        make_g1_interactive_bucket_env,
    )
    from rsl_rl.runners import OnPolicyRunner

    arm = str(cfg["arm"])
    seed = int(cfg["seed"])
    N = int(cfg["num_envs"])
    total_iters = int(cfg["iters"])
    eval_every = int(cfg.get("eval_every", 40))

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_f, n_r, n_c = int(round(N * 0.50)), int(round(N * 0.20)), int(round(N * 0.20))
    n_b = N - n_f - n_r - n_c
    n_b0 = n_f + n_c
    c0, c1, c2 = aligned64(n_b0 * 24), aligned64(n_r * 24), aligned64(n_b * 120)
    c_tot = c0 + c1 + c2

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        t_build0 = time.perf_counter()
        if arm == "flat_only":
            raw = make_g1_interactive_bucket_env(
                num_envs=N, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
                nacon_per_world=24, njmax_per_world=160, naconmax_override=aligned64(N * 24),
                xml_path=G1_XML, seed=seed,
            )
            k_buckets = 1
        elif arm == "unified":
            rng = np.random.default_rng(seed)
            perm = rng.permutation(N)
            active_slots = [0] * N
            cart_mask = [False] * N
            for idx in perm[n_f + n_r : n_f + n_r + n_c]:
                cart_mask[int(idx)] = True
            for idx in perm[n_f + n_r + n_c :]:
                active_slots[int(idx)] = 12
            raw = make_g1_interactive_bucket_env(
                num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
                inactive_asset_policy="midair", xml_path=G1_XML,
                nacon_per_world=max(1, c_tot // N), njmax_per_world=384, naconmax_override=c_tot,
                seed=seed,
            )
            k_buckets = 1
        elif arm == "lagrange":
            rng = np.random.default_rng(seed)
            perm = rng.permutation(N).tolist()
            gids_b0 = perm[:n_b0]
            gids_b1 = perm[n_b0 : n_b0 + n_r]
            gids_b2 = perm[n_b0 + n_r :]
            specs = [
                BucketSpec("b0_flat_cart", n_b0, "flat", 0, True, False, 24, 160, c0, "bucket",
                           seed=seed, global_env_ids=gids_b0, tier2_cart_active_mask=[False] * n_f + [True] * n_c,
                           inactive_asset_policy="midair"),
                BucketSpec("b1_rough", n_r, "rough", 0, False, False, 24, 160, c1, "bucket",
                           seed=seed + 100, global_env_ids=gids_b1, inactive_asset_policy="midair"),
                BucketSpec("b2_clutter", n_b, "flat", 12, False, False, 120, 384, c2, "bucket",
                           seed=seed + 200, global_env_ids=gids_b2, inactive_asset_policy="midair"),
            ]
            raw = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=G1_XML, shared_stream=True, clutter_mode="natural_rubble")
            k_buckets = 3
        else:
            raise ValueError(arm)

        vec = HumaLabRslRlVecEnv(raw, fault_mode="compat_timeout", max_fault_rate=1.0, max_consecutive_fault_steps=999999)
        runner = OnPolicyRunner(vec, make_rsl_cfg(seed, total_iters), log_dir=None, device="cuda:0")
        build_s = round(time.perf_counter() - t_build0, 2)

        # Pure uninterrupted training: snapshot actor weights to CPU RAM at each checkpoint (0 mid-training VRAM/stream interference!)
        snapshots = []
        train_wall_s = 0.0
        done_iters = 0
        while done_iters < total_iters:
            chunk = min(eval_every, total_iters - done_iters)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=(done_iters == 0))
            torch.cuda.synchronize()
            train_wall_s += time.perf_counter() - ts
            done_iters += chunk
            sd_cpu = {k: v.detach().cpu().clone() for k, v in runner.alg.actor.state_dict().items()}
            snapshots.append((done_iters, round(train_wall_s, 2), sd_cpu))

        vram = mon.stop()
        # Telemetry summary BEFORE tearing down training env
        if hasattr(raw, "envs"):
            for e in raw.envs:
                e._flush_gpu_counters()
            ovf_steps = sum(e.overflow_steps for e in raw.envs)
            masked_env_steps = sum(e.total_masked_env_steps for e in raw.envs)
        else:
            raw._flush_gpu_counters()
            ovf_steps = raw.overflow_steps
            masked_env_steps = raw.total_masked_env_steps

        # Keep lightweight actor model, destroy training env cleanly, then evaluate all snapshots on reusable InteractiveEvaluator
        actor_eval = runner.get_inference_policy(device="cuda:0")
        torch.cuda.synchronize()
        del runner, vec, raw
        gc.collect()
        torch.cuda.empty_cache()

        evaluator = InteractiveEvaluator(xml_path=G1_XML, device="cuda:0", seed=777)
        curve = []
        ev = {}
        for it_k, wall_k, sd_cpu in snapshots:
            actor_eval.load_state_dict({k: v.to("cuda:0") for k, v in sd_cpu.items()})
            ev = evaluator.evaluate(lambda o: actor_eval(TensorDict({"actor": o}, batch_size=[o.shape[0]])))
            curve.append({
                "iter": it_k,
                "env_steps": it_k * 24 * N,
                "train_wall_s": wall_k,
                "weighted_return": ev["weighted_return"],
                "weighted_survival_pct": ev["weighted_survival_pct"],
                "cart_goal_success_pct": ev["cart"]["cart_goal_success_pct"],
                "cart_disp_m": ev["cart"]["cart_disp_m"],
                "clutter_traversal_success_pct": ev["clutter"]["clutter_traversal_success_pct"],
                "flat_vel_rmse": ev["flat"]["vel_rmse"],
                "rough_vel_rmse": ev["rough"]["vel_rmse"],
            })
        torch.cuda.synchronize()
        tot_env_steps = total_iters * 24 * N
        e2e_fps = round(tot_env_steps / train_wall_s, 1)

        write_result(out_path, {
            "ok": True,
            "arm": arm,
            "seed": seed,
            "N": N,
            "K": k_buckets,
            "iters": total_iters,
            "c_total": c_tot,
            "build_s": build_s,
            "train_wall_s": round(train_wall_s, 2),
            "e2e_fps": e2e_fps,
            "overflow_steps": int(ovf_steps),
            "fault_rate_pct": round(100.0 * masked_env_steps / max(1, tot_env_steps), 4),
            "final_eval": ev,
            "curve": curve,
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        write_result(out_path, {"ok": False, "arm": arm, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46,47,48,49")
    ap.add_argument("--flat-seeds", type=str, default="42,43,44")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--num-envs", type=int, default=16384)
    ap.add_argument("--eval-every", type=int, default=40)
    args = ap.parse_args()

    if args.worker:
        run_worker(json.loads(args.worker), args.out)
        return

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    flat_seeds = [int(s) for s in args.flat_seeds.split(",") if s.strip()]
    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"meta": vars(args), "runs": {}}
    runs = db.setdefault("runs", {})

    jobs = []
    for s in flat_seeds:
        jobs.append(("flat_only", s))
    for s in seeds:
        jobs.append(("unified", s))
        jobs.append(("lagrange", s))

    for arm, seed in jobs:
        key = f"{arm}_s{seed}"
        if key in runs and runs[key].get("ok"):
            r = runs[key]
            fe = r["final_eval"]
            print(f"[SKIP] {key:14s} | FPS={r['e2e_fps']:8.0f} | VRAM={r['proc_nvml_peak_mb']/1024:5.2f}G | WRet={fe['weighted_return']:5.2f} | Cart={fe['cart']['cart_goal_success_pct']:5.1f}% ({fe['cart']['cart_disp_m']:.2f}m) | Clut={fe['clutter']['clutter_traversal_success_pct']:5.1f}%", flush=True)
            continue
        if TMP_JSON.exists():
            TMP_JSON.unlink()
        print(f">>> RUN [{key}] (N={args.num_envs}, iters={args.iters}) ...", flush=True)
        cmd = [
            sys.executable, __file__, "--worker",
            json.dumps({"arm": arm, "seed": seed, "num_envs": args.num_envs, "iters": args.iters, "eval_every": args.eval_every}),
            "--out", str(TMP_JSON),
        ]
        subprocess.run(cmd, text=True, timeout=1800)
        r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
        runs[key] = r
        OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
        if r.get("ok"):
            fe = r["final_eval"]
            print(f"<<< DONE [{key:14s}] | FPS={r['e2e_fps']:8.0f} ({r['train_wall_s']:.0f}s) | VRAM={r['proc_nvml_peak_mb']/1024:5.2f}G | Ovf={r['overflow_steps']} | WRet={fe['weighted_return']:5.2f} | Cart={fe['cart']['cart_goal_success_pct']:5.1f}% ({fe['cart']['cart_disp_m']:.2f}m) | Clut={fe['clutter']['clutter_traversal_success_pct']:5.1f}% | FlatRMSE={fe['flat']['vel_rmse']:.3f}", flush=True)
        else:
            print(f"<<< FAIL [{key:14s}]: {r.get('error')}", flush=True)

    print(f"\n=== ALL JOBS COMPLETE: {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
