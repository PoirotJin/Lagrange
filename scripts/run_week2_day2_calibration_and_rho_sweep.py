"""Week 2 Day 2: Full 4-Topo Oracle Calibration Training (R) + Rho Contact-Budget Replay Sweep.

Executes on RTX 4090 D (or L4) under MJWarp 4.1.0 + Lagrange Core v1.4.2:
  Phase 1: Train high-capacity Oracle R (4-Topo Shuffled, N=4096, 4x contact headroom, K=4 for exact
           per-topology demand telemetry) for 600 PPO iterations (~59.0M env steps), saving checkpoints
           and stratified deterministic eval metrics at 0%, 10%, 25%, 50%, and 100% progress.
  Phase 2: Record exact per-topology contact (nacon/world) & constraint (nefc/world) distributions
           across all 5 training stages -> calibrate empirical training-wide p99 demand q_c and C_ref.
  Phase 3: Replay saved training checkpoints (10% early fall-heavy, 50% mid, 100% converged) across
           rho in {2.0, 1.25, 1.0, 0.8, 0.6} comparing:
             - Unified_Midair (bucket drop)
             - Unified_Midair (per_world native-bit drop)
             - Bucketed_K4 (bucket drop)
             - Bucketed_K3_Coalesced (bucket drop)
           measuring exact overflow rate, global masked rate, and light-world collateral damage rate!
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.core.sim_env import make_g1_29dof_locomotion_env
from humalab.scene import (
    ArticulatedPropSpec,
    BoxPropSpec,
    EnvAssetRecipe,
    FlatTerrainSpec,
    RoughHeightfieldSpec,
    SceneCompiler,
)
from humalab.train.hetero_ppo import PPOConfig, PPOTrainer


def build_4topo_shuffled_recipes(N: int = 4096, seed: int = 2026) -> Tuple[List[EnvAssetRecipe], List[str]]:
    """Build canonical shuffled 4-Topo workload (60% flat, 20% rough, 10% cart, 10% 12-box)."""
    n_f = int(N * 0.6)
    n_r = int(N * 0.2)
    n_c = int(N * 0.1)
    n_b = N - n_f - n_r - n_c
    raw: List[Tuple[str, Any, Tuple[Any, ...]]] = []
    for _ in range(n_f):
        raw.append(("flat", FlatTerrainSpec(), ()))
    for _ in range(n_r):
        raw.append(("rough", RoughHeightfieldSpec(seed=42), ()))
    for _ in range(n_c):
        raw.append(("cart", FlatTerrainSpec(), (ArticulatedPropSpec(asset_id="cart"),)))
    for _ in range(n_b):
        raw.append(("box12", FlatTerrainSpec(), tuple(BoxPropSpec(asset_id=f"b{k}") for k in range(12))))
    rng = random.Random(seed)
    rng.shuffle(raw)
    recipes = [EnvAssetRecipe(env_id=eid, terrain=t, props=p) for eid, (_, t, p) in enumerate(raw)]
    topo_labels = [lbl for lbl, _, _ in raw]
    return recipes, topo_labels


def build_oracle_r_env(recipes: Sequence[EnvAssetRecipe], seed: int = 42) -> HumaLabBucketedEnv:
    """High-capacity K=4 Oracle R (4x headroom, zero overflow, exact per-topology bucket isolation)."""
    comp = SceneCompiler(max_tier1_slots=2)
    plans = comp.compile(recipes, enable_coalescing=False)
    specs = comp.to_bucket_specs(plans, enable_sim2real=False, shared_pool_drop_policy="bucket", seed=seed)
    # Give generous 4x oracle headroom so R never overflows during calibration
    for sp in specs:
        if sp.num_tier1_box_slots >= 8:
            sp.nacon_per_world = 512
            sp.njmax_per_world = 1024
        else:
            sp.nacon_per_world = 256
            sp.njmax_per_world = 1024
        sp.naconmax_override = sp.nacon_per_world * sp.num_envs
    return HumaLabBucketedEnv(specs, device="cuda:0", shared_stream=True, sync_log=False)


def build_stratified_eval_env(n_per_topo: int = 128, seed: int = 999) -> HumaLabBucketedEnv:
    """Independent high-capacity stratified evaluation environment (128 envs x 4 topologies = 512 envs)."""
    bspecs = [
        BucketSpec("flat", n_per_topo, "flat", 0, False, False, 256, 1024, n_per_topo * 256, seed=seed + 0),
        BucketSpec("rough", n_per_topo, "rough", 0, False, False, 256, 1024, n_per_topo * 256, seed=seed + 1),
        BucketSpec("cart", n_per_topo, "flat", 0, True, False, 256, 1024, n_per_topo * 256, seed=seed + 2),
        BucketSpec("box12", n_per_topo, "flat", 12, False, False, 512, 1024, n_per_topo * 512, seed=seed + 3),
    ]
    return HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)


@torch.no_grad()
def evaluate_policy_stratified(
    eval_env: HumaLabBucketedEnv,
    trainer: PPOTrainer,
    eval_steps: int = 300,
    seed: int = 999,
) -> Dict[str, Any]:
    """Deterministic mean-action evaluation on independent high-capacity stratified evaluator."""
    obs, _ = eval_env.reset(seed=seed)
    N = eval_env.num_envs
    alive_mask = torch.ones(N, dtype=torch.bool, device=obs.device)
    ep_return = torch.zeros(N, dtype=torch.float32, device=obs.device)
    alive_steps = torch.zeros(N, dtype=torch.float32, device=obs.device)
    vel_sq_err = torch.zeros(N, dtype=torch.float32, device=obs.device)
    vel_steps = torch.zeros(N, dtype=torch.float32, device=obs.device)

    for _ in range(eval_steps):
        act = trainer.policy.act_deterministic(obs)
        obs, rew, term, trunc, ex = eval_env.step(act)
        # Compute velocity tracking error from live sub-envs before next step
        v_errs = []
        for sub_e in eval_env.envs:
            err = torch.sum((sub_e.root_lin_vel_b[:, :2] - sub_e.commands[:, :2]) ** 2, dim=-1)
            v_errs.append(err)
        v_err_all = eval_env._merge_bucket_tensors(v_errs)

        ep_return += torch.where(alive_mask, rew, torch.zeros_like(rew))
        alive_steps += alive_mask.float()
        vel_sq_err += torch.where(alive_mask, v_err_all, torch.zeros_like(v_err_all))
        vel_steps += alive_mask.float()
        alive_mask = alive_mask & (~(term.bool() | trunc.bool()))

    per_topo: Dict[str, Any] = {}
    for sp, sl in zip(eval_env.bucket_specs, eval_env.slices):
        r_slice = ep_return[sl]
        a_slice = alive_steps[sl]
        surv_slice = (a_slice >= eval_steps - 1).float()
        rmse = torch.sqrt(vel_sq_err[sl] / vel_steps[sl].clamp(min=1.0))
        per_topo[sp.name] = {
            "mean_return": round(float(r_slice.mean().item()), 3),
            "survival_rate": round(float(surv_slice.mean().item()), 4),
            "mean_alive_steps": round(float(a_slice.mean().item()), 1),
            "vel_rmse": round(float(rmse.mean().item()), 4),
        }
    return {
        "eval_steps": eval_steps,
        "overall_mean_return": round(float(ep_return.mean().item()), 3),
        "overall_survival_rate": round(float((alive_steps >= eval_steps - 1).float().mean().item()), 4),
        "overall_vel_rmse": round(float(torch.sqrt(vel_sq_err / vel_steps.clamp(min=1.0)).mean().item()), 4),
        "per_topo": per_topo,
    }


def _bucket_topo_key(spec: BucketSpec) -> str:
    if spec.terrain_kind == "rough":
        return "rough"
    if spec.num_tier1_box_slots >= 8:
        return "box12"
    if spec.with_tier2_cart:
        return "cart"
    return "flat"


@torch.no_grad()
def profile_per_topo_contact_demand(
    oracle_env: HumaLabBucketedEnv,
    trainer: PPOTrainer,
    num_steps: int = 100,
    seed: int = 123,
) -> Dict[str, Any]:
    """Roll out current stochastic policy on K=4 high-capacity Oracle R and record exact per-topology demand."""
    obs, ex = oracle_env.reset(seed=seed)
    cobs = ex["observations"].get("critic", obs)
    nacon_pw_hist: Dict[str, List[float]] = {_bucket_topo_key(sp): [] for sp in oracle_env.bucket_specs}
    nefc_p99_hist: Dict[str, List[float]] = {_bucket_topo_key(sp): [] for sp in oracle_env.bucket_specs}
    nefc_max_hist: Dict[str, List[float]] = {_bucket_topo_key(sp): [] for sp in oracle_env.bucket_specs}

    for _ in range(num_steps):
        act, _, _ = trainer.policy.act(obs, cobs)
        obs, _, _, _, ex = oracle_env.step(act)
        cobs = ex["observations"].get("critic", obs)
        for sp, sub_e in zip(oracle_env.bucket_specs, oracle_env.envs):
            key = _bucket_topo_key(sp)
            nacon_tot = float(sub_e._peak_nacon_t[0].item())
            nacon_pw_hist[key].append(nacon_tot / float(sub_e.num_envs))
            nefc_f = sub_e._peak_nefc_t.float()
            nefc_p99_hist[key].append(float(torch.quantile(nefc_f, 0.99).item()))
            nefc_max_hist[key].append(float(nefc_f.max().item()))

    out: Dict[str, Any] = {}
    for key in ("flat", "rough", "cart", "box12"):
        arr = np.array(nacon_pw_hist[key], dtype=np.float64)
        nf99 = np.array(nefc_p99_hist[key], dtype=np.float64)
        nfmax = np.array(nefc_max_hist[key], dtype=np.float64)
        out[key] = {
            "nacon_pw_mean": round(float(np.mean(arr)), 2),
            "nacon_pw_p95": round(float(np.percentile(arr, 95)), 2),
            "nacon_pw_p99": round(float(np.percentile(arr, 99)), 2),
            "nacon_pw_max": round(float(np.max(arr)), 2),
            "nefc_p99_max": round(float(np.max(nf99)), 1),
            "nefc_world_max": round(float(np.max(nfmax)), 1),
        }
    return out


RHO_WORKER = r"""
import json, os, subprocess, sys, threading, time
import torch
from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.core.sim_env import make_g1_29dof_locomotion_env
from humalab.train.hetero_ppo import PPOConfig, PPOTrainer

spec = json.loads(sys.argv[1])
pid = os.getpid()
peak_mb = [0.0]
stop = threading.Event()

def poll_vram():
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL,
            )
            mb = 0.0
            for ln in out.strip().splitlines():
                parts = ln.split(",")
                if len(parts) == 2 and parts[0].strip().isdigit() and int(parts[0]) == pid:
                    mb += float(parts[1])
            if mb > peak_mb[0]:
                peak_mb[0] = mb
        except Exception:
            pass
        stop.wait(0.05)

t_poll = threading.Thread(target=poll_vram, daemon=True)
t_poll.start()

try:
    N = int(spec["num_envs"])
    n_f, n_r, n_c, n_b = spec["counts"]
    q_c = spec["q_c"]
    rho = float(spec["rho"])
    arch = spec["arch"]
    drop_policy = spec["drop_policy"]
    njmax = int(spec["njmax"])

    c_f = max(64, int(round(rho * n_f * q_c["flat"])))
    c_r = max(64, int(round(rho * n_r * q_c["rough"])))
    c_c = max(64, int(round(rho * n_c * q_c["cart"])))
    c_b = max(64, int(round(rho * n_b * q_c["box12"])))
    c_total = c_f + c_r + c_c + c_b

    # Global ordering: [0..n_f-1]=flat, [n_f..n_f+n_r-1]=rough, [..]=cart, [..]=box12
    # Light worlds are flat + rough (indices 0 .. n_f + n_r - 1)
    n_light = n_f + n_r

    if arch == "unified_midair":
        env = make_g1_29dof_locomotion_env(
            num_envs=N,
            terrain_kind="rough",
            num_tier1_box_slots=12,
            with_tier2_cart=True,
            enable_sim2real=False,
            nacon_per_world=max(1, c_total // N),
            njmax_per_world=njmax,
            naconmax_override=c_total,
            shared_pool_drop_policy=drop_policy,
            inactive_asset_policy="midair",
            tier1_active_slots_per_env=[0] * (n_f + n_r + n_c) + [12] * n_b,
            tier2_cart_active_mask=[False] * (n_f + n_r) + [True] * n_c + [False] * n_b,
            device="cuda:0",
            seed=42,
        )
    elif arch == "bucketed_k4":
        bspecs = [
            BucketSpec("flat", n_f, "flat", 0, False, False, max(1, c_f // n_f), njmax, c_f, drop_policy, seed=42),
            BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), njmax, c_r, drop_policy, seed=43),
            BucketSpec("cart", n_c, "flat", 0, True, False, max(1, c_c // n_c), njmax, c_c, drop_policy, seed=44),
            BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), njmax, c_b, drop_policy, seed=45),
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
    elif arch == "bucketed_k3_coalesced":
        # Global env_ids preserved so light worlds stay [0..n_light-1]!
        g_flat = list(range(0, n_f))
        g_rough = list(range(n_f, n_f + n_r))
        g_cart = list(range(n_f + n_r, n_f + n_r + n_c))
        g_box = list(range(n_f + n_r + n_c, N))
        bspecs = [
            BucketSpec(
                "flat_cart", n_f + n_c, "flat", 0, True, False,
                max(1, (c_f + c_c) // (n_f + n_c)), njmax, c_f + c_c, drop_policy,
                seed=42, global_env_ids=g_flat + g_cart,
                tier2_cart_active_mask=[False] * n_f + [True] * n_c,
            ),
            BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), njmax, c_r, drop_policy, seed=43, global_env_ids=g_rough),
            BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), njmax, c_b, drop_policy, seed=44, global_env_ids=g_box),
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
    else:
        raise ValueError(arch)

    stage_results = {}
    for stage_name, ckpt_path in spec["checkpoints"].items():
        ckpt = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
        cfg = PPOConfig(**ckpt["cfg_dict"])
        trainer = PPOTrainer(cfg, device=torch.device("cuda:0"))
        trainer.policy.load_state_dict(ckpt["policy"])
        trainer.policy.eval()

        obs, ex = env.reset(seed=777)
        cobs = ex["observations"].get("critic", obs)
        # Warmup 10 steps
        with torch.no_grad():
            for _ in range(10):
                act, _, _ = trainer.policy.act(obs, cobs)
                obs, _, _, _, ex = env.step(act)
                cobs = ex["observations"].get("critic", obs)
        torch.cuda.synchronize()
        env.reset_telemetry()

        n_steps = int(spec.get("replay_steps", 80))
        light_masked = 0
        heavy_masked = 0
        light_total = n_steps * n_light
        heavy_total = n_steps * (N - n_light)

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_steps):
                act, _, _ = trainer.policy.act(obs, cobs)
                obs, _, _, _, ex = env.step(act)
                cobs = ex["observations"].get("critic", obs)
                vm = ex["step_valid_mask"]
                light_masked += int((~vm[:n_light]).sum().item())
                heavy_masked += int((~vm[n_light:]).sum().item())
        torch.cuda.synchronize()
        fps = (n_steps * N) / max(1e-6, time.perf_counter() - t0)
        tb = env.get_telemetry_breakdown()
        stage_results[stage_name] = {
            "env_fps": round(fps, 1),
            "global_masked_rate": round((light_masked + heavy_masked) / float(n_steps * N), 6),
            "light_collateral_masked_rate": round(light_masked / max(1, light_total), 6),
            "heavy_masked_rate": round(heavy_masked / max(1, heavy_total), 6),
            "native_fatal_world_steps": int(tb.get("global_native_fatal_world_steps", tb.get("native_fatal_world_steps", 0))),
            "shared_pool_dropped_env_steps": int(tb.get("global_shared_pool_dropped_env_steps", tb.get("shared_pool_dropped_env_steps", 0))),
            "shared_pool_peak_ratio": tb.get("shared_pool_peak_ratio", max(b["shared_pool_peak_ratio"] for b in tb.get("buckets", {}).values()) if "buckets" in tb else 0.0),
        }

    stop.set()
    t_poll.join(1.0)
    print(json.dumps({
        "status": "OK",
        "rho": rho,
        "arch": arch,
        "drop_policy": drop_policy,
        "c_total": c_total,
        "vram_mb": round(peak_mb[0], 1),
        "stages": stage_results,
    }))
except Exception as e:
    stop.set()
    t_poll.join(1.0)
    import traceback
    print(json.dumps({"status": "FAILED", "rho": spec["rho"], "arch": spec["arch"], "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-400:]}))
"""


def main() -> None:
    t_all = time.perf_counter()
    work_dir = Path(os.environ.get("W2D2_DIR", "/tmp/lagrange_w2d2"))
    ckpt_dir = work_dir / "cal_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    N = 4096
    num_iters = int(os.environ.get("CAL_ITERS", "600"))
    horizon = 24
    stage_iters = sorted(set([0, max(1, int(num_iters * 0.10)), max(2, int(num_iters * 0.25)), max(3, int(num_iters * 0.50)), num_iters]))

    print(f"=== PHASE 1: Oracle R Calibration Training (N={N}, iters={num_iters}, horizon={horizon}, ~{N*horizon*num_iters/1e6:.1f}M steps) ===", flush=True)
    recipes, _ = build_4topo_shuffled_recipes(N=N, seed=2026)
    oracle_env = build_oracle_r_env(recipes, seed=42)
    eval_env = build_stratified_eval_env(n_per_topo=128, seed=999)

    obs, ex = oracle_env.reset(seed=42)
    cobs = ex["observations"].get("critic", obs)
    cfg = PPOConfig(
        obs_dim=obs.shape[-1],
        critic_obs_dim=cobs.shape[-1],
        action_dim=oracle_env.num_actions,
        hidden_dims=(256, 128, 64),
        lr=1e-3,
        num_epochs=5,
        num_minibatches=4,
        gamma=0.99,
        lam=0.95,
        use_obs_norm=True,
        desired_kl=0.01,
        invalid_handling="four_state_mask",
    )
    trainer = PPOTrainer(cfg, device=obs.device)
    cfg_dict = dict(cfg.__dict__)

    stage_records: Dict[str, Any] = {}
    saved_ckpts: Dict[str, str] = {}
    curve_log: List[Dict[str, float]] = []

    def _record_stage(it: int) -> None:
        pct = int(round(100.0 * it / max(1, num_iters)))
        tag = f"pct_{pct:03d}_it{it}"
        ckpt_p = str(ckpt_dir / f"{tag}.pt")
        torch.save({"iter": it, "cfg_dict": cfg_dict, "policy": trainer.policy.state_dict()}, ckpt_p)
        saved_ckpts[tag] = ckpt_p
        ev = evaluate_policy_stratified(eval_env, trainer, eval_steps=300, seed=999)
        dem = profile_per_topo_contact_demand(oracle_env, trainer, num_steps=100, seed=1000 + it)
        stage_records[tag] = {"iter": it, "env_steps": it * N * horizon, "eval": ev, "contact_demand": dem}
        print(f"[STAGE {tag}] overall_ret={ev['overall_mean_return']:.2f} surv={ev['overall_survival_rate']:.3f} rmse={ev['overall_vel_rmse']:.3f} | p99_nacon_pw={ {k: v['nacon_pw_p99'] for k, v in dem.items()} }", flush=True)

    _record_stage(0)
    obs, ex = oracle_env.reset(seed=42)
    cobs = ex["observations"].get("critic", obs)
    oracle_env.reset_telemetry()

    t_tr0 = time.perf_counter()
    for it in range(1, num_iters + 1):
        batch, obs, cobs = trainer.collect_rollout(oracle_env, obs, cobs, horizon=horizon)
        stats = trainer.update(**batch)
        if it % 50 == 0 or it in stage_iters:
            elapsed = time.perf_counter() - t_tr0
            fps = (it * N * horizon) / max(1e-6, elapsed)
            mrew = float(batch["rewards"][batch["step_valid_mask"]].mean().item())
            curve_log.append({"iter": it, "wall_s": round(elapsed, 1), "fps": round(fps, 1), "mean_step_rew": round(mrew, 4), "kl": round(stats["approx_kl"], 5)})
            print(f"  iter {it:4d}/{num_iters} | wall={elapsed:6.1f}s | fps={fps:8.1f} | step_rew={mrew:.4f} | kl={stats['approx_kl']:.4f}", flush=True)
        if it in stage_iters:
            _record_stage(it)
            # Re-sync rollout state cleanly after profiling reset
            obs, ex = oracle_env.reset(seed=42 + it)
            cobs = ex["observations"].get("critic", obs)

    train_wall_s = time.perf_counter() - t_tr0
    oracle_tb = oracle_env.get_telemetry_breakdown()
    # Compute training-wide empirical p99 demand q_c across ALL stages (0/10/25/50/100%)
    q_c: Dict[str, float] = {}
    nefc_max_c: Dict[str, float] = {}
    for key in ("flat", "rough", "cart", "box12"):
        q_c[key] = round(max(st["contact_demand"][key]["nacon_pw_p99"] for st in stage_records.values()), 2)
        nefc_max_c[key] = round(max(st["contact_demand"][key]["nefc_world_max"] for st in stage_records.values()), 1)

    n_f = int(N * 0.6)
    n_r = int(N * 0.2)
    n_c = int(N * 0.1)
    n_b = N - n_f - n_r - n_c
    c_ref = int(round(n_f * q_c["flat"] + n_r * q_c["rough"] + n_c * q_c["cart"] + n_b * q_c["box12"]))
    print(f"\n=== CALIBRATED DEMAND q_c (training-wide p99 contacts/world): {q_c} | C_ref = {c_ref} (avg {c_ref/N:.2f}/world) | nefc_max={nefc_max_c} ===", flush=True)

    # Free GPU memory before launching clean isolated rho-sweep subprocesses
    del oracle_env, eval_env, trainer
    torch.cuda.empty_cache()

    print("\n=== PHASE 2: Rho Contact-Budget Replay Sweep (rho in {2.0, 1.25, 1.0, 0.8, 0.6}) ===", flush=True)
    # Pick 3 representative training stages: 10% (early fall-heavy), 50% (mid), 100% (converged)
    stage_keys = list(saved_ckpts.keys())
    sweep_ckpts = {
        "early_10pct": saved_ckpts[stage_keys[1]],
        "mid_50pct": saved_ckpts[stage_keys[3]],
        "final_100pct": saved_ckpts[stage_keys[-1]],
    }
    sweep_results: List[Dict[str, Any]] = []
    rhos = [2.0, 1.25, 1.0, 0.8, 0.6]
    configs = [
        ("unified_midair", "bucket"),
        ("unified_midair", "per_world"),
        ("bucketed_k4", "bucket"),
        ("bucketed_k3_coalesced", "bucket"),
    ]
    total_jobs = len(rhos) * len(configs)
    job_i = 0
    for rho in rhos:
        for arch, dp in configs:
            job_i += 1
            sp = {
                "num_envs": N,
                "counts": [n_f, n_r, n_c, n_b],
                "q_c": q_c,
                "rho": rho,
                "arch": arch,
                "drop_policy": dp,
                "njmax": 512,
                "checkpoints": sweep_ckpts,
                "replay_steps": 80,
            }
            print(f"  [{job_i}/{total_jobs}] rho={rho:.2f} arch={arch} policy={dp} ...", flush=True)
            proc = subprocess.run(
                [sys.executable, "-c", RHO_WORKER, json.dumps(sp)],
                capture_output=True, text=True, timeout=240, env=os.environ.copy(),
            )
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            if lines:
                row = json.loads(lines[-1])
            else:
                row = {"status": "CRASH", "rho": rho, "arch": arch, "drop_policy": dp, "stderr": proc.stderr[-400:]}
            sweep_results.append(row)
            print("   ", json.dumps(row), flush=True)

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "num_envs": N,
        "cal_iters": num_iters,
        "cal_env_steps": N * horizon * num_iters,
        "train_wall_s": round(train_wall_s, 1),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "oracle_telemetry": oracle_tb,
        "calibrated_q_c": q_c,
        "calibrated_nefc_max_c": nefc_max_c,
        "C_ref": c_ref,
        "stages": stage_records,
        "curve_log": curve_log,
        "rho_sweep": sweep_results,
    }
    out_p = work_dir / "week2_day2_calibration_and_rho_sweep.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n=== WEEK 2 DAY 2 COMPLETE in {summary['total_wall_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
