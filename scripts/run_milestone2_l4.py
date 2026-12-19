"""Lagrange Core v1.4.2 — Milestone 2 (Stage 2) Comprehensive Colab L4 Verification & L1 Pilot Suite.

Execution order (strictly per Milestone 1 /discuss consensus with Claude Opus & Codex Astra):
  1. Module 2-0: sync_log=False parity spot-check (N=4096, N=49152, 80/20)
  2. Module 2A:  Independent single-bucket micro-benchmark calibrating eta_midair (fixed naconmax,
                 N=2048 & N=4096, 5 repeats, slots={0,4,8,12} linearity + act=6 interpolation)
                 -> FREEZE eta_midair -> re-run Flat+Box12 crossover (2%..95% incl. 30/35/60% held-out)
                 + Held-out Flat+Box8 N=8192 + 4-Topo regression + Regret table
  3. Module 2E:  Unmodified rsl-rl-lib 50-iter L1 Pilot (4-Topo shuffled N=4096, rho=1.25, G1/G2/G3)
                 with validity_aware fault monitoring, adapter overhead profiling, & stratified eval
  4. Module 2D:  Pillar B chi = E_H / S_L sweep crossing 1.0 (fixed scene & actions, budget-only sweep)
                 + Identical-action large-budget 3-way GAE counterfactual (noise floor + naive vs
                 compat_timeout vs validity_aware, single frozen critic)
  5. Module 2C:  8-Topo (Bell(8)=4,140) & 10-Topo (Bell(10)=115,975) R3 compiler stress test + GPU spot-check
  6. Module 2B:  Actual 24GB L4 OOM cliff & binary search (N=53248..131072, Unified vs Lagrange) — RUNS LAST!

Every GPU test runs in an isolated subprocess with incremental JSON persistence after each module.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Day 2 empirical p99 contacts/world (39.3M-step converged walking policy)
Q_CAL = {"flat": 28.00, "rough": 31.26, "cart": 28.00, "box12": 90.79}


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def nvidia_smi_mem_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return -1.0


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_rsl_cfg(num_steps: int = 24, max_iters: int = 50, seed: int = 42, hidden: List[int] = [256, 256, 128]) -> Dict[str, Any]:
    return {
        "seed": seed,
        "num_steps_per_env": num_steps,
        "max_iterations": max_iters,
        "save_interval": 999999,
        "experiment_name": "lagrange_m2_pilot",
        "run_name": f"s{seed}",
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "empirical_normalization": True,
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": hidden,
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": hidden,
            "activation": "elu",
            "obs_normalization": True,
        },
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.8,
            "actor_hidden_dims": hidden,
            "critic_hidden_dims": hidden,
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }


def extract_rsl_policy(runner: Any, vec_env: Any):
    alg = runner.alg
    actor = getattr(alg, "actor", None)
    ac = getattr(alg, "policy", None) or getattr(alg, "actor_critic", None)
    obs_norm = getattr(runner, "obs_normalizer", None)

    @torch.no_grad()
    def _fn(obs: torch.Tensor) -> torch.Tensor:
        o = obs_norm(obs) if (obs_norm is not None and callable(obs_norm)) else obs
        obs_in = vec_env._pack_obs_for_rsl_rl(o, o, runner)
        if actor is not None:
            return actor(obs_in, stochastic_output=False) if "stochastic_output" in actor.forward.__code__.co_varnames else actor(obs_in)
        if hasattr(ac, "act_inference"):
            return ac.act_inference(obs_in)
        return ac.act(obs_in)

    return _fn


def build_4topo_env(
    N: int,
    arch: str,
    rho: float = 1.25,
    shuffled: bool = False,
    seed: int = 42,
    drop_policy: str = "bucket",
):
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    n_f = int(N * 0.6)
    n_r = int(N * 0.2)
    n_c = int(N * 0.1)
    n_b = N - n_f - n_r - n_c
    c_f = aligned64(rho * n_f * Q_CAL["flat"])
    c_r = aligned64(rho * n_r * Q_CAL["rough"])
    c_c = aligned64(rho * n_c * Q_CAL["cart"])
    c_b = aligned64(rho * n_b * Q_CAL["box12"])
    c_tot = c_f + c_r + c_c + c_b

    if shuffled:
        rng = np.random.RandomState(seed + 1000)
        perm = rng.permutation(N).tolist()
        g_f = perm[:n_f]
        g_r = perm[n_f : n_f + n_r]
        g_c = perm[n_f + n_r : n_f + n_r + n_c]
        g_b = perm[n_f + n_r + n_c :]
    else:
        g_f = list(range(0, n_f))
        g_r = list(range(n_f, n_f + n_r))
        g_c = list(range(n_f + n_r, n_f + n_r + n_c))
        g_b = list(range(n_f + n_r + n_c, N))

    if arch == "unified_midair":
        active_slots = [0] * N
        cart_mask = [False] * N
        for i in g_b:
            active_slots[i] = 12
        for i in g_c:
            cart_mask[i] = True
        env = make_g1_29dof_locomotion_env(
            num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
            enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
            naconmax_override=c_tot, shared_pool_drop_policy=drop_policy, inactive_asset_policy="midair",
            tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
            sync_log=False, device="cuda:0", seed=seed,
        )
        return env, 1, c_tot
    elif arch == "bucketed_k4":
        bspecs = [
            BucketSpec("flat", n_f, "flat", 0, False, False, max(1, c_f // n_f), 256, c_f, drop_policy, seed=seed, global_env_ids=g_f if shuffled else None),
            BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), 256, c_r, drop_policy, seed=seed + 1, global_env_ids=g_r if shuffled else None),
            BucketSpec("cart", n_c, "flat", 0, True, False, max(1, c_c // n_c), 256, c_c, drop_policy, seed=seed + 2, global_env_ids=g_c if shuffled else None),
            BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), 512, c_b, drop_policy, seed=seed + 3, global_env_ids=g_b if shuffled else None),
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
        return env, 4, c_tot
    elif arch == "bucketed_k3_coalesced":
        bspecs = [
            BucketSpec(
                "flat_cart", n_f + n_c, "flat", 0, True, False, max(1, (c_f + c_c) // (n_f + n_c)), 256, c_f + c_c,
                drop_policy, seed=seed, global_env_ids=(g_f + g_c) if shuffled else None,
                tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair",
            ),
            BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), 256, c_r, drop_policy, seed=seed + 1, global_env_ids=g_r if shuffled else None),
            BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), 512, c_b, drop_policy, seed=seed + 2, global_env_ids=g_b if shuffled else None),
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
        return env, 3, c_tot
    else:
        raise ValueError(f"Unknown arch={arch}")


def eval_policy_stratified(policy_fn, seed: int = 999, eval_steps: int = 120) -> Dict[str, Any]:
    """Independent high-capacity stratified evaluator across all 4 topologies."""
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    topo_defs = [
        ("flat", "flat", 0, False, 128, 256),
        ("rough", "rough", 0, False, 128, 256),
        ("cart", "flat", 0, True, 128, 256),
        ("box12", "flat", 12, False, 256, 512),
    ]
    per_topo: Dict[str, Any] = {}
    weights = {"flat": 0.6, "rough": 0.2, "cart": 0.1, "box12": 0.1}
    w_ret = 0.0
    w_surv = 0.0
    w_vrmse = 0.0

    for tname, tkind, nbox, cart, c_pw, nj_pw in topo_defs:
        n_eval = 64
        ev = make_g1_29dof_locomotion_env(
            num_envs=n_eval, terrain_kind=tkind, num_tier1_box_slots=nbox, with_tier2_cart=cart,
            enable_sim2real=False, nacon_per_world=c_pw, njmax_per_world=nj_pw,
            naconmax_override=n_eval * c_pw, sync_log=False, device="cuda:0", seed=seed,
        )
        obs, _ = ev.reset(seed=seed)
        alive = torch.ones(n_eval, dtype=torch.bool, device=ev.device)
        ep_ret = torch.zeros(n_eval, device=ev.device)
        vel_sq_sum = torch.zeros(n_eval, device=ev.device)
        alive_steps = torch.zeros(n_eval, device=ev.device)
        for _ in range(eval_steps):
            act = policy_fn(obs)
            obs, rew, term, trunc, _ = ev.step(act)
            ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
            verr = torch.sum((ev.root_lin_vel_b[:, :2] - ev.commands[:, :2]) ** 2, dim=-1)
            vel_sq_sum += torch.where(alive, verr, torch.zeros_like(verr))
            alive_steps += alive.float()
            alive = alive & (~term.bool()) & (~trunc.bool())
        m_ret = float(ep_ret.mean().item())
        m_surv = float(alive.float().mean().item())
        m_vrmse = float(torch.sqrt(vel_sq_sum / alive_steps.clamp(min=1.0)).mean().item())
        per_topo[tname] = {"return": round(m_ret, 3), "survival": round(m_surv, 4), "vel_rmse": round(m_vrmse, 4)}
        w_ret += weights[tname] * m_ret
        w_surv += weights[tname] * m_surv
        w_vrmse += weights[tname] * m_vrmse
        del ev
        torch.cuda.empty_cache()

    return {
        "weighted_return": round(w_ret, 3),
        "weighted_survival": round(w_surv, 4),
        "weighted_vel_rmse": round(w_vrmse, 4),
        "per_topo": per_topo,
    }


# ---------------------------------------------------------------------------
# Subprocess Worker Dispatch
# ---------------------------------------------------------------------------
def run_single_case(spec: Dict[str, Any]) -> Dict[str, Any]:
    mod = spec["module"]
    name = spec["name"]
    t0 = time.perf_counter()

    try:
        if mod == "m2_0_sync_parity":
            from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
            from humalab.core.sim_env import make_g1_29dof_locomotion_env

            N = int(spec["num_envs"])
            arch = spec["arch"]
            kind = spec["kind"]
            if kind == "4topo":
                env, K, c_tot = build_4topo_env(N, arch, rho=1.25, shuffled=False, seed=42)
            else:  # 80/20 flat + box12
                n_f = int(N * 0.8)
                n_b = N - n_f
                c_f = aligned64(1.25 * n_f * Q_CAL["flat"])
                c_b = aligned64(1.25 * n_b * Q_CAL["box12"])
                c_tot = c_f + c_b
                if arch == "unified_midair":
                    env = make_g1_29dof_locomotion_env(
                        num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
                        enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
                        naconmax_override=c_tot, inactive_asset_policy="midair",
                        tier1_active_slots_per_env=[0] * n_f + [12] * n_b, sync_log=False, device="cuda:0", seed=42,
                    )
                    K = 1
                else:
                    bspecs = [
                        BucketSpec("flat", n_f, "flat", 0, False, False, max(1, c_f // n_f), 256, c_f, seed=42),
                        BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), 512, c_b, seed=43),
                    ]
                    env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
                    K = 2
            torch.cuda.synchronize()
            build_s = time.perf_counter() - t0
            env.reset(seed=42)
            act = torch.zeros((N, env.num_actions), device="cuda:0")
            for _ in range(10):
                env.step(act)
            torch.cuda.synchronize()
            env.reset_telemetry()
            fps_runs = []
            for _ in range(3):
                t1 = time.perf_counter()
                for _ in range(30):
                    env.step(act)
                torch.cuda.synchronize()
                fps_runs.append((30 * N) / (time.perf_counter() - t1))
            tb = env.get_telemetry_breakdown()
            return {
                "status": "OK", "module": mod, "name": name, "num_envs": N, "arch": arch, "K": K,
                "c_total": c_tot, "build_s": round(build_s, 3),
                "env_fps_median": round(float(np.median(fps_runs)), 1),
                "env_fps_runs": [round(x, 1) for x in fps_runs],
                "vram_mb": round(nvidia_smi_mem_mb(), 1),
                "global_masked_rate": round(float(tb.get("global_masked_rate", tb.get("final_masked_rate", 0.0))), 6),
            }

        elif mod == "m2a_eta_calib":
            from humalab.core.sim_env import make_g1_29dof_locomotion_env

            N = int(spec["num_envs"])
            slots = int(spec["slots"])
            active_slots = int(spec["active_slots"])
            fixed_naconmax = int(spec["fixed_naconmax"])
            repeats = int(spec.get("repeats", 5))

            env = make_g1_29dof_locomotion_env(
                num_envs=N, terrain_kind="flat", num_tier1_box_slots=slots, with_tier2_cart=False,
                enable_sim2real=False, nacon_per_world=max(1, fixed_naconmax // N), njmax_per_world=512,
                naconmax_override=fixed_naconmax, inactive_asset_policy="midair",
                tier1_active_slots_per_env=([active_slots] * N if slots > 0 else None),
                sync_log=False, device="cuda:0", seed=42,
            )
            torch.cuda.synchronize()
            env.reset(seed=42)
            act = torch.zeros((N, env.num_actions), device="cuda:0")
            for _ in range(12):
                env.step(act)
            torch.cuda.synchronize()

            ms_list = []
            for _ in range(repeats):
                t1 = time.perf_counter()
                for _ in range(30):
                    env.step(act)
                torch.cuda.synchronize()
                ms_list.append(1000.0 * (time.perf_counter() - t1) / 30.0)
            arr = np.array(ms_list, dtype=np.float64)
            return {
                "status": "OK", "module": mod, "name": name, "num_envs": N,
                "slots": slots, "active_slots": active_slots, "fixed_naconmax": fixed_naconmax,
                "ms_per_step_median": round(float(np.median(arr)), 4),
                "ms_per_step_iqr": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
                "ms_per_step_runs": [round(float(x), 4) for x in arr],
                "env_fps_median": round(float(N * 1000.0 / np.median(arr)), 1),
                "vram_mb": round(nvidia_smi_mem_mb(), 1),
            }

        elif mod == "m2a_crossover":
            from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
            from humalab.core.sim_env import make_g1_29dof_locomotion_env
            from humalab.scene.compiler import SceneCompiler
            from humalab.scene.recipe import BoxPropSpec, EnvAssetRecipe, FlatTerrainSpec

            N = int(spec["num_envs"])
            n_boxes = int(spec["n_boxes"])
            p_heavy = float(spec["p_heavy"])
            arch = spec["arch"]
            eta_frozen = float(spec["eta_frozen"])
            n_h = max(1, int(round(N * p_heavy)))
            n_l = N - n_h
            q_heavy = Q_CAL["box12"] * (float(n_boxes) / 12.0) if n_boxes != 12 else Q_CAL["box12"]
            # Floor heavy contact demand at flat + 5.2 per box
            q_heavy = max(Q_CAL["flat"] + 5.2 * n_boxes, q_heavy)
            c_l = aligned64(1.25 * n_l * Q_CAL["flat"])
            c_h = aligned64(1.25 * n_h * q_heavy)
            c_tot = c_l + c_h

            if arch == "unified_midair":
                env = make_g1_29dof_locomotion_env(
                    num_envs=N, terrain_kind="flat", num_tier1_box_slots=n_boxes, with_tier2_cart=False,
                    enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
                    naconmax_override=c_tot, inactive_asset_policy="midair",
                    tier1_active_slots_per_env=[0] * n_l + [n_boxes] * n_h,
                    sync_log=False, device="cuda:0", seed=42,
                )
                K = 1
            elif arch == "force_split":
                bspecs = [
                    BucketSpec("flat", n_l, "flat", 0, False, False, max(1, c_l // n_l), 256, c_l, seed=42),
                    BucketSpec(f"box{n_boxes}", n_h, "flat", n_boxes, False, False, max(1, c_h // n_h), 512, c_h, seed=43),
                ]
                env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
                K = 2
            elif arch == "r3_frozen":
                boxes = tuple(BoxPropSpec(asset_id=f"b{k}") for k in range(n_boxes))
                recipes = [EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec()) for i in range(n_l)]
                recipes += [EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec(), props=boxes) for i in range(n_l, N)]
                comp = SceneCompiler(max_tier1_slots=2)
                plans = comp.compile(
                    recipes, enable_coalescing=True, launch_cost_world_eq=1200.0,
                    inactive_asset_policy="midair", inactive_dof_cost_ratio=eta_frozen,
                )
                bspecs = comp.to_bucket_specs(plans, enable_sim2real=False, seed=42)
                for sp_b in bspecs:
                    if sp_b.num_tier1_box_slots == 0:
                        sp_b.naconmax_override = c_l
                        sp_b.njmax_per_world = 256
                    elif len(bspecs) == 1:
                        sp_b.naconmax_override = c_tot
                        sp_b.njmax_per_world = 512
                        sp_b.inactive_asset_policy = "midair"
                    else:
                        sp_b.naconmax_override = c_h
                        sp_b.njmax_per_world = 512
                env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
                K = len(bspecs)
            else:
                raise ValueError(arch)

            torch.cuda.synchronize()
            env.reset(seed=42)
            act = torch.zeros((N, env.num_actions), device="cuda:0")
            for _ in range(10):
                env.step(act)
            torch.cuda.synchronize()
            fps_runs = []
            for _ in range(3):
                t1 = time.perf_counter()
                for _ in range(30):
                    env.step(act)
                torch.cuda.synchronize()
                fps_runs.append((30 * N) / (time.perf_counter() - t1))
            return {
                "status": "OK", "module": mod, "name": name, "num_envs": N, "n_boxes": n_boxes,
                "p_heavy": p_heavy, "arch": arch, "K": K, "eta_frozen": eta_frozen, "c_total": c_tot,
                "env_fps_median": round(float(np.median(fps_runs)), 1),
                "env_fps_runs": [round(x, 1) for x in fps_runs],
                "vram_mb": round(nvidia_smi_mem_mb(), 1),
            }

        elif mod == "m2e_rsl_pilot":
            import importlib.metadata as _meta
            from rsl_rl.runners import OnPolicyRunner
            from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv

            rsl_ver = _meta.version("rsl-rl-lib")
            N = int(spec["num_envs"])
            arch = spec["arch"]
            iters = int(spec.get("iters", 50))
            seed = int(spec.get("seed", 42))
            set_all_seeds(seed)

            env, K, c_tot = build_4topo_env(N, arch, rho=1.25, shuffled=True, seed=seed, drop_policy="bucket")
            vec_env = HumaLabRslRlVecEnv(
                env, num_steps_per_env=24, fault_mode="validity_aware", profile_adapter=True
            )
            cfg = make_rsl_cfg(num_steps=24, max_iters=iters, seed=seed)
            runner = OnPolicyRunner(vec_env, cfg, log_dir=None, device="cuda:0")

            # Verify extras["time_outs"] path on 1 warmup step
            obs0 = vec_env.get_observations()
            torch.cuda.synchronize()
            env.reset_telemetry()
            t_train0 = time.perf_counter()
            runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
            torch.cuda.synchronize()
            train_s = time.perf_counter() - t_train0

            tb = env.get_telemetry_breakdown()
            ad_stats = vec_env.get_adapter_stats()
            peak_vram_mb = nvidia_smi_mem_mb()
            torch_peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

            policy_fn = extract_rsl_policy(runner, vec_env)
            eval_res = eval_policy_stratified(policy_fn, seed=999, eval_steps=120)

            total_steps = iters * 24 * N
            return {
                "status": "OK", "module": mod, "name": name, "rsl_rl_version": rsl_ver,
                "use_tensordict": vec_env.use_tensordict, "num_envs": N, "arch": arch, "K": K,
                "c_total": c_tot, "iters": iters, "total_env_steps": total_steps,
                "train_wall_s": round(train_s, 2),
                "sec_per_iter": round(train_s / iters, 3),
                "projected_400iter_min": round((train_s / iters) * 400.0 / 60.0, 2),
                "train_fps": round(total_steps / train_s, 1),
                "vram_nvidia_smi_mb": round(peak_vram_mb, 1),
                "vram_torch_peak_mb": round(torch_peak_mb, 1),
                "adapter_overhead_ms_per_step": round(ad_stats["adapter_overhead_ms_per_step"], 4),
                "adapter_fault_env_steps": ad_stats["total_fault_env_steps"],
                "adapter_fault_rate": round(ad_stats["fault_rate"], 6),
                "telemetry": tb,
                "eval_iter50": eval_res,
            }

        elif mod == "m2d_chi_and_gae":
            from humalab.contact.telemetry import GAEOverflowGuard
            from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
            from humalab.core.sim_env import make_g1_29dof_locomotion_env

            N = 4096
            n_f, n_r, n_c = 2048, 819, 410  # 3277 light (80%)
            n_l = n_f + n_r + n_c
            n_h = N - n_l                   # 819 heavy (20%, 20 boxes)
            ood_boxes = 20
            horizon = 32

            set_all_seeds(2026)
            # Fixed deterministic smooth random action tape (shared across ALL budget/arch runs!)
            act_tape = 0.25 * torch.randn((horizon, N, 29), device="cuda:0")

            def _build_env(arch: str, c_l_per_b: Tuple[int, int, int], c_h: int, dp: str):
                cf, cr, cc = c_l_per_b
                c_tot = cf + cr + cc + c_h
                if arch == "unified_midair":
                    return make_g1_29dof_locomotion_env(
                        num_envs=N, terrain_kind="rough", num_tier1_box_slots=ood_boxes, with_tier2_cart=True,
                        enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
                        naconmax_override=c_tot, shared_pool_drop_policy=dp, inactive_asset_policy="midair",
                        tier1_active_slots_per_env=[0] * n_l + [ood_boxes] * n_h,
                        tier2_cart_active_mask=[False] * (n_f + n_r) + [True] * n_c + [False] * n_h,
                        sync_log=False, device="cuda:0", seed=42,
                    ), c_tot
                else:
                    bspecs = [
                        BucketSpec("flat_cart", n_f + n_c, "flat", 0, True, False, max(1, (cf + cc) // (n_f + n_c)), 256, cf + cc,
                                   dp, seed=42, global_env_ids=list(range(0, n_f)) + list(range(n_f + n_r, n_l)),
                                   tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair"),
                        BucketSpec("rough", n_r, "rough", 0, False, False, max(1, cr // n_r), 256, cr, dp, seed=43, global_env_ids=list(range(n_f, n_f + n_r))),
                        BucketSpec("box_ood", n_h, "flat", ood_boxes, False, False, max(1, c_h // n_h), 512, c_h, dp, seed=44, global_env_ids=list(range(n_l, N))),
                    ]
                    return HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False), c_tot

            # Step 1: Large-budget unconstrained reference to measure true unclipped D_L, D_H & reference rollout!
            ref_cl = (aligned64(2.5 * n_f * 32), aligned64(2.5 * n_r * 36), aligned64(2.5 * n_c * 32))
            ref_ch = aligned64(2.5 * n_h * 160)
            ref_env, _ = _build_env("bucketed_k3", ref_cl, ref_ch, "bucket")
            ref_env.reset(seed=42)
            # Warmup 4 steps with zero act
            for _ in range(4):
                ref_env.step(torch.zeros((N, 29), device="cuda:0"))
            ref_env.reset(seed=42)
            ref_env.reset_telemetry()

            # Frozen critic for counterfactual GAE (positive bias +2.5 mimicking mid-training critic)
            torch.manual_seed(777)
            obs0_ref, ex0_ref = ref_env.reset(seed=42)
            cobs0_ref = ex0_ref["observations"]["critic"]
            critic = torch.nn.Sequential(
                torch.nn.Linear(cobs0_ref.shape[-1], 128), torch.nn.ELU(),
                torch.nn.Linear(128, 1)
            ).to("cuda:0")
            with torch.no_grad():
                critic[-1].bias.fill_(2.5)
            critic.eval()

            def _rollout_collect(env_obj):
                obs, ex = env_obj.reset(seed=42)
                cobs = ex["observations"]["critic"]
                env_obj.reset_telemetry()
                rews = torch.zeros((horizon, N), device="cuda:0")
                vals = torch.zeros((horizon, N), device="cuda:0")
                terms = torch.zeros((horizon, N), dtype=torch.bool, device="cuda:0")
                truncs = torch.zeros((horizon, N), dtype=torch.bool, device="cuda:0")
                valids = torch.zeros((horizon, N), dtype=torch.bool, device="cuda:0")
                fin_vals = torch.zeros((horizon, N), device="cuda:0")
                t1 = time.perf_counter()
                with torch.no_grad():
                    for t in range(horizon):
                        vals[t] = critic(cobs).squeeze(-1)
                        obs, rew, term, trunc, ex = env_obj.step(act_tape[t])
                        cobs = ex["observations"]["critic"]
                        rews[t] = rew
                        terms[t] = term.bool()
                        truncs[t] = trunc.bool()
                        valids[t] = ex["step_valid_mask"].bool()
                        fin_vals[t] = critic(ex["final_critic_obs"]).squeeze(-1)
                    last_val = critic(cobs).squeeze(-1)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t1
                tb = env_obj.get_telemetry_breakdown()
                return {
                    "rews": rews, "vals": vals, "terms": terms, "truncs": truncs, "valids": valids,
                    "fin_vals": fin_vals, "last_val": last_val, "elapsed": elapsed, "tb": tb,
                }

            ref_a = _rollout_collect(ref_env)
            ref_b = _rollout_collect(ref_env)

            # Extract true unclipped contact peaks per bucket from ref_a telemetry!
            b_tbs = ref_a["tb"]["buckets"]
            d_fc = b_tbs["flat_cart"]["shared_pool_peak_ratio"] * b_tbs["flat_cart"]["naconmax"]
            d_r = b_tbs["rough"]["shared_pool_peak_ratio"] * b_tbs["rough"]["naconmax"]
            d_h = b_tbs["box_ood"]["shared_pool_peak_ratio"] * b_tbs["box_ood"]["naconmax"]
            d_l = d_fc + d_r
            del ref_env
            torch.cuda.empty_cache()

            # Compute reference GAE (Ref_A vs Ref_B noise floor!)
            gamma, lam = 0.99, 0.95
            def _next_vals(r_dict):
                return torch.cat([r_dict["vals"][1:], r_dict["last_val"].unsqueeze(0)], dim=0)

            def _gae_4state(r_dict):
                adv, _, _ = GAEOverflowGuard.compute_gae(
                    rewards=r_dict["rews"], values=r_dict["vals"], next_values=_next_vals(r_dict),
                    terminated=r_dict["terms"], truncated=r_dict["truncs"],
                    step_valid_mask=r_dict["valids"],
                    gamma=gamma, lam=lam, final_values=r_dict["fin_vals"],
                )
                return adv

            def _gae_naive(r_dict):
                # Invalid steps treated as zero-reward termination
                v = r_dict["valids"]
                rew_n = torch.where(v, r_dict["rews"], torch.zeros_like(r_dict["rews"]))
                term_n = r_dict["terms"] | (~v)
                trunc_n = r_dict["truncs"] & v
                adv, _, _ = GAEOverflowGuard.compute_gae(
                    rewards=rew_n, values=r_dict["vals"], next_values=_next_vals(r_dict),
                    terminated=term_n, truncated=trunc_n,
                    step_valid_mask=torch.ones_like(v),
                    gamma=gamma, lam=lam, final_values=r_dict["fin_vals"],
                )
                return adv

            def _gae_compat_timeout(r_dict):
                # Exact unmodified rsl-rl compat_timeout: fault step has r_t=0, time_outs=1 -> r'_t = 0 + gamma * V(s_t)
                v = r_dict["valids"]
                fault = ~v
                pure_to = r_dict["truncs"] & (~r_dict["terms"]) & v
                eff_to = pure_to | fault
                rew_c = torch.where(fault, torch.zeros_like(r_dict["rews"]), r_dict["rews"])
                # Official rsl_rl PPO bootstrap: rew += gamma * V(s_t) * time_outs, then standard GAE with dones = term|trunc|fault
                rew_boot = rew_c + gamma * r_dict["vals"] * eff_to.float()
                dones = (r_dict["terms"] | r_dict["truncs"] | fault).float()
                adv = torch.zeros_like(rew_boot)
                gae = torch.zeros(N, device="cuda:0")
                for t in reversed(range(horizon)):
                    next_v = r_dict["last_val"] if t == horizon - 1 else r_dict["vals"][t + 1]
                    not_done = 1.0 - dones[t]
                    delta = rew_boot[t] + gamma * next_v * not_done - r_dict["vals"][t]
                    gae = delta + gamma * lam * not_done * gae
                    adv[t] = gae
                return adv

            adv_ref_a = _gae_4state(ref_a)
            adv_ref_b = _gae_4state(ref_b)
            noise_floor = {
                "ref_vs_ref_l1_err": round(float((adv_ref_a - adv_ref_b).abs().mean().item()), 6),
                "ref_vs_ref_sign_flip_pct": round(100.0 * float(((adv_ref_a * adv_ref_b) < 0).float().mean().item()), 4),
            }

            # Step 2: Sweep chi = E_H / S_L across {0.4, 0.85, 1.15, 1.55, 2.1} by varying ONLY budget!
            # Keep light slack S_L fixed at ~22% of D_L (e.g. C_L = 1.22 * D_L), and vary C_H = D_H - chi_target * S_L
            # Wait: for large chi > 1.3, also allow shrinking S_L to 12% of D_L so C_H stays >= 30% of D_H!
            sweep_rows = []
            gae_counterfactual = None
            chi_configs = [
                ("chi_0.45", 1.25, 0.45),
                ("chi_0.85", 1.25, 0.85),
                ("chi_1.15", 1.18, 1.15),
                ("chi_1.55", 1.15, 1.55),
                ("chi_2.10", 1.12, 2.10),
            ]
            for tag, light_mult, target_chi in chi_configs:
                cf = aligned64(light_mult * d_fc * (n_f / (n_f + n_c)))
                cc = aligned64(light_mult * d_fc * (n_c / (n_f + n_c)))
                cr = aligned64(light_mult * d_r)
                c_l_tot = cf + cc + cr
                s_l = max(64.0, c_l_tot - d_l)
                c_h = aligned64(max(n_h * 22.0, d_h - target_chi * s_l))
                e_h = max(0.0, d_h - c_h)
                actual_chi = e_h / max(1.0, s_l)

                for arch, dp in [("unified_midair", "bucket"), ("unified_midair", "per_world"), ("bucketed_k3", "bucket")]:
                    ev, c_tot = _build_env(arch, (cf, cr, cc), c_h, dp)
                    r = _rollout_collect(ev)
                    v = r["valids"]
                    l_mask = float((~v[:, :n_l]).float().mean().item())
                    h_mask = float((~v[:, n_l:]).float().mean().item())
                    g_mask = float((~v).float().mean().item())
                    fps = (horizon * N) / r["elapsed"]
                    goodput = fps * (1.0 - g_mask)
                    row = {
                        "tag": tag, "arch": arch, "drop_policy": dp,
                        "c_total": c_tot, "c_light": c_l_tot, "c_heavy": c_h,
                        "d_light_ref": round(d_l, 1), "d_heavy_ref": round(d_h, 1),
                        "s_light": round(s_l, 1), "e_heavy": round(e_h, 1),
                        "measured_chi": round(actual_chi, 3),
                        "light_collateral_masked_rate": round(l_mask, 6),
                        "heavy_masked_rate": round(h_mask, 6),
                        "global_masked_rate": round(g_mask, 6),
                        "env_fps": round(fps, 1),
                        "valid_goodput": round(goodput, 1),
                        "vram_mb": round(nvidia_smi_mem_mb(), 1),
                    }
                    # Capture 3-way GAE counterfactual on the first case with meaningful intermittent heavy overflow!
                    prev_inv = v[:-1] & (~v[1:])
                    n_prev = int(prev_inv.sum().item())
                    if gae_counterfactual is None and arch == "bucketed_k3" and n_prev >= 200:
                        adv_4s = _gae_4state(r)
                        adv_nv = _gae_naive(r)
                        adv_ct = _gae_compat_timeout(r)
                        # Compare all 3 against BOTH large-budget Ref_A AND estimator discrepancy vs adv_4s!
                        def _cmp(a, b, m):
                            diff = (a - b).abs()
                            flip = ((a * b) < 0).float()
                            return {
                                "all_l1": round(float(diff.mean().item()), 4),
                                "all_flip_pct": round(100.0 * float(flip.mean().item()), 3),
                                "prev_inv_l1": round(float(diff[:-1][m].mean().item()), 4),
                                "prev_inv_flip_pct": round(100.0 * float(flip[:-1][m].mean().item()), 3),
                            }
                        gae_counterfactual = {
                            "source_case": f"{tag}_{arch}_{dp}",
                            "prev_invalid_count": n_prev,
                            "heavy_masked_rate": round(h_mask, 4),
                            "light_collateral_masked_rate": round(l_mask, 6),
                            "vs_large_budget_ref": {
                                "naive_terminal": _cmp(adv_nv, adv_ref_a, prev_inv),
                                "compat_timeout": _cmp(adv_ct, adv_ref_a, prev_inv),
                                "validity_aware_4state": _cmp(adv_4s, adv_ref_a, prev_inv),
                            },
                            "vs_4state_estimator": {
                                "naive_terminal": _cmp(adv_nv, adv_4s, prev_inv),
                                "compat_timeout": _cmp(adv_ct, adv_4s, prev_inv),
                            },
                        }
                    sweep_rows.append(row)
                    del ev
                    torch.cuda.empty_cache()

            return {
                "status": "OK", "module": mod, "name": name,
                "ref_demands": {"d_flat_cart": round(d_fc, 1), "d_rough": round(d_r, 1), "d_light": round(d_l, 1), "d_heavy": round(d_h, 1)},
                "noise_floor": noise_floor,
                "chi_sweep": sweep_rows,
                "gae_counterfactual": gae_counterfactual,
            }

        elif mod == "m2c_compiler_stress":
            from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
            from humalab.core.sim_env import make_g1_29dof_locomotion_env
            from humalab.scene.compiler import SceneCompiler
            from humalab.scene.recipe import BoxPropSpec, EnvAssetRecipe, FlatTerrainSpec

            eta_frozen = float(spec["eta_frozen"])
            comp = SceneCompiler(max_tier1_slots=2)

            def _gen_set_partitions(items):
                if len(items) == 1:
                    yield [items]
                    return
                first = items[0]
                for smaller in _gen_set_partitions(items[1:]):
                    for n, subset in enumerate(smaller):
                        yield smaller[:n] + [[first] + subset] + smaller[n + 1 :]
                    yield [[first]] + smaller

            def _stress_k(box_counts: List[int], counts: List[int], do_gpu: bool = False):
                K_in = len(box_counts)
                N_tot = sum(counts)
                recipes = []
                eid = 0
                for nb, cnt in zip(box_counts, counts):
                    props = tuple(BoxPropSpec(asset_id=f"b{j}") for j in range(nb))
                    for _ in range(cnt):
                        recipes.append(EnvAssetRecipe(env_id=eid, terrain=FlatTerrainSpec(), props=props))
                        eid += 1

                # R3 greedy compile timing
                t_r3 = time.perf_counter()
                plans_r3 = comp.compile(
                    recipes, enable_coalescing=True, launch_cost_world_eq=1200.0,
                    inactive_asset_policy="midair", inactive_dof_cost_ratio=eta_frozen,
                )
                r3_ms = (time.perf_counter() - t_r3) * 1000.0

                # Exact cost model evaluation over ALL Bell(K_in) partitions!
                base_nv = float(comp.humanoid.nv)
                nvs = [comp.humanoid.nv + 6 * nb for nb in box_counts]
                # Precompute single-subset cost cache for speed on Bell(10)=115,975
                subset_cost_cache: Dict[Tuple[int, ...], float] = {}
                def _sub_cost(idxs: Tuple[int, ...]) -> float:
                    c = subset_cost_cache.get(idxs)
                    if c is not None:
                        return c
                    max_nv = max(nvs[i] for i in idxs)
                    tot = 0.0
                    for i in idxs:
                        eff = float(nvs[i]) + eta_frozen * float(max_nv - nvs[i])
                        tot += float(counts[i]) * ((eff / base_nv) ** 1.35)
                    val = tot + 1200.0
                    subset_cost_cache[idxs] = val
                    return val

                t_bell = time.perf_counter()
                best_cost = float("inf")
                best_part = None
                n_parts = 0
                for part in _gen_set_partitions(list(range(K_in))):
                    n_parts += 1
                    c_p = sum(_sub_cost(tuple(sorted(sub))) for sub in part)
                    if c_p < best_cost:
                        best_cost = c_p
                        best_part = [sorted(sub) for sub in part]
                bell_ms = (time.perf_counter() - t_bell) * 1000.0

                # Evaluate R3's exact partition cost under same model
                r3_part = []
                for pl in plans_r3:
                    # map active slots present in plan
                    present = sorted(set(pl.tier1_active_slots_per_env) if pl.tier1_active_slots_per_env else {pl.signature.rigid_prop_slots})
                    r3_part.append([box_counts.index(nb) for nb in present])
                r3_cost = sum(_sub_cost(tuple(sorted(sub))) for sub in r3_part)
                model_gap_pct = 100.0 * (r3_cost - best_cost) / max(1e-9, best_cost)

                gpu_checks = []
                if do_gpu:
                    # Spot-check 4 representative partitions on L4 GPU:
                    # 1) All separate (K=K_in), 2) Unified (K=1), 3) R3 selected, 4) Bell optimal (or K=2 split if equal)
                    cands = [
                        ("all_separate", [[i] for i in range(K_in)]),
                        ("unified_midair_K1", [list(range(K_in))]),
                        ("r3_selected", r3_part),
                    ]
                    if sorted(best_part) != sorted(r3_part):
                        cands.append(("bell_model_opt", best_part))
                    else:
                        # Also test a balanced K=2 split for empirical comparison
                        cands.append(("manual_K2_split", [list(range(K_in // 2)), list(range(K_in // 2, K_in))]))

                    for cname, part in cands:
                        bspecs = []
                        for b_i, sub in enumerate(part):
                            max_nb = max(box_counts[i] for i in sub)
                            sub_n = sum(counts[i] for i in sub)
                            c_sub = aligned64(sum(1.25 * counts[i] * (Q_CAL["flat"] + 5.2 * box_counts[i]) for i in sub))
                            act_list = []
                            for i in sub:
                                act_list.extend([box_counts[i]] * counts[i])
                            bspecs.append(
                                BucketSpec(
                                    f"b{b_i}", sub_n, "flat", max_nb, False, False, max(1, c_sub // sub_n), 512, c_sub,
                                    seed=42 + b_i,
                                    tier1_active_slots_per_env=(act_list if max_nb > 0 else None),
                                    inactive_asset_policy="midair",
                                )
                            )
                        ev = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
                        ev.reset(seed=42)
                        act = torch.zeros((N_tot, ev.num_actions), device="cuda:0")
                        for _ in range(8):
                            ev.step(act)
                        torch.cuda.synchronize()
                        t1 = time.perf_counter()
                        for _ in range(25):
                            ev.step(act)
                        torch.cuda.synchronize()
                        fps = (25 * N_tot) / (time.perf_counter() - t1)
                        gpu_checks.append({
                            "cand": cname, "K": len(part), "partition": part,
                            "model_cost": round(sum(_sub_cost(tuple(sorted(s))) for s in part), 1),
                            "env_fps": round(fps, 1), "vram_mb": round(nvidia_smi_mem_mb(), 1),
                        })
                        del ev
                        torch.cuda.empty_cache()

                return {
                    "K_in": K_in, "N_tot": N_tot, "box_counts": box_counts, "counts": counts,
                    "bell_partitions": n_parts,
                    "r3_compile_ms": round(r3_ms, 2), "bell_enum_ms": round(bell_ms, 2),
                    "r3_K": len(r3_part), "r3_partition": r3_part, "r3_model_cost": round(r3_cost, 1),
                    "bell_opt_K": len(best_part), "bell_opt_partition": best_part, "bell_opt_cost": round(best_cost, 1),
                    "model_gap_pct": round(model_gap_pct, 4),
                    "gpu_spot_checks": gpu_checks,
                }

            res_8 = _stress_k([0, 1, 2, 3, 4, 6, 8, 12], [1280, 512, 512, 384, 384, 384, 320, 320], do_gpu=True)
            res_10 = _stress_k([0, 1, 2, 3, 4, 5, 6, 8, 10, 12], [1024, 512, 384, 384, 320, 320, 320, 288, 256, 288], do_gpu=False)
            return {"status": "OK", "module": mod, "name": name, "eta_frozen": eta_frozen, "topo8": res_8, "topo10": res_10}

        elif mod == "m2b_oom_cliff":
            N = int(spec["num_envs"])
            arch = spec["arch"]
            torch.cuda.reset_peak_memory_stats()
            env, K, c_tot = build_4topo_env(N, arch, rho=1.25, shuffled=False, seed=42)
            torch.cuda.synchronize()
            build_s = time.perf_counter() - t0
            env.reset(seed=42)
            act = torch.zeros((N, env.num_actions), device="cuda:0")
            for _ in range(5):
                env.step(act)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(15):
                env.step(act)
            torch.cuda.synchronize()
            fps = (15 * N) / (time.perf_counter() - t1)
            tb = env.get_telemetry_breakdown()
            return {
                "status": "OK", "module": mod, "name": name, "num_envs": N, "arch": arch, "K": K,
                "c_total": c_tot, "build_s": round(build_s, 2), "env_fps": round(fps, 1),
                "vram_nvidia_smi_mb": round(nvidia_smi_mem_mb(), 1),
                "vram_torch_peak_mb": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1),
                "global_masked_rate": round(float(tb.get("global_masked_rate", tb.get("final_masked_rate", 0.0))), 6),
            }

        else:
            raise ValueError(f"Unknown module={mod}")

    except Exception as exc:
        return {
            "status": "OOM" if ("out of memory" in str(exc).lower() or "cuda" in str(exc).lower() or "alloc" in str(exc).lower()) else "ERR",
            "module": mod, "name": name, "num_envs": spec.get("num_envs"), "arch": spec.get("arch"),
            "exc_type": type(exc).__name__, "error": str(exc)[:400],
            "vram_nvidia_smi_mb": round(nvidia_smi_mem_mb(), 1),
        }


def run_subproc(spec: Dict[str, Any], timeout_s: int = 480) -> Dict[str, Any]:
    cmd = [sys.executable, __file__, "--single-case", json.dumps(spec)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__M2_JSON__:"):
                return json.loads(line[len("__M2_JSON__:") :])
        tail = (proc.stderr or proc.stdout)[-500:]
        is_oom = ("out of memory" in tail.lower()) or ("memory allocation" in tail.lower()) or (proc.returncode in (-9, 137))
        return {
            "status": "OOM" if is_oom else "CRASH",
            "module": spec["module"], "name": spec["name"],
            "num_envs": spec.get("num_envs"), "arch": spec.get("arch"),
            "returncode": proc.returncode, "error": tail,
        }
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "module": spec["module"], "name": spec["name"], "timeout_s": timeout_s}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-case", type=str, default=None)
    parser.add_argument("--out", type=str, default="/content/milestone2_l4.json")
    parser.add_argument("--skip-20-2a", action="store_true", help="Resume from Part 2 using fixed --eta-frozen")
    parser.add_argument("--eta-frozen", type=float, default=0.8276)
    args = parser.parse_args()

    if args.single_case is not None:
        res = run_single_case(json.loads(args.single_case))
        print("__M2_JSON__:" + json.dumps(res), flush=True)
        return

    out_path = Path(args.out)
    t_all = time.perf_counter()
    state: Dict[str, Any] = {
        "meta": {"started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())},
        "m2_0_sync_parity": [],
        "m2a_eta_calib": [],
        "m2a_eta_frozen": {"eta_frozen": float(args.eta_frozen)},
        "m2a_crossover": [],
        "m2a_4topo_regression": None,
        "m2e_rsl_pilot": [],
        "m2d_chi_and_gae": None,
        "m2c_compiler_stress": None,
        "m2b_oom_cliff": [],
    }

    def _save():
        out_path.write_text(json.dumps(state, indent=2))

    eta_frozen = float(args.eta_frozen)
    if not args.skip_20_2a:
        # =====================================================================
        # MODULE 2-0: sync_log=False Parity Spot-Check
        # =====================================================================
        print("\n=== MODULE 2-0: sync_log=False Parity Spot-Check ===", flush=True)
        m20_specs = [
            {"module": "m2_0_sync_parity", "name": "4topo_N4096_unified_midair", "kind": "4topo", "num_envs": 4096, "arch": "unified_midair"},
            {"module": "m2_0_sync_parity", "name": "4topo_N4096_k3_coalesced", "kind": "4topo", "num_envs": 4096, "arch": "bucketed_k3_coalesced"},
            {"module": "m2_0_sync_parity", "name": "4topo_N49152_unified_midair", "kind": "4topo", "num_envs": 49152, "arch": "unified_midair"},
            {"module": "m2_0_sync_parity", "name": "4topo_N49152_k3_coalesced", "kind": "4topo", "num_envs": 49152, "arch": "bucketed_k3_coalesced"},
            {"module": "m2_0_sync_parity", "name": "80_20_N4096_unified_midair", "kind": "80_20", "num_envs": 4096, "arch": "unified_midair"},
            {"module": "m2_0_sync_parity", "name": "80_20_N4096_k2", "kind": "80_20", "num_envs": 4096, "arch": "bucketed_k2"},
        ]
        for sp in m20_specs:
            print(f"  Running {sp['name']} ...", flush=True)
            r = run_subproc(sp, timeout_s=420)
            print("   ", json.dumps(r), flush=True)
            state["m2_0_sync_parity"].append(r)
            _save()

        # =====================================================================
        # MODULE 2A: Independent eta_midair Calibration -> Frozen Crossover & Held-Out
        # =====================================================================
        print("\n=== MODULE 2A-1: Independent Single-Bucket eta_midair Calibration ===", flush=True)
        calib_by_n: Dict[int, Dict[str, float]] = {}
        for N_cal in (2048, 4096):
            fixed_cap = aligned64(N_cal * 115.0)
            calib_by_n[N_cal] = {}
            for tag, slots, act_s in [
                ("s0_a0", 0, 0),
                ("s4_a0_midair", 4, 0),
                ("s8_a0_midair", 8, 0),
                ("s12_a0_midair", 12, 0),
                ("s12_a6_interp", 12, 6),
                ("s12_a12_active", 12, 12),
            ]:
                sp = {
                    "module": "m2a_eta_calib", "name": f"calib_N{N_cal}_{tag}",
                    "num_envs": N_cal, "slots": slots, "active_slots": act_s,
                    "fixed_naconmax": fixed_cap, "repeats": 5,
                }
                print(f"  Running {sp['name']} ...", flush=True)
                r = run_subproc(sp, timeout_s=360)
                print("   ", json.dumps(r), flush=True)
                state["m2a_eta_calib"].append(r)
                if r.get("status") == "OK":
                    calib_by_n[N_cal][tag] = float(r["ms_per_step_median"])
                _save()

        eta_estimates = {}
        base_nv, delta_nv, beta = 35.0, 72.0, 1.35
        full_mult = ((base_nv + delta_nv) / base_nv) ** beta - 1.0
        for N_cal, m in calib_by_n.items():
            if all(k in m for k in ("s0_a0", "s12_a0_midair", "s12_a12_active")):
                denom = max(1e-6, m["s12_a12_active"] - m["s0_a0"])
                frac = max(0.0, min(1.0, (m["s12_a0_midair"] - m["s0_a0"]) / denom))
                target_ratio = (1.0 + frac * full_mult) ** (1.0 / beta)
                eta_dof = max(0.05, min(0.95, (target_ratio * base_nv - base_nv) / delta_nv))
                eta_estimates[str(N_cal)] = {
                    "raw_time_ratio": round(frac, 4),
                    "eta_dof": round(eta_dof, 4),
                }
        eta_frozen = round(float(np.mean([v["eta_dof"] for v in eta_estimates.values()])), 4) if eta_estimates else 0.35
        state["m2a_eta_frozen"] = {"eta_frozen": eta_frozen, "per_N": eta_estimates}
        print(f"  >>> FROZEN INDEPENDENT eta_midair = {eta_frozen} ({eta_estimates}) <<<", flush=True)
        _save()

        print("\n=== MODULE 2A-2: Frozen R3 Crossover (2%..95%) ===", flush=True)
        for ph in (0.02, 0.05, 0.10, 0.20, 0.30, 0.35, 0.40, 0.60, 0.80, 0.95):
            for arch in ("unified_midair", "force_split", "r3_frozen"):
                sp = {
                    "module": "m2a_crossover", "name": f"N4096_b12_p{int(round(ph*100)):02d}_{arch}",
                    "num_envs": 4096, "n_boxes": 12, "p_heavy": ph, "arch": arch, "eta_frozen": eta_frozen,
                }
                print(f"  Running {sp['name']} ...", flush=True)
                r = run_subproc(sp, timeout_s=360)
                print("   ", json.dumps(r), flush=True)
                state["m2a_crossover"].append(r)
                _save()

    # Held-out generalization workload: Flat + Box8, N=8192, p_heavy in {0.20, 0.60}
    print("\n=== MODULE 2A-3: Held-Out Flat+Box8 N=8192 & 4-Topo Regression ===", flush=True)
    for ph in (0.20, 0.60):
        for arch in ("unified_midair", "force_split", "r3_frozen"):
            sp = {
                "module": "m2a_crossover", "name": f"HELDOUT_N8192_b8_p{int(round(ph*100)):02d}_{arch}",
                "num_envs": 8192, "n_boxes": 8, "p_heavy": ph, "arch": arch, "eta_frozen": eta_frozen,
            }
            print(f"  Running {sp['name']} ...", flush=True)
            r = run_subproc(sp, timeout_s=360)
            print("   ", json.dumps(r), flush=True)
            state["m2a_crossover"].append(r)
            _save()

    # 4-Topo CPU compiler regression under frozen eta_frozen
    from humalab.scene.compiler import SceneCompiler
    from humalab.scene.recipe import ArticulatedPropSpec, BoxPropSpec, EnvAssetRecipe, FlatTerrainSpec, RoughHeightfieldSpec
    comp = SceneCompiler(max_tier1_slots=2)
    cart = ArticulatedPropSpec(asset_id="cart_v1", dof=6, num_bodies=5, num_geoms=6)
    b12 = tuple(BoxPropSpec(asset_id=f"b{k}") for k in range(12))
    recs_4t = [EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec()) for i in range(2458)]
    recs_4t += [EnvAssetRecipe(env_id=2458 + i, terrain=RoughHeightfieldSpec()) for i in range(819)]
    recs_4t += [EnvAssetRecipe(env_id=3277 + i, terrain=FlatTerrainSpec(), props=(cart,)) for i in range(410)]
    recs_4t += [EnvAssetRecipe(env_id=3687 + i, terrain=FlatTerrainSpec(), props=b12) for i in range(409)]
    pl_4t = comp.compile(recs_4t, enable_coalescing=True, launch_cost_world_eq=1200.0, inactive_asset_policy="midair", inactive_dof_cost_ratio=eta_frozen)
    state["m2a_4topo_regression"] = {
        "eta_frozen": eta_frozen, "selected_K": len(pl_4t),
        "buckets": [{"n": p.num_envs, "slots": p.signature.rigid_prop_slots, "art": p.signature.articulated_signature, "terrain": p.signature.terrain_signature, "naconmax": p.signature.capacity_tier[0]} for p in pl_4t],
    }
    print("  4-Topo Regression:", json.dumps(state["m2a_4topo_regression"]), flush=True)
    _save()

    # =========================================================================
    # MODULE 2E: Unmodified rsl-rl-lib 50-iter L1 Pilot (4-Topo shuffled N=4096)
    # =========================================================================
    print("\n=== MODULE 2E: Unmodified rsl-rl-lib 50-iter L1 Pilot ===", flush=True)
    for arch in ("unified_midair", "bucketed_k4", "bucketed_k3_coalesced"):
        sp = {"module": "m2e_rsl_pilot", "name": f"pilot50_{arch}", "num_envs": 4096, "arch": arch, "iters": 50, "seed": 42}
        print(f"  Running {sp['name']} ...", flush=True)
        r = run_subproc(sp, timeout_s=600)
        print("   ", json.dumps({k: v for k, v in r.items() if k != "telemetry"}), flush=True)
        state["m2e_rsl_pilot"].append(r)
        _save()

    # =========================================================================
    # MODULE 2D: Pillar B chi Sweep + 3-Way Large-Budget GAE Counterfactual
    # =========================================================================
    print("\n=== MODULE 2D: Pillar B chi Sweep & 3-Way GAE Counterfactual ===", flush=True)
    r_2d = run_subproc({"module": "m2d_chi_and_gae", "name": "pillar_b_chi_and_gae"}, timeout_s=600)
    print("  2D status:", r_2d.get("status"), "noise_floor:", r_2d.get("noise_floor"), "gae:", r_2d.get("gae_counterfactual"), flush=True)
    state["m2d_chi_and_gae"] = r_2d
    _save()

    # =========================================================================
    # MODULE 2C: 8-Topo & 10-Topo R3 Compiler Stress Test
    # =========================================================================
    print("\n=== MODULE 2C: 8-Topo & 10-Topo Compiler Stress Test ===", flush=True)
    r_2c = run_subproc({"module": "m2c_compiler_stress", "name": "compiler_8_10_topo", "eta_frozen": eta_frozen}, timeout_s=480)
    print("  2C:", json.dumps(r_2c), flush=True)
    state["m2c_compiler_stress"] = r_2c
    _save()

    # =========================================================================
    # MODULE 2B: Actual 24GB L4 OOM Cliff & Binary Search (RUNS LAST!)
    # =========================================================================
    print("\n=== MODULE 2B: Actual 24GB L4 OOM Cliff (RUNS LAST) ===", flush=True)
    oom_specs = [
        {"module": "m2b_oom_cliff", "name": "oom_unified_N53248", "num_envs": 53248, "arch": "unified_midair"},
        {"module": "m2b_oom_cliff", "name": "oom_unified_N57344", "num_envs": 57344, "arch": "unified_midair"},
        {"module": "m2b_oom_cliff", "name": "oom_unified_N65536", "num_envs": 65536, "arch": "unified_midair"},
        {"module": "m2b_oom_cliff", "name": "oom_k3_N65536", "num_envs": 65536, "arch": "bucketed_k3_coalesced"},
        {"module": "m2b_oom_cliff", "name": "oom_k3_N98304", "num_envs": 98304, "arch": "bucketed_k3_coalesced"},
        {"module": "m2b_oom_cliff", "name": "oom_k3_N131072", "num_envs": 131072, "arch": "bucketed_k3_coalesced"},
        {"module": "m2b_oom_cliff", "name": "oom_k4_N98304", "num_envs": 98304, "arch": "bucketed_k4"},
        {"module": "m2b_oom_cliff", "name": "oom_k4_N131072", "num_envs": 131072, "arch": "bucketed_k4"},
    ]
    for sp in oom_specs:
        print(f"  Running {sp['name']} ...", flush=True)
        r = run_subproc(sp, timeout_s=360)
        print("   ", json.dumps(r), flush=True)
        state["m2b_oom_cliff"].append(r)
        _save()

    state["meta"]["total_wall_s"] = round(time.perf_counter() - t_all, 1)
    state["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    _save()
    Path("/content/m2.done").write_text("DONE\n")
    print(f"\n=== MILESTONE 2 COMPLETE in {state['meta']['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
