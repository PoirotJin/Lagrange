"""Lagrange Revision Part 2:
  2A. Three-Arm Paired Terrain-Fidelity Control (Unified-Rough vs Lagrange-Rough vs Lagrange-Native)
      N=4096, 400 iters (39.32M steps/seed), seeds [42, 43, 45], evaluated on BOTH Native & Forced-Rough 4-topo evaluators!
      Logs exact circuit-breaker events at 0.001 without aborting so 100% trajectories + per-topo RMSE/faults are captured.
  2B. Closed-Loop Tight-Budget Pillar-B PPO (5-Arm 2x2 Factorial + Oracle Reference on unmodified rsl-rl-lib 6.1.0)
      80% flat / 20% box12, flat terrain (zero terrain confounding), N=4096, 150 iters, 3 paired seeds [42, 43, 44].
  2C. Large-N (N=32,768) Unmodified rsl-rl-lib 6.1.0 Short-Run E2E PPO Verification (15 iters, Unified vs Lagrange).

Each arm runs in an isolated subprocess with incremental JSON persistence.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

Q_CAL = {"flat": 28.00, "rough": 31.26, "cart": 28.00, "box12": 90.79}
XML_PATH = os.environ.get("LAGRANGE_G1_XML") or None


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def nvml_mem_mb() -> float:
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


def make_rsl_cfg(num_steps: int = 24, max_iters: int = 400, seed: int = 42) -> Dict[str, Any]:
    hidden = [256, 256, 128]
    return {
        "seed": seed,
        "num_steps_per_env": num_steps,
        "max_iterations": max_iters,
        "save_interval": 999999,
        "experiment_name": "lagrange_paper_rev",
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


class DualStratifiedEvaluator:
    """Evaluates on BOTH Native 4-topo terrains AND Forced-Rough 4-topo terrains (or 2-topo 80/20)."""

    def __init__(self, mode: str = "4topo_dual", n_per_topo: int = 64, eval_seed: int = 999) -> None:
        from humalab.core.sim_env import make_g1_29dof_locomotion_env

        self.mode = mode
        self.n_per = n_per_topo
        self.eval_seed = eval_seed
        self.envs: Dict[str, Any] = {}
        if mode == "4topo_dual":
            specs = {
                "flat_native": ("flat", 0, False),
                "rough": ("rough", 0, False),
                "cart_native": ("flat", 0, True),
                "box12_native": ("flat", 12, False),
                "flat_rough": ("rough", 0, False),
                "cart_rough": ("rough", 0, True),
                "box12_rough": ("rough", 12, False),
            }
        elif mode == "2topo_flat":
            specs = {
                "flat": ("flat", 0, False),
                "box12": ("flat", 12, False),
            }
        else:
            raise ValueError(mode)

        for name, (tkind, nbox, cart) in specs.items():
            q_key = "box12" if nbox > 0 else ("cart" if cart else ("rough" if tkind == "rough" else "flat"))
            c_eval = aligned64(2.5 * n_per_topo * Q_CAL[q_key])
            self.envs[name] = make_g1_29dof_locomotion_env(
                num_envs=n_per_topo, terrain_kind=tkind, num_tier1_box_slots=nbox, with_tier2_cart=cart,
                enable_sim2real=False, nacon_per_world=max(1, c_eval // n_per_topo), njmax_per_world=512,
                naconmax_override=c_eval, sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=eval_seed,
            )

    @torch.no_grad()
    def _eval_one(self, policy_fn, env, horizon: int = 120) -> Dict[str, float]:
        obs, _ = env.reset(seed=self.eval_seed)
        alive = torch.ones(self.n_per, dtype=torch.bool, device="cuda:0")
        ep_ret = torch.zeros(self.n_per, device="cuda:0")
        vel_sq_sum = torch.zeros(self.n_per, device="cuda:0")
        vel_steps = torch.zeros(self.n_per, device="cuda:0")
        for _ in range(horizon):
            act = policy_fn(obs)
            obs, rew, term, trunc, ex = env.step(act)
            valid = ex.get("step_valid_mask", torch.ones_like(alive))
            ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
            # Track root_lin_vel_b[:, :2] vs commands[:, :2]
            err = (env.root_lin_vel_b[:, :2] - env.commands[:, :2]).pow(2).sum(dim=-1)
            vel_sq_sum += torch.where(alive, err, torch.zeros_like(err))
            vel_steps += alive.float()
            alive = alive & (~term.bool()) & valid.bool()
        rmse = torch.sqrt(vel_sq_sum / torch.clamp(vel_steps, min=1.0)).mean().item()
        return {
            "return": round(float(ep_ret.mean().item()), 4),
            "survival": round(float(alive.float().mean().item()), 4),
            "vel_rmse": round(float(rmse), 4),
        }

    def evaluate(self, policy_fn, horizon: int = 120) -> Dict[str, Any]:
        raw = {k: self._eval_one(policy_fn, e, horizon=horizon) for k, e in self.envs.items()}
        if self.mode == "4topo_dual":
            w = {"flat": 0.6, "rough": 0.2, "cart": 0.1, "box12": 0.1}
            nat_map = {"flat": raw["flat_native"], "rough": raw["rough"], "cart": raw["cart_native"], "box12": raw["box12_native"]}
            rgh_map = {"flat": raw["flat_rough"], "rough": raw["rough"], "cart": raw["cart_rough"], "box12": raw["box12_rough"]}
            return {
                "native_eval": {
                    "weighted_return": round(sum(w[k] * nat_map[k]["return"] for k in w), 4),
                    "weighted_survival": round(sum(w[k] * nat_map[k]["survival"] for k in w), 4),
                    "weighted_vel_rmse": round(sum(w[k] * nat_map[k]["vel_rmse"] for k in w), 4),
                    "per_topo": nat_map,
                },
                "forced_rough_eval": {
                    "weighted_return": round(sum(w[k] * rgh_map[k]["return"] for k in w), 4),
                    "weighted_survival": round(sum(w[k] * rgh_map[k]["survival"] for k in w), 4),
                    "weighted_vel_rmse": round(sum(w[k] * rgh_map[k]["vel_rmse"] for k in w), 4),
                    "per_topo": rgh_map,
                },
            }
        else:
            w = {"flat": 0.8, "box12": 0.2}
            return {
                "weighted_return": round(sum(w[k] * raw[k]["return"] for k in w), 4),
                "weighted_survival": round(sum(w[k] * raw[k]["survival"] for k in w), 4),
                "weighted_vel_rmse": round(sum(w[k] * raw[k]["vel_rmse"] for k in w), 4),
                "per_topo": raw,
            }


def _patch_vec_env_for_naive_terminal(vec_env) -> None:
    """Wrap vec_env.step so SIM_FAULT maps to naive_terminal (r=0, done=1, time_out=0)."""
    orig_step = vec_env.step

    def _naive_step(actions):
        obs, rew, dones, extras = orig_step(actions)
        fault = extras["sim_fault_mask"]
        if fault.any():
            rew = torch.where(fault, torch.zeros_like(rew), rew)
            dones = (dones.bool() | fault).to(dtype=dones.dtype)
            extras["time_outs"] = extras["time_outs"].bool() & (~fault)
        return obs, rew, dones, extras

    vec_env.step = _naive_step


def run_single_worker(spec: Dict[str, Any]) -> Dict[str, Any]:
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from rsl_rl.runners import OnPolicyRunner

    task = spec["task"]
    arm = spec["arm"]
    seed = int(spec["seed"])
    N = int(spec["N"])
    iters = int(spec["iters"])
    set_all_seeds(seed)
    vram_base = nvml_mem_mb()

    t_build0 = time.perf_counter()
    if task == "2a_forced_rough":
        n_f, n_r, n_c = int(N * 0.6), int(N * 0.2), int(N * 0.1)
        n_b = N - n_f - n_r - n_c
        rho = 1.25
        c_f = aligned64(rho * n_f * Q_CAL["flat"])
        c_r = aligned64(rho * n_r * Q_CAL["rough"])
        c_c = aligned64(rho * n_c * Q_CAL["cart"])
        c_b = aligned64(rho * n_b * Q_CAL["box12"])
        c_tot = c_f + c_r + c_c + c_b
        rng = np.random.RandomState(seed + 1000)
        perm = rng.permutation(N).tolist()
        g_f, g_r, g_c, g_b = perm[:n_f], perm[n_f : n_f + n_r], perm[n_f + n_r : n_f + n_r + n_c], perm[n_f + n_r + n_c :]
        topo_ids = {"flat": g_f, "rough": g_r, "cart": g_c, "box12": g_b}

        if arm == "unified_rough":
            active_slots = [0] * N
            cart_mask = [False] * N
            for i in g_b:
                active_slots[i] = 12
            for i in g_c:
                cart_mask[i] = True
            env = make_g1_29dof_locomotion_env(
                num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
                naconmax_override=c_tot, shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
                tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
                sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=seed,
            )
            K = 1
        else:
            t_flat = "rough" if arm == "lagrange_rough" else "flat"
            nj_light = 512 if arm == "lagrange_rough_nj512" else 256
            bspecs = [
                BucketSpec("flat_cart", n_f + n_c, t_flat, 0, True, False, max(1, (c_f + c_c) // (n_f + n_c)), nj_light, c_f + c_c, "bucket", seed=seed, global_env_ids=(g_f + g_c), tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair"),
                BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), nj_light, c_r, "bucket", seed=seed + 1, global_env_ids=g_r),
                BucketSpec("box12", n_b, t_flat, 12, False, False, max(1, c_b // n_b), 512, c_b, "bucket", seed=seed + 2, global_env_ids=g_b),
            ]
            env = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
            K = 3
        fault_contract = "compat_timeout"
        eval_mode = "4topo_dual"

    elif task == "2b_closed_loop_pillar_b":
        n_l = int(N * 0.8)  # 3276 flat
        n_h = N - n_l       # 820 box12
        rng = np.random.RandomState(seed + 2000)
        perm = rng.permutation(N).tolist()
        g_l, g_h = perm[:n_l], perm[n_l:]
        topo_ids = {"flat": g_l, "box12": g_h}

        if arm == "R_large_budget_ref":
            c_l = aligned64(2.5 * n_l * Q_CAL["flat"])
            c_h = aligned64(2.5 * n_h * Q_CAL["box12"])
        else:
            # Tight contact budget calibrated to trigger natural box12 overflow bursts during live PPO training!
            c_l = int(spec["c_light"])
            c_h = int(spec["c_heavy"])
        c_tot = c_l + c_h

        if arm.startswith("A_") or arm.startswith("B_"):
            active_slots = [0] * N
            for i in g_h:
                active_slots[i] = 12
            env = make_g1_29dof_locomotion_env(
                num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
                enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
                naconmax_override=c_tot, shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
                tier1_active_slots_per_env=active_slots, sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=seed,
            )
            K = 1
        else:
            bspecs = [
                BucketSpec("flat", n_l, "flat", 0, False, False, max(1, c_l // n_l), 256, c_l, "bucket", seed=seed, global_env_ids=g_l),
                BucketSpec("box12", n_h, "flat", 12, False, False, max(1, c_h // n_h), 512, c_h, "bucket", seed=seed + 1, global_env_ids=g_h),
            ]
            env = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
            K = 2
        fault_contract = "naive_terminal" if "naive_term" in arm else "compat_timeout"
        eval_mode = "2topo_flat"

    elif task == "2c_large_n_ppo":
        n_f, n_r, n_c = int(N * 0.6), int(N * 0.2), int(N * 0.1)
        n_b = N - n_f - n_r - n_c
        rho = 1.25
        c_f = aligned64(rho * n_f * Q_CAL["flat"])
        c_r = aligned64(rho * n_r * Q_CAL["rough"])
        c_c = aligned64(rho * n_c * Q_CAL["cart"])
        c_b = aligned64(rho * n_b * Q_CAL["box12"])
        c_tot = c_f + c_r + c_c + c_b
        rng = np.random.RandomState(seed + 1000)
        perm = rng.permutation(N).tolist()
        g_f, g_r, g_c, g_b = perm[:n_f], perm[n_f : n_f + n_r], perm[n_f + n_r : n_f + n_r + n_c], perm[n_f + n_r + n_c :]
        topo_ids = {"flat": g_f, "rough": g_r, "cart": g_c, "box12": g_b}
        if arm == "unified_midair":
            active_slots = [0] * N
            cart_mask = [False] * N
            for i in g_b:
                active_slots[i] = 12
            for i in g_c:
                cart_mask[i] = True
            env = make_g1_29dof_locomotion_env(
                num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
                naconmax_override=c_tot, shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
                tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
                sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=seed,
            )
            K = 1
        else:
            bspecs = [
                BucketSpec("flat_cart", n_f + n_c, "flat", 0, True, False, max(1, (c_f + c_c) // (n_f + n_c)), 256, c_f + c_c, "bucket", seed=seed, global_env_ids=(g_f + g_c), tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair"),
                BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), 256, c_r, "bucket", seed=seed + 1, global_env_ids=g_r),
                BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), 512, c_b, "bucket", seed=seed + 2, global_env_ids=g_b),
            ]
            env = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
            K = 3
        fault_contract = "compat_timeout"
        eval_mode = None
    else:
        raise ValueError(task)

    torch.cuda.synchronize()
    build_s = round(time.perf_counter() - t_build0, 2)

    # Use max_fault_rate=1.0 & max_consecutive_fault_steps=999999 so we never abort prematurely;
    # instead record EVERY iteration that exceeds 0.001!
    vec_env = HumaLabRslRlVecEnv(
        env, num_steps_per_env=24, fault_mode="compat_timeout",
        max_fault_rate=1.0, max_consecutive_fault_steps=999999, profile_adapter=True,
    )
    if fault_contract == "naive_terminal":
        _patch_vec_env_for_naive_terminal(vec_env)

    # Instrument env.step timing & per-topo fault / overflow accounting
    topo_masks = {t: torch.tensor(ids, dtype=torch.long, device="cuda:0") for t, ids in topo_ids.items()}
    per_topo_faults = {t: 0 for t in topo_ids}
    per_iter_fault_exceeds_001: List[Dict[str, Any]] = []
    cur_iter_faults = 0
    cur_iter_topo_faults = {t: 0 for t in topo_ids}
    cur_iter_ovf_steps = 0
    total_ovf_steps = 0
    step_counter = [0]
    env_step_s = [0.0]

    orig_vec_step = vec_env.step

    def _timed_step(actions):
        nonlocal cur_iter_faults, cur_iter_ovf_steps, total_ovf_steps, cur_iter_topo_faults
        t0 = time.perf_counter()
        out = orig_vec_step(actions)
        torch.cuda.synchronize()
        env_step_s[0] += time.perf_counter() - t0
        extras = out[3]
        fmask = extras["sim_fault_mask"]
        if fmask.any():
            fc = int(fmask.sum().item())
            cur_iter_faults += fc
            for t, idx_t in topo_masks.items():
                tf = int(fmask.index_select(0, idx_t).sum().item())
                per_topo_faults[t] += tf
                cur_iter_topo_faults[t] += tf
        # Check underlying shared pool overflow flag
        if hasattr(env, "envs"):
            ovf = any(int(e._peak_nacon_t[0].item()) > e.naconmax for e in env.envs)
        else:
            ovf = int(env._peak_nacon_t[0].item()) > env.naconmax
        if ovf:
            cur_iter_ovf_steps += 1
            total_ovf_steps += 1
        step_counter[0] += 1
        if step_counter[0] % 24 == 0:
            it_num = step_counter[0] // 24
            rate = cur_iter_faults / float(24 * N)
            if rate >= 0.001:
                per_iter_fault_exceeds_001.append({
                    "iter": it_num, "iter_fault_rate": round(rate, 6),
                    "iter_faults": cur_iter_faults, "ovf_steps": cur_iter_ovf_steps,
                    "per_topo": dict(cur_iter_topo_faults),
                })
            cur_iter_faults = 0
            cur_iter_ovf_steps = 0
            cur_iter_topo_faults = {t: 0 for t in topo_ids}
        return out

    vec_env.step = _timed_step

    rsl_cfg = make_rsl_cfg(num_steps=24, max_iters=iters, seed=seed)
    runner = OnPolicyRunner(vec_env, rsl_cfg, log_dir=None, device="cuda:0")

    evaluator = DualStratifiedEvaluator(mode=eval_mode, n_per_topo=64, eval_seed=999) if eval_mode else None
    eval_points = [1, 50, 100, 150, 200, 300, 400] if iters >= 400 else ([1, 30, 60, 100, 150] if iters >= 150 else [])

    curve = []
    train_wall_s = 0.0
    eval_wall_s = 0.0
    peak_vram = nvml_mem_mb()
    prev_it = 0
    for tgt_it in (eval_points if eval_points else [iters]):
        if tgt_it > iters:
            continue
        delta_it = tgt_it - prev_it
        if delta_it <= 0:
            continue
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=delta_it, init_at_random_ep_len=(prev_it == 0))
        torch.cuda.synchronize()
        train_wall_s += time.perf_counter() - t0
        peak_vram = max(peak_vram, nvml_mem_mb())
        prev_it = tgt_it
        if evaluator is not None:
            te0 = time.perf_counter()
            pol = extract_rsl_policy(runner, vec_env)
            ev = evaluator.evaluate(pol, horizon=120)
            eval_wall_s += time.perf_counter() - te0
            curve.append({
                "iter": tgt_it,
                "env_steps": tgt_it * 24 * N,
                "train_wall_s": round(train_wall_s, 2),
                "env_step_s": round(env_step_s[0], 2),
                "cum_fps": round((tgt_it * 24 * N) / max(1e-6, train_wall_s), 1),
                "eval": ev,
            })

    if prev_it < iters:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=(iters - prev_it), init_at_random_ep_len=(prev_it == 0))
        torch.cuda.synchronize()
        train_wall_s += time.perf_counter() - t0
        peak_vram = max(peak_vram, nvml_mem_mb())

    total_env_steps = iters * 24 * N
    rsl_other_s = max(0.0, train_wall_s - env_step_s[0])
    astats = vec_env.get_adapter_stats()
    tb = env.get_telemetry_breakdown() if hasattr(env, "get_telemetry_breakdown") else {}

    out = {
        "status": "OK",
        "task": task, "arm": arm, "K": K, "seed": seed, "N": N, "iters": iters,
        "c_total": c_tot, "fault_contract": fault_contract, "build_s": build_s,
        "total_env_steps": total_env_steps,
        "train_wall_s": round(train_wall_s, 2),
        "env_step_s": round(env_step_s[0], 2),
        "rsl_other_s": round(rsl_other_s, 2),
        "eval_wall_s": round(eval_wall_s, 2),
        "end_to_end_fps": round(total_env_steps / max(1e-6, train_wall_s), 1),
        "sim_only_fps": round(total_env_steps / max(1e-6, env_step_s[0]), 1),
        "peak_vram_delta_mb": round(max(0.0, peak_vram - vram_base), 1),
        "adapter_overhead_ms": round(astats["adapter_overhead_ms_per_step"], 4),
        "total_fault_env_steps": astats["total_fault_env_steps"],
        "fault_rate": round(astats["fault_rate"], 6),
        "valid_transition_ratio": round(1.0 - astats["fault_rate"], 6),
        "per_topo_faults": per_topo_faults,
        "shared_pool_overflow_steps": total_ovf_steps,
        "num_iters_exceed_001_breaker": len(per_iter_fault_exceeds_001),
        "iters_exceed_001_sample": per_iter_fault_exceeds_001[:10],
        "final_eval": curve[-1]["eval"] if curve else None,
        "curve": curve,
    }
    return out


def probe_tight_budget_2b(N: int = 4096) -> Dict[str, int]:
    """Probe actual synchronized Unified & per-bucket contact demand on 80/20 flat/box12."""
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    n_l = int(N * 0.8)
    n_h = N - n_l
    c_l_ref = aligned64(3.0 * n_l * Q_CAL["flat"])
    c_h_ref = aligned64(3.0 * n_h * Q_CAL["box12"])
    torch.manual_seed(42)
    probe_acts = [torch.randn((N, 29), device="cuda:0") * 0.8 for _ in range(50)]

    # 1. Probe per-bucket demands
    bspecs = [
        BucketSpec("flat", n_l, "flat", 0, False, False, max(1, c_l_ref // n_l), 256, c_l_ref, "bucket", seed=42),
        BucketSpec("box12", n_h, "flat", 12, False, False, max(1, c_h_ref // n_h), 512, c_h_ref, "bucket", seed=43),
    ]
    benv = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
    benv.reset(seed=42)
    peak_l, peak_h = 0, 0
    for act in probe_acts:
        benv.step(act)
        peak_l = max(peak_l, int(benv.envs[0]._peak_nacon_t[0].item()))
        peak_h = max(peak_h, int(benv.envs[1]._peak_nacon_t[0].item()))
    del benv
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Probe synchronized Unified demand
    c_u_ref = c_l_ref + c_h_ref
    uenv = make_g1_29dof_locomotion_env(
        num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=max(1, c_u_ref // N), njmax_per_world=512,
        naconmax_override=c_u_ref, inactive_asset_policy="midair",
        tier1_active_slots_per_env=[0] * n_l + [12] * n_h,
        sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=42,
    )
    uenv.reset(seed=42)
    peak_u_sync = 0
    for act in probe_acts:
        uenv.step(act)
        peak_u_sync = max(peak_u_sync, int(uenv._peak_nacon_t[0].item()))
    del uenv
    gc.collect()
    torch.cuda.empty_cache()

    # Set C_L = 1.05 * peak_l (clean headroom for 80% flat worlds), and C_total = 0.90 * peak_u_sync
    # so Unified shared pool genuinely overflows during box12 bursts, while Lagrange isolates overflows to box12!
    c_l = aligned64(1.05 * peak_l)
    c_tot_target = aligned64(0.90 * peak_u_sync)
    c_h = aligned64(max(2048, c_tot_target - c_l))
    return {
        "peak_l": peak_l, "peak_h": peak_h, "peak_u_sync": peak_u_sync,
        "c_light": c_l, "c_heavy": c_h, "c_total": c_l + c_h,
    }


def _run_subprocess_job(spec: Dict[str, Any], tmp_json: Path) -> Dict[str, Any]:
    cmd = [sys.executable, __file__, "--worker-spec", json.dumps(spec), "--worker-out", str(tmp_json)]
    p = subprocess.run(cmd, text=True)
    if p.returncode != 0 or not tmp_json.exists():
        return {"status": "CRASH", "spec": spec, "returncode": p.returncode}
    return json.loads(tmp_json.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="all", choices=["all", "2a", "2b", "2c"])
    parser.add_argument("--out", default="results/paper_rev_part2_rtx5880.json")
    parser.add_argument("--worker-spec", default=None)
    parser.add_argument("--worker-out", default=None)
    args = parser.parse_args()

    if args.worker_spec is not None:
        spec = json.loads(args.worker_spec)
        res = run_single_worker(spec)
        Path(args.worker_out).write_text(json.dumps(res, indent=2))
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out_path.read_text()) if out_path.exists() else {"meta": {"started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}, "runs": {}}

    tmp_file = out_path.parent / "_tmp_worker_part2.json"

    jobs: List[Tuple[str, Dict[str, Any]]] = []
    if args.part in ("all", "2c"):
        for arm in ("unified_midair", "lagrange_k3"):
            jobs.append((f"2c_{arm}_N32768_s42", {"task": "2c_large_n_ppo", "arm": arm, "seed": 42, "N": 32768, "iters": 15}))

    if args.part in ("all", "2b"):
        if "probe_2b" not in data:
            print("=== Probing tight contact budget for Part 2B ===")
            data["probe_2b"] = probe_tight_budget_2b(4096)
            out_path.write_text(json.dumps(data, indent=2))
            print("  Probe 2B:", data["probe_2b"])
        p2b = data["probe_2b"]
        for seed in (42, 43, 44):
            for arm in ("R_large_budget_ref", "A_unified_naive_term", "B_unified_compat_timeout", "C_lagrange_naive_term", "D_lagrange_compat_timeout"):
                jobs.append((f"2b_{arm}_s{seed}", {
                    "task": "2b_closed_loop_pillar_b", "arm": arm, "seed": seed, "N": 4096, "iters": 150,
                    "c_light": p2b["c_light"], "c_heavy": p2b["c_heavy"],
                }))

    if args.part in ("all", "2a"):
        for seed in (42, 43, 45):
            for arm in ("unified_rough", "lagrange_rough", "lagrange_native"):
                jobs.append((f"2a_{arm}_s{seed}", {"task": "2a_forced_rough", "arm": arm, "seed": seed, "N": 4096, "iters": 400}))

    for jname, spec in jobs:
        if jname in data["runs"] and data["runs"][jname].get("status") == "OK":
            print(f"[SKIP cached] {jname}")
            continue
        print(f"\n>>> LAUNCHING {jname} <<<", flush=True)
        if tmp_file.exists():
            tmp_file.unlink()
        res = _run_subprocess_job(spec, tmp_file)
        data["runs"][jname] = res
        out_path.write_text(json.dumps(data, indent=2))
        if res.get("status") == "OK":
            fe = res.get("final_eval")
            print(f"<<< DONE {jname}: E2E={res['end_to_end_fps']} FPS | wall={res['train_wall_s']}s | ovf_steps={res['shared_pool_overflow_steps']} | valid={res['valid_transition_ratio']} | eval={fe}", flush=True)
        else:
            print(f"<<< FAILED {jname}: {res}", flush=True)

    data["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    out_path.write_text(json.dumps(data, indent=2))
    print(f"\nALL PART 2 JOBS FINISHED -> {out_path}")


if __name__ == "__main__":
    main()
