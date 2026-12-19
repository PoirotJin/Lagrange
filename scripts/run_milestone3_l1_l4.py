"""Lagrange Core v1.4.2 — Milestone 3 (Stage 3) Flagship End-to-End L1 Training Suite.

Strictly decoupled third-party training using 100% UNMODIFIED `rsl-rl-lib 6.1.0` (`OnPolicyRunner`)
via thin `HumaLabRslRlVecEnv` (zero monkey-patching of rsl-rl!).

Locked Protocol (pre-registered via Milestone 2 /discuss consensus):
  - Workload: 4-Topo shuffled (60% flat / 20% rough / 10% cart / 10% box12), N = 4096, rho = 1.25
    (identical total contact budget C_total = 179,072 across all arms, sync_log = False).
  - Arms (paired interleaved execution):
      G1 (unified_midair)      x 5 seeds (42, 43, 44, 45, 46) x 400 iters (39.32M steps/seed)
      G3 (bucketed_k3_coalesced) x 5 seeds (42, 43, 44, 45, 46) x 400 iters (39.32M steps/seed)
      G2 (bucketed_k4)         x 3 seeds (42, 43, 44)         x 400 iters (39.32M steps/seed)
  - Fault contract: `fault_mode="compat_timeout"`, `max_fault_rate=1e-3` circuit breaker,
    PLUS hard assertion `shared_pool_overflow_steps == 0` across every bucket / unified pool.
  - Pre-registered Time-to-Target thresholds (independent high-capacity 4-topo stratified eval):
      Target-1 = 15.0 weighted return
      Target-2 = 17.5 weighted return
  - Amdahl decomposition: records exact `env_step_s` (inside thin adapter) vs `rsl_rl_other_s`
    (PPO act/update/find_nonfinite/logging) AND excludes all evaluation pauses from `train_wall_s`.
  - Subprocess isolation per run with immediate incremental JSON persistence & resume support.
"""

from __future__ import annotations

import argparse
import importlib.metadata as _meta
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

Q_CAL = {"flat": 28.00, "rough": 31.26, "cart": 28.00, "box12": 90.79}
PRE_REGISTERED_TARGETS = [15.0, 17.5]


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


def make_rsl_cfg(num_steps: int = 24, max_iters: int = 400, seed: int = 42) -> Dict[str, Any]:
    hidden = [256, 256, 128]
    return {
        "seed": seed,
        "num_steps_per_env": num_steps,
        "max_iterations": max_iters,
        "save_interval": 999999,
        "experiment_name": "lagrange_l1",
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


def build_4topo_shuffled(N: int, arch: str, rho: float, seed: int):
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

    # Paired identical logical env topology assignment across all arms for a given seed!
    rng = np.random.RandomState(seed + 1000)
    perm = rng.permutation(N).tolist()
    g_f = perm[:n_f]
    g_r = perm[n_f : n_f + n_r]
    g_c = perm[n_f + n_r : n_f + n_r + n_c]
    g_b = perm[n_f + n_r + n_c :]
    topo_ids = {"flat": g_f, "rough": g_r, "cart": g_c, "box12": g_b}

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
            naconmax_override=c_tot, shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
            tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
            sync_log=False, device="cuda:0", seed=seed,
        )
        return env, 1, c_tot, topo_ids
    elif arch == "bucketed_k4":
        bspecs = [
            BucketSpec("flat", n_f, "flat", 0, False, False, max(1, c_f // n_f), 256, c_f, "bucket", seed=seed, global_env_ids=g_f),
            BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), 256, c_r, "bucket", seed=seed + 1, global_env_ids=g_r),
            BucketSpec("cart", n_c, "flat", 0, True, False, max(1, c_c // n_c), 256, c_c, "bucket", seed=seed + 2, global_env_ids=g_c),
            BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), 512, c_b, "bucket", seed=seed + 3, global_env_ids=g_b),
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
        return env, 4, c_tot, topo_ids
    elif arch == "bucketed_k3_coalesced":
        bspecs = [
            BucketSpec(
                "flat_cart", n_f + n_c, "flat", 0, True, False, max(1, (c_f + c_c) // (n_f + n_c)), 256, c_f + c_c,
                "bucket", seed=seed, global_env_ids=(g_f + g_c),
                tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair",
            ),
            BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), 256, c_r, "bucket", seed=seed + 1, global_env_ids=g_r),
            BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), 512, c_b, "bucket", seed=seed + 2, global_env_ids=g_b),
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
        return env, 3, c_tot, topo_ids
    else:
        raise ValueError(f"Unknown arch={arch}")


class PersistentStratifiedEvaluator:
    """Reusable independent high-capacity 4-topo evaluator (avoids re-building eval envs every checkpoint!)."""

    def __init__(self, n_per_topo: int = 64, eval_seed: int = 999) -> None:
        from humalab.core.sim_env import make_g1_29dof_locomotion_env

        self.n_eval = n_per_topo
        self.eval_seed = eval_seed
        self.weights = {"flat": 0.6, "rough": 0.2, "cart": 0.1, "box12": 0.1}
        topo_defs = [
            ("flat", "flat", 0, False, 128, 256),
            ("rough", "rough", 0, False, 128, 256),
            ("cart", "flat", 0, True, 128, 256),
            ("box12", "flat", 12, False, 256, 512),
        ]
        self.envs = {}
        for tname, tkind, nbox, cart, c_pw, nj_pw in topo_defs:
            self.envs[tname] = make_g1_29dof_locomotion_env(
                num_envs=n_per_topo, terrain_kind=tkind, num_tier1_box_slots=nbox, with_tier2_cart=cart,
                enable_sim2real=False, nacon_per_world=c_pw, njmax_per_world=nj_pw,
                naconmax_override=n_per_topo * c_pw, sync_log=False, device="cuda:0", seed=eval_seed,
            )

    @torch.no_grad()
    def evaluate(self, policy_fn, eval_steps: int = 120) -> Dict[str, Any]:
        per_topo: Dict[str, Any] = {}
        w_ret = 0.0
        w_surv = 0.0
        w_vrmse = 0.0
        for tname, ev in self.envs.items():
            obs, _ = ev.reset(seed=self.eval_seed)
            alive = torch.ones(self.n_eval, dtype=torch.bool, device=ev.device)
            ep_ret = torch.zeros(self.n_eval, device=ev.device)
            vel_sq_sum = torch.zeros(self.n_eval, device=ev.device)
            alive_steps = torch.zeros(self.n_eval, device=ev.device)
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
            w_ret += self.weights[tname] * m_ret
            w_surv += self.weights[tname] * m_surv
            w_vrmse += self.weights[tname] * m_vrmse
        return {
            "weighted_return": round(w_ret, 3),
            "weighted_survival": round(w_surv, 4),
            "weighted_vel_rmse": round(w_vrmse, 4),
            "per_topo": per_topo,
        }


def run_single_training(spec: Dict[str, Any]) -> Dict[str, Any]:
    from rsl_rl.runners import OnPolicyRunner
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv

    arch = spec["arch"]
    seed = int(spec["seed"])
    N = int(spec.get("num_envs", 4096))
    iters = int(spec.get("iters", 400))
    rho = float(spec.get("rho", 1.25))
    num_steps = 24
    eval_every = int(spec.get("eval_every", 25))
    rsl_ver = _meta.version("rsl-rl-lib")

    set_all_seeds(seed)
    t_build0 = time.perf_counter()
    env, K, c_tot, topo_ids = build_4topo_shuffled(N, arch, rho=rho, seed=seed)
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t_build0

    # Measure pure training VRAM BEFORE building persistent evaluator!
    vec_env = HumaLabRslRlVecEnv(
        env, num_steps_per_env=num_steps, fault_mode="compat_timeout",
        max_fault_rate=1e-3, max_consecutive_fault_steps=999999, profile_adapter=True,
    )
    cfg = make_rsl_cfg(num_steps=num_steps, max_iters=iters, seed=seed)
    runner = OnPolicyRunner(vec_env, cfg, log_dir=None, device="cuda:0")

    # Pre-index per-topology GPU fault masks for diagnostic breakdown (explains Unified vs Bucketed qacc_spikes!)
    topo_idx_t = {k: torch.tensor(v, dtype=torch.long, device="cuda:0") for k, v in topo_ids.items()}
    topo_fault_gpu = {k: torch.zeros((), dtype=torch.long, device="cuda:0") for k in topo_ids}

    # Wrap vec_env.step ONLY to record exact env_step wall time & per-topo fault counters (rsl-rl stays 100% untouched!)
    orig_step = vec_env.step
    timing_acc = {"env_step_s": 0.0, "total_eval_s": 0.0}

    def _timed_step(actions):
        ts0 = time.perf_counter()
        out = orig_step(actions)
        timing_acc["env_step_s"] += time.perf_counter() - ts0
        sf = out[3]["sim_fault_mask"]
        for tk, tidx in topo_idx_t.items():
            topo_fault_gpu[tk].add_(sf.index_select(0, tidx).sum(dtype=torch.long))
        return out

    vec_env.step = _timed_step

    # Warm 1 step to record pure-training peak VRAM BEFORE allocating evaluator envs
    evaluator = None
    pure_train_vram_mb = 0.0
    pure_train_torch_mb = 0.0
    curve: List[Dict[str, Any]] = []
    time_to_target: Dict[str, Optional[Dict[str, Any]]] = {str(t): None for t in PRE_REGISTERED_TARGETS}
    eval_iters = set(range(eval_every - 1, iters, eval_every)) | {0, 9, iters - 1}

    torch.cuda.reset_peak_memory_stats()
    env.reset_telemetry()
    t_start = time.perf_counter()

    def _on_iter_end(r_obj, it: int, loss_dict: Dict[str, Any], stats_dict: Dict[str, Any]) -> None:
        nonlocal evaluator, pure_train_vram_mb, pure_train_torch_mb
        torch.cuda.synchronize()
        now = time.perf_counter()
        pure_wall_s = (now - t_start) - timing_acc["total_eval_s"]

        if it == 0:
            # Capture pure training VRAM before persistent evaluator is ever instantiated!
            pure_train_vram_mb = nvidia_smi_mem_mb()
            pure_train_torch_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        if it in eval_iters:
            te0 = time.perf_counter()
            if evaluator is None:
                evaluator = PersistentStratifiedEvaluator(n_per_topo=64, eval_seed=999)
            pol_fn = extract_rsl_policy(r_obj, vec_env)
            ev_res = evaluator.evaluate(pol_fn, eval_steps=120)
            torch.cuda.synchronize()
            timing_acc["total_eval_s"] += time.perf_counter() - te0

            env_steps = (it + 1) * num_steps * N
            pt = {
                "iter": it + 1,
                "env_steps": env_steps,
                "train_wall_s": round(pure_wall_s, 2),
                "env_step_s": round(timing_acc["env_step_s"], 2),
                "rsl_other_s": round(max(0.0, pure_wall_s - timing_acc["env_step_s"]), 2),
                "cum_train_fps": round(env_steps / max(1e-6, pure_wall_s), 1),
                "eval": ev_res,
            }
            curve.append(pt)
            for tgt in PRE_REGISTERED_TARGETS:
                key = str(tgt)
                if time_to_target[key] is None and ev_res["weighted_return"] >= tgt:
                    time_to_target[key] = {
                        "iter": it + 1,
                        "env_steps": env_steps,
                        "train_wall_s": round(pure_wall_s, 2),
                        "eval_return": ev_res["weighted_return"],
                    }

    runner.iteration_callbacks.append(_on_iter_end)
    runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
    torch.cuda.synchronize()
    total_train_wall_s = (time.perf_counter() - t_start) - timing_acc["total_eval_s"]

    # Hard assertion: ZERO shared contact pool overflows across every bucket / unified pool!
    tb = env.get_telemetry_breakdown()
    if "buckets" in tb:
        ovf_total = sum(int(b.get("shared_pool_overflow_steps", 0)) for b in tb["buckets"].values())
        max_peak_ratio = max(float(b.get("shared_pool_peak_ratio", 0.0)) for b in tb["buckets"].values())
    else:
        ovf_total = int(tb.get("shared_pool_overflow_steps", 0))
        max_peak_ratio = float(tb.get("shared_pool_peak_ratio", 0.0))

    ad_stats = vec_env.get_adapter_stats()
    topo_faults = {k: int(v.item()) for k, v in topo_fault_gpu.items()}
    total_env_steps = iters * num_steps * N

    return {
        "status": "OK" if ovf_total == 0 else "OVERFLOW_GATE_FAILED",
        "name": spec["name"],
        "arch": arch,
        "K": K,
        "seed": seed,
        "num_envs": N,
        "iters": iters,
        "rho": rho,
        "c_total": c_tot,
        "rsl_rl_version": rsl_ver,
        "build_s": round(build_s, 2),
        "total_env_steps": total_env_steps,
        "train_wall_s": round(total_train_wall_s, 2),
        "env_step_s": round(timing_acc["env_step_s"], 2),
        "rsl_other_s": round(max(0.0, total_train_wall_s - timing_acc["env_step_s"]), 2),
        "eval_wall_s": round(timing_acc["total_eval_s"], 2),
        "end_to_end_fps": round(total_env_steps / max(1e-6, total_train_wall_s), 1),
        "sim_only_fps": round(total_env_steps / max(1e-6, timing_acc["env_step_s"]), 1),
        "pure_train_vram_mb": round(pure_train_vram_mb, 1),
        "pure_train_torch_mb": round(pure_train_torch_mb, 1),
        "adapter_overhead_ms_per_step": round(ad_stats["adapter_overhead_ms_per_step"], 4),
        "shared_pool_overflow_steps": ovf_total,
        "max_shared_pool_peak_ratio": round(max_peak_ratio, 4),
        "total_fault_env_steps": ad_stats["total_fault_env_steps"],
        "fault_rate": round(ad_stats["fault_rate"], 7),
        "per_topo_fault_env_steps": topo_faults,
        "time_to_target": time_to_target,
        "final_eval": curve[-1]["eval"] if curve else None,
        "curve": curve,
        "telemetry": tb,
    }


def run_subproc(spec: Dict[str, Any], timeout_s: int = 2400) -> Dict[str, Any]:
    cmd = [sys.executable, __file__, "--single-case", json.dumps(spec)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__M3_JSON__:"):
                return json.loads(line[len("__M3_JSON__:") :])
        tail = (proc.stderr or proc.stdout)[-800:]
        return {"status": "CRASH", "name": spec["name"], "arch": spec["arch"], "seed": spec["seed"], "returncode": proc.returncode, "error": tail}
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "name": spec["name"], "arch": spec["arch"], "seed": spec["seed"], "timeout_s": timeout_s}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-case", type=str, default=None)
    parser.add_argument("--out", type=str, default="/content/milestone3_l1_l4.json")
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--max-wall-min", type=float, default=210.0, help="Graceful budget cap in minutes before yielding to M4")
    args = parser.parse_args()

    if args.single_case is not None:
        res = run_single_training(json.loads(args.single_case))
        print("__M3_JSON__:" + json.dumps(res), flush=True)
        return

    out_path = Path(args.out)
    t_suite0 = time.perf_counter()
    if out_path.exists():
        state = json.loads(out_path.read_text())
    else:
        state = {
            "meta": {
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "pre_registered_targets": PRE_REGISTERED_TARGETS,
                "num_envs": 4096,
                "rho": 1.25,
                "iters": args.iters,
                "fault_mode": "compat_timeout",
                "max_fault_rate": 1e-3,
            },
            "runs": [],
        }

    done_names = {r["name"] for r in state["runs"] if r.get("status") == "OK"}

    # Paired interleaved schedule: G1 & G3 x 5 paired seeds FIRST, then G2 x 3 seeds!
    schedule: List[Dict[str, Any]] = []
    for seed in (42, 43, 44, 45, 46):
        schedule.append({"name": f"G1_unified_midair_s{seed}", "arch": "unified_midair", "seed": seed, "iters": args.iters})
        schedule.append({"name": f"G3_lagrange_r3_k3_s{seed}", "arch": "bucketed_k3_coalesced", "seed": seed, "iters": args.iters})
    for seed in (42, 43, 44):
        schedule.append({"name": f"G2_lagrange_k4_s{seed}", "arch": "bucketed_k4", "seed": seed, "iters": args.iters})

    print(f"=== MILESTONE 3 L1 SUITE ({len(schedule)} runs, iters={args.iters}, max_wall_min={args.max_wall_min}) ===", flush=True)
    for idx, sp in enumerate(schedule, 1):
        if sp["name"] in done_names:
            print(f"[{idx}/{len(schedule)}] Skipping already OK: {sp['name']}", flush=True)
            continue
        elapsed_min = (time.perf_counter() - t_suite0) / 60.0
        # Always allow completing an active paired seed (G3 right after G1), only stop before starting a new block!
        if elapsed_min >= args.max_wall_min and not sp["name"].startswith("G3_"):
            print(f"Stopping gracefully at {elapsed_min:.1f} min >= {args.max_wall_min} min (preserving Milestone 4 window).", flush=True)
            break

        print(f"[{idx}/{len(schedule)}] Running {sp['name']} (elapsed={elapsed_min:.1f}m) ...", flush=True)
        res = run_subproc(sp, timeout_s=2400)
        summary = {
            k: res.get(k) for k in (
                "status", "name", "train_wall_s", "env_step_s", "rsl_other_s",
                "end_to_end_fps", "sim_only_fps", "pure_train_vram_mb",
                "shared_pool_overflow_steps", "total_fault_env_steps",
                "per_topo_fault_env_steps", "time_to_target", "final_eval",
            )
        }
        print("  ", json.dumps(summary), flush=True)
        state["runs"].append(res)
        out_path.write_text(json.dumps(state, indent=2))

    state["meta"]["total_wall_s"] = round(time.perf_counter() - t_suite0, 1)
    state["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    out_path.write_text(json.dumps(state, indent=2))
    Path("/content/m3.done").write_text("DONE\n")
    print(f"\n=== MILESTONE 3 COMPLETE in {state['meta']['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
