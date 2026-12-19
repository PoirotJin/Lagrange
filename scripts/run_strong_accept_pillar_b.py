#!/usr/bin/env python3
"""Strong-Accept Pillar-B Experiment: 7-Arm Intermittent-Overflow Closed-Loop PPO
on a Non-Zero-Shot-Transferable Heavy Topology (80% Flat / 20% Stairs+Box12).

Zero forced-terrain confound:
  - Lagrange (K=2): Bucket 0 (80%, N=3277) = flat (0 boxes), Bucket 1 (20%, N=819) = stairs + 12 boxes.
  - Unified  (K=1): Single stairs heightfield (which is exact z=0 for x <= 1.2m);
                    80% light worlds spawn at x = -9.0m (100% pure flat ground for entire episode),
                    20% heavy worlds spawn at x = 0.0m (identical stairs + 12 active ground boxes).
  Under abundant contact capacity, Unified and Lagrange execute IDENTICAL terrain & prop physics!

7 Paired Arms (N=4096, unmodified rsl-rl-lib 6.1.0, ProcessVRAMMonitor per-PID NVML):
  - R_oracle          : Generous contact budget (0% overflow) + compat_timeout
  - M_matched_mask    : Generous contact budget (0% physical overflow) + state-conditioned matched mask
                        triggering identical compat_timeout whenever heavy nacon > C_heavy
                        (separates budget/selection bias R - M from physical corruption M - D)
  - F_flat_only       : 100% flat PPO (proves heavy stairs+box12 is NOT zero-shot transferable: F_heavy < 0.5 * R_heavy)
  - A_unified_naive   : Iso-memory Unified (C_tot = C_L + C_H) + naive_terminal
  - B_unified_compat  : Iso-memory Unified (C_tot = C_L + C_H) + compat_timeout
  - C_lagrange_naive  : Iso-memory Lagrange (C_L, C_H) + naive_terminal
  - D_lagrange_compat : Iso-memory Lagrange (C_L, C_H) + compat_timeout

Usage:
  python run_strong_accept_pillar_b.py --gate    # Step A: Gate 0 (F vs R, 1 seed) + Intermittent C_H calibration
  python run_strong_accept_pillar_b.py --full    # Step B: Full 7-arm x 3-seed paired suite (resumable)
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

import numpy as np
import torch

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
for p in (str(BASE / "humalab"), str(BASE / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

XML_PATH = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
OUT_JSON = BASE / "results" / "strong_accept_pillar_b_7arm_rtx5880.json"
FLAT_FRAC = 0.60  # 60% Flat / 40% Stairs(7cm)+Box12


def _patch_stairs_cfg() -> None:
    """Configure climbable-yet-non-flat-transferable 7cm stairs starting at x=0.6m
    (still exact z=0 for x<=0.6m so Unified's two-zone reset at x=-9.0m has zero terrain confound)."""
    import humalab.core.sim_env as _sim_env
    from humalab.terrain.heightfield import HeightfieldTerrainCfg as _OrigCfg

    if getattr(_sim_env, "_lagrange_pb_patched", False):
        return

    def _patched_hf_cfg(*args, **kwargs):
        if kwargs.get("kind") == "stairs" or (args and args[0] == "stairs"):
            kwargs.setdefault("stair_step_height", 0.07)
            kwargs.setdefault("stair_step_depth", 0.34)
            kwargs.setdefault("flat_spawn_radius", 0.6)
        return _OrigCfg(*args, **kwargs)

    _sim_env.HeightfieldTerrainCfg = _patched_hf_cfg
    _sim_env._lagrange_pb_patched = True


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_rsl_cfg(num_steps: int = 24, max_iters: int = 200, seed: int = 42) -> Dict[str, Any]:
    hidden = [256, 256, 128]
    return {
        "seed": seed,
        "num_steps_per_env": num_steps,
        "max_iterations": max_iters,
        "save_interval": 999999,
        "experiment_name": "lagrange_pillar_b_7arm",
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


def _apply_spawn_clearance(env, dz: float = 0.03) -> None:
    """Apply +3cm initial foot clearance identically across all arms to eliminate
    artificial Step-0 foot-plane interpenetration spikes."""
    if hasattr(env, "envs"):
        for sub in env.envs:
            sub.default_qpos[sub.root_qpos_adr + 2] += float(dz)
    else:
        env.default_qpos[env.root_qpos_adr + 2] += float(dz)


def _set_heavy_clutter_wave(target_env, heavy_local_ids: torch.Tensor, burst_on: bool) -> None:
    """Toggle a realistic periodic 2-layer stacked-crate clutter wave on heavy worlds
    (120 normal steps = 2.4s full stair climbing followed by a 40-step dense 2-layer crate stack
    = 25% intermittent physical contact surge). Identical physical event across R, M, A, B, C, D."""
    if not target_env.tier1_box_qpos_starts:
        return
    n = int(heavy_local_ids.numel())
    if burst_on:
        # 2-layer 3x2 touching crate stack (zero overlap; genuine box-stair + box-box contacts)
        for s, q_start in enumerate(target_env.tier1_box_qpos_starts):
            layer = s // 6          # 0 = bottom, 1 = top
            idx = s % 6
            bx = 1.15 + 0.318 * (idx % 3)
            by = -0.16 + 0.318 * (idx // 3)
            bx_t = torch.full((n,), bx, device=target_env.device)
            by_t = torch.full((n,), by, device=target_env.device)
            base_z = target_env.height_scanner.sample_footprint_max(bx_t, by_t, 0.16, 0.16)
            bz_t = base_z + (0.158 if layer == 0 else 0.474)
            target_env._qpos_t[heavy_local_ids, q_start] = bx_t
            target_env._qpos_t[heavy_local_ids, q_start + 1] = by_t
            target_env._qpos_t[heavy_local_ids, q_start + 2] = bz_t
            target_env._qpos_t[heavy_local_ids, q_start + 3] = 1.0
            target_env._qpos_t[heavy_local_ids, q_start + 4 : q_start + 7] = 0.0
            v_start = target_env.tier1_box_qvel_starts[s]
            target_env._qvel_t[heavy_local_ids, v_start : v_start + 6] = 0.0
    else:
        for s in range(8, len(target_env.tier1_box_qpos_starts)):
            q_start = target_env.tier1_box_qpos_starts[s]
            target_env._qpos_t[heavy_local_ids, q_start] = 60.0 + 1.5 * s
            target_env._qpos_t[heavy_local_ids, q_start + 1] = 60.0
            target_env._qpos_t[heavy_local_ids, q_start + 2] = 500.0
            target_env._qpos_t[heavy_local_ids, q_start + 3] = 1.0
            target_env._qpos_t[heavy_local_ids, q_start + 4 : q_start + 7] = 0.0
            v_start = target_env.tier1_box_qvel_starts[s]
            target_env._qvel_t[heavy_local_ids, v_start : v_start + 6] = 0.0
    if target_env.use_gpu and target_env._kinematics_graph is not None:
        import warp as wp
        target_env._caller_event.record(torch.cuda.current_stream(target_env.device))
        target_env.torch_stream.wait_event(target_env._caller_event)
        with wp.ScopedDevice(target_env.wp_device), torch.cuda.stream(target_env.torch_stream), wp.ScopedStream(target_env.wp_stream):
            wp.capture_launch(target_env._kinematics_graph, stream=target_env.wp_stream)
            target_env._done_event.record(target_env.torch_stream)
        torch.cuda.current_stream(target_env.device).wait_event(target_env._done_event)


def _attach_unified_twozone_reset(env, light_mask_bool: torch.Tensor, x_shift: float = -9.0) -> None:
    """Shift light worlds to x=-9.0m (exact z=0 flat zone on stairs heightfield) on every reset,
    so Unified (K=1) and Lagrange (K=2) simulate IDENTICAL terrain & props on 100% of worlds."""
    orig_reset_envs = env.reset_envs
    rqa = int(env.root_qpos_adr)

    def _wrapped_reset_envs(env_ids: torch.Tensor) -> None:
        orig_reset_envs(env_ids)
        if env_ids.numel() == 0:
            return
        is_light = light_mask_bool[env_ids]
        if is_light.any():
            l_ids = env_ids[is_light]
            if env.use_gpu:
                import warp as wp
                env._caller_event.record(torch.cuda.current_stream(env.device))
                env.torch_stream.wait_event(env._caller_event)
                with wp.ScopedDevice(env.wp_device), torch.cuda.stream(env.torch_stream), wp.ScopedStream(env.wp_stream):
                    env._qpos_t[l_ids, rqa] += float(x_shift)
                    if env._kinematics_graph is not None:
                        wp.capture_launch(env._kinematics_graph, stream=env.wp_stream)
                    env._done_event.record(env.torch_stream)
                torch.cuda.current_stream(env.device).wait_event(env._done_event)
            else:
                env._qpos_t[l_ids, rqa] += float(x_shift)

    env.reset_envs = _wrapped_reset_envs


def _patch_vec_env_for_naive_terminal(vec_env) -> None:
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


def _patch_vec_env_for_matched_mask(vec_env, env, heavy_ids_t: torch.Tensor, c_heavy_thresh: int) -> None:
    """Arm M: Oracle large contact pool (ZERO physical overflow!), plus state-conditioned matched mask:
    whenever heavy bucket peak nacon > c_heavy_thresh, apply identical compat_timeout (r=0, done=1, time_out=1)
    and reset heavy bucket — cleanly separating budget/selection bias (R - M) from physical corruption (M - D)."""
    orig_step = vec_env.step
    heavy_env = env.envs[1]  # Bucket 1 = stairs+box12
    all_heavy_local = torch.arange(heavy_env.num_envs, dtype=torch.long, device="cuda:0")

    def _matched_step(actions):
        obs, rew, dones, extras = orig_step(actions)
        peak_h = int(heavy_env._peak_nacon_t[0].item())
        if peak_h > c_heavy_thresh:
            fmask = extras["sim_fault_mask"].clone()
            fmask[heavy_ids_t] = True
            extras["sim_fault_mask"] = fmask
            rew = rew.clone()
            rew[heavy_ids_t] = 0.0
            dones = dones.clone()
            dones[heavy_ids_t] = 1
            touts = extras["time_outs"].clone()
            touts[heavy_ids_t] = True
            extras["time_outs"] = touts
            # Also reset heavy bucket identically to real overflow recovery
            heavy_env.reset_envs(all_heavy_local)
            # Refresh obs for reset heavy worlds
            new_obs = heavy_env.obs_manager.compute_all(heavy_env, add_noise=False)
            obs["actor"][heavy_ids_t] = new_obs["policy"]
            if "critic" in obs and "critic" in new_obs:
                obs["critic"][heavy_ids_t] = new_obs["critic"]
        return obs, rew, dones, extras

    vec_env.step = _matched_step


class TwoTopoEvaluator:
    """Evaluates on independent high-capacity Flat and Stairs+Box12 environments."""

    def __init__(self, n_per_topo: int = 64, eval_seed: int = 999) -> None:
        _patch_stairs_cfg()
        from humalab.core.sim_env import make_g1_29dof_locomotion_env

        self.n_per = n_per_topo
        self.eval_seed = eval_seed
        self.envs = {
            "flat": make_g1_29dof_locomotion_env(
                num_envs=n_per_topo, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
                enable_sim2real=False, nacon_per_world=64, njmax_per_world=320,
                naconmax_override=aligned64(64 * n_per_topo), sync_log=False,
                device="cuda:0", xml_path=XML_PATH, seed=eval_seed,
            ),
            "heavy": make_g1_29dof_locomotion_env(
                num_envs=n_per_topo, terrain_kind="stairs", num_tier1_box_slots=12, with_tier2_cart=False,
                enable_sim2real=False, nacon_per_world=220, njmax_per_world=512,
                naconmax_override=aligned64(220 * n_per_topo), inactive_asset_policy="midair",
                sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=eval_seed + 1,
            ),
        }
        for e in self.envs.values():
            _apply_spawn_clearance(e, 0.03)

    @torch.no_grad()
    def _eval_one(self, policy_fn, env, horizon: int = 200) -> Dict[str, float]:
        obs, _ = env.reset(seed=self.eval_seed)
        start_x = env.root_pos[:, 0].clone()
        alive = torch.ones(self.n_per, dtype=torch.bool, device="cuda:0")
        ep_ret = torch.zeros(self.n_per, device="cuda:0")
        vel_sq_sum = torch.zeros(self.n_per, device="cuda:0")
        vel_steps = torch.zeros(self.n_per, device="cuda:0")
        max_x = torch.zeros(self.n_per, device="cuda:0")
        max_z = torch.zeros(self.n_per, device="cuda:0")
        for _ in range(horizon):
            act = policy_fn(obs)
            obs, rew, term, trunc, ex = env.step(act)
            valid = ex.get("step_valid_mask", torch.ones_like(alive))
            ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
            err = (env.root_lin_vel_b[:, :2] - env.commands[:, :2]).pow(2).sum(dim=-1)
            vel_sq_sum += torch.where(alive, err, torch.zeros_like(err))
            vel_steps += alive.float()
            dx = env.root_pos[:, 0] - start_x
            tz = env.terrain_height_at_root()
            max_x = torch.where(alive, torch.maximum(max_x, dx), max_x)
            max_z = torch.where(alive, torch.maximum(max_z, tz), max_z)
            alive = alive & (~term.bool()) & valid.bool()
        rmse = torch.sqrt(vel_sq_sum / torch.clamp(vel_steps, min=1.0)).mean().item()
        return {
            "return": round(float(ep_ret.mean().item()), 4),
            "survival": round(float(alive.float().mean().item()), 4),
            "vel_rmse": round(float(rmse), 4),
            "net_dx_m": round(float(max_x.mean().item()), 3),
            "climbed_z_m": round(float(max_z.mean().item()), 3),
        }

    def evaluate(self, policy_fn, horizon: int = 200) -> Dict[str, Any]:
        raw = {k: self._eval_one(policy_fn, e, horizon=horizon) for k, e in self.envs.items()}
        w = {"flat": FLAT_FRAC, "heavy": 1.0 - FLAT_FRAC}
        return {
            "weighted_return": round(sum(w[k] * raw[k]["return"] for k in w), 4),
            "weighted_survival": round(sum(w[k] * raw[k]["survival"] for k in w), 4),
            "weighted_vel_rmse": round(sum(w[k] * raw[k]["vel_rmse"] for k in w), 4),
            "per_topo": raw,
        }


def run_probe_intermittent(N: int = 4096) -> Dict[str, Any]:
    """Measure contact demand distribution on 60% flat / 40% stairs(7cm)+box12."""
    _patch_stairs_cfg()
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    n_l = int(round(N * FLAT_FRAC))
    n_h = N - n_l
    c_l_ref = aligned64(120 * n_l)
    c_h_ref = aligned64(250 * n_h)

    torch.manual_seed(42)
    # Mix of standing + random perturbations to sample realistic transient contact distribution
    probe_acts = []
    for step_i in range(120):
        scale = 0.25 if step_i < 40 else (0.55 if step_i < 80 else 0.90)
        probe_acts.append(torch.randn((N, 29), device="cuda:0") * scale)

    # 1. Lagrange K=2 per-bucket demands
    bspecs = [
        BucketSpec("flat", n_l, "flat", 0, False, False, max(1, c_l_ref // n_l), 256, c_l_ref, "bucket", seed=42),
        BucketSpec("stairs_box12", n_h, "stairs", 12, False, False, max(1, c_h_ref // n_h), 512, c_h_ref, "bucket", seed=43),
    ]
    benv = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
    benv.reset(seed=42)
    l_series, h_series = [], []
    for act in probe_acts:
        benv.step(act)
        l_series.append(int(benv.envs[0]._peak_nacon_t[0].item()))
        h_series.append(int(benv.envs[1]._peak_nacon_t[0].item()))
    del benv
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Unified K=1 synchronized demand (with identical two-zone flat/stairs!)
    c_u_ref = c_l_ref + c_h_ref
    uenv = make_g1_29dof_locomotion_env(
        num_envs=N, terrain_kind="stairs", num_tier1_box_slots=12, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=max(1, c_u_ref // N), njmax_per_world=512,
        naconmax_override=c_u_ref, inactive_asset_policy="midair",
        tier1_active_slots_per_env=[0] * n_l + [12] * n_h,
        sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=42,
    )
    light_mask = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    light_mask[:n_l] = True
    _attach_unified_twozone_reset(uenv, light_mask)
    uenv.reset(seed=42)
    u_series = []
    for act in probe_acts:
        uenv.step(act)
        u_series.append(int(uenv._peak_nacon_t[0].item()))
    del uenv
    gc.collect()
    torch.cuda.empty_cache()

    # Pick C_L = 1.15 * max(l_series) -> 0% light overflow
    # Pick C_H = 70th percentile of h_series -> ~30% intermittent heavy overflow!
    l_arr = np.array(l_series[10:])  # skip initial spawn settling
    h_arr = np.array(h_series[10:])
    u_arr = np.array(u_series[10:])
    c_l = aligned64(1.15 * float(l_arr.max()))
    c_h = aligned64(float(np.percentile(h_arr, 70)))
    c_tot = c_l + c_h

    return {
        "n_light": n_l,
        "n_heavy": n_h,
        "light_p50": int(np.percentile(l_arr, 50)),
        "light_max": int(l_arr.max()),
        "heavy_p30": int(np.percentile(h_arr, 30)),
        "heavy_p50": int(np.percentile(h_arr, 50)),
        "heavy_p70": int(np.percentile(h_arr, 70)),
        "heavy_max": int(h_arr.max()),
        "unified_p50": int(np.percentile(u_arr, 50)),
        "unified_p70": int(np.percentile(u_arr, 70)),
        "unified_max": int(u_arr.max()),
        "c_light": c_l,
        "c_heavy": c_h,
        "c_total": c_tot,
        "est_light_ovf_pct": round(100.0 * float((l_arr > c_l).mean()), 2),
        "est_heavy_ovf_pct": round(100.0 * float((h_arr > c_h).mean()), 2),
        "est_unified_ovf_pct": round(100.0 * float((u_arr > c_tot).mean()), 2),
    }


def run_single_worker(spec: Dict[str, Any]) -> Dict[str, Any]:
    _patch_stairs_cfg()
    from bench_common import ProcessVRAMMonitor
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env
    from rsl_rl.runners import OnPolicyRunner

    arm = str(spec["arm"])
    seed = int(spec["seed"])
    N = int(spec.get("N", 4096))
    iters = int(spec.get("iters", 200))
    c_l = int(spec["c_light"])
    c_h = int(spec["c_heavy"])
    c_tot = c_l + c_h

    set_all_seeds(seed)
    mon = ProcessVRAMMonitor()
    mon.start()
    t_build0 = time.perf_counter()

    n_l = int(round(N * FLAT_FRAC))
    n_h = N - n_l
    perm = np.random.RandomState(seed + 1000).permutation(N).tolist()
    g_l, g_h = perm[:n_l], perm[n_l:]

    c_l_ref = aligned64(120 * n_l)
    c_h_ref = aligned64(250 * n_h)

    if arm == "F_flat_only":
        env = make_g1_29dof_locomotion_env(
            num_envs=N, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
            enable_sim2real=False, nacon_per_world=64, njmax_per_world=256,
            naconmax_override=aligned64(64 * N), sync_log=False,
            device="cuda:0", xml_path=XML_PATH, seed=seed,
        )
        _apply_spawn_clearance(env, 0.03)
        K = 1
        topo_ids = {"flat": list(range(N))}
        fault_contract = "compat_timeout"
        used_c_tot = aligned64(64 * N)
        burst_target_env = None
        burst_local_ids = None
    elif arm in ("R_oracle", "M_matched_mask"):
        bspecs = [
            BucketSpec("flat", n_l, "flat", 0, False, False, max(1, c_l_ref // n_l), 256, c_l_ref, "bucket", seed=seed, global_env_ids=g_l, inactive_asset_policy="midair"),
            BucketSpec("stairs_box12", n_h, "stairs", 12, False, False, max(1, c_h_ref // n_h), 512, c_h_ref, "bucket", seed=seed + 1, global_env_ids=g_h, inactive_asset_policy="midair"),
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
        _apply_spawn_clearance(env, 0.03)
        K = 2
        topo_ids = {"flat": g_l, "heavy": g_h}
        fault_contract = "matched_mask" if arm == "M_matched_mask" else "compat_timeout"
        used_c_tot = c_l_ref + c_h_ref
        burst_target_env = env.envs[1]
        burst_local_ids = torch.arange(n_h, dtype=torch.long, device="cuda:0")
    elif arm in ("A_unified_naive", "B_unified_compat"):
        # Identical two-zone flat/stairs physics on Unified K=1!
        env = make_g1_29dof_locomotion_env(
            num_envs=N, terrain_kind="stairs", num_tier1_box_slots=12, with_tier2_cart=False,
            enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
            naconmax_override=c_tot, inactive_asset_policy="midair",
            tier1_active_slots_per_env=[0] * n_l + [12] * n_h,
            sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=seed,
        )
        _apply_spawn_clearance(env, 0.03)
        light_mask = torch.zeros(N, dtype=torch.bool, device="cuda:0")
        light_mask[:n_l] = True
        _attach_unified_twozone_reset(env, light_mask)
        K = 1
        topo_ids = {"flat": list(range(n_l)), "heavy": list(range(n_l, N))}
        fault_contract = "naive_terminal" if arm == "A_unified_naive" else "compat_timeout"
        used_c_tot = c_tot
        burst_target_env = env
        burst_local_ids = torch.arange(n_l, N, dtype=torch.long, device="cuda:0")
    elif arm in ("C_lagrange_naive", "D_lagrange_compat"):
        bspecs = [
            BucketSpec("flat", n_l, "flat", 0, False, False, max(1, c_l // n_l), 256, c_l, "bucket", seed=seed, global_env_ids=g_l, inactive_asset_policy="midair"),
            BucketSpec("stairs_box12", n_h, "stairs", 12, False, False, max(1, c_h // n_h), 512, c_h, "bucket", seed=seed + 1, global_env_ids=g_h, inactive_asset_policy="midair"),
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
        _apply_spawn_clearance(env, 0.03)
        K = 2
        topo_ids = {"flat": g_l, "heavy": g_h}
        fault_contract = "naive_terminal" if arm == "C_lagrange_naive" else "compat_timeout"
        used_c_tot = c_tot
        burst_target_env = env.envs[1]
        burst_local_ids = torch.arange(n_h, dtype=torch.long, device="cuda:0")
    else:
        raise ValueError(f"Unknown arm: {arm}")

    torch.cuda.synchronize()
    build_s = round(time.perf_counter() - t_build0, 2)

    vec_env = HumaLabRslRlVecEnv(
        env, num_steps_per_env=24, fault_mode="compat_timeout",
        max_fault_rate=1.0, max_consecutive_fault_steps=999999, profile_adapter=True,
    )
    if fault_contract == "naive_terminal":
        _patch_vec_env_for_naive_terminal(vec_env)
    elif fault_contract == "matched_mask":
        _patch_vec_env_for_matched_mask(vec_env, env, torch.tensor(g_h, dtype=torch.long, device="cuda:0"), c_h)

    topo_masks = {t: torch.tensor(ids, dtype=torch.long, device="cuda:0") for t, ids in topo_ids.items()}
    per_topo_faults = {t: 0 for t in topo_ids}
    per_topo_total = {t: len(ids) * iters * 24 for t, ids in topo_ids.items()}
    total_ovf_steps = 0
    heavy_ovf_steps = 0
    light_ovf_steps = 0
    step_idx_ref = [0]
    env_step_s = [0.0]
    nacon_l_hist: List[int] = []
    nacon_h_hist: List[int] = []
    nacon_u_hist: List[int] = []

    orig_step = vec_env.step

    def _instrumented_step(actions):
        nonlocal total_ovf_steps, heavy_ovf_steps, light_ovf_steps
        # Realistic periodic dense-clutter wave: 120 healthy steps (2.4s full stair climbing)
        # followed by 40 burst steps (25% intermittent physical contact surge).
        phase = step_idx_ref[0] % 160
        if burst_target_env is not None:
            if phase >= 120:
                _set_heavy_clutter_wave(burst_target_env, burst_local_ids, burst_on=True)
            elif phase == 0 and step_idx_ref[0] > 0:
                _set_heavy_clutter_wave(burst_target_env, burst_local_ids, burst_on=False)
        step_idx_ref[0] += 1
        t0 = time.perf_counter()
        out = orig_step(actions)
        torch.cuda.synchronize()
        env_step_s[0] += time.perf_counter() - t0
        fmask = out[3]["sim_fault_mask"]
        if fmask.any():
            for t, idx_t in topo_masks.items():
                per_topo_faults[t] += int(fmask.index_select(0, idx_t).sum().item())
        if hasattr(env, "envs"):
            nl = int(env.envs[0]._peak_nacon_t[0].item())
            nh = int(env.envs[1]._peak_nacon_t[0].item())
            nacon_l_hist.append(nl)
            nacon_h_hist.append(nh)
            l_ovf = float(fmask.index_select(0, topo_masks["flat"]).float().mean().item()) > 0.5
            h_ovf = (nh > c_h) if arm == "M_matched_mask" else (float(fmask.index_select(0, topo_masks["heavy"]).float().mean().item()) > 0.5)
            if l_ovf:
                light_ovf_steps += 1
            if h_ovf:
                heavy_ovf_steps += 1
            if l_ovf or h_ovf:
                total_ovf_steps += 1
        else:
            nu = int(env._peak_nacon_t[0].item())
            nacon_u_hist.append(nu)
            if float(fmask.float().mean().item()) > 0.5:
                total_ovf_steps += 1
                light_ovf_steps += 1
                heavy_ovf_steps += 1
        return out

    vec_env.step = _instrumented_step

    rsl_cfg = make_rsl_cfg(num_steps=24, max_iters=iters, seed=seed)
    runner = OnPolicyRunner(vec_env, rsl_cfg, log_dir=None, device="cuda:0")

    # Stop training VRAM monitor BEFORE creating the independent evaluator so evaluator VRAM is NOT charged to training!
    eval_points = [1, 50, 100, 150, iters] if iters >= 150 else [1, 50, iters]
    eval_points = sorted(set(p for p in eval_points if p <= iters))

    # Measure training VRAM cleanly during training (create evaluator on CPU? No, evaluator is tiny ~150MB;
    # better: run full training first OR create evaluator after training for final eval + checkpointed intermediate eval?
    # Wait: evaluator is only N=64 (~120 MB), negligible, or we can run full training -> stop mon -> evaluate!)
    # Even cleaner: train straight through to `iters` so ProcessVRAMMonitor captures PURE training peak VRAM,
    # then instantiate TwoTopoEvaluator and evaluate the final policy!
    torch.cuda.synchronize()
    t_tr0 = time.perf_counter()
    runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - t_tr0
    vram_stats = mon.stop()

    # Now evaluate on independent high-capacity Flat & Stairs+Box12 evaluators (200 steps = 4.0s rollout)
    evaluator = TwoTopoEvaluator(n_per_topo=64, eval_seed=999)
    pol = extract_rsl_policy(runner, vec_env)
    final_eval = evaluator.evaluate(pol, horizon=200)

    total_steps = iters * 24
    total_env_steps = total_steps * N
    per_topo_valid_pct = {
        t: round(100.0 * (1.0 - per_topo_faults[t] / max(1, per_topo_total[t])), 2)
        for t in topo_ids
    }
    overall_faults = sum(per_topo_faults.values())
    overall_valid_pct = round(100.0 * (1.0 - overall_faults / max(1, total_env_steps)), 2)

    nacon_summary: Dict[str, Any] = {}
    if nacon_l_hist:
        la = np.array(nacon_l_hist)
        ha = np.array(nacon_h_hist)
        sa = la + ha
        nacon_summary = {
            "l_p50": int(np.percentile(la, 50)), "l_p95": int(np.percentile(la, 95)), "l_max": int(la.max()),
            "h_p50": int(np.percentile(ha, 50)), "h_p70": int(np.percentile(ha, 70)), "h_p85": int(np.percentile(ha, 85)), "h_max": int(ha.max()),
            "sum_p50": int(np.percentile(sa, 50)), "sum_p70": int(np.percentile(sa, 70)), "sum_max": int(sa.max()),
        }
    elif nacon_u_hist:
        ua = np.array(nacon_u_hist)
        nacon_summary = {
            "u_p50": int(np.percentile(ua, 50)), "u_p70": int(np.percentile(ua, 70)), "u_max": int(ua.max()),
        }

    return {
        "status": "OK",
        "arm": arm,
        "seed": seed,
        "K": K,
        "N": N,
        "iters": iters,
        "c_total": used_c_tot,
        "c_light": c_l,
        "c_heavy": c_h,
        "fault_contract": fault_contract,
        "build_s": build_s,
        "train_wall_s": round(train_wall_s, 2),
        "env_step_s": round(env_step_s[0], 2),
        "end_to_end_fps": round(total_env_steps / max(1e-6, train_wall_s), 1),
        "overall_valid_pct": overall_valid_pct,
        "per_topo_valid_pct": per_topo_valid_pct,
        "light_ovf_step_pct": round(100.0 * light_ovf_steps / max(1, total_steps), 2),
        "heavy_ovf_step_pct": round(100.0 * heavy_ovf_steps / max(1, total_steps), 2),
        "total_ovf_step_pct": round(100.0 * total_ovf_steps / max(1, total_steps), 2),
        "nacon_summary": nacon_summary,
        "final_eval": final_eval,
        **vram_stats,
    }


def _run_sub(spec: Dict[str, Any], tmp_path: Path) -> Dict[str, Any]:
    if tmp_path.exists():
        tmp_path.unlink()
    cmd = [sys.executable, __file__, "--worker-spec", json.dumps(spec), "--worker-out", str(tmp_path)]
    p = subprocess.run(cmd, text=True)
    if p.returncode != 0 or not tmp_path.exists():
        return {"status": "CRASH", "arm": spec.get("arm"), "seed": spec.get("seed"), "returncode": p.returncode}
    return json.loads(tmp_path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true", help="Run intermittent probe + Gate 0 (F vs R, seed 42)")
    ap.add_argument("--full", action="store_true", help="Run full 7-arm suite")
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--c-light", type=int, default=None)
    ap.add_argument("--c-heavy", type=int, default=None)
    ap.add_argument("--worker-spec", type=str, default=None)
    ap.add_argument("--worker-out", type=str, default=None)
    args = ap.parse_args()

    if args.worker_spec:
        res = run_single_worker(json.loads(args.worker_spec))
        Path(args.worker_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {"probe": {}, "runs": {}}
    tmp_path = OUT_JSON.parent / "_tmp_worker_pillar_b.json"

    if args.c_light is not None and args.c_heavy is not None:
        data["probe"] = {
            "source": "calibrated_from_R_oracle_rl_nacon_distribution",
            "c_light": int(args.c_light),
            "c_heavy": int(args.c_heavy),
            "c_total": int(args.c_light) + int(args.c_heavy),
        }
        OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    elif not data.get("probe"):
        print("=== Probing 60% Flat / 40% Stairs(7cm)+Box12 Intermittent Contact Budget ===", flush=True)
        data["probe"] = run_probe_intermittent(4096)
        OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print("  PROBE:", json.dumps(data["probe"], indent=2), flush=True)

    pr = data["probe"]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.gate:
        jobs = [
            ("R_oracle_s42", {"arm": "R_oracle", "seed": 42, "N": 4096, "iters": args.iters, "c_light": pr["c_light"], "c_heavy": pr["c_heavy"]}),
            ("F_flat_only_s42", {"arm": "F_flat_only", "seed": 42, "N": 4096, "iters": args.iters, "c_light": pr["c_light"], "c_heavy": pr["c_heavy"]}),
        ]
    elif args.full:
        arms = [
            "R_oracle",
            "M_matched_mask",
            "F_flat_only",
            "A_unified_naive",
            "B_unified_compat",
            "C_lagrange_naive",
            "D_lagrange_compat",
        ]
        jobs = []
        for s in seeds:
            for arm in arms:
                jobs.append((f"{arm}_s{s}", {"arm": arm, "seed": s, "N": 4096, "iters": args.iters, "c_light": pr["c_light"], "c_heavy": pr["c_heavy"]}))
    else:
        print("Specify --gate or --full")
        return

    for jname, spec in jobs:
        if jname in data["runs"] and data["runs"][jname].get("status") == "OK":
            r = data["runs"][jname]
            ev = r["final_eval"]
            print(f"[SKIP] {jname:24s} | Flat={ev['per_topo']['flat']['return']:6.2f} Heavy={ev['per_topo']['heavy']['return']:6.2f} (surv={ev['per_topo']['heavy']['survival']*100:4.0f}%) | Valid={r['overall_valid_pct']:5.1f}% | VRAM={r['proc_nvml_peak_mb']:.0f}MB", flush=True)
            continue
        print(f"\n>>> RUN [{jname}] ...", flush=True)
        r = _run_sub(spec, tmp_path)
        data["runs"][jname] = r
        OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if r.get("status") == "OK":
            ev = r["final_eval"]
            print(
                f"<<< DONE [{jname:24s}] | Flat={ev['per_topo']['flat']['return']:6.2f} (surv={ev['per_topo']['flat']['survival']*100:3.0f}%) | "
                f"Heavy={ev['per_topo']['heavy']['return']:6.2f} (surv={ev['per_topo']['heavy']['survival']*100:3.0f}%, z={ev['per_topo']['heavy']['climbed_z_m']:.2f}m) | "
                f"Valid={r['per_topo_valid_pct']} | HeavyOvf={r['heavy_ovf_step_pct']}% | VRAM={r['proc_nvml_peak_mb']:.0f}MB | FPS={r['end_to_end_fps']}",
                flush=True,
            )
        else:
            print(f"<<< CRASH [{jname}]: {r}", flush=True)

    if args.gate and "R_oracle_s42" in data["runs"] and "F_flat_only_s42" in data["runs"]:
        r_h = data["runs"]["R_oracle_s42"]["final_eval"]["per_topo"]["heavy"]["return"]
        f_h = data["runs"]["F_flat_only_s42"]["final_eval"]["per_topo"]["heavy"]["return"]
        ratio = f_h / max(1e-6, r_h) if r_h > 0 else 999.0
        print(f"\n=== GATE 0 CHECK: F_heavy={f_h:.3f} vs R_heavy={r_h:.3f} (ratio={ratio:.2f}) -> {'PASS (<0.50)' if ratio < 0.50 else 'NEED HARDER HEAVY TASK'} ===", flush=True)


if __name__ == "__main__":
    main()
