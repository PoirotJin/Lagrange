"""Lagrange Revision Part 1:
  1A. Fixed-Action Physical Equivalence Check (Unified-Rough vs Lagrange-Rough vs Lagrange-Native, njmax=512 vs 256)
  1B. Compiler Core Ablation (K=1 vs K=4 Naive Per-Topo vs Greedy No-eta vs Greedy Prior vs Lagrange Calibrated)
      on 4-Topo (4k..65k), 8-Topo (with 8-candidate Spearman rank corr), and 10-Topo, plus RTX 5880 Ada eta calibration.
  1C. Pillar-B Three-Layer Overflow Audit (Engine pool alarm vs Physical light-world contact/state corruption vs Policy invalidation).

Designed to run in fresh subprocesses or clean GPU phases on motionfarm (RTX 5880 Ada 48 GB).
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
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

Q_CAL = {"flat": 28.00, "rough": 31.26, "cart": 28.00, "box12": 90.79}
XML_PATH = os.environ.get("LAGRANGE_G1_XML") or None


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def nvml_mem_mb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    return float(out.strip().splitlines()[0])


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


# =============================================================================
# PART 1A: Fixed-Action Physical Equivalence Check
# =============================================================================
def _extract_robot_state_unified(env) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return robot-only (qpos[:, :36], qvel[:, :35], qacc[:, :35], nefc[:]) on GPU."""
    return (
        env._qpos_t[:, :36].clone(),
        env._qvel_t[:, :35].clone(),
        env._qacc_t[:, :35].clone(),
        env._nefc_t.clone(),
    )


def _extract_robot_state_bucketed(benv) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qpos = benv._merge_bucket_tensors([e._qpos_t[:, :36] for e in benv.envs]).clone()
    qvel = benv._merge_bucket_tensors([e._qvel_t[:, :35] for e in benv.envs]).clone()
    qacc = benv._merge_bucket_tensors([e._qacc_t[:, :35] for e in benv.envs]).clone()
    nefc = benv._merge_bucket_tensors([e._nefc_t for e in benv.envs]).clone()
    return qpos, qvel, qacc, nefc


def _sync_initial_state_from_unified(unified_env, target_benv, topo_ids: Dict[str, List[int]]) -> None:
    """Copy EXACT initial robot + active prop state and commands from unified_env into target_benv."""
    import mujoco_warp as mjw
    import warp as wp

    # Copy commands and base robot qpos/qvel into each bucket so t=0 is bit-identical!
    u_qpos = unified_env._qpos_t.clone()
    u_qvel = unified_env._qvel_t.clone()
    u_cmds = unified_env.commands.clone()

    for spec, e, gids in zip(target_benv.bucket_specs, target_benv.envs, target_benv._bucket_gids_t):
        # Reset bucket first so inactive props sit in clean midair/parked state
        e.reset(seed=42)
        # Copy robot qpos[:36], qvel[:35], commands
        e._qpos_t[:, :36].copy_(u_qpos.index_select(0, gids)[:, :36])
        e._qvel_t[:, :35].copy_(u_qvel.index_select(0, gids)[:, :35])
        e.commands.copy_(u_cmds.index_select(0, gids))
        # Copy active box qpos/qvel if bucket has boxes
        if spec.num_tier1_box_slots > 0 and len(e.tier1_box_qpos_starts) > 0:
            for u_qa, b_qa, u_va, b_va in zip(
                unified_env.tier1_box_qpos_starts,
                e.tier1_box_qpos_starts,
                unified_env.tier1_box_qvel_starts,
                e.tier1_box_qvel_starts,
            ):
                e._qpos_t[:, b_qa : b_qa + 7].copy_(u_qpos.index_select(0, gids)[:, u_qa : u_qa + 7])
                e._qvel_t[:, b_va : b_va + 6].copy_(u_qvel.index_select(0, gids)[:, u_va : u_va + 6])
        # Copy active cart qpos/qvel if bucket has cart (2 DOFs: slide + hinge)
        if spec.with_tier2_cart and e.tier2_cart_qpos_id is not None and unified_env.tier2_cart_qpos_id is not None:
            u_cq = unified_env.tier2_cart_qpos_id
            b_cq = e.tier2_cart_qpos_id
            u_cj = int(unified_env.mjm.joint(unified_env.tier2_cart_joint).id)
            b_cj = int(e.mjm.joint(e.tier2_cart_joint).id)
            u_cv = int(unified_env.mjm.jnt_dofadr[u_cj])
            b_cv = int(e.mjm.jnt_dofadr[b_cj])
            e._qpos_t[:, b_cq : b_cq + 2].copy_(u_qpos.index_select(0, gids)[:, u_cq : u_cq + 2])
            e._qvel_t[:, b_cv : b_cv + 2].copy_(u_qvel.index_select(0, gids)[:, u_cv : u_cv + 2])
        # Zero qacc / warmstart and run forward kinematics
        e._qacc_t.zero_()
        if e._qacc_warmstart_t is not None:
            e._qacc_warmstart_t.zero_()
        if hasattr(e, "last_actions"):
            e.last_actions.zero_()
        with wp.ScopedStream(e.wp_stream):
            mjw.forward(e.m, e.d)
        torch.cuda.synchronize()


def run_part1a_physics_equivalence() -> Dict[str, Any]:
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env
    import mujoco_warp as mjw
    import warp as wp

    print("\n=== PART 1A: Fixed-Action Physical Equivalence Check ===")
    N = 256
    seed = 42
    n_f, n_r, n_c = int(N * 0.6), int(N * 0.2), int(N * 0.1)
    n_b = N - n_f - n_r - n_c
    rng = np.random.RandomState(seed + 1000)
    perm = rng.permutation(N).tolist()
    g_f = perm[:n_f]
    g_r = perm[n_f : n_f + n_r]
    g_c = perm[n_f + n_r : n_f + n_r + n_c]
    g_b = perm[n_f + n_r + n_c :]
    topo_ids = {"flat": g_f, "rough": g_r, "cart": g_c, "box12": g_b}

    # High contact capacity so zero contact overflow confounds equivalence
    c_f = aligned64(2.5 * n_f * Q_CAL["flat"])
    c_r = aligned64(2.5 * n_r * Q_CAL["rough"])
    c_c = aligned64(2.5 * n_c * Q_CAL["cart"])
    c_b = aligned64(2.5 * n_b * Q_CAL["box12"])
    c_tot = c_f + c_r + c_c + c_b

    active_slots = [0] * N
    cart_mask = [False] * N
    for i in g_b:
        active_slots[i] = 12
    for i in g_c:
        cart_mask[i] = True

    # Reference: Unified-Rough (K=1, njmax=512)
    u_env = make_g1_29dof_locomotion_env(
        num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
        enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
        naconmax_override=c_tot, shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
        tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
        sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=seed,
    )
    # Disable auto-resets by giving huge episode length and stepping physics directly
    u_env.reset(seed=seed)
    u_env._qacc_t.zero_()
    if u_env._qacc_warmstart_t is not None:
        u_env._qacc_warmstart_t.zero_()
    with wp.ScopedStream(u_env.wp_stream):
        mjw.forward(u_env.m, u_env.d)
    torch.cuda.synchronize()

    # Deterministic smooth sinusoidal actions (50 steps = 1.0s)
    torch.manual_seed(1234)
    phase = torch.rand((N, 29), device="cuda:0") * 2.0 * math.pi
    amp = 0.25
    actions_seq = [amp * torch.sin(0.25 * t + phase) for t in range(50)]

    # Save exact t=0 snapshot from u_env before stepping
    u_qpos0 = u_env._qpos_t.clone()
    u_qvel0 = u_env._qvel_t.clone()
    u_cmds0 = u_env.commands.clone()

    def _rollout_single(env):
        snaps = {}
        max_qacc = torch.zeros(N, device="cuda:0")
        qacc_spikes = torch.zeros(N, dtype=torch.int64, device="cuda:0")
        for t, act in enumerate(actions_seq, start=1):
            env.step_launch_physics(act)
            torch.cuda.synchronize()
            qpos, qvel, qacc, nefc = _extract_robot_state_unified(env)
            cur_max = qacc.abs().max(dim=-1).values
            max_qacc = torch.maximum(max_qacc, cur_max)
            qacc_spikes += (cur_max > 5000.0).to(torch.int64)
            if t in (1, 10, 50):
                snaps[t] = (qpos.cpu(), qvel.cpu(), qacc.cpu(), nefc.cpu())
        return snaps, max_qacc.cpu(), qacc_spikes.cpu()

    def _rollout_bucketed(benv):
        snaps = {}
        max_qacc = torch.zeros(N, device="cuda:0")
        qacc_spikes = torch.zeros(N, dtype=torch.int64, device="cuda:0")
        for t, act in enumerate(actions_seq, start=1):
            for env, gids in zip(benv.envs, benv._bucket_gids_t):
                env.step_launch_physics(act.index_select(0, gids))
            torch.cuda.synchronize()
            qpos, qvel, qacc, nefc = _extract_robot_state_bucketed(benv)
            cur_max = qacc.abs().max(dim=-1).values
            max_qacc = torch.maximum(max_qacc, cur_max)
            qacc_spikes += (cur_max > 5000.0).to(torch.int64)
            if t in (1, 10, 50):
                snaps[t] = (qpos.cpu(), qvel.cpu(), qacc.cpu(), nefc.cpu())
        return snaps, max_qacc.cpu(), qacc_spikes.cpu()

    u_snaps, u_max_qacc, u_spikes = _rollout_single(u_env)

    # Restore u_env t=0 state for syncing helper
    u_env._qpos_t.copy_(u_qpos0)
    u_env._qvel_t.copy_(u_qvel0)
    u_env.commands.copy_(u_cmds0)

    def _build_and_eval(tag: str, forced_rough: bool, nj_light: int):
        t_flat = "rough" if forced_rough else "flat"
        bspecs = [
            BucketSpec(
                "flat_cart", n_f + n_c, t_flat, 0, True, False,
                max(1, (c_f + c_c) // (n_f + n_c)), nj_light, c_f + c_c,
                "bucket", seed=seed, global_env_ids=(g_f + g_c),
                tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair",
            ),
            BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), nj_light, c_r, "bucket", seed=seed + 1, global_env_ids=g_r),
            BucketSpec("box12", n_b, t_flat, 12, False, False, max(1, c_b // n_b), 512, c_b, "bucket", seed=seed + 2, global_env_ids=g_b),
        ]
        benv = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
        _sync_initial_state_from_unified(u_env, benv, topo_ids)
        b_snaps, b_max_qacc, b_spikes = _rollout_bucketed(benv)

        report: Dict[str, Any] = {"tag": tag, "forced_rough": forced_rough, "nj_light": nj_light, "steps": {}}
        for t in (1, 10, 50):
            uq, uv, ua, un = u_snaps[t]
            bq, bv, ba, bn = b_snaps[t]
            per_topo = {}
            for tname, idxs in topo_ids.items():
                ix = torch.tensor(idxs, dtype=torch.long)
                dq = (bq[ix] - uq[ix]).abs()
                dv = (bv[ix] - uv[ix]).abs()
                da = (ba[ix] - ua[ix]).abs()
                dn = (bn[ix] - un[ix]).abs().float()
                per_topo[tname] = {
                    "qpos_max": round(float(dq.max().item()), 6),
                    "qpos_mean": round(float(dq.mean().item()), 6),
                    "qvel_max": round(float(dv.max().item()), 6),
                    "qvel_mean": round(float(dv.mean().item()), 6),
                    "qacc_max": round(float(da.max().item()), 4),
                    "nefc_max_diff": round(float(dn.max().item()), 2),
                }
            report["steps"][f"t{t}"] = per_topo
        report["total_qacc_spikes_unified"] = int(u_spikes.sum().item())
        report["total_qacc_spikes_bucketed"] = int(b_spikes.sum().item())
        report["per_topo_max_qacc"] = {
            tname: {
                "unified": round(float(u_max_qacc[idxs].max().item()), 1),
                "bucketed": round(float(b_max_qacc[idxs].max().item()), 1),
            }
            for tname, idxs in topo_ids.items()
        }
        del benv
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [{tag}] t=1 qpos_max: " + ", ".join(f"{k}={report['steps']['t1'][k]['qpos_max']:.2e}" for k in ["flat", "rough", "cart", "box12"]))
        print(f"  [{tag}] t=50 qpos_max: " + ", ".join(f"{k}={report['steps']['t50'][k]['qpos_max']:.2e}" for k in ["flat", "rough", "cart", "box12"]))
        return report

    # Also measure SAME-MODEL GPU noise floor (u_env_b identical to u_env) AND exact flat-plane equivalence!
    u_env_b = make_g1_29dof_locomotion_env(
        num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
        enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
        naconmax_override=c_tot, shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
        tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
        sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=seed,
    )
    u_env_b.reset(seed=seed)
    u_env_b._qpos_t.copy_(u_qpos0)
    u_env_b._qvel_t.copy_(u_qvel0)
    u_env_b.commands.copy_(u_cmds0)
    u_env_b._qacc_t.zero_()
    if u_env_b._qacc_warmstart_t is not None:
        u_env_b._qacc_warmstart_t.zero_()
    with wp.ScopedStream(u_env_b.wp_stream):
        mjw.forward(u_env_b.m, u_env_b.d)
    torch.cuda.synchronize()
    ub_snaps, ub_max_qacc, ub_spikes = _rollout_single(u_env_b)
    same_model_noise = {"tag": "same_model_rough_noise_floor", "steps": {}}
    for t in (1, 10, 50):
        uq, uv, ua, un = u_snaps[t]
        bq, bv, ba, bn = ub_snaps[t]
        per_topo = {}
        for tname, idxs in topo_ids.items():
            ix = torch.tensor(idxs, dtype=torch.long)
            per_topo[tname] = {
                "qpos_max": round(float((bq[ix] - uq[ix]).abs().max().item()), 6),
                "qpos_mean": round(float((bq[ix] - uq[ix]).abs().mean().item()), 6),
                "qvel_max": round(float((bv[ix] - uv[ix]).abs().max().item()), 6),
                "nefc_max_diff": round(float((bn[ix] - un[ix]).abs().float().max().item()), 2),
            }
        same_model_noise["steps"][f"t{t}"] = per_topo
    print("  [same_model_rough_noise_floor] t=1 qpos_mean: " + ", ".join(f"{k}={same_model_noise['steps']['t1'][k]['qpos_mean']:.2e}" for k in ["flat", "rough", "cart", "box12"]))
    del u_env_b
    gc.collect()
    torch.cuda.empty_cache()

    # Exact flat-plane midair-removal equivalence (N=64)
    f_u = make_g1_29dof_locomotion_env(
        num_envs=64, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=True,
        enable_sim2real=False, nacon_per_world=64, njmax_per_world=512, naconmax_override=4096,
        inactive_asset_policy="midair", tier1_active_slots_per_env=[0] * 64, tier2_cart_active_mask=[False] * 64,
        sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=42,
    )
    f_b = make_g1_29dof_locomotion_env(
        num_envs=64, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=64, njmax_per_world=512, naconmax_override=4096,
        sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=42,
    )
    f_u.reset(seed=42)
    f_b.reset(seed=42)
    f_b._qpos_t[:, :36].copy_(f_u._qpos_t[:, :36])
    f_b._qvel_t[:, :35].copy_(f_u._qvel_t[:, :35])
    f_u._qacc_t.zero_()
    f_b._qacc_t.zero_()
    if f_u._qacc_warmstart_t is not None:
        f_u._qacc_warmstart_t.zero_()
    if f_b._qacc_warmstart_t is not None:
        f_b._qacc_warmstart_t.zero_()
    with wp.ScopedStream(f_u.wp_stream):
        mjw.forward(f_u.m, f_u.d)
    with wp.ScopedStream(f_b.wp_stream):
        mjw.forward(f_b.m, f_b.d)
    torch.cuda.synchronize()
    flat_eq = {"N": 64, "steps": {}}
    for t in range(1, 51):
        act_f = actions_seq[t - 1][:64]
        f_u.step_launch_physics(act_f)
        f_b.step_launch_physics(act_f)
        torch.cuda.synchronize()
        if t in (1, 10, 50):
            flat_eq["steps"][f"t{t}"] = {
                "qpos_max": round(float((f_u._qpos_t[:, :36] - f_b._qpos_t[:, :36]).abs().max().item()), 8),
                "qpos_mean": round(float((f_u._qpos_t[:, :36] - f_b._qpos_t[:, :36]).abs().mean().item()), 8),
                "qvel_max": round(float((f_u._qvel_t[:, :35] - f_b._qvel_t[:, :35]).abs().max().item()), 8),
                "nefc_max_diff": round(float((f_u._nefc_t - f_b._nefc_t).abs().float().max().item()), 2),
            }
    print(f"  [flat_exact_midair_removal] t=1 qpos_max={flat_eq['steps']['t1']['qpos_max']:.2e}, t=10={flat_eq['steps']['t10']['qpos_max']:.2e}, t=50={flat_eq['steps']['t50']['qpos_max']:.2e}")
    del f_u, f_b
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "N": N,
        "flat_exact_midair_removal": flat_eq,
        "same_model_rough_noise_floor": same_model_noise,
        "lagrange_rough_nj512": _build_and_eval("lagrange_rough_nj512", forced_rough=True, nj_light=512),
        "lagrange_rough_nj256": _build_and_eval("lagrange_rough_nj256", forced_rough=True, nj_light=256),
        "lagrange_native_nj256": _build_and_eval("lagrange_native_nj256", forced_rough=False, nj_light=256),
    }
    del u_env
    gc.collect()
    torch.cuda.empty_cache()
    return res


# =============================================================================
# PART 1B: Compiler Core Ablation (K=1, K=4, No-eta, Prior-eta, Calibrated K*)
# =============================================================================
def _time_env_fps(env, N: int, warmup: int = 10, steps: int = 40, repeats: int = 3) -> Tuple[float, List[float], float]:
    env.reset(seed=42)
    act = torch.zeros((N, 29), device="cuda:0")
    for _ in range(warmup):
        env.step(act)
    torch.cuda.synchronize()
    vram = nvml_mem_mb()
    fps_runs = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            env.step(act)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        fps_runs.append(round((steps * N) / dt, 1))
    return float(np.median(fps_runs)), fps_runs, vram


def _calibrate_eta_on_device() -> Dict[str, Any]:
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    print("\n=== PART 1B-0: Independent eta_midair Calibration on RTX 5880 Ada ===")
    t_start = time.perf_counter()
    ratios = []
    per_n = {}
    for N in (2048, 4096):
        c_fixed = aligned64(1.25 * N * Q_CAL["box12"])
        times = {}
        for tag, n_slots, active_cnt in [("box0", 0, 0), ("box12_midair", 12, 0), ("box12_active", 12, 12)]:
            env = make_g1_29dof_locomotion_env(
                num_envs=N, terrain_kind="flat", num_tier1_box_slots=n_slots, with_tier2_cart=False,
                enable_sim2real=False, nacon_per_world=max(1, c_fixed // N), njmax_per_world=512,
                naconmax_override=c_fixed, inactive_asset_policy="midair",
                tier1_active_slots_per_env=([active_cnt] * N if n_slots > 0 else None),
                sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=42,
            )
            env.reset(seed=42)
            act = torch.zeros((N, 29), device="cuda:0")
            for _ in range(10):
                env.step_launch_physics(act)
            torch.cuda.synchronize()
            runs = []
            for _ in range(5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(40):
                    env.step_launch_physics(act)
                torch.cuda.synchronize()
                runs.append((time.perf_counter() - t0) * 1000.0 / 40.0)
            times[tag] = float(np.median(runs))
            del env
            gc.collect()
            torch.cuda.empty_cache()
        eta_n = (times["box12_midair"] - times["box0"]) / max(1e-6, times["box12_active"] - times["box0"])
        ratios.append(eta_n)
        per_n[str(N)] = {"ms_box0": round(times["box0"], 3), "ms_midair": round(times["box12_midair"], 3), "ms_active": round(times["box12_active"], 3), "eta": round(eta_n, 4)}
        print(f"  N={N}: box0={times['box0']:.3f}ms, midair={times['box12_midair']:.3f}ms, active={times['box12_active']:.3f}ms -> eta={eta_n:.4f}")
    cal_wall_s = round(time.perf_counter() - t_start, 2)
    eta_mean = float(np.mean(ratios))
    print(f"  Calibrated eta_midair = {eta_mean:.4f} in {cal_wall_s}s")
    return {"eta_calibrated": round(eta_mean, 4), "cal_wall_s": cal_wall_s, "per_N": per_n}


def _build_custom_partition_env(slots_list: List[int], counts_list: List[int], partition: List[List[int]], rho: float = 1.25):
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv

    bspecs = []
    offset = 0
    for b_idx, grp in enumerate(partition):
        max_s = max(slots_list[i] for i in grp)
        b_n = sum(counts_list[i] for i in grp)
        active_slots = []
        c_b_raw = 0.0
        for i in grp:
            s = slots_list[i]
            cnt = counts_list[i]
            active_slots.extend([s] * cnt)
            q_est = Q_CAL["flat"] + (Q_CAL["box12"] - Q_CAL["flat"]) * (s / 12.0)
            c_b_raw += rho * cnt * q_est
        c_b = aligned64(c_b_raw)
        nj = 512 if max_s >= 6 else 256
        gids = list(range(offset, offset + b_n))
        offset += b_n
        bspecs.append(
            BucketSpec(
                name=f"b{b_idx}_s{max_s}", num_envs=b_n, terrain_kind="flat",
                num_tier1_box_slots=max_s, with_tier2_cart=False, enable_sim2real=False,
                nacon_per_world=max(1, c_b // b_n), njmax_per_world=nj, naconmax_override=c_b,
                shared_pool_drop_policy="bucket", seed=42 + b_idx, global_env_ids=gids,
                tier1_active_slots_per_env=(active_slots if max_s > 0 else None),
                inactive_asset_policy="midair",
            )
        )
    return HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)


def run_part1b_compiler_ablations() -> Dict[str, Any]:
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env
    from humalab.scene.compiler import SceneCompiler
    from humalab.scene.recipe import ArticulatedPropSpec, BoxPropSpec, EnvAssetRecipe, FlatTerrainSpec, RoughHeightfieldSpec

    calib = _calibrate_eta_on_device()
    eta_dev = calib["eta_calibrated"]

    print("\n=== PART 1B-1: 4-Topology Ablation (K=1 vs K=4 vs No-eta vs Prior-eta vs Calibrated K*=3) ===")
    comp = SceneCompiler()
    base_vram = nvml_mem_mb()
    four_topo_rows = []
    for N in (4096, 16384, 32768, 65536):
        n_f, n_r, n_c = int(N * 0.6), int(N * 0.2), int(N * 0.1)
        n_b = N - n_f - n_r - n_c
        c_f = aligned64(1.25 * n_f * Q_CAL["flat"])
        c_r = aligned64(1.25 * n_r * Q_CAL["rough"])
        c_c = aligned64(1.25 * n_c * Q_CAL["cart"])
        c_b = aligned64(1.25 * n_b * Q_CAL["box12"])
        c_tot = c_f + c_r + c_c + c_b

        # First check what SceneCompiler picks under eta=0.0, eta=0.35, eta=eta_dev (on 4-topo recipes)
        recipes = []
        eid = 0
        for _ in range(n_f):
            recipes.append(EnvAssetRecipe(env_id=eid, terrain=FlatTerrainSpec(), props=[]))
            eid += 1
        for _ in range(n_r):
            recipes.append(EnvAssetRecipe(env_id=eid, terrain=RoughHeightfieldSpec(), props=[]))
            eid += 1
        for _ in range(n_c):
            recipes.append(EnvAssetRecipe(env_id=eid, terrain=FlatTerrainSpec(), props=[ArticulatedPropSpec(asset_id="cart", dof=2, num_bodies=2, num_geoms=3)]))
            eid += 1
        for _ in range(n_b):
            recipes.append(EnvAssetRecipe(env_id=eid, terrain=FlatTerrainSpec(), props=[BoxPropSpec(asset_id=f"b{k}") for k in range(12)]))
            eid += 1

        plan_choices = {}
        for ptag, eta_val in [("no_eta_0.0", 0.0), ("prior_eta_0.35", 0.35), ("calibrated_eta", eta_dev)]:
            t0 = time.perf_counter()
            plans = comp.compile(recipes, enable_coalescing=True, inactive_asset_policy="midair", inactive_dof_cost_ratio=eta_val, vram_budget_mb=44000.0)
            t_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            plan_choices[ptag] = {
                "K": len(plans),
                "compile_ms": t_ms,
                "buckets": [(p.num_envs, p.signature.terrain_signature, p.signature.rigid_prop_slots, p.signature.articulated_signature != "none") for p in plans],
            }

        # Measure actual GPU FPS & VRAM for K=1 (Unified), K=2_flat_merge (what no-eta 0.0 picks if it merges flat+cart+box12!), K=3 (Calibrated), K=4 (Naive Per-Topo)
        arms_to_run = ["K1_unified", "K4_naive_per_topo", "K3_calibrated", "K2_flat_all_merged"]
        arm_res = {}
        for arm in arms_to_run:
            gc.collect()
            torch.cuda.empty_cache()
            v0 = nvml_mem_mb()
            try:
                if arm == "K1_unified":
                    active_slots = [0] * (n_f + n_r + n_c) + [12] * n_b
                    cart_mask = [False] * (n_f + n_r) + [True] * n_c + [False] * n_b
                    env = make_g1_29dof_locomotion_env(
                        num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                        enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
                        naconmax_override=c_tot, inactive_asset_policy="midair",
                        tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
                        sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=42,
                    )
                elif arm == "K4_naive_per_topo":
                    bspecs = [
                        BucketSpec("flat", n_f, "flat", 0, False, False, max(1, c_f // n_f), 256, c_f, "bucket", seed=42),
                        BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), 256, c_r, "bucket", seed=43),
                        BucketSpec("cart", n_c, "flat", 0, True, False, max(1, c_c // n_c), 256, c_c, "bucket", seed=44),
                        BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), 512, c_b, "bucket", seed=45),
                    ]
                    env = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
                elif arm == "K3_calibrated":
                    bspecs = [
                        BucketSpec("flat_cart", n_f + n_c, "flat", 0, True, False, max(1, (c_f + c_c) // (n_f + n_c)), 256, c_f + c_c, "bucket", seed=42, tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair"),
                        BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), 256, c_r, "bucket", seed=43),
                        BucketSpec("box12", n_b, "flat", 12, False, False, max(1, c_b // n_b), 512, c_b, "bucket", seed=44),
                    ]
                    env = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
                elif arm == "K2_flat_all_merged":
                    # What greedy eta=0.0 produces under terrain-fidelity lock: merges flat+cart+box12 into 1 giant flat bucket, keeping rough separate!
                    n_fl = n_f + n_c + n_b
                    c_fl = c_f + c_c + c_b
                    bspecs = [
                        BucketSpec("flat_cart_box12", n_fl, "flat", 12, True, False, max(1, c_fl // n_fl), 512, c_fl, "bucket", seed=42, tier1_active_slots_per_env=[0] * (n_f + n_c) + [12] * n_b, tier2_cart_active_mask=[False] * n_f + [True] * n_c + [False] * n_b, inactive_asset_policy="midair"),
                        BucketSpec("rough", n_r, "rough", 0, False, False, max(1, c_r // n_r), 256, c_r, "bucket", seed=43),
                    ]
                    env = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
                fps, runs, v_peak = _time_env_fps(env, N, warmup=8, steps=30, repeats=3)
                arm_res[arm] = {"status": "OK", "median_fps": fps, "runs": runs, "vram_delta_mb": round(max(0.0, v_peak - base_vram), 1)}
                del env
            except Exception as exc:
                arm_res[arm] = {"status": "OOM_OR_ERR", "error": str(exc)[:200]}
            gc.collect()
            torch.cuda.empty_cache()
        row = {"N": N, "plan_choices": plan_choices, "arms": arm_res}
        four_topo_rows.append(row)
        print(f"  4-Topo N={N}: plans(no_eta={plan_choices['no_eta_0.0']['K']}, prior={plan_choices['prior_eta_0.35']['K']}, cal={plan_choices['calibrated_eta']['K']}) | " +
              " | ".join(f"{a}={arm_res[a].get('median_fps', 'ERR')}" for a in arms_to_run))

    # PART 1B-2: 8-Topo & 10-Topo full compiler ablation + 8-candidate Spearman rank correlation on 8-Topo
    print("\n=== PART 1B-2: 8-Topology & 10-Topology Compiler Ablation + Spearman Rank Correlation ===")
    multi_topo_res = {}
    for mtag, slots, counts in [
        ("topo8_N4096", [0, 1, 2, 3, 4, 6, 8, 12], [1280, 512, 512, 384, 384, 384, 320, 320]),
        ("topo8_N16384", [0, 1, 2, 3, 4, 6, 8, 12], [5120, 2048, 2048, 1536, 1536, 1536, 1280, 1280]),
        ("topo10_N4096", [0, 1, 2, 3, 4, 5, 6, 8, 10, 12], [1024, 512, 384, 384, 320, 320, 320, 288, 256, 288]),
    ]:
        N_m = sum(counts)
        K_in = len(slots)
        recipes = []
        eid = 0
        for s, cnt in zip(slots, counts):
            for _ in range(cnt):
                recipes.append(EnvAssetRecipe(env_id=eid, terrain=FlatTerrainSpec(), props=[BoxPropSpec(asset_id=f"b{k}") for k in range(s)]))
                eid += 1

        def _plans_to_part(plans):
            slot_to_idx = {s: idx for idx, s in enumerate(slots)}
            part = []
            for p in plans:
                grp = sorted(set(slot_to_idx[len(r.props)] for r in p.recipes))
                part.append(grp)
            return sorted(part)

        def _pred_cost(part, eta_val: float):
            tot = 0.0
            for grp in part:
                max_s = max(slots[i] for i in grp)
                nv_b = 35 + 6 * max_s
                act_nvs = []
                for i in grp:
                    act_nvs.extend([35 + 6 * slots[i]] * counts[i])
                tot += comp.estimate_bucket_cost(len(act_nvs), nv_b, "flat:0", per_world_active_nvs=act_nvs, inactive_asset_policy="midair", inactive_dof_cost_ratio=eta_val)
            return tot + len(part) * 1200.0

        # Compile with eta=0.0, eta=0.35, eta=eta_dev
        selected = {}
        for ptag, eta_val in [("no_eta_0.0", 0.0), ("prior_eta_0.35", 0.35), ("calibrated_eta", eta_dev)]:
            t0 = time.perf_counter()
            plans = comp.compile(recipes, enable_coalescing=True, inactive_asset_policy="midair", inactive_dof_cost_ratio=eta_val, vram_budget_mb=44000.0)
            t_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            part = _plans_to_part(plans)
            selected[ptag] = {"K": len(part), "partition": part, "compile_ms": t_ms, "pred_cost_cal": round(_pred_cost(part, eta_dev), 1)}

        # Build candidate set: K=1, K=K_in, selected variants, plus extra contiguous/random partitions for rank correlation!
        cands: Dict[str, List[List[int]]] = {
            "K1_unified": [list(range(K_in))],
            f"K{K_in}_naive_per_topo": [[i] for i in range(K_in)],
            "greedy_no_eta_0.0": selected["no_eta_0.0"]["partition"],
            "greedy_prior_0.35": selected["prior_eta_0.35"]["partition"],
            "lagrange_calibrated": selected["calibrated_eta"]["partition"],
        }
        if mtag == "topo8_N4096":
            # Add 5 diverse partitions (K=2,3,4,5,6) for rigorous Spearman rank correlation (10 total distinct candidates)
            extra_parts = {
                "split_K2_alt": [[0, 1, 2, 3, 4], [5, 6, 7]],
                "split_K3_mid": [[0, 1, 2], [3, 4, 5], [6, 7]],
                "split_K4_pair": [[0, 1], [2, 3], [4, 5], [6, 7]],
                "split_K5_rand": [[0, 1], [2, 3], [4], [5, 6], [7]],
                "split_K6_rand": [[0, 1], [2], [3], [4, 5], [6], [7]],
            }
            cands.update(extra_parts)

        # Deduplicate partitions before timing, then map back
        part_cache: Dict[str, Dict[str, Any]] = {}
        for cname, part in cands.items():
            pkey = json.dumps(part)
            if pkey not in part_cache:
                gc.collect()
                torch.cuda.empty_cache()
                env = _build_custom_partition_env(slots, counts, part, rho=1.25)
                fps, runs, v_peak = _time_env_fps(env, N_m, warmup=8, steps=30, repeats=3)
                part_cache[pkey] = {
                    "K": len(part),
                    "partition": part,
                    "pred_cost_cal": round(_pred_cost(part, eta_dev), 1),
                    "median_fps": fps,
                    "runs": runs,
                    "vram_delta_mb": round(max(0.0, v_peak - base_vram), 1),
                }
                del env
                gc.collect()
                torch.cuda.empty_cache()
        named_eval = {cname: part_cache[json.dumps(part)] for cname, part in cands.items()}
        best_fps = max(v["median_fps"] for v in part_cache.values())
        cal_fps = named_eval["lagrange_calibrated"]["median_fps"]
        regret_pct = round(100.0 * (best_fps - cal_fps) / best_fps, 3)

        uniq_vals = list(part_cache.values())
        rho_sp = spearman_corr([-v["pred_cost_cal"] for v in uniq_vals], [v["median_fps"] for v in uniq_vals])
        multi_topo_res[mtag] = {
            "N": N_m, "K_in": K_in, "selected": selected,
            "candidates": named_eval,
            "num_unique_tested": len(uniq_vals),
            "best_tested_fps": best_fps,
            "calibrated_regret_pct": regret_pct,
            "spearman_pred_vs_fps": round(rho_sp, 4),
        }
        print(f"  [{mtag}] unique={len(uniq_vals)} | K1={named_eval['K1_unified']['median_fps']} | K_naive={named_eval[f'K{K_in}_naive_per_topo']['median_fps']} | no_eta={named_eval['greedy_no_eta_0.0']['median_fps']}(K={named_eval['greedy_no_eta_0.0']['K']}) | cal={cal_fps}(K={named_eval['lagrange_calibrated']['K']}) | regret={regret_pct}% | spearman={rho_sp:.3f}")

    return {"calibration_rtx5880": calib, "four_topo": four_topo_rows, "multi_topo": multi_topo_res}


# =============================================================================
# PART 1C: Pillar-B Three-Layer Overflow Audit
# =============================================================================
def run_part1c_three_layer_overflow() -> Dict[str, Any]:
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    print("\n=== PART 1C: Pillar-B Three-Layer Overflow Audit (Engine vs Physical vs Policy) ===")
    N = 4096
    n_l = int(N * 0.8)  # 3276 flat
    n_h = N - n_l       # 820 box12
    horizon = 40
    torch.manual_seed(777)
    # Fixed energetic walking-like actions to induce sustained box12 contacts
    phase = torch.rand((N, 29), device="cuda:0") * 2.0 * math.pi
    acts = [0.6 * torch.sin(0.35 * t + phase) for t in range(horizon)]

    # Ground-truth high-capacity reference rollout (both flat & box12 isolated with 3x headroom!)
    c_l_ref = aligned64(3.0 * n_l * Q_CAL["flat"])
    c_h_ref = aligned64(3.0 * n_h * Q_CAL["box12"])

    def _run_reference():
        bspecs = [
            BucketSpec("light", n_l, "flat", 0, False, False, max(1, c_l_ref // n_l), 256, c_l_ref, "bucket", seed=42),
            BucketSpec("heavy", n_h, "flat", 12, False, False, max(1, c_h_ref // n_h), 512, c_h_ref, "bucket", seed=43),
        ]
        benv = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
        benv.reset(seed=42)
        qpos_l_ref = []
        nefc_l_ref = []
        peak_l = 0
        peak_h = 0
        for act in acts:
            benv.step(act)
            peak_l = max(peak_l, int(benv.envs[0]._peak_nacon_t[0].item()))
            peak_h = max(peak_h, int(benv.envs[1]._peak_nacon_t[0].item()))
            qpos_l_ref.append(benv.envs[0]._qpos_t[:, :36].clone().cpu())
            nefc_l_ref.append(benv.envs[0]._nefc_t.clone().cpu())
        del benv
        gc.collect()
        torch.cuda.empty_cache()
        return qpos_l_ref, nefc_l_ref, peak_l, peak_h

    # Also build a unified high-capacity reference so we compare Unified-stressed vs Unified-ref (exact same model!)
    def _run_unified_ref():
        c_u_ref = c_l_ref + c_h_ref
        u_ref = make_g1_29dof_locomotion_env(
            num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
            enable_sim2real=False, nacon_per_world=max(1, c_u_ref // N), njmax_per_world=512,
            naconmax_override=c_u_ref, shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
            tier1_active_slots_per_env=[0] * n_l + [12] * n_h,
            sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=42,
        )
        u_ref.reset(seed=42)
        qpos_l = []
        nefc_l = []
        peak_tot = 0
        for act in acts:
            u_ref.step(act)
            peak_tot = max(peak_tot, int(u_ref._peak_nacon_t[0].item()))
            qpos_l.append(u_ref._qpos_t[:n_l, :36].clone().cpu())
            nefc_l.append(u_ref._nefc_t[:n_l].clone().cpu())
        del u_ref
        gc.collect()
        torch.cuda.empty_cache()
        return qpos_l, nefc_l, peak_tot

    q_b_ref, n_b_ref, d_l, d_h = _run_reference()
    q_u_ref, n_u_ref, d_u_tot = _run_unified_ref()
    print(f"  Ref peaks: D_light={d_l}, D_heavy={d_h}, D_light+D_heavy={d_l+d_h}, D_unified_sync={d_u_tot}")

    # Sweep chi_sync in {3.0, 4.0, 4.5, 5.0} using exact same formula: C_L = 1.12 * D_L, S_L = C_L - D_L, C_H = D_H - chi * S_L
    c_l = aligned64(1.12 * d_l)
    s_l = max(64.0, c_l - d_l)
    rows = []
    for chi_target in (3.0, 4.0, 4.5, 5.0):
        c_h = aligned64(max(n_h * 16.0, d_h - chi_target * s_l))
        c_tot = c_l + c_h
        actual_chi = max(0.0, d_h - c_h) / s_l

        # 1. Unified under shared pool (measure ALL 3 layers in one rollout!)
        u_env = make_g1_29dof_locomotion_env(
            num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
            enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
            naconmax_override=c_tot, shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
            tier1_active_slots_per_env=[0] * n_l + [12] * n_h,
            sync_log=False, device="cuda:0", xml_path=XML_PATH, seed=42,
        )
        u_env.reset(seed=42)
        eng_pool_ovf_steps = 0
        native_light_ovf_steps = 0
        native_heavy_ovf_steps = 0
        phys_nefc_loss_light = 0
        phys_qpos_div1e3_light = 0
        phys_qpos_div1e2_light = 0
        policy_bucket_invalid_light = 0
        policy_perworld_invalid_light = 0
        peak_nacon = 0

        for t, act in enumerate(acts):
            _, _, _, _, ex = u_env.step(act)
            peak_nacon = max(peak_nacon, int(u_env._peak_nacon_t[0].item()))
            if ex["shared_pool_overflow"]:
                eng_pool_ovf_steps += 1
            ob = ex["overflow_bits"]  # [N]
            fatal_mask = (ob & (~((1 << 9) | (1 << 10)))) != 0
            native_light_ovf_steps += int(fatal_mask[:n_l].sum().item())
            native_heavy_ovf_steps += int(fatal_mask[n_l:].sum().item())

            valid = ex["step_valid_mask"]
            policy_bucket_invalid_light += int((~valid[:n_l]).sum().item())
            # Per-world policy only invalidates per-world anomalies (qacc/nonfinite/nj/native_fatal)
            safe_qacc = torch.nan_to_num(u_env._qacc_t[:n_l], nan=0.0, posinf=0.0, neginf=0.0)
            q_anom = (~torch.isfinite(u_env._qacc_t[:n_l])).any(dim=-1) | (safe_qacc.abs().max(dim=-1).values > 5000.0) | (u_env._nefc_t[:n_l] > 512) | fatal_mask[:n_l]
            policy_perworld_invalid_light += int(q_anom.sum().item())

            # Physical layer vs exact unified high-capacity reference!
            cur_q = u_env._qpos_t[:n_l, :36].cpu()
            cur_n = u_env._nefc_t[:n_l].cpu()
            phys_nefc_loss_light += int((cur_n < n_u_ref[t]).sum().item())
            q_err = (cur_q - q_u_ref[t]).abs().max(dim=-1).values
            phys_qpos_div1e3_light += int((q_err > 1e-3).sum().item())
            phys_qpos_div1e2_light += int((q_err > 1e-2).sum().item())

        del u_env
        gc.collect()
        torch.cuda.empty_cache()

        denom_l = horizon * n_l
        denom_h = horizon * n_h

        # 2. Lagrange isolated (2 buckets, same C_L and C_H!)
        bspecs = [
            BucketSpec("light", n_l, "flat", 0, False, False, max(1, c_l // n_l), 256, c_l, "bucket", seed=42),
            BucketSpec("heavy", n_h, "flat", 12, False, False, max(1, c_h // n_h), 512, c_h, "bucket", seed=43),
        ]
        benv = HumaLabBucketedEnv(bspecs, device="cuda:0", xml_path=XML_PATH, shared_stream=True, sync_log=False)
        benv.reset(seed=42)
        lag_light_pool_ovf = 0
        lag_heavy_pool_ovf = 0
        lag_light_invalid = 0
        lag_light_phys_div1e3 = 0
        for t, act in enumerate(acts):
            _, _, _, _, ex = benv.step(act)
            if int(benv.envs[0]._peak_nacon_t[0].item()) > c_l:
                lag_light_pool_ovf += 1
            if int(benv.envs[1]._peak_nacon_t[0].item()) > c_h:
                lag_heavy_pool_ovf += 1
            lag_light_invalid += int((~ex["step_valid_mask"][:n_l]).sum().item())
            cur_q = benv.envs[0]._qpos_t[:, :36].cpu()
            q_err = (cur_q - q_b_ref[t]).abs().max(dim=-1).values
            lag_light_phys_div1e3 += int((q_err > 1e-3).sum().item())
        del benv
        gc.collect()
        torch.cuda.empty_cache()

        row = {
            "chi_target": chi_target,
            "chi_actual": round(actual_chi, 3),
            "c_total": c_tot, "c_light": c_l, "c_heavy": c_h,
            "unified_peak_nacon": peak_nacon,
            "unified_layer1_engine_pool_ovf_step_pct": round(100.0 * eng_pool_ovf_steps / horizon, 2),
            "unified_layer2_native_bit_light_pct": round(100.0 * native_light_ovf_steps / denom_l, 4),
            "unified_layer2_native_bit_heavy_pct": round(100.0 * native_heavy_ovf_steps / denom_h, 4),
            "unified_layer2_phys_nefc_loss_light_pct": round(100.0 * phys_nefc_loss_light / denom_l, 4),
            "unified_layer2_phys_qpos_div1e3_light_pct": round(100.0 * phys_qpos_div1e3_light / denom_l, 4),
            "unified_layer2_phys_qpos_div1e2_light_pct": round(100.0 * phys_qpos_div1e2_light / denom_l, 4),
            "unified_layer3_policy_bucket_invalid_light_pct": round(100.0 * policy_bucket_invalid_light / denom_l, 4),
            "unified_layer3_policy_perworld_invalid_light_pct": round(100.0 * policy_perworld_invalid_light / denom_l, 4),
            "lagrange_light_pool_ovf_steps": lag_light_pool_ovf,
            "lagrange_heavy_pool_ovf_steps": lag_heavy_pool_ovf,
            "lagrange_light_invalid_pct": round(100.0 * lag_light_invalid / denom_l, 4),
            "lagrange_light_phys_div1e3_pct": round(100.0 * lag_light_phys_div1e3 / denom_l, 4),
        }
        rows.append(row)
        print(
            f"  chi={chi_target} (C_tot={c_tot}, peak={peak_nacon}): "
            f"EngPoolOvf={row['unified_layer1_engine_pool_ovf_step_pct']}% | "
            f"PhysNefcLoss(L)={row['unified_layer2_phys_nefc_loss_light_pct']}% | "
            f"PhysQpos>1e-3(L)={row['unified_layer2_phys_qpos_div1e3_light_pct']}% | "
            f"NativeBit(L)={row['unified_layer2_native_bit_light_pct']}% | "
            f"PolicyBucket(L)={row['unified_layer3_policy_bucket_invalid_light_pct']}% | "
            f"Lagrange(L)={row['lagrange_light_invalid_pct']}% (physDiv={row['lagrange_light_phys_div1e3_pct']}%)"
        )
    return {"N": N, "n_light": n_l, "n_heavy": n_h, "horizon": horizon, "ref_peaks": {"d_light": d_l, "d_heavy": d_h, "d_unified_sync": d_u_tot}, "sweep": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Any] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        }
    }
    result["part1a_physics_equivalence"] = run_part1a_physics_equivalence()
    out_path.write_text(json.dumps(result, indent=2))
    result["part1b_compiler_ablations"] = run_part1b_compiler_ablations()
    out_path.write_text(json.dumps(result, indent=2))
    result["part1c_three_layer_overflow"] = run_part1c_three_layer_overflow()
    result["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nDONE! Saved Part 1 results to {out_path}")


if __name__ == "__main__":
    main()
