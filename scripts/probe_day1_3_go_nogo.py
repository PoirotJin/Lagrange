"""Day 1-3 GO/NO-GO Forensic Probe for Contact-Buffer Isolation & 4-State MDP Contract.

Runs 4 tightly scoped GPU experiments on MJWarp 4.1.0 (G1 29-DoF):
  Probe 1: Real contact/constraint demand (walking, staggered falls, sync falls, genuine prop contact)
  Probe 2: Counterfactual single-step GPU replay (256 light walking + 256 heavy colliding worlds in 1 pool)
           -> measures TRUE physical contagion to healthy worlds & precision/recall of native bits vs bucket drop!
  Probe 3: Direct VRAM & FPS cost of over-provisioning (nacon_per_world & njmax sweep at N=4096)
  Probe 4: Live GPU 4-State PPO smoke (zero_rew_term vs four_state_mask vs bucketed)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

from humalab.contact.telemetry import OVERFLOW_BIT_NAMES, OVERFLOW_FATAL_MASK
from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.core.sim_env import HumaLabManagerEnv, make_g1_29dof_locomotion_env
from humalab.train.hetero_ppo import PPOConfig, train_four_state_ppo


def _per_world_contact_counts(env: HumaLabManagerEnv) -> np.ndarray:
    ncon = int(env._nacon_t[0].item())
    ncon_cap = min(ncon, env.naconmax)
    counts = np.zeros(env.num_envs, dtype=np.int32)
    if ncon_cap > 0:
        wids = wp.to_torch(env.d.contact.worldid)[:ncon_cap].cpu().numpy()
        valid_w = wids[(wids >= 0) & (wids < env.num_envs)]
        np.add.at(counts, valid_w, 1)
    return counts


def _prop_contact_world_fraction(env: HumaLabManagerEnv) -> float:
    """Exact fraction of worlds that have at least one active robot-to-prop contact."""
    prop_gids = set(env.tier1_box_geom_ids)
    if env.cfg.with_tier2_cart:
        import mujoco
        for gname in ("tier2_cart_chassis", "tier2_cart_bar"):
            gid = mujoco.mj_name2id(env.mjm, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                prop_gids.add(int(gid))
    if not prop_gids:
        return 0.0
    ncon = min(int(env._nacon_t[0].item()), env.naconmax)
    if ncon <= 0:
        return 0.0
    wids = wp.to_torch(env.d.contact.worldid)[:ncon].cpu().numpy()
    g_pairs = wp.to_torch(env.d.contact.geom)[:ncon].cpu().numpy()  # [ncon, 2]
    robot_gids = set(range(env.mjm.ngeom)) - prop_gids
    # Exclude floor (geom 0) and parking platform
    import mujoco
    floor_gids = set()
    for gid in range(env.mjm.ngeom):
        name = mujoco.mj_id2name(env.mjm, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if "floor" in name or "plane" in name or "hfield" in name or "parking" in name:
            floor_gids.add(gid)
    robot_gids -= floor_gids
    hit_worlds = set()
    for i in range(ncon):
        g1, g2 = int(g_pairs[i, 0]), int(g_pairs[i, 1])
        if (g1 in prop_gids and g2 in robot_gids) or (g2 in prop_gids and g1 in robot_gids):
            w = int(wids[i])
            if 0 <= w < env.num_envs:
                hit_worlds.add(w)
    return len(hit_worlds) / max(1, env.num_envs)


def _quantiles(arr: np.ndarray) -> Dict[str, float]:
    return {
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def run_probe1_contact_demand(num_envs: int = 512) -> Dict[str, Any]:
    """Probe 1: Measure real contact & constraint demand across 4 regimes at generous capacity."""
    out: Dict[str, Any] = {"num_envs": num_envs, "regimes": {}}

    # Regime A: Flat standing / mild walking actions
    env_flat = make_g1_29dof_locomotion_env(
        num_envs=num_envs, terrain_kind="flat", enable_sim2real=False,
        nacon_per_world=128, njmax_per_world=512, device="cuda:0", seed=42,
    )
    env_flat.reset(seed=42)
    nacon_hist, nefc_hist, pw_con_max = [], [], []
    for st in range(80):
        act = 0.25 * torch.sin(torch.tensor(st * 0.2, device="cuda:0")) * torch.randn((num_envs, env_flat.num_actions), device="cuda:0").clamp(-1, 1) * 0.1
        env_flat.step(act)
        nacon_hist.append(int(env_flat._peak_nacon_t[0].item()))
        nefc_hist.append(env_flat._peak_nefc_t.cpu().numpy().copy())
        pw_con_max.append(_per_world_contact_counts(env_flat))
    out["regimes"]["flat_mild_stand"] = {
        "nacon_total": _quantiles(np.array(nacon_hist)),
        "nacon_per_world_avg": _quantiles(np.array(nacon_hist) / num_envs),
        "per_world_con": _quantiles(np.concatenate(pw_con_max)),
        "per_world_nefc": _quantiles(np.concatenate(nefc_hist)),
        "telemetry": env_flat.get_telemetry_breakdown(),
    }
    del env_flat
    torch.cuda.empty_cache()

    # Regime B: Staggered exploration falls (random episode phases, strong exploration actions on flat)
    env_stag = make_g1_29dof_locomotion_env(
        num_envs=num_envs, terrain_kind="flat", enable_sim2real=True,
        nacon_per_world=128, njmax_per_world=512, device="cuda:0", seed=42,
    )
    env_stag.reset(seed=42)
    # Desynchronize phases across envs
    env_stag.episode_length_buf[:] = torch.randint(0, env_stag.max_episode_steps, (num_envs,), device="cuda:0")
    nacon_hist, nefc_hist, pw_con_max = [], [], []
    for st in range(100):
        act = torch.empty((num_envs, env_stag.num_actions), device="cuda:0").uniform_(-2.5, 2.5)
        env_stag.step(act)
        if st >= 20:
            nacon_hist.append(int(env_stag._peak_nacon_t[0].item()))
            nefc_hist.append(env_stag._peak_nefc_t.cpu().numpy().copy())
            pw_con_max.append(_per_world_contact_counts(env_stag))
    out["regimes"]["flat_staggered_falls"] = {
        "nacon_total": _quantiles(np.array(nacon_hist)),
        "nacon_per_world_avg": _quantiles(np.array(nacon_hist) / num_envs),
        "per_world_con": _quantiles(np.concatenate(pw_con_max)),
        "per_world_nefc": _quantiles(np.concatenate(nefc_hist)),
        "telemetry": env_stag.get_telemetry_breakdown(),
    }
    del env_stag
    torch.cuda.empty_cache()

    # Regime C: Synchronized drop falls (all envs collapse together)
    env_sync = make_g1_29dof_locomotion_env(
        num_envs=num_envs, terrain_kind="flat", enable_sim2real=True,
        nacon_per_world=128, njmax_per_world=512, device="cuda:0", seed=42,
    )
    env_sync.reset(seed=42)
    nacon_hist, nefc_hist, pw_con_max = [], [], []
    for st in range(60):
        act = torch.empty((num_envs, env_sync.num_actions), device="cuda:0").uniform_(-2.5, 2.5)
        env_sync.step(act)
        nacon_hist.append(int(env_sync._peak_nacon_t[0].item()))
        nefc_hist.append(env_sync._peak_nefc_t.cpu().numpy().copy())
        pw_con_max.append(_per_world_contact_counts(env_sync))
    out["regimes"]["flat_sync_falls"] = {
        "nacon_total": _quantiles(np.array(nacon_hist)),
        "nacon_per_world_avg": _quantiles(np.array(nacon_hist) / num_envs),
        "per_world_con": _quantiles(np.concatenate(pw_con_max)),
        "per_world_nefc": _quantiles(np.concatenate(nefc_hist)),
        "telemetry": env_sync.get_telemetry_breakdown(),
    }
    del env_sync
    torch.cuda.empty_cache()

    # Regime D: Genuine Prop-Contact Workload (place Tier-1 boxes + Tier-2 cart right in robot reach/fall zone!)
    env_prop = make_g1_29dof_locomotion_env(
        num_envs=num_envs, terrain_kind="flat", num_tier1_box_slots=3, with_tier2_cart=True,
        enable_sim2real=False, nacon_per_world=128, njmax_per_world=512, device="cuda:0", seed=42,
    )
    env_prop.reset(seed=42)
    # Move boxes right around robot feet/torso (x in [0.25..0.65], y in [-0.25..0.25]) and cart closer (x=0.45) so real contact happens!
    for s, qs in enumerate(env_prop.tier1_box_qpos_starts):
        env_prop._qpos_t[:, qs + 0] = 0.30 + 0.18 * s
        env_prop._qpos_t[:, qs + 1] = (s - 1) * 0.22
        env_prop._qpos_t[:, qs + 2] = 0.165
        env_prop._qpos_t[:, qs + 3 : qs + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
    if env_prop.tier2_cart_qpos_id is not None:
        env_prop._qpos_t[:, env_prop.tier2_cart_qpos_id] = -0.55  # Slide cart closer to x=0.45
    env_prop._qvel_t[:, 0] = 0.8  # Give forward velocity into props!
    nacon_hist, nefc_hist, pw_con_max, prop_fracs = [], [], [], []
    for st in range(60):
        act = torch.empty((num_envs, env_prop.num_actions), device="cuda:0").uniform_(-2.0, 2.0)
        env_prop.step(act)
        nacon_hist.append(int(env_prop._peak_nacon_t[0].item()))
        nefc_hist.append(env_prop._peak_nefc_t.cpu().numpy().copy())
        pw_con_max.append(_per_world_contact_counts(env_prop))
        prop_fracs.append(_prop_contact_world_fraction(env_prop))
    out["regimes"]["flat_real_prop_contact"] = {
        "nacon_total": _quantiles(np.array(nacon_hist)),
        "nacon_per_world_avg": _quantiles(np.array(nacon_hist) / num_envs),
        "per_world_con": _quantiles(np.concatenate(pw_con_max)),
        "per_world_nefc": _quantiles(np.concatenate(nefc_hist)),
        "prop_contact_world_frac_mean": round(float(np.mean(prop_fracs)), 4),
        "prop_contact_world_frac_max": round(float(np.max(prop_fracs)), 4),
        "telemetry": env_prop.get_telemetry_breakdown(),
    }
    del env_prop
    torch.cuda.empty_cache()
    return out


def _snapshot_gpu_state(env: HumaLabManagerEnv) -> Dict[str, torch.Tensor]:
    torch.cuda.synchronize()
    snap = {
        "qpos": env._qpos_t.clone(),
        "qvel": env._qvel_t.clone(),
        "ctrl": env._ctrl_t.clone(),
        "qacc_warmstart": env._qacc_warmstart_t.clone() if env._qacc_warmstart_t is not None else None,
        "last_actions": env.last_actions.clone(),
        "prev_actions": env.prev_actions.clone(),
        "ep_len": env.episode_length_buf.clone(),
    }
    return snap


def _restore_and_replay_one_step(
    env: HumaLabManagerEnv,
    snap: Dict[str, torch.Tensor],
    actions: torch.Tensor,
) -> Dict[str, Any]:
    """Restore exact pre-step state, run 1 control step (4 substeps) WITHOUT auto-reset overwriting qpos,
    and return post-step qpos, qvel, overflow_bits, per-world contacts, nefc, nacon_peak."""
    with wp.ScopedDevice(env.wp_device), torch.cuda.stream(env.torch_stream), wp.ScopedStream(env.wp_stream):
        all_mask = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        if env.caps.has_masked_reset_data:
            mjw.reset_data(env.m, env.d, wp.from_torch(all_mask))
        env._qpos_t.copy_(snap["qpos"])
        env._qvel_t.copy_(snap["qvel"])
        env._ctrl_t.copy_(snap["ctrl"])
        if env._qacc_warmstart_t is not None and snap["qacc_warmstart"] is not None:
            env._qacc_warmstart_t.copy_(snap["qacc_warmstart"])
        env.last_actions.copy_(snap["last_actions"])
        env.prev_actions.copy_(snap["prev_actions"])
        env.episode_length_buf.copy_(snap["ep_len"])
        mjw.kinematics(env.m, env.d)
    torch.cuda.synchronize()

    # Run physics-only launch (no auto-reset!) so we inspect exact post-step physical state!
    env.step_launch_physics(actions)
    torch.cuda.synchronize()

    return {
        "qpos": env._qpos_t.detach().cpu().numpy().copy(),
        "qvel": env._qvel_t.detach().cpu().numpy().copy(),
        "qacc": env._qacc_t.detach().cpu().numpy().copy(),
        "nacon_peak": int(env._peak_nacon_t[0].item()),
        "nefc_peak": env._peak_nefc_t.detach().cpu().numpy().copy(),
        "overflow_bits": env._accum_overflow_t.detach().cpu().numpy().copy(),
        "pw_contacts": _per_world_contact_counts(env),
    }


def run_probe2_counterfactual_blast_radius(num_envs: int = 512) -> Dict[str, Any]:
    """Probe 2: 256 LIGHT standing worlds (0..255) + 256 HEAVY falling-into-props worlds (256..511)
    sharing ONE contact pool. Replay exact same GPU state under high-cap ref vs tight nacon/njmax!"""
    half = num_envs // 2
    # Build reference env (high capacity, 3 boxes + cart so heavy half generates dense contacts while light half stands cleanly)
    ref_env = make_g1_29dof_locomotion_env(
        num_envs=num_envs, terrain_kind="flat", num_tier1_box_slots=3, with_tier2_cart=True,
        enable_sim2real=False, nacon_per_world=128, njmax_per_world=512, device="cuda:0", seed=77,
    )
    ref_env.reset(seed=77)
    # Park boxes for LIGHT half (0..half-1) on platform; place boxes & cart RIGHT UNDER/AROUND HEAVY half (half..N-1)!
    for s, qs in enumerate(ref_env.tier1_box_qpos_starts):
        ref_env._qpos_t[:half, qs + 0] = 40.0 + 1.0 * s
        ref_env._qpos_t[:half, qs + 1] = 40.0
        ref_env._qpos_t[:half, qs + 2] = 0.165
        ref_env._qpos_t[half:, qs + 0] = 0.15 + 0.16 * s
        ref_env._qpos_t[half:, qs + 1] = (s - 1) * 0.18
        ref_env._qpos_t[half:, qs + 2] = 0.165
        ref_env._qpos_t[:, qs + 3 : qs + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
    if ref_env.tier2_cart_qpos_id is not None:
        ref_env._qpos_t[:half, ref_env.tier2_cart_qpos_id] = 3.0    # Far away for light half
        ref_env._qpos_t[half:, ref_env.tier2_cart_qpos_id] = -0.60  # Overlapping heavy half

    # Roll 18 steps so heavy half collapses onto boxes+cart while light half stays upright standing!
    torch.manual_seed(123)
    for _ in range(18):
        act = torch.zeros((num_envs, ref_env.num_actions), device="cuda:0")
        act[half:] = torch.empty((half, ref_env.num_actions), device="cuda:0").uniform_(-2.5, 2.5)
        ref_env.step_launch_physics(act)
        torch.cuda.synchronize()

    snap = _snapshot_gpu_state(ref_env)
    test_act = torch.zeros((num_envs, ref_env.num_actions), device="cuda:0")
    test_act[half:] = torch.empty((half, ref_env.num_actions), device="cuda:0").uniform_(-2.5, 2.5)

    # Run TWO independent high-capacity replays to calibrate natural GPU floating-point tolerance!
    r1 = _restore_and_replay_one_step(ref_env, snap, test_act)
    r2 = _restore_and_replay_one_step(ref_env, snap, test_act)
    nat_qpos_err = float(np.max(np.abs(r1["qpos"] - r2["qpos"])))
    nat_qvel_err = float(np.max(np.abs(r1["qvel"] - r2["qvel"])))
    # Threshold for "real physical corruption": > max(1e-3, 10 * natural_noise)
    qpos_thresh = max(1e-3, 10.0 * nat_qpos_err)
    qvel_thresh = max(1e-2, 10.0 * nat_qvel_err)

    report: Dict[str, Any] = {
        "num_envs": num_envs,
        "light_worlds": f"0..{half-1}",
        "heavy_worlds": f"{half}..{num_envs-1}",
        "ref_nacon_peak": r1["nacon_peak"],
        "ref_light_contacts_mean": round(float(r1["pw_contacts"][:half].mean()), 2),
        "ref_heavy_contacts_mean": round(float(r1["pw_contacts"][half:].mean()), 2),
        "ref_light_nefc_max": int(r1["nefc_peak"][:half].max()),
        "ref_heavy_nefc_max": int(r1["nefc_peak"][half:].max()),
        "ref_prop_contact_frac_heavy": round(_prop_contact_world_fraction(ref_env), 4),
        "natural_self_repeat_qpos_err": nat_qpos_err,
        "natural_self_repeat_qvel_err": nat_qvel_err,
        "corruption_thresholds": {"qpos": qpos_thresh, "qvel": qvel_thresh},
        "nacon_sweep": {},
        "njmax_sweep": {},
    }
    del ref_env
    torch.cuda.empty_cache()

    def _eval_constrained(nacon_pw: int, njmax_pw: int) -> Dict[str, Any]:
        c_env = make_g1_29dof_locomotion_env(
            num_envs=num_envs, terrain_kind="flat", num_tier1_box_slots=3, with_tier2_cart=True,
            enable_sim2real=False, nacon_per_world=nacon_pw, njmax_per_world=njmax_pw, device="cuda:0", seed=77,
        )
        res = _restore_and_replay_one_step(c_env, snap, test_act)
        dq = np.max(np.abs(res["qpos"] - r1["qpos"]), axis=-1)
        dv = np.max(np.abs(res["qvel"] - r1["qvel"]), axis=-1)
        corrupted = (dq > qpos_thresh) | (dv > qvel_thresh) | (~np.isfinite(dq)) | (~np.isfinite(dv))
        light_corr = corrupted[:half]
        heavy_corr = corrupted[half:]

        fatal_bits = res["overflow_bits"] & OVERFLOW_FATAL_MASK
        native_flagged = fatal_bits != 0
        light_flagged = native_flagged[:half]
        heavy_flagged = native_flagged[half:]

        # Check which exact bits fired on light vs heavy worlds
        bits_light = {k: int(((res["overflow_bits"][:half] & m) != 0).sum()) for k, m in OVERFLOW_BIT_NAMES.items() if ((res["overflow_bits"][:half] & m) != 0).any()}
        bits_heavy = {k: int(((res["overflow_bits"][half:] & m) != 0).sum()) for k, m in OVERFLOW_BIT_NAMES.items() if ((res["overflow_bits"][half:] & m) != 0).any()}

        # Precision & recall of per_world native bitmask vs true physical corruption
        tp = int((native_flagged & corrupted).sum())
        fp = int((native_flagged & (~corrupted)).sum())
        fn = int(((~native_flagged) & corrupted).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)

        out_row = {
            "naconmax": c_env.naconmax,
            "njmax": c_env.njmax,
            "nacon_peak": res["nacon_peak"],
            "light_corrupted_count": int(light_corr.sum()),
            "light_corrupted_pct": round(100.0 * float(light_corr.mean()), 2),
            "light_max_qpos_err": round(float(dq[:half].max()), 5),
            "light_max_qvel_err": round(float(dv[:half].max()), 4),
            "heavy_corrupted_count": int(heavy_corr.sum()),
            "heavy_corrupted_pct": round(100.0 * float(heavy_corr.mean()), 2),
            "native_flagged_light": int(light_flagged.sum()),
            "native_flagged_heavy": int(heavy_flagged.sum()),
            "bits_light": bits_light,
            "bits_heavy": bits_heavy,
            "per_world_native_tp": tp,
            "per_world_native_fp": fp,
            "per_world_native_fn": fn,
            "per_world_native_precision": round(prec, 4),
            "per_world_native_recall": round(rec, 4),
            "light_contacts_lost": int((r1["pw_contacts"][:half] - res["pw_contacts"][:half] > 0).sum()),
        }
        del c_env
        torch.cuda.empty_cache()
        return out_row

    # 1. Sweep nacon_per_world (keeping njmax=512 generous -> pure shared contact pool contagion!)
    for nac in [8, 12, 16, 20, 24, 32, 48]:
        report["nacon_sweep"][f"nacon_{nac}"] = _eval_constrained(nac, 512)

    # 2. Sweep njmax_per_world (keeping nacon=128 generous -> pure per-world constraint overflow!)
    for nj in [48, 64, 96, 128, 192, 256]:
        report["njmax_sweep"][f"njmax_{nj}"] = _eval_constrained(128, nj)

    return report


def run_probe3_overprovision_cost_subprocess(num_envs: int = 4096) -> Dict[str, Any]:
    """Probe 3: Direct PID NVML VRAM & FPS cost of over-provisioning nacon_per_world & njmax at N=4096."""
    worker = r"""
import json, os, subprocess, sys, threading, time
import torch
from humalab.core.sim_env import make_g1_29dof_locomotion_env

n, nac, nj, boxes, cart = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
pid = os.getpid()
peak_mb = [0.0]
stop = threading.Event()
def poll():
    while not stop.is_set():
        try:
            out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL)
            mb = sum(float(p.split(",")[1]) for p in out.strip().splitlines() if len(p.split(","))==2 and p.split(",")[0].strip().isdigit() and int(p.split(",")[0])==pid)
            if mb > peak_mb[0]: peak_mb[0] = mb
        except Exception:
            pass
        stop.wait(0.05)
t = threading.Thread(target=poll, daemon=True)
t.start()
try:
    t0 = time.perf_counter()
    env = make_g1_29dof_locomotion_env(num_envs=n, terrain_kind="flat", num_tier1_box_slots=boxes, with_tier2_cart=bool(cart), enable_sim2real=False, nacon_per_world=nac, njmax_per_world=nj, device="cuda:0")
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    env.reset(seed=42)
    z = torch.zeros((n, env.num_actions), device="cuda:0")
    for _ in range(5): env.step(z)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(30): env.step(z)
    torch.cuda.synchronize()
    fps = (30 * n) / max(1e-6, time.perf_counter() - t1)
    stop.set(); t.join(1.0)
    print(json.dumps({"status": "OK", "n": n, "nacon_pw": nac, "njmax": nj, "boxes": boxes, "cart": cart, "naconmax": env.naconmax, "build_s": round(build_s, 3), "env_fps": round(fps, 1), "pid_vram_mb": round(peak_mb[0], 1)}))
except Exception as e:
    stop.set(); t.join(1.0)
    print(json.dumps({"status": "FAILED", "n": n, "nacon_pw": nac, "njmax": nj, "error": f"{type(e).__name__}: {e}"}))
"""
    results: List[Dict[str, Any]] = []
    configs = [
        # (nacon_pw, njmax, boxes, cart)
        (16, 256, 0, 0),
        (32, 256, 0, 0),
        (64, 256, 0, 0),
        (128, 256, 0, 0),
        (256, 256, 0, 0),
        (64, 128, 0, 0),
        (64, 384, 0, 0),
        (64, 512, 0, 0),
        (64, 768, 0, 0),
        (128, 512, 3, 1),  # Over-provisioned superset with props
        (256, 768, 3, 1),  # Very conservative superset with props
    ]
    for nac, nj, boxes, cart in configs:
        p = subprocess.run(
            [sys.executable, "-c", worker, str(num_envs), str(nac), str(nj), str(boxes), str(cart)],
            env=os.environ.copy(), capture_output=True, text=True,
        )
        lines = [l for l in p.stdout.strip().splitlines() if l.startswith("{")]
        if lines:
            results.append(json.loads(lines[-1]))
        else:
            results.append({"status": "FAILED", "nacon_pw": nac, "njmax": nj, "stderr": p.stderr[-300:]})
    return {"num_envs": num_envs, "points": results}


def run_probe4_four_state_ppo_gpu_smoke() -> Dict[str, Any]:
    """Probe 4: Live GPU verification of unified train_four_state_ppo across A (zero_rew_term),
    B (four_state_mask), and D (2-bucket per-bucket capacity + four_state_mask)."""
    out: Dict[str, Any] = {}
    for arm_name, mode, bucketed in [
        ("A_single_tight_zero_rew_term", "zero_rew_term", False),
        ("B_single_tight_four_state_mask", "four_state_mask", False),
        ("D_bucketed_isolated_four_state", "four_state_mask", True),
    ]:
        if bucketed:
            env: Any = HumaLabBucketedEnv(
                [
                    BucketSpec("light_flat", num_envs=128, terrain_kind="flat", nacon_per_world=16, njmax_per_world=192, enable_sim2real=False),
                    BucketSpec("heavy_props", num_envs=128, terrain_kind="flat", num_tier1_box_slots=2, with_tier2_cart=True, nacon_per_world=64, njmax_per_world=384, enable_sim2real=False),
                ],
                device="cuda:0",
            )
        else:
            env = make_g1_29dof_locomotion_env(
                num_envs=256, terrain_kind="flat", num_tier1_box_slots=2, with_tier2_cart=True,
                enable_sim2real=False, nacon_per_world=16, njmax_per_world=192, device="cuda:0", seed=42,
            )
        obs0, ex0 = env.reset(seed=42)
        cobs0 = ex0["observations"].get("critic", obs0)
        cfg = PPOConfig(
            obs_dim=obs0.shape[-1],
            critic_obs_dim=cobs0.shape[-1],
            action_dim=env.num_actions,
            hidden_dims=(256, 128, 64),
            lr=1e-3,
            num_epochs=4,
            num_minibatches=4,
            use_obs_norm=True,
            desired_kl=0.01,
            invalid_handling=mode,  # type: ignore[arg-type]
        )
        res = train_four_state_ppo(env, num_iters=10, horizon=24, cfg=cfg, seed=42)
        out[arm_name] = {
            "wall_s": res["wall_s"],
            "attempted_env_steps": res["attempted_env_steps"],
            "valid_env_steps": res["valid_env_steps"],
            "attempted_fps": res["attempted_fps"],
            "effective_fps": res["effective_fps"],
            "mean_adv_sign_flip_pct_prev_inv": round(float(np.mean([h["prev_invalid_sign_flip_pct"] for h in res["history"]])), 2),
            "total_prev_invalid_steps": float(sum(h["prev_invalid_count"] for h in res["history"])),
            "telemetry": res["telemetry"],
        }
        del env
        torch.cuda.empty_cache()
    return out


def main() -> None:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "mjwarp_version": getattr(mjw, "__version__", "?"),
        "warp_version": wp.__version__,
    }
    print("=== [1/4] Probe 1: Real Contact & Constraint Demand ===", flush=True)
    report["probe1_demand"] = run_probe1_contact_demand(num_envs=512)
    print(json.dumps(report["probe1_demand"], indent=2), flush=True)

    print("\n=== [2/4] Probe 2: Counterfactual GPU Replay & Contagion Blast Radius ===", flush=True)
    report["probe2_blast_radius"] = run_probe2_counterfactual_blast_radius(num_envs=512)
    print(json.dumps(report["probe2_blast_radius"], indent=2), flush=True)

    print("\n=== [3/4] Probe 3: Over-Provisioning VRAM & FPS Cost (N=4096) ===", flush=True)
    report["probe3_overprovision_cost"] = run_probe3_overprovision_cost_subprocess(num_envs=4096)
    print(json.dumps(report["probe3_overprovision_cost"], indent=2), flush=True)

    print("\n=== [4/4] Probe 4: Live GPU 4-State PPO Smoke (A vs B vs D) ===", flush=True)
    report["probe4_ppo_smoke"] = run_probe4_four_state_ppo_gpu_smoke()
    print(json.dumps(report["probe4_ppo_smoke"], indent=2), flush=True)

    report["total_wall_s"] = round(time.perf_counter() - t0, 1)
    default_out = "/content/probe_day1_3_go_nogo.json" if Path("/content").exists() else "/tmp/lagrange_go_nogo/probe_day1_3_go_nogo.json"
    out_p = Path(os.environ.get("PROBE_OUT", default_out))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== ALL 4 GO/NO-GO PROBES COMPLETE in {report['total_wall_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
