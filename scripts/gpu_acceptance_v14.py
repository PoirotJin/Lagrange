"""GPU Quantitative Acceptance Gate Suite for Lagrange Core v1.4 (Colab A100 / MJWarp 4.1).

Verifies all 6 GPU-only physical, CUDA Graph, multi-stream, overflow, friction, and RL invariants
BEFORE re-running the full paper benchmark matrix. Exits non-zero if ANY gate fails.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def gate1_g1_parity() -> Dict[str, Any]:
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    env = make_g1_29dof_locomotion_env(num_envs=16, terrain_kind="flat", enable_sim2real=False, device="cuda:0")
    assert env.use_gpu and env.caps.backend == "mjwarp", f"Expected mjwarp backend, got {env.caps}"
    res = env.verify_cpu_gpu_parity(num_steps=15, env_idx=0)
    assert res["finite"], f"Parity produced non-finite state: {res}"
    assert res["max_qpos_err"] < 0.05, f"G1 GPU/CPU qpos parity too large: {res}"
    assert res["max_quat_err_rad"] < 0.05, f"G1 GPU/CPU quat parity too large: {res}"
    return res


def gate2_multistream_buckets_and_1000step_stability() -> Dict[str, Any]:
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv

    specs = [
        BucketSpec("rough_loco", num_envs=128, terrain_kind="rough", enable_sim2real=False),
        BucketSpec("flat_props_cart", num_envs=128, terrain_kind="flat", num_tier1_box_slots=2, with_tier2_cart=True, enable_sim2real=False),
    ]
    benv = HumaLabBucketedEnv(specs, device="cuda:0")
    assert benv.use_gpu
    benv.reset(seed=42)

    # 1. Verify non-default Torch caller stream execution matches cleanly with zero NaN & stable parked boxes
    ext_stream = torch.cuda.Stream(device="cuda:0")
    max_box_vel = 0.0
    t0 = time.perf_counter()
    with torch.cuda.stream(ext_stream):
        acts = torch.zeros((benv.num_envs, benv.num_actions), device="cuda:0")
        for st in range(1000):
            if st % 50 == 10:
                # Random partial reset on bucket 1
                r_ids = torch.randperm(128, device="cuda:0")[:16]
                benv.envs[1].reset_envs(r_ids)
            obs, rew, term, trunc, ex = benv.step(acts)
            assert bool(torch.isfinite(obs).all().item()), f"Non-finite obs at step {st}"
            assert bool(torch.isfinite(rew).all().item()), f"Non-finite rew at step {st}"
            if st < 200:
                e1 = benv.envs[1]
                for s, vs in enumerate(e1.tier1_box_qvel_starts):
                    inactive = e1.tier1_slot_active[:, s] < 0.5
                    if inactive.any():
                        bv = float(e1._qvel_t[inactive, vs : vs + 6].abs().max().item())
                        max_box_vel = max(max_box_vel, bv)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    benv.assert_graph_pointers_stable()
    caps = benv.graph_capture_counts()
    assert caps == [1, 1], f"Unexpected recapture during 1000 steps + partial resets: {caps}"
    assert max_box_vel < 1.0, f"Parked Tier-1 box moved/bounced on flat plane! max |qvel|={max_box_vel}"
    return {
        "steps": 1000,
        "total_envs": benv.num_envs,
        "ctrl_fps": round(1000 * benv.num_envs / max(1e-6, wall_s), 1),
        "graph_capture_counts": caps,
        "parked_box_max_qvel": round(max_box_vel, 5),
        "drop_rate": round(benv.drop_rate(), 6),
    }


def gate3_gpu_nan_injection_recovery() -> Dict[str, Any]:
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    env = make_g1_29dof_locomotion_env(num_envs=32, terrain_kind="flat", enable_sim2real=False, device="cuda:0")
    env.reset(seed=7)
    # Poison world 0 qpos, qvel, and qacc_warmstart directly on GPU
    env._qpos_t[0, 0] = float("nan")
    env._qvel_t[0, 0] = float("nan")
    if env._qacc_warmstart_t is not None:
        env._qacc_warmstart_t[0, 0] = float("nan")

    obs, rew, term, trunc, ex = env.step(torch.zeros((32, env.num_actions), device="cuda:0"))
    valid = ex["step_valid_mask"]
    assert not bool(valid[0].item()), "Poisoned GPU world 0 was NOT flagged invalid!"
    assert not bool(term[0].item()), "Poisoned GPU world 0 must have terminated=False!"
    assert bool(trunc[0].item()), "Poisoned GPU world 0 must have truncated=True!"
    assert float(rew[0].item()) == 0.0
    assert bool(valid[1:].all().item()), f"Healthy worlds contaminated: {(~valid[1:]).sum().item()}"
    assert bool(torch.isfinite(obs).all().item()), "Post-reset obs still contains NaN!"

    # Next step: world 0 MUST recover completely (proves masked mjw.reset_data cleared warmstart!)
    obs2, rew2, term2, trunc2, ex2 = env.step(torch.zeros((32, env.num_actions), device="cuda:0"))
    assert bool(ex2["step_valid_mask"].all().item()), "GPU world 0 stayed poisoned after reset!"
    assert bool(torch.isfinite(obs2).all().item())
    return {"recovered_cleanly": True, "has_masked_reset_data": env.caps.has_masked_reset_data}


def gate4_native_overflow_trigger() -> Dict[str, Any]:
    from humalab.assets.robots import unitree_g1_29dof_cfg
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
    from humalab.core.sim_env import HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain.heightfield import HeightfieldTerrainCfg

    cfg = ManagerEnvCfg(
        robot=unitree_g1_29dof_cfg(legs_only=False),
        num_envs=16,
        terrain=HeightfieldTerrainCfg(kind="flat"),
        nacon_per_world=1,   # Deliberately tiny so contacts overflow!
        njmax_per_world=8,   # Deliberately tiny so constraints overflow!
        device="cuda:0",
    )
    env = HumaLabManagerEnv(
        cfg,
        [ObservationTermCfg("q", lambda e: e.joint_pos)],
        [RewardTermCfg("r", lambda e: torch.ones(e.num_envs, device=e.device))],
        [TerminationTermCfg("to", lambda e: e.episode_length_buf >= 500, time_out=True)],
    )
    env.reset(seed=1)
    # Drop robot slightly so feet hit floor and exceed tiny nacon/njmax
    triggered_invalid = False
    max_ovf_bits = 0
    for _ in range(10):
        _, _, _, _, ex = env.step(torch.zeros((16, env.num_actions), device="cuda:0"))
        ob = int(ex["overflow_bits"].max().item())
        max_ovf_bits = max(max_ovf_bits, ob)
        if not bool(ex["step_valid_mask"].all().item()):
            triggered_invalid = True
            break
    assert triggered_invalid, f"Tiny capacity (nacon=1/world, njmax=8) failed to flag invalid steps!"
    return {
        "has_native_overflow": env.caps.has_native_overflow,
        "max_overflow_bits": max_ovf_bits,
        "triggered_invalid": triggered_invalid,
    }


def gate5_meta_env_foot_friction_and_pure_obs() -> Dict[str, Any]:
    import warp as wp
    from humalab.envs.meta_env import CATALOG_MU, G1MocapStairsPool, precompile_g1_assets

    mjm, meta = precompile_g1_assets(device="cuda:0")
    assert len(meta["foot_gids"]) > 0, "precompile_g1_assets found 0 foot_gids!"
    pool = G1MocapStairsPool(mjm, meta, nworld=16, substeps=4, device="cuda:0")

    # Assign 4 worlds per friction tier (0.55, 0.75, 0.95, 1.15) on flat floor
    mu_vec = torch.tensor(list(CATALOG_MU), dtype=torch.float32, device="cuda:0").repeat_interleave(4)
    pool.reset_with_recipes(
        torch.ones(16, dtype=torch.bool, device="cuda:0"),
        torch.zeros(16, device="cuda:0"),
        torch.full((16,), 0.32, device="cuda:0"),
        torch.zeros(16, dtype=torch.long, device="cuda:0"),
        mu_vec,
        add_noise=False,
    )
    # Check pure side-effect-free compute_obs (calling twice returns bit-identical outputs!)
    o1, c1, s1 = pool.compute_obs()
    o2, c2, s2 = pool.compute_obs()
    assert torch.equal(o1, o2) and torch.equal(c1, c2) and torch.equal(s1, s2), "compute_obs() has side effects!"

    # Step 15 control steps so feet make firm floor contact, then inspect ACTUAL d.contact.friction!
    zeros = torch.zeros((16, pool.nu), device="cuda:0")
    for _ in range(15):
        pool.step_actions(zeros)
    wp.synchronize()

    ncon = int(pool.nacon[0].item())
    assert ncon > 0, "Expected active foot-floor contacts after 15 steps!"
    c_wid = wp.to_torch(pool.d.contact.worldid)[:ncon].cpu().numpy()
    c_fric = wp.to_torch(pool.d.contact.friction)[:ncon, 0].cpu().numpy()

    tier_measured: Dict[str, float] = {}
    max_fric_err = 0.0
    for idx, target_mu in enumerate(CATALOG_MU):
        w_lo, w_hi = idx * 4, (idx + 1) * 4
        mask = (c_wid >= w_lo) & (c_wid < w_hi)
        assert mask.any(), f"No contacts found for friction tier {target_mu} (worlds {w_lo}..{w_hi-1})"
        vals = c_fric[mask]
        mean_mu = float(np.mean(vals))
        err = float(np.max(np.abs(vals - target_mu)))
        max_fric_err = max(max_fric_err, err)
        tier_measured[f"mu_{target_mu:.2f}"] = round(mean_mu, 5)
    assert max_fric_err < 1e-4, f"Actual contact friction mismatched recipe! {tier_measured}, max_err={max_fric_err}"
    return {
        "foot_gids_count": len(meta["foot_gids"]),
        "pure_obs_identical": True,
        "graph_capture_count": pool.graph_capture_count,
        "measured_contact_friction": tier_measured,
        "max_fric_err": round(max_fric_err, 7),
    }


def gate6_bucketed_amp_smoke() -> Dict[str, Any]:
    from humalab.algos.amp import AMPConfig, train_amp
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.motion.motion_lib import GPUMotionLibrary, make_procedural_walk_clip

    benv = HumaLabBucketedEnv(
        [
            BucketSpec("flat", num_envs=32, terrain_kind="flat", enable_sim2real=False),
            BucketSpec("boxes", num_envs=32, terrain_kind="flat", num_tier1_box_slots=1, enable_sim2real=False),
        ],
        device="cuda:0",
    )
    mlib = GPUMotionLibrary([make_procedural_walk_clip(num_dof=29, looping=True)], device="cuda:0")
    res = train_amp(
        benv,
        mlib,
        cfg=AMPConfig(num_iters=2, horizon=8, disc_updates_per_iter=2, ppo_epochs=2, num_minibatches=2),
    )
    last = res["history"][-1]
    assert np.isfinite(last["disc_loss"]), f"AMP disc_loss non-finite: {last}"
    return {"e2e_fps": round(res["e2e_fps"], 1), "last_metrics": last}


def main() -> None:
    gates = [
        ("gate1_g1_parity", gate1_g1_parity),
        ("gate2_multistream_1000step", gate2_multistream_buckets_and_1000step_stability),
        ("gate3_gpu_nan_recovery", gate3_gpu_nan_injection_recovery),
        ("gate4_native_overflow", gate4_native_overflow_trigger),
        ("gate5_meta_foot_friction", gate5_meta_env_foot_friction_and_pure_obs),
        ("gate6_bucketed_amp_smoke", gate6_bucketed_amp_smoke),
    ]
    report: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "gates": {}}
    failed = []
    for name, fn in gates:
        t0 = time.perf_counter()
        print(f"=== Running {name} ===", flush=True)
        try:
            out = fn()
            dt = round(time.perf_counter() - t0, 2)
            report["gates"][name] = {"status": "PASS", "wall_s": dt, **out}
            print(f"  PASS ({dt}s): {out}", flush=True)
        except Exception as e:
            dt = round(time.perf_counter() - t0, 2)
            report["gates"][name] = {"status": "FAIL", "wall_s": dt, "error": repr(e)}
            print(f"  FAIL ({dt}s): {e!r}", flush=True)
            failed.append(name)

    out_path = Path("/content/gpu_acceptance_v14.json")
    if out_path.parent.exists():
        out_path.write_text(json.dumps(report, indent=2))
    print("\n=== GPU ACCEPTANCE SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
