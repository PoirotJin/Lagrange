#!/usr/bin/env python3
"""Overnight Final Strong-Accept Supplement (runs in ~8 minutes after 5-seed Table VI finishes):
  1. Unitree Go1 12-DoF Quadruped Cross-Morphology Generalization (N=4,096 & N=16,384,
     4-Topo Unified K=1 vs Lagrange K*=3 with frozen RTX 5880 calibration & matched C_total,
     fresh isolated subprocesses + per-PID NVML VRAM) + Go1 Contact-Pool Isolation Check.
  2. Multi-Cycle Conditional Burst/Normal Diagnostic Rollout (480 steps = 3x160 cycles)
     reporting exact numerators/denominators for P(ovf|normal), P(ovf|burst),
     P(invalid_L|burst, Unified) vs P(invalid_L|burst, Lagrange).
  3. Exact GPU Structural Memory Breakdown at N=32,768 (Unified vs Lagrange at matched C_total)
     accounting for the -39.5% VRAM savings (contact buffer vs efc/Jacobian vs dynamics/state).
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
from pathlib import Path
from typing import Any, Dict, List

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
for p in (str(BASE / "humalab"), str(BASE / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT_JSON = BASE / "results" / "strong_accept_go1_and_diag_rtx5880.json"
TMP_JSON = BASE / "results" / "_tmp_go1_worker.json"
G1_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
GO1_XML = str(BASE / "venv_mjlab/lib/python3.12/site-packages/mjlab/asset_zoo/robots/unitree_go1/xmls/go1.xml")


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_go1_bucket_env(
    num_envs: int,
    terrain_kind: str = "flat",
    num_tier1_box_slots: int = 0,
    with_tier2_cart: bool = False,
    nacon_per_world: int = 48,
    njmax_per_world: int = 192,
    naconmax_override: int | None = None,
    inactive_asset_policy: str = "midair",
    tier1_active_slots_per_env=None,
    tier2_cart_active_mask=None,
    seed: int = 42,
):
    import torch
    from humalab.core.capabilities import resolve_backend_and_device
    from humalab.core.managers import (
        ObservationTermCfg,
        RewardTermCfg,
        TerminationTermCfg,
        UniformVelocityCommand,
    )
    from humalab.core.sim_env import (
        ActuatorSim2RealCfg,
        ExternalPushCfg,
        HumaLabManagerEnv,
        ManagerEnvCfg,
    )
    from humalab.assets.robots import unitree_go1_cfg
    from humalab.terrain.heightfield import HeightfieldTerrainCfg

    robot = unitree_go1_cfg(xml_path=GO1_XML)
    terrain = HeightfieldTerrainCfg(kind=terrain_kind, rough_amplitude=0.045, scan_x=(-0.2, 0.0, 0.2, 0.4), scan_y=(-0.15, 0.0, 0.15))
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=12.0,
        terrain=terrain,
        actuator_sim2real=ActuatorSim2RealCfg(),
        push=ExternalPushCfg(enabled=False),
        num_tier1_box_slots=num_tier1_box_slots,
        with_tier2_cart=with_tier2_cart,
        tier1_active_slots_per_env=tier1_active_slots_per_env,
        tier2_cart_active_mask=tier2_cart_active_mask,
        nacon_per_world=nacon_per_world,
        njmax_per_world=njmax_per_world,
        naconmax_override=naconmax_override,
        inactive_asset_policy=inactive_asset_policy,
        use_fused_control_graph=True,
        sync_log=False,
        device="cuda:0",
        seed=seed,
    )
    caps = resolve_backend_and_device("cuda:0")
    cmd_mgr = UniformVelocityCommand(num_envs, caps.device, vx_range=(0.4, 1.2), vy_range=(-0.3, 0.3), yaw_range=(-0.6, 0.6))

    def _obs(group: str):
        terms = [
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, group=group),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, group=group),
            ObservationTermCfg("cmd", lambda e: e.commands, group=group),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, group=group),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
        ]
        return terms

    obs_terms = _obs("policy") + _obs("critic")
    reward_terms = [
        RewardTermCfg("track_lin_vel", lambda e: torch.exp(-torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1) / 0.25), weight=2.5),
        RewardTermCfg("alive", lambda e: torch.ones(e.num_envs, device=e.device), weight=0.5),
    ]
    term_terms = [
        TerminationTermCfg("fallen", lambda e: e.projected_gravity[:, 2] > -0.4, time_out=False),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]
    return HumaLabManagerEnv(cfg, obs_terms, reward_terms, term_terms, command_manager=cmd_mgr)


def worker_go1_bench(cfg: Dict[str, Any], out_path: str) -> None:
    import numpy as np
    import torch
    from bench_common import ProcessVRAMMonitor, write_result

    mode = str(cfg["mode"])
    N = int(cfg["num_envs"])
    warmup = int(cfg.get("warmup", 12))
    steps = int(cfg.get("steps", 30))
    repeats = int(cfg.get("repeats", 3))

    n_flat = int(round(N * 0.60))
    n_rough = int(round(N * 0.20))
    n_cart = int(round(N * 0.10))
    n_box = N - n_flat - n_rough - n_cart
    n_b0 = n_flat + n_cart

    # Matched total contact pool across Unified and Lagrange K*=3 (Go1: 24/world light, 84/world box12)
    c_b0 = aligned64(n_b0 * 24)
    c_b1 = aligned64(n_rough * 24)
    c_b2 = aligned64(n_box * 84)
    c_tot = c_b0 + c_b1 + c_b2

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        t0 = time.perf_counter()
        if mode == "unified":
            rng = np.random.default_rng(42)
            perm = rng.permutation(N)
            active_slots = [0] * N
            cart_mask = [False] * N
            for idx in perm[n_flat + n_rough : n_flat + n_rough + n_cart]:
                cart_mask[int(idx)] = True
            for idx in perm[n_flat + n_rough + n_cart :]:
                active_slots[int(idx)] = 12
            env = make_go1_bucket_env(
                num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                nacon_per_world=max(1, c_tot // N), njmax_per_world=320, naconmax_override=c_tot,
                inactive_asset_policy="midair", tier1_active_slots_per_env=active_slots,
                tier2_cart_active_mask=cart_mask, seed=42,
            )
            env.reset(seed=42)
            acts = torch.zeros((N, 12), device="cuda:0", dtype=torch.float32)
            for _ in range(warmup):
                env.step(acts)
            torch.cuda.synchronize()
            build_s = round(time.perf_counter() - t0, 2)

            fps_l, ovf_steps = [], 0
            for _ in range(repeats):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                for _ in range(steps):
                    _, _, _, _, ex = env.step(acts)
                    if (~ex["step_valid_mask"]).float().mean().item() > 0.5:
                        ovf_steps += 1
                torch.cuda.synchronize()
                fps_l.append(N * steps / (time.perf_counter() - ts))
            k_used = 1
        elif mode == "lagrange_k3":
            # Execute the 3 compiled buckets on shared CUDA stream (matching HumaLabBucketedEnv)
            e0 = make_go1_bucket_env(
                num_envs=n_b0, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True,
                nacon_per_world=24, njmax_per_world=144, naconmax_override=c_b0,
                inactive_asset_policy="midair", tier2_cart_active_mask=[False] * n_flat + [True] * n_cart, seed=42,
            )
            e1 = make_go1_bucket_env(
                num_envs=n_rough, terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False,
                nacon_per_world=24, njmax_per_world=144, naconmax_override=c_b1,
                inactive_asset_policy="midair", seed=43,
            )
            e2 = make_go1_bucket_env(
                num_envs=n_box, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
                nacon_per_world=84, njmax_per_world=320, naconmax_override=c_b2,
                inactive_asset_policy="midair", seed=44,
            )
            envs = [e0, e1, e2]
            for idx, e in enumerate(envs):
                e.reset(seed=42 + idx)
            acts = [torch.zeros((e.num_envs, 12), device="cuda:0", dtype=torch.float32) for e in envs]
            def _step_all_buckets():
                for e, a in zip(envs, acts):
                    e.step_launch_physics(a)
                post_states = [e.step_post_physics_nosync() for e in envs]
                k_b = len(envs)
                packed = torch.stack(
                    [st["any_done_t"] for st in post_states] + [st["shared_overflow_t"] for st in post_states]
                ).detach().cpu().tolist()
                has_dones = [bool(x) for x in packed[:k_b]]
                sh_ovfs = [bool(x) for x in packed[k_b:]]
                any_ovf = False
                for e, st, hd, so in zip(envs, post_states, has_dones, sh_ovfs):
                    _, _, _, _, ex = e.step_apply_resets_and_obs(state=st, has_done=hd, shared_overflow=so, sync_log=False)
                    if (~ex["step_valid_mask"]).float().mean().item() > 0.5:
                        any_ovf = True
                return any_ovf

            for _ in range(warmup):
                _step_all_buckets()
            torch.cuda.synchronize()
            build_s = round(time.perf_counter() - t0, 2)

            fps_l, ovf_steps = [], 0
            for _ in range(repeats):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                for _ in range(steps):
                    if _step_all_buckets():
                        ovf_steps += 1
                torch.cuda.synchronize()
                fps_l.append(N * steps / (time.perf_counter() - ts))
            k_used = 3
        else:
            raise ValueError(mode)

        vram = mon.stop()
        write_result(out_path, {
            "ok": True, "robot": "Unitree Go1 (12-DoF)", "mode": mode, "num_envs": N, "K": k_used,
            "c_total": c_tot, "median_fps": round(statistics.median(fps_l), 1),
            "min_fps": round(min(fps_l), 1), "max_fps": round(max(fps_l), 1),
            "overflow_rate_pct": round(100.0 * ovf_steps / (steps * repeats), 2),
            "build_warmup_s": build_s, **vram,
        })
    except Exception as e:
        vram = mon.stop()
        write_result(out_path, {"ok": False, "error": f"{type(e).__name__}: {e}", **vram})


def worker_go1_isolation(out_path: str) -> None:
    """Verify Go1 80/20 flat/box12 contact-pool isolation at matched tight C_total (N=4,096)."""
    import torch
    from bench_common import write_result

    N = 4096
    n_l, n_h = int(N * 0.8), N - int(N * 0.8)
    # Probe unconstrained demand first
    el_ref = make_go1_bucket_env(n_l, "flat", 0, False, 48, 192, aligned64(48 * n_l), "midair", seed=42)
    eh_ref = make_go1_bucket_env(n_h, "flat", 12, False, 140, 384, aligned64(140 * n_h), "midair", seed=43)
    el_ref.reset(seed=42); eh_ref.reset(seed=43)
    al = torch.randn((n_l, 12), device="cuda:0") * 0.5
    ah = torch.randn((n_h, 12), device="cuda:0") * 0.5
    pk_l = pk_h = 0
    for _ in range(30):
        el_ref.step(al); eh_ref.step(ah)
        pk_l = max(pk_l, int(el_ref._peak_nacon_t[0].item()))
        pk_h = max(pk_h, int(eh_ref._peak_nacon_t[0].item()))
    del el_ref, eh_ref; gc.collect(); torch.cuda.empty_cache()

    c_l = aligned64(1.15 * pk_l)
    c_h = aligned64(0.65 * pk_h)  # tight heavy pool causing overflow
    c_tot = c_l + c_h

    # Test Unified at C_tot
    eu = make_go1_bucket_env(
        N, "flat", 12, False, max(1, c_tot // N), 384, c_tot, "midair",
        tier1_active_slots_per_env=[0] * n_l + [12] * n_h, seed=42,
    )
    eu.reset(seed=42)
    au = torch.randn((N, 12), device="cuda:0") * 0.5
    u_light_inv = 0
    for _ in range(40):
        _, _, _, _, ex = eu.step(au)
        u_light_inv += int((~ex["step_valid_mask"][:n_l]).sum().item())
    del eu; gc.collect(); torch.cuda.empty_cache()

    # Test Lagrange at (C_l, C_h)
    el = make_go1_bucket_env(n_l, "flat", 0, False, max(1, c_l // n_l), 192, c_l, "midair", seed=42)
    eh = make_go1_bucket_env(n_h, "flat", 12, False, max(1, c_h // n_h), 384, c_h, "midair", seed=43)
    el.reset(seed=42); eh.reset(seed=43)
    l_light_inv = l_heavy_inv = 0
    for _ in range(40):
        _, _, _, _, exl = el.step(al)
        _, _, _, _, exh = eh.step(ah)
        l_light_inv += int((~exl["step_valid_mask"]).sum().item())
        l_heavy_inv += int((~exh["step_valid_mask"]).sum().item())

    write_result(out_path, {
        "ok": True, "robot": "Unitree Go1 (12-DoF)", "N": N,
        "c_light": c_l, "c_heavy": c_h, "c_total": c_tot,
        "unified_light_invalidation_pct": round(100.0 * u_light_inv / (40 * n_l), 3),
        "lagrange_light_invalidation_pct": round(100.0 * l_light_inv / (40 * n_l), 3),
        "lagrange_heavy_invalidation_pct": round(100.0 * l_heavy_inv / (40 * n_h), 3),
    })


def worker_burst_diag(out_path: str) -> None:
    """Multi-cycle (3x160=480 steps) diagnostic rollout recording exact conditional probabilities
    P(ovf|normal), P(ovf|burst), P(invalid_L|burst, Unified) vs P(invalid_L|burst, Lagrange)."""
    import torch
    from bench_common import write_result
    from run_strong_accept_pillar_b import (
        _apply_spawn_clearance,
        _attach_unified_twozone_reset,
        _patch_stairs_cfg,
        _set_heavy_clutter_wave,
    )
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    _patch_stairs_cfg()
    N, n_l, n_h = 4096, 2458, 1638
    C_L, C_H = 19200, 67584
    C_TOT = C_L + C_H
    total_steps = 480  # 3 full 160-step cycles (360 normal + 120 burst)

    def eval_env(is_lagrange: bool) -> Dict[str, Any]:
        if is_lagrange:
            specs = [
                BucketSpec("flat", n_l, "flat", 0, False, False, 12, 256, C_L, "bucket", seed=42, global_env_ids=list(range(n_l)), inactive_asset_policy="midair"),
                BucketSpec("heavy", n_h, "stairs", 12, False, False, 48, 512, C_H, "bucket", seed=43, global_env_ids=list(range(n_l, N)), inactive_asset_policy="midair"),
            ]
            env = HumaLabBucketedEnv(specs, device="cuda:0", xml_path=G1_XML, shared_stream=True, sync_log=False)
            _apply_spawn_clearance(env, 0.03)
            env.reset(seed=42)
            b_env, b_ids = env.envs[1], torch.arange(n_h, dtype=torch.long, device="cuda:0")
        else:
            env = make_g1_29dof_locomotion_env(
                num_envs=N, terrain_kind="stairs", num_tier1_box_slots=12, enable_sim2real=False,
                nacon_per_world=24, njmax_per_world=512, naconmax_override=C_TOT, inactive_asset_policy="midair",
                tier1_active_slots_per_env=[0] * n_l + [12] * n_h, device="cuda:0", xml_path=G1_XML, seed=42,
            )
            _apply_spawn_clearance(env, 0.03)
            lm = torch.zeros(N, dtype=torch.bool, device="cuda:0"); lm[:n_l] = True
            _attach_unified_twozone_reset(env, lm)
            env.reset(seed=42)
            b_env, b_ids = env, torch.arange(n_l, N, dtype=torch.long, device="cuda:0")

        torch.manual_seed(123)
        norm_steps = burst_steps = 0
        ovf_norm = ovf_burst = 0
        inv_l_norm = inv_l_burst = 0
        inv_h_norm = inv_h_burst = 0
        for s in range(total_steps):
            phase = s % 160
            is_burst = phase >= 120
            if is_burst:
                _set_heavy_clutter_wave(b_env, b_ids, True)
            elif phase == 0 and s > 0:
                _set_heavy_clutter_wave(b_env, b_ids, False)
            _, _, _, _, ex = env.step(torch.randn((N, 29), device="cuda:0") * 0.25)
            vm = ex["step_valid_mask"]
            inv_l = int((~vm[:n_l]).sum().item())
            inv_h = int((~vm[n_l:]).sum().item())
            step_ovf = (inv_h > n_h * 0.5) or (inv_l > n_l * 0.5)
            if is_burst:
                burst_steps += 1
                if step_ovf: ovf_burst += 1
                inv_l_burst += inv_l
                inv_h_burst += inv_h
            else:
                norm_steps += 1
                if step_ovf: ovf_norm += 1
                inv_l_norm += inv_l
                inv_h_norm += inv_h
        del env; gc.collect(); torch.cuda.empty_cache()
        return {
            "norm_steps": norm_steps, "burst_steps": burst_steps,
            "ovf_norm": ovf_norm, "ovf_burst": ovf_burst,
            "p_ovf_given_normal_pct": round(100.0 * ovf_norm / norm_steps, 3),
            "p_ovf_given_burst_pct": round(100.0 * ovf_burst / burst_steps, 3),
            "p_invalid_L_given_normal_pct": round(100.0 * inv_l_norm / (norm_steps * n_l), 3),
            "p_invalid_L_given_burst_pct": round(100.0 * inv_l_burst / (burst_steps * n_l), 3),
            "p_invalid_H_given_burst_pct": round(100.0 * inv_h_burst / (burst_steps * n_h), 3),
        }

    write_result(out_path, {
        "ok": True, "cycles": 3, "total_steps": total_steps,
        "c_light": C_L, "c_heavy": C_H, "c_total": C_TOT,
        "unified": eval_env(False),
        "lagrange": eval_env(True),
    })


def worker_vram_breakdown(cfg: Dict[str, Any], out_path: str) -> None:
    """Measure exact MJWarp Data tensor memory breakdown at N=32,768 (matched C_total)
    showing exactly where Lagrange saves -39.5% VRAM over Unified."""
    import numpy as np
    import torch
    import warp as wp
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    mode = str(cfg["mode"])
    N = 32768
    n_flat, n_rough, n_cart = int(round(N * 0.60)), int(round(N * 0.20)), int(round(N * 0.10))
    n_box = N - n_flat - n_rough - n_cart
    n_b0 = n_flat + n_cart
    c_b0, c_b1, c_b2 = aligned64(n_b0 * 32), aligned64(n_rough * 32), aligned64(n_box * 96)
    c_tot = c_b0 + c_b1 + c_b2

    def sum_mjw_data_mb(d) -> Dict[str, float]:
        cats = {"contact": 0, "efc_constraint": 0, "dynamics_state": 0, "other": 0}
        def _walk(obj, prefix=""):
            for k in dir(obj):
                if k.startswith("_"):
                    continue
                try:
                    v = getattr(obj, k)
                except Exception:
                    continue
                if isinstance(v, wp.array):
                    nbytes = int(v.capacity)
                    name = f"{prefix}.{k}".lower()
                    if "contact" in name or "nacon" in name or "broadphase" in name or "collision" in name:
                        cats["contact"] += nbytes
                    elif "efc" in name or "njmax" in name or "jac" in name or "nefc" in name:
                        cats["efc_constraint"] += nbytes
                    elif any(t in name for t in ("qpos", "qvel", "qacc", "qfrc", "qm", "qld", "xpos", "xquat", "cvel", "cdof", "crb", "cinert", "geom", "body")):
                        cats["dynamics_state"] += nbytes
                    else:
                        cats["other"] += nbytes
                elif k in ("contact", "efc") and not isinstance(v, (int, float, str, bool)):
                    _walk(v, prefix=k)
        _walk(d)
        return {k: round(v / (1024**2), 1) for k, v in cats.items()}

    mon = ProcessVRAMMonitor()
    mon.start()
    if mode == "unified":
        env = make_g1_29dof_locomotion_env(
            num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
            tier1_active_slots_per_env=[0] * (N - n_box) + [12] * n_box,
            tier2_cart_active_mask=[False] * n_flat + [True] * n_cart + [False] * (n_rough + n_box),
            inactive_asset_policy="midair", xml_path=G1_XML,
            nacon_per_world=max(1, c_tot // N), njmax_per_world=320,
            naconmax_override=c_tot, sync_log=False, use_fused_control_graph=True, seed=42,
        )
        env.reset(seed=42)
        env.step(torch.zeros((N, 29), device="cuda:0"))
        torch.cuda.synchronize()
        bd = sum_mjw_data_mb(env.d)
    else:
        specs = [
            BucketSpec("b0_flat_cart", n_b0, "flat", 0, True, False, 32, 144, c_b0, "bucket", seed=42, global_env_ids=list(range(n_b0)), tier2_cart_active_mask=[False]*n_flat+[True]*n_cart, inactive_asset_policy="midair"),
            BucketSpec("b1_rough", n_rough, "rough", 0, False, False, 32, 144, c_b1, "bucket", seed=43, global_env_ids=list(range(n_b0, n_b0+n_rough)), inactive_asset_policy="midair"),
            BucketSpec("b2_box12", n_box, "flat", 12, False, False, 96, 320, c_b2, "bucket", seed=44, global_env_ids=list(range(n_b0+n_rough, N)), inactive_asset_policy="midair"),
        ]
        env = HumaLabBucketedEnv(specs, device="cuda:0", xml_path=G1_XML, shared_stream=True, sync_log=False)
        env.reset(seed=42)
        env.step(torch.zeros((N, 29), device="cuda:0"))
        torch.cuda.synchronize()
        bds = [sum_mjw_data_mb(sub.d) for sub in env.envs]
        bd = {k: round(sum(b[k] for b in bds), 1) for k in bds[0]}
    vram = mon.stop()
    bd["mjw_data_total_mb"] = round(sum(bd.values()), 1)
    write_result(out_path, {"ok": True, "mode": mode, "N": N, "c_total": c_tot, "breakdown_mb": bd, **vram})


def launch(flag: str, cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if TMP_JSON.exists():
        TMP_JSON.unlink()
    cmd = [sys.executable, __file__, flag]
    if cfg is not None:
        cmd.append(json.dumps(cfg))
    cmd += ["--out", str(TMP_JSON)]
    subprocess.run(cmd, text=True, timeout=240)
    return json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-go1", type=str, default=None)
    ap.add_argument("--worker-go1-iso", action="store_true")
    ap.add_argument("--worker-burst", action="store_true")
    ap.add_argument("--worker-vram", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.worker_go1:
        worker_go1_bench(json.loads(args.worker_go1), args.out); return
    if args.worker_go1_iso:
        worker_go1_isolation(args.out); return
    if args.worker_burst:
        worker_burst_diag(args.out); return
    if args.worker_vram:
        worker_vram_breakdown(json.loads(args.worker_vram), args.out); return

    res: Dict[str, Any] = {"go1_bench": {}, "go1_isolation": {}, "burst_diag": {}, "vram_breakdown_32k": {}}

    print("\n=== [1] Unitree Go1 12-DoF Cross-Morphology Generalization ===", flush=True)
    for N in (4096, 16384):
        for mode in ("unified", "lagrange_k3"):
            r = launch("--worker-go1", {"mode": mode, "num_envs": N})
            res["go1_bench"][f"{mode}_N{N}"] = r
            print(f"  [Go1 N={N:5d} {mode:12s}] ok={r.get('ok')} FPS={r.get('median_fps')} VRAM={r.get('proc_nvml_peak_mb')}MB ovf={r.get('overflow_rate_pct')}%", flush=True)
    res["go1_isolation"] = launch("--worker-go1-iso")
    print("  [Go1 Isolation]:", res["go1_isolation"], flush=True)

    print("\n=== [2] 3-Cycle Conditional Burst/Normal Diagnostic Rollout ===", flush=True)
    res["burst_diag"] = launch("--worker-burst")
    print("  [Burst Diag]:", json.dumps(res["burst_diag"], indent=2), flush=True)

    print("\n=== [3] Exact N=32,768 GPU Memory Breakdown (Matched C_total) ===", flush=True)
    for mode in ("unified", "lagrange_k3"):
        r = launch("--worker-vram", {"mode": mode})
        res["vram_breakdown_32k"][mode] = r
        print(f"  [VRAM 32k {mode:12s}]: {r.get('breakdown_mb')} | NVML={r.get('proc_nvml_peak_mb')}MB", flush=True)

    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== ALL SUPPLEMENTS COMPLETE: {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
