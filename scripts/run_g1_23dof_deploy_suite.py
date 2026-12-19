#!/usr/bin/env python3
"""Paired 3-Seed Unitree G1-23DoF EDU Deployment Training, ONNX Export & Cross-Backend Validation Suite.

Follows our pre-registered Sim2Real deployment protocol:
  1. Trains paired 3-seed arms (`seeds = [42, 43, 44]`) with identical 80-D pure-proprioceptive
     `unitree_rl_mjlab` actor, 104-D asymmetric privileged critic, DR, and environment-step budget
     (`N = 8,192`, `iters = 500`, `98.3M` env steps/seed):
       - Arm A: `g1-23dof-flat`  (Flat-Only baseline)
       - Arm B: `g1-23dof-3topo` (Multi-Topology: 50% Flat / 25% Rough 5cm / 25% Low-Rubble 12-Box)
  2. Exports every trained checkpoint to a self-contained drop-in `unitree_rl_mjlab` bundle:
       - `exported/policy.onnx` + `params/deploy.yaml` (zero-edit C++ controller drop-in)
       - `policy.pt` (TorchScript) + `policy_numpy.npz` (zero-PyTorch NumPy) + `manifest.json`
  3. Runs deterministic pure-CPU MuJoCo 4.1.0 + `G1SafetyController` (`strict_proprioceptive=True`)
     Cross-Backend Validation on all 6 bundles:
       - 6-case Flat perturbation stress matrix (standing, nominal, 0.90x/1.10x/0.85x motor, 40ms delay)
       - 5-seed Rough 4cm heightfield traversal
       - Held-out Fixed Low Discrete Obstacles height sweep (`h = 1, 2, 3, 4, 5 cm`, 5 trials/height)
  4. Selects the median seed per arm by pre-registered rule (non-flat obstacle + rough score) and
     copies the ready-to-deploy bundles into `SELECTED_FOR_REAL_G1/{flat_only,lagrange_3topo}/`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch

from humalab.assets.paths import BUILTIN_ASSET_CATALOG, resolve_asset_xml
from humalab.assets.robots import build_robot_spec, extract_robot_metadata, unitree_g1_23dof_cfg
from humalab.deploy.g1.exporter import export_g1_policy_bundle, load_exported_g1_policy
from humalab.deploy.g1.hw_safety import G1SafetyCfg, G1SafetyController
from humalab.deploy.g1.obs_contract import build_g1_obs_numpy
from humalab.deploy.g1.sim2sim_verify import verify_g1_bundle_sim2sim
from humalab.deploy.g1.spec import G1RealOverlayCfg, build_g1_deploy_spec
from humalab.eval.metrics import locomotion_gate_metrics
from humalab.terrain import HeightfieldTerrainCfg, build_multi_terrain_heightfield, inject_heightfield_into_spec


def _eval_fixed_discrete_obstacles_cpu(
    bundle_dir: Path,
    xml_path: str,
    *,
    obstacle_height_m: float,
    num_trials: int = 5,
    cmd_vx: float = 0.60,
    horizon_steps: int = 300,
    action_delay_steps: int = 1,
    backend: str = "numpy",
    base_seed: int = 7000,
) -> Dict[str, Any]:
    """Held-out deterministic pure-CPU MuJoCo 4.1.0 fixed low discrete obstacle track (h cm blocks)."""
    policy_fn, spec, _ = load_exported_g1_policy(bundle_dir, backend=backend)
    rcfg = unitree_g1_23dof_cfg(xml_path=xml_path, legs_only=False, use_fixstand_default_pose=True)

    gait_period_s = 0.6
    for t in spec.obs_layout:
        if t.get("name") == "gait_phase":
            gait_period_s = float(t.get("period", 0.6))
            break

    trial_rows: List[Dict[str, Any]] = []
    for t_i in range(num_trials):
        rng = np.random.default_rng(base_seed + t_i * 97 + int(round(obstacle_height_m * 1000)))
        mjspec = build_robot_spec(rcfg)
        tcfg = HeightfieldTerrainCfg(kind="flat", seed=base_seed + t_i)
        z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
        inject_heightfield_into_spec(mjspec, tcfg, z_map, hx, hy)

        # Inject fixed low discrete obstacles (height = h, staggered across walking corridor x in [0.65, 3.10])
        h_half = max(0.002, float(obstacle_height_m) * 0.5)
        for row in range(6):
            for col in range(2):
                ox = 0.65 + 0.42 * row + float(rng.uniform(-0.04, 0.04))
                oy = (-0.22 if (row + col) % 2 == 0 else 0.22) + float(rng.uniform(-0.08, 0.08))
                if col == 1:
                    oy = float(rng.uniform(-0.18, 0.18))
                g = mjspec.worldbody.add_geom()
                g.name = f"fixed_obs_{row}_{col}"
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.pos = [ox, oy, h_half]
                g.size = [0.09, 0.16, h_half]
                g.friction = [0.9, 0.005, 0.0001]
                g.contype = 1
                g.conaffinity = 1

        for k in list(mjspec.keys):
            mjspec.delete(k)
        mjm = mjspec.compile()
        meta = extract_robot_metadata(mjm, rcfg)
        mjd = mujoco.MjData(mjm)

        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[:] = meta.default_qpos
        mjd.qpos[meta.joint_qpos_ids] = np.asarray(spec.default_joint_pos, dtype=np.float64)
        mjd.qvel[:] = 0.0
        mujoco.mj_forward(mjm, mjd)

        safety = G1SafetyController(spec, G1SafetyCfg(torque_safety_fraction=float(spec.overlay.get("torque_safety_fraction", 0.80))))
        safety.reset(initial_q=np.asarray(spec.default_joint_pos, dtype=np.float32), skip_ramp=True)

        nu = spec.num_actions
        cmd = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
        last_act = np.zeros(nu, dtype=np.float32)
        delay_q: deque[np.ndarray] = deque([np.zeros(nu, dtype=np.float32)] * max(1, action_delay_steps + 1), maxlen=max(1, action_delay_steps + 1))

        x0 = float(mjd.qpos[meta.root_qpos_adr + 0])
        steps_alive = 0
        estop_reason = ""
        tilt_sq: List[float] = []
        v_sq: List[float] = []
        global_phase = 0.0

        for _ in range(horizon_steps):
            q_wxyz = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
            rmat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rmat, q_wxyz)
            R = rmat.reshape(3, 3)

            ang_b = mjd.qvel[meta.root_qvel_adr + 3 : meta.root_qvel_adr + 6].astype(np.float32)
            pgrav = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            q_j = mjd.qpos[meta.joint_qpos_ids].astype(np.float32)
            dq_j = mjd.qvel[meta.joint_qvel_ids].astype(np.float32)

            global_phase = math.fmod(global_phase + float(spec.control_dt_s) / max(gait_period_s, 1e-4), 1.0)
            obs = build_g1_obs_numpy(
                spec,
                ang_vel_b=ang_b,
                proj_grav=pgrav,
                cmd_xyz=cmd,
                q_pol=q_j,
                dq_pol=dq_j,
                last_act=last_act,
                phase_01=global_phase,
                allow_legacy_privileged_fallback=False,
            )
            raw_act = policy_fn(obs)
            delay_q.append(raw_act)
            delayed_act = delay_q[0]

            cmd_out = safety.compute_safe_command(
                raw_action=delayed_act,
                q_meas=q_j,
                dq_meas=dq_j,
                proj_gravity=pgrav,
                dt_s=spec.control_dt_s,
                telemetry_age_ms=2.0,
            )
            if cmd_out.estop_tripped:
                estop_reason = cmd_out.estop_reason
                break

            for _ in range(spec.decimation):
                tau = cmd_out.kp * (cmd_out.q_target - mjd.qpos[meta.joint_qpos_ids]) - cmd_out.kd * mjd.qvel[meta.joint_qvel_ids]
                tau = np.clip(tau, -safety.effort_limit, safety.effort_limit)
                mjd.ctrl[:] = tau
                mujoco.mj_step(mjm, mjd)

            last_act = raw_act
            q_wxyz2 = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
            mujoco.mju_quat2Mat(rmat, q_wxyz2)
            R2 = rmat.reshape(3, 3)
            lin_b2 = (R2.T @ mjd.qvel[meta.root_qvel_adr : meta.root_qvel_adr + 3]).astype(np.float32)
            pgrav2 = (R2.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            v_sq.append(float(np.sum((lin_b2[:2] - cmd[:2]) ** 2)))
            tilt_sq.append(float(pgrav2[0] ** 2 + pgrav2[1] ** 2))
            steps_alive += 1
            if mjd.qpos[meta.root_qpos_adr + 2] < 0.42 or pgrav2[2] > -0.5:
                break

        fwd_m = float(mjd.qpos[meta.root_qpos_adr + 0]) - x0
        alive_pct = 100.0 * steps_alive / float(horizon_steps)
        success = (steps_alive == horizon_steps) and (not estop_reason) and (fwd_m >= 2.0)
        trial_rows.append({
            "trial": t_i,
            "success": bool(success),
            "alive_pct": round(alive_pct, 2),
            "forward_m": round(fwd_m, 3),
            "vel_rmse": round(math.sqrt(sum(v_sq) / max(1, len(v_sq))), 4),
            "tilt_rms": round(math.sqrt(sum(tilt_sq) / max(1, len(tilt_sq))), 4),
            "estop": estop_reason,
        })

    sr = 100.0 * sum(1 for r in trial_rows if r["success"]) / max(1, len(trial_rows))
    return {
        "height_cm": round(obstacle_height_m * 100.0, 1),
        "success_rate_pct": round(sr, 2),
        "mean_forward_m": round(float(np.mean([r["forward_m"] for r in trial_rows])), 3),
        "mean_alive_pct": round(float(np.mean([r["alive_pct"] for r in trial_rows])), 2),
        "mean_tilt_rms": round(float(np.mean([r["tilt_rms"] for r in trial_rows])), 4),
        "trials": trial_rows,
    }


def _eval_rough_amplitude_cpu(
    bundle_dir: Path,
    xml_path: str,
    *,
    rough_amplitude_m: float,
    num_trials: int = 5,
    cmd_vx: float = 0.65,
    horizon_steps: int = 250,
    action_delay_steps: int = 1,
    backend: str = "numpy",
    base_seed: int = 5100,
) -> Dict[str, Any]:
    """Deterministic pure-CPU MuJoCo 4.1.0 rough heightfield traversal at arbitrary amplitude."""
    policy_fn, spec, _ = load_exported_g1_policy(bundle_dir, backend=backend)
    rcfg = unitree_g1_23dof_cfg(xml_path=xml_path, legs_only=False, use_fixstand_default_pose=True)
    gait_period_s = 0.6
    for t in spec.obs_layout:
        if t.get("name") == "gait_phase":
            gait_period_s = float(t.get("period", 0.6))
            break

    trial_rows: List[Dict[str, Any]] = []
    for t_i in range(num_trials):
        mjspec = build_robot_spec(rcfg)
        tcfg = HeightfieldTerrainCfg(kind="rough", rough_amplitude=float(rough_amplitude_m), seed=base_seed + t_i)
        z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
        inject_heightfield_into_spec(mjspec, tcfg, z_map, hx, hy)
        for k in list(mjspec.keys):
            mjspec.delete(k)
        mjm = mjspec.compile()
        meta = extract_robot_metadata(mjm, rcfg)
        mjd = mujoco.MjData(mjm)
        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[:] = meta.default_qpos
        mjd.qpos[meta.joint_qpos_ids] = np.asarray(spec.default_joint_pos, dtype=np.float64)
        z0 = float(z_map[z_map.shape[0] // 2, z_map.shape[1] // 2])
        mjd.qpos[meta.root_qpos_adr + 2] += z0
        mjd.qvel[:] = 0.0
        mujoco.mj_forward(mjm, mjd)

        safety = G1SafetyController(spec, G1SafetyCfg(torque_safety_fraction=float(spec.overlay.get("torque_safety_fraction", 0.80))))
        safety.reset(initial_q=np.asarray(spec.default_joint_pos, dtype=np.float32), skip_ramp=True)
        nu = spec.num_actions
        cmd = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
        last_act = np.zeros(nu, dtype=np.float32)
        delay_q: deque[np.ndarray] = deque([np.zeros(nu, dtype=np.float32)] * max(1, action_delay_steps + 1), maxlen=max(1, action_delay_steps + 1))
        x0 = float(mjd.qpos[meta.root_qpos_adr + 0])
        steps_alive = 0
        estop_reason = ""
        global_phase = 0.0

        for _ in range(horizon_steps):
            q_wxyz = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
            rmat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rmat, q_wxyz)
            R = rmat.reshape(3, 3)
            ang_b = mjd.qvel[meta.root_qvel_adr + 3 : meta.root_qvel_adr + 6].astype(np.float32)
            pgrav = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            q_j = mjd.qpos[meta.joint_qpos_ids].astype(np.float32)
            dq_j = mjd.qvel[meta.joint_qvel_ids].astype(np.float32)
            global_phase = math.fmod(global_phase + float(spec.control_dt_s) / max(gait_period_s, 1e-4), 1.0)
            obs = build_g1_obs_numpy(
                spec, ang_vel_b=ang_b, proj_grav=pgrav, cmd_xyz=cmd, q_pol=q_j, dq_pol=dq_j,
                last_act=last_act, phase_01=global_phase, allow_legacy_privileged_fallback=False,
            )
            raw_act = policy_fn(obs)
            delay_q.append(raw_act)
            cmd_out = safety.compute_safe_command(
                raw_action=delay_q[0], q_meas=q_j, dq_meas=dq_j, proj_gravity=pgrav,
                dt_s=spec.control_dt_s, telemetry_age_ms=2.0,
            )
            if cmd_out.estop_tripped:
                estop_reason = cmd_out.estop_reason
                break
            for _ in range(spec.decimation):
                tau = cmd_out.kp * (cmd_out.q_target - mjd.qpos[meta.joint_qpos_ids]) - cmd_out.kd * mjd.qvel[meta.joint_qvel_ids]
                mjd.ctrl[:] = np.clip(tau, -safety.effort_limit, safety.effort_limit)
                mujoco.mj_step(mjm, mjd)
            last_act = raw_act
            steps_alive += 1
            if mjd.qpos[meta.root_qpos_adr + 2] < 0.35 or pgrav[2] > -0.5:
                break

        fwd_m = float(mjd.qpos[meta.root_qpos_adr + 0]) - x0
        alive_pct = 100.0 * steps_alive / float(horizon_steps)
        success = (steps_alive == horizon_steps) and (not estop_reason) and (fwd_m >= 1.8)
        trial_rows.append({"trial": t_i, "success": bool(success), "alive_pct": round(alive_pct, 2), "forward_m": round(fwd_m, 3), "estop": estop_reason})

    sr = 100.0 * sum(1 for r in trial_rows if r["success"]) / max(1, len(trial_rows))
    return {
        "amplitude_cm": round(rough_amplitude_m * 100.0, 1),
        "success_rate_pct": round(sr, 2),
        "mean_forward_m": round(float(np.mean([r["forward_m"] for r in trial_rows])), 3),
        "mean_alive_pct": round(float(np.mean([r["alive_pct"] for r in trial_rows])), 2),
        "trials": trial_rows,
    }


def _eval_movable_rubble_cpu(
    bundle_dir: Path,
    xml_path: str,
    *,
    num_trials: int = 5,
    cmd_vx: float = 0.60,
    horizon_steps: int = 300,
    action_delay_steps: int = 1,
    backend: str = "numpy",
    base_seed: int = 6100,
) -> Dict[str, Any]:
    """Deterministic pure-CPU MuJoCo 4.1.0 12-box movable rubble scatter traversal."""
    policy_fn, spec, _ = load_exported_g1_policy(bundle_dir, backend=backend)
    rcfg = unitree_g1_23dof_cfg(xml_path=xml_path, legs_only=False, use_fixstand_default_pose=True)
    gait_period_s = 0.6
    for t in spec.obs_layout:
        if t.get("name") == "gait_phase":
            gait_period_s = float(t.get("period", 0.6))
            break

    trial_rows: List[Dict[str, Any]] = []
    hs = 0.04
    for t_i in range(num_trials):
        rng = np.random.default_rng(base_seed + t_i * 53)
        mjspec = build_robot_spec(rcfg)
        tcfg = HeightfieldTerrainCfg(kind="flat", seed=base_seed + t_i)
        z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
        inject_heightfield_into_spec(mjspec, tcfg, z_map, hx, hy)
        for s in range(12):
            row, col = s // 4, s % 4
            bx = 0.55 + 0.42 * row + float(rng.uniform(-0.08, 0.08))
            by = -0.50 + 0.34 * col + float(rng.uniform(-0.07, 0.07))
            body = mjspec.worldbody.add_body()
            body.name = f"rubble_box_{s}"
            body.pos = [bx, by, hs + 0.004]
            fj = body.add_freejoint()
            fj.name = f"rubble_free_{s}"
            g = body.add_geom()
            g.name = f"rubble_geom_{s}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [hs, hs, hs]
            g.mass = 1.5
            g.friction = [0.8, 0.005, 0.0001]
            g.contype = 1
            g.conaffinity = 1
        for k in list(mjspec.keys):
            mjspec.delete(k)
        mjm = mjspec.compile()
        meta = extract_robot_metadata(mjm, rcfg)
        mjd = mujoco.MjData(mjm)
        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[: len(meta.default_qpos)] = meta.default_qpos
        mjd.qpos[meta.joint_qpos_ids] = np.asarray(spec.default_joint_pos, dtype=np.float64)
        mjd.qvel[:] = 0.0
        mujoco.mj_forward(mjm, mjd)

        safety = G1SafetyController(spec, G1SafetyCfg(torque_safety_fraction=float(spec.overlay.get("torque_safety_fraction", 0.80))))
        safety.reset(initial_q=np.asarray(spec.default_joint_pos, dtype=np.float32), skip_ramp=True)
        nu = spec.num_actions
        cmd = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
        last_act = np.zeros(nu, dtype=np.float32)
        delay_q: deque[np.ndarray] = deque([np.zeros(nu, dtype=np.float32)] * max(1, action_delay_steps + 1), maxlen=max(1, action_delay_steps + 1))
        x0 = float(mjd.qpos[meta.root_qpos_adr + 0])
        steps_alive = 0
        estop_reason = ""
        global_phase = 0.0

        for _ in range(horizon_steps):
            q_wxyz = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
            rmat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rmat, q_wxyz)
            R = rmat.reshape(3, 3)
            ang_b = mjd.qvel[meta.root_qvel_adr + 3 : meta.root_qvel_adr + 6].astype(np.float32)
            pgrav = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            q_j = mjd.qpos[meta.joint_qpos_ids].astype(np.float32)
            dq_j = mjd.qvel[meta.joint_qvel_ids].astype(np.float32)
            global_phase = math.fmod(global_phase + float(spec.control_dt_s) / max(gait_period_s, 1e-4), 1.0)
            obs = build_g1_obs_numpy(
                spec, ang_vel_b=ang_b, proj_grav=pgrav, cmd_xyz=cmd, q_pol=q_j, dq_pol=dq_j,
                last_act=last_act, phase_01=global_phase, allow_legacy_privileged_fallback=False,
            )
            raw_act = policy_fn(obs)
            delay_q.append(raw_act)
            cmd_out = safety.compute_safe_command(
                raw_action=delay_q[0], q_meas=q_j, dq_meas=dq_j, proj_gravity=pgrav,
                dt_s=spec.control_dt_s, telemetry_age_ms=2.0,
            )
            if cmd_out.estop_tripped:
                estop_reason = cmd_out.estop_reason
                break
            for _ in range(spec.decimation):
                tau = cmd_out.kp * (cmd_out.q_target - mjd.qpos[meta.joint_qpos_ids]) - cmd_out.kd * mjd.qvel[meta.joint_qvel_ids]
                mjd.ctrl[:] = np.clip(tau, -safety.effort_limit, safety.effort_limit)
                mujoco.mj_step(mjm, mjd)
            last_act = raw_act
            steps_alive += 1
            if mjd.qpos[meta.root_qpos_adr + 2] < 0.42 or pgrav[2] > -0.5:
                break

        fwd_m = float(mjd.qpos[meta.root_qpos_adr + 0]) - x0
        alive_pct = 100.0 * steps_alive / float(horizon_steps)
        success = (steps_alive == horizon_steps) and (not estop_reason) and (fwd_m >= 2.0)
        trial_rows.append({"trial": t_i, "success": bool(success), "alive_pct": round(alive_pct, 2), "forward_m": round(fwd_m, 3), "estop": estop_reason})

    sr = 100.0 * sum(1 for r in trial_rows if r["success"]) / max(1, len(trial_rows))
    return {
        "success_rate_pct": round(sr, 2),
        "mean_forward_m": round(float(np.mean([r["forward_m"] for r in trial_rows])), 3),
        "mean_alive_pct": round(float(np.mean([r["alive_pct"] for r in trial_rows])), 2),
        "trials": trial_rows,
    }


def _evaluate_bundle_full(bundle_dir: Path, xml_path: str) -> Dict[str, Any]:
    """Run complete 6-case Flat stress matrix + Rough 4/6/8/10cm + Movable Rubble + 1-5cm Fixed Obstacle sweep."""
    stress_cases = [
        ("stand_vx0_d1", dict(backend="numpy", cmd_vx=0.0, action_delay_steps=1, motor_strength_scale=1.0, sensor_noise_scale=1.0)),
        ("nominal_d0_ts", dict(backend="torchscript", cmd_vx=0.65, action_delay_steps=0, motor_strength_scale=1.0, sensor_noise_scale=0.0)),
        ("hw_d1_090x", dict(backend="numpy", cmd_vx=0.65, action_delay_steps=1, motor_strength_scale=0.90, sensor_noise_scale=1.0)),
        ("strong_d1_110x", dict(backend="numpy", cmd_vx=0.65, action_delay_steps=1, motor_strength_scale=1.10, sensor_noise_scale=1.0)),
        ("weak_d1_085x_15n", dict(backend="numpy", cmd_vx=0.65, action_delay_steps=1, motor_strength_scale=0.85, sensor_noise_scale=1.5)),
        ("delay2_40ms_095x", dict(backend="numpy", cmd_vx=0.65, action_delay_steps=2, motor_strength_scale=0.95, sensor_noise_scale=1.0)),
    ]
    flat_stress: Dict[str, Any] = {}
    for cname, kw in stress_cases:
        flat_stress[cname] = verify_g1_bundle_sim2sim(
            bundle_dir=bundle_dir,
            xml_path=xml_path,
            horizon_steps=250,
            terrain_kind="flat",
            strict_proprioceptive=True,
            seed=2027,
            **kw,
        )

    rough_sweep: Dict[str, Any] = {}
    for amp_cm in (4, 6, 8, 10):
        rough_sweep[f"{amp_cm}cm"] = _eval_rough_amplitude_cpu(
            bundle_dir=bundle_dir,
            xml_path=xml_path,
            rough_amplitude_m=amp_cm / 100.0,
            num_trials=5,
            cmd_vx=0.65,
            horizon_steps=250,
            action_delay_steps=1,
            backend="numpy",
        )
    rough_sr = float(rough_sweep["4cm"]["success_rate_pct"])

    rubble_res = _eval_movable_rubble_cpu(
        bundle_dir=bundle_dir,
        xml_path=xml_path,
        num_trials=5,
        cmd_vx=0.60,
        horizon_steps=300,
        action_delay_steps=1,
        backend="numpy",
    )

    obstacle_sweep: Dict[str, Any] = {}
    for h_cm in (1, 2, 3, 4, 5):
        obstacle_sweep[f"{h_cm}cm"] = _eval_fixed_discrete_obstacles_cpu(
            bundle_dir=bundle_dir,
            xml_path=xml_path,
            obstacle_height_m=h_cm / 100.0,
            num_trials=5,
            cmd_vx=0.60,
            horizon_steps=300,
            action_delay_steps=1,
            backend="numpy",
        )

    # Pre-registered composite score for median-seed selection across informative non-flat regimes
    composite_nonflat_sr = float(
        np.mean([
            rough_sweep["8cm"]["success_rate_pct"],
            rough_sweep["10cm"]["success_rate_pct"],
            rubble_res["success_rate_pct"],
            obstacle_sweep["2cm"]["success_rate_pct"],
            obstacle_sweep["3cm"]["success_rate_pct"],
        ])
    )
    flat_pass_count = sum(
        1 for cname, r in flat_stress.items()
        if (not r["estop_tripped"]) and r["alive_pct"] >= 99.9
        and (abs(r["forward_m"]) < 0.25 if cname == "stand_vx0_d1" else r["forward_m"] >= 1.8)
    )
    return {
        "flat_stress_pass": f"{flat_pass_count}/6",
        "flat_stress": flat_stress,
        "rough_4cm_sr_pct": round(rough_sr, 2),
        "rough_4cm_mean_fwd_m": rough_sweep["4cm"]["mean_forward_m"],
        "rough_sweep": rough_sweep,
        "rubble_12box": rubble_res,
        "obstacle_sweep": obstacle_sweep,
        "composite_nonflat_sr_pct": round(composite_nonflat_sr, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=str, default="./outputs/runs/g1_23dof_deploy_suite")
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    xml_path = resolve_asset_xml(BUILTIN_ASSET_CATALOG["unitree_g1_23dof"])

    arms = [
        ("flat_only", "configs/g1_23dof_flat.yaml"),
        ("lagrange_3topo", "configs/g1_23dof_3topo.yaml"),
    ]

    summary: Dict[str, Any] = {
        "xml_path": xml_path,
        "num_envs": args.num_envs,
        "iters": args.iters,
        "seeds": seeds,
        "arms": {},
    }

    for arm_name, cfg_path in arms:
        arm_results: List[Dict[str, Any]] = []
        for seed in seeds:
            run_name = f"{arm_name}_s{seed}"
            run_dir = out_root / run_name
            ckpt_path = run_dir / "checkpoints" / "latest.pt"
            bundle_dir = out_root / "bundles" / run_name

            t0 = time.perf_counter()
            if not (args.skip_existing and ckpt_path.exists()):
                cmd = [
                    sys.executable, "-m", "lagrange", "train",
                    "--config", cfg_path,
                    "--num-envs", str(args.num_envs),
                    "--iters", str(args.iters),
                    "--seed", str(seed),
                    "--save-interval", "100",
                    "--out-dir", str(out_root),
                    "--run-name", run_name,
                ]
                print(f"\n=== [TRAIN] {run_name} ({cfg_path}, N={args.num_envs}, iters={args.iters}) ===", flush=True)
                subprocess.run(cmd, check=True)
            train_wall_s = time.perf_counter() - t0

            # Read final metrics from metrics.jsonl
            last_metric: Dict[str, Any] = {}
            mj = run_dir / "metrics.jsonl"
            if mj.exists():
                lines = [ln for ln in mj.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if lines:
                    last_metric = json.loads(lines[-1])

            # Export drop-in bundle (TorchScript + NumPy + ONNX + unitree_rl_mjlab deploy.yaml)
            print(f"=== [EXPORT] {run_name} -> {bundle_dir} ===", flush=True)
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            sd = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict") or ckpt
            hdims = list(ckpt.get("rsl_cfg", {}).get("actor", {}).get("hidden_dims", [256, 256, 128]))
            spec = build_g1_deploy_spec(
                xml_path,
                obs_dim=int(ckpt.get("obs_dim", 80)),
                robot_variant="g1_23dof",
                obs_mode="proprio_mjlab",
                use_gait_phase=True,
                overlay=G1RealOverlayCfg.real_hardware_preset(),
            )
            manifest = export_g1_policy_bundle(
                actor_state_dict=sd,
                spec=spec,
                out_dir=bundle_dir,
                hidden_dims=hdims,
                training_metadata=ckpt.get("provenance", {}),
                checkpoint_path=ckpt_path,
                export_onnx=True,
            )

            # Run pure-CPU Cross-Backend validation + 1-5cm obstacle height sweep
            print(f"=== [CPU EVAL] {run_name} (6-case flat + rough 4cm + 1..5cm fixed obstacles) ===", flush=True)
            eval_res = _evaluate_bundle_full(bundle_dir, xml_path)
            row = {
                "arm": arm_name,
                "seed": seed,
                "run_dir": str(run_dir),
                "bundle_dir": str(bundle_dir),
                "train_wall_s": round(train_wall_s, 1),
                "last_metric": last_metric,
                "export_manifest": {
                    "obs_dim": manifest["obs_dim"],
                    "act_dim": manifest["act_dim"],
                    "onnx_exported": manifest["onnx_exported"],
                    "unitree_mjlab_deploy_yaml": manifest["unitree_mjlab_deploy_yaml"],
                    "parity": manifest["parity"],
                    "spec_sha256": manifest["spec_sha256"],
                },
                "cpu_eval": eval_res,
            }
            arm_results.append(row)
            print(
                f"[RESULT] {run_name}: wall={train_wall_s:.0f}s | flat_stress={eval_res['flat_stress_pass']} "
                f"| rough(4/6/8/10cm)={[eval_res['rough_sweep'][f'{a}cm']['success_rate_pct'] for a in (4,6,8,10)]} "
                f"| rubble12={eval_res['rubble_12box']['success_rate_pct']:.0f}% | obs(1..5cm)="
                f"{[eval_res['obstacle_sweep'][f'{h}cm']['success_rate_pct'] for h in (1,2,3,4,5)]}",
                flush=True,
            )

            # Save incremental progress after every seed
            summary["arms"][arm_name] = arm_results
            (out_root / "g1_23dof_deploy_suite_rtx5880.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )

    # Pre-registered median-seed selection & frozen real-world obstacle height recommendation
    selected_root = out_root / "SELECTED_FOR_REAL_G1"
    selected_root.mkdir(parents=True, exist_ok=True)
    selected_info: Dict[str, Any] = {}
    for arm_name in ("flat_only", "lagrange_3topo"):
        rows = sorted(summary["arms"][arm_name], key=lambda r: r["cpu_eval"]["composite_nonflat_sr_pct"])
        med = rows[len(rows) // 2]
        dst = selected_root / arm_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(Path(med["bundle_dir"]), dst)
        selected_info[arm_name] = {
            "median_seed": med["seed"],
            "composite_nonflat_sr_pct": med["cpu_eval"]["composite_nonflat_sr_pct"],
            "flat_stress_pass": med["cpu_eval"]["flat_stress_pass"],
            "selected_bundle_dir": str(dst),
        }

    # Pre-registered frozen obstacle height: max height where 3-Topo mean SR across 3 seeds >= 90%
    frozen_h_cm = 0
    sweep_summary: Dict[str, Dict[str, float]] = {}
    for h_cm in (1, 2, 3, 4, 5):
        k = f"{h_cm}cm"
        f_sr = float(np.mean([r["cpu_eval"]["obstacle_sweep"][k]["success_rate_pct"] for r in summary["arms"]["flat_only"]]))
        l_sr = float(np.mean([r["cpu_eval"]["obstacle_sweep"][k]["success_rate_pct"] for r in summary["arms"]["lagrange_3topo"]]))
        sweep_summary[k] = {"flat_only_sr_pct": round(f_sr, 1), "lagrange_3topo_sr_pct": round(l_sr, 1)}
        if l_sr >= 90.0:
            frozen_h_cm = h_cm

    summary["selected_for_real_g1"] = selected_info
    summary["height_sweep_mean_sr"] = sweep_summary
    summary["recommended_frozen_obstacle_height_cm"] = frozen_h_cm
    out_json = out_root / "g1_23dof_deploy_suite_rtx5880.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== G1-23DoF DEPLOY SUITE COMPLETE ===", flush=True)
    print(json.dumps({
        "selected": selected_info,
        "height_sweep_mean_sr": sweep_summary,
        "recommended_frozen_obstacle_height_cm": frozen_h_cm,
        "summary_json": str(out_json),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
