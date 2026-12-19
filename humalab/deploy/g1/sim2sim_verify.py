"""Standalone Pure-CPU MuJoCo 4.1.0 Sim2Sim Deployment Verifier for Exported G1 Policy Bundles.

Loads an exported bundle (`policy.pt` or `policy_numpy.npz` + `deploy_spec.json` + `manifest.json`)
with ZERO dependency on `rsl_rl` or GPU Warp, injects realistic hardware perturbations (action latency,
IMU/joint sensor noise, motor strength mismatch), runs `G1SafetyController` in the loop, and reports
anti-standing locomotion gate metrics (`forward_m`, `cmd_achievement_ratio`, `normalized_tracking_gain`,
`alive_pct`, `estop_triggered`).
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import mujoco
import numpy as np

from humalab.deploy.g1.exporter import load_exported_g1_policy
from humalab.deploy.g1.hw_safety import G1SafetyCfg, G1SafetyController
from humalab.deploy.g1.obs_contract import build_g1_obs_numpy, layout_has_privileged_terms
from humalab.deploy.g1.spec import G1DeploySpec
from humalab.eval.metrics import locomotion_gate_metrics


def verify_g1_bundle_sim2sim(
    bundle_dir: str | Path,
    xml_path: str,
    *,
    backend: str = "torchscript",
    cmd_vx: float = 0.65,
    horizon_steps: int = 250,
    action_delay_steps: int = 1,
    motor_strength_scale: float = 1.0,
    sensor_noise_scale: float = 1.0,
    terrain_kind: str = "flat",
    strict_proprioceptive: bool = False,
    legacy_root_z_override: Optional[float] = None,
    seed: int = 2027,
) -> Dict[str, Any]:
    """Run closed-loop pure-CPU MuJoCo cross-backend verification of an exported G1 policy bundle.

    Uses the EXACT same `build_g1_obs_numpy()` constructor as `G1HardwareBridge` so CPU validation
    and physical deployment execute bit-identical observation preprocessing.
    """
    from humalab.assets.robots import (
        build_robot_spec,
        casbot02_23dof_cfg,
        casbot02_27dof_cfg,
        extract_robot_metadata,
        unitree_g1_23dof_cfg,
        unitree_g1_29dof_cfg,
    )
    from humalab.terrain import HeightfieldTerrainCfg, build_multi_terrain_heightfield, inject_heightfield_into_spec

    policy_fn, spec, manifest = load_exported_g1_policy(bundle_dir, backend=backend)

    rname = str(spec.robot_name).lower()
    if "casbot02_27dof" in rname:
        rcfg = casbot02_27dof_cfg(xml_path=xml_path)
    elif "casbot02_23dof" in rname or "casbot" in rname:
        rcfg = casbot02_23dof_cfg(xml_path=xml_path)
    elif spec.num_actions == 23 or "23dof" in rname:
        rcfg = unitree_g1_23dof_cfg(xml_path=xml_path, legs_only=False, use_fixstand_default_pose=True)
    else:
        rcfg = unitree_g1_29dof_cfg(xml_path=xml_path, legs_only=False)
    mjspec = build_robot_spec(rcfg)
    tcfg = HeightfieldTerrainCfg(kind=str(terrain_kind), seed=seed)
    z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
    inject_heightfield_into_spec(mjspec, tcfg, z_map, hx, hy)
    mjm = mjspec.compile()
    meta = extract_robot_metadata(mjm, rcfg)
    mjd = mujoco.MjData(mjm)

    assert list(meta.joint_names) == list(spec.joint_names), "Joint order mismatch between XML and deploy_spec.json!"

    mujoco.mj_resetData(mjm, mjd)
    mjd.qpos[:] = meta.default_qpos
    mjd.qpos[meta.joint_qpos_ids] = np.asarray(spec.default_joint_pos, dtype=np.float64)
    mjd.qvel[:] = 0.0
    mujoco.mj_forward(mjm, mjd)

    safety = G1SafetyController(spec, G1SafetyCfg(torque_safety_fraction=float(spec.overlay.get("torque_safety_fraction", 0.85))))
    safety.reset(initial_q=np.asarray(spec.default_joint_pos, dtype=np.float32), skip_ramp=True)

    rng = np.random.default_rng(seed)
    nu = spec.num_actions
    cmd = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
    last_act = np.zeros(nu, dtype=np.float32)
    delay_q: deque[np.ndarray] = deque([np.zeros(nu, dtype=np.float32)] * max(1, action_delay_steps + 1), maxlen=max(1, action_delay_steps + 1))

    gait_period_s = 0.6
    for t in spec.obs_layout:
        if t.get("name") == "gait_phase":
            gait_period_s = float(t.get("period", 0.6))
            break
    global_phase = 0.0

    x0 = float(mjd.qpos[meta.root_qpos_adr + 0])
    v_sq: List[float] = []
    steps_alive = 0
    max_torque_ratio = 0.0
    estop_reason = ""

    ang_noise = float(spec.overlay.get("obs_ang_vel_noise_std", 0.0)) * sensor_noise_scale
    grav_noise = float(spec.overlay.get("obs_gravity_noise_std", 0.0)) * sensor_noise_scale
    q_noise = float(spec.overlay.get("obs_dof_pos_noise_std", 0.0)) * sensor_noise_scale
    dq_noise = float(spec.overlay.get("obs_dof_vel_noise_std", 0.0)) * sensor_noise_scale
    effort_nom = np.asarray(spec.effort_limit, dtype=np.float32)

    for _ in range(horizon_steps):
        q_wxyz = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
        rmat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rmat, q_wxyz)
        R = rmat.reshape(3, 3)

        ang_b = mjd.qvel[meta.root_qvel_adr + 3 : meta.root_qvel_adr + 6].astype(np.float32)
        pgrav = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        q_j = mjd.qpos[meta.joint_qpos_ids].astype(np.float32)
        dq_j = mjd.qvel[meta.joint_qvel_ids].astype(np.float32)

        # Inject realistic sensor noise into policy observation
        ang_obs = ang_b + (rng.normal(0.0, ang_noise, size=3).astype(np.float32) if ang_noise > 0 else 0.0)
        pg_obs = pgrav + (rng.normal(0.0, grav_noise, size=3).astype(np.float32) if grav_noise > 0 else 0.0)
        q_obs = q_j + (rng.normal(0.0, q_noise, size=nu).astype(np.float32) if q_noise > 0 else 0.0)
        dq_obs = dq_j + (rng.normal(0.0, dq_noise, size=nu).astype(np.float32) if dq_noise > 0 else 0.0)

        # Advance gait_phase identically to unitree_rl_mjlab C++ observations.h
        global_phase = math.fmod(global_phase + float(spec.control_dt_s) / max(gait_period_s, 1e-4), 1.0)
        rz = (
            float(legacy_root_z_override)
            if legacy_root_z_override is not None
            else float(mjd.qpos[meta.root_qpos_adr + 2])
        )
        obs = build_g1_obs_numpy(
            spec,
            ang_vel_b=ang_obs,
            proj_grav=pg_obs,
            cmd_xyz=cmd,
            q_pol=q_obs,
            dq_pol=dq_obs,
            last_act=last_act,
            phase_01=global_phase,
            root_z_m=rz,
            allow_legacy_privileged_fallback=(not strict_proprioceptive),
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
            tau = np.clip(tau * float(motor_strength_scale), -safety.effort_limit, safety.effort_limit)
            max_torque_ratio = max(max_torque_ratio, float(np.max(np.abs(tau) / np.maximum(effort_nom, 1e-3))))
            mjd.ctrl[:] = tau
            mujoco.mj_step(mjm, mjd)

        last_act = raw_act
        q_wxyz2 = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
        mujoco.mju_quat2Mat(rmat, q_wxyz2)
        R2 = rmat.reshape(3, 3)
        lin_b2 = (R2.T @ mjd.qvel[meta.root_qvel_adr : meta.root_qvel_adr + 3]).astype(np.float32)
        pgrav2 = (R2.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        v_sq.append(float(np.sum((lin_b2[:2] - cmd[:2]) ** 2)))
        steps_alive += 1
        if mjd.qpos[meta.root_qpos_adr + 2] < 0.42 or pgrav2[2] > -0.5:
            break

    fwd_m = float(mjd.qpos[meta.root_qpos_adr + 0]) - x0
    rmse = math.sqrt(sum(v_sq) / max(1, len(v_sq)))
    gate = locomotion_gate_metrics(
        forward_m=fwd_m,
        episode_s=steps_alive * spec.control_dt_s,
        cmd_vx=cmd_vx,
        vel_rmse=rmse,
        alive_pct=100.0 * steps_alive / float(horizon_steps),
    )
    return {
        "backend": backend,
        "robot_name": spec.robot_name,
        "obs_mode": spec.obs_mode,
        "obs_dim": spec.obs_dim,
        "pure_proprioceptive": not layout_has_privileged_terms(spec.obs_layout),
        "terrain_kind": terrain_kind,
        "action_delay_steps": action_delay_steps,
        "motor_strength_scale": motor_strength_scale,
        "estop_tripped": bool(estop_reason),
        "estop_reason": estop_reason,
        "max_torque_ratio_of_nominal": round(max_torque_ratio, 4),
        "manifest_spec_sha256": manifest.get("spec_sha256", ""),
        **gate,
    }
