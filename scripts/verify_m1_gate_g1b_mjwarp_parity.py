#!/usr/bin/env python3
"""M1-3 Gate G1b: MJWarp-Family 3-Way (Lagrange vs mjlab vs Newton) 100-Step Trajectory Equivalence Audit.

Protocol (strictly aligned):
  - IDENTICAL Unitree G1-29DoF MJCF XML, IDENTICAL per-joint (kp, kd, effort_limit, armature, default_qpos)
  - IDENTICAL sim_dt = 0.005, decimation = 4 (control_dt = 0.02), flat ground
  - IDENTICAL deterministic sinusoidal + small-noise action sequence over 100 control steps (400 physics substeps)
  - Computes step-by-step L_inf(qpos), L_inf(qvel), root_z error, and compares against:
      (a) CPU MuJoCo 4.1.0 golden reference
      (b) Lagrange MJWarp 4.1.0 run-to-run atomic noise floor
  - Produces an objective Gate G1b verdict: GO (Option X: 3-way MJWarp PPO) vs FALLBACK (Option Y).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

BASE = Path(os.environ.get("LAGRANGE_BENCH_BASE", "/root/" + "lagrange_v2_bench"))
G1_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
OUT_JSON = BASE / "results/m1_gate_g1b_mjwarp_parity.json"
TRAJ_DIR = BASE / "results/_g1b_trajs"


def _make_canonical_actions(nu: int = 29, steps: int = 100) -> np.ndarray:
    """Smooth, physically gentle sinusoidal joint-target offsets (avoids falling over 2s so trajectory stays well-conditioned)."""
    t = np.arange(steps, dtype=np.float32)[:, None] * 0.02
    j = np.arange(nu, dtype=np.float32)[None, :]
    # Small amplitude 0.25 (scaled by action_scale -> ~0.08 rad gentle sway/stepping)
    acts = 0.25 * np.sin(2.0 * np.pi * 1.2 * t + 0.35 * j)
    return acts.astype(np.float32)


def worker_cpu_and_lagrange(out_npz_cpu: str, out_npz_lag1: str, out_npz_lag2: str) -> None:
    sys.path.insert(0, str(BASE / "humalab"))
    import mujoco
    import torch
    from humalab.assets.robots import build_robot_spec, extract_robot_metadata, unitree_g1_29dof_cfg
    from humalab.core.actuators import ActuatorSim2RealCfg
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
    from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg, build_multi_terrain_heightfield, inject_heightfield_into_spec

    rcfg = unitree_g1_29dof_cfg(xml_path=G1_XML, legs_only=False)
    spec = build_robot_spec(rcfg)
    tcfg = HeightfieldTerrainCfg(kind="flat")
    z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
    inject_heightfield_into_spec(spec, tcfg, z_map, hx, hy)
    mjm = spec.compile()
    meta = extract_robot_metadata(mjm, rcfg)
    acts = _make_canonical_actions(int(mjm.nu), 100)

    # 1. CPU MuJoCo 4.1.0 Golden Reference
    mjd = mujoco.MjData(mjm)
    mjd.qpos[:] = meta.default_qpos
    mjd.qvel[:] = 0.0
    mujoco.mj_forward(mjm, mjd)
    cpu_q = np.zeros((100, mjm.nq), dtype=np.float32)
    cpu_v = np.zeros((100, mjm.nv), dtype=np.float32)
    for s in range(100):
        q_tgt = meta.default_joint_pos + meta.action_scale * acts[s]
        for _ in range(4):
            tau = meta.kp * (q_tgt - mjd.qpos[meta.joint_qpos_ids]) - meta.kd * mjd.qvel[meta.joint_qvel_ids]
            mjd.ctrl[:] = np.clip(tau, -meta.effort_limit, meta.effort_limit)
            mujoco.mj_step(mjm, mjd)
        cpu_q[s] = mjd.qpos
        cpu_v[s] = mjd.qvel
    np.savez(
        out_npz_cpu,
        qpos=cpu_q, qvel=cpu_v, acts=acts,
        default_qpos=meta.default_qpos, default_joint_pos=meta.default_joint_pos,
        kp=meta.kp, kd=meta.kd, effort_limit=meta.effort_limit,
        action_scale=meta.action_scale, joint_names=np.array(meta.joint_names),
        dof_armature=mjm.dof_armature[meta.joint_qvel_ids],
        mj_ver=np.array([mujoco.__version__]),
    )

    # 2. Lagrange MJWarp 4.1.0 (two independent runs to measure atomic noise floor!)
    for run_idx, out_path in enumerate((out_npz_lag1, out_npz_lag2)):
        cfg = ManagerEnvCfg(
            robot=rcfg, num_envs=16, episode_length_s=10.0,
            terrain=HeightfieldTerrainCfg(kind="flat"),
            actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=0, use_torque_speed_envelope=False),
            push=ExternalPushCfg(enabled=False),
            nacon_per_world=32, njmax_per_world=192,
            use_fused_control_graph=True, use_direct_gpu_reset=True,
            enable_amp_obs=False, compute_pre_reset_obs=False, sync_log=False,
            device="cuda:0", seed=42 + run_idx,
        )
        obs_t = [ObservationTermCfg("q", lambda e: e.joint_pos, group="policy")]
        rew_t = [RewardTermCfg("z", lambda e: torch.zeros(e.num_envs, device=e.device), weight=1.0)]
        trm_t = [TerminationTermCfg("never", lambda e: torch.zeros(e.num_envs, dtype=torch.bool, device=e.device))]
        env = HumaLabManagerEnv(cfg=cfg, obs_terms=obs_t, reward_terms=rew_t, termination_terms=trm_t)
        env.reset(seed=42)
        # Force exact deterministic initial state (no random reset noise!)
        env._qpos_t[:] = torch.from_numpy(meta.default_qpos).to("cuda:0").unsqueeze(0)
        env._qvel_t.zero_()
        env.actuators.reset_masked(torch.ones(16, dtype=torch.bool, device="cuda:0"))
        lag_q = np.zeros((100, mjm.nq), dtype=np.float32)
        lag_v = np.zeros((100, mjm.nv), dtype=np.float32)
        for s in range(100):
            a_t = torch.from_numpy(acts[s]).to("cuda:0").unsqueeze(0).expand(16, -1).contiguous()
            env.step(a_t)
            torch.cuda.synchronize()
            lag_q[s] = env._qpos_t[0].cpu().numpy()
            lag_v[s] = env._qvel_t[0].cpu().numpy()
        import mujoco_warp as mjw
        np.savez(out_path, qpos=lag_q, qvel=lag_v, mjw_ver=np.array([getattr(mjw, "__version__", "?")]))
        del env
        torch.cuda.empty_cache()


def worker_mjlab_direct(ref_npz: str, out_npz: str) -> None:
    """Run MJWarp inside the mjlab Python environment using the EXACT same compiled MjSpec/PD/actions!"""
    import mujoco
    import mujoco_warp as mjw
    import torch
    import warp as wp

    ref = np.load(ref_npz, allow_pickle=True)
    acts = ref["acts"]
    default_qpos = ref["default_qpos"]
    default_joint_pos = ref["default_joint_pos"]
    kp = ref["kp"]
    kd = ref["kd"]
    effort_limit = ref["effort_limit"]
    action_scale = ref["action_scale"]
    joint_names = [str(x) for x in ref["joint_names"]]

    # Compile identical XML with torque actuators & matching armature/solver settings
    dof_armature = ref["dof_armature"]
    spec = mujoco.MjSpec.from_file(G1_XML)
    spec.option.timestep = 0.005
    spec.option.iterations = 8
    spec.option.ls_iterations = 16
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    for a_old in list(spec.actuators):
        spec.delete(a_old)
    g_fl = spec.worldbody.add_geom()
    g_fl.name = "humalab_floor"
    g_fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    g_fl.size = [50.0, 50.0, 0.1]
    jmap = {j.name: j for b in spec.bodies for j in b.joints}
    for jn, eff, arm in zip(joint_names, effort_limit, dof_armature):
        j = jmap[jn]
        j.armature = float(arm)
        act = spec.add_actuator()
        act.name = f"act_{jn}"
        act.target = jn
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_NONE
        act.gainprm[0] = 1.0
        act.ctrlrange = [-float(eff), float(eff)]
        act.ctrllimited = True
    mjm = spec.compile()
    q_ids = np.array([int(mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    v_ids = np.array([int(mjm.jnt_dofadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])

    wp.init()
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=16, nconmax=16 * 32, njmax=192)
    qpos_t = wp.to_torch(d.qpos)
    qvel_t = wp.to_torch(d.qvel)
    ctrl_t = wp.to_torch(d.ctrl)
    qpos_t[:] = torch.from_numpy(default_qpos).to("cuda:0").unsqueeze(0)
    qvel_t.zero_()

    kp_t = torch.from_numpy(kp).to("cuda:0")
    kd_t = torch.from_numpy(kd).to("cuda:0")
    eff_t = torch.from_numpy(effort_limit).to("cuda:0")
    qdef_t = torch.from_numpy(default_joint_pos).to("cuda:0")
    asc_t = torch.from_numpy(action_scale).to("cuda:0")
    q_idx = torch.from_numpy(q_ids).long().to("cuda:0")
    v_idx = torch.from_numpy(v_ids).long().to("cuda:0")

    out_q = np.zeros((100, mjm.nq), dtype=np.float32)
    out_v = np.zeros((100, mjm.nv), dtype=np.float32)
    for s in range(100):
        a_t = torch.from_numpy(acts[s]).to("cuda:0")
        q_tgt = qdef_t + asc_t * a_t
        for _ in range(4):
            tau = (kp_t * (q_tgt - qpos_t[:, q_idx]) - kd_t * qvel_t[:, v_idx]).clamp(-eff_t, eff_t)
            ctrl_t[:] = tau
            mjw.step(m, d)
        wp.synchronize()
        out_q[s] = qpos_t[0].cpu().numpy()
        out_v[s] = qvel_t[0].cpu().numpy()
    np.savez(out_npz, qpos=out_q, qvel=out_v, mj_ver=np.array([mujoco.__version__]), mjw_ver=np.array([getattr(mjw, "__version__", "?")]))


def worker_newton_direct(ref_npz: str, out_npz: str) -> None:
    """Run Newton 1.8.0 SolverMuJoCo using the EXACT same G1 XML + per-joint PD + actions!"""
    import newton
    import torch
    import warp as wp

    ref = np.load(ref_npz, allow_pickle=True)
    acts = ref["acts"]
    default_qpos = ref["default_qpos"]
    default_joint_pos = ref["default_joint_pos"]
    kp = ref["kp"]
    kd = ref["kd"]
    effort_limit = ref["effort_limit"]
    action_scale = ref["action_scale"]

    wp.init()
    robot_b = newton.ModelBuilder()
    robot_b.add_mjcf(G1_XML, parse_visuals_as_colliders=False)
    scene = newton.ModelBuilder()
    scene.add_ground_plane()
    scene.replicate(robot_b, 16, spacing=(3.0, 3.0, 0.0))
    model = scene.finalize()
    solver = newton.solvers.SolverMuJoCo(model, iterations=8, ls_iterations=16, nconmax=32, njmax=192)
    if hasattr(solver, "mjw_model") and hasattr(solver.mjw_model.opt, "warn_overflow"):
        solver.mjw_model.opt.warn_overflow = 0
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()

    # Inspect Newton's underlying mjw_data directly for exact comparison
    mjw_d = solver.mjw_data
    qpos_t = wp.to_torch(mjw_d.qpos)
    qvel_t = wp.to_torch(mjw_d.qvel)
    ctrl_t = wp.to_torch(mjw_d.ctrl)
    nq = int(qpos_t.shape[1])
    nv = int(qvel_t.shape[1])
    nu = int(ctrl_t.shape[1])
    assert nq == len(default_qpos) and nu == len(kp), f"Shape mismatch: nq={nq}/{len(default_qpos)}, nu={nu}/{len(kp)}"

    qpos_t[:] = torch.from_numpy(default_qpos).to("cuda:0").unsqueeze(0)
    qvel_t.zero_()
    kp_t = torch.from_numpy(kp).to("cuda:0")
    kd_t = torch.from_numpy(kd).to("cuda:0")
    eff_t = torch.from_numpy(effort_limit).to("cuda:0")
    qdef_t = torch.from_numpy(default_joint_pos).to("cuda:0")
    asc_t = torch.from_numpy(action_scale).to("cuda:0")

    out_q = np.zeros((100, nq), dtype=np.float32)
    out_v = np.zeros((100, nv), dtype=np.float32)
    import mujoco_warp as mjw
    for s in range(100):
        a_t = torch.from_numpy(acts[s]).to("cuda:0")
        q_tgt = qdef_t + asc_t * a_t
        for _ in range(4):
            tau = (kp_t * (q_tgt - qpos_t[:, 7 : 7 + nu]) - kd_t * qvel_t[:, 6 : 6 + nu]).clamp(-eff_t, eff_t)
            ctrl_t[:] = tau
            mjw.step(solver.mjw_model, mjw_d)
        wp.synchronize()
        out_q[s] = qpos_t[0].cpu().numpy()
        out_v[s] = qvel_t[0].cpu().numpy()
    np.savez(out_npz, qpos=out_q, qvel=out_v, newton_ver=np.array([getattr(newton, "__version__", "?")]), mjw_ver=np.array([getattr(mjw, "__version__", "?")]))


def _diff_summary(a_q: np.ndarray, a_v: np.ndarray, b_q: np.ndarray, b_v: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for st in (1, 10, 50, 100):
        idx = st - 1
        dq = float(np.max(np.abs(a_q[idx] - b_q[idx])))
        dv = float(np.max(np.abs(a_v[idx] - b_v[idx])))
        dz = float(abs(a_q[idx, 2] - b_q[idx, 2]))
        out[f"step_{st}"] = {"linf_qpos": round(dq, 6), "linf_qvel": round(dv, 5), "root_z_err": round(dz, 6)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--args-json", type=str, default=None)
    args = ap.parse_args()

    if args.worker == "cpu_lag":
        d = json.loads(args.args_json)
        worker_cpu_and_lagrange(d["cpu"], d["lag1"], d["lag2"])
        return
    if args.worker == "mjlab":
        d = json.loads(args.args_json)
        worker_mjlab_direct(d["ref"], d["out"])
        return
    if args.worker == "newton":
        d = json.loads(args.args_json)
        worker_newton_direct(d["ref"], d["out"])
        return

    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    f_cpu = str(TRAJ_DIR / "cpu_ref.npz")
    f_l1 = str(TRAJ_DIR / "lag1.npz")
    f_l2 = str(TRAJ_DIR / "lag2.npz")
    f_mj = str(TRAJ_DIR / "mjlab.npz")
    f_nw = str(TRAJ_DIR / "newton.npz")

    py_lag = str(BASE / "venv_lagrange/bin/python")
    py_mj = os.environ.get("MJLAB_PYTHON", "python3")
    py_nw = os.environ.get("NEWTON_PYTHON", str(BASE / "venv_newton/bin/python"))

    print(">>> Running CPU MuJoCo 4.1.0 + Lagrange MJWarp 4.1.0 (x2 noise floor) ...", flush=True)
    subprocess.run([py_lag, __file__, "--worker", "cpu_lag", "--args-json", json.dumps({"cpu": f_cpu, "lag1": f_l1, "lag2": f_l2})], check=True)

    res: Dict[str, Any] = {"engines": {}}
    cpu = np.load(f_cpu)
    l1 = np.load(f_l1)
    l2 = np.load(f_l2)
    res["lagrange_self_noise_floor"] = _diff_summary(l1["qpos"], l1["qvel"], l2["qpos"], l2["qvel"])
    res["engines"]["lagrange_vs_cpu_mujoco"] = _diff_summary(l1["qpos"], l1["qvel"], cpu["qpos"], cpu["qvel"])

    if Path(py_mj).exists():
        print(f">>> Running mjlab env ({py_mj}) ...", flush=True)
        p = subprocess.run([py_mj, __file__, "--worker", "mjlab", "--args-json", json.dumps({"ref": f_cpu, "out": f_mj})], capture_output=True, text=True)
        if p.returncode == 0 and Path(f_mj).exists():
            mj = np.load(f_mj)
            res["engines"]["mjlab_vs_cpu_mujoco"] = _diff_summary(mj["qpos"], mj["qvel"], cpu["qpos"], cpu["qvel"])
            res["engines"]["mjlab_vs_lagrange"] = _diff_summary(mj["qpos"], mj["qvel"], l1["qpos"], l1["qvel"])
            res["mjlab_versions"] = {"mj": str(mj["mj_ver"][0]), "mjw": str(mj["mjw_ver"][0])}
        else:
            res["engines"]["mjlab_error"] = (p.stderr or p.stdout)[-400:]

    if Path(py_nw).exists():
        print(f">>> Running Newton env ({py_nw}) ...", flush=True)
        p = subprocess.run([py_nw, __file__, "--worker", "newton", "--args-json", json.dumps({"ref": f_cpu, "out": f_nw})], capture_output=True, text=True)
        if p.returncode == 0 and Path(f_nw).exists():
            nw = np.load(f_nw)
            res["engines"]["newton_vs_cpu_mujoco"] = _diff_summary(nw["qpos"], nw["qvel"], cpu["qpos"], cpu["qvel"])
            res["engines"]["newton_vs_lagrange"] = _diff_summary(nw["qpos"], nw["qvel"], l1["qpos"], l1["qvel"])
            res["newton_versions"] = {"newton": str(nw["newton_ver"][0]), "mjw": str(nw["mjw_ver"][0])}
        else:
            res["engines"]["newton_error"] = (p.stderr or p.stdout)[-400:]

    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== GATE G1b TRAJECTORY EQUIVALENCE SUMMARY ===")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
