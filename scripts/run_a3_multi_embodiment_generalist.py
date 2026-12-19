#!/usr/bin/env python3
"""Route A3 (Lagrange v1.5): Multi-Embodiment Generalist Upgrade with Per-Bucket Obs Normalization.

Upgrades M1-2's cross-morphology generalist (Go1 12-DoF Rough + G1 21-DoF Flat + G1 29-DoF Cart) using:
  1. `PerBucketNormalizedEnv` (independent per-morphology running obs mean/var, leaving one-hot & padded zeros untouched)
     with unmodified `rsl-rl-lib 6.1.0` (`obs_normalization=False`).
  2. 3 paired seeds (42, 43, 44) at N=8,192 for 400 iters (78.64M steps/seed) so all 3 morphologies converge cleanly.
  3. Independent 4-task CPU MuJoCo 4.1.0 Referee using exact saved per-bucket normalizer stats,
     reporting anti-standing `locomotion_gate_metrics` + `ddof=1` & IQM/95% CI vs Specialist Reference Lines.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _resolve_asset(rel: str, fallback: str) -> str:
    for p in (REPO_ROOT / rel, Path(fallback)):
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"Missing asset: {rel} / {fallback}")


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_embodiment_env(robot_kind: str, num_envs: int, torch_stream: Any, seed: int):
    import torch
    from humalab.assets.robots import unitree_g1_21dof_cfg, unitree_g1_29dof_cfg, unitree_go1_cfg
    from humalab.core.actuators import ActuatorSim2RealCfg
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg, UniformVelocityCommand
    from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg

    go1_xml = _resolve_asset("assets/unitree_go1/xmls/go1.xml", "./outputs/assets/unitree_go1/xmls/go1.xml")
    g1_21_xml = _resolve_asset("ufo_root/g1_assets/assets/unitree_g1_23dof/g1_21dof.xml", "./outputs/ufo_root/g1_assets/assets/unitree_g1_23dof/g1_21dof.xml")
    g1_29_xml = _resolve_asset("assets/unitree_g1/g1_mocap_29dof.xml", "./outputs/assets/unitree_g1/g1_mocap_29dof.xml")

    if robot_kind == "go1":
        robot = unitree_go1_cfg(xml_path=go1_xml)
        terrain = HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.03, seed=seed)
        with_cart = False
        nacon_pw, njmax_pw, min_z = 32, 160, 0.16
    elif robot_kind == "g1_21":
        robot = unitree_g1_21dof_cfg(xml_path=g1_21_xml)
        terrain = HeightfieldTerrainCfg(kind="flat", seed=seed)
        with_cart = False
        nacon_pw, njmax_pw, min_z = 32, 192, 0.42
    elif robot_kind == "g1_29_cart":
        robot = unitree_g1_29dof_cfg(xml_path=g1_29_xml, legs_only=False)
        terrain = HeightfieldTerrainCfg(kind="flat", seed=seed)
        with_cart = True
        nacon_pw, njmax_pw, min_z = 40, 224, 0.42
    else:
        raise ValueError(robot_kind)

    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=12.0,
        terrain=terrain,
        actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=0, use_torque_speed_envelope=False),
        push=ExternalPushCfg(enabled=False),
        num_tier1_box_slots=0,
        with_tier2_cart=with_cart,
        tier2_cart_active_mask=[True] * num_envs if with_cart else None,
        nacon_per_world=nacon_pw,
        njmax_per_world=njmax_pw,
        naconmax_override=aligned64(num_envs * nacon_pw),
        shared_pool_drop_policy="bucket",
        inactive_asset_policy="midair",
        use_fused_control_graph=True,
        use_direct_gpu_reset=True,
        enable_amp_obs=False,
        compute_pre_reset_obs=False,
        sync_log=False,
        device="cuda:0",
        seed=seed,
    )

    def _obs(group: str):
        t = [
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, group=group),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, group=group),
            ObservationTermCfg("cmd", lambda e: e.commands, group=group),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, group=group),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
        ]
        if group == "critic":
            t.insert(0, ObservationTermCfg("lin_vel", lambda e: e.root_lin_vel_b, scale=0.5, group="critic"))
        return t

    rew = [
        RewardTermCfg("track_lin", lambda e: torch.exp(-torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1) / 0.25), weight=2.5),
        RewardTermCfg("track_ang", lambda e: torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.20), weight=1.25),
        RewardTermCfg("upright", lambda e: -(e.projected_gravity[:, :2].square().sum(dim=-1)), weight=1.5),
        RewardTermCfg("lin_z", lambda e: -(e.root_lin_vel_b[:, 2].square()), weight=0.75),
        RewardTermCfg("act_rate", lambda e: -(e.last_actions - e.prev_actions).square().mean(dim=-1), weight=0.05),
        RewardTermCfg("dof_dev", lambda e: -(e.joint_pos - e.default_joint_pos).square().mean(dim=-1), weight=0.15),
    ]
    terms = [
        TerminationTermCfg("fall", lambda e, mz=min_z: (e.root_pos[:, 2] < mz) | (e.projected_gravity[:, 2] > -0.45)),
    ]
    cmd = UniformVelocityCommand(num_envs, torch.device("cuda:0"), vx_range=(0.4, 0.9), vy_range=(-0.15, 0.15), yaw_range=(-0.4, 0.4), standing_prob=0.0)
    return HumaLabManagerEnv(cfg=cfg, obs_terms=_obs("policy") + _obs("critic"), reward_terms=rew, termination_terms=terms, command_manager=cmd, torch_stream=torch_stream)


def eval_cpu_referee_task(
    policy_fn,
    policy_norm,
    *,
    robot_kind: str,
    terrain_kind: str,
    with_cart: bool,
    bucket_idx: int,
    max_obs: int,
    num_buckets: int = 3,
    cmd_vx: float = 0.65,
    episodes: int = 8,
) -> Dict[str, Any]:
    import mujoco
    import numpy as np
    import torch
    from humalab.assets.robots import build_robot_spec, extract_robot_metadata, unitree_g1_21dof_cfg, unitree_g1_29dof_cfg, unitree_go1_cfg
    from humalab.core.sim_env import _inject_tier1_and_tier2_props
    from humalab.eval.metrics import locomotion_gate_metrics
    from humalab.terrain import HeightfieldTerrainCfg, build_multi_terrain_heightfield, inject_heightfield_into_spec
    from tensordict import TensorDict

    go1_xml = _resolve_asset("assets/unitree_go1/xmls/go1.xml", "./outputs/assets/unitree_go1/xmls/go1.xml")
    g1_21_xml = _resolve_asset("ufo_root/g1_assets/assets/unitree_g1_23dof/g1_21dof.xml", "./outputs/ufo_root/g1_assets/assets/unitree_g1_23dof/g1_21dof.xml")
    g1_29_xml = _resolve_asset("assets/unitree_g1/g1_mocap_29dof.xml", "./outputs/assets/unitree_g1/g1_mocap_29dof.xml")

    if robot_kind == "go1":
        rcfg, min_z = unitree_go1_cfg(xml_path=go1_xml), 0.14
    elif robot_kind == "g1_21":
        rcfg, min_z = unitree_g1_21dof_cfg(xml_path=g1_21_xml), 0.42
    else:
        rcfg, min_z = unitree_g1_29dof_cfg(xml_path=g1_29_xml), 0.42

    spec = build_robot_spec(rcfg)
    tcfg = HeightfieldTerrainCfg(kind=terrain_kind, rough_amplitude=0.03, seed=999)
    z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
    inject_heightfield_into_spec(spec, tcfg, z_map, hx, hy)
    _, _, cart_jname = _inject_tier1_and_tier2_props(spec, 0, with_cart)
    mjm = spec.compile()
    meta = extract_robot_metadata(mjm, rcfg)
    mjd = mujoco.MjData(mjm)
    nu = int(mjm.nu)
    cart_qadr = int(mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, cart_jname)]) if cart_jname else None

    ep_fwd, ep_body_fwd, ep_rmse, ep_alive, ep_steps, ep_cart = [], [], [], [], [], []
    for ep in range(episodes):
        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[:] = meta.default_qpos
        if terrain_kind == "rough":
            mjd.qpos[meta.root_qpos_adr + 0] = -1.0 + 0.35 * (ep % 4)
            mjd.qpos[meta.root_qpos_adr + 1] = -0.5 + 0.35 * (ep // 4)
            mjd.qpos[meta.root_qpos_adr + 2] += 0.04
        if cart_qadr is not None:
            mjd.qpos[cart_qadr] = 0.0
        mjd.qvel[:] = 0.0
        mujoco.mj_forward(mjm, mjd)
        x0 = float(mjd.qpos[meta.root_qpos_adr + 0])
        c0 = float(mjd.qpos[cart_qadr]) if cart_qadr is not None else 0.0
        cmd = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
        last_act = np.zeros(nu, dtype=np.float32)
        v_sq = []
        body_vx_sum = 0.0
        alive = 0
        for _ in range(250):
            q_wxyz = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
            rmat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rmat, q_wxyz)
            R = rmat.reshape(3, 3)
            ang_b = mjd.qvel[meta.root_qvel_adr + 3 : meta.root_qvel_adr + 6].astype(np.float32)
            pgrav = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            q_j = mjd.qpos[meta.joint_qpos_ids].astype(np.float32)
            dq_j = mjd.qvel[meta.joint_qvel_ids].astype(np.float32)
            raw_obs = np.concatenate([ang_b * 0.25, pgrav, cmd, q_j - meta.default_joint_pos, dq_j * 0.05, last_act])

            obs_in = np.zeros(max_obs + num_buckets, dtype=np.float32)
            obs_in[: len(raw_obs)] = raw_obs
            obs_in[max_obs + bucket_idx] = 1.0
            obs_norm = policy_norm.normalize_numpy(bucket_idx, obs_in)

            with torch.no_grad():
                td = TensorDict({"policy": torch.from_numpy(obs_norm).unsqueeze(0).to("cuda:0")}, batch_size=[1], device="cuda:0")
                act_full = policy_fn(td)[0].cpu().numpy()
            act = np.clip(act_full[:nu], -10.0, 10.0)
            q_tgt = meta.default_joint_pos + meta.action_scale * act
            for _ in range(4):
                tau = meta.kp * (q_tgt - mjd.qpos[meta.joint_qpos_ids]) - meta.kd * mjd.qvel[meta.joint_qvel_ids]
                mjd.ctrl[:] = np.clip(tau, -meta.effort_limit, meta.effort_limit)
                mujoco.mj_step(mjm, mjd)
            last_act = act

            q_wxyz2 = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
            mujoco.mju_quat2Mat(rmat, q_wxyz2)
            R2 = rmat.reshape(3, 3)
            lin_b2 = (R2.T @ mjd.qvel[meta.root_qvel_adr : meta.root_qvel_adr + 3]).astype(np.float32)
            pgrav2 = (R2.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            v_sq.append(float(np.sum((lin_b2[:2] - cmd[:2]) ** 2)))
            body_vx_sum += float(lin_b2[0]) * 0.02
            alive += 1
            if mjd.qpos[meta.root_qpos_adr + 2] < min_z or pgrav2[2] > -0.45:
                break
        ep_fwd.append(float(mjd.qpos[meta.root_qpos_adr + 0]) - x0)
        ep_body_fwd.append(body_vx_sum)
        ep_rmse.append(math.sqrt(sum(v_sq) / max(1, len(v_sq))))
        ep_alive.append(100.0 * alive / 250.0)
        ep_steps.append(alive)
        if cart_qadr is not None:
            ep_cart.append(float(mjd.qpos[cart_qadr]) - c0)

    m = locomotion_gate_metrics(
        forward_m=float(np.mean(ep_fwd)),
        episode_s=float(np.mean(ep_steps)) * 0.02,
        cmd_vx=cmd_vx,
        vel_rmse=float(np.mean(ep_rmse)),
        alive_pct=float(np.mean(ep_alive)),
    )
    m["body_forward_m"] = round(float(np.mean(ep_body_fwd)), 4)
    if ep_cart:
        m["cart_push_m"] = round(float(np.mean(ep_cart)), 4)
    return m


def worker_train(cfg: Dict[str, Any], out_path: str) -> None:
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
    from humalab.core.obs_norm import PerBucketNormalizedEnv
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from rsl_rl.runners import OnPolicyRunner

    n = int(cfg["num_envs"])
    max_iters = int(cfg["max_iters"])
    seed = int(cfg["seed"])

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        n_go1 = int(round(n * 0.40))
        n_g21 = int(round(n * 0.30))
        n_g29 = n - n_go1 - n_g21
        e1 = make_embodiment_env("go1", n_go1, torch.cuda.Stream(device="cuda:0"), seed)
        e2 = make_embodiment_env("g1_21", n_g21, torch.cuda.Stream(device="cuda:0"), seed + 1)
        e3 = make_embodiment_env("g1_29_cart", n_g29, torch.cuda.Stream(device="cuda:0"), seed + 2)
        base_env = MultiEmbodimentBucketedEnv([e1, e2, e3], bucket_names=["go1_12dof_rough", "g1_21dof_flat", "g1_29dof_cart"])
        norm_env = PerBucketNormalizedEnv(base_env, clip=10.0)

        vec = HumaLabRslRlVecEnv(norm_env, fault_mode="compat_timeout", max_fault_rate=0.01, max_consecutive_fault_steps=25)
        train_cfg = {
            "seed": seed,
            "num_steps_per_env": 24,
            "max_iterations": max_iters,
            "save_interval": 9999,
            "experiment_name": f"a3_generalist_perbucketnorm_s{seed}",
            "run_name": "",
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": [512, 256, 128],
                "activation": "elu",
                "obs_normalization": False,  # Handled cleanly per-bucket by PerBucketNormalizedEnv!
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
            },
            "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu", "obs_normalization": False},
            "algorithm": {
                "class_name": "PPO",
                "num_learning_epochs": 5,
                "num_mini_batches": 4,
                "learning_rate": 1e-3,
                "schedule": "adaptive",
                "gamma": 0.99,
                "lam": 0.95,
                "desired_kl": 0.01,
                "max_grad_norm": 1.0,
                "value_loss_coef": 1.0,
                "use_clipped_value_loss": True,
                "clip_param": 0.2,
                "entropy_coef": 0.005,
            },
        }
        runner = OnPolicyRunner(vec, train_cfg, log_dir=None, device="cuda:0")
        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=max_iters, init_at_random_ep_len=False)
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        vram = mon.stop()

        norm_env.training_norm = False
        pol = runner.get_inference_policy(device="cuda:0")
        drop_rate = round(base_env.drop_rate(), 6)
        max_obs = base_env.max_obs
        num_buckets = base_env.num_buckets
        pnorm = norm_env.policy_norm

        del vec, norm_env, base_env
        gc.collect()
        torch.cuda.empty_cache()

        ref = {
            "go1_12dof_rough": eval_cpu_referee_task(pol, pnorm, robot_kind="go1", terrain_kind="rough", with_cart=False, bucket_idx=0, max_obs=max_obs, num_buckets=num_buckets),
            "g1_21dof_flat": eval_cpu_referee_task(pol, pnorm, robot_kind="g1_21", terrain_kind="flat", with_cart=False, bucket_idx=1, max_obs=max_obs, num_buckets=num_buckets),
            "g1_29dof_flat": eval_cpu_referee_task(pol, pnorm, robot_kind="g1_29_cart", terrain_kind="flat", with_cart=False, bucket_idx=2, max_obs=max_obs, num_buckets=num_buckets),
            "g1_29dof_cart": eval_cpu_referee_task(pol, pnorm, robot_kind="g1_29_cart", terrain_kind="flat", with_cart=True, bucket_idx=2, max_obs=max_obs, num_buckets=num_buckets),
        }

        write_result(out_path, {
            "ok": True,
            "role": "generalist_perbucket_norm",
            "num_envs": n,
            "max_iters": max_iters,
            "seed": seed,
            "wall_s": round(wall_s, 2),
            "e2e_fps": round((n * 24 * max_iters) / max(1e-6, wall_s), 1),
            "drop_rate": drop_rate,
            "cpu_mujoco_referee": ref,
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--result-json", type=str, default="./outputs/runs/a3_multi_embodiment_perbucket_norm.json")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--max-iters", type=int, default=400)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        worker_train(json.loads(args.worker), args.out)
        return

    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.parent / "_tmp_a3_worker.json"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={"benchmark": "a3_multi_embodiment_perbucket_norm", "seeds": seeds, "N": args.num_envs, "max_iters": args.max_iters},
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    db: Dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {"train": {}}
    db["provenance"] = prov

    for s in seeds:
        k = f"generalist_pbn_N{args.num_envs}_it{args.max_iters}_s{s}"
        if k in db["train"] and db["train"][k].get("ok"):
            print(f"[SKIP] {k}", flush=True)
            continue
        if tmp_json.exists():
            tmp_json.unlink()
        print(f"\n>>> A3 GENERALIST [{k}] ...", flush=True)
        subprocess.run(
            [sys.executable, __file__, "--worker", json.dumps({"num_envs": args.num_envs, "max_iters": args.max_iters, "seed": s}), "--out", str(tmp_json)],
            text=True,
            timeout=1800,
        )
        r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
        db["train"][k] = r
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        if r.get("ok"):
            cr = r["cpu_mujoco_referee"]
            print(
                f"<<< DONE [{k}] fps={r['e2e_fps']} wall={r['wall_s']}s vram={r['effective_peak_mb']/1024:.2f}G "
                f"Go1={cr['go1_12dof_rough']['cmd_achievement_ratio']*100:.1f}% "
                f"G1-21={cr['g1_21dof_flat']['cmd_achievement_ratio']*100:.1f}% "
                f"G1-29={cr['g1_29dof_flat']['cmd_achievement_ratio']*100:.1f}% "
                f"Cart={cr['g1_29dof_cart']['cmd_achievement_ratio']*100:.1f}%",
                flush=True,
            )
        else:
            print(f"<<< FAIL [{k}]: {r.get('error')}", flush=True)

    # Aggregate summary (and compare to M1-2 specialist reference means: Go1 82.91%, G1-21 95.84%, G1-29 89.79%, Cart 89.38%)
    spec_ref_means = {
        "go1_12dof_rough": 0.82905,
        "g1_21dof_flat": 0.95835,
        "g1_29dof_flat": 0.8979,
        "g1_29dof_cart": 0.8938,
    }
    summary: Dict[str, Any] = {}
    recs = [v for v in db["train"].values() if v.get("ok")]
    if recs:
        summary["e2e_fps"] = iqm_bootstrap_ci([r["e2e_fps"] for r in recs])
        summary["vram_gb"] = iqm_bootstrap_ci([r["effective_peak_mb"] / 1024.0 for r in recs])
        summary["tasks"] = {}
        for task, spec_m in spec_ref_means.items():
            ratios = [r["cpu_mujoco_referee"][task]["cmd_achievement_ratio"] for r in recs]
            alives = [r["cpu_mujoco_referee"][task]["alive_pct"] for r in recs]
            gains = [r["cpu_mujoco_referee"][task]["normalized_tracking_gain"] for r in recs]
            ci = iqm_bootstrap_ci(ratios)
            summary["tasks"][task] = {
                "cmd_ratio": ci,
                "normalized_tracking_gain": iqm_bootstrap_ci(gains),
                "alive_pct": iqm_bootstrap_ci(alives),
                "pct_of_m1_specialist": round(100.0 * ci["mean"] / spec_m, 1),
                "all_seeds_pass_gate": all(r["cpu_mujoco_referee"][task]["passes_locomotion_gate"] for r in recs),
            }
    db["summary_3seed"] = summary
    out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== A3 MULTI-EMBODIMENT PER-BUCKET NORM SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
