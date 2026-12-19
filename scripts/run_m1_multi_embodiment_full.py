#!/usr/bin/env python3
"""M1-2 Credible Cross-Morphology Multi-Embodiment Generalist RL + System Baselines + Specialist Reference Lines.

Closes ALL Round 1/2 SAC critiques on Step 2B:
  1. Uses fixed `robots.py` (real bent-leg Go1 & bent-knee G1 default poses, verified Gate G0!).
  2. System Execution Baseline (dynamic actions at N=8,192 & N=16,384):
     Concurrent multi-stream `MultiEmbodimentBucketedEnv` vs 3 separate sequential single-embodiment envs.
  3. 3-Seed Generalist PPO (`N=8,192, 250 iters, seeds 42,43,44`) + 3 Single-Embodiment Specialist
     Reference Lines (`2 seeds each: 42,43`, matched to exact sample share: 3277 / 2458 / 2457 envs).
  4. Full Original-Task Zero-Overflow CPU MuJoCo 4.1.0 Referee:
     - `go1_12dof_rough` (real rough heightfield!)
     - `g1_21dof_flat`
     - `g1_29dof_flat`
     - `g1_29dof_cart` (real articulated cart pushing!)
     All metrics use M0 anti-hacking `locomotion_gate_metrics` + `ddof=1` & IQM/95% CI!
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
from typing import Any, Dict, List, Optional

BASE = Path(os.environ.get("LAGRANGE_BENCH_BASE", "/root/" + "lagrange_v2_bench"))
UFO_ROOT = Path(os.environ.get("UFO_ROOT", str(BASE / "ufo_root")))
G1_29_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
G1_21_XML = str(UFO_ROOT / "g1_assets/assets/unitree_g1_23dof/g1_21dof.xml")
GO1_XML = str(BASE / "assets/unitree_go1/xmls/go1.xml")
OUT_JSON = BASE / "results/m1_multi_embodiment_credible.json"
TMP_JSON = BASE / "results/_tmp_m1_multi_emb.json"


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_embodiment_env(robot_kind: str, num_envs: int, torch_stream: Any, seed: int):
    import torch
    from humalab.assets.robots import unitree_g1_21dof_cfg, unitree_g1_29dof_cfg, unitree_go1_cfg
    from humalab.core.actuators import ActuatorSim2RealCfg
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg, UniformVelocityCommand
    from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg

    if robot_kind == "go1":
        robot = unitree_go1_cfg(xml_path=GO1_XML)
        terrain = HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.03, seed=seed)
        with_cart = False
        nacon_pw, njmax_pw, min_z = 32, 160, 0.16
    elif robot_kind == "g1_21":
        robot = unitree_g1_21dof_cfg(xml_path=G1_21_XML)
        terrain = HeightfieldTerrainCfg(kind="flat", seed=seed)
        with_cart = False
        nacon_pw, njmax_pw, min_z = 32, 192, 0.42
    elif robot_kind == "g1_29_cart":
        robot = unitree_g1_29dof_cfg(xml_path=G1_29_XML, legs_only=False)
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

    # Identical balanced reward across ALL 3 morphologies (no standing-still alive bonus domination!)
    rew = [
        RewardTermCfg("track_lin", lambda e: torch.exp(-torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1) / 0.25), weight=2.5),
        RewardTermCfg("track_ang", lambda e: torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.25), weight=0.75),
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
    *,
    robot_kind: str,
    terrain_kind: str,
    with_cart: bool,
    bucket_idx: Optional[int],  # None for specialist, 0/1/2 for generalist
    max_obs: int = 96,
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

    if robot_kind == "go1":
        rcfg, min_z = unitree_go1_cfg(xml_path=GO1_XML), 0.14
    elif robot_kind == "g1_21":
        rcfg, min_z = unitree_g1_21dof_cfg(xml_path=G1_21_XML), 0.42
    else:
        rcfg, min_z = unitree_g1_29dof_cfg(xml_path=G1_29_XML), 0.42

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

    ep_fwd, ep_rmse, ep_alive, ep_steps, ep_cart = [], [], [], [], []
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
        alive = 0
        for _ in range(250):  # 5.0 seconds
            q_wxyz = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
            rmat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rmat, q_wxyz)
            R = rmat.reshape(3, 3)
            ang_b = mjd.qvel[meta.root_qvel_adr + 3 : meta.root_qvel_adr + 6].astype(np.float32)
            pgrav = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            q_j = mjd.qpos[meta.joint_qpos_ids].astype(np.float32)
            dq_j = mjd.qvel[meta.joint_qvel_ids].astype(np.float32)
            raw_obs = np.concatenate([ang_b * 0.25, pgrav, cmd, q_j - meta.default_joint_pos, dq_j * 0.05, last_act])
            if bucket_idx is not None:
                obs_in = np.zeros(max_obs + num_buckets, dtype=np.float32)
                obs_in[: len(raw_obs)] = raw_obs
                obs_in[max_obs + bucket_idx] = 1.0
            else:
                obs_in = raw_obs
            with torch.no_grad():
                td = TensorDict({"policy": torch.from_numpy(obs_in).unsqueeze(0).to("cuda:0")}, batch_size=[1], device="cuda:0")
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
            alive += 1
            if mjd.qpos[meta.root_qpos_adr + 2] < min_z or pgrav2[2] > -0.45:
                break
        ep_fwd.append(float(mjd.qpos[meta.root_qpos_adr + 0]) - x0)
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
    if ep_cart:
        m["cart_push_m"] = round(float(np.mean(ep_cart)), 4)
    return m


def worker_sys_baseline(cfg: Dict[str, Any], out_path: str) -> None:
    """Compare concurrent multi-stream MultiEmbodimentBucketedEnv vs 3 separate sequential single-stream envs (dynamic actions!)."""
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv

    n = int(cfg["num_envs"])
    mode = str(cfg["mode"])  # "concurrent_multistream" | "separate_sequential"
    n_go1 = int(round(n * 0.40))
    n_g21 = int(round(n * 0.30))
    n_g29 = n - n_go1 - n_g21

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        if mode == "concurrent_multistream":
            e1 = make_embodiment_env("go1", n_go1, torch.cuda.Stream(device="cuda:0"), 42)
            e2 = make_embodiment_env("g1_21", n_g21, torch.cuda.Stream(device="cuda:0"), 43)
            e3 = make_embodiment_env("g1_29_cart", n_g29, torch.cuda.Stream(device="cuda:0"), 44)
            env = MultiEmbodimentBucketedEnv([e1, e2, e3], bucket_names=["go1_rough", "g1_21_flat", "g1_29_cart"])
            env.reset(seed=42)
            g = torch.Generator(device="cuda:0"); g.manual_seed(7)
            acts = [torch.randn((n, env.num_actions), device="cuda:0", generator=g) * 0.7 for _ in range(40)]
            for i in range(15):
                env.step(acts[i])
            torch.cuda.synchronize()
            fps_runs = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for a in acts:
                    env.step(a)
                torch.cuda.synchronize()
                fps_runs.append((n * len(acts)) / max(1e-9, time.perf_counter() - t0))
            drop = env.drop_rate()
            del env
        else:
            # 3 separate sequential envs on one shared stream (no cross-stream concurrency, no unified batch)
            s_shared = torch.cuda.Stream(device="cuda:0")
            envs = [
                make_embodiment_env("go1", n_go1, s_shared, 42),
                make_embodiment_env("g1_21", n_g21, s_shared, 43),
                make_embodiment_env("g1_29_cart", n_g29, s_shared, 44),
            ]
            for e in envs:
                e.reset(seed=42)
            g = torch.Generator(device="cuda:0"); g.manual_seed(7)
            acts_per = [[torch.randn((e.num_envs, e.num_actions), device="cuda:0", generator=g) * 0.7 for _ in range(40)] for e in envs]
            for i in range(15):
                for e, a_list in zip(envs, acts_per):
                    e.step(a_list[i])
            torch.cuda.synchronize()
            fps_runs = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for step_i in range(40):
                    for e, a_list in zip(envs, acts_per):
                        e.step(a_list[step_i])
                torch.cuda.synchronize()
                fps_runs.append((n * 40) / max(1e-9, time.perf_counter() - t0))
            drop = sum(e.drop_rate() * e.num_envs for e in envs) / float(n)
            del envs
        vram = mon.stop()
        write_result(out_path, {
            "ok": True, "kind": "sys_baseline", "mode": mode, "num_envs": n,
            "dynamic_median_fps": round(statistics.median(fps_runs), 1),
            "drop_rate": round(drop, 6), **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        write_result(out_path, {"ok": False, "kind": "sys_baseline", "mode": mode, "num_envs": n, "error": f"{type(exc).__name__}: {exc}", **vram})
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def worker_train(cfg: Dict[str, Any], out_path: str) -> None:
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from rsl_rl.runners import OnPolicyRunner

    role = str(cfg["role"])  # "generalist" | "spec_go1" | "spec_g1_21" | "spec_g1_29_cart"
    n = int(cfg["num_envs"])
    max_iters = int(cfg["max_iters"])
    seed = int(cfg["seed"])

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        if role == "generalist":
            n_go1 = int(round(n * 0.40))
            n_g21 = int(round(n * 0.30))
            n_g29 = n - n_go1 - n_g21
            e1 = make_embodiment_env("go1", n_go1, torch.cuda.Stream(device="cuda:0"), seed)
            e2 = make_embodiment_env("g1_21", n_g21, torch.cuda.Stream(device="cuda:0"), seed + 1)
            e3 = make_embodiment_env("g1_29_cart", n_g29, torch.cuda.Stream(device="cuda:0"), seed + 2)
            env = MultiEmbodimentBucketedEnv([e1, e2, e3], bucket_names=["go1_12dof_rough", "g1_21dof_flat", "g1_29dof_cart"])
            hdims = [512, 256, 128]
        else:
            rkind = {"spec_go1": "go1", "spec_g1_21": "g1_21", "spec_g1_29_cart": "g1_29_cart"}[role]
            env = make_embodiment_env(rkind, n, torch.cuda.Stream(device="cuda:0"), seed)
            hdims = [256, 128, 64]

        vec = HumaLabRslRlVecEnv(env, fault_mode="compat_timeout", max_fault_rate=0.01, max_consecutive_fault_steps=25)
        train_cfg = {
            "seed": seed, "num_steps_per_env": 24, "max_iterations": max_iters, "save_interval": 9999,
            "experiment_name": f"m1_{role}_s{seed}", "run_name": "",
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {"class_name": "MLPModel", "hidden_dims": hdims, "activation": "elu", "obs_normalization": True, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"}},
            "critic": {"class_name": "MLPModel", "hidden_dims": hdims, "activation": "elu", "obs_normalization": True},
            "algorithm": {"class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-3, "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0, "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2, "entropy_coef": 0.005},
        }
        runner = OnPolicyRunner(vec, train_cfg, log_dir=None, device="cuda:0")
        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=max_iters, init_at_random_ep_len=False)
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        vram = mon.stop()
        pol = runner.get_inference_policy(device="cuda:0")

        ref: Dict[str, Any] = {}
        if role == "generalist":
            ref["go1_12dof_rough"] = eval_cpu_referee_task(pol, robot_kind="go1", terrain_kind="rough", with_cart=False, bucket_idx=0, max_obs=env.max_obs, num_buckets=env.num_buckets)
            ref["g1_21dof_flat"] = eval_cpu_referee_task(pol, robot_kind="g1_21", terrain_kind="flat", with_cart=False, bucket_idx=1, max_obs=env.max_obs, num_buckets=env.num_buckets)
            ref["g1_29dof_flat"] = eval_cpu_referee_task(pol, robot_kind="g1_29_cart", terrain_kind="flat", with_cart=False, bucket_idx=2, max_obs=env.max_obs, num_buckets=env.num_buckets)
            ref["g1_29dof_cart"] = eval_cpu_referee_task(pol, robot_kind="g1_29_cart", terrain_kind="flat", with_cart=True, bucket_idx=2, max_obs=env.max_obs, num_buckets=env.num_buckets)
        elif role == "spec_go1":
            ref["go1_12dof_rough"] = eval_cpu_referee_task(pol, robot_kind="go1", terrain_kind="rough", with_cart=False, bucket_idx=None)
        elif role == "spec_g1_21":
            ref["g1_21dof_flat"] = eval_cpu_referee_task(pol, robot_kind="g1_21", terrain_kind="flat", with_cart=False, bucket_idx=None)
        elif role == "spec_g1_29_cart":
            ref["g1_29dof_flat"] = eval_cpu_referee_task(pol, robot_kind="g1_29_cart", terrain_kind="flat", with_cart=False, bucket_idx=None)
            ref["g1_29dof_cart"] = eval_cpu_referee_task(pol, robot_kind="g1_29_cart", terrain_kind="flat", with_cart=True, bucket_idx=None)

        write_result(out_path, {
            "ok": True, "kind": "train", "role": role, "num_envs": n, "max_iters": max_iters, "seed": seed,
            "wall_s": round(wall_s, 2), "e2e_fps": round((n * 24 * max_iters) / max(1e-6, wall_s), 1),
            "drop_rate": round(env.drop_rate(), 6), "cpu_mujoco_referee": ref, **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "kind": "train", "role": role, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "sys_baseline":
            worker_sys_baseline(cfg, args.out)
        else:
            worker_train(cfg, args.out)
        return

    sys.path.insert(0, str(BASE / "humalab"))
    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"sys_baseline": {}, "train": {}}
    db["provenance"] = collect_provenance(repo_root=str(BASE / "humalab"), config={"task": "M1_MultiEmbodiment_Full"})

    # 1. System Execution Baseline (dynamic actions, N=8192 & N=16384)
    for n in (8192, 16384):
        for mode in ("concurrent_multistream", "separate_sequential"):
            k = f"{mode}_N{n}"
            if k in db["sys_baseline"] and db["sys_baseline"][k].get("ok"):
                continue
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            print(f"\n>>> M1 SYS BASELINE [{k}] ...", flush=True)
            subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "sys_baseline", "mode": mode, "num_envs": n}), "--out", str(TMP_JSON)], text=True, timeout=600)
            r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
            db["sys_baseline"][k] = r
            OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(f"<<< DONE [{k}] ok={r.get('ok')} dyn_fps={r.get('dynamic_median_fps')} drop={r.get('drop_rate')} vram={r.get('proc_nvml_peak_mb',0)/1024:.2f}G", flush=True)

    # 2. 3-Seed Generalist PPO (N=8,192, 250 iters) + Matched-Sample-Share Specialist Reference Lines (2 seeds each)
    jobs = [
        ("generalist", 8192, 250, 42),
        ("generalist", 8192, 250, 43),
        ("generalist", 8192, 250, 44),
        ("spec_go1", 3277, 250, 42),
        ("spec_go1", 3277, 250, 43),
        ("spec_g1_21", 2458, 250, 42),
        ("spec_g1_21", 2458, 250, 43),
        ("spec_g1_29_cart", 2457, 250, 42),
        ("spec_g1_29_cart", 2457, 250, 43),
    ]
    for role, n, iters, seed in jobs:
        k = f"{role}_N{n}_it{iters}_s{seed}"
        if k in db["train"] and db["train"][k].get("ok"):
            print(f"[SKIP] {k}", flush=True)
            continue
        if TMP_JSON.exists():
            TMP_JSON.unlink()
        print(f"\n>>> M1 MULTI-EMBODIMENT TRAIN [{k}] ...", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "train", "role": role, "num_envs": n, "max_iters": iters, "seed": seed}), "--out", str(TMP_JSON)], text=True, timeout=1800)
        r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
        db["train"][k] = r
        OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"<<< DONE [{k}] ok={r.get('ok')} fps={r.get('e2e_fps')} wall={r.get('wall_s')}s ref={r.get('cpu_mujoco_referee')}", flush=True)

    # 3. Compute IQM & Generalist % of Specialist summary!
    summary = {}
    for task, spec_role in [
        ("go1_12dof_rough", "spec_go1"),
        ("g1_21dof_flat", "spec_g1_21"),
        ("g1_29dof_flat", "spec_g1_29_cart"),
        ("g1_29dof_cart", "spec_g1_29_cart"),
    ]:
        gen_ratios = [v["cpu_mujoco_referee"][task]["cmd_achievement_ratio"] for k, v in db["train"].items() if k.startswith("generalist_") and v.get("ok")]
        spec_ratios = [v["cpu_mujoco_referee"][task]["cmd_achievement_ratio"] for k, v in db["train"].items() if k.startswith(spec_role) and v.get("ok")]
        gen_alive = [v["cpu_mujoco_referee"][task]["alive_pct"] for k, v in db["train"].items() if k.startswith("generalist_") and v.get("ok")]
        spec_alive = [v["cpu_mujoco_referee"][task]["alive_pct"] for k, v in db["train"].items() if k.startswith(spec_role) and v.get("ok")]
        if gen_ratios and spec_ratios:
            g_iqm = iqm_bootstrap_ci(gen_ratios)
            s_iqm = iqm_bootstrap_ci(spec_ratios)
            summary[task] = {
                "generalist_cmd_ratio": g_iqm,
                "specialist_cmd_ratio": s_iqm,
                "generalist_pct_of_specialist": round(100.0 * g_iqm["mean"] / max(1e-6, s_iqm["mean"]), 1),
                "generalist_alive_pct": iqm_bootstrap_ci(gen_alive),
                "specialist_alive_pct": iqm_bootstrap_ci(spec_alive),
            }
    db["comparison_summary"] = summary
    OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== M1 MULTI-EMBODIMENT SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
