#!/usr/bin/env python3
"""Step 2B Killer Architecture Moat: True Cross-Morphology Multi-Embodiment Generalist RL
(Unitree Go1 12-DoF Quadruped + Unitree G1-21DoF Humanoid + Unitree G1-29DoF Humanoid + Cart)
running concurrently inside ONE vectorized RL batch via Lagrange's first-class `MultiEmbodimentBucketedEnv`.

Why single-topology engines (`mjlab`, single-model `Newton`, `Unified K=1`) CANNOT run this natively:
  - Distinct kinematic trees (`nv=18` vs `nv=27` vs `nv=37`), distinct `nq`, distinct `nu` (`12` vs `21` vs `29`).
  - `mjlab` (including `per_world_mesh`) requires identical joint topology across all parallel worlds.
  - Lagrange compiles each morphology into its own fused CUDA-Graph bucket and gathers into ONE
    zero-copy padded/masked `(obs, critic_obs, action)` GPU tensor consumed by unmodified `rsl-rl-lib 6.1.0`.

Evaluates:
  Part A: Multi-embodiment throughput & NVML peak VRAM scaling (N=1024..32768)
  Part B: 3-seed End-to-End Generalist PPO training (ONE policy simultaneously controlling Go1 + G1-21 + G1-29)
          + Exact Zero-Overflow CPU MuJoCo Referee Evaluation per embodiment!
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
from typing import Any, Dict, List, Tuple

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
G1_29_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
G1_21_XML = "./external_assets/g1_assets/assets/unitree_g1_23dof/g1_21dof.xml"
GO1_XML = str(BASE / "venv_mjlab/lib/python3.12/site-packages/mjlab/asset_zoo/robots/unitree_go1/xmls/go1.xml")
OUT_JSON = BASE / "results/multi_embodiment_generalist_rtx5880.json"
TMP_JSON = BASE / "results/_tmp_multi_embodiment.json"


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_embodiment_loco_env(
    *,
    robot_kind: str,  # "go1" | "g1_21" | "g1_29_cart"
    num_envs: int,
    device: str = "cuda:0",
    torch_stream: Any = None,
    seed: int = 42,
):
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
        nacon_pw, njmax_pw = 32, 160
        min_z = 0.18
    elif robot_kind == "g1_21":
        robot = unitree_g1_21dof_cfg(xml_path=G1_21_XML)
        terrain = HeightfieldTerrainCfg(kind="flat", seed=seed)
        with_cart = False
        nacon_pw, njmax_pw = 32, 192
        min_z = 0.42
    elif robot_kind == "g1_29_cart":
        robot = unitree_g1_29dof_cfg(xml_path=G1_29_XML, legs_only=False)
        terrain = HeightfieldTerrainCfg(kind="flat", seed=seed)
        with_cart = True
        nacon_pw, njmax_pw = 40, 224
        min_z = 0.42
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
        device=device,
        seed=seed,
    )

    # Canonical proprioceptive observation (identical structure across all morphologies; padded by MultiEmbodimentBucketedEnv!)
    def _obs_group(group: str):
        terms = [
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, group=group),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, group=group),
            ObservationTermCfg("cmd", lambda e: e.commands, group=group),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, group=group),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
        ]
        if group == "critic":
            terms.insert(0, ObservationTermCfg("lin_vel", lambda e: e.root_lin_vel_b, scale=0.5, group="critic"))
        return terms

    obs_terms = _obs_group("policy") + _obs_group("critic")
    rew_terms = [
        RewardTermCfg("track_lin", lambda e: torch.exp(-torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1) / 0.25), weight=2.0),
        RewardTermCfg("track_ang", lambda e: torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.25), weight=1.0),
        RewardTermCfg("upright", lambda e: -(e.projected_gravity[:, :2].square().sum(dim=-1)), weight=1.5),
        RewardTermCfg("alive", lambda e: torch.ones(e.num_envs, device=e.device), weight=0.5),
        RewardTermCfg("act_rate", lambda e: -(e.last_actions - e.prev_actions).square().mean(dim=-1), weight=0.05),
        RewardTermCfg("dof_dev", lambda e: -(e.joint_pos - e.default_joint_pos).square().mean(dim=-1), weight=0.2),
    ]
    term_terms = [
        TerminationTermCfg("fall", lambda e, mz=min_z: (e.root_pos[:, 2] < mz) | (e.projected_gravity[:, 2] > -0.45)),
    ]
    cmd = UniformVelocityCommand(num_envs, torch.device(device), vx_range=(0.4, 0.9), vy_range=(-0.15, 0.15), yaw_range=(-0.4, 0.4), standing_prob=0.0)
    return HumaLabManagerEnv(
        cfg=cfg,
        obs_terms=obs_terms,
        reward_terms=rew_terms,
        termination_terms=term_terms,
        command_manager=cmd,
        torch_stream=torch_stream,
    )


def build_multi_embodiment_env(num_envs: int, seed: int = 42):
    import torch
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv

    n_go1 = int(round(num_envs * 0.40))
    n_g21 = int(round(num_envs * 0.30))
    n_g29 = num_envs - n_go1 - n_g21
    e_go1 = make_embodiment_loco_env(robot_kind="go1", num_envs=n_go1, torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed)
    e_g21 = make_embodiment_loco_env(robot_kind="g1_21", num_envs=n_g21, torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 1)
    e_g29 = make_embodiment_loco_env(robot_kind="g1_29_cart", num_envs=n_g29, torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 2)
    return MultiEmbodimentBucketedEnv(
        [e_go1, e_g21, e_g29],
        bucket_names=["go1_12dof_rough", "g1_21dof_flat", "g1_29dof_cart"],
    )


def cpu_mujoco_referee_eval(policy_fn, device: str = "cuda:0", max_obs: int = 96, num_buckets: int = 3) -> Dict[str, Any]:
    """Exact zero-overflow CPU MuJoCo 4.1.0 Referee evaluating ONE generalist policy on Go1 + G1-21 + G1-29."""
    import mujoco
    import numpy as np
    import torch
    from humalab.assets.robots import build_robot_spec, extract_robot_metadata, unitree_g1_21dof_cfg, unitree_g1_29dof_cfg, unitree_go1_cfg
    from tensordict import TensorDict

    specs = [
        (0, "go1_12dof", unitree_go1_cfg(xml_path=GO1_XML), 0.18),
        (1, "g1_21dof", unitree_g1_21dof_cfg(xml_path=G1_21_XML), 0.42),
        (2, "g1_29dof", unitree_g1_29dof_cfg(xml_path=G1_29_XML), 0.42),
    ]
    out: Dict[str, Any] = {}
    for b_idx, name, rcfg, min_z in specs:
        spec = build_robot_spec(rcfg)
        # Add flat ground plane
        g = spec.worldbody.add_geom()
        g.name = "referee_floor"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [50.0, 50.0, 0.1]
        mjm = spec.compile()
        meta = extract_robot_metadata(mjm, rcfg)
        mjd = mujoco.MjData(mjm)
        nu = int(mjm.nu)

        ep_rets, ep_vrmse, ep_alive = [], [], []
        for ep in range(8):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[:] = meta.default_qpos
            mjd.qvel[:] = 0.0
            mujoco.mj_forward(mjm, mjd)
            cmd = np.array([0.65, 0.0, 0.0], dtype=np.float32)
            last_act = np.zeros(nu, dtype=np.float32)
            ret = 0.0
            v_sq = []
            alive_steps = 0
            for step_i in range(250):  # 5.0 seconds
                # Exact body-frame obs
                q_wxyz = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
                rmat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(rmat, q_wxyz)
                R = rmat.reshape(3, 3)
                lin_b = (R.T @ mjd.qvel[meta.root_qvel_adr : meta.root_qvel_adr + 3]).astype(np.float32)
                ang_b = mjd.qvel[meta.root_qvel_adr + 3 : meta.root_qvel_adr + 6].astype(np.float32)
                pgrav = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
                q_j = mjd.qpos[meta.joint_qpos_ids].astype(np.float32)
                dq_j = mjd.qvel[meta.joint_qvel_ids].astype(np.float32)

                raw_obs = np.concatenate([ang_b * 0.25, pgrav, cmd, q_j - meta.default_joint_pos, dq_j * 0.05, last_act])
                padded = np.zeros(max_obs + num_buckets, dtype=np.float32)
                padded[: len(raw_obs)] = raw_obs
                padded[max_obs + b_idx] = 1.0

                with torch.no_grad():
                    td = TensorDict({"policy": torch.from_numpy(padded).unsqueeze(0).to(device)}, batch_size=[1], device=device)
                    act_full = policy_fn(td)[0].cpu().numpy()
                act = np.clip(act_full[:nu], -10.0, 10.0)
                q_tgt = meta.default_joint_pos + meta.action_scale * act
                for _ in range(4):
                    q_cur = mjd.qpos[meta.joint_qpos_ids]
                    dq_cur = mjd.qvel[meta.joint_qvel_ids]
                    tau = meta.kp * (q_tgt - q_cur) - meta.kd * dq_cur
                    mjd.ctrl[:] = np.clip(tau, -meta.effort_limit, meta.effort_limit)
                    mujoco.mj_step(mjm, mjd)
                last_act = act

                # Compute exact referee reward & tracking RMSE
                q_wxyz2 = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
                mujoco.mju_quat2Mat(rmat, q_wxyz2)
                R2 = rmat.reshape(3, 3)
                lin_b2 = (R2.T @ mjd.qvel[meta.root_qvel_adr : meta.root_qvel_adr + 3]).astype(np.float32)
                pgrav2 = (R2.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
                err2 = float(np.sum((lin_b2[:2] - cmd[:2]) ** 2))
                v_sq.append(err2)
                ret += 2.0 * math.exp(-err2 / 0.25) + 0.5
                alive_steps += 1
                if mjd.qpos[meta.root_qpos_adr + 2] < min_z or pgrav2[2] > -0.45:
                    break
            ep_rets.append(ret)
            ep_vrmse.append(math.sqrt(sum(v_sq) / max(1, len(v_sq))))
            ep_alive.append(alive_steps / 250.0)
        out[name] = {
            "cpu_referee_return": round(float(np.mean(ep_rets)), 2),
            "cpu_referee_vel_rmse": round(float(np.mean(ep_vrmse)), 4),
            "cpu_referee_alive_pct": round(100.0 * float(np.mean(ep_alive)), 1),
        }
    return out


def worker_scale(cfg: Dict[str, Any], out_path: str) -> None:
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    import torch
    from bench_common import ProcessVRAMMonitor, write_result

    n = int(cfg["num_envs"])
    mon = ProcessVRAMMonitor()
    mon.start()
    t0 = time.perf_counter()
    env = None
    try:
        env = build_multi_embodiment_env(n, seed=42)
        env.reset(seed=42)
        act = torch.zeros((n, env.num_actions), device="cuda:0")
        for _ in range(15):
            env.step(act)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0
        fps_runs = []
        for _ in range(3):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(40):
                env.step(act)
            torch.cuda.synchronize()
            fps_runs.append((n * 40) / max(1e-9, time.perf_counter() - ts))
        vram = mon.stop()
        write_result(out_path, {
            "ok": True,
            "kind": "scale",
            "num_envs": n,
            "build_s": round(build_s, 2),
            "median_fps": round(statistics.median(fps_runs), 1),
            "drop_rate": round(env.drop_rate(), 6),
            "summary": env.compile_summary(),
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        write_result(out_path, {"ok": False, "kind": "scale", "num_envs": n, "error": f"{type(exc).__name__}: {exc}", **vram})
    finally:
        del env
        gc.collect()
        torch.cuda.empty_cache()


def worker_train(cfg: Dict[str, Any], out_path: str) -> None:
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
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
        env = build_multi_embodiment_env(n, seed=seed)
        vec = HumaLabRslRlVecEnv(env, fault_mode="compat_timeout", max_fault_rate=0.02, max_consecutive_fault_steps=25)
        train_cfg = {
            "seed": seed,
            "num_steps_per_env": 24,
            "max_iterations": max_iters,
            "save_interval": max_iters + 100,
            "experiment_name": f"generalist_3morph_s{seed}",
            "run_name": "",
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu", "obs_normalization": True, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"}},
            "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu", "obs_normalization": True},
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

        policy = runner.get_inference_policy(device="cuda:0")
        referee = cpu_mujoco_referee_eval(policy, device="cuda:0", max_obs=env.max_obs, num_buckets=env.num_buckets)
        total_steps = n * 24 * max_iters
        write_result(out_path, {
            "ok": True,
            "kind": "train",
            "num_envs": n,
            "max_iters": max_iters,
            "seed": seed,
            "wall_s": round(wall_s, 2),
            "e2e_fps": round(total_steps / max(1e-6, wall_s), 1),
            "drop_rate": round(env.drop_rate(), 6),
            "cpu_mujoco_referee": referee,
            "summary": env.compile_summary(),
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "kind": "train", "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "scale":
            worker_scale(cfg, args.out)
        else:
            worker_train(cfg, args.out)
        return

    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"scale": {}, "train": {}}
    for n in (1024, 4096, 8192, 16384, 32768):
        k = f"lagrange_3morph_N{n}"
        if k in db["scale"] and db["scale"][k].get("ok"):
            print(f"[SKIP] {k}: fps={db['scale'][k]['median_fps']} vram={db['scale'][k]['proc_nvml_peak_mb']/1024:.2f}G", flush=True)
            continue
        if TMP_JSON.exists():
            TMP_JSON.unlink()
        print(f"\n>>> MULTI-EMBODIMENT SCALE [{k}] ...", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "scale", "num_envs": n}), "--out", str(TMP_JSON)], text=True, timeout=600)
        r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
        db["scale"][k] = r
        OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"<<< DONE [{k}] ok={r.get('ok')} fps={r.get('median_fps')} vram={r.get('proc_nvml_peak_mb',0)/1024:.2f}G", flush=True)

    for seed in (42, 43, 44):
        k = f"generalist_3morph_N8192_it250_s{seed}"
        if k in db["train"] and db["train"][k].get("ok"):
            print(f"[SKIP] {k}: ref={db['train'][k]['cpu_mujoco_referee']}", flush=True)
            continue
        if TMP_JSON.exists():
            TMP_JSON.unlink()
        print(f"\n>>> MULTI-EMBODIMENT GENERALIST PPO [{k}] ...", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "train", "num_envs": 8192, "max_iters": 250, "seed": seed}), "--out", str(TMP_JSON)], text=True, timeout=1800)
        r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
        db["train"][k] = r
        OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"<<< DONE [{k}] ok={r.get('ok')} fps={r.get('e2e_fps')} wall={r.get('wall_s')}s vram={r.get('proc_nvml_peak_mb',0)/1024:.2f}G ref={r.get('cpu_mujoco_referee')}", flush=True)


if __name__ == "__main__":
    main()
