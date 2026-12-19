#!/usr/bin/env python3
"""M0 Gate G0 Verification:
  Part A: Unitree Go1-12DoF Rough-Terrain 3-seed PPO (N=4,096, 200 iters) + Exact CPU MuJoCo 4.1.0
          Referee on BOTH flat & rough heightfield, checking Gate G0 (>=70% cmd_vx & >=95% alive on rough!).
  Part B: Franka Panda Ready-Pose Zero-Action Baseline across all 4 topologies (b0/b1/b2) + 1-seed smoke PPO
          confirming ready-pose fix unlocks learning beyond zero-action baseline on b1_clutter6 & b2_pile16.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import numpy as np
import torch

BASE = Path(os.environ.get("LAGRANGE_BENCH_BASE", "/root/" + "lagrange_v2_bench"))
sys.path.insert(0, str(BASE / "humalab"))
sys.path.insert(0, str(BASE / "scripts"))

from humalab.assets.robots import (
    build_robot_spec,
    extract_robot_metadata,
    franka_panda_cfg,
    unitree_go1_cfg,
)
from humalab.core.actuators import ActuatorSim2RealCfg
from humalab.core.managers import (
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
    UniformVelocityCommand,
)
from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci, locomotion_gate_metrics
from humalab.terrain import (
    HeightfieldTerrainCfg,
    build_multi_terrain_heightfield,
    inject_heightfield_into_spec,
)
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

GO1_XML = str(BASE / "assets/unitree_go1/xmls/go1.xml")
FRANKA_XML = str(BASE / "assets/franka_emika_panda/panda_no_tendon.xml")
OUT_JSON = BASE / "results/m0_gate_g0_verification.json"


def make_go1_rough_env(num_envs: int, seed: int) -> HumaLabManagerEnv:
    robot = unitree_go1_cfg(xml_path=GO1_XML)
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=12.0,
        terrain=HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.03, seed=seed),
        actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=0, use_torque_speed_envelope=False),
        push=ExternalPushCfg(enabled=False),
        nacon_per_world=32,
        njmax_per_world=160,
        naconmax_override=max(64, int(math.ceil(num_envs * 32 / 64.0)) * 64),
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
        RewardTermCfg("track_ang", lambda e: torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.25), weight=0.75),
        RewardTermCfg("upright", lambda e: -(e.projected_gravity[:, :2].square().sum(dim=-1)), weight=1.5),
        RewardTermCfg("lin_z", lambda e: -(e.root_lin_vel_b[:, 2].square()), weight=1.0),
        RewardTermCfg("act_rate", lambda e: -(e.last_actions - e.prev_actions).square().mean(dim=-1), weight=0.05),
        RewardTermCfg("dof_dev", lambda e: -(e.joint_pos - e.default_joint_pos).square().mean(dim=-1), weight=0.15),
    ]
    terms = [
        TerminationTermCfg("fall", lambda e: (e.root_pos[:, 2] < 0.16) | (e.projected_gravity[:, 2] > -0.45)),
    ]
    cmd = UniformVelocityCommand(num_envs, torch.device("cuda:0"), vx_range=(0.4, 0.9), vy_range=(-0.15, 0.15), yaw_range=(-0.4, 0.4), standing_prob=0.0)
    return HumaLabManagerEnv(cfg=cfg, obs_terms=_obs("policy") + _obs("critic"), reward_terms=rew, termination_terms=terms, command_manager=cmd)


def eval_go1_cpu_referee(policy_fn, terrain_kind: str, cmd_vx: float = 0.65, episodes: int = 8) -> Dict[str, Any]:
    rcfg = unitree_go1_cfg(xml_path=GO1_XML)
    spec = build_robot_spec(rcfg)
    tcfg = HeightfieldTerrainCfg(kind=terrain_kind, rough_amplitude=0.03, seed=999)
    z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
    inject_heightfield_into_spec(spec, tcfg, z_map, hx, hy)
    mjm = spec.compile()
    meta = extract_robot_metadata(mjm, rcfg)
    mjd = mujoco.MjData(mjm)
    nu = int(mjm.nu)

    ep_fwd, ep_rmse, ep_alive, ep_steps = [], [], [], []
    for ep in range(episodes):
        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[:] = meta.default_qpos
        # Slight spawn x/y variation across rough heightfield + exact terrain height offset
        sx = -1.0 + 0.35 * (ep % 4)
        sy = -0.5 + 0.35 * (ep // 4)
        mjd.qpos[meta.root_qpos_adr + 0] = sx
        mjd.qpos[meta.root_qpos_adr + 1] = sy
        if terrain_kind == "rough":
            mjd.qpos[meta.root_qpos_adr + 2] = meta.default_qpos[meta.root_qpos_adr + 2] + 0.04
        mjd.qvel[:] = 0.0
        mujoco.mj_forward(mjm, mjd)
        x0 = float(mjd.qpos[meta.root_qpos_adr + 0])
        cmd = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
        last_act = np.zeros(nu, dtype=np.float32)
        v_sq: List[float] = []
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
            with torch.no_grad():
                td = TensorDict({"policy": torch.from_numpy(raw_obs).unsqueeze(0).to("cuda:0")}, batch_size=[1], device="cuda:0")
                act = np.clip(policy_fn(td)[0].cpu().numpy(), -10.0, 10.0)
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
            if mjd.qpos[meta.root_qpos_adr + 2] < 0.14 or pgrav2[2] > -0.45:
                break
        ep_fwd.append(float(mjd.qpos[meta.root_qpos_adr + 0]) - x0)
        ep_rmse.append(math.sqrt(sum(v_sq) / max(1, len(v_sq))))
        ep_alive.append(100.0 * alive / 250.0)
        ep_steps.append(alive)
    return locomotion_gate_metrics(
        forward_m=float(np.mean(ep_fwd)),
        episode_s=float(np.mean(ep_steps)) * 0.02,
        cmd_vx=cmd_vx,
        vel_rmse=float(np.mean(ep_rmse)),
        alive_pct=float(np.mean(ep_alive)),
    )


def run_go1_gate_g0() -> Dict[str, Any]:
    out: Dict[str, Any] = {"seeds": {}}
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        env = make_go1_rough_env(4096, seed=seed)
        vec = HumaLabRslRlVecEnv(env, fault_mode="compat_timeout", max_fault_rate=0.01, max_consecutive_fault_steps=25)
        train_cfg = {
            "seed": seed,
            "num_steps_per_env": 24,
            "max_iterations": 200,
            "save_interval": 9999,
            "experiment_name": f"m0_go1_g0_s{seed}",
            "run_name": "",
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"}},
            "critic": {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True},
            "algorithm": {"class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-3, "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0, "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2, "entropy_coef": 0.005},
        }
        runner = OnPolicyRunner(vec, train_cfg, log_dir=None, device="cuda:0")
        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=200, init_at_random_ep_len=False)
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        pol = runner.get_inference_policy(device="cuda:0")
        res_flat = eval_go1_cpu_referee(pol, "flat")
        res_rough = eval_go1_cpu_referee(pol, "rough")
        out["seeds"][str(seed)] = {
            "wall_s": round(wall_s, 2),
            "e2e_fps": round((4096 * 24 * 200) / max(1e-6, wall_s), 1),
            "drop_rate": round(env.drop_rate(), 6),
            "cpu_flat": res_flat,
            "cpu_rough": res_rough,
        }
        print(f"[Go1 s{seed}] wall={wall_s:.1f}s FPS={out['seeds'][str(seed)]['e2e_fps']:,.0f} | FLAT: {res_flat} | ROUGH: {res_rough}", flush=True)
        del runner, vec, env
        torch.cuda.empty_cache()

    rough_ratios = [out["seeds"][str(s)]["cpu_rough"]["cmd_achievement_ratio"] for s in (42, 43, 44)]
    rough_alives = [out["seeds"][str(s)]["cpu_rough"]["alive_pct"] for s in (42, 43, 44)]
    out["summary_rough_cmd_ratio"] = iqm_bootstrap_ci(rough_ratios)
    out["summary_rough_alive_pct"] = iqm_bootstrap_ci(rough_alives)
    out["all_3_seeds_pass_g0"] = all(out["seeds"][str(s)]["cpu_rough"]["passes_locomotion_gate"] for s in (42, 43, 44))
    return out


def run_franka_zero_action_and_smoke() -> Dict[str, Any]:
    import run_franka_clutter_bench as fb
    fb.FRANKA_XML = FRANKA_XML

    env = fb.build_franka_4topo_system("lagrange", 1024, seed=42)
    obs, _ = env.reset(seed=999)
    tot_zero = torch.zeros(1024, device="cuda:0")
    zero_act = torch.zeros((1024, env.num_actions), device="cuda:0")
    with torch.no_grad():
        for _ in range(120):
            obs, rew, _, _, _ = env.step(zero_act)
            tot_zero += rew
    zero_per_b = {name: round(float(tot_zero[gids].mean().item()), 3) for name, gids in zip(env.bucket_names, env._bucket_gids_t)}
    # Also check initial ee_pos vs cube0_pos distance in b0, b1, b2!
    ee_cube_dist = {}
    for name, sub in zip(env.bucket_names, env.envs):
        hbid = mujoco.mj_name2id(sub.mjm, mujoco.mjtObj.mjOBJ_BODY, "hand")
        ee = sub._xpos_t[:, hbid, :]
        c0 = sub._xpos_t[:, sub.tier1_box_body_ids[0], :]
        ee_cube_dist[name] = {
            "ee_xyz": [round(float(x), 3) for x in ee[0].cpu().tolist()],
            "cube0_xyz": [round(float(x), 3) for x in c0[0].cpu().tolist()],
            "dist_m": round(float((c0 - ee).norm(dim=-1).mean().item()), 3),
        }
    print(f"[Franka Ready-Pose Zero-Action 120-step] total={tot_zero.mean().item():.3f} per_b={zero_per_b} ee_dist={ee_cube_dist}", flush=True)
    del env
    torch.cuda.empty_cache()

    # 1-seed quick PPO smoke (100 iters, N=2048) to verify ready-pose unlocks learning on ALL 3 buckets!
    env2 = fb.build_franka_4topo_system("lagrange", 2048, seed=42)
    vec = HumaLabRslRlVecEnv(env2, fault_mode="compat_timeout", max_fault_rate=0.05, max_consecutive_fault_steps=25)
    tcfg = {
        "seed": 42, "num_steps_per_env": 24, "max_iterations": 100, "save_interval": 9999,
        "experiment_name": "m0_franka_ready_smoke", "run_name": "",
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"}},
        "critic": {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True},
        "algorithm": {"class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-3, "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0, "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2, "entropy_coef": 0.005},
    }
    runner = OnPolicyRunner(vec, tcfg, log_dir=None, device="cuda:0")
    runner.learn(num_learning_iterations=100, init_at_random_ep_len=False)
    pol = runner.get_inference_policy(device="cuda:0")
    obs, _ = env2.reset(seed=999)
    tot_ppo = torch.zeros(2048, device="cuda:0")
    with torch.no_grad():
        for _ in range(120):
            act = pol(TensorDict({"policy": obs}, batch_size=[2048], device="cuda:0"))
            obs, rew, _, _, _ = env2.step(act)
            tot_ppo += rew
    ppo_per_b = {name: round(float(tot_ppo[gids].mean().item()), 3) for name, gids in zip(env2.bucket_names, env2._bucket_gids_t)}
    print(f"[Franka Ready-Pose PPO 100it] total={tot_ppo.mean().item():.3f} per_b={ppo_per_b} drop={env2.drop_rate():.6f}", flush=True)
    return {
        "zero_action_mean_ret": round(float(tot_zero.mean().item()), 3),
        "zero_action_per_bucket": zero_per_b,
        "ready_pose_ee_cube_dist": ee_cube_dist,
        "ppo_100it_mean_ret": round(float(tot_ppo.mean().item()), 3),
        "ppo_100it_per_bucket": ppo_per_b,
        "ppo_100it_drop_rate": round(env2.drop_rate(), 6),
    }


def main() -> None:
    res = {
        "provenance": collect_provenance(repo_root=str(BASE / "humalab"), config={"gate": "M0_G0_Go1_and_Franka"}),
        "go1_gate_g0": run_go1_gate_g0(),
        "franka_ready_pose_check": run_franka_zero_action_and_smoke(),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSAVED {OUT_JSON}")
    print("GATE G0 ALL 3 SEEDS PASSED:", res["go1_gate_g0"]["all_3_seeds_pass_g0"])


if __name__ == "__main__":
    main()
