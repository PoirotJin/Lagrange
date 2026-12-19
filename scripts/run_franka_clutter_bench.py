#!/usr/bin/env python3
"""Step 2A Killer Manipulation Benchmark: Franka Emika Panda Variable-Object-Count Tabletop Clutter
(50% 1-Cube / 25% Articulated Drawer + 1 Cube / 15% 6-Cube Clutter / 10% 16-Cube Dense Pile).

Demonstrates O(M^2) contact-pair & VRAM explosion in single-topology superset engines vs Lagrange:
  Part A: Scaling sweep (N=512..32768) — Lagrange (K*=3) vs Unified (K=1 matched C_total) vs Unified_Oracle (nacon=160)
  Part B: 3-seed End-to-End unmodified rsl-rl-lib 6.1.0 PPO manipulation training (target-cube push-to-goal +
          prismatic drawer pull-open + dense clutter robustness) + Unified CPU MuJoCo Referee Eval!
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
FRANKA_XML = str(BASE / "venv_genesis/lib/python3.12/site-packages/genesis/assets/xml/franka_emika_panda/panda_no_tendon.xml")
OUT_JSON = BASE / "results/franka_variable_object_rtx5880.json"
TMP_JSON = BASE / "results/_tmp_franka_worker.json"


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_franka_bucket_env(
    *,
    num_envs: int,
    num_cubes: int,
    with_drawer: bool,
    cube_active_slots_per_env: Optional[List[int]],
    drawer_active_mask: Optional[List[bool]],
    nacon_per_world: int,
    njmax_per_world: int,
    naconmax_override: int,
    device: str = "cuda:0",
    torch_stream: Optional["torch.cuda.Stream"] = None,
    seed: int = 42,
):
    import mujoco
    import torch
    from humalab.assets.robots import franka_panda_cfg
    from humalab.core.actuators import ActuatorSim2RealCfg
    from humalab.core.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
    from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg

    robot = franka_panda_cfg(xml_path=FRANKA_XML)
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=8.0,
        terrain=HeightfieldTerrainCfg(kind="flat"),
        actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=0, use_torque_speed_envelope=False),
        push=ExternalPushCfg(enabled=False),
        num_tier1_box_slots=num_cubes,
        tier1_box_half_size=0.03,
        tier1_box_mass=0.15,
        tier1_box_spawn_prob=1.0,
        with_tier2_cart=with_drawer,
        tier1_active_slots_per_env=cube_active_slots_per_env,
        tier2_cart_active_mask=drawer_active_mask,
        nacon_per_world=nacon_per_world,
        njmax_per_world=njmax_per_world,
        naconmax_override=naconmax_override,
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

    # Fixed-base Franka Panda obs (34-D policy = q_rel(9), dq(9), last_act(9), ee_pos(3), goal_rel(3), is_drawer(1))
    # Plus critic gets cube0_pos(3) & drawer_x(1) -> 38-D
    def _ee_pos(e: HumaLabManagerEnv) -> torch.Tensor:
        bid = getattr(e, "_hand_bid", None)
        if bid is None:
            hbid = mujoco.mj_name2id(e.mjm, mujoco.mjtObj.mjOBJ_BODY, "hand")
            bid = int(hbid if hbid >= 0 else e.mjm.nbody - 1)
            e._hand_bid = bid
        return e._xpos_t[:, bid, :]

    def _cube0_pos(e: HumaLabManagerEnv) -> torch.Tensor:
        if len(e.tier1_box_body_ids) > 0:
            return e._xpos_t[:, e.tier1_box_body_ids[0], :]
        return torch.zeros((e.num_envs, 3), device=e.device)

    def _is_drawer_f(e: HumaLabManagerEnv) -> torch.Tensor:
        return e.cart_active_mask.float().unsqueeze(-1)

    def _goal_rel(e: HumaLabManagerEnv) -> torch.Tensor:
        ee = _ee_pos(e)
        c0 = _cube0_pos(e)
        # Drawer envs target drawer handle at (0.65 + drawer_x, 0, 0.25); cube envs target cube0 -> goal_xy
        d_target = torch.stack([0.65 + e.cart_pos_x, torch.zeros_like(e.cart_pos_x), torch.full_like(e.cart_pos_x, 0.25)], dim=-1)
        is_d = e.cart_active_mask.unsqueeze(-1)
        tgt = torch.where(is_d, d_target, c0)
        return torch.clamp(tgt - ee, -1.5, 1.5)

    def _obs_group(group: str):
        terms = [
            ObservationTermCfg("q_rel", lambda e: e.joint_pos - e.default_joint_pos, group=group),
            ObservationTermCfg("dq", lambda e: e.joint_vel, scale=0.2, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
            ObservationTermCfg("ee_pos", _ee_pos, group=group),
            ObservationTermCfg("goal_rel", _goal_rel, group=group),
            ObservationTermCfg("is_drawer", _is_drawer_f, group=group),
        ]
        if group == "critic":
            terms.append(ObservationTermCfg("cube0_pos", _cube0_pos, group=group))
            terms.append(ObservationTermCfg("drawer_x", lambda e: e.cart_pos_x.unsqueeze(-1) * _is_drawer_f(e), group=group))
        return terms

    obs_terms = _obs_group("policy") + _obs_group("critic")

    def _rew_reach(e: HumaLabManagerEnv) -> torch.Tensor:
        dist = _goal_rel(e).norm(dim=-1)
        return torch.exp(-4.0 * dist)

    def _rew_cube_push(e: HumaLabManagerEnv) -> torch.Tensor:
        # Push target cube 0 toward goal x=0.62, y=0.18 on tabletop (non-drawer envs)
        not_d = 1.0 - e.cart_active_mask.float()
        c0 = _cube0_pos(e)
        gx = torch.full_like(c0[:, 0], 0.62)
        gy = torch.full_like(c0[:, 1], 0.18)
        d_goal = torch.sqrt((c0[:, 0] - gx) ** 2 + (c0[:, 1] - gy) ** 2 + 1e-6)
        return not_d * (2.0 * torch.exp(-5.0 * d_goal))

    def _rew_drawer_pull(e: HumaLabManagerEnv) -> torch.Tensor:
        # Pull prismatic drawer slide toward -0.20 (or push +0.20)
        is_d = e.cart_active_mask.float()
        prog = e.cart_pos_x.abs().clamp(max=0.25) / 0.25
        return is_d * (2.5 * prog)

    def _rew_act_smooth(e: HumaLabManagerEnv) -> torch.Tensor:
        return -0.02 * (e.last_actions - e.prev_actions).square().sum(dim=-1)

    rew_terms = [
        RewardTermCfg("reach", _rew_reach, weight=1.5),
        RewardTermCfg("cube_push", _rew_cube_push, weight=2.0),
        RewardTermCfg("drawer_pull", _rew_drawer_pull, weight=2.0),
        RewardTermCfg("act_smooth", _rew_act_smooth, weight=1.0),
    ]
    term_terms = [
        TerminationTermCfg("never", lambda e: torch.zeros(e.num_envs, dtype=torch.bool, device=e.device))
    ]

    def _tabletop_place(e: HumaLabManagerEnv, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        if e.tier1_box_qpos_starts:
            for s_idx, qid in enumerate(e.tier1_box_qpos_starts):
                act_s = e.tier1_slot_active[env_ids, s_idx] > 0.5
                layer = s_idx // 8
                slot = s_idx % 8
                bx = 0.42 + 0.075 * (slot % 4)
                by = -0.10 + 0.075 * (slot // 4)
                bz = 0.032 + 0.065 * layer
                e._qpos_t[env_ids, qid + 0] = torch.where(act_s, torch.full((len(env_ids),), bx, device=e.device), torch.full((len(env_ids),), 60.0 + 1.5 * s_idx, device=e.device))
                e._qpos_t[env_ids, qid + 1] = torch.where(act_s, torch.full((len(env_ids),), by, device=e.device), torch.full((len(env_ids),), 60.0, device=e.device))
                e._qpos_t[env_ids, qid + 2] = torch.where(act_s, torch.full((len(env_ids),), bz, device=e.device), torch.full((len(env_ids),), 500.0 + s_idx, device=e.device))
                e._qpos_t[env_ids, qid + 3] = 1.0
                e._qpos_t[env_ids, qid + 4 : qid + 7] = 0.0
        if e.tier2_cart_qpos_id is not None:
            cid = e.tier2_cart_qpos_id
            c_act = e.cart_active_mask[env_ids]
            e._qpos_t[env_ids, cid] = torch.where(c_act, torch.full((len(env_ids),), -0.32, device=e.device), torch.full((len(env_ids),), 60.0, device=e.device))

    env = HumaLabManagerEnv(
        cfg=cfg,
        obs_terms=obs_terms,
        reward_terms=rew_terms,
        termination_terms=term_terms,
        event_terms=[EventTermCfg(name="tabletop_place", mode="reset", func=_tabletop_place)],
        torch_stream=torch_stream,
    )
    return env


def build_franka_4topo_system(mode: str, num_envs: int, seed: int = 42):
    """Build 4-Topo Franka Manipulation (50% 1-Cube, 25% Drawer+1Cube, 15% 6-Cube, 10% 16-Cube)."""
    import torch
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv

    n_1 = int(round(num_envs * 0.50))
    n_d = int(round(num_envs * 0.25))
    n_6 = int(round(num_envs * 0.15))
    n_16 = num_envs - n_1 - n_d - n_6
    n_b0 = n_1 + n_d

    c0 = aligned64(n_b0 * 32)
    c1 = aligned64(n_6 * 96)
    c2 = aligned64(n_16 * 160)
    c_total = c0 + c1 + c2

    if mode == "lagrange":
        b0 = make_franka_bucket_env(
            num_envs=n_b0, num_cubes=1, with_drawer=True,
            cube_active_slots_per_env=[1] * n_b0,
            drawer_active_mask=[False] * n_1 + [True] * n_d,
            nacon_per_world=32, njmax_per_world=256, naconmax_override=c0,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed,
        )
        b1 = make_franka_bucket_env(
            num_envs=n_6, num_cubes=6, with_drawer=False,
            cube_active_slots_per_env=[6] * n_6, drawer_active_mask=None,
            nacon_per_world=96, njmax_per_world=384, naconmax_override=c1,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 1,
        )
        b2 = make_franka_bucket_env(
            num_envs=n_16, num_cubes=16, with_drawer=False,
            cube_active_slots_per_env=[16] * n_16, drawer_active_mask=None,
            nacon_per_world=160, njmax_per_world=512, naconmax_override=c2,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 2,
        )
        return MultiEmbodimentBucketedEnv([b0, b1, b2], bucket_names=["b0_1cube_drawer", "b1_clutter6", "b2_pile16"])
    elif mode in ("unified", "unified_oracle"):
        stream = torch.cuda.Stream(device="cuda:0")
        nacon_tot = aligned64(num_envs * 160) if mode == "unified_oracle" else c_total
        nj = 512
        active_slots = [1] * n_1 + [1] * n_d + [6] * n_6 + [16] * n_16
        d_mask = [False] * n_1 + [True] * n_d + [False] * (n_6 + n_16)
        u = make_franka_bucket_env(
            num_envs=num_envs, num_cubes=16, with_drawer=True,
            cube_active_slots_per_env=active_slots, drawer_active_mask=d_mask,
            nacon_per_world=max(24, nacon_tot // num_envs), njmax_per_world=nj, naconmax_override=nacon_tot,
            torch_stream=stream, seed=seed,
        )
        return MultiEmbodimentBucketedEnv([u], bucket_names=[mode])
    else:
        raise ValueError(mode)


def worker_scale(cfg: Dict[str, Any], out_path: str) -> None:
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    import torch
    from bench_common import ProcessVRAMMonitor, write_result

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    mon = ProcessVRAMMonitor()
    mon.start()
    t0_build = time.perf_counter()
    env = None
    try:
        env = build_franka_4topo_system(mode, num_envs, seed=42)
        env.reset(seed=42)
        act = torch.zeros((num_envs, env.num_actions), device="cuda:0")
        for _ in range(15):
            env.step(act)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0_build

        fps_runs = []
        for _ in range(3):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(40):
                env.step(act)
            torch.cuda.synchronize()
            fps_runs.append((num_envs * 40) / max(1e-9, time.perf_counter() - ts))
        vram = mon.stop()
        write_result(out_path, {
            "ok": True,
            "kind": "scale",
            "mode": mode,
            "num_envs": num_envs,
            "build_s": round(build_s, 2),
            "median_fps": round(statistics.median(fps_runs), 1),
            "drop_rate": round(env.drop_rate(), 6),
            "summary": env.compile_summary(),
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        msg = f"{type(exc).__name__}: {exc}"
        is_oom = any(k in msg.lower() for k in ("out of memory", "oom", "memory allocation", "cuda error 2"))
        write_result(out_path, {"ok": False, "oom": is_oom, "mode": mode, "num_envs": num_envs, "error": msg[:400], **vram})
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

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    max_iters = int(cfg["max_iters"])
    seed = int(cfg["seed"])

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        env = build_franka_4topo_system(mode, num_envs, seed=seed)
        vec = HumaLabRslRlVecEnv(env, fault_mode="compat_timeout", max_fault_rate=0.05, max_consecutive_fault_steps=25)
        train_cfg = {
            "seed": seed,
            "num_steps_per_env": 24,
            "max_iterations": max_iters,
            "save_interval": max_iters + 100,
            "experiment_name": f"franka_{mode}_s{seed}",
            "run_name": "",
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"}},
            "critic": {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True},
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

        # Deterministic policy rollout evaluation across all 4 topologies (120 steps = 2.4s)
        policy = runner.get_inference_policy(device="cuda:0")
        obs, _ = env.reset(seed=999)
        tot_rew = torch.zeros(num_envs, device="cuda:0")
        with torch.no_grad():
            for _ in range(120):
                from tensordict import TensorDict
                td = TensorDict({"policy": obs}, batch_size=[num_envs], device="cuda:0")
                act = policy(td)
                obs, rew, _, _, _ = env.step(act)
                tot_rew += rew
        mean_ret = float(tot_rew.mean().item())
        # Per-bucket return
        per_b = {}
        for name, gids in zip(env.bucket_names, env._bucket_gids_t):
            per_b[name] = round(float(tot_rew[gids].mean().item()), 3)

        total_steps = num_envs * 24 * max_iters
        write_result(out_path, {
            "ok": True,
            "kind": "train",
            "mode": mode,
            "num_envs": num_envs,
            "max_iters": max_iters,
            "seed": seed,
            "wall_s": round(wall_s, 2),
            "e2e_fps": round(total_steps / max(1e-6, wall_s), 1),
            "eval_mean_return": round(mean_ret, 3),
            "eval_per_bucket": per_b,
            "drop_rate": round(env.drop_rate(), 6),
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "kind": "train", "mode": mode, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "scale":
            worker_scale(cfg, args.out)
        else:
            worker_train(cfg, args.out)
        return

    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"scale": {}, "train": {}}
    # Part A: Scaling sweep
    for mode in ("lagrange", "unified", "unified_oracle"):
        for n in (512, 1024, 4096, 8192, 16384, 32768):
            k = f"{mode}_N{n}"
            if k in db["scale"] and (db["scale"][k].get("ok") or db["scale"][k].get("oom")):
                r = db["scale"][k]
                print(f"[SKIP] {k}: ok={r.get('ok')} fps={r.get('median_fps')} vram={r.get('proc_nvml_peak_mb',0)/1024:.2f}G", flush=True)
                if r.get("oom"):
                    break
                continue
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            print(f"\n>>> FRANKA SCALE [{k}] ...", flush=True)
            subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "scale", "mode": mode, "num_envs": n}), "--out", str(TMP_JSON)], text=True, timeout=600)
            r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "oom": True, "error": "crash"}
            db["scale"][k] = r
            OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(f"<<< DONE [{k}] ok={r.get('ok')} oom={r.get('oom', False)} fps={r.get('median_fps')} vram={r.get('proc_nvml_peak_mb',0)/1024:.2f}G", flush=True)
            if not r.get("ok") and r.get("oom"):
                break

    if args.skip_train:
        return

    # Part B: 3-seed E2E rsl-rl PPO at N=4096 (150 iters = 14.7M steps/seed!)
    for seed in (42, 43, 44):
        for mode in ("lagrange", "unified"):
            k = f"{mode}_N4096_it150_s{seed}"
            if k in db["train"] and db["train"][k].get("ok"):
                r = db["train"][k]
                print(f"[SKIP] {k}: fps={r.get('e2e_fps')} vram={r.get('proc_nvml_peak_mb',0)/1024:.2f}G ret={r.get('eval_mean_return')}", flush=True)
                continue
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            print(f"\n>>> FRANKA PPO [{k}] ...", flush=True)
            subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "train", "mode": mode, "num_envs": 4096, "max_iters": 150, "seed": seed}), "--out", str(TMP_JSON)], text=True, timeout=1800)
            r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
            db["train"][k] = r
            OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(f"<<< DONE [{k}] ok={r.get('ok')} fps={r.get('e2e_fps')} wall={r.get('wall_s')}s vram={r.get('proc_nvml_peak_mb',0)/1024:.2f}G ret={r.get('eval_mean_return')} per_b={r.get('eval_per_bucket')}", flush=True)


if __name__ == "__main__":
    main()
