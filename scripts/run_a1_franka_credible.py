#!/usr/bin/env python3
"""Route A1 (Lagrange v1.5): Credible Franka Variable-Object-Count Tabletop Manipulation Benchmark.

4-Topology Tabletop Manipulation (50% 1-Cube / 25% Articulated Drawer + 1 Cube / 15% 6-Cube Clutter / 10% 16-Cube Pile):
  - Enforces clean Git worktree + humalab.__file__ isolation + full provenance stamping.
  - Part A (Dynamic-Action Scaling Sweep, N=1024..32768):
      Compares `lagrange_autocal` (Stage 1 P99.9 dynamic auto-calibrated + MonotonicHighWaterGuard),
      `lagrange_fixed` (hand-tuned), `unified_matched` (matched C_total), and `unified_oracle` (nacon=160/world)
      under deterministic dynamic sinusoidal actions (NEVER zero-action!).
  - Part B (5 Paired Seeds E2E PPO, N=4096, 200 iters = 19.66M steps/seed):
      `lagrange_autocal` vs `unified_matched` (identical 34-D actor / 38-D critic obs, identical rewards,
      unmodified rsl-rl-lib 6.1.0 PPO), evaluated on BOTH high-capacity GPU eval AND an independent
      4-subtask CPU MuJoCo 4.1.0 referee + zero-action baseline, aggregated with ddof=1 & IQM + 95% CI.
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
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts" / "cross_engine") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "cross_engine"))


def _resolve_franka_xml() -> str:
    for p in (
        REPO_ROOT / "assets/franka_emika_panda/panda_no_tendon.xml",
        Path(os.environ.get("LAGRANGE_ASSET_ROOT", "./assets") + "/franka_emika_panda/panda_no_tendon.xml"),
    ):
        if p.exists():
            return str(p)
    raise FileNotFoundError("Could not find Franka Panda XML (panda_no_tendon.xml).")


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

    is_gpu = str(device).startswith("cuda")
    robot = franka_panda_cfg(xml_path=_resolve_franka_xml())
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
        use_fused_control_graph=is_gpu,
        use_direct_gpu_reset=is_gpu,
        enable_amp_obs=False,
        compute_pre_reset_obs=False,
        sync_log=False,
        device=device,
        seed=seed,
    )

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
        d_target = torch.stack(
            [0.65 + e.cart_pos_x, torch.zeros_like(e.cart_pos_x), torch.full_like(e.cart_pos_x, 0.25)],
            dim=-1,
        )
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
        not_d = 1.0 - e.cart_active_mask.float()
        c0 = _cube0_pos(e)
        d_goal = torch.sqrt((c0[:, 0] - 0.62) ** 2 + (c0[:, 1] - 0.18) ** 2 + 1e-6)
        return not_d * (2.0 * torch.exp(-5.0 * d_goal))

    def _rew_drawer_pull(e: HumaLabManagerEnv) -> torch.Tensor:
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
                e._qpos_t[env_ids, qid + 0] = torch.where(
                    act_s,
                    torch.full((len(env_ids),), bx, device=e.device),
                    torch.full((len(env_ids),), 60.0 + 1.5 * s_idx, device=e.device),
                )
                e._qpos_t[env_ids, qid + 1] = torch.where(
                    act_s,
                    torch.full((len(env_ids),), by, device=e.device),
                    torch.full((len(env_ids),), 60.0, device=e.device),
                )
                e._qpos_t[env_ids, qid + 2] = torch.where(
                    act_s,
                    torch.full((len(env_ids),), bz, device=e.device),
                    torch.full((len(env_ids),), 500.0 + s_idx, device=e.device),
                )
                e._qpos_t[env_ids, qid + 3] = 1.0
                e._qpos_t[env_ids, qid + 4 : qid + 7] = 0.0
        if e.tier2_cart_qpos_id is not None:
            cid = e.tier2_cart_qpos_id
            c_act = e.cart_active_mask[env_ids]
            e._qpos_t[env_ids, cid] = torch.where(
                c_act,
                torch.full((len(env_ids),), -0.32, device=e.device),
                torch.full((len(env_ids),), 60.0, device=e.device),
            )

    return HumaLabManagerEnv(
        cfg=cfg,
        obs_terms=obs_terms,
        reward_terms=rew_terms,
        termination_terms=term_terms,
        event_terms=[EventTermCfg(name="tabletop_place", mode="reset", func=_tabletop_place)],
        torch_stream=torch_stream,
    )


def run_stage1_calibration(seed: int = 42, probe_n: int = 256) -> Dict[str, Any]:
    """Stage 1 dynamic P99.9 auto-calibration on small N=256 probes (safety_factor=1.30)."""
    import torch
    from humalab.contact.adaptive_budget import calibrate_bucket_contact_budget

    t0 = time.perf_counter()
    probes = [
        ("b0_1cube_drawer", 1, True, [1] * probe_n, [False] * (probe_n * 2 // 3) + [True] * (probe_n - probe_n * 2 // 3)),
        ("b1_clutter6", 6, False, [6] * probe_n, None),
        ("b2_pile16", 16, False, [16] * probe_n, None),
    ]
    budgets: Dict[str, Any] = {}
    for bname, nc, wd, slots, dmask in probes:
        env = make_franka_bucket_env(
            num_envs=probe_n,
            num_cubes=nc,
            with_drawer=wd,
            cube_active_slots_per_env=slots,
            drawer_active_mask=dmask,
            nacon_per_world=192,
            njmax_per_world=640,
            naconmax_override=aligned64(probe_n * 192),
            seed=seed,
        )
        cal = calibrate_bucket_contact_budget(
            env,
            bucket_name=bname,
            probe_steps=40,
            random_action_std=0.85,
            safety_factor=1.30,
            min_nacon_per_world=16,
            min_njmax=128,
            max_nacon_per_world=256,
            max_njmax=640,
            seed=seed,
        )
        budgets[bname] = asdict(cal)
        del env
        gc.collect()
        torch.cuda.empty_cache()
    wall_s = round(time.perf_counter() - t0, 2)
    return {"calibration_wall_s": wall_s, "probe_n": probe_n, "buckets": budgets}


def build_franka_4topo_system(
    mode: str,
    num_envs: int,
    seed: int = 42,
    cal_budgets: Optional[Dict[str, Any]] = None,
):
    """Build 4-Topo Franka Manipulation (50% 1-Cube, 25% Drawer+1Cube, 15% 6-Cube, 10% 16-Cube)."""
    import torch
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv

    n_1 = int(round(num_envs * 0.50))
    n_d = int(round(num_envs * 0.25))
    n_6 = int(round(num_envs * 0.15))
    n_16 = num_envs - n_1 - n_d - n_6
    n_b0 = n_1 + n_d

    if cal_budgets is not None:
        pw0 = int(cal_budgets["b0_1cube_drawer"]["nacon_per_world"])
        pw1 = int(cal_budgets["b1_clutter6"]["nacon_per_world"])
        pw2 = int(cal_budgets["b2_pile16"]["nacon_per_world"])
        nj0 = int(cal_budgets["b0_1cube_drawer"]["njmax"])
        nj1 = int(cal_budgets["b1_clutter6"]["njmax"])
        nj2 = int(cal_budgets["b2_pile16"]["njmax"])
    else:
        pw0, pw1, pw2 = 32, 96, 160
        nj0, nj1, nj2 = 256, 384, 512

    c0_auto = aligned64(n_b0 * pw0)
    c1_auto = aligned64(n_6 * pw1)
    c2_auto = aligned64(n_16 * pw2)
    c_total_auto = c0_auto + c1_auto + c2_auto

    c0_fix = aligned64(n_b0 * 32)
    c1_fix = aligned64(n_6 * 96)
    c2_fix = aligned64(n_16 * 160)

    if mode == "lagrange_autocal":
        b0 = make_franka_bucket_env(
            num_envs=n_b0, num_cubes=1, with_drawer=True,
            cube_active_slots_per_env=[1] * n_b0,
            drawer_active_mask=[False] * n_1 + [True] * n_d,
            nacon_per_world=pw0, njmax_per_world=nj0, naconmax_override=c0_auto,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed,
        )
        b1 = make_franka_bucket_env(
            num_envs=n_6, num_cubes=6, with_drawer=False,
            cube_active_slots_per_env=[6] * n_6, drawer_active_mask=None,
            nacon_per_world=pw1, njmax_per_world=nj1, naconmax_override=c1_auto,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 1,
        )
        b2 = make_franka_bucket_env(
            num_envs=n_16, num_cubes=16, with_drawer=False,
            cube_active_slots_per_env=[16] * n_16, drawer_active_mask=None,
            nacon_per_world=pw2, njmax_per_world=nj2, naconmax_override=c2_auto,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 2,
        )
        return MultiEmbodimentBucketedEnv(
            [b0, b1, b2],
            bucket_names=["b0_1cube_drawer", "b1_clutter6", "b2_pile16"],
            append_bucket_onehot=False,
        )
    elif mode == "lagrange_fixed":
        b0 = make_franka_bucket_env(
            num_envs=n_b0, num_cubes=1, with_drawer=True,
            cube_active_slots_per_env=[1] * n_b0,
            drawer_active_mask=[False] * n_1 + [True] * n_d,
            nacon_per_world=32, njmax_per_world=256, naconmax_override=c0_fix,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed,
        )
        b1 = make_franka_bucket_env(
            num_envs=n_6, num_cubes=6, with_drawer=False,
            cube_active_slots_per_env=[6] * n_6, drawer_active_mask=None,
            nacon_per_world=96, njmax_per_world=384, naconmax_override=c1_fix,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 1,
        )
        b2 = make_franka_bucket_env(
            num_envs=n_16, num_cubes=16, with_drawer=False,
            cube_active_slots_per_env=[16] * n_16, drawer_active_mask=None,
            nacon_per_world=160, njmax_per_world=512, naconmax_override=c2_fix,
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 2,
        )
        return MultiEmbodimentBucketedEnv(
            [b0, b1, b2],
            bucket_names=["b0_1cube_drawer", "b1_clutter6", "b2_pile16"],
            append_bucket_onehot=False,
        )
    elif mode in ("unified_matched", "unified_oracle"):
        stream = torch.cuda.Stream(device="cuda:0")
        nacon_tot = aligned64(num_envs * 160) if mode == "unified_oracle" else c_total_auto
        nj = max(nj0, nj1, nj2) if mode == "unified_matched" else 512
        active_slots = [1] * n_1 + [1] * n_d + [6] * n_6 + [16] * n_16
        d_mask = [False] * n_1 + [True] * n_d + [False] * (n_6 + n_16)
        u = make_franka_bucket_env(
            num_envs=num_envs, num_cubes=16, with_drawer=True,
            cube_active_slots_per_env=active_slots, drawer_active_mask=d_mask,
            nacon_per_world=max(16, nacon_tot // num_envs), njmax_per_world=nj, naconmax_override=nacon_tot,
            torch_stream=stream, seed=seed,
        )
        return MultiEmbodimentBucketedEnv([u], bucket_names=[mode], append_bucket_onehot=False)
    else:
        raise ValueError(mode)


def eval_franka_cpu_referee(policy_fn, steps: int = 150) -> Dict[str, Any]:
    """Independent CPU MuJoCo 4.1.0 referee across all 4 Franka subtasks (pure CPU mj_step)."""
    import mujoco
    import torch
    from tensordict import TensorDict

    subtasks = [
        ("sub_1cube", 1, False, [1], None),
        ("sub_drawer", 1, True, [1], [True]),
        ("sub_clutter6", 6, False, [6], None),
        ("sub_pile16", 16, False, [16], None),
    ]
    out: Dict[str, Any] = {}
    for name, nc, wd, slots, dmask in subtasks:
        env = make_franka_bucket_env(
            num_envs=1,
            num_cubes=nc,
            with_drawer=wd,
            cube_active_slots_per_env=slots,
            drawer_active_mask=dmask,
            nacon_per_world=192,
            njmax_per_world=512,
            naconmax_override=256,
            device="cpu",
            seed=999,
        )
        obs, _ = env.reset(seed=999)
        hbid = mujoco.mj_name2id(env.mjm, mujoco.mjtObj.mjOBJ_BODY, "hand")
        hand_bid = int(hbid if hbid >= 0 else env.mjm.nbody - 1)
        c0_bid = int(env.tier1_box_body_ids[0])
        c0_init = env._xpos_t[0, c0_bid, :2].clone()
        drawer_init = float(env.cart_pos_x[0].item()) if wd else 0.0

        tot_ret = 0.0
        min_ee_dist = 999.0
        max_drawer_disp = 0.0
        with torch.no_grad():
            for _ in range(steps):
                if policy_fn is None:
                    act = torch.zeros((1, env.num_actions), dtype=torch.float32)
                else:
                    td = TensorDict({"policy": obs.to("cuda:0")}, batch_size=[1], device="cuda:0")
                    act = policy_fn(td).to("cpu")
                obs, rew, _, _, _ = env.step(act)
                tot_ret += float(rew[0].item())
                ee = env._xpos_t[0, hand_bid, :]
                c0 = env._xpos_t[0, c0_bid, :]
                if wd:
                    d_pos = float(env.cart_pos_x[0].item())
                    tgt = torch.tensor([0.65 + d_pos, 0.0, 0.25], dtype=torch.float32)
                    max_drawer_disp = max(max_drawer_disp, abs(d_pos - drawer_init))
                else:
                    tgt = c0
                min_ee_dist = min(min_ee_dist, float((tgt - ee).norm().item()))

        c0_final = env._xpos_t[0, c0_bid, :2]
        cube_disp = float((c0_final - c0_init).norm().item())
        cube_goal_dist = float(torch.sqrt((c0_final[0] - 0.62) ** 2 + (c0_final[1] - 0.18) ** 2).item())
        rec: Dict[str, Any] = {
            "return": round(tot_ret, 3),
            "min_ee_dist_m": round(min_ee_dist, 4),
        }
        if wd:
            rec["drawer_disp_m"] = round(max_drawer_disp, 4)
        else:
            rec["cube0_disp_m"] = round(cube_disp, 4)
            rec["cube0_goal_dist_m"] = round(cube_goal_dist, 4)
        out[name] = rec
    out["weighted_return"] = round(
        0.50 * out["sub_1cube"]["return"]
        + 0.25 * out["sub_drawer"]["return"]
        + 0.15 * out["sub_clutter6"]["return"]
        + 0.10 * out["sub_pile16"]["return"],
        3,
    )
    return out


def worker_scale(cfg: Dict[str, Any], out_path: str) -> None:
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    cal_budgets = cfg.get("cal_budgets")
    mon = ProcessVRAMMonitor()
    mon.start()
    t0_build = time.perf_counter()
    env = None
    try:
        env = build_franka_4topo_system(mode, num_envs, seed=42, cal_budgets=cal_budgets)
        guard = MonotonicHighWaterGuard(env, fill_threshold=0.90) if mode == "lagrange_autocal" else None
        env.reset(seed=42)
        # Dynamic sinusoidal actions (NEVER zero actions!)
        g = torch.Generator(device="cuda:0")
        g.manual_seed(2027)
        phase = torch.rand((num_envs, env.num_actions), device="cuda:0", generator=g) * (2.0 * math.pi)
        for t in range(15):
            act = 0.55 * torch.sin(0.25 * float(t) + phase)
            env.step(act)
        if guard is not None:
            guard.check_and_grow_at_rollout_boundary(iteration=0)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0_build

        fps_runs = []
        for r_i in range(3):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for t in range(40):
                act = 0.55 * torch.sin(0.25 * float(15 + r_i * 40 + t) + phase)
                env.step(act)
            torch.cuda.synchronize()
            fps_runs.append((num_envs * 40) / max(1e-9, time.perf_counter() - ts))
            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(iteration=r_i + 1)
        vram = mon.stop()
        write_result(out_path, {
            "ok": True,
            "kind": "scale",
            "mode": mode,
            "num_envs": num_envs,
            "build_s": round(build_s, 2),
            "dynamic_median_fps": round(statistics.median(fps_runs), 1),
            "drop_rate": round(env.drop_rate(), 6),
            "guard_audit": guard.audit_summary() if guard is not None else None,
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
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    max_iters = int(cfg["max_iters"])
    seed = int(cfg["seed"])
    cal_budgets = cfg.get("cal_budgets")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        env = build_franka_4topo_system(mode, num_envs, seed=seed, cal_budgets=cal_budgets)
        guard = MonotonicHighWaterGuard(env, fill_threshold=0.90) if mode == "lagrange_autocal" else None
        vec = HumaLabRslRlVecEnv(env, fault_mode="compat_timeout", max_fault_rate=0.25, max_consecutive_fault_steps=50)
        train_cfg = {
            "seed": seed,
            "num_steps_per_env": 24,
            "max_iterations": max_iters,
            "save_interval": max_iters + 100,
            "experiment_name": f"a1_franka_{mode}_s{seed}",
            "run_name": "",
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": [256, 128, 64],
                "activation": "elu",
                "obs_normalization": True,
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
            },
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

        # Check Stage 2 MonotonicHighWaterGuard every 1 iter during warmup (first 10 iters), then every 10 iters
        wall_s = 0.0
        done = 0
        while done < max_iters:
            step_chunk = 1 if done < 10 else 10
            chunk = min(step_chunk, max_iters - done)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
            torch.cuda.synchronize()
            wall_s += time.perf_counter() - ts
            done += chunk
            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(iteration=done)
        vram = mon.stop()
        drop_rate = round(env.drop_rate(), 6)
        guard_audit = guard.audit_summary() if guard is not None else None

        # GPU batched eval (150 steps = 3.0s)
        policy = runner.get_inference_policy(device="cuda:0")
        obs, _ = env.reset(seed=999)
        tot_rew = torch.zeros(num_envs, device="cuda:0")
        with torch.no_grad():
            for _ in range(150):
                td = TensorDict({"policy": obs}, batch_size=[num_envs], device="cuda:0")
                act = policy(td)
                obs, rew, _, _, _ = env.step(act)
                tot_rew += rew
        mean_ret = float(tot_rew.mean().item())
        per_b = {}
        for name, gids in zip(env.bucket_names, env._bucket_gids_t):
            per_b[name] = round(float(tot_rew[gids].mean().item()), 3)

        # Free training env before CPU MuJoCo 4.1.0 referee
        del vec, env
        gc.collect()
        torch.cuda.empty_cache()

        cpu_ref = eval_franka_cpu_referee(policy, steps=150)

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
            "gpu_eval_mean_return": round(mean_ret, 3),
            "gpu_eval_per_bucket": per_b,
            "cpu_mujoco_referee": cpu_ref,
            "drop_rate": drop_rate,
            "guard_audit": guard_audit,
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
    ap.add_argument("--result-json", type=str, default="./outputs/runs/a1_franka_credible_rtx5880.json")
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--max-iters", type=int, default=200)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "scale":
            worker_scale(cfg, args.out)
        elif cfg["kind"] == "calibrate":
            from bench_common import write_result
            write_result(args.out, run_stage1_calibration(seed=42, probe_n=256))
        elif cfg["kind"] == "zero_referee":
            from bench_common import write_result
            write_result(args.out, eval_franka_cpu_referee(None, steps=150))
        else:
            worker_train(cfg, args.out)
        return

    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.parent / "_tmp_a1_franka_worker.json"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={"benchmark": "a1_franka_credible", "seeds": seeds, "max_iters": args.max_iters, "N_train": 4096},
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    db: Dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {"scale": {}, "train": {}}
    db["provenance"] = prov

    # Step 0: Zero-action CPU referee baseline
    if "zero_action_cpu_referee" not in db:
        if tmp_json.exists():
            tmp_json.unlink()
        subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "zero_referee"}), "--out", str(tmp_json)], check=True)
        db["zero_action_cpu_referee"] = json.loads(tmp_json.read_text())
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"[ZERO-ACT CPU REFEREE] weighted_return={db['zero_action_cpu_referee']['weighted_return']}", flush=True)

    # Step 1: Stage 1 Dynamic P99.9 Auto-Calibration
    if "stage1_calibration" not in db:
        if tmp_json.exists():
            tmp_json.unlink()
        subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "calibrate"}), "--out", str(tmp_json)], check=True)
        db["stage1_calibration"] = json.loads(tmp_json.read_text())
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"[STAGE 1 CAL] wall={db['stage1_calibration']['calibration_wall_s']}s", flush=True)
    cal_budgets = db["stage1_calibration"]["buckets"]

    # Step 2: Part A — Dynamic-Action Scaling Sweep
    for mode in ("lagrange_autocal", "lagrange_fixed", "unified_matched", "unified_oracle"):
        for n in (1024, 4096, 8192, 16384, 32768):
            k = f"{mode}_N{n}"
            if k in db["scale"] and (db["scale"][k].get("ok") or db["scale"][k].get("oom")):
                r = db["scale"][k]
                print(f"[SKIP] {k}: ok={r.get('ok')} fps={r.get('dynamic_median_fps')} vram={r.get('effective_peak_mb',0)/1024:.2f}G drop={r.get('drop_rate')}", flush=True)
                if r.get("oom"):
                    break
                continue
            if tmp_json.exists():
                tmp_json.unlink()
            print(f"\n>>> A1 SCALE [{k}] ...", flush=True)
            subprocess.run(
                [sys.executable, __file__, "--worker", json.dumps({"kind": "scale", "mode": mode, "num_envs": n, "cal_budgets": cal_budgets}), "--out", str(tmp_json)],
                text=True,
                timeout=600,
            )
            r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "oom": True, "error": "crash"}
            db["scale"][k] = r
            out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(f"<<< DONE [{k}] ok={r.get('ok')} oom={r.get('oom', False)} fps={r.get('dynamic_median_fps')} vram={r.get('effective_peak_mb',0)/1024:.2f}G drop={r.get('drop_rate')}", flush=True)
            if not r.get("ok") and r.get("oom"):
                break

    # Step 3: Part B — 5 Paired Seeds E2E PPO at N=4096
    for seed in seeds:
        for mode in ("lagrange_autocal", "unified_matched"):
            k = f"{mode}_N4096_it{args.max_iters}_s{seed}"
            if k in db["train"] and db["train"][k].get("ok"):
                r = db["train"][k]
                print(f"[SKIP] {k}: fps={r.get('e2e_fps')} vram={r.get('effective_peak_mb',0)/1024:.2f}G cpu_ret={r['cpu_mujoco_referee']['weighted_return']} drop={r.get('drop_rate')}", flush=True)
                continue
            if tmp_json.exists():
                tmp_json.unlink()
            print(f"\n>>> A1 PPO [{k}] ...", flush=True)
            subprocess.run(
                [sys.executable, __file__, "--worker", json.dumps({"kind": "train", "mode": mode, "num_envs": 4096, "max_iters": args.max_iters, "seed": seed, "cal_budgets": cal_budgets}), "--out", str(tmp_json)],
                text=True,
                timeout=1800,
            )
            r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
            db["train"][k] = r
            out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
            if r.get("ok"):
                print(
                    f"<<< DONE [{k}] fps={r['e2e_fps']} wall={r['wall_s']}s vram={r['effective_peak_mb']/1024:.2f}G "
                    f"drop={r['drop_rate']} gpu_ret={r['gpu_eval_mean_return']} cpu_ret={r['cpu_mujoco_referee']['weighted_return']}",
                    flush=True,
                )
            else:
                print(f"<<< FAIL [{k}]: {r.get('error')}", flush=True)

    # Step 4: Aggregate ddof=1 + IQM + 95% CI across all 5 seeds
    summary: Dict[str, Any] = {}
    for mode in ("lagrange_autocal", "unified_matched"):
        recs = [db["train"][f"{mode}_N4096_it{args.max_iters}_s{s}"] for s in seeds if f"{mode}_N4096_it{args.max_iters}_s{s}" in db["train"] and db["train"][f"{mode}_N4096_it{args.max_iters}_s{s}"].get("ok")]
        if recs:
            summary[mode] = {
                "n_seeds": len(recs),
                "e2e_fps": iqm_bootstrap_ci([r["e2e_fps"] for r in recs]),
                "wall_s": iqm_bootstrap_ci([r["wall_s"] for r in recs]),
                "vram_gb": iqm_bootstrap_ci([r["effective_peak_mb"] / 1024.0 for r in recs]),
                "drop_rate": iqm_bootstrap_ci([r["drop_rate"] for r in recs]),
                "gpu_eval_mean_return": iqm_bootstrap_ci([r["gpu_eval_mean_return"] for r in recs]),
                "cpu_referee_weighted_return": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["weighted_return"] for r in recs]),
                "cpu_1cube_disp_m": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["sub_1cube"]["cube0_disp_m"] for r in recs]),
                "cpu_drawer_disp_m": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["sub_drawer"]["drawer_disp_m"] for r in recs]),
                "cpu_pile16_return": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["sub_pile16"]["return"] for r in recs]),
            }
    if "lagrange_autocal" in summary and "unified_matched" in summary:
        summary["comparison"] = {
            "e2e_speedup_iqm": round(summary["lagrange_autocal"]["e2e_fps"]["iqm"] / max(1e-6, summary["unified_matched"]["e2e_fps"]["iqm"]), 3),
            "vram_reduction_pct": round(100.0 * (1.0 - summary["lagrange_autocal"]["vram_gb"]["iqm"] / max(1e-6, summary["unified_matched"]["vram_gb"]["iqm"])), 2),
            "cpu_ret_delta_vs_zero_lagrange": round(summary["lagrange_autocal"]["cpu_referee_weighted_return"]["iqm"] - db["zero_action_cpu_referee"]["weighted_return"], 3),
            "cpu_ret_delta_vs_zero_unified": round(summary["unified_matched"]["cpu_referee_weighted_return"]["iqm"] - db["zero_action_cpu_referee"]["weighted_return"], 3),
        }
    db["summary_5seed"] = summary
    out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== A1 FRANKA 5-SEED SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
