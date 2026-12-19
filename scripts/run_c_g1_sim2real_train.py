#!/usr/bin/env python3
"""Route C (Pre-Spring-Festival Hardware Critical Path): Deploy-Hardened Unitree G1 29-DoF 4-Topo Sim2Real Trainer.

Trains a single hardware-ready Unitree G1 29-DoF 4-Topo policy (50% Flat / 20% Rough / 20% Cart / 10% Clutter)
atop Lagrange's K*=3 auto-calibrated multi-bucket GPU runtime with `G1RealOverlayCfg.real_hardware_preset()`:
  - 1-step (20ms at 50Hz) actuator/communication delay (`ActuatorSim2RealCfg.max_delay_steps=1`)
  - ±10% motor strength DR (`kp_scale_range=(0.90, 1.10)`, `kd_scale_range=(0.90, 1.10)`)
  - Joint encoder offset DR (`±0.015 rad`) + Coulomb/viscous joint friction DR
  - Realistic IMU & joint observation noise matching `G1RealOverlayCfg`
  - Periodic external velocity-impulse pushes (`ExternalPushCfg(enabled=True)`)
  - Standing-inclusive velocity commands (`vx in [-0.20, 0.90]`, `standing_prob=0.15`) so ONE policy
    passes BOTH the 1/15 calm-standing bring-up (`cmd_vx=0.0`) and 1/29 walking + 4-Topo showcase!

After training:
  1. Exports self-contained deployment bundle (`policy.pt` TorchScript + `policy_numpy.npz` zero-PyTorch
     + `deploy_spec.json` + `manifest.json` with full SHA256 & `overlay_sha256` lineage).
  2. Runs a strict 6-case CPU MuJoCo 4.1.0 Sim2Sim Stress Matrix (`verify_g1_bundle_sim2sim` with
     `G1SafetyController` in the loop), including zero-cmd standing, nominal walk, `delay=1 + motor=0.90`,
     `delay=1 + motor=1.10`, `delay=1 + motor=0.85 + noise=1.5`, and `delay=2 (40ms) + motor=0.95`.
  3. Runs GPU 4-Topo heterogeneous evaluation (`flat`, `rough`, `cart`, `clutter`).
"""

from __future__ import annotations


import os
import argparse
import gc
import json
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _resolve_g1_xml() -> str:
    for p in (
        REPO_ROOT / "assets/unitree_g1/g1_mocap_29dof.xml",
        Path(os.environ.get("LAGRANGE_ASSET_ROOT", "./assets") + "/unitree_g1/g1_mocap_29dof.xml"),
    ):
        if p.exists():
            return str(p)
    raise FileNotFoundError("Could not find Unitree G1 29-DoF XML (g1_mocap_29dof.xml).")


def make_g1_sim2real_bucket_env(
    *,
    num_envs: int,
    overlay: Any,
    terrain_kind: str = "flat",
    num_tier1_box_slots: int = 0,
    with_tier2_cart: bool = False,
    tier2_cart_active_mask: Optional[List[bool]] = None,
    tier1_active_slots_per_env: Optional[List[int]] = None,
    nacon_per_world: int = 32,
    njmax_per_world: int = 192,
    naconmax_override: Optional[int] = None,
    xml_path: Optional[str] = None,
    device: str = "cuda:0",
    torch_stream: Optional["torch.cuda.Stream"] = None,
    seed: int = 42,
):
    """Build one deploy-hardened G1 4-Topo bucket with `G1RealOverlayCfg` DR, latency, noise, pushes & standing cmds."""
    import torch
    from humalab.assets.robots import unitree_g1_29dof_cfg
    from humalab.core.actuators import ActuatorSim2RealCfg
    from humalab.core.capabilities import resolve_backend_and_device
    from humalab.core.managers import (
        EventTermCfg,
        ObservationTermCfg,
        RewardTermCfg,
        TerminationTermCfg,
        UniformVelocityCommand,
    )
    from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg

    robot = unitree_g1_29dof_cfg(xml_path=xml_path, legs_only=False)
    terrain = HeightfieldTerrainCfg(
        kind=terrain_kind,
        rough_amplitude=0.04,
        scan_x=(-0.2, 0.0, 0.2, 0.4, 0.6),
        scan_y=(-0.2, 0.0, 0.2),
        scan_noise_std=0.015 if overlay.enable_deploy_dr else 0.0,
    )
    act_s2r = ActuatorSim2RealCfg(
        max_delay_steps=int(overlay.action_delay_steps) if overlay.enable_deploy_dr else 0,
        use_torque_speed_envelope=False,
        kp_scale_range=tuple(overlay.motor_strength_range) if overlay.enable_deploy_dr else (1.0, 1.0),
        kd_scale_range=tuple(overlay.motor_strength_range) if overlay.enable_deploy_dr else (1.0, 1.0),
        joint_offset_range=(-0.015, 0.015) if overlay.enable_deploy_dr else (0.0, 0.0),
        coulomb_friction_range=(0.0, 0.35) if overlay.enable_deploy_dr else (0.0, 0.0),
        viscous_damping_range=(0.0, 0.10) if overlay.enable_deploy_dr else (0.0, 0.0),
    )
    push_cfg = ExternalPushCfg(
        enabled=bool(overlay.enable_deploy_dr and overlay.external_push_enabled),
        interval_s=5.0,
        max_lin_vel_xy=0.50,
        max_ang_vel_z=0.35,
    )
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=12.0,
        terrain=terrain,
        actuator_sim2real=act_s2r,
        push=push_cfg,
        num_tier1_box_slots=num_tier1_box_slots,
        with_tier2_cart=with_tier2_cart,
        tier2_cart_active_mask=tier2_cart_active_mask,
        tier1_active_slots_per_env=tier1_active_slots_per_env,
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
    caps = resolve_backend_and_device(device)
    dev = caps.device
    # Standing-inclusive command distribution for 1/15 calm standing + 1/29 walking bring-up
    cmd_mgr = UniformVelocityCommand(
        num_envs,
        dev,
        vx_range=(-0.20, 0.90),
        vy_range=(-0.15, 0.15),
        yaw_range=(-0.40, 0.40),
        standing_prob=0.15,
    )

    cart_goal_x = torch.full((num_envs,), 1.5, dtype=torch.float32, device=dev)
    prev_cart_x = torch.zeros(num_envs, dtype=torch.float32, device=dev)

    def _is_cart_f(e: HumaLabManagerEnv) -> torch.Tensor:
        return e.cart_active_mask.float()

    def _cart_world_x(e: HumaLabManagerEnv) -> torch.Tensor:
        return 1.0 + e.cart_pos_x

    def _cart_rel_x(e: HumaLabManagerEnv) -> torch.Tensor:
        rel = torch.clamp(_cart_world_x(e) - e.root_pos[:, 0], -2.0, 3.0)
        return rel * _is_cart_f(e)

    def _cart_vel_obs(e: HumaLabManagerEnv) -> torch.Tensor:
        return torch.clamp(e.cart_vel_x, -2.0, 2.0) * _is_cart_f(e)

    def _cart_goal_err(e: HumaLabManagerEnv) -> torch.Tensor:
        g = getattr(e, "_cart_goal_x", cart_goal_x)
        err = torch.clamp(g - e.cart_pos_x, -1.0, 3.0)
        return err * _is_cart_f(e)

    def _obs_group(group: str) -> List[ObservationTermCfg]:
        # ObservationManager applies `scale` BEFORE `noise_std`, matching raw sensor noise in sim2sim_verify.py!
        is_pol = (group == "policy") and bool(overlay.enable_deploy_dr)
        ang_n = float(overlay.obs_ang_vel_noise_std) * 0.25 if is_pol else 0.0
        grav_n = float(overlay.obs_gravity_noise_std) if is_pol else 0.0
        q_n = float(overlay.obs_dof_pos_noise_std) if is_pol else 0.0
        dq_n = float(overlay.obs_dof_vel_noise_std) * 0.05 if is_pol else 0.0
        terms = [
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, noise_std=ang_n, group=group),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, noise_std=grav_n, group=group),
            ObservationTermCfg("cmd", lambda e: e.commands, group=group),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, noise_std=q_n, group=group),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, noise_std=dq_n, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
            ObservationTermCfg("hscan", lambda e: e.cached_height_scan(add_noise=(group == "policy" and e._cur_add_noise)), clip=(-1.0, 1.0), group=group),
            ObservationTermCfg("is_cart", _is_cart_f, group=group),
            ObservationTermCfg("cart_rel_x", _cart_rel_x, group=group),
            ObservationTermCfg("cart_vel_x", _cart_vel_obs, group=group),
            ObservationTermCfg("cart_goal_err", _cart_goal_err, group=group),
        ]
        if group == "critic":
            terms.insert(0, ObservationTermCfg("lin_vel", lambda e: e.root_lin_vel_b, scale=0.5, group="critic"))
        return terms

    obs_terms = _obs_group("policy") + _obs_group("critic")

    def _rew_loco_lin(e: HumaLabManagerEnv) -> torch.Tensor:
        not_cart = 1.0 - _is_cart_f(e)
        return not_cart * torch.exp(-torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1) / 0.25)

    def _rew_loco_ang(e: HumaLabManagerEnv) -> torch.Tensor:
        not_cart = 1.0 - _is_cart_f(e)
        return not_cart * torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.25)

    def _rew_stand_still(e: HumaLabManagerEnv) -> torch.Tensor:
        # Reward calm standing posture & zero joint jitter when commanded velocity ~ 0
        not_cart = 1.0 - _is_cart_f(e)
        is_stand = (torch.norm(e.commands, dim=-1) < 0.05).float() * not_cart
        q_err = torch.sum((e.joint_pos - e.default_joint_pos) ** 2, dim=-1)
        v_err = torch.sum(e.root_lin_vel_b[:, :2] ** 2, dim=-1) + 0.25 * (e.root_ang_vel_b[:, 2] ** 2)
        return is_stand * (torch.exp(-2.0 * q_err) * torch.exp(-8.0 * v_err))

    def _rew_cart_approach(e: HumaLabManagerEnv) -> torch.Tensor:
        is_c = _is_cart_f(e)
        dx_err = (_cart_world_x(e) - e.root_pos[:, 0]) - 0.65
        dy_err = e.root_pos[:, 1]
        return is_c * torch.exp(-(dx_err ** 2 + 2.0 * dy_err ** 2) / 0.20)

    def _rew_cart_push_vel(e: HumaLabManagerEnv) -> torch.Tensor:
        is_c = _is_cart_f(e)
        g = getattr(e, "_cart_goal_x", cart_goal_x)
        not_done = (g - e.cart_pos_x > 0.05).float()
        v_push = torch.clamp(e.cart_vel_x, -0.15, 0.85)
        return is_c * not_done * v_push

    def _rew_cart_goal_prog(e: HumaLabManagerEnv) -> torch.Tensor:
        is_c = _is_cart_f(e)
        g = getattr(e, "_cart_goal_x", cart_goal_x)
        err = torch.clamp(g - e.cart_pos_x, min=0.0)
        return is_c * torch.exp(-(err ** 2) / 0.90)

    def _rew_cart_goal_bonus(e: HumaLabManagerEnv) -> torch.Tensor:
        is_c = _is_cart_f(e)
        g = getattr(e, "_cart_goal_x", cart_goal_x)
        reached = (e.cart_pos_x >= (g - 0.15)).float()
        return is_c * reached

    def _rew_upper_pose(e: HumaLabManagerEnv) -> torch.Tensor:
        scale = torch.where(e.cart_active_mask, e._zeros_n + 0.15, e._ones_n)
        return -scale * torch.sum((e.joint_pos[:, 12:] - e.default_joint_pos[12:]) ** 2, dim=-1)

    def _rew_clutter_prog(e: HumaLabManagerEnv) -> torch.Tensor:
        if len(e.tier1_box_qpos_starts) == 0:
            return e._zeros_n
        has_b = (e._tier1_active_slots_t > 0).float() if e._tier1_active_slots_t is not None else e._ones_n
        # Only reward forward clutter traversal when moving forward
        fwd_cmd = (e.commands[:, 0] > 0.1).float()
        return has_b * fwd_cmd * torch.clamp(e.root_lin_vel_b[:, 0], -0.2, 0.9)

    reward_terms = [
        RewardTermCfg("track_lin_vel", _rew_loco_lin, weight=2.5),
        RewardTermCfg("track_ang_vel", _rew_loco_ang, weight=1.0),
        RewardTermCfg("stand_still", _rew_stand_still, weight=1.5),
        RewardTermCfg("clutter_prog", _rew_clutter_prog, weight=1.5),
        RewardTermCfg("cart_approach", _rew_cart_approach, weight=1.5),
        RewardTermCfg("cart_push_vel", _rew_cart_push_vel, weight=4.0),
        RewardTermCfg("cart_goal_prog", _rew_cart_goal_prog, weight=2.5),
        RewardTermCfg("cart_goal_bonus", _rew_cart_goal_bonus, weight=2.0),
        RewardTermCfg("base_height", lambda e: torch.exp(-(((e.root_pos[:, 2] - e.terrain_height_at_root()) - 0.74) ** 2) / 0.04), weight=1.0),
        RewardTermCfg("flat_orient", lambda e: -torch.sum(e.projected_gravity[:, :2] ** 2, dim=-1), weight=2.2),
        RewardTermCfg("lin_vel_z", lambda e: -(e.root_lin_vel_b[:, 2] ** 2), weight=1.0),
        RewardTermCfg("upper_body_pose", _rew_upper_pose, weight=0.45),
        RewardTermCfg("dof_pose", lambda e: -torch.sum((e.joint_pos - e.default_joint_pos) ** 2, dim=-1), weight=0.10),
        # Hardware-friendly smoothness & torque regularization (prevents motor chatter on real G1)
        RewardTermCfg("action_rate", lambda e: -torch.sum((e.last_actions - e.prev_actions) ** 2, dim=-1), weight=0.025),
        RewardTermCfg("torques", lambda e: -torch.sum(e.actuators.last_torque ** 2, dim=-1), weight=1e-5),
        RewardTermCfg("alive", lambda e: e._ones_n, weight=0.8),
    ]
    term_terms = [
        TerminationTermCfg("fallen_orient", lambda e: e.projected_gravity[:, 2] > -0.5, time_out=False),
        TerminationTermCfg("fallen_height", lambda e: (e.root_pos[:, 2] - e.terrain_height_at_root()) < 0.42, time_out=False),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]

    def _on_reset(e: HumaLabManagerEnv, env_ids: Optional[torch.Tensor]) -> None:
        if env_ids is None or env_ids.numel() == 0:
            return
        m = int(env_ids.numel())
        g = getattr(e, "_cart_goal_x", cart_goal_x)
        g[env_ids] = 1.2 + torch.rand(m, device=e.device) * 0.8
        if e.tier2_cart_qpos_id is not None:
            c_act = e.cart_active_mask[env_ids]
            e._qpos_t[env_ids, e.tier2_cart_qpos_id] = torch.where(
                c_act, torch.full((m,), -0.22, device=e.device), torch.full((m,), 50.0, device=e.device),
            )
            if e.tier2_cart_qvel_id is not None:
                e._qvel_t[env_ids, e.tier2_cart_qvel_id] = 0.0
            e._qpos_t[env_ids, e.root_qpos_adr + 1] = torch.where(
                c_act, (torch.rand(m, device=e.device) - 0.5) * 0.12, e._qpos_t[env_ids, e.root_qpos_adr + 1],
            )
            e.command_manager.commands[env_ids, 0] = torch.where(c_act, torch.full((m,), 0.7, device=e.device), e.command_manager.commands[env_ids, 0])
            e.command_manager.commands[env_ids, 1] = torch.where(c_act, torch.zeros(m, device=e.device), e.command_manager.commands[env_ids, 1])
            e.command_manager.commands[env_ids, 2] = torch.where(c_act, torch.zeros(m, device=e.device), e.command_manager.commands[env_ids, 2])

        n_slots = len(e.tier1_box_qpos_starts)
        if n_slots > 0:
            has_boxes = (e._tier1_active_slots_t[env_ids] > 0) if e._tier1_active_slots_t is not None else torch.ones(m, dtype=torch.bool, device=e.device)
            is_rubble = torch.rand(m, device=e.device) < 0.40
            for s in range(n_slots):
                qs = e.tier1_box_qpos_starts[s]
                vs = e.tier1_box_qvel_starts[s]
                slot_on = has_boxes & ((e._tier1_active_slots_t[env_ids] > s) if e._tier1_active_slots_t is not None else True)
                e.tier1_slot_active[env_ids, s] = slot_on.float()
                r_c, c_c = s // 4, s % 4
                lx = 0.70 + 0.44 * r_c + (torch.rand(m, device=e.device) - 0.5) * 0.14
                ly = -0.60 + 0.40 * c_c + (torch.rand(m, device=e.device) - 0.5) * 0.14
                lz = torch.full((m,), 0.17, device=e.device)
                layer = 0 if s < 8 else 1
                idx = s if layer == 0 else (s - 8)
                r_r = idx // 4 if layer == 0 else 0
                c_r = idx % 4
                rx = 0.65 + 0.34 * r_r + (0.17 if layer == 1 else 0.0) + (torch.rand(m, device=e.device) - 0.5) * 0.06
                ry = -0.52 + 0.35 * c_r + (torch.rand(m, device=e.device) - 0.5) * 0.06
                rz = torch.full((m,), 0.17 + 0.33 * layer, device=e.device)
                bx = torch.where(is_rubble, rx, lx)
                by = torch.where(is_rubble, ry, ly)
                bz = torch.where(is_rubble, rz, lz) + 0.01 + e.height_scanner.sample_footprint_max(bx, by, 0.16, 0.16)
                e._qpos_t[env_ids, qs] = torch.where(slot_on, bx, torch.full((m,), 60.0 + 1.5 * s, device=e.device))
                e._qpos_t[env_ids, qs + 1] = torch.where(slot_on, by, torch.full((m,), 60.0, device=e.device))
                e._qpos_t[env_ids, qs + 2] = torch.where(slot_on, bz, torch.full((m,), 500.0, device=e.device))
                e._qpos_t[env_ids, qs + 3] = 1.0
                e._qpos_t[env_ids, qs + 4 : qs + 7] = 0.0
                e._qvel_t[env_ids, vs : vs + 6] = 0.0

    event_terms = [EventTermCfg("interactive_reset", "reset", _on_reset)]
    env = HumaLabManagerEnv(
        cfg, obs_terms, reward_terms, term_terms,
        command_manager=cmd_mgr, event_terms=event_terms, torch_stream=torch_stream,
    )
    env._cart_goal_x = cart_goal_x
    env._prev_cart_x = prev_cart_x
    env.reset(seed=seed)
    return env


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bundle-dir", type=str, default="./outputs/runs/exported_g1_4topo_real_hardened")
    ap.add_argument("--ckpt-path", type=str, default="./outputs/runs/checkpoints_c_sim2real/g1_4topo_real_hardened_s42.pt")
    ap.add_argument("--result-json", type=str, default="./outputs/runs/c_g1_sim2real_hardened_rtx5880.json")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    import numpy as np
    import torch
    from bench_common import ProcessVRAMMonitor
    from hetero_interactive_env import InteractiveEvaluator, aligned64
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
    from humalab.deploy.g1.exporter import export_g1_policy_bundle
    from humalab.deploy.g1.sim2sim_verify import verify_g1_bundle_sim2sim
    from humalab.deploy.g1.spec import G1RealOverlayCfg, build_g1_deploy_spec
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from humalab.eval.metrics import collect_provenance
    from rsl_rl.runners import OnPolicyRunner
    from run_a2_g1_4topo_credible import make_rsl_cfg, run_stage1_calibration
    from tensordict import TensorDict

    xml_path = _resolve_g1_xml()
    overlay = G1RealOverlayCfg.real_hardware_preset()
    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={
            "benchmark": "c_g1_sim2real_hardened",
            "num_envs": args.num_envs,
            "iters": args.iters,
            "seed": args.seed,
            "overlay": asdict(overlay),
            "overlay_sha256": overlay.overlay_sha256(),
        },
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} overlay={overlay.overlay_sha256()}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Stage 1 Auto-Calibration
    cal = run_stage1_calibration(xml_path=xml_path, probe_n=256)
    cb = cal["buckets"]
    pw0, nj0 = int(cb["b0_flat_cart"]["nacon_per_world"]), int(cb["b0_flat_cart"]["njmax"])
    pw1, nj1 = int(cb["b1_rough"]["nacon_per_world"]), int(cb["b1_rough"]["njmax"])
    pw2, nj2 = int(cb["b2_clutter"]["nacon_per_world"]), int(cb["b2_clutter"]["njmax"])
    print(f"[STAGE 1 CAL] b0={pw0}/{nj0} b1={pw1}/{nj1} b2={pw2}/{nj2} ({cal['calibration_wall_s']}s)", flush=True)

    N = int(args.num_envs)
    n_f, n_r, n_c = int(round(N * 0.50)), int(round(N * 0.20)), int(round(N * 0.20))
    n_b = N - n_f - n_r - n_c
    n_b0 = n_f + n_c

    mon = ProcessVRAMMonitor()
    mon.start()
    t_build0 = time.perf_counter()
    shared_stream = torch.cuda.Stream(device="cuda:0")
    b0 = make_g1_sim2real_bucket_env(
        num_envs=n_b0, overlay=overlay, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True,
        tier2_cart_active_mask=[False] * n_f + [True] * n_c,
        nacon_per_world=pw0, njmax_per_world=nj0, naconmax_override=aligned64(n_b0 * pw0),
        xml_path=xml_path, torch_stream=shared_stream, seed=args.seed,
    )
    b1 = make_g1_sim2real_bucket_env(
        num_envs=n_r, overlay=overlay, terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False,
        nacon_per_world=pw1, njmax_per_world=nj1, naconmax_override=aligned64(n_r * pw1),
        xml_path=xml_path, torch_stream=shared_stream, seed=args.seed + 100,
    )
    b2 = make_g1_sim2real_bucket_env(
        num_envs=n_b, overlay=overlay, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
        nacon_per_world=pw2, njmax_per_world=nj2, naconmax_override=aligned64(n_b * pw2),
        xml_path=xml_path, torch_stream=shared_stream, seed=args.seed + 200,
    )
    raw = MultiEmbodimentBucketedEnv(
        [b0, b1, b2],
        bucket_names=["b0_flat_cart", "b1_rough", "b2_clutter"],
        append_bucket_onehot=False,
    )
    guard = MonotonicHighWaterGuard(raw, bucket_names=["b0_flat_cart", "b1_rough", "b2_clutter"], fill_threshold=0.90)
    vec = HumaLabRslRlVecEnv(raw, fault_mode="compat_timeout", max_fault_rate=1.0, max_consecutive_fault_steps=999999)
    rsl_cfg = make_rsl_cfg(args.seed, args.iters)
    rsl_cfg["experiment_name"] = "c_g1_4topo_real_hardened"
    runner = OnPolicyRunner(vec, rsl_cfg, log_dir=None, device="cuda:0")
    build_s = round(time.perf_counter() - t_build0, 2)
    print(f"[BUILD] N={N} K*=3 real_hardware_preset ready in {build_s}s", flush=True)

    train_wall_s = 0.0
    done = 0
    milestones = sorted({m for m in (200, 350, args.iters) if m <= args.iters})
    snaps: List[Any] = []
    while done < args.iters:
        if done < 5:
            chunk = 1
        else:
            next_m = next((m for m in milestones if m > done), args.iters)
            chunk = min(25, next_m - done)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=(done == 0))
        torch.cuda.synchronize()
        train_wall_s += time.perf_counter() - ts
        done += chunk
        evs = guard.check_and_grow_at_rollout_boundary(iteration=done)
        if evs:
            print(f"  [GUARD it={done}] resized: {[(e.bucket_name, e.trigger_reason, e.new_naconmax, e.new_njmax) for e in evs]}", flush=True)
        if done in milestones:
            sd_cpu = {k: v.detach().cpu().clone() for k, v in runner.alg.actor.state_dict().items()}
            snaps.append((done, round(train_wall_s, 2), sd_cpu))
            fps_now = (done * 24 * N) / max(1e-6, train_wall_s)
            print(f"  [CKPT it={done:4d}/{args.iters}] wall={train_wall_s:6.1f}s e2e_fps={fps_now:8.0f}", flush=True)

    vram = mon.stop()
    for e in raw.envs:
        e._flush_gpu_counters()
    ovf_steps = sum(e.overflow_steps for e in raw.envs)
    masked_steps = sum(e.total_masked_env_steps for e in raw.envs)
    tot_steps = args.iters * 24 * N
    e2e_fps = round(tot_steps / max(1e-6, train_wall_s), 1)
    fault_rate_pct = round(100.0 * masked_steps / max(1, tot_steps), 4)
    guard_audit = guard.audit_summary()

    # Save raw training checkpoint
    ckpt_path = Path(args.ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    final_sd = snaps[-1][2]
    torch.save(
        {
            "arm": "g1_4topo_real_hardened",
            "seed": args.seed,
            "N": N,
            "iters": args.iters,
            "obs_dim": 115,
            "act_dim": 29,
            "overlay": asdict(overlay),
            "overlay_sha256": overlay.overlay_sha256(),
            "actor_state_dict": final_sd,
            "rsl_cfg": rsl_cfg,
            "provenance": prov,
        },
        ckpt_path,
    )
    print(f"[SAVED CKPT] {ckpt_path}", flush=True)

    # GPU 4-Topo evaluation across snapshots
    actor_eval = runner.get_inference_policy(device="cuda:0")
    del runner, vec, raw
    gc.collect()
    torch.cuda.empty_cache()

    evaluator = InteractiveEvaluator(xml_path=xml_path, device="cuda:0", seed=777)
    gpu_curve = []
    for it_k, wall_k, sd_k in snaps:
        actor_eval.load_state_dict({k: v.to("cuda:0") for k, v in sd_k.items()})
        ev = evaluator.evaluate(lambda o: actor_eval(TensorDict({"actor": o}, batch_size=[o.shape[0]])))
        gpu_curve.append({"iter": it_k, "wall_s": wall_k, "eval": ev})
        print(
            f"  [GPU 4-TOPO it={it_k}] w_ret={ev['weighted_return']:.2f} surv={ev['weighted_survival_pct']:.1f}% "
            f"cart={ev['cart']['cart_goal_success_pct']:.1f}% clut={ev['clutter']['clutter_traversal_success_pct']:.1f}% "
            f"flat_rmse={ev['flat']['vel_rmse']:.3f} rough_rmse={ev['rough']['vel_rmse']:.3f}",
            flush=True,
        )
    del evaluator, actor_eval
    gc.collect()
    torch.cuda.empty_cache()

    # Export self-contained deployment bundle (TorchScript + zero-PyTorch NumPy + deploy_spec.json + manifest.json)
    spec = build_g1_deploy_spec(xml_path=xml_path, obs_dim=115, overlay=overlay)
    bundle_dir = Path(args.bundle_dir)
    manifest = export_g1_policy_bundle(
        actor_state_dict=final_sd,
        spec=spec,
        out_dir=bundle_dir,
        hidden_dims=[256, 256, 128],
        activation="elu",
        training_metadata={
            "training_git_sha": prov["git_sha"],
            "deployment_git_sha": prov["git_sha"],
            "overlay_sha256": overlay.overlay_sha256(),
            "variant": "g1_real",
            "num_envs": N,
            "iters": args.iters,
            "seed": args.seed,
        },
        checkpoint_path=ckpt_path,
    )
    print(f"[EXPORTED BUNDLE] {bundle_dir} (spec_sha={manifest['spec_sha256']} parity_max_err={manifest.get('max_abs_parity_err_torchscript')})", flush=True)

    # Strict 6-Case Pure-CPU MuJoCo 4.1.0 Sim2Sim Stress Matrix (with G1SafetyController in loop!)
    stress_cases = [
        ("standing_zero_cmd_np", dict(backend="numpy", cmd_vx=0.0, horizon_steps=250, action_delay_steps=1, motor_strength_scale=1.0, sensor_noise_scale=1.0)),
        ("nominal_walk_ts", dict(backend="torchscript", cmd_vx=0.65, horizon_steps=250, action_delay_steps=0, motor_strength_scale=1.0, sensor_noise_scale=0.0)),
        ("hw_target_walk_np_d1_m090", dict(backend="numpy", cmd_vx=0.65, horizon_steps=250, action_delay_steps=1, motor_strength_scale=0.90, sensor_noise_scale=1.0)),
        ("hw_strong_walk_np_d1_m110", dict(backend="numpy", cmd_vx=0.65, horizon_steps=250, action_delay_steps=1, motor_strength_scale=1.10, sensor_noise_scale=1.0)),
        ("hw_weak_noisy_np_d1_m085_n15", dict(backend="numpy", cmd_vx=0.65, horizon_steps=250, action_delay_steps=1, motor_strength_scale=0.85, sensor_noise_scale=1.5)),
        ("hw_double_delay_np_d2_m095", dict(backend="numpy", cmd_vx=0.65, horizon_steps=250, action_delay_steps=2, motor_strength_scale=0.95, sensor_noise_scale=1.0)),
    ]
    sim2sim_matrix: Dict[str, Any] = {}
    for cname, kw in stress_cases:
        res = verify_g1_bundle_sim2sim(bundle_dir, xml_path=xml_path, **kw)
        sim2sim_matrix[cname] = res
        print(
            f"  [SIM2SIM {cname:28s}] alive={res['alive_pct']:5.1f}% fwd={res['forward_m']:+5.2f}m "
            f"cmd_ratio={res['cmd_achievement_ratio']*100:5.1f}% rmse={res['vel_rmse_mps']:.3f} "
            f"max_tau={res['max_torque_ratio_of_nominal']*100:4.1f}% estop={res['estop_tripped']}",
            flush=True,
        )

    out_obj = {
        "ok": True,
        "provenance": prov,
        "stage1_calibration": cal,
        "train": {
            "N": N,
            "iters": args.iters,
            "seed": args.seed,
            "build_s": build_s,
            "train_wall_s": round(train_wall_s, 2),
            "e2e_fps": e2e_fps,
            "overflow_steps": int(ovf_steps),
            "fault_rate_pct": fault_rate_pct,
            "guard_audit": guard_audit,
            **vram,
        },
        "ckpt_path": str(ckpt_path),
        "bundle_dir": str(bundle_dir),
        "export_manifest": manifest,
        "gpu_4topo_curve": gpu_curve,
        "sim2sim_stress_matrix": sim2sim_matrix,
    }
    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full Route C report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
