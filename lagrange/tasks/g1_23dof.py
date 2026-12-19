"""Deployment-Ready Unitree G1 23-DoF EDU Locomotion Tasks (Pure-Proprioceptive Actor + Privileged Critic).

Directly matches the `unitree_rl_mjlab` C++ controller `deploy.yaml` observation contract:
  Actor (80-D with gait_phase, or 78-D without — ZERO privileged height-scan / cart channels!):
    - base_ang_vel       [3]  (scale=1.0)
    - projected_gravity  [3]  (scale=1.0)
    - velocity_commands  [3]  (scale=1.0; 15% zero-command calm standing)
    - gait_phase         [2]  (period=0.6s; [sin(2pi*phi), cos(2pi*phi)], zeroed when ||cmd|| < 0.1)
    - joint_pos_rel      [23] (q - default_q; FixStand default pose)
    - joint_vel_rel      [23] (dq, scale=1.0)
    - last_action        [23] (raw last network output)

  Critic (104-D asymmetric privileged):
    - Full clean actor obs [80] + base_lin_vel_b [3] + terrain height_scan [15] + foot contact forces [6]

Registered built-in tasks:
  - `g1-23dof-flat`  : Pure-proprioceptive flat-ground baseline (identical DR & obs contract)
  - `g1-23dof-3topo` : Deployment-oriented 3-Topo (50% Flat / 25% Rough / 25% 12-Box Rubble)
"""

from __future__ import annotations

import gc
import math
from typing import Any, List, Optional

import numpy as np
import torch

from humalab.assets.robots import unitree_g1_23dof_cfg
from humalab.contact.adaptive_budget import calibrate_bucket_contact_budget
from humalab.contact.sensor import ContactSensorCfg, feet_air_time_reward_fn, foot_contact_forces_obs_fn
from humalab.core.actuators import ActuatorSim2RealCfg, ExternalPushCfg
from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.core.capabilities import resolve_backend_and_device
from humalab.core.managers import (
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
    UniformVelocityCommand,
)
from humalab.core.sim_env import HumaLabManagerEnv, ManagerEnvCfg
from humalab.terrain.heightfield import HeightfieldTerrainCfg


def _aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_g1_23dof_bucket_env(
    num_envs: int,
    *,
    terrain_kind: str = "flat",
    num_tier1_box_slots: int = 0,
    rough_amplitude: float = 0.05,
    use_gait_phase: bool = True,
    gait_period_s: float = 0.6,
    enable_deploy_dr: bool = True,
    action_delay_steps: int = 1,
    nacon_per_world: int = 48,
    njmax_per_world: int = 224,
    naconmax_override: Optional[int] = None,
    xml_path: Optional[str] = None,
    device: str = "cuda:0",
    torch_stream: Optional[torch.cuda.Stream] = None,
    seed: int = 42,
) -> HumaLabManagerEnv:
    """Build one homogeneous bucket for deployment-ready Unitree G1 23-DoF EDU."""
    robot = unitree_g1_23dof_cfg(xml_path=xml_path, legs_only=False, use_fixstand_default_pose=True)
    terrain = HeightfieldTerrainCfg(
        kind=str(terrain_kind),
        rough_amplitude=float(rough_amplitude),
        scan_x=(-0.2, 0.0, 0.2, 0.4, 0.6),
        scan_y=(-0.2, 0.0, 0.2),
        seed=int(seed),
    )
    caps = resolve_backend_and_device(device)
    is_gpu = caps.backend == "mjwarp"
    dev = caps.device

    act_dr = (
        ActuatorSim2RealCfg(
            max_delay_steps=max(1, int(action_delay_steps)),
            kp_scale_range=(0.90, 1.10),
            kd_scale_range=(0.90, 1.10),
            joint_offset_range=(-0.015, 0.015),
            coulomb_friction_range=(0.0, 0.25),
        )
        if enable_deploy_dr
        else ActuatorSim2RealCfg()
    )
    push_cfg = ExternalPushCfg(enabled=bool(enable_deploy_dr))
    contact_cfg = ContactSensorCfg(enabled=True, contact_force_threshold=2.0)

    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=int(num_envs),
        episode_length_s=15.0,
        terrain=terrain,
        actuator_sim2real=act_dr,
        push=push_cfg,
        contact_sensor=contact_cfg,
        num_tier1_box_slots=int(num_tier1_box_slots),
        tier1_box_half_size=0.04,
        tier1_box_mass=1.5,
        tier1_box_spawn_prob=1.0,
        with_tier2_cart=False,
        nacon_per_world=int(nacon_per_world),
        njmax_per_world=int(njmax_per_world),
        naconmax_override=naconmax_override,
        inactive_asset_policy="midair",
        use_fused_control_graph=is_gpu,
        use_direct_gpu_reset=is_gpu,
        enable_amp_obs=False,
        compute_pre_reset_obs=False,
        sync_log=False,
        device=device,
        seed=int(seed),
    )

    cmd_mgr = UniformVelocityCommand(
        int(num_envs),
        dev,
        vx_range=(-0.20, 0.90),
        vy_range=(-0.20, 0.20),
        yaw_range=(-0.45, 0.45),
        standing_prob=0.15,
    )

    period = max(float(gait_period_s), 1e-4)

    def _gait_phase_fn(e: HumaLabManagerEnv) -> torch.Tensor:
        # Exact match to unitree_rl_mjlab C++ observations.h:
        #   global_phase = fmod(t / period, 1.0); zeroed when ||cmd|| < 0.1
        phase = torch.remainder(e.episode_length_buf.float() * (float(e.dt) / period), 1.0)
        ang = phase * (2.0 * math.pi)
        gp = torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1)
        cmd_norm = torch.linalg.norm(e.commands, dim=-1, keepdim=True)
        return torch.where(cmd_norm < 0.1, torch.zeros_like(gp), gp)

    def _obs_group(group: str) -> List[ObservationTermCfg]:
        is_pol = group == "policy"
        ang_n = 0.05 if (is_pol and enable_deploy_dr) else 0.0
        grav_n = 0.03 if (is_pol and enable_deploy_dr) else 0.0
        q_n = 0.015 if (is_pol and enable_deploy_dr) else 0.0
        dq_n = 0.15 if (is_pol and enable_deploy_dr) else 0.0

        terms: List[ObservationTermCfg] = [
            ObservationTermCfg("base_ang_vel", lambda e: e.root_ang_vel_b, scale=1.0, noise_std=ang_n, group=group),
            ObservationTermCfg("projected_gravity", lambda e: e.projected_gravity, scale=1.0, noise_std=grav_n, group=group),
            ObservationTermCfg("velocity_commands", lambda e: e.commands, scale=1.0, group=group),
        ]
        if use_gait_phase:
            terms.append(ObservationTermCfg("gait_phase", _gait_phase_fn, scale=1.0, group=group))
        terms.extend([
            ObservationTermCfg("joint_pos_rel", lambda e: e.joint_pos - e.default_joint_pos, scale=1.0, noise_std=q_n, group=group),
            ObservationTermCfg("joint_vel_rel", lambda e: e.joint_vel, scale=1.0, noise_std=dq_n, group=group),
            ObservationTermCfg("last_action", lambda e: e.last_actions, scale=1.0, group=group),
        ])

        if group == "critic":
            # Asymmetric privileged critic channels (NEVER fed to deployed actor!)
            terms.append(ObservationTermCfg("critic_lin_vel", lambda e: e.root_lin_vel_b, scale=1.0, group="critic"))
            terms.append(
                ObservationTermCfg(
                    "critic_hscan",
                    lambda e: e.cached_height_scan(add_noise=False),
                    clip=(-1.0, 1.0),
                    group="critic",
                )
            )
            terms.append(
                ObservationTermCfg(
                    "critic_foot_forces",
                    foot_contact_forces_obs_fn(scale=0.005),
                    clip=(-5.0, 5.0),
                    group="critic",
                )
            )
        return terms

    obs_terms = _obs_group("policy") + _obs_group("critic")

    def _is_standing(e: HumaLabManagerEnv) -> torch.Tensor:
        return (torch.linalg.norm(e.commands, dim=-1) < 0.1).float()

    def _rew_track_lin(e: HumaLabManagerEnv) -> torch.Tensor:
        return torch.exp(-torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1) / 0.25)

    def _rew_track_ang(e: HumaLabManagerEnv) -> torch.Tensor:
        return torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.25)

    def _rew_stand_still(e: HumaLabManagerEnv) -> torch.Tensor:
        return -_is_standing(e) * torch.sum((e.joint_pos - e.default_joint_pos) ** 2, dim=-1)

    _feet_air_fn = feet_air_time_reward_fn(threshold=0.32, cmd_threshold=0.10)

    reward_terms = [
        RewardTermCfg("track_lin_vel", _rew_track_lin, weight=2.5),
        RewardTermCfg("track_ang_vel", _rew_track_ang, weight=1.0),
        RewardTermCfg("feet_air_time", _feet_air_fn, weight=0.6),
        RewardTermCfg("stand_still", _rew_stand_still, weight=0.5),
        RewardTermCfg(
            "base_height",
            lambda e: torch.exp(-(((e.root_pos[:, 2] - e.terrain_height_at_root()) - 0.76) ** 2) / 0.04),
            weight=1.0,
        ),
        RewardTermCfg("flat_orient", lambda e: -torch.sum(e.projected_gravity[:, :2] ** 2, dim=-1), weight=2.5),
        RewardTermCfg("lin_vel_z", lambda e: -(e.root_lin_vel_b[:, 2] ** 2), weight=1.0),
        RewardTermCfg("ang_vel_xy", lambda e: -torch.sum(e.root_ang_vel_b[:, :2] ** 2, dim=-1), weight=0.05),
        RewardTermCfg("upper_body_pose", lambda e: -torch.sum((e.joint_pos[:, 12:] - e.default_joint_pos[12:]) ** 2, dim=-1), weight=0.5),
        RewardTermCfg("dof_pose", lambda e: -torch.sum((e.joint_pos - e.default_joint_pos) ** 2, dim=-1), weight=0.06),
        RewardTermCfg("action_rate", lambda e: -torch.sum((e.last_actions - e.prev_actions) ** 2, dim=-1), weight=0.02),
        RewardTermCfg("torques", lambda e: -torch.sum(e.actuators.last_torque ** 2, dim=-1), weight=5e-6),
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
        n_slots = len(e.tier1_box_qpos_starts)
        if n_slots == 0:
            return
        m = int(env_ids.numel())
        hs = float(e.cfg.tier1_box_half_size)
        for s in range(n_slots):
            qs = e.tier1_box_qpos_starts[s]
            vs = e.tier1_box_qvel_starts[s]
            row, col = s // 4, s % 4
            bx = 0.55 + 0.42 * row + (torch.rand(m, device=e.device) - 0.5) * 0.16
            by = -0.50 + 0.34 * col + (torch.rand(m, device=e.device) - 0.5) * 0.14
            bz = (hs + 0.004) + e.height_scanner.sample_footprint_max(bx, by, hs, hs)
            e._qpos_t[env_ids, qs] = bx
            e._qpos_t[env_ids, qs + 1] = by
            e._qpos_t[env_ids, qs + 2] = bz
            e._qpos_t[env_ids, qs + 3] = 1.0
            e._qpos_t[env_ids, qs + 4 : qs + 7] = 0.0
            e._qvel_t[env_ids, vs : vs + 6] = 0.0
            e.tier1_slot_active[env_ids, s] = 1.0

    event_terms = [EventTermCfg("rubble_scatter_reset", "reset", _on_reset)] if num_tier1_box_slots > 0 else []

    env = HumaLabManagerEnv(
        cfg=cfg,
        obs_terms=obs_terms,
        reward_terms=reward_terms,
        termination_terms=term_terms,
        command_manager=cmd_mgr,
        event_terms=event_terms,
        torch_stream=torch_stream,
    )
    return env


def build_g1_23dof_flat_env(
    num_envs: int,
    *,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    use_gait_phase: bool = True,
    enable_deploy_dr: bool = True,
    xml_path: Optional[str] = None,
) -> HumaLabManagerEnv:
    """Build single-bucket Unitree G1 23-DoF flat env with optional Stage-1 GPU contact calibration.

    Note: `g1_23dof.xml` models each foot with 7 capsules (14 total -> 28 flat-ground contacts at reset),
    so the safe floor is `nacon_per_world >= 40` and Stage-1 auto-calibration sizes it cleanly.
    """
    pw, nj = 48, 224
    use_gpu_cal = auto_calibrate and str(device).startswith("cuda") and torch.cuda.is_available()
    if use_gpu_cal:
        probe_n = min(256, max(16, num_envs // 4))
        pe = make_g1_23dof_bucket_env(
            num_envs=probe_n,
            terrain_kind="flat",
            num_tier1_box_slots=0,
            use_gait_phase=use_gait_phase,
            enable_deploy_dr=enable_deploy_dr,
            nacon_per_world=224,
            njmax_per_world=640,
            naconmax_override=_aligned64(probe_n * 224),
            xml_path=xml_path,
            device=device,
            seed=seed,
        )
        cal = calibrate_bucket_contact_budget(
            pe,
            bucket_name="b0_flat",
            probe_steps=30,
            safety_factor=1.35,
            min_nacon_per_world=40,
            min_njmax=192,
            max_nacon_per_world=224,
            max_njmax=640,
            seed=seed,
        )
        pw, nj = int(cal.nacon_per_world), int(cal.njmax)
        del pe
        gc.collect()
        torch.cuda.empty_cache()

    return make_g1_23dof_bucket_env(
        num_envs=num_envs,
        terrain_kind="flat",
        num_tier1_box_slots=0,
        use_gait_phase=use_gait_phase,
        enable_deploy_dr=enable_deploy_dr,
        nacon_per_world=pw,
        njmax_per_world=nj,
        naconmax_override=_aligned64(num_envs * pw),
        xml_path=xml_path,
        device=device,
        seed=seed,
    )


def build_g1_23dof_3topo_env(
    num_envs: int,
    *,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    use_gait_phase: bool = True,
    enable_deploy_dr: bool = True,
    xml_path: Optional[str] = None,
) -> HumaLabBucketedEnv:
    """Build deployment-oriented 3-Topo Unitree G1 23-DoF multi-bucket env (50% Flat / 25% Rough / 25% Rubble)."""
    n_f = max(1, int(round(num_envs * 0.50)))
    n_r = max(1, int(round(num_envs * 0.25))) if num_envs >= 3 else 0
    n_b = max(1, num_envs - n_f - n_r) if num_envs >= 3 else 0
    if n_f + n_r + n_b != num_envs:
        n_f = max(1, num_envs - n_r - n_b)

    bucket_cfgs = [
        ("b0_flat", n_f, dict(terrain_kind="flat", num_tier1_box_slots=0), (48, 224)),
    ]
    if n_r > 0:
        bucket_cfgs.append(("b1_rough", n_r, dict(terrain_kind="rough", num_tier1_box_slots=0), (112, 384)))
    if n_b > 0:
        bucket_cfgs.append(("b2_rubble", n_b, dict(terrain_kind="flat", num_tier1_box_slots=12), (144, 448)))

    budgets: List[tuple[int, int]] = []
    use_gpu_cal = auto_calibrate and str(device).startswith("cuda") and torch.cuda.is_available()
    for b_i, (bname, n_bkt, kw, (def_pw, def_nj)) in enumerate(bucket_cfgs):
        pw, nj = def_pw, def_nj
        if use_gpu_cal:
            probe_n = min(256, max(16, n_bkt // 4))
            pe = make_g1_23dof_bucket_env(
                num_envs=probe_n,
                use_gait_phase=use_gait_phase,
                enable_deploy_dr=enable_deploy_dr,
                nacon_per_world=224,
                njmax_per_world=640,
                naconmax_override=_aligned64(probe_n * 224),
                xml_path=xml_path,
                device=device,
                seed=seed + b_i,
                **kw,
            )
            cal = calibrate_bucket_contact_budget(
                pe,
                bucket_name=bname,
                probe_steps=30,
                safety_factor=1.35,
                min_nacon_per_world=40,
                min_njmax=192,
                max_nacon_per_world=224,
                max_njmax=640,
                seed=seed + b_i,
            )
            pw, nj = int(cal.nacon_per_world), int(cal.njmax)
            del pe
            gc.collect()
            torch.cuda.empty_cache()
        budgets.append((pw, nj))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_envs).tolist()
    specs: List[BucketSpec] = []
    off = 0
    for b_i, ((bname, n_bkt, kw, _), (pw, nj)) in enumerate(zip(bucket_cfgs, budgets)):
        specs.append(
            BucketSpec(
                name=bname,
                num_envs=n_bkt,
                terrain_kind=kw["terrain_kind"],
                num_tier1_box_slots=kw["num_tier1_box_slots"],
                with_tier2_cart=False,
                nacon_per_world=pw,
                njmax_per_world=nj,
                naconmax_override=_aligned64(n_bkt * pw),
                seed=seed + b_i,
                global_env_ids=perm[off : off + n_bkt],
                inactive_asset_policy="midair",
            )
        )
        off += n_bkt

    def _factory(b_idx: int, bspec: BucketSpec, ts: Optional[torch.cuda.Stream]) -> HumaLabManagerEnv:
        return make_g1_23dof_bucket_env(
            num_envs=bspec.num_envs,
            terrain_kind=bspec.terrain_kind,
            num_tier1_box_slots=bspec.num_tier1_box_slots,
            use_gait_phase=use_gait_phase,
            enable_deploy_dr=enable_deploy_dr,
            nacon_per_world=bspec.nacon_per_world,
            njmax_per_world=bspec.njmax_per_world,
            naconmax_override=bspec.naconmax_override,
            xml_path=xml_path,
            device=device,
            torch_stream=ts,
            seed=(bspec.seed if bspec.seed is not None else seed + b_idx),
        )

    return HumaLabBucketedEnv(buckets=specs, device=device, env_factory=_factory)
