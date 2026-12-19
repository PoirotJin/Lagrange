"""Self-contained Franka Panda 9-DoF 4-Topology Variable-Object-Count Manipulation Task.

Migrated cleanly into `lagrange.tasks` (zero `scripts/` dependency):
  50% 1-Cube / 25% Articulated Drawer + 1 Cube / 15% 6-Cube Clutter / 10% 16-Cube Pile.
Works seamlessly on both GPU (MJWarp 4.1) and CPU (MuJoCo) devices.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional

import mujoco
import torch

from humalab.assets.paths import BUILTIN_ASSET_CATALOG, resolve_asset_xml
from humalab.assets.robots import franka_panda_cfg
from humalab.contact.adaptive_budget import calibrate_bucket_contact_budget
from humalab.core.actuators import ActuatorSim2RealCfg
from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
from humalab.core.capabilities import resolve_backend_and_device
from humalab.core.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
from humalab.terrain import HeightfieldTerrainCfg


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_franka_bucket_env(
    *,
    num_envs: int,
    num_cubes: int,
    with_drawer: bool,
    cube_active_slots_per_env: Optional[List[int]],
    drawer_active_mask: Optional[List[bool]],
    nacon_per_world: int = 64,
    njmax_per_world: int = 384,
    naconmax_override: Optional[int] = None,
    xml_path: Optional[str] = None,
    device: str = "cuda:0",
    torch_stream: Optional[torch.cuda.Stream] = None,
    seed: int = 42,
) -> HumaLabManagerEnv:
    """Build one homogeneous or coalesced bucket of the Franka 4-Topo manipulation task."""
    caps = resolve_backend_and_device(device)
    is_gpu = caps.backend == "mjwarp"
    resolved_xml = resolve_asset_xml(BUILTIN_ASSET_CATALOG["franka_panda"], explicit_path=xml_path)
    robot = franka_panda_cfg(xml_path=resolved_xml)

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
        naconmax_override=naconmax_override if naconmax_override is not None else aligned64(num_envs * nacon_per_world),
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

    def _obs_group(group: str) -> List[ObservationTermCfg]:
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
        return torch.exp(-4.0 * _goal_rel(e).norm(dim=-1))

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
        TerminationTermCfg("never", lambda e: torch.zeros(e.num_envs, dtype=torch.bool, device=e.device)),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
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


def run_franka_stage1_calibration(
    seed: int = 42,
    probe_n: int = 256,
    device: str = "cuda:0",
    xml_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Stage 1 dynamic P99.9 auto-calibration on small probe buckets (safety_factor=1.30)."""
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
            xml_path=xml_path,
            device=device,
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
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"calibration_wall_s": round(time.perf_counter() - t0, 2), "probe_n": probe_n, "buckets": budgets}


def build_franka_4topo_system(
    mode: str = "lagrange_autocal",
    num_envs: int = 4096,
    seed: int = 42,
    device: str = "cuda:0",
    cal_budgets: Optional[Dict[str, Any]] = None,
    xml_path: Optional[str] = None,
) -> MultiEmbodimentBucketedEnv:
    """Build 4-Topo Franka Manipulation (50% 1-Cube, 25% Drawer+1Cube, 15% 6-Cube, 10% 16-Cube)."""
    caps = resolve_backend_and_device(device)
    is_gpu = caps.backend == "mjwarp"

    def _stream() -> Optional[torch.cuda.Stream]:
        return torch.cuda.Stream(device=caps.device) if is_gpu else None

    n_1 = max(1, int(round(num_envs * 0.50)))
    n_d = max(1, int(round(num_envs * 0.25))) if num_envs >= 4 else 0
    n_6 = max(1, int(round(num_envs * 0.15))) if num_envs >= 4 else 0
    n_16 = max(1, num_envs - n_1 - n_d - n_6) if num_envs >= 4 else 0
    if n_1 + n_d + n_6 + n_16 != num_envs:
        n_1 = max(1, num_envs - n_d - n_6 - n_16)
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
    c1_auto = aligned64(max(1, n_6) * pw1)
    c2_auto = aligned64(max(1, n_16) * pw2)
    c_total_auto = c0_auto + c1_auto + c2_auto

    c0_fix = aligned64(n_b0 * 32)
    c1_fix = aligned64(max(1, n_6) * 96)
    c2_fix = aligned64(max(1, n_16) * 160)

    if mode in ("lagrange_autocal", "lagrange_fixed"):
        use_auto = mode == "lagrange_autocal"
        envs = []
        names = []
        envs.append(
            make_franka_bucket_env(
                num_envs=n_b0,
                num_cubes=1,
                with_drawer=True,
                cube_active_slots_per_env=[1] * n_b0,
                drawer_active_mask=[False] * n_1 + [True] * n_d,
                nacon_per_world=pw0 if use_auto else 32,
                njmax_per_world=nj0 if use_auto else 256,
                naconmax_override=c0_auto if use_auto else c0_fix,
                xml_path=xml_path,
                device=device,
                torch_stream=_stream(),
                seed=seed,
            )
        )
        names.append("b0_1cube_drawer")
        if n_6 > 0:
            envs.append(
                make_franka_bucket_env(
                    num_envs=n_6,
                    num_cubes=6,
                    with_drawer=False,
                    cube_active_slots_per_env=[6] * n_6,
                    drawer_active_mask=None,
                    nacon_per_world=pw1 if use_auto else 96,
                    njmax_per_world=nj1 if use_auto else 384,
                    naconmax_override=c1_auto if use_auto else c1_fix,
                    xml_path=xml_path,
                    device=device,
                    torch_stream=_stream(),
                    seed=seed + 1,
                )
            )
            names.append("b1_clutter6")
        if n_16 > 0:
            envs.append(
                make_franka_bucket_env(
                    num_envs=n_16,
                    num_cubes=16,
                    with_drawer=False,
                    cube_active_slots_per_env=[16] * n_16,
                    drawer_active_mask=None,
                    nacon_per_world=pw2 if use_auto else 160,
                    njmax_per_world=nj2 if use_auto else 512,
                    naconmax_override=c2_auto if use_auto else c2_fix,
                    xml_path=xml_path,
                    device=device,
                    torch_stream=_stream(),
                    seed=seed + 2,
                )
            )
            names.append("b2_pile16")
        return MultiEmbodimentBucketedEnv(envs, bucket_names=names, append_bucket_onehot=False)

    if mode in ("unified_matched", "unified_oracle"):
        nacon_tot = aligned64(num_envs * 160) if mode == "unified_oracle" else c_total_auto
        nj = max(nj0, nj1, nj2) if mode == "unified_matched" else 512
        active_slots = [1] * n_1 + [1] * n_d + [6] * n_6 + [16] * n_16
        d_mask = [False] * n_1 + [True] * n_d + [False] * (n_6 + n_16)
        u = make_franka_bucket_env(
            num_envs=num_envs,
            num_cubes=16,
            with_drawer=True,
            cube_active_slots_per_env=active_slots,
            drawer_active_mask=d_mask,
            nacon_per_world=max(16, nacon_tot // max(1, num_envs)),
            njmax_per_world=nj,
            naconmax_override=nacon_tot,
            xml_path=xml_path,
            device=device,
            torch_stream=_stream(),
            seed=seed,
        )
        return MultiEmbodimentBucketedEnv([u], bucket_names=[mode], append_bucket_onehot=False)

    raise ValueError(f"Unsupported Franka 4-Topo mode: {mode!r}")
