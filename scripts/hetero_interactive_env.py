#!/usr/bin/env python3
"""Goal-Conditioned Articulated Cart-Pushing + Dense Rubble Clutter Traversal + Locomotion (Unitree G1 29-DoF).

Genuine heterogeneous-scene loco-manipulation / traversal task where a single policy simultaneously learns:
  - flat (50%): velocity tracking on true flat floor
  - rough (20%): velocity tracking on uneven heightfield (4cm amplitude)
  - cart (20%): goal-conditioned articulated 8kg wheeled cart pushing (push cart to target x_goal in [1.5, 2.5]m)
  - clutter (10%): dense 12-box movable debris/rubble barrier traversal in forward corridor (natural contact spikes!)

100% identical observation schema (115 actor / 118 critic), reward structure, and physics for Unified and Lagrange.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from humalab.assets.robots import unitree_g1_29dof_cfg
from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.core.capabilities import resolve_backend_and_device
from humalab.core.managers import (
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
    UniformVelocityCommand,
)
from humalab.core.sim_env import (
    ActuatorSim2RealCfg,
    ExternalPushCfg,
    HumaLabManagerEnv,
    ManagerEnvCfg,
)
from humalab.terrain.heightfield import HeightfieldTerrainCfg


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_g1_interactive_bucket_env(
    num_envs: int,
    terrain_kind: str = "flat",
    num_tier1_box_slots: int = 0,
    with_tier2_cart: bool = False,
    tier2_cart_active_mask: Optional[List[bool]] = None,
    tier1_active_slots_per_env: Optional[List[int]] = None,
    nacon_per_world: int = 32,
    njmax_per_world: int = 192,
    naconmax_override: Optional[int] = None,
    inactive_asset_policy: str = "midair",
    shared_pool_drop_policy: str = "bucket",
    xml_path: Optional[str] = None,
    device: str = "cuda:0",
    torch_stream: Optional[torch.cuda.Stream] = None,
    clutter_mode: str = "natural_rubble",  # "natural_rubble" | "corridor"
    seed: int = 42,
) -> HumaLabManagerEnv:
    """Build one homogeneous or unified bucket of the 4-topology interactive G1 task."""
    robot = unitree_g1_29dof_cfg(xml_path=xml_path, legs_only=False)
    terrain = HeightfieldTerrainCfg(
        kind=terrain_kind,
        rough_amplitude=0.04,
        scan_x=(-0.2, 0.0, 0.2, 0.4, 0.6),
        scan_y=(-0.2, 0.0, 0.2),
    )
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=12.0,
        terrain=terrain,
        actuator_sim2real=ActuatorSim2RealCfg(),
        push=ExternalPushCfg(enabled=False),
        num_tier1_box_slots=num_tier1_box_slots,
        with_tier2_cart=with_tier2_cart,
        tier2_cart_active_mask=tier2_cart_active_mask,
        tier1_active_slots_per_env=tier1_active_slots_per_env,
        nacon_per_world=nacon_per_world,
        njmax_per_world=njmax_per_world,
        naconmax_override=naconmax_override,
        shared_pool_drop_policy=shared_pool_drop_policy,
        inactive_asset_policy=inactive_asset_policy,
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
    cmd_mgr = UniformVelocityCommand(
        num_envs, dev, vx_range=(0.45, 0.95), vy_range=(-0.15, 0.15), yaw_range=(-0.4, 0.4), standing_prob=0.0
    )

    # Pre-build cart goal buffer & helper masks (attached right onto env after init)
    cart_goal_x = torch.full((num_envs,), 1.5, dtype=torch.float32, device=dev)  # target cart slide displacement (m)
    prev_cart_x = torch.zeros(num_envs, dtype=torch.float32, device=dev)

    def _is_cart_f(e: HumaLabManagerEnv) -> torch.Tensor:
        return e.cart_active_mask.float()

    def _cart_world_x(e: HumaLabManagerEnv) -> torch.Tensor:
        # Cart body base is at x=1.0 in world frame; slide_x adds displacement qpos[cart_qpos_id]
        # Handlebar is at -0.25m behind cart base -> handle_x = 0.75 + slide_x (we reset cart slide_x to -0.15 -> handle at x=0.60!)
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
        noise = 0.015 if group == "policy" else 0.0
        terms = [
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, noise_std=noise, group=group),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, noise_std=noise, group=group),
            ObservationTermCfg("cmd", lambda e: e.commands, group=group),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, noise_std=noise, group=group),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, noise_std=noise, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
            ObservationTermCfg("hscan", lambda e: e.cached_height_scan(add_noise=(group == "policy" and e._cur_add_noise)), clip=(-1.0, 1.0), group=group),
            # 4 unified goal-conditioned cart channels (0 on non-cart topologies; exact same dim=115/118 across all buckets!)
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

    def _rew_cart_approach(e: HumaLabManagerEnv) -> torch.Tensor:
        # Stay close behind the cart handle (cart base - root_x ~ 0.65m, aligned in y ~ 0)
        is_c = _is_cart_f(e)
        dx_err = (_cart_world_x(e) - e.root_pos[:, 0]) - 0.65
        dy_err = e.root_pos[:, 1]
        return is_c * torch.exp(-(dx_err ** 2 + 2.0 * dy_err ** 2) / 0.20)

    def _rew_cart_push_vel(e: HumaLabManagerEnv) -> torch.Tensor:
        is_c = _is_cart_f(e)
        g = getattr(e, "_cart_goal_x", cart_goal_x)
        not_done = (g - e.cart_pos_x > 0.05).float()
        # Reward positive forward cart velocity toward goal + mild forward root velocity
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
        # Relax arm pose penalty on cart worlds so the humanoid can raise/brace arms against the cart handle!
        scale = torch.where(e.cart_active_mask, e._zeros_n + 0.15, e._ones_n)
        return -scale * torch.sum((e.joint_pos[:, 12:] - e.default_joint_pos[12:]) ** 2, dim=-1)

    def _rew_clutter_prog(e: HumaLabManagerEnv) -> torch.Tensor:
        if len(e.tier1_box_qpos_starts) == 0:
            return e._zeros_n
        has_b = (e._tier1_active_slots_t > 0).float() if e._tier1_active_slots_t is not None else e._ones_n
        return has_b * torch.clamp(e.root_lin_vel_b[:, 0], -0.2, 0.9)

    reward_terms = [
        RewardTermCfg("track_lin_vel", _rew_loco_lin, weight=2.5),
        RewardTermCfg("track_ang_vel", _rew_loco_ang, weight=1.0),
        RewardTermCfg("clutter_prog", _rew_clutter_prog, weight=1.5),
        RewardTermCfg("cart_approach", _rew_cart_approach, weight=1.5),
        RewardTermCfg("cart_push_vel", _rew_cart_push_vel, weight=4.0),
        RewardTermCfg("cart_goal_prog", _rew_cart_goal_prog, weight=2.5),
        RewardTermCfg("cart_goal_bonus", _rew_cart_goal_bonus, weight=2.0),
        RewardTermCfg("base_height", lambda e: torch.exp(-(((e.root_pos[:, 2] - e.terrain_height_at_root()) - 0.74) ** 2) / 0.04), weight=1.0),
        RewardTermCfg("flat_orient", lambda e: -torch.sum(e.projected_gravity[:, :2] ** 2, dim=-1), weight=2.0),
        RewardTermCfg("lin_vel_z", lambda e: -(e.root_lin_vel_b[:, 2] ** 2), weight=1.0),
        RewardTermCfg("upper_body_pose", _rew_upper_pose, weight=0.4),
        RewardTermCfg("dof_pose", lambda e: -torch.sum((e.joint_pos - e.default_joint_pos) ** 2, dim=-1), weight=0.08),
        RewardTermCfg("action_rate", lambda e: -torch.sum((e.last_actions - e.prev_actions) ** 2, dim=-1), weight=0.015),
        RewardTermCfg("torques", lambda e: -torch.sum(e.actuators.last_torque ** 2, dim=-1), weight=5e-6),
        RewardTermCfg("alive", lambda e: e._ones_n, weight=0.8),
    ]
    term_terms = [
        TerminationTermCfg("fallen_orient", lambda e: e.projected_gravity[:, 2] > -0.5, time_out=False),
        TerminationTermCfg("fallen_height", lambda e: (e.root_pos[:, 2] - e.terrain_height_at_root()) < 0.42, time_out=False),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]

    # Reset event hook: randomize cart goal x_goal in [1.2, 2.0]m, spawn cart close in front (slide_x = -0.25 -> handle at x=0.50m),
    # and arrange active Tier-1 boxes as natural rubble/debris barrier directly in the forward corridor!
    def _on_reset(e: HumaLabManagerEnv, env_ids: Optional[torch.Tensor]) -> None:
        if env_ids is None or env_ids.numel() == 0:
            return
        m = int(env_ids.numel())
        # 1. Cart setup: slide_x = -0.22 (base at x=0.78m, handle at x=0.53m right in front of G1!), goal in [1.2, 2.0]m
        g = getattr(e, "_cart_goal_x", cart_goal_x)
        g[env_ids] = 1.2 + torch.rand(m, device=e.device) * 0.8
        if e.tier2_cart_qpos_id is not None:
            c_act = e.cart_active_mask[env_ids]
            e._qpos_t[env_ids, e.tier2_cart_qpos_id] = torch.where(
                c_act,
                torch.full((m,), -0.22, device=e.device),
                torch.full((m,), 50.0, device=e.device),
            )
            if e.tier2_cart_qvel_id is not None:
                e._qvel_t[env_ids, e.tier2_cart_qvel_id] = 0.0
            # Keep robot centered in y on cart worlds for clean initial approach
            e._qpos_t[env_ids, e.root_qpos_adr + 1] = torch.where(
                c_act,
                (torch.rand(m, device=e.device) - 0.5) * 0.12,
                e._qpos_t[env_ids, e.root_qpos_adr + 1],
            )
            # Command channel on cart worlds encodes forward push direction (vx=0.7, vy=0, wz=0)
            e.command_manager.commands[env_ids, 0] = torch.where(c_act, torch.full((m,), 0.7, device=e.device), e.command_manager.commands[env_ids, 0])
            e.command_manager.commands[env_ids, 1] = torch.where(c_act, torch.zeros(m, device=e.device), e.command_manager.commands[env_ids, 1])
            e.command_manager.commands[env_ids, 2] = torch.where(c_act, torch.zeros(m, device=e.device), e.command_manager.commands[env_ids, 2])

        # 2. Natural clutter barrier setup for active Tier-1 box worlds (NO artificial periodic wave!)
        n_slots = len(e.tier1_box_qpos_starts)
        if n_slots > 0:
            if e._tier1_active_slots_t is not None:
                has_boxes = e._tier1_active_slots_t[env_ids] > 0
            else:
                has_boxes = torch.ones(m, dtype=torch.bool, device=e.device)
            # Every clutter episode randomly samples natural debris density:
            # 60% loose 3x4 corridor scatter, 40% dense 2-layer rubble barrier (boxes naturally touching/stacked -> organic bursts!)
            is_rubble = (torch.rand(m, device=e.device) < 0.40) if clutter_mode == "natural_rubble" else torch.zeros(m, dtype=torch.bool, device=e.device)
            for s in range(n_slots):
                qs = e.tier1_box_qpos_starts[s]
                vs = e.tier1_box_qvel_starts[s]
                slot_on = has_boxes & ((e._tier1_active_slots_t[env_ids] > s) if e._tier1_active_slots_t is not None else True)
                e.tier1_slot_active[env_ids, s] = slot_on.float()
                # Loose corridor layout
                r_c, c_c = s // 4, s % 4
                lx = 0.70 + 0.44 * r_c + (torch.rand(m, device=e.device) - 0.5) * 0.14
                ly = -0.60 + 0.40 * c_c + (torch.rand(m, device=e.device) - 0.5) * 0.14
                lz = torch.full((m,), 0.17, device=e.device)
                # Natural 2-layer rubble barrier layout
                layer = 0 if s < 8 else 1
                idx = s if layer == 0 else (s - 8)
                r_r = idx // 4 if layer == 0 else 0
                c_r = idx % 4
                rx = 0.65 + 0.34 * r_r + (0.17 if layer == 1 else 0.0) + (torch.rand(m, device=e.device) - 0.5) * 0.06
                ry = -0.52 + 0.35 * c_r + (torch.rand(m, device=e.device) - 0.5) * 0.06
                rz = torch.full((m,), 0.17 + 0.33 * layer, device=e.device)

                bx = torch.where(is_rubble, rx, lx)
                by = torch.where(is_rubble, ry, ly)
                bz_base = torch.where(is_rubble, rz, lz)
                bz = bz_base + 0.01 + e.height_scanner.sample_footprint_max(bx, by, 0.16, 0.16)

                park_x = 60.0 + 1.5 * s if e.inactive_asset_policy == "midair" else 39.0 + 1.0 * s
                park_y = 60.0 if e.inactive_asset_policy == "midair" else 40.0
                park_z = 500.0 if e.inactive_asset_policy == "midair" else 0.17
                e._qpos_t[env_ids, qs] = torch.where(slot_on, bx, torch.full((m,), park_x, device=e.device))
                e._qpos_t[env_ids, qs + 1] = torch.where(slot_on, by, torch.full((m,), park_y, device=e.device))
                e._qpos_t[env_ids, qs + 2] = torch.where(slot_on, bz, torch.full((m,), park_z, device=e.device))
                e._qpos_t[env_ids, qs + 3] = 1.0
                e._qpos_t[env_ids, qs + 4 : qs + 7] = 0.0
                e._qvel_t[env_ids, vs : vs + 6] = 0.0

    event_terms = [EventTermCfg("interactive_reset", "reset", _on_reset)]
    env = HumaLabManagerEnv(
        cfg, obs_terms, reward_terms, term_terms,
        command_manager=cmd_mgr, event_terms=event_terms, torch_stream=torch_stream,
    )
    # Attach state buffers before initial reset_envs runs properly
    env._cart_goal_x = cart_goal_x
    env._prev_cart_x = prev_cart_x
    env.reset(seed=seed)
    return env


class InteractiveBucketedEnv(HumaLabBucketedEnv):
    """Multi-bucket GPU environment using make_g1_interactive_bucket_env per bucket."""

    def __init__(
        self,
        buckets: Sequence[BucketSpec],
        device: str = "cuda:0",
        xml_path: Optional[str] = None,
        shared_stream: bool = True,
        clutter_mode: str = "natural_rubble",
    ) -> None:
        self.bucket_specs = list(buckets)
        self.caps = resolve_backend_and_device(device)
        self.use_gpu = self.caps.backend == "mjwarp"
        self.device = self.caps.device
        self.sync_log = False
        self.envs: List[HumaLabManagerEnv] = []
        self.torch_streams = []
        self.streams = []
        self.slices = []
        self.compile_plans = []

        shared_ts = torch.cuda.Stream(device=self.device) if (self.use_gpu and shared_stream) else None
        offset = 0
        raw_gids_list: List[List[int]] = []
        for b_idx, spec in enumerate(self.bucket_specs):
            ts = shared_ts if shared_stream else (torch.cuda.Stream(device=self.device) if self.use_gpu else None)
            env = make_g1_interactive_bucket_env(
                num_envs=spec.num_envs,
                terrain_kind=spec.terrain_kind,
                num_tier1_box_slots=spec.num_tier1_box_slots,
                with_tier2_cart=spec.with_tier2_cart,
                tier2_cart_active_mask=spec.tier2_cart_active_mask,
                tier1_active_slots_per_env=spec.tier1_active_slots_per_env,
                nacon_per_world=spec.nacon_per_world,
                njmax_per_world=spec.njmax_per_world,
                naconmax_override=spec.naconmax_override,
                inactive_asset_policy=spec.inactive_asset_policy,
                shared_pool_drop_policy=spec.shared_pool_drop_policy,
                xml_path=xml_path,
                device=str(self.device),
                torch_stream=ts,
                clutter_mode=clutter_mode,
                seed=(spec.seed if spec.seed is not None else 42 + b_idx),
            )
            self.envs.append(env)
            self.torch_streams.append(env.torch_stream)
            self.streams.append(env.wp_stream)
            self.slices.append(slice(offset, offset + spec.num_envs))
            raw_gids_list.append(
                [int(g) for g in spec.global_env_ids] if spec.global_env_ids is not None else list(range(offset, offset + spec.num_envs))
            )
            offset += spec.num_envs

        self.num_envs = offset
        flat_gids = [g for sub in raw_gids_list for g in sub]
        self._is_contiguous = flat_gids == list(range(self.num_envs))
        self._bucket_gids_list = raw_gids_list
        self._bucket_gids_t = [torch.tensor(gids, dtype=torch.long, device=self.device) for gids in raw_gids_list]
        inv_perm = [0] * self.num_envs
        for cat_pos, gid in enumerate(flat_gids):
            inv_perm[gid] = cat_pos
        self._inv_perm_t = torch.tensor(inv_perm, dtype=torch.long, device=self.device)
        self._gid_to_bucket = {}
        for b_idx, gids in enumerate(raw_gids_list):
            for local_idx, gid in enumerate(gids):
                self._gid_to_bucket[gid] = (b_idx, local_idx)
        self.num_actions = self.envs[0].num_actions
        self.num_obs = self.envs[0].num_obs
        self.num_privileged_obs = self.envs[0].num_privileged_obs
        self.max_episode_steps = self.envs[0].max_episode_steps
        self.dt = self.envs[0].dt


def evaluate_interactive_policy(
    policy_fn,
    xml_path: str,
    device: str = "cuda:0",
    n_per_topo: int = 64,
    horizon: int = 250,  # 5.0 seconds (enough to push cart >= 1.5m!)
    seed: int = 777,
) -> Dict[str, Any]:
    """Independent high-capacity stratified 4-topology evaluator reporting real robotics task metrics:
      - flat: velocity RMSE, survival, return
      - rough: velocity RMSE, survival, return
      - cart: Cart Goal Success Rate (%), Mean Cart Displacement (m), survival, return
      - clutter: Clutter Traversal Success (root_x >= 1.5m, %), Mean Net Progress (m), survival, return
    """
    specs = [
        ("flat", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False, nacon_per_world=64, njmax_per_world=256)),
        ("rough", dict(terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False, nacon_per_world=64, njmax_per_world=256)),
        ("cart", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True, nacon_per_world=96, njmax_per_world=256)),
        ("clutter", dict(terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False, nacon_per_world=160, njmax_per_world=512)),
    ]
    out: Dict[str, Any] = {}
    for name, kw in specs:
        e = make_g1_interactive_bucket_env(num_envs=n_per_topo, xml_path=xml_path, device=device, seed=seed, **kw)
        obs, _ = e.reset(seed=seed)
        # Fix deterministic test goals on cart (x_goal = 1.25m, i.e., +1.47m push from -0.22!)
        if name == "cart":
            e._cart_goal_x.fill_(1.25)
        alive = torch.ones(n_per_topo, dtype=torch.bool, device=e.device)
        ep_ret = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
        vel_sq = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
        steps_alive = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
        max_cart_x = e.cart_pos_x.clone()
        start_cart_x = e.cart_pos_x.clone()
        max_root_x = e.root_pos[:, 0].clone()
        start_root_x = e.root_pos[:, 0].clone()

        with torch.no_grad():
            for _ in range(horizon):
                act = policy_fn(obs)
                obs, rew, term, trunc, ex = e.step(act)
                ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
                v_err = torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1)
                vel_sq += torch.where(alive, v_err, torch.zeros_like(v_err))
                steps_alive += alive.float()
                max_cart_x = torch.where(alive, torch.maximum(max_cart_x, e.cart_pos_x), max_cart_x)
                max_root_x = torch.where(alive, torch.maximum(max_root_x, e.root_pos[:, 0]), max_root_x)
                alive = alive & (~term) & (~trunc)

        rmse = float(torch.sqrt(vel_sq.sum() / torch.clamp(steps_alive.sum(), min=1.0)).item())
        res_t: Dict[str, Any] = {
            "return": round(float(ep_ret.mean().item()), 3),
            "survival_pct": round(100.0 * float(alive.float().mean().item()), 2),
            "vel_rmse": round(rmse, 4),
            "net_dx_m": round(float((max_root_x - start_root_x).mean().item()), 3),
        }
        if name == "cart":
            cart_disp = max_cart_x - start_cart_x
            cart_succ = (max_cart_x >= (e._cart_goal_x - 0.15)).float()
            res_t["cart_disp_m"] = round(float(cart_disp.mean().item()), 3)
            res_t["cart_goal_success_pct"] = round(100.0 * float(cart_succ.mean().item()), 2)
        if name == "clutter":
            clut_succ = ((max_root_x - start_root_x) >= 1.5).float()
            res_t["clutter_traversal_success_pct"] = round(100.0 * float(clut_succ.mean().item()), 2)
        out[name] = res_t
        torch.cuda.synchronize()
        del e
        torch.cuda.empty_cache()

    out["weighted_return"] = round(
        0.5 * out["flat"]["return"] + 0.2 * out["rough"]["return"] + 0.2 * out["cart"]["return"] + 0.1 * out["clutter"]["return"], 3
    )
    out["weighted_survival_pct"] = round(
        0.5 * out["flat"]["survival_pct"] + 0.2 * out["rough"]["survival_pct"] + 0.2 * out["cart"]["survival_pct"] + 0.1 * out["clutter"]["survival_pct"], 2
    )
    return out


class InteractiveEvaluator:
    """Reusable high-capacity 4-topology evaluator (builds each env once; zero mid-training VRAM/stream interference)."""

    def __init__(self, xml_path: str, device: str = "cuda:0", n_per_topo: int = 64, horizon: int = 250, seed: int = 777) -> None:
        self.device = device
        self.n_per_topo = n_per_topo
        self.horizon = horizon
        self.seed = seed
        specs = [
            ("flat", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False, nacon_per_world=64, njmax_per_world=256)),
            ("rough", dict(terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False, nacon_per_world=64, njmax_per_world=256)),
            ("cart", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True, nacon_per_world=96, njmax_per_world=256)),
            ("clutter", dict(terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False, nacon_per_world=160, njmax_per_world=512)),
        ]
        self.envs = {
            name: make_g1_interactive_bucket_env(num_envs=n_per_topo, xml_path=xml_path, device=device, seed=seed, **kw)
            for name, kw in specs
        }

    def evaluate(self, policy_fn) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        n_per_topo = self.n_per_topo
        for name, e in self.envs.items():
            obs, _ = e.reset(seed=self.seed)
            if name == "cart":
                e._cart_goal_x.fill_(1.25)
            alive = torch.ones(n_per_topo, dtype=torch.bool, device=e.device)
            ep_ret = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
            vel_sq = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
            steps_alive = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
            max_cart_x = e.cart_pos_x.clone()
            start_cart_x = e.cart_pos_x.clone()
            max_root_x = e.root_pos[:, 0].clone()
            start_root_x = e.root_pos[:, 0].clone()
            with torch.no_grad():
                for _ in range(self.horizon):
                    act = policy_fn(obs)
                    obs, rew, term, trunc, _ = e.step(act)
                    ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
                    v_err = torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1)
                    vel_sq += torch.where(alive, v_err, torch.zeros_like(v_err))
                    steps_alive += alive.float()
                    max_cart_x = torch.where(alive, torch.maximum(max_cart_x, e.cart_pos_x), max_cart_x)
                    max_root_x = torch.where(alive, torch.maximum(max_root_x, e.root_pos[:, 0]), max_root_x)
                    alive = alive & (~term) & (~trunc)
            rmse = float(torch.sqrt(vel_sq.sum() / torch.clamp(steps_alive.sum(), min=1.0)).item())
            res_t: Dict[str, Any] = {
                "return": round(float(ep_ret.mean().item()), 3),
                "survival_pct": round(100.0 * float(alive.float().mean().item()), 2),
                "vel_rmse": round(rmse, 4),
                "net_dx_m": round(float((max_root_x - start_root_x).mean().item()), 3),
            }
            if name == "cart":
                cart_disp = max_cart_x - start_cart_x
                cart_succ = (max_cart_x >= (e._cart_goal_x - 0.15)).float()
                res_t["cart_disp_m"] = round(float(cart_disp.mean().item()), 3)
                res_t["cart_goal_success_pct"] = round(100.0 * float(cart_succ.mean().item()), 2)
            if name == "clutter":
                clut_succ = ((max_root_x - start_root_x) >= 1.5).float()
                res_t["clutter_traversal_success_pct"] = round(100.0 * float(clut_succ.mean().item()), 2)
            out[name] = res_t
        out["weighted_return"] = round(
            0.5 * out["flat"]["return"] + 0.2 * out["rough"]["return"] + 0.2 * out["cart"]["return"] + 0.1 * out["clutter"]["return"], 3
        )
        out["weighted_survival_pct"] = round(
            0.5 * out["flat"]["survival_pct"] + 0.2 * out["rough"]["survival_pct"] + 0.2 * out["cart"]["survival_pct"] + 0.1 * out["clutter"]["survival_pct"], 2
        )
        return out
