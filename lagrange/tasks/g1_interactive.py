"""Self-contained Unitree G1 29-DoF 4-Topology Interactive Loco-Manipulation Task.

Migrated cleanly into `lagrange.tasks` (zero `scripts/` dependency):
  - flat (50%): velocity tracking on true flat floor
  - rough (20%): velocity tracking on uneven heightfield (4cm amplitude)
  - cart (20%): goal-conditioned articulated 8kg wheeled cart pushing
  - clutter (10%): dense 12-box movable debris/rubble barrier traversal

100% identical observation schema (115 actor / 118 critic), reward structure, and physics.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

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
    clutter_mode: str = "natural_rubble",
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
    caps = resolve_backend_and_device(device)
    is_gpu = caps.backend == "mjwarp"
    dev = caps.device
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
        use_fused_control_graph=is_gpu,
        use_direct_gpu_reset=is_gpu,
        enable_amp_obs=False,
        compute_pre_reset_obs=False,
        sync_log=False,
        device=device,
        seed=seed,
    )
    cmd_mgr = UniformVelocityCommand(
        num_envs, dev, vx_range=(0.45, 0.95), vy_range=(-0.15, 0.15), yaw_range=(-0.4, 0.4), standing_prob=0.0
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
        noise = 0.015 if group == "policy" else 0.0
        terms = [
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, noise_std=noise, group=group),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, noise_std=noise, group=group),
            ObservationTermCfg("cmd", lambda e: e.commands, group=group),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, noise_std=noise, group=group),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, noise_std=noise, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
            ObservationTermCfg(
                "hscan",
                lambda e: e.cached_height_scan(add_noise=(group == "policy" and e._cur_add_noise)),
                clip=(-1.0, 1.0),
                group=group,
            ),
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
        is_c = _is_cart_f(e)
        dx_err = (_cart_world_x(e) - e.root_pos[:, 0]) - 0.65
        dy_err = e.root_pos[:, 1]
        return is_c * torch.exp(-(dx_err**2 + 2.0 * dy_err**2) / 0.20)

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
        return is_c * torch.exp(-(err**2) / 0.90)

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
        return has_b * torch.clamp(e.root_lin_vel_b[:, 0], -0.2, 0.9)

    reward_terms = [
        RewardTermCfg("track_lin_vel", _rew_loco_lin, weight=2.5),
        RewardTermCfg("track_ang_vel", _rew_loco_ang, weight=1.0),
        RewardTermCfg("clutter_prog", _rew_clutter_prog, weight=1.5),
        RewardTermCfg("cart_approach", _rew_cart_approach, weight=1.5),
        RewardTermCfg("cart_push_vel", _rew_cart_push_vel, weight=4.0),
        RewardTermCfg("cart_goal_prog", _rew_cart_goal_prog, weight=2.5),
        RewardTermCfg("cart_goal_bonus", _rew_cart_goal_bonus, weight=2.0),
        RewardTermCfg(
            "base_height",
            lambda e: torch.exp(-(((e.root_pos[:, 2] - e.terrain_height_at_root()) - 0.74) ** 2) / 0.04),
            weight=1.0,
        ),
        RewardTermCfg("flat_orient", lambda e: -torch.sum(e.projected_gravity[:, :2] ** 2, dim=-1), weight=2.0),
        RewardTermCfg("lin_vel_z", lambda e: -(e.root_lin_vel_b[:, 2] ** 2), weight=1.0),
        RewardTermCfg("upper_body_pose", _rew_upper_pose, weight=0.4),
        RewardTermCfg("dof_pose", lambda e: -torch.sum((e.joint_pos - e.default_joint_pos) ** 2, dim=-1), weight=0.08),
        RewardTermCfg("action_rate", lambda e: -torch.sum((e.last_actions - e.prev_actions) ** 2, dim=-1), weight=0.015),
        RewardTermCfg("torques", lambda e: -torch.sum(e.actuators.last_torque**2, dim=-1), weight=5e-6),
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
                c_act,
                torch.full((m,), -0.22, device=e.device),
                torch.full((m,), 50.0, device=e.device),
            )
            if e.tier2_cart_qvel_id is not None:
                e._qvel_t[env_ids, e.tier2_cart_qvel_id] = 0.0
            e._qpos_t[env_ids, e.root_qpos_adr + 1] = torch.where(
                c_act,
                (torch.rand(m, device=e.device) - 0.5) * 0.12,
                e._qpos_t[env_ids, e.root_qpos_adr + 1],
            )
            e.command_manager.commands[env_ids, 0] = torch.where(
                c_act, torch.full((m,), 0.7, device=e.device), e.command_manager.commands[env_ids, 0]
            )
            e.command_manager.commands[env_ids, 1] = torch.where(
                c_act, torch.zeros(m, device=e.device), e.command_manager.commands[env_ids, 1]
            )
            e.command_manager.commands[env_ids, 2] = torch.where(
                c_act, torch.zeros(m, device=e.device), e.command_manager.commands[env_ids, 2]
            )

        n_slots = len(e.tier1_box_qpos_starts)
        if n_slots > 0:
            if e._tier1_active_slots_t is not None:
                has_boxes = e._tier1_active_slots_t[env_ids] > 0
            else:
                has_boxes = torch.ones(m, dtype=torch.bool, device=e.device)
            is_rubble = (
                (torch.rand(m, device=e.device) < 0.40)
                if clutter_mode == "natural_rubble"
                else torch.zeros(m, dtype=torch.bool, device=e.device)
            )
            for s in range(n_slots):
                qs = e.tier1_box_qpos_starts[s]
                vs = e.tier1_box_qvel_starts[s]
                slot_on = has_boxes & (
                    (e._tier1_active_slots_t[env_ids] > s) if e._tier1_active_slots_t is not None else True
                )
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
        cfg,
        obs_terms,
        reward_terms,
        term_terms,
        command_manager=cmd_mgr,
        event_terms=event_terms,
        torch_stream=torch_stream,
    )
    env._cart_goal_x = cart_goal_x
    env._prev_cart_x = prev_cart_x
    env.reset(seed=seed)
    return env


class InteractiveBucketedEnv(HumaLabBucketedEnv):
    """Multi-bucket GPU/CPU environment using `make_g1_interactive_bucket_env` per bucket."""

    def __init__(
        self,
        buckets: Sequence[BucketSpec],
        device: str = "cuda:0",
        xml_path: Optional[str] = None,
        shared_stream: bool = True,
        clutter_mode: str = "natural_rubble",
    ) -> None:
        self.bucket_specs = list(buckets)
        self.bucket_names = [b.name for b in self.bucket_specs]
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
                [int(g) for g in spec.global_env_ids]
                if spec.global_env_ids is not None
                else list(range(offset, offset + spec.num_envs))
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
