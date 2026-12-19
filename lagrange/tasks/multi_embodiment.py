"""Self-contained Cross-Morphology Multi-Embodiment Generalist Task (Go1 + G1-21 + G1-29 Cart).

Migrated cleanly into `lagrange.tasks` (zero `scripts/` dependency) with full CPU & GPU support.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch

from humalab.assets.paths import BUILTIN_ASSET_CATALOG, resolve_asset_xml
from humalab.assets.robots import unitree_g1_21dof_cfg, unitree_g1_29dof_cfg, unitree_go1_cfg
from humalab.core.actuators import ActuatorSim2RealCfg
from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
from humalab.core.capabilities import resolve_backend_and_device
from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg, UniformVelocityCommand
from humalab.core.obs_norm import PerBucketNormalizedEnv
from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
from humalab.terrain import HeightfieldTerrainCfg


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def make_embodiment_env(
    robot_kind: str,
    num_envs: int,
    *,
    device: str = "cuda:0",
    torch_stream: Optional[Any] = None,
    seed: int = 42,
    xml_path: Optional[str] = None,
) -> HumaLabManagerEnv:
    """Build one morphology bucket (`go1`, `g1_21`, or `g1_29_cart`) on GPU or CPU."""
    caps = resolve_backend_and_device(device)
    is_gpu = caps.backend == "mjwarp"

    if robot_kind == "go1":
        xml = resolve_asset_xml(BUILTIN_ASSET_CATALOG["unitree_go1"], explicit_path=xml_path)
        robot = unitree_go1_cfg(xml_path=xml)
        terrain = HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.03, seed=seed)
        with_cart = False
        nacon_pw, njmax_pw, min_z = 32, 160, 0.16
    elif robot_kind == "g1_21":
        xml = resolve_asset_xml(BUILTIN_ASSET_CATALOG["unitree_g1_21dof"], explicit_path=xml_path)
        robot = unitree_g1_21dof_cfg(xml_path=xml)
        terrain = HeightfieldTerrainCfg(kind="flat", seed=seed)
        with_cart = False
        nacon_pw, njmax_pw, min_z = 32, 192, 0.42
    elif robot_kind == "g1_29_cart":
        xml = resolve_asset_xml(BUILTIN_ASSET_CATALOG["unitree_g1_29dof"], explicit_path=xml_path)
        robot = unitree_g1_29dof_cfg(xml_path=xml, legs_only=False)
        terrain = HeightfieldTerrainCfg(kind="flat", seed=seed)
        with_cart = True
        nacon_pw, njmax_pw, min_z = 40, 224, 0.42
    else:
        raise ValueError(f"Unsupported robot_kind={robot_kind!r}; expected 'go1', 'g1_21', or 'g1_29_cart'.")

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
        use_fused_control_graph=is_gpu,
        use_direct_gpu_reset=is_gpu,
        enable_amp_obs=False,
        compute_pre_reset_obs=False,
        sync_log=False,
        device=device,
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
        RewardTermCfg("track_ang", lambda e: torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.20), weight=1.25),
        RewardTermCfg("upright", lambda e: -(e.projected_gravity[:, :2].square().sum(dim=-1)), weight=1.5),
        RewardTermCfg("lin_z", lambda e: -(e.root_lin_vel_b[:, 2].square()), weight=0.75),
        RewardTermCfg("act_rate", lambda e: -(e.last_actions - e.prev_actions).square().mean(dim=-1), weight=0.05),
        RewardTermCfg("dof_dev", lambda e: -(e.joint_pos - e.default_joint_pos).square().mean(dim=-1), weight=0.15),
    ]
    terms = [
        TerminationTermCfg("fall", lambda e, mz=min_z: (e.root_pos[:, 2] < mz) | (e.projected_gravity[:, 2] > -0.45)),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]
    cmd = UniformVelocityCommand(
        num_envs, caps.device, vx_range=(0.4, 0.9), vy_range=(-0.15, 0.15), yaw_range=(-0.4, 0.4), standing_prob=0.0
    )
    return HumaLabManagerEnv(
        cfg=cfg,
        obs_terms=_obs("policy") + _obs("critic"),
        reward_terms=rew,
        termination_terms=terms,
        command_manager=cmd,
        torch_stream=torch_stream,
    )


def build_multi_embodiment_env(
    num_envs: int = 8192,
    *,
    device: str = "cuda:0",
    seed: int = 42,
    clip: float = 10.0,
) -> PerBucketNormalizedEnv:
    """Build 3-morphology generalist env (40% Go1 rough / 30% G1-21 flat / 30% G1-29 cart)."""
    caps = resolve_backend_and_device(device)
    is_gpu = caps.backend == "mjwarp"

    def _stream() -> Optional[torch.cuda.Stream]:
        return torch.cuda.Stream(device=caps.device) if is_gpu else None

    n_go1 = max(1, int(round(num_envs * 0.40)))
    n_g21 = max(1, int(round(num_envs * 0.30)))
    n_g29 = max(1, num_envs - n_go1 - n_g21)
    if n_go1 + n_g21 + n_g29 != num_envs and num_envs >= 3:
        n_go1 = max(1, num_envs - n_g21 - n_g29)

    e1 = make_embodiment_env("go1", n_go1, device=device, torch_stream=_stream(), seed=seed)
    e2 = make_embodiment_env("g1_21", n_g21, device=device, torch_stream=_stream(), seed=seed + 1)
    e3 = make_embodiment_env("g1_29_cart", n_g29, device=device, torch_stream=_stream(), seed=seed + 2)
    base = MultiEmbodimentBucketedEnv(
        [e1, e2, e3],
        bucket_names=["go1_12dof_rough", "g1_21dof_flat", "g1_29dof_cart"],
    )
    return PerBucketNormalizedEnv(base, clip=clip)
