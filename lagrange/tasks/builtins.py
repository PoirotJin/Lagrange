"""Built-in Flagship Lagrange Tasks (100% self-contained inside `lagrange` package, zero `scripts/` dependency).

Registered tasks:
  - g1-flat           : Unitree G1 29-DoF flat velocity tracking (fast onboarding baseline)
  - g1-4topo          : Unitree G1 29-DoF 4-Topo (50% Flat / 20% Rough / 20% Cart / 10% Box12 Rubble, K*=3)
  - go1-rough         : Unitree Go1 12-DoF rough heightfield locomotion
  - franka-clutter    : Franka Panda 9-DoF variable-object-count 4-Topo (1-Cube / Drawer / 6-Cube / 16-Cube Pile)
  - multi-embodiment  : Cross-morphology Go1 12-DoF + G1-21 + G1-29 Cart with PerBucketNormalizedEnv
"""

from __future__ import annotations

import gc
import math
from typing import Any, List, Optional, Sequence

import numpy as np
import torch

from humalab.assets.paths import BUILTIN_ASSET_CATALOG, resolve_asset_xml
from lagrange.tasks import TaskSpec, register_task
from lagrange.tasks.casbot02 import build_casbot02_3topo_env, build_casbot02_flat_env, make_casbot02_bucket_env
from lagrange.tasks.franka_clutter import (
    build_franka_4topo_system,
    make_franka_bucket_env,
    run_franka_stage1_calibration,
)
from lagrange.tasks.g1_23dof import build_g1_23dof_3topo_env, build_g1_23dof_flat_env, make_g1_23dof_bucket_env
from lagrange.tasks.g1_interactive import InteractiveBucketedEnv, make_g1_interactive_bucket_env
from lagrange.tasks.multi_embodiment import build_multi_embodiment_env, make_embodiment_env


def _aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def resolve_robot_xml(rel_candidates: Sequence[str], explicit_path: Optional[str] = None) -> str:
    """Backward-compatible alias delegating to the unified `LAGRANGE_ASSET_ROOT` resolver."""
    return resolve_asset_xml(rel_candidates, explicit_path=explicit_path)


# ---------------------------------------------------------------------------
# 1. g1-flat
# ---------------------------------------------------------------------------
def _build_g1_flat(num_envs: int, device: str = "cuda:0", seed: int = 42, **kwargs: Any):
    xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_29dof"])
    return make_g1_interactive_bucket_env(
        num_envs=num_envs,
        terrain_kind="flat",
        num_tier1_box_slots=0,
        with_tier2_cart=False,
        nacon_per_world=24,
        njmax_per_world=160,
        naconmax_override=_aligned64(num_envs * 24),
        xml_path=xml,
        device=device,
        seed=seed,
    )


def _play_g1_flat(topology: Optional[str] = None, seed: int = 42):
    return _build_g1_flat(num_envs=1, device="cpu", seed=seed)


# ---------------------------------------------------------------------------
# 2. g1-4topo (Flagship Heterogeneous Humanoid Task)
# ---------------------------------------------------------------------------
def _build_g1_4topo(
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    **kwargs: Any,
):
    from humalab.contact.adaptive_budget import calibrate_bucket_contact_budget
    from humalab.core.bucketed_env import BucketSpec

    xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_29dof"])
    n_f = max(1, int(round(num_envs * 0.50)))
    n_r = max(1, int(round(num_envs * 0.20))) if num_envs >= 4 else 0
    n_c = max(1, int(round(num_envs * 0.20))) if num_envs >= 4 else 0
    n_b = max(1, num_envs - n_f - n_r - n_c) if num_envs >= 4 else 0
    if n_f + n_r + n_c + n_b != num_envs:
        n_f = max(1, num_envs - n_r - n_c - n_b)
    n_b0 = n_f + n_c

    pw0, pw1, pw2 = 24, 24, 96
    nj0, nj1, nj2 = 160, 160, 384
    if auto_calibrate and str(device).startswith("cuda") and torch.cuda.is_available():
        probe_n = min(256, max(32, num_envs // 4))
        for b_i, kw in enumerate([
            dict(
                terrain_kind="flat",
                num_tier1_box_slots=0,
                with_tier2_cart=True,
                tier2_cart_active_mask=[False] * (probe_n * 5 // 7) + [True] * (probe_n - probe_n * 5 // 7),
            ),
            dict(terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False),
            dict(terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False),
        ]):
            pe = make_g1_interactive_bucket_env(
                num_envs=probe_n,
                nacon_per_world=192,
                njmax_per_world=512,
                naconmax_override=_aligned64(probe_n * 192),
                xml_path=xml,
                device=device,
                seed=seed,
                **kw,
            )
            cal = calibrate_bucket_contact_budget(
                pe,
                bucket_name=f"b{b_i}",
                probe_steps=30,
                safety_factor=1.35,
                min_nacon_per_world=24,
                min_njmax=160,
                max_nacon_per_world=224,
                max_njmax=512,
                seed=seed,
            )
            if b_i == 0:
                pw0, nj0 = cal.nacon_per_world, cal.njmax
            elif b_i == 1:
                pw1, nj1 = cal.nacon_per_world, cal.njmax
            else:
                pw2, nj2 = cal.nacon_per_world, cal.njmax
            del pe
            gc.collect()
            torch.cuda.empty_cache()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_envs).tolist()
    specs: List[BucketSpec] = [
        BucketSpec(
            "b0_flat_cart",
            n_b0,
            "flat",
            0,
            True,
            False,
            pw0,
            nj0,
            _aligned64(n_b0 * pw0),
            "bucket",
            seed=seed,
            global_env_ids=perm[:n_b0],
            tier2_cart_active_mask=[False] * n_f + [True] * n_c,
            inactive_asset_policy="midair",
        )
    ]
    off = n_b0
    if n_r > 0:
        specs.append(
            BucketSpec(
                "b1_rough",
                n_r,
                "rough",
                0,
                False,
                False,
                pw1,
                nj1,
                _aligned64(n_r * pw1),
                "bucket",
                seed=seed + 100,
                global_env_ids=perm[off : off + n_r],
                inactive_asset_policy="midair",
            )
        )
        off += n_r
    if n_b > 0:
        specs.append(
            BucketSpec(
                "b2_clutter",
                n_b,
                "flat",
                12,
                False,
                False,
                pw2,
                nj2,
                _aligned64(n_b * pw2),
                "bucket",
                seed=seed + 200,
                global_env_ids=perm[off : off + n_b],
                inactive_asset_policy="midair",
            )
        )
    return InteractiveBucketedEnv(specs, device=device, xml_path=xml, shared_stream=True, clutter_mode="natural_rubble")


def _play_g1_4topo(topology: Optional[str] = None, seed: int = 42):
    xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_29dof"])
    topo = (topology or "cart").lower()
    mapping = {
        "flat": dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False),
        "rough": dict(terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False),
        "cart": dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True),
        "clutter": dict(terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False),
    }
    kw = mapping.get(topo, mapping["cart"])
    return make_g1_interactive_bucket_env(num_envs=1, xml_path=xml, device="cpu", seed=seed, **kw)


# ---------------------------------------------------------------------------
# 3. go1-rough
# ---------------------------------------------------------------------------
def _build_go1_rough(num_envs: int, device: str = "cuda:0", seed: int = 42, **kwargs: Any):
    from humalab.assets.robots import unitree_go1_cfg
    from humalab.core.actuators import ActuatorSim2RealCfg
    from humalab.core.capabilities import resolve_backend_and_device
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg, UniformVelocityCommand
    from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg

    xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_go1"])
    caps = resolve_backend_and_device(device)
    is_gpu = caps.backend == "mjwarp"
    cfg = ManagerEnvCfg(
        robot=unitree_go1_cfg(xml_path=xml),
        num_envs=num_envs,
        episode_length_s=12.0,
        terrain=HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.03, seed=seed),
        actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=0, use_torque_speed_envelope=False),
        push=ExternalPushCfg(enabled=False),
        nacon_per_world=32,
        njmax_per_world=160,
        naconmax_override=_aligned64(num_envs * 32),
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
        RewardTermCfg("track_ang", lambda e: torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.25), weight=0.75),
        RewardTermCfg("upright", lambda e: -(e.projected_gravity[:, :2].square().sum(dim=-1)), weight=1.5),
        RewardTermCfg("lin_z", lambda e: -(e.root_lin_vel_b[:, 2].square()), weight=1.0),
        RewardTermCfg("act_rate", lambda e: -(e.last_actions - e.prev_actions).square().mean(dim=-1), weight=0.05),
        RewardTermCfg("dof_dev", lambda e: -(e.joint_pos - e.default_joint_pos).square().mean(dim=-1), weight=0.15),
    ]
    terms = [
        TerminationTermCfg("fall", lambda e: (e.root_pos[:, 2] < 0.16) | (e.projected_gravity[:, 2] > -0.45)),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]
    cmd = UniformVelocityCommand(num_envs, caps.device, vx_range=(0.4, 0.9), vy_range=(-0.15, 0.15), yaw_range=(-0.4, 0.4), standing_prob=0.0)
    return HumaLabManagerEnv(cfg=cfg, obs_terms=_obs("policy") + _obs("critic"), reward_terms=rew, termination_terms=terms, command_manager=cmd)


def _play_go1_rough(topology: Optional[str] = None, seed: int = 42):
    return _build_go1_rough(num_envs=1, device="cpu", seed=seed)


# ---------------------------------------------------------------------------
# 4. franka-clutter (Variable-Object-Count Tabletop Manipulation)
# ---------------------------------------------------------------------------
def _build_franka_clutter(
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    **kwargs: Any,
):
    is_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    cal = (
        run_franka_stage1_calibration(seed=seed, probe_n=min(256, max(32, num_envs // 4)), device=device)["buckets"]
        if (auto_calibrate and is_gpu)
        else None
    )
    return build_franka_4topo_system("lagrange_autocal", num_envs=num_envs, seed=seed, device=device, cal_budgets=cal)


def _play_franka_clutter(topology: Optional[str] = None, seed: int = 42):
    topo = (topology or "pile16").lower()
    mapping = {
        "1cube": (1, False, [1], None),
        "drawer": (1, True, [1], [True]),
        "clutter6": (6, False, [6], None),
        "pile16": (16, False, [16], None),
    }
    nc, wd, slots, dmask = mapping.get(topo, mapping["pile16"])
    return make_franka_bucket_env(
        num_envs=1,
        num_cubes=nc,
        with_drawer=wd,
        cube_active_slots_per_env=slots,
        drawer_active_mask=dmask,
        nacon_per_world=192,
        njmax_per_world=512,
        naconmax_override=256,
        device="cpu",
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 5. multi-embodiment (Go1 + G1-21 + G1-29 Cart with PerBucketNormalizedEnv)
# ---------------------------------------------------------------------------
def _build_multi_embodiment(num_envs: int, device: str = "cuda:0", seed: int = 42, **kwargs: Any):
    return build_multi_embodiment_env(num_envs=num_envs, device=device, seed=seed, clip=10.0)


def _play_multi_embodiment(topology: Optional[str] = None, seed: int = 42):
    topo = (topology or "go1").lower()
    if topo in ("go1", "g1_21", "g1_29_cart"):
        return make_embodiment_env(topo, num_envs=1, device="cpu", seed=seed)
    return make_embodiment_env("go1", num_envs=1, device="cpu", seed=seed)


# Register all 5 flagship tasks
register_task(
    TaskSpec(
        name="g1-flat",
        description="Unitree G1 29-DoF flat-ground velocity tracking (fast onboarding baseline)",
        robot="unitree_g1_29dof",
        heterogeneous=False,
        num_buckets=1,
        topologies=["flat"],
        default_num_envs=4096,
        default_iters=150,
        hidden_dims=[256, 256, 128],
        actor_obs_key="actor",
        critic_obs_key="critic",
        build_env_fn=_build_g1_flat,
        build_cpu_play_env_fn=_play_g1_flat,
    )
)

register_task(
    TaskSpec(
        name="g1-4topo",
        description="Unitree G1 29-DoF heterogeneous 4-Topo (50% Flat / 20% Rough / 20% Cart / 10% Box12, K*=3)",
        robot="unitree_g1_29dof",
        heterogeneous=True,
        num_buckets=3,
        topologies=["flat", "rough", "cart", "clutter"],
        default_num_envs=8192,
        default_iters=200,
        hidden_dims=[256, 256, 128],
        actor_obs_key="actor",
        critic_obs_key="critic",
        build_env_fn=_build_g1_4topo,
        build_cpu_play_env_fn=_play_g1_4topo,
    )
)

register_task(
    TaskSpec(
        name="go1-rough",
        description="Unitree Go1 12-DoF rough heightfield locomotion",
        robot="unitree_go1",
        heterogeneous=False,
        num_buckets=1,
        topologies=["rough"],
        default_num_envs=4096,
        default_iters=150,
        hidden_dims=[256, 128, 64],
        actor_obs_key="policy",
        critic_obs_key="critic",
        build_env_fn=_build_go1_rough,
        build_cpu_play_env_fn=_play_go1_rough,
    )
)

register_task(
    TaskSpec(
        name="franka-clutter",
        description="Franka Panda 9-DoF variable-object-count 4-Topo (1-Cube / Drawer / 6-Cube / 16-Cube Pile)",
        robot="franka_panda",
        heterogeneous=True,
        num_buckets=3,
        topologies=["1cube", "drawer", "clutter6", "pile16"],
        default_num_envs=4096,
        default_iters=200,
        hidden_dims=[256, 128, 64],
        actor_obs_key="policy",
        critic_obs_key="critic",
        build_env_fn=_build_franka_clutter,
        build_cpu_play_env_fn=_play_franka_clutter,
    )
)

# ---------------------------------------------------------------------------
# 6 & 7. g1-23dof-flat & g1-23dof-3topo (Deployment-Ready Pure-Proprioceptive G1-23DoF EDU)
# ---------------------------------------------------------------------------
def _build_g1_23dof_flat(
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    **kwargs: Any,
):
    xml = kwargs.get("xml_path") or resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_23dof"])
    return build_g1_23dof_flat_env(
        num_envs=num_envs,
        device=device,
        seed=seed,
        auto_calibrate=auto_calibrate,
        use_gait_phase=bool(kwargs.get("use_gait_phase", True)),
        enable_deploy_dr=bool(kwargs.get("enable_deploy_dr", True)),
        xml_path=xml,
    )


def _play_g1_23dof_flat(topology: Optional[str] = None, seed: int = 42):
    return _build_g1_23dof_flat(num_envs=1, device="cpu", seed=seed)


def _build_g1_23dof_3topo(
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    **kwargs: Any,
):
    xml = kwargs.get("xml_path") or resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_23dof"])
    return build_g1_23dof_3topo_env(
        num_envs=num_envs,
        device=device,
        seed=seed,
        auto_calibrate=auto_calibrate,
        use_gait_phase=bool(kwargs.get("use_gait_phase", True)),
        enable_deploy_dr=bool(kwargs.get("enable_deploy_dr", True)),
        xml_path=xml,
    )


def _play_g1_23dof_3topo(topology: Optional[str] = None, seed: int = 42):
    xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_23dof"])
    topo = (topology or "flat").lower()
    if topo == "rough":
        return make_g1_23dof_bucket_env(num_envs=1, terrain_kind="rough", num_tier1_box_slots=0, xml_path=xml, device="cpu", seed=seed)
    if topo in ("rubble", "clutter"):
        return make_g1_23dof_bucket_env(num_envs=1, terrain_kind="flat", num_tier1_box_slots=12, xml_path=xml, device="cpu", seed=seed)
    return make_g1_23dof_bucket_env(num_envs=1, terrain_kind="flat", num_tier1_box_slots=0, xml_path=xml, device="cpu", seed=seed)


register_task(
    TaskSpec(
        name="g1-23dof-flat",
        description="Unitree G1 23-DoF EDU pure-proprioceptive flat baseline (80-D unitree_rl_mjlab deploy contract)",
        robot="unitree_g1_23dof",
        heterogeneous=False,
        num_buckets=1,
        topologies=["flat"],
        default_num_envs=8192,
        default_iters=400,
        hidden_dims=[256, 256, 128],
        actor_obs_key="policy",
        critic_obs_key="critic",
        build_env_fn=_build_g1_23dof_flat,
        build_cpu_play_env_fn=_play_g1_23dof_flat,
    )
)

register_task(
    TaskSpec(
        name="g1-23dof-3topo",
        description="Unitree G1 23-DoF EDU deployment-ready 3-Topo (50% Flat / 25% Rough / 25% Box12 Rubble, 80-D)",
        robot="unitree_g1_23dof",
        heterogeneous=True,
        num_buckets=3,
        topologies=["flat", "rough", "rubble"],
        default_num_envs=8192,
        default_iters=400,
        hidden_dims=[256, 256, 128],
        actor_obs_key="policy",
        critic_obs_key="critic",
        build_env_fn=_build_g1_23dof_3topo,
        build_cpu_play_env_fn=_play_g1_23dof_3topo,
    )
)

# ---------------------------------------------------------------------------
# 8..11. Casbot 02 (23-DoF & 27-DoF) Flat & 3-Topo Deployment Tasks
# ---------------------------------------------------------------------------
def _build_casbot02_23dof_flat(
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    **kwargs: Any,
):
    xml = kwargs.get("xml_path") or resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_23dof"])
    return build_casbot02_flat_env(
        num_envs=num_envs,
        variant="23dof",
        device=device,
        seed=seed,
        auto_calibrate=auto_calibrate,
        use_gait_phase=bool(kwargs.get("use_gait_phase", True)),
        enable_deploy_dr=bool(kwargs.get("enable_deploy_dr", True)),
        xml_path=xml,
    )


def _play_casbot02_23dof_flat(topology: Optional[str] = None, seed: int = 42):
    return _build_casbot02_23dof_flat(num_envs=1, device="cpu", seed=seed)


def _build_casbot02_23dof_3topo(
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    **kwargs: Any,
):
    xml = kwargs.get("xml_path") or resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_23dof"])
    return build_casbot02_3topo_env(
        num_envs=num_envs,
        variant="23dof",
        device=device,
        seed=seed,
        auto_calibrate=auto_calibrate,
        use_gait_phase=bool(kwargs.get("use_gait_phase", True)),
        enable_deploy_dr=bool(kwargs.get("enable_deploy_dr", True)),
        xml_path=xml,
    )


def _play_casbot02_23dof_3topo(topology: Optional[str] = None, seed: int = 42):
    xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_23dof"])
    topo = (topology or "flat").lower()
    if topo == "rough":
        return make_casbot02_bucket_env(num_envs=1, variant="23dof", terrain_kind="rough", xml_path=xml, device="cpu", seed=seed)
    if topo in ("rubble", "clutter"):
        return make_casbot02_bucket_env(num_envs=1, variant="23dof", terrain_kind="flat", num_tier1_box_slots=12, xml_path=xml, device="cpu", seed=seed)
    return make_casbot02_bucket_env(num_envs=1, variant="23dof", terrain_kind="flat", xml_path=xml, device="cpu", seed=seed)


def _build_casbot02_27dof_flat(
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    **kwargs: Any,
):
    xml = kwargs.get("xml_path") or resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_27dof"])
    return build_casbot02_flat_env(
        num_envs=num_envs,
        variant="27dof",
        device=device,
        seed=seed,
        auto_calibrate=auto_calibrate,
        use_gait_phase=bool(kwargs.get("use_gait_phase", True)),
        enable_deploy_dr=bool(kwargs.get("enable_deploy_dr", True)),
        xml_path=xml,
    )


def _play_casbot02_27dof_flat(topology: Optional[str] = None, seed: int = 42):
    return _build_casbot02_27dof_flat(num_envs=1, device="cpu", seed=seed)


def _build_casbot02_27dof_3topo(
    num_envs: int,
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    **kwargs: Any,
):
    xml = kwargs.get("xml_path") or resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_27dof"])
    return build_casbot02_3topo_env(
        num_envs=num_envs,
        variant="27dof",
        device=device,
        seed=seed,
        auto_calibrate=auto_calibrate,
        use_gait_phase=bool(kwargs.get("use_gait_phase", True)),
        enable_deploy_dr=bool(kwargs.get("enable_deploy_dr", True)),
        xml_path=xml,
    )


def _play_casbot02_27dof_3topo(topology: Optional[str] = None, seed: int = 42):
    xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_27dof"])
    topo = (topology or "flat").lower()
    if topo == "rough":
        return make_casbot02_bucket_env(num_envs=1, variant="27dof", terrain_kind="rough", xml_path=xml, device="cpu", seed=seed)
    if topo in ("rubble", "clutter"):
        return make_casbot02_bucket_env(num_envs=1, variant="27dof", terrain_kind="flat", num_tier1_box_slots=12, xml_path=xml, device="cpu", seed=seed)
    return make_casbot02_bucket_env(num_envs=1, variant="27dof", terrain_kind="flat", xml_path=xml, device="cpu", seed=seed)


register_task(
    TaskSpec(
        name="casbot02-23dof-flat",
        description="Casbot 02 23-DoF (ENCOS body) pure-proprioceptive flat locomotion",
        robot="casbot02_23dof",
        heterogeneous=False,
        num_buckets=1,
        topologies=["flat"],
        default_num_envs=8192,
        default_iters=400,
        hidden_dims=[256, 256, 128],
        actor_obs_key="policy",
        critic_obs_key="critic",
        build_env_fn=_build_casbot02_23dof_flat,
        build_cpu_play_env_fn=_play_casbot02_23dof_flat,
    )
)

register_task(
    TaskSpec(
        name="casbot02-23dof-3topo",
        description="Casbot 02 23-DoF heterogeneous 3-Topo (50% Flat / 25% Rough / 25% Box12 Rubble)",
        robot="casbot02_23dof",
        heterogeneous=True,
        num_buckets=3,
        topologies=["flat", "rough", "rubble"],
        default_num_envs=8192,
        default_iters=400,
        hidden_dims=[256, 256, 128],
        actor_obs_key="policy",
        critic_obs_key="critic",
        build_env_fn=_build_casbot02_23dof_3topo,
        build_cpu_play_env_fn=_play_casbot02_23dof_3topo,
    )
)

register_task(
    TaskSpec(
        name="casbot02-27dof-flat",
        description="Casbot 02 27-DoF full-body (incl. 3-DoF wrists) pure-proprioceptive flat locomotion",
        robot="casbot02_27dof",
        heterogeneous=False,
        num_buckets=1,
        topologies=["flat"],
        default_num_envs=8192,
        default_iters=400,
        hidden_dims=[256, 256, 128],
        actor_obs_key="policy",
        critic_obs_key="critic",
        build_env_fn=_build_casbot02_27dof_flat,
        build_cpu_play_env_fn=_play_casbot02_27dof_flat,
    )
)

register_task(
    TaskSpec(
        name="casbot02-27dof-3topo",
        description="Casbot 02 27-DoF full-body heterogeneous 3-Topo (50% Flat / 25% Rough / 25% Box12 Rubble)",
        robot="casbot02_27dof",
        heterogeneous=True,
        num_buckets=3,
        topologies=["flat", "rough", "rubble"],
        default_num_envs=8192,
        default_iters=400,
        hidden_dims=[256, 256, 128],
        actor_obs_key="policy",
        critic_obs_key="critic",
        build_env_fn=_build_casbot02_27dof_3topo,
        build_cpu_play_env_fn=_play_casbot02_27dof_3topo,
    )
)

register_task(
    TaskSpec(
        name="multi-embodiment",
        description="Cross-morphology Go1 12-DoF + G1-21 + G1-29 Cart with PerBucketRunningObsNormalizer",
        robot="go1+g1_21+g1_29",
        heterogeneous=True,
        num_buckets=3,
        topologies=["go1", "g1_21", "g1_29_cart"],
        default_num_envs=8192,
        default_iters=400,
        hidden_dims=[512, 256, 128],
        actor_obs_key="policy",
        critic_obs_key="critic",
        obs_normalization=False,
        build_env_fn=_build_multi_embodiment,
        build_cpu_play_env_fn=_play_multi_embodiment,
    )
)
