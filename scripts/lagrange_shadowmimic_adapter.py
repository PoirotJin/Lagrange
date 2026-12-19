#!/usr/bin/env python3
"""Decoupled Lagrange <-> ShadowMimic (PhysMimic v6_clean) Adapter.

Zero reverse dependencies:
  - `humalab.core` / `humalab.scene` never import `physmimic` or `supermimic`.
  - Unmodified `physmimic.mjlab_adapter.MJLabPhysMimicAdapter`, `physmimic.trainer.PhysMimicTrainer`,
    and `physmimic.evaluation.evaluate_policy_8metrics` run directly atop this bridge.

Implements the exact `SuperMimic` `MjlabAdapter` duck-typed contract on top of Lagrange's
isolated multi-bucket GPU runtime (MJWarp 4.1.0, Unitree G1-21DoF) for 4-topology heterogeneous
humanoid motion tracking (60% Flat, 20% Rough Heightfield, 10% Articulated Cart, 10% Box12 Clutter).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
from torch import Tensor
import warp as wp

from humalab.assets.robots import ActuatorGroupCfg, RobotAssetCfg
from humalab.core.actuators import ActuatorSim2RealCfg
from humalab.core.bucketed_env import BucketSpec
from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
from humalab.terrain import HeightfieldTerrainCfg


G1_21_JOINT_NAMES: Tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
)

G1_21_DEFAULT_POS: Dict[str, float] = {
    "left_hip_pitch_joint": -0.312, "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0, "left_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363, "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.312, "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0, "right_knee_joint": 0.669,
    "right_ankle_pitch_joint": -0.363, "right_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.0,
    "left_shoulder_yaw_joint": 0.0, "left_elbow_joint": 0.87,
    "right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": 0.0,
    "right_shoulder_yaw_joint": 0.0, "right_elbow_joint": 0.87,
}

G1_21_MOTION_BODY_NAMES: Tuple[str, ...] = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link",
    "right_shoulder_roll_link", "right_elbow_link",
)

G1_21_FOOT_NAMES: Tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def unitree_g1_21dof_cfg(xml_path: str) -> RobotAssetCfg:
    """Exact RMG/ShadowMimic G1-21DoF actuator & default pose specification."""
    groups = (
        ActuatorGroupCfg(
            name="g1_7520_14",
            joint_regexes=(r".*_hip_pitch_joint$", r".*_hip_yaw_joint$", r"^waist_yaw_joint$"),
            stiffness=40.179238, damping=2.557890, effort_limit=88.0, velocity_limit=32.0, armature=0.010177520, action_scale=1.0,
        ),
        ActuatorGroupCfg(
            name="g1_7520_22",
            joint_regexes=(r".*_hip_roll_joint$", r".*_knee_joint$"),
            stiffness=99.098428, damping=6.308802, effort_limit=139.0, velocity_limit=20.0, armature=0.025101925, action_scale=1.0,
        ),
        ActuatorGroupCfg(
            name="g1_ankle_parallel",
            joint_regexes=(r".*_ankle_pitch_joint$", r".*_ankle_roll_joint$"),
            stiffness=28.501246, damping=1.814446, effort_limit=50.0, velocity_limit=37.0, armature=0.007219450, action_scale=1.0,
        ),
        ActuatorGroupCfg(
            name="g1_5020_arms",
            joint_regexes=(r".*_shoulder_pitch_joint$", r".*_shoulder_roll_joint$", r".*_shoulder_yaw_joint$", r".*_elbow_joint$"),
            stiffness=14.250623, damping=0.907223, effort_limit=25.0, velocity_limit=37.0, armature=0.003609725, action_scale=1.0,
        ),
    )
    return RobotAssetCfg(
        name="unitree_g1_21dof",
        xml_path=str(xml_path),
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.76),
        init_joint_pos_regex={f"^{k}$": v for k, v in G1_21_DEFAULT_POS.items()},
        actuator_groups=groups,
        keep_joint_keywords=None,
        foot_geom_regex=r"^(left|right)_foot.*$",
        foot_body_regex=r"^(left|right)_ankle_roll_link$",
        root_body_name="pelvis",
        use_torque_actuators=True,
    )


def _quat_mul(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), dim=-1)


def _quat_apply(q: Tensor, v: Tensor) -> Tensor:
    qv = q[..., 1:4]
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + q[..., 0:1] * t + torch.cross(qv, t, dim=-1)


def _quat_conj(q: Tensor) -> Tensor:
    return torch.cat((q[..., 0:1], -q[..., 1:4]), dim=-1)


def _inverse_heading(q: Tensor) -> Tensor:
    # Yaw-only inverse quaternion (wxyz)
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = -0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


def _rotation_6d(q: Tensor) -> Tensor:
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + w * x)
    return torch.stack((r00, r10, r20, r01, r11, r21), dim=-1)


def _load_motion_manifest(manifest_path: str, device: torch.device) -> SimpleNamespace:
    """Load LAFAN1/UFO G1-21DoF motion manifest JSON + NPZ clips into contiguous GPU tensors."""
    mp = Path(manifest_path)
    meta = json.loads(mp.read_text(encoding="utf-8"))
    base_dir = mp.parent

    j_list, dq_list, bp_list, bq_list, bv_list, bw_list = [], [], [], [], [], []
    lengths, offsets, names = [], [], []
    cur_off = 0
    for entry in meta["clips"]:
        rel = entry["path"]
        fp = Path(rel) if Path(rel).is_absolute() else (base_dir / rel)
        arr = np.load(fp)
        T = int(arr["joint_pos"].shape[0])
        if T < 20:
            continue
        j_list.append(arr["joint_pos"].astype(np.float32))
        dq_list.append(arr["joint_vel"].astype(np.float32))
        bp_list.append(arr["body_pos_w"].astype(np.float32))
        bq_list.append(arr["body_quat_w"].astype(np.float32))
        bv_list.append(arr["body_lin_vel_w"].astype(np.float32))
        bw_list.append(arr["body_ang_vel_w"].astype(np.float32))
        lengths.append(T)
        offsets.append(cur_off)
        names.append(entry["name"])
        cur_off += T

    return SimpleNamespace(
        clip_names=tuple(names),
        clip_lengths=torch.tensor(lengths, dtype=torch.long, device=device),
        clip_offsets=torch.tensor(offsets, dtype=torch.long, device=device),
        joint_pos=torch.from_numpy(np.concatenate(j_list, axis=0)).to(device),
        joint_vel=torch.from_numpy(np.concatenate(dq_list, axis=0)).to(device),
        body_pos_w=torch.from_numpy(np.concatenate(bp_list, axis=0)).to(device),
        body_quat_w=torch.from_numpy(np.concatenate(bq_list, axis=0)).to(device),
        body_lin_vel_w=torch.from_numpy(np.concatenate(bv_list, axis=0)).to(device),
        body_ang_vel_w=torch.from_numpy(np.concatenate(bw_list, axis=0)).to(device),
    )


def _make_g1_21dof_bucket_env(
    *,
    num_envs: int,
    xml_path: str,
    terrain_kind: str,
    num_tier1_box_slots: int,
    with_tier2_cart: bool,
    nacon_per_world: int,
    njmax_per_world: int,
    naconmax_override: int,
    tier1_active_slots_per_env: Optional[List[int]],
    tier2_cart_active_mask: Optional[List[bool]],
    device: str,
    torch_stream: Optional[torch.cuda.Stream],
    seed: int,
) -> HumaLabManagerEnv:
    """Create one Lagrange HumaLabManagerEnv for G1-21DoF with direct q_target PD interface."""
    robot = unitree_g1_21dof_cfg(xml_path)
    # Use action_scale=1.0 and zero-offset default inside actuator so action = exact physical q_target!
    sim2real = ActuatorSim2RealCfg(
        max_delay_steps=0,
        direct_torque_mode=False,
        use_torque_speed_envelope=False,
    )
    terrain = HeightfieldTerrainCfg(
        kind=terrain_kind,
        rough_amplitude=0.025 if terrain_kind == "rough" else 0.0,
        seed=seed + 17,
    )
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=100.0,
        terrain=terrain,
        actuator_sim2real=sim2real,
        push=ExternalPushCfg(enabled=False),
        num_tier1_box_slots=num_tier1_box_slots,
        with_tier2_cart=with_tier2_cart,
        tier1_active_slots_per_env=tier1_active_slots_per_env,
        tier2_cart_active_mask=tier2_cart_active_mask,
        nacon_per_world=nacon_per_world,
        njmax_per_world=njmax_per_world,
        naconmax_override=naconmax_override,
        shared_pool_drop_policy="bucket",
        inactive_asset_policy="midair",
        use_fused_control_graph=True,
        sync_log=False,
        enable_amp_obs=False,
        compute_pre_reset_obs=False,
        use_masked_gpu_reset=False,
        use_direct_gpu_reset=True,
        device=device,
        seed=seed,
    )
    # Minimal dummy manager terms (ShadowMimic owns observations, rewards, and terminations)
    obs_terms = [
        ObservationTermCfg("q_p", lambda e: e.joint_pos, group="policy"),
        ObservationTermCfg("q_c", lambda e: e.joint_pos, group="critic"),
    ]
    rew_terms = [RewardTermCfg("zero", lambda e: torch.zeros(e.num_envs, device=e.device), weight=1.0)]
    term_terms = [TerminationTermCfg("never", lambda e: torch.zeros(e.num_envs, dtype=torch.bool, device=e.device))]

    env = HumaLabManagerEnv(
        cfg=cfg,
        obs_terms=obs_terms,
        reward_terms=rew_terms,
        termination_terms=term_terms,
        torch_stream=torch_stream,
    )
    # Zero out internal actuator default_joint_pos so `step(q_target)` tracks `q_target` directly!
    env.actuators.default_joint_pos.zero_()
    return env


class LagrangeSuperMimicBridge:
    """Thin decoupled bridge exposing Lagrange (Unified K=1 or Compiled Multi-Bucket K*=3)
    behind the exact duck-typed `SuperMimic` `MjlabAdapter` interface consumed by
    unmodified `MJLabPhysMimicAdapter` + `PhysMimicTrainer` (ShadowMimic v6_clean).
    """

    def __init__(
        self,
        *,
        mode: str,  # "lagrange" | "unified" | "flat_eval"
        motion_manifest: str,
        xml_path: str,
        num_envs: int = 4096,
        device: str = "cuda:0",
        seed: int = 42,
        evaluation: bool = False,
        topology_weights: Tuple[float, float, float, float] = (0.60, 0.20, 0.10, 0.10),
    ) -> None:
        self.mode = str(mode)
        self.xml_path = str(xml_path)
        self.num_envs = int(num_envs)
        self.action_dim = 21
        self.device = torch.device(device)
        self.evaluation = bool(evaluation)
        self.startup_only_context = True
        self.seed = int(seed)

        # 1. Load LAFAN1/UFO G1-21DoF reference motion clips onto GPU
        self.motion = _load_motion_manifest(motion_manifest, self.device)
        self.num_clips = int(self.motion.clip_lengths.numel())
        self.command = SimpleNamespace(motion=self.motion)

        # 2. Build Lagrange physics buckets (shared CUDA stream for zero-sync multi-bucket execution)
        w_f, w_r, w_c, w_b = topology_weights
        n_f = int(round(self.num_envs * w_f))
        n_r = int(round(self.num_envs * w_r))
        n_c = int(round(self.num_envs * w_c))
        n_b = self.num_envs - n_f - n_r - n_c
        n_b0 = n_f + n_c

        # Non-default CUDA stream required for Warp CUDA Graph capture; synced via GPU stream wait_stream (0 CPU sync)
        self.shared_stream = torch.cuda.Stream(device=self.device)
        self.buckets: List[HumaLabManagerEnv] = []
        self.bucket_gids: List[Tensor] = []
        self.bucket_names: List[str] = []

        # Exact matched total contact budget across Unified and Lagrange!
        c0 = aligned64(n_b0 * 24)
        c1 = aligned64(n_r * 24)
        c2 = aligned64(n_b * 108)
        self.c_total = c0 + c1 + c2

        if self.mode == "flat_eval":
            e = _make_g1_21dof_bucket_env(
                num_envs=self.num_envs, xml_path=self.xml_path, terrain_kind="flat",
                num_tier1_box_slots=0, with_tier2_cart=False,
                nacon_per_world=32, njmax_per_world=160, naconmax_override=aligned64(self.num_envs * 32),
                tier1_active_slots_per_env=None, tier2_cart_active_mask=None,
                device=device, torch_stream=self.shared_stream, seed=seed,
            )
            self.buckets = [e]
            self.bucket_gids = [torch.arange(self.num_envs, dtype=torch.long, device=self.device)]
            self.bucket_names = ["flat_eval"]
            self.topo_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        elif self.mode == "unified":
            e = _make_g1_21dof_bucket_env(
                num_envs=self.num_envs, xml_path=self.xml_path, terrain_kind="rough",
                num_tier1_box_slots=12, with_tier2_cart=True,
                nacon_per_world=max(16, self.c_total // self.num_envs), njmax_per_world=384,
                naconmax_override=self.c_total,
                tier1_active_slots_per_env=[0] * (n_b0 + n_r) + [12] * n_b,
                tier2_cart_active_mask=[False] * n_f + [True] * n_c + [False] * (n_r + n_b),
                device=device, torch_stream=self.shared_stream, seed=seed,
            )
            self.buckets = [e]
            self.bucket_gids = [torch.arange(self.num_envs, dtype=torch.long, device=self.device)]
            self.bucket_names = ["unified"]
            self.topo_id = torch.tensor([0] * n_f + [2] * n_c + [1] * n_r + [3] * n_b, dtype=torch.long, device=self.device)
        elif self.mode == "lagrange":
            # Compiled K*=3 partition: B0 Flat+Cart (70%), B1 Rough (20%), B2 Box12 (10%)
            b0 = _make_g1_21dof_bucket_env(
                num_envs=n_b0, xml_path=self.xml_path, terrain_kind="flat",
                num_tier1_box_slots=0, with_tier2_cart=True,
                nacon_per_world=24, njmax_per_world=160, naconmax_override=c0,
                tier1_active_slots_per_env=None, tier2_cart_active_mask=[False] * n_f + [True] * n_c,
                device=device, torch_stream=self.shared_stream, seed=seed,
            )
            b1 = _make_g1_21dof_bucket_env(
                num_envs=n_r, xml_path=self.xml_path, terrain_kind="rough",
                num_tier1_box_slots=0, with_tier2_cart=False,
                nacon_per_world=24, njmax_per_world=160, naconmax_override=c1,
                tier1_active_slots_per_env=None, tier2_cart_active_mask=None,
                device=device, torch_stream=self.shared_stream, seed=seed + 1,
            )
            b2 = _make_g1_21dof_bucket_env(
                num_envs=n_b, xml_path=self.xml_path, terrain_kind="flat",
                num_tier1_box_slots=12, with_tier2_cart=False,
                nacon_per_world=108, njmax_per_world=384, naconmax_override=c2,
                tier1_active_slots_per_env=[12] * n_b, tier2_cart_active_mask=None,
                device=device, torch_stream=self.shared_stream, seed=seed + 2,
            )
            self.buckets = [b0, b1, b2]
            self.bucket_gids = [
                torch.arange(0, n_b0, dtype=torch.long, device=self.device),
                torch.arange(n_b0, n_b0 + n_r, dtype=torch.long, device=self.device),
                torch.arange(n_b0 + n_r, self.num_envs, dtype=torch.long, device=self.device),
            ]
            self.bucket_names = ["b0_flat_cart", "b1_rough", "b2_box12"]
            self.topo_id = torch.tensor([0] * n_f + [2] * n_c + [1] * n_r + [3] * n_b, dtype=torch.long, device=self.device)
        else:
            raise ValueError(f"Unknown mode={mode!r}")

        # 3. Inspect MJWarp body / joint indices and wrap zero-copy kinematics views per bucket
        self._b_views: List[Dict[str, Any]] = []
        for b_env in self.buckets:
            mjm = b_env.mjm
            bnames = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(mjm.nbody)]
            tracked_bidx = [bnames.index(n) for n in G1_21_MOTION_BODY_NAMES]
            root_ids = [int(mjm.body_rootid[bi]) for bi in tracked_bidx]
            xquat_t = wp.to_torch(b_env.d.xquat)
            cvel_t = wp.to_torch(b_env.d.cvel)
            subcom_t = wp.to_torch(b_env.d.subtree_com)
            self._b_views.append({
                "env": b_env,
                "tracked_bidx": torch.tensor(tracked_bidx, dtype=torch.long, device=self.device),
                "tracked_rootid": torch.tensor(root_ids, dtype=torch.long, device=self.device),
                "xpos": b_env._xpos_t,
                "xquat": xquat_t,
                "cvel": cvel_t,
                "subtree_com": subcom_t,
            })

        # 4. Build exact v2_limits ActionInterfaceSpec & SuperMimic state/context layouts
        mjm0 = self.buckets[0].mjm
        j_lo = torch.tensor(mjm0.jnt_range[1:22, 0], dtype=torch.float32, device=self.device)
        j_hi = torch.tensor(mjm0.jnt_range[1:22, 1], dtype=torch.float32, device=self.device)
        def_q = torch.tensor([G1_21_DEFAULT_POS[n] for n in G1_21_JOINT_NAMES], dtype=torch.float32, device=self.device)
        mid = 0.5 * (j_lo + j_hi)
        half = 0.5 * (j_hi - j_lo) * 0.9
        soft_limits = torch.stack((mid - half, mid + half), dim=-1)  # [21, 2]

        self.action_interface_spec = {
            "version": "v2_limits",
            "joint_names": list(G1_21_JOINT_NAMES),
            "lower_rad": j_lo.cpu().tolist(),
            "upper_rad": j_hi.cpu().tolist(),
            "nominal_rad": def_q.cpu().tolist(),
            "mjcf_sha256": hashlib.sha256(Path(self.xml_path).read_bytes()).hexdigest(),
        }
        self._j_lo = j_lo
        self._j_hi = j_hi
        self._def_q = def_q

        self.state_layout: Dict[str, Tuple[int, int]] = {
            "root_pos": (0, 3),
            "root_rotation_6d": (3, 9),
            "root_lin_vel": (9, 12),
            "root_ang_vel": (12, 15),
            "joint_pos": (15, 36),
            "joint_vel": (36, 57),
            "body_pos": (57, 93),
            "body_rotation_6d": (93, 165),
            "body_lin_vel": (165, 201),
            "body_ang_vel": (201, 237),
            "previous_action": (237, 258),
        }
        self.reward_condition_dim = 237
        # 47-D context backing layout: geom_friction(3), encoder_bias(21), default_joint_pos(21), body_com(3)
        self.context_layout: Dict[str, Tuple[int, int]] = {
            "geom_friction": (0, 3),
            "encoder_bias": (3, 24),
            "default_joint_pos": (24, 45),
            "body_com": (45, 48),
        }
        self.runtime_spec: Dict[str, Any] = {
            "robot": "g1",
            "mjcf_path": self.xml_path,
            "joint_names": list(G1_21_JOINT_NAMES),
            "body_names": list(G1_21_MOTION_BODY_NAMES),
            "foot_body_names": list(G1_21_FOOT_NAMES),
            "state_layout": dict(self.state_layout),
            "context_layout": dict(self.context_layout),
            "action_interface_spec": self.action_interface_spec,
        }
        self.robot = SimpleNamespace(
            body_names=["torso_link"],
            data=SimpleNamespace(
                default_joint_pos=def_q.unsqueeze(0),
                soft_joint_pos_limits=soft_limits.unsqueeze(0),
            ),
        )

        # Import SuperMimic's pure-PyTorch G1Reward for exact reward parity
        from supermimic.analytic_reward import G1Reward
        self._g1_reward = G1Reward(self.state_layout, soft_limits).to(self.device)

        # 5. Pre-allocated global state & tracking buffers
        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.frame_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._previous_action = torch.zeros((self.num_envs, 21), dtype=torch.float32, device=self.device)
        self._env_spawn_xy_offset = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._context_buf = torch.zeros((self.num_envs, 48), dtype=torch.float32, device=self.device)
        self._context_buf[:, 0:3] = torch.tensor([0.8, 0.005, 0.0001], device=self.device)
        self._context_buf[:, 24:45] = def_q.unsqueeze(0)

        self._q_buf = torch.zeros((self.num_envs, 21), dtype=torch.float32, device=self.device)
        self._dq_buf = torch.zeros((self.num_envs, 21), dtype=torch.float32, device=self.device)
        self._bpos_buf = torch.zeros((self.num_envs, 12, 3), dtype=torch.float32, device=self.device)
        self._bquat_buf = torch.zeros((self.num_envs, 12, 4), dtype=torch.float32, device=self.device)
        self._blin_buf = torch.zeros((self.num_envs, 12, 3), dtype=torch.float32, device=self.device)
        self._bang_buf = torch.zeros((self.num_envs, 12, 3), dtype=torch.float32, device=self.device)
        self._valid_buf = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_state: Optional[Tensor] = None
        self.total_overflow_steps = 0
        self.total_control_steps = 0
        self._fault_steps_gpu = torch.zeros((), dtype=torch.long, device=self.device)

    @property
    def total_fault_env_steps(self) -> int:
        return int(self._fault_steps_gpu.item())

    def _clip_transform(self, clip_ids: Tensor) -> Tuple[Tensor, Tensor]:
        starts = self.motion.clip_offsets[clip_ids]
        origin = self.motion.body_pos_w[starts, 0].clone()
        origin[..., 2] = 0.0
        inv_h = _inverse_heading(self.motion.body_quat_w[starts, 0])
        return origin, inv_h

    def _action_to_q_target(self, act: Tensor) -> Tensor:
        a = act.clamp(-1.0, 1.0)
        u = self._def_q + torch.where(a >= 0.0, a * (self._j_hi - self._def_q), a * (self._def_q - self._j_lo))
        return torch.clamp(u, self._j_lo, self._j_hi)

    def _gather_kinematics(self) -> None:
        """Gather zero-copy MJWarp body poses & world velocities from all buckets into global buffers."""
        for bv, gids in zip(self._b_views, self.bucket_gids):
            b_env = bv["env"]
            bi = bv["tracked_bidx"]
            ri = bv["tracked_rootid"]
            self._q_buf[gids] = b_env._qpos_t[:, 7:28]
            self._dq_buf[gids] = b_env._qvel_t[:, 6:27]
            bp = bv["xpos"][:, bi, :]
            bq = bv["xquat"][:, bi, :]
            cv = bv["cvel"][:, bi, :]
            sc = bv["subtree_com"][:, ri, :]
            bang = cv[..., 0:3]
            blin = cv[..., 3:6] + torch.cross(bang, bp - sc, dim=-1)
            self._bpos_buf[gids] = bp
            self._bquat_buf[gids] = bq
            self._blin_buf[gids] = blin
            self._bang_buf[gids] = bang

    def _pack_state(self) -> Tensor:
        origin, heading = self._clip_transform(self.clip_ids)
        origin = origin + self._env_spawn_xy_offset
        body_heading = heading[:, None].expand(-1, 12, -1)
        rp = _quat_apply(heading, self._bpos_buf[:, 0, :] - origin)
        rr6 = _rotation_6d(_quat_mul(heading, self._bquat_buf[:, 0, :]))
        rlv = _quat_apply(heading, self._blin_buf[:, 0, :])
        rav = _quat_apply(heading, self._bang_buf[:, 0, :])
        bp = _quat_apply(body_heading, self._bpos_buf - origin[:, None]).flatten(-2)
        br6 = _rotation_6d(_quat_mul(body_heading, self._bquat_buf)).flatten(-2)
        blv = _quat_apply(body_heading, self._blin_buf).flatten(-2)
        bav = _quat_apply(body_heading, self._bang_buf).flatten(-2)
        return torch.cat((rp, rr6, rlv, rav, self._q_buf, self._dq_buf, bp, br6, blv, bav, self._previous_action), dim=-1)

    def _ref_condition(self, clip_ids: Tensor, frame_ids: Tensor) -> Tensor:
        idx = self.motion.clip_offsets[clip_ids] + frame_ids
        origin, heading = self._clip_transform(clip_ids)
        hb = heading[:, None].expand(-1, 12, -1)
        return torch.cat((
            _quat_apply(heading, self.motion.body_pos_w[idx, 0] - origin),
            _rotation_6d(_quat_mul(heading, self.motion.body_quat_w[idx, 0])),
            _quat_apply(heading, self.motion.body_lin_vel_w[idx, 0]),
            _quat_apply(heading, self.motion.body_ang_vel_w[idx, 0]),
            self.motion.joint_pos[idx],
            self.motion.joint_vel[idx],
            _quat_apply(hb, self.motion.body_pos_w[idx] - origin[:, None]).flatten(-2),
            _rotation_6d(_quat_mul(hb, self.motion.body_quat_w[idx])).flatten(-2),
            _quat_apply(hb, self.motion.body_lin_vel_w[idx]).flatten(-2),
            _quat_apply(hb, self.motion.body_ang_vel_w[idx]).flatten(-2),
        ), dim=-1)

    def _rsi_reset_envs(self, env_ids: Tensor, clip_id: Optional[int] = None) -> None:
        """Direct GPU Reference State Initialization (RSI) across all Lagrange buckets."""
        n = int(env_ids.numel())
        if n == 0:
            return
        if clip_id is not None:
            self.clip_ids[env_ids] = int(clip_id)
            self.frame_ids[env_ids] = 0
        else:
            self.clip_ids[env_ids] = torch.randint(0, self.num_clips, (n,), device=self.device)
            if self.evaluation:
                self.frame_ids[env_ids] = 0
            else:
                lens = self.motion.clip_lengths[self.clip_ids[env_ids]]
                max_f = (lens - 12).clamp_min(1)
                self.frame_ids[env_ids] = (torch.rand(n, device=self.device) * max_f.float()).long()

        self._previous_action[env_ids] = 0.0
        flat = self.motion.clip_offsets[self.clip_ids[env_ids]] + self.frame_ids[env_ids]
        rpos = self.motion.body_pos_w[flat, 0].clone()
        rquat = self.motion.body_quat_w[flat, 0]
        rlin = self.motion.body_lin_vel_w[flat, 0]
        rang = self.motion.body_ang_vel_w[flat, 0]
        rq = self.motion.joint_pos[flat]
        rdq = self.motion.joint_vel[flat]

        # Build fast lookup from global env_id -> position in env_ids
        is_rst = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        is_rst[env_ids] = True
        pos_in_rst = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        pos_in_rst[env_ids] = torch.arange(n, dtype=torch.long, device=self.device)

        cur_stream = torch.cuda.current_stream(self.device)
        self.shared_stream.wait_stream(cur_stream)
        with torch.cuda.stream(self.shared_stream):
            for bv, gids in zip(self._b_views, self.bucket_gids):
                b_env = bv["env"]
                b_mask = is_rst[gids]
                if not bool(b_mask.any()):
                    continue
                loc_ids = b_mask.nonzero(as_tuple=False).flatten()
                glob_ids = gids[loc_ids]
                src_idx = pos_in_rst[glob_ids]

                # Terrain height offset so RSI never spawns embedded in rough heightfield
                px = rpos[src_idx, 0]
                py = rpos[src_idx, 1]
                if b_env.height_scanner is not None:
                    gz = b_env.height_scanner.sample_footprint_max(px, py, 0.14, 0.14) + 0.01
                else:
                    gz = torch.zeros_like(px)
                self._env_spawn_xy_offset[glob_ids, 0] = 0.0
                self._env_spawn_xy_offset[glob_ids, 1] = 0.0
                self._env_spawn_xy_offset[glob_ids, 2] = gz

                # Clear solver state directly on GPU (zero host sync!)
                b_env._qacc_t[loc_ids] = 0.0
                if b_env._qacc_warmstart_t is not None:
                    b_env._qacc_warmstart_t[loc_ids] = 0.0
                if b_env._qfrc_applied_t is not None:
                    b_env._qfrc_applied_t[loc_ids] = 0.0
                if b_env._xfrc_applied_t is not None:
                    b_env._xfrc_applied_t[loc_ids] = 0.0
                if b_env._overflow_t is not None:
                    b_env._overflow_t[loc_ids] = 0
                b_env._ctrl_t[loc_ids] = 0.0
                b_env.episode_length_buf[loc_ids] = 0

                # Write RSI root & 21-DoF joint state
                b_env._qpos_t[loc_ids, 0:2] = rpos[src_idx, 0:2]
                b_env._qpos_t[loc_ids, 2] = rpos[src_idx, 2] + gz
                b_env._qpos_t[loc_ids, 3:7] = rquat[src_idx]
                b_env._qpos_t[loc_ids, 7:28] = rq[src_idx]
                b_env._qvel_t[loc_ids, 0:3] = rlin[src_idx]
                # MuJoCo freejoint qvel[3:6] is body-local angular velocity; motion.body_ang_vel_w is world-frame
                b_env._qvel_t[loc_ids, 3:6] = _quat_apply(_quat_conj(rquat[src_idx]), rang[src_idx])
                b_env._qvel_t[loc_ids, 6:27] = rdq[src_idx]

                # Position heterogeneous props cleanly around the motion corridor (active vs midair parked!)
                if b_env.tier2_cart_qpos_id is not None:
                    cid = b_env.tier2_cart_qpos_id
                    vid = b_env.tier2_cart_qvel_id
                    if b_env._tier2_cart_active_t is not None:
                        c_act = b_env._tier2_cart_active_t[loc_ids]
                    else:
                        c_act = torch.ones_like(px, dtype=torch.bool)
                    c_x = torch.where(c_act, px + 1.8, torch.full_like(px, 60.0))
                    b_env._qpos_t[loc_ids, cid] = c_x
                    if cid + 1 < b_env._qpos_t.shape[1]:
                        b_env._qpos_t[loc_ids, cid + 1] = 0.0
                    if vid is not None:
                        b_env._qvel_t[loc_ids, vid : vid + 2] = 0.0
                if b_env.tier1_box_qpos_starts:
                    for s_idx, qid in enumerate(b_env.tier1_box_qpos_starts):
                        act_s = b_env.tier1_slot_active[loc_ids, s_idx] > 0.5
                        ang = (2.0 * math.pi * s_idx) / max(1, len(b_env.tier1_box_qpos_starts))
                        rad = 1.65 + 0.35 * (s_idx % 3)
                        bx = px + rad * math.cos(ang)
                        by = py + rad * math.sin(ang)
                        if b_env.height_scanner is not None:
                            bz = b_env.height_scanner.sample_footprint_max(bx, by, 0.14, 0.14) + 0.14
                        else:
                            bz = torch.full_like(bx, 0.14)
                        b_env._qpos_t[loc_ids, qid + 0] = torch.where(act_s, bx, torch.full_like(bx, 60.0 + 1.5 * s_idx))
                        b_env._qpos_t[loc_ids, qid + 1] = torch.where(act_s, by, torch.full_like(by, 60.0))
                        b_env._qpos_t[loc_ids, qid + 2] = torch.where(act_s, bz, torch.full_like(bz, 500.0))
                        b_env._qpos_t[loc_ids, qid + 3] = 1.0
                        b_env._qpos_t[loc_ids, qid + 4 : qid + 7] = 0.0
                        vq = b_env.tier1_box_qvel_starts[s_idx]
                        b_env._qvel_t[loc_ids, vq : vq + 6] = 0.0

                # Recompute forward kinematics & body velocities on GPU
                with wp.ScopedDevice(b_env.wp_device), wp.ScopedStream(b_env.wp_stream):
                    mjw.kinematics(b_env.m, b_env.d)
                    mjw.com_pos(b_env.m, b_env.d)
                    mjw.com_vel(b_env.m, b_env.d)

        cur_stream.wait_stream(self.shared_stream)
        self._gather_kinematics()

    def _snapshot(self) -> Dict[str, Tensor]:
        state = self._pack_state().detach()
        self._last_state = state
        return {
            "state": state,
            "observation": state[:, :69],  # unused by MJLabPhysMimicAdapter (uses DiffObsBuilder on s_bar)
            "context": self._context_buf,
            "clip_id": self.clip_ids.detach().clone(),
            "frame_id": self.frame_ids.detach().clone(),
        }

    @contextmanager
    def training_collection(self, current: Any) -> Iterator[None]:
        yield

    def reset(self, *, seed: Optional[int] = None, clip_id: Optional[int] = None) -> Dict[str, Tensor]:
        if seed is not None:
            torch.manual_seed(seed)
        for b_env in self.buckets:
            b_env.reset(seed=seed)
        self._rsi_reset_envs(torch.arange(self.num_envs, dtype=torch.long, device=self.device), clip_id=clip_id)
        return self._snapshot()

    def step(self, action_plant: Tensor) -> Dict[str, Any]:
        pre_state = self._last_state
        if pre_state is None:
            raise RuntimeError("Call reset() before step().")
        pre_clip = self.clip_ids.clone()
        pre_frame = self.frame_ids.clone()

        act = action_plant.detach().to(self.device).clamp(-1.0, 1.0)
        q_target = self._action_to_q_target(act)

        # Step all Lagrange buckets on shared CUDA stream via 100% public HumaLabManagerEnv.step()
        self.total_control_steps += 1
        cur_stream = torch.cuda.current_stream(self.device)
        self.shared_stream.wait_stream(cur_stream)
        for bv, gids in zip(self._b_views, self.bucket_gids):
            b_env = bv["env"]
            _, _, _, _, ex = b_env.step(q_target[gids])
            self._valid_buf[gids] = ex["step_valid_mask"]
        cur_stream.wait_stream(self.shared_stream)
        self._fault_steps_gpu.add_((~self._valid_buf).sum())

        self._previous_action.copy_(act)
        self._gather_kinematics()
        next_state = self._pack_state().detach()

        # Exact SuperMimic G1Reward & anchor termination on pre-reset physical next_state
        cond = self._ref_condition(pre_clip, pre_frame)
        reward = self._g1_reward(pre_state, next_state, act, cond).detach()
        # Lagrange compat_timeout fault contract: zero reward, non-terminal boundary reset
        fault = ~self._valid_buf
        reward = torch.where(self._valid_buf, reward, torch.zeros_like(reward))

        # Anchor height (0.25m) + orientation tilt (0.80) termination (true physical fall only)
        e_z = (cond[:, 2] - next_state[:, 2]).abs()
        # root_rotation_6d -> R[:, 2, 2] via cross product of first two columns
        c0_cur, c1_cur = next_state[:, 3:6], next_state[:, 6:9]
        c0_ref, c1_ref = cond[:, 3:6], cond[:, 6:9]
        rz_cur = c0_cur[:, 0] * c1_cur[:, 1] - c0_cur[:, 1] * c1_cur[:, 0]
        rz_ref = c0_ref[:, 0] * c1_ref[:, 1] - c0_ref[:, 1] * c1_ref[:, 0]
        e_tilt = (rz_ref - rz_cur).abs()
        terminated = ((e_z > 0.25) | (e_tilt > 0.80)) & self._valid_buf

        next_frame = pre_frame + 1
        lens = self.motion.clip_lengths[pre_clip]
        clip_end = next_frame >= lens
        self.frame_ids = torch.minimum(next_frame, lens - 1)
        boundary = terminated | clip_end | fault

        reset_ids = boundary.nonzero(as_tuple=False).flatten()
        if reset_ids.numel() > 0:
            self._rsi_reset_envs(reset_ids)

        after_snap = self._snapshot()
        return {
            "next_state": next_state,
            "action": act,
            "reward": reward,
            "terminated": terminated,
            "boundary": boundary,
            "clip_end": clip_end,
            "snapshot": after_snap,
            "step_valid_mask": self._valid_buf.clone(),
        }

    def close(self) -> None:
        self.buckets.clear()
        self._b_views.clear()
