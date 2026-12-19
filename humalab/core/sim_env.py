"""Universal Manager-Based GPU Environment (HumaLab Core v1.1 + v1.2).

Single unified GPU simulation runtime backed by MuJoCo Warp 4.1 + CUDA Graph capture that
runs ANY embodiment (CartPole, Unitree Go1 12-DoF, Unitree G1 29-DoF) and ANY task
(Velocity Locomotion, Rough Heightfield, Tier-1 Rigid Props, Tier-2 Articulated Cart,
DeepMimic, AMP, SuperMimic) via pluggable Observation/Reward/Termination/Command/Event
Managers, Sim2RealActuatorBank, Contact Health Telemetry, and CPU Golden Parity checks.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from ..assets.robots import (
    CompiledRobotMetadata,
    RobotAssetCfg,
    build_robot_spec,
    cartpole_cfg,
    extract_robot_metadata,
    unitree_g1_29dof_cfg,
    unitree_go1_cfg,
)
from ..contact.sensor import ContactSensor, ContactSensorCfg
from ..contact.telemetry import ContactHealthMonitor
from ..motion.motion_lib import (
    GPUMotionLibrary,
    extract_amp_obs,
    quat_angle_diff,
    quat_rotate_inverse,
)
from ..terrain.heightfield import (
    GPUTerrainHeightScanner,
    HeightfieldTerrainCfg,
    build_multi_terrain_heightfield,
    inject_heightfield_into_spec,
)
from .actuators import (
    ActuatorSim2RealCfg,
    ExternalPushCfg,
    ExternalPushScheduler,
    Sim2RealActuatorBank,
)
from .capabilities import MJWarpCapabilities, StepResult, resolve_backend_and_device
from .managers import (
    CommandManager,
    EventManager,
    EventTermCfg,
    ObservationManager,
    ObservationTermCfg,
    RewardManager,
    RewardTermCfg,
    TerminationManager,
    TerminationTermCfg,
    UniformVelocityCommand,
)

try:
    import mujoco_warp as mjw  # type: ignore
    import warp as wp  # type: ignore

    _HAS_MJWARP = True
except ImportError:
    mjw = None
    wp = None
    _HAS_MJWARP = False


@dataclass
class ManagerEnvCfg:
    """Unified declarative configuration for HumaLabManagerEnv."""

    robot: RobotAssetCfg
    num_envs: int = 512
    episode_length_s: float = 10.0
    terrain: HeightfieldTerrainCfg = field(default_factory=HeightfieldTerrainCfg)
    actuator_sim2real: ActuatorSim2RealCfg = field(default_factory=ActuatorSim2RealCfg)
    push: ExternalPushCfg = field(default_factory=ExternalPushCfg)
    # Tier-1 rigid box prop slots & Tier-2 articulated cart (for bucketed heterogeneous training)
    num_tier1_box_slots: int = 0
    tier1_box_half_size: float = 0.16
    tier1_box_mass: float = 2.5
    tier1_box_spawn_prob: float = 0.7  # Set 1.0 for exact deterministic object-count scenes (e.g. tabletop manipulation)
    with_tier2_cart: bool = False
    tier2_cart_active_mask: Optional[List[bool]] = None  # Per-env mask when coalescing art+noart buckets
    tier1_active_slots_per_env: Optional[List[int]] = None  # Per-env active box count when coalescing
    # Declarative custom rigid objects / articulated props / MjSpec hook (via lagrange.scene.SceneSpec)
    custom_rigid_objects: Sequence[Any] = ()
    custom_articulations: Sequence[Any] = ()
    spec_modifier: Optional[Callable[[mujoco.MjSpec], None]] = None
    # Contact capacity hygiene
    nacon_per_world: int = 64
    njmax_per_world: int = 256
    naconmax_override: Optional[int] = None
    shared_pool_drop_policy: str = "bucket"  # "bucket" (conservative) or "per_world" (native-bit control)
    enable_sleep: bool = False  # MuJoCo 4.1+ island sleeping (for strongest single-pool baseline comparison)
    inactive_asset_policy: str = "parked"  # "parked" | "midair" (pinned z=500m zero-contact) | "sleep" (mjENBL_SLEEP)
    use_fused_control_graph: bool = True  # R2: fuse decimation substeps + PD + peaks + kinematics into 1 CUDA Graph
    sync_log: bool = False  # Keep off during GPU RL training so single-pool & bucketed envs have identical zero-sync parity
    enable_amp_obs: bool = False  # Only extract AMP transitions when needed (avoids 3x redundant AMP passes in pure PPO)
    compute_pre_reset_obs: bool = False  # Only compute extra pre-reset obs when trainer consumes final_obs
    use_masked_gpu_reset: bool = False  # Keep False by default: mjw.reset_data runs eagerly on all N worlds every step if True
    use_direct_gpu_reset: bool = True  # Direct GPU tensor reset (avoids ~20ms/bucket mjw.reset_data stall; symmetric for Unified & Lagrange)
    # General GPU/CPU body contact sensor exposed to Manager API
    contact_sensor: ContactSensorCfg = field(default_factory=ContactSensorCfg)
    # Optional GPU Motion Library (DeepMimic / AMP / SuperMimic)
    motion_lib: Optional[GPUMotionLibrary] = None
    use_rsi: bool = False
    device: str = "cuda:0"
    seed: int = 42


def _set_joint_damping(joint: Any, val: float) -> None:
    """Handle both MuJoCo 3.x scalar damping and MuJoCo 4.1+ 3-element damping arrays."""
    try:
        joint.damping = float(val)
    except TypeError:
        joint.damping = [float(val), 0.0, 0.0]


def _inject_tier1_and_tier2_props(
    spec: mujoco.MjSpec,
    num_box_slots: int,
    with_cart: bool,
    box_half_size: float = 0.16,
    box_mass: float = 2.5,
) -> Tuple[List[str], List[str], Optional[str]]:
    """Attach Tier-1 rigid free-box prop slots (with isolated parking platform) and/or Tier-2 cart."""
    box_body_names: List[str] = []
    box_geom_names: List[str] = []
    if num_box_slots > 0:
        # Solid isolated parking platform far from robot workspace so inactive boxes never penetrate
        # a plane at z=-50 or fall off finite heightfields (P0-2 / GPT-6.3 correction)
        park = spec.worldbody.add_geom()
        park.name = "tier1_parking_platform"
        park.type = mujoco.mjtGeom.mjGEOM_BOX
        park.pos = [40.0 + 0.5 * num_box_slots, 40.0, -0.05]
        park.size = [max(4.0, 1.5 * num_box_slots), 4.0, 0.05]
        park.friction = [0.9, 0.005, 0.0001]
        park.rgba = [0.5, 0.5, 0.5, 0.4]
        park.contype = 1
        park.conaffinity = 1

    base_x = 1.75 if with_cart else 1.10
    for s in range(num_box_slots):
        b = spec.worldbody.add_body()
        b.name = f"tier1_box_slot_{s}"
        b.pos = [base_x + 0.55 * s, 0.0, 0.20]
        j = b.add_joint()
        j.name = f"tier1_box_free_{s}"
        j.type = mujoco.mjtJoint.mjJNT_FREE
        g = b.add_geom()
        g.name = f"tier1_box_geom_{s}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        hs = float(box_half_size)
        g.size = [hs, hs, hs]
        g.mass = float(box_mass)
        g.friction = [0.8, 0.005, 0.0001]
        g.rgba = [0.85, 0.55, 0.20, 1.0]
        g.contype = 1
        g.conaffinity = 1
        box_body_names.append(b.name)
        box_geom_names.append(g.name)

    cart_joint_name: Optional[str] = None
    if with_cart:
        cart = spec.worldbody.add_body()
        cart.name = "tier2_cart_base"
        cart.pos = [1.0, 0.0, 0.45]
        jx = cart.add_joint()
        jx.name = "tier2_cart_slide_x"
        jx.type = mujoco.mjtJoint.mjJNT_SLIDE
        jx.axis = [1.0, 0.0, 0.0]
        jx.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
        _set_joint_damping(jx, 2.0)
        g_base = cart.add_geom()
        g_base.name = "tier2_cart_chassis"
        g_base.type = mujoco.mjtGeom.mjGEOM_BOX
        g_base.size = [0.22, 0.30, 0.35]
        g_base.mass = 8.0
        g_base.rgba = [0.25, 0.65, 0.55, 1.0]
        g_base.contype = 1
        g_base.conaffinity = 1

        handle = cart.add_body()
        handle.name = "tier2_cart_handle"
        handle.pos = [-0.25, 0.0, 0.35]
        jh = handle.add_joint()
        jh.name = "tier2_cart_handle_hinge"
        jh.type = mujoco.mjtJoint.mjJNT_HINGE
        jh.axis = [0.0, 1.0, 0.0]
        jh.range = [-0.4, 0.4]
        jh.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
        _set_joint_damping(jh, 0.5)
        gh = handle.add_geom()
        gh.name = "tier2_cart_bar"
        gh.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        gh.size = [0.025, 0.25, 0.0]
        gh.mass = 0.8
        gh.rgba = [0.9, 0.85, 0.25, 1.0]
        cart_joint_name = jx.name

    return box_body_names, box_geom_names, cart_joint_name


class HumaLabManagerEnv:
    """Universal Manager-Based GPU Environment (MuJoCo Warp 4.1 + CUDA Graph)."""

    def __init__(
        self,
        cfg: ManagerEnvCfg,
        obs_terms: Sequence[ObservationTermCfg],
        reward_terms: Sequence[RewardTermCfg],
        termination_terms: Sequence[TerminationTermCfg],
        command_manager: Optional[CommandManager] = None,
        event_terms: Sequence[EventTermCfg] = (),
        stream: Any = None,
        torch_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs = int(cfg.num_envs)
        self.sim_dt = float(cfg.robot.sim_dt)
        raw_ratio = float(cfg.robot.control_dt) / self.sim_dt
        dec = int(round(raw_ratio))
        if dec < 1 or abs(raw_ratio - dec) > 1e-4:
            raise ValueError(
                f"control_dt ({cfg.robot.control_dt}) must be a positive integer multiple of sim_dt ({self.sim_dt}); "
                f"got ratio={raw_ratio:.6f} (N26)."
            )
        self.decimation = dec
        self.dt = self.sim_dt * self.decimation
        self.max_episode_steps = max(1, int(round(cfg.episode_length_s / self.dt)))

        # Seed Python/NumPy/Torch RNGs deterministically (P2-47)
        torch.manual_seed(int(cfg.seed))
        np.random.seed(int(cfg.seed) & 0xFFFFFFFF)

        # Single centralized backend & MJWarp capability resolution (N27)
        self.caps: MJWarpCapabilities = resolve_backend_and_device(cfg.device)
        self.use_gpu = self.caps.backend == "mjwarp"
        self.device = self.caps.device
        self._cur_add_noise = True

        # 1. Build standalone MjSpec: Robot + Terrain + Tier-1/Tier-2 Props + Optional Custom SceneSpec Objects
        spec = build_robot_spec(cfg.robot)
        self.z_map, self.half_x, self.half_y = build_multi_terrain_heightfield(cfg.terrain)
        has_custom_scene = bool(cfg.custom_rigid_objects or cfg.custom_articulations or cfg.spec_modifier is not None)
        if cfg.robot.floating_base or cfg.num_tier1_box_slots > 0 or cfg.with_tier2_cart or has_custom_scene:
            inject_heightfield_into_spec(spec, cfg.terrain, self.z_map, self.half_x, self.half_y)

        self.tier1_box_bodies, self.tier1_box_geoms, self.tier2_cart_joint = _inject_tier1_and_tier2_props(
            spec,
            cfg.num_tier1_box_slots,
            cfg.with_tier2_cart,
            box_half_size=cfg.tier1_box_half_size,
            box_mass=cfg.tier1_box_mass,
        )

        self._injected_scene_meta: Dict[str, Dict[str, Any]] = {}
        if has_custom_scene:
            from ..scene.spec import inject_scene_objects_into_mjspec

            self._injected_scene_meta = inject_scene_objects_into_mjspec(
                spec,
                rigid_objects=cfg.custom_rigid_objects,
                articulations=cfg.custom_articulations,
                spec_modifier=cfg.spec_modifier,
            )

        self.mjm: mujoco.MjModel = spec.compile()
        self.scene_objects: Dict[str, Any] = {}
        if self._injected_scene_meta:
            from ..scene.spec import resolve_scene_object_handles

            self.scene_objects = resolve_scene_object_handles(self.mjm, self._injected_scene_meta)
        self.meta: CompiledRobotMetadata = extract_robot_metadata(self.mjm, cfg.robot)
        self.num_actions = int(self.mjm.nu)
        self.nu = self.num_actions
        self.nq = int(self.mjm.nq)
        self.nv = int(self.mjm.nv)
        self.root_qpos_adr = int(self.meta.root_qpos_adr)
        self.root_qvel_adr = int(self.meta.root_qvel_adr)

        # Tier-1 box qpos/qvel & geom/body indices for zero-recapture rebinding
        self.tier1_box_qpos_starts: List[int] = []
        self.tier1_box_qvel_starts: List[int] = []
        self.tier1_box_body_ids: List[int] = []
        self.tier1_box_geom_ids: List[int] = []
        for s in range(cfg.num_tier1_box_slots):
            jid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")
            bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, f"tier1_box_slot_{s}")
            gid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, f"tier1_box_geom_{s}")
            self.tier1_box_qpos_starts.append(int(self.mjm.jnt_qposadr[jid]))
            self.tier1_box_qvel_starts.append(int(self.mjm.jnt_dofadr[jid]))
            self.tier1_box_body_ids.append(int(bid))
            self.tier1_box_geom_ids.append(int(gid))

        self.tier2_cart_qpos_id: Optional[int] = None
        self.tier2_cart_qvel_id: Optional[int] = None
        if self.tier2_cart_joint is not None:
            cjid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_JOINT, self.tier2_cart_joint)
            self.tier2_cart_qpos_id = int(self.mjm.jnt_qposadr[cjid])
            self.tier2_cart_qvel_id = int(self.mjm.jnt_dofadr[cjid])

        self.inactive_asset_policy = str(cfg.inactive_asset_policy)
        if self.inactive_asset_policy not in ("parked", "midair", "sleep"):
            raise ValueError(
                f"inactive_asset_policy must be one of ('parked', 'midair', 'sleep'), got {self.inactive_asset_policy!r}"
            )
        if cfg.enable_sleep or self.inactive_asset_policy == "sleep":
            sleep_bit = getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", None)
            if sleep_bit is not None:
                self.mjm.opt.enableflags |= int(sleep_bit)

        # 2. Initialize Physics Backend (GPU MuJoCo Warp + Non-Default Unified Torch/Warp Stream, or CPU fallback)
        if cfg.naconmax_override is not None:
            self.naconmax = max(1, int(cfg.naconmax_override))
        else:
            self.naconmax = max(64, int(cfg.nacon_per_world * self.num_envs))
        self.njmax = int(cfg.njmax_per_world)
        self.graph_capture_count = 0
        self.torch_stream: Optional[torch.cuda.Stream] = None
        self.wp_stream: Any = None
        self._done_event: Optional[torch.cuda.Event] = None
        self._caller_event: Optional[torch.cuda.Event] = None
        self._step_graph: Any = None
        self._kinematics_graph: Any = None
        self._control_step_graph: Any = None
        self._fused_graph_enabled: bool = False
        self._fused_graph_error: Optional[str] = None
        self._has_drag: bool = (
            cfg.actuator_sim2real.coulomb_friction_range[1] > 0.0
            or cfg.actuator_sim2real.viscous_damping_range[1] > 0.0
        )

        # 3. Core Indexing, Default Pose & Actuator Bank (initialized before CUDA Graph capture so R2 can fuse PD+substeps!)
        self.joint_qpos_ids = torch.tensor(self.meta.joint_qpos_ids, dtype=torch.long, device=self.device)
        self.joint_qvel_ids = torch.tensor(self.meta.joint_qvel_ids, dtype=torch.long, device=self.device)
        # Fast contiguous slice detection for zero-copy joint_pos / joint_vel views (symmetric for Unified & Lagrange)
        _jq = list(self.meta.joint_qpos_ids)
        _jv = list(self.meta.joint_qvel_ids)
        self._joint_qpos_slice: Optional[slice] = (
            slice(_jq[0], _jq[-1] + 1) if (len(_jq) > 0 and _jq == list(range(_jq[0], _jq[-1] + 1))) else None
        )
        self._joint_qvel_slice: Optional[slice] = (
            slice(_jv[0], _jv[-1] + 1) if (len(_jv) > 0 and _jv == list(range(_jv[0], _jv[-1] + 1))) else None
        )
        self._gravity_vec = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._gravity_vec[:, 2] = -1.0
        self._cached_root_lin_vel_b: Optional[torch.Tensor] = None
        self._cached_proj_grav: Optional[torch.Tensor] = None
        self._cached_terrain_h: Optional[torch.Tensor] = None
        self._cached_hscan_clean: Optional[torch.Tensor] = None
        self._zeros_n = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._ones_n = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self._zero_i64_1 = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.all_dof_qpos_ids = torch.tensor(self.meta.all_dof_qpos_ids, dtype=torch.long, device=self.device)
        self.all_dof_qvel_ids = torch.tensor(self.meta.all_dof_qvel_ids, dtype=torch.long, device=self.device)
        self.default_qpos = torch.tensor(self.meta.default_qpos, dtype=torch.float32, device=self.device)
        self.default_joint_pos = torch.tensor(self.meta.default_joint_pos, dtype=torch.float32, device=self.device)
        self.foot_body_ids = torch.tensor(self.meta.foot_body_ids, dtype=torch.long, device=self.device)

        self.actuators = Sim2RealActuatorBank(
            num_envs=self.num_envs,
            kp=torch.tensor(self.meta.kp),
            kd=torch.tensor(self.meta.kd),
            effort_limit=torch.tensor(self.meta.effort_limit),
            velocity_limit=torch.tensor(self.meta.velocity_limit),
            default_joint_pos=self.default_joint_pos,
            action_scale=torch.tensor(self.meta.action_scale),
            cfg=cfg.actuator_sim2real,
            device=self.device,
            actuator_mode=self.meta.actuator_mode,
        )
        self._delayed_act_buf = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float32, device=self.device)
        self._peak_nacon_t = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._peak_nefc_t = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        # Cross-step high-water marks read by MonotonicHighWaterGuard at rollout boundaries (never zeroed per step)
        self._guard_peak_nacon_t = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._guard_peak_nefc_t = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self._resize_hooks: List[Any] = []
        self._accum_overflow_t = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        # Pre-allocate Tier-1 activity & midair-pin constants BEFORE CUDA Graph capture so midair pinning is fused!
        self.tier1_slot_active = torch.ones((self.num_envs, max(1, cfg.num_tier1_box_slots)), dtype=torch.float32, device=self.device)
        self._midair_box_qpos_consts: List[torch.Tensor] = [
            torch.tensor([60.0 + 1.5 * s, 60.0, 500.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device).unsqueeze(0)
            for s in range(cfg.num_tier1_box_slots)
        ]
        self._midair_box_qvel_zero = torch.zeros((1, 6), dtype=torch.float32, device=self.device)

        t0 = time.perf_counter()
        if self.use_gpu:
            wp.init()
            self.wp_device = wp.get_device(str(self.device))
            # Always use a non-default unified Torch/Warp stream pair (eliminates Torch<->Warp data races! P0-8)
            if torch_stream is not None:
                self.torch_stream = torch_stream
                self.wp_stream = wp.stream_from_torch(self.torch_stream)
            elif stream is not None:
                self.wp_stream = stream
                self.torch_stream = torch.cuda.ExternalStream(stream.cuda_stream, device=self.device)
            else:
                self.torch_stream = torch.cuda.Stream(device=self.device)
                self.wp_stream = wp.stream_from_torch(self.torch_stream)
            self._done_event = torch.cuda.Event()
            self._caller_event = torch.cuda.Event()

            with wp.ScopedDevice(self.wp_device):
                # Expand per-world model fields before CUDA Graph capture when supported (MJWarp 4.1+)
                if self.caps.has_put_model_batch_sizes:
                    batch_sizes = {
                        "geom_friction": self.num_envs,
                        "geom_solref": self.num_envs,
                        "body_mass": self.num_envs,
                        "body_inertia": self.num_envs,
                    }
                    self.m = mjw.put_model(self.mjm, batch_sizes=batch_sizes)
                else:
                    self.m = mjw.put_model(self.mjm)
                if hasattr(self.m.opt, "warn_overflow"):
                    self.m.opt.warn_overflow = 0
                self.d = mjw.make_data(self.mjm, nworld=self.num_envs, naconmax=self.naconmax, njmax=self.njmax)
                self._qpos_t = wp.to_torch(self.d.qpos)
                self._qvel_t = wp.to_torch(self.d.qvel)
                self._qacc_t = wp.to_torch(self.d.qacc)
                self._qacc_warmstart_t = wp.to_torch(self.d.qacc_warmstart) if hasattr(self.d, "qacc_warmstart") else None
                self._qfrc_applied_t = wp.to_torch(self.d.qfrc_applied) if hasattr(self.d, "qfrc_applied") else None
                self._xfrc_applied_t = wp.to_torch(self.d.xfrc_applied) if hasattr(self.d, "xfrc_applied") else None
                self._act_t = wp.to_torch(self.d.act) if (hasattr(self.d, "act") and self.mjm.na > 0) else None
                self._ctrl_t = wp.to_torch(self.d.ctrl)
                self._xpos_t = wp.to_torch(self.d.xpos)
                self._nacon_t = wp.to_torch(self.d.nacon)
                self._nefc_t = wp.to_torch(self.d.nefc)
                self._overflow_t = wp.to_torch(self.d.overflow) if hasattr(self.d, "overflow") else None

                # General GPU contact sensor (initialized before CUDA Graph capture so substep forces are fused)
                self.contact_sensor = ContactSensor(
                    mjm=self.mjm,
                    num_envs=self.num_envs,
                    decimation=self.decimation,
                    device=self.device,
                    cfg=cfg.contact_sensor,
                    use_gpu=True,
                    wp_device=self.wp_device,
                    mjw_model=self.m,
                    mjw_data=self.d,
                    naconmax=self.naconmax,
                )

                # R2: Capture entire control step (decimation * [PD + drag + mjw.step + peaks] + mjw.kinematics)
                # into ONE single Warp/CUDA Graph via wp.ScopedCapture on the unified non-default stream
                # (keeps Warp's `device.is_capturing == True` so mjw.step uses graph-safe paths while capturing
                # all PyTorch actuator/telemetry kernels on the exact same underlying CUDA stream!).
                with torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
                    self._run_control_step_gpu_body()
                    self._run_control_step_gpu_body()
                    wp.synchronize_stream(self.wp_stream)
                    if cfg.use_fused_control_graph:
                        try:
                            with wp.ScopedCapture(stream=self.wp_stream) as fcap:
                                self._run_control_step_gpu_body()
                            self._control_step_graph = fcap.graph
                            self._fused_graph_enabled = True
                            with wp.ScopedCapture(stream=self.wp_stream) as kcap:
                                mjw.kinematics(self.m, self.d)
                            self._kinematics_graph = kcap.graph
                            wp.synchronize_stream(self.wp_stream)
                        except Exception as exc:
                            self._control_step_graph = None
                            self._fused_graph_enabled = False
                            self._fused_graph_error = f"{type(exc).__name__}: {exc}"
                    if not self._fused_graph_enabled:
                        mjw.step(self.m, self.d)
                        mjw.kinematics(self.m, self.d)
                        wp.synchronize_stream(self.wp_stream)
                        with wp.ScopedCapture(stream=self.wp_stream) as cap:
                            mjw.step(self.m, self.d)
                        self._step_graph = cap.graph
                        with wp.ScopedCapture(stream=self.wp_stream) as kcap:
                            mjw.kinematics(self.m, self.d)
                        self._kinematics_graph = kcap.graph
                        wp.synchronize_stream(self.wp_stream)
                self.graph_capture_count = 1
                self._captured_ptrs = (
                    self._qpos_t.data_ptr(),
                    self._qvel_t.data_ptr(),
                    self._qacc_t.data_ptr(),
                    self._ctrl_t.data_ptr(),
                )
        else:
            self._cpu_datas = [mujoco.MjData(self.mjm) for _ in range(self.num_envs)]
            self._qpos_t = torch.zeros((self.num_envs, self.nq), dtype=torch.float32, device=self.device)
            self._qvel_t = torch.zeros((self.num_envs, self.nv), dtype=torch.float32, device=self.device)
            self._qacc_t = torch.zeros((self.num_envs, self.nv), dtype=torch.float32, device=self.device)
            self._qacc_warmstart_t = None
            self._qfrc_applied_t = torch.zeros((self.num_envs, self.nv), dtype=torch.float32, device=self.device)
            self._xfrc_applied_t = None
            self._act_t = None
            self._ctrl_t = torch.zeros((self.num_envs, self.nu), dtype=torch.float32, device=self.device)
            self._xpos_t = torch.zeros((self.num_envs, self.mjm.nbody, 3), dtype=torch.float32, device=self.device)
            self._nacon_t = torch.zeros(1, dtype=torch.int32, device=self.device)
            self._nefc_t = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
            self._overflow_t = None
            self.contact_sensor = ContactSensor(
                mjm=self.mjm,
                num_envs=self.num_envs,
                decimation=self.decimation,
                device=self.device,
                cfg=cfg.contact_sensor,
                use_gpu=False,
            )
        self.build_time_s = time.perf_counter() - t0

        self.push_scheduler = ExternalPushScheduler(cfg.push, self.num_envs, self.device)
        self.height_scanner = GPUTerrainHeightScanner(
            z_map=self.z_map,
            half_x=self.half_x,
            half_y=self.half_y,
            scan_x=cfg.terrain.scan_x,
            scan_y=cfg.terrain.scan_y,
            device=self.device,
            noise_std=cfg.terrain.scan_noise_std,
            dropout_prob=cfg.terrain.scan_dropout_prob,
        )

        # 4. State Trackers & Motion Library State
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.last_actions = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float32, device=self.device)
        self.prev_actions = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float32, device=self.device)
        if cfg.tier2_cart_active_mask is not None:
            if len(cfg.tier2_cart_active_mask) != self.num_envs:
                raise ValueError(
                    f"tier2_cart_active_mask length ({len(cfg.tier2_cart_active_mask)}) != num_envs ({self.num_envs})"
                )
            self._tier2_cart_active_t: Optional[torch.Tensor] = torch.tensor(
                cfg.tier2_cart_active_mask, dtype=torch.bool, device=self.device
            )
        else:
            self._tier2_cart_active_t = None
        if cfg.tier1_active_slots_per_env is not None:
            if len(cfg.tier1_active_slots_per_env) != self.num_envs:
                raise ValueError(
                    f"tier1_active_slots_per_env length ({len(cfg.tier1_active_slots_per_env)}) != num_envs ({self.num_envs})"
                )
            self._tier1_active_slots_t: Optional[torch.Tensor] = torch.tensor(
                cfg.tier1_active_slots_per_env, dtype=torch.int32, device=self.device
            )
        else:
            self._tier1_active_slots_t = None

        self.motion_lib = cfg.motion_lib
        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.motion_times = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.ref_state: Optional[Dict[str, torch.Tensor]] = None

        # Telemetry & Overflow Guard (R1: GPU-resident zero-sync counters flushed lazily in get_telemetry_breakdown)
        self.telemetry = ContactHealthMonitor(
            shared_pool_drop_policy=cfg.shared_pool_drop_policy,  # type: ignore[arg-type]
        )
        self._cpu_auto_reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._gpu_overflow_steps_t = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._gpu_nonfinite_state_t = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._gpu_masked_env_steps_t = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.total_steps = 0
        self.overflow_steps = 0
        self.nonfinite_state_steps = 0
        self.total_masked_env_steps = 0
        self.last_amp_obs = None
        self.prev_amp_obs = None
        self.motion_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # 5. Managers
        self.command_manager = command_manager or CommandManager(self.num_envs, 3, self.device)
        self.obs_manager = ObservationManager(obs_terms)
        self.reward_manager = RewardManager(reward_terms, self.num_envs, self.device)
        self.termination_manager = TerminationManager(termination_terms, self.num_envs, self.device)
        self.event_manager = EventManager(event_terms, self.num_envs, self.device)
        self._can_masked_reset: bool = bool(
            self.use_gpu
            and self.caps.has_masked_reset_data
            and cfg.use_masked_gpu_reset
            and (not cfg.sync_log)
            and (self.motion_lib is None)
            and (len(event_terms) == 0)
            and (not cfg.compute_pre_reset_obs)
            and (not cfg.enable_amp_obs)
        )
        self._default_qpos_full = self.default_qpos.unsqueeze(0).expand(self.num_envs, -1).contiguous()
        self._zero_qvel_full = torch.zeros((self.num_envs, self.nv), dtype=torch.float32, device=self.device)
        self._zero_ctrl_full = torch.zeros((self.num_envs, self.nu), dtype=torch.float32, device=self.device)
        self._reset_box_hook: Optional[Any] = None  # Optional task-specific GPU masked reset hook(env, done_mask, q0, v0)

        self.event_manager.apply_startup(self)

        # Initial reset to determine obs dims cleanly
        self.reset()
        self.num_obs = self.obs_manager.group_dim("policy")
        self.num_privileged_obs = (
            self.obs_manager.group_dim("critic") if "critic" in self.obs_manager.groups else self.num_obs
        )

    def register_resize_hook(self, hook: Any) -> None:
        """Register a callback `hook(env, m, d)` invoked before release (`d=None`) and after rebind (`d=new_d`)."""
        if hook not in self._resize_hooks:
            self._resize_hooks.append(hook)

    def _notify_resize_hooks(self, m: Any, d: Any) -> None:
        alive: List[Any] = []
        for hook in self._resize_hooks:
            try:
                res = hook(self, m, d)
                if res is not False:
                    alive.append(hook)
            except Exception:
                alive.append(hook)
        self._resize_hooks = alive

    def get_contact_peaks_and_overflow(self) -> Tuple[int, int, int]:
        """Read cross-step rollout high-water peak nacon, peak per-world nefc, and cumulative overflow steps."""
        if self.use_gpu:
            torch.cuda.synchronize(self.torch_stream)
            peak_nacon = int(torch.maximum(self._guard_peak_nacon_t, self._peak_nacon_t).item())
            peak_nefc = int(torch.maximum(self._guard_peak_nefc_t, self._peak_nefc_t).max().item())
            ovf_steps = int(self._gpu_overflow_steps_t.item()) + int(self.overflow_steps)
            return peak_nacon, peak_nefc, ovf_steps
        peak_nacon = int(torch.maximum(self._guard_peak_nacon_t, self._peak_nacon_t).item())
        peak_nefc = int(torch.maximum(self._guard_peak_nefc_t, self._peak_nefc_t).max().item())
        return peak_nacon, peak_nefc, int(self.overflow_steps)

    def reset_contact_peaks(self) -> None:
        """Reset rollout high-water peak telemetry counters at rollout boundary."""
        self._peak_nacon_t.zero_()
        self._peak_nefc_t.zero_()
        self._guard_peak_nacon_t.zero_()
        self._guard_peak_nefc_t.zero_()

    def resize_contact_budget(self, new_naconmax: int, new_njmax: int) -> float:
        """Monotonically grow GPU contact/constraint buffers and recapture fused CUDA Graph at rollout boundary.

        Preserves exact live simulation state (`qpos`, `qvel`, `ctrl`, `act`, `qacc_warmstart`,
        `qfrc_applied`, `xfrc_applied`) across reallocation. Never shrinks below current capacity.

        Returns:
            Wall-clock resize + graph recapture latency in milliseconds (0.0 if no resize needed).
        """
        target_nacon = max(self.naconmax, int(math.ceil(max(64, int(new_naconmax)) / 64.0)) * 64)
        target_nj = max(self.njmax, int(math.ceil(max(64, int(new_njmax)) / 32.0)) * 32)
        if not self.use_gpu or (target_nacon == self.naconmax and target_nj == self.njmax):
            return 0.0

        t0 = time.perf_counter()
        torch.cuda.synchronize(self.torch_stream)

        # 1. Snapshot exact live state on GPU before releasing old buffers/graphs
        snap_qpos = self._qpos_t.clone()
        snap_qvel = self._qvel_t.clone()
        snap_ctrl = self._ctrl_t.clone()
        snap_warm = self._qacc_warmstart_t.clone() if self._qacc_warmstart_t is not None else None
        snap_act = self._act_t.clone() if self._act_t is not None else None
        snap_qfrc = self._qfrc_applied_t.clone() if self._qfrc_applied_t is not None else None
        snap_xfrc = self._xfrc_applied_t.clone() if self._xfrc_applied_t is not None else None
        snap_delayed = self._delayed_act_buf.clone()

        # 2. Release old graphs, Warp data, and Torch views cleanly before allocating grown buffers.
        # IMPORTANT: Do NOT call `torch.cuda.empty_cache()` here! Sibling buckets hold live
        # Warp-captured CUDA Graphs (`wp.ScopedCapture`) whose baked PyTorch scratch addresses
        # live in Torch's caching allocator; `empty_cache()` would cudaFree sibling scratch
        # blocks and trigger CUDA error 700 (illegal memory access) on the next sibling launch.
        self._control_step_graph = None
        self._step_graph = None
        self._kinematics_graph = None
        self._fused_graph_enabled = False
        self._qpos_t = None
        self._qvel_t = None
        self._qacc_t = None
        self._qacc_warmstart_t = None
        self._qfrc_applied_t = None
        self._xfrc_applied_t = None
        self._act_t = None
        self._ctrl_t = None
        self._xpos_t = None
        self._nacon_t = None
        self._nefc_t = None
        self._overflow_t = None
        self.contact_sensor._mjw_data = None
        self._notify_resize_hooks(self.m, None)
        self.d = None
        gc.collect()

        old_naconmax, old_njmax = int(self.naconmax), int(self.njmax)
        self.naconmax = target_nacon
        self.njmax = target_nj
        self.cfg.naconmax_override = target_nacon
        self.cfg.njmax_per_world = target_nj

        with wp.ScopedDevice(self.wp_device):
            try:
                self.d = mjw.make_data(self.mjm, nworld=self.num_envs, naconmax=self.naconmax, njmax=self.njmax)
            except Exception:
                # Roll back to previous budget so env is not left with self.d = None on allocation failure/OOM
                self.naconmax = old_naconmax
                self.njmax = old_njmax
                self.cfg.naconmax_override = old_naconmax
                self.cfg.njmax_per_world = old_njmax
                self.d = mjw.make_data(self.mjm, nworld=self.num_envs, naconmax=self.naconmax, njmax=self.njmax)
                self._qpos_t = wp.to_torch(self.d.qpos)
                self._qvel_t = wp.to_torch(self.d.qvel)
                self._qacc_t = wp.to_torch(self.d.qacc)
                self._qacc_warmstart_t = wp.to_torch(self.d.qacc_warmstart) if hasattr(self.d, "qacc_warmstart") else None
                self._qfrc_applied_t = wp.to_torch(self.d.qfrc_applied) if hasattr(self.d, "qfrc_applied") else None
                self._xfrc_applied_t = wp.to_torch(self.d.xfrc_applied) if hasattr(self.d, "xfrc_applied") else None
                self._act_t = wp.to_torch(self.d.act) if (hasattr(self.d, "act") and self.mjm.na > 0) else None
                self._ctrl_t = wp.to_torch(self.d.ctrl)
                self._xpos_t = wp.to_torch(self.d.xpos)
                self._nacon_t = wp.to_torch(self.d.nacon)
                self._nefc_t = wp.to_torch(self.d.nefc)
                self._overflow_t = wp.to_torch(self.d.overflow) if hasattr(self.d, "overflow") else None
                self._qpos_t.copy_(snap_qpos)
                self._qvel_t.copy_(snap_qvel)
                self._ctrl_t.copy_(snap_ctrl)
                self.contact_sensor.rebind_mjwarp(self.m, self.d, self.naconmax)
                self._notify_resize_hooks(self.m, self.d)
                raise
            self._qpos_t = wp.to_torch(self.d.qpos)
            self._qvel_t = wp.to_torch(self.d.qvel)
            self._qacc_t = wp.to_torch(self.d.qacc)
            self._qacc_warmstart_t = wp.to_torch(self.d.qacc_warmstart) if hasattr(self.d, "qacc_warmstart") else None
            self._qfrc_applied_t = wp.to_torch(self.d.qfrc_applied) if hasattr(self.d, "qfrc_applied") else None
            self._xfrc_applied_t = wp.to_torch(self.d.xfrc_applied) if hasattr(self.d, "xfrc_applied") else None
            self._act_t = wp.to_torch(self.d.act) if (hasattr(self.d, "act") and self.mjm.na > 0) else None
            self._ctrl_t = wp.to_torch(self.d.ctrl)
            self._xpos_t = wp.to_torch(self.d.xpos)
            self._nacon_t = wp.to_torch(self.d.nacon)
            self._nefc_t = wp.to_torch(self.d.nefc)
            self._overflow_t = wp.to_torch(self.d.overflow) if hasattr(self.d, "overflow") else None
            self.contact_sensor.rebind_mjwarp(self.m, self.d, self.naconmax)
            self._notify_resize_hooks(self.m, self.d)

            # 3. Capture fused CUDA Graph using clean default pose scratch so live state is never mutated
            with torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
                self._qpos_t.copy_(self._default_qpos_full)
                self._qvel_t.zero_()
                self._ctrl_t.zero_()
                self._delayed_act_buf.zero_()
                self._run_control_step_gpu_body()
                wp.synchronize_stream(self.wp_stream)
                if self.cfg.use_fused_control_graph:
                    try:
                        with wp.ScopedCapture(stream=self.wp_stream) as fcap:
                            self._run_control_step_gpu_body()
                        self._control_step_graph = fcap.graph
                        self._fused_graph_enabled = True
                        with wp.ScopedCapture(stream=self.wp_stream) as kcap:
                            mjw.kinematics(self.m, self.d)
                        self._kinematics_graph = kcap.graph
                        wp.synchronize_stream(self.wp_stream)
                    except Exception as exc:
                        self._control_step_graph = None
                        self._fused_graph_enabled = False
                        self._fused_graph_error = f"{type(exc).__name__}: {exc}"
                if not self._fused_graph_enabled:
                    mjw.step(self.m, self.d)
                    mjw.kinematics(self.m, self.d)
                    wp.synchronize_stream(self.wp_stream)
                    with wp.ScopedCapture(stream=self.wp_stream) as cap:
                        mjw.step(self.m, self.d)
                    self._step_graph = cap.graph
                    with wp.ScopedCapture(stream=self.wp_stream) as kcap:
                        mjw.kinematics(self.m, self.d)
                    self._kinematics_graph = kcap.graph
                    wp.synchronize_stream(self.wp_stream)

                # 4. Restore exact live state & refresh kinematics
                self._qpos_t.copy_(snap_qpos)
                self._qvel_t.copy_(snap_qvel)
                self._ctrl_t.copy_(snap_ctrl)
                if snap_warm is not None and self._qacc_warmstart_t is not None:
                    self._qacc_warmstart_t.copy_(snap_warm)
                if snap_act is not None and self._act_t is not None:
                    self._act_t.copy_(snap_act)
                if snap_qfrc is not None and self._qfrc_applied_t is not None:
                    self._qfrc_applied_t.copy_(snap_qfrc)
                if snap_xfrc is not None and self._xfrc_applied_t is not None:
                    self._xfrc_applied_t.copy_(snap_xfrc)
                self._delayed_act_buf.copy_(snap_delayed)
                if self._overflow_t is not None:
                    self._overflow_t.zero_()
                self._peak_nacon_t.zero_()
                self._peak_nefc_t.zero_()
                self._guard_peak_nacon_t.zero_()
                self._guard_peak_nefc_t.zero_()
                self._accum_overflow_t.zero_()
                wp.capture_launch(self._kinematics_graph, stream=self.wp_stream)
                wp.synchronize_stream(self.wp_stream)

        self._invalidate_kinematic_cache()
        self.graph_capture_count += 1
        self._captured_ptrs = (
            self._qpos_t.data_ptr(),
            self._qvel_t.data_ptr(),
            self._qacc_t.data_ptr(),
            self._ctrl_t.data_ptr(),
        )
        return (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------
    # State Accessors for Observation / Reward / Termination Terms
    # ------------------------------------------------------------------
    @property
    def root_pos(self) -> torch.Tensor:
        return self._qpos_t[:, self.root_qpos_adr : self.root_qpos_adr + 3]

    @property
    def root_quat(self) -> torch.Tensor:
        return self._qpos_t[:, self.root_qpos_adr + 3 : self.root_qpos_adr + 7]

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        return self._qvel_t[:, self.root_qvel_adr : self.root_qvel_adr + 3]

    @property
    def root_ang_vel_b(self) -> torch.Tensor:
        return self._qvel_t[:, self.root_qvel_adr + 3 : self.root_qvel_adr + 6]

    def _invalidate_kinematic_cache(self) -> None:
        self._cached_root_lin_vel_b = None
        self._cached_proj_grav = None
        self._cached_terrain_h = None
        self._cached_hscan_clean = None

    @property
    def root_lin_vel_b(self) -> torch.Tensor:
        if self._cached_root_lin_vel_b is None:
            self._cached_root_lin_vel_b = quat_rotate_inverse(self.root_quat, self.root_lin_vel_w)
        return self._cached_root_lin_vel_b

    @property
    def projected_gravity(self) -> torch.Tensor:
        if self._cached_proj_grav is None:
            self._cached_proj_grav = quat_rotate_inverse(self.root_quat, self._gravity_vec)
        return self._cached_proj_grav

    @property
    def joint_pos(self) -> torch.Tensor:
        if self._joint_qpos_slice is not None:
            return self._qpos_t[:, self._joint_qpos_slice]
        return self._qpos_t[:, self.joint_qpos_ids]

    @property
    def joint_vel(self) -> torch.Tensor:
        if self._joint_qvel_slice is not None:
            return self._qvel_t[:, self._joint_qvel_slice]
        return self._qvel_t[:, self.joint_qvel_ids]

    @property
    def cart_pos_x(self) -> torch.Tensor:
        if self.tier2_cart_qpos_id is None:
            return self._zeros_n
        return self._qpos_t[:, self.tier2_cart_qpos_id]

    @property
    def cart_vel_x(self) -> torch.Tensor:
        if self.tier2_cart_qvel_id is None:
            return self._zeros_n
        return self._qvel_t[:, self.tier2_cart_qvel_id]

    @property
    def cart_active_mask(self) -> torch.Tensor:
        if self.tier2_cart_qpos_id is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self._tier2_cart_active_t is not None:
            return self._tier2_cart_active_t
        return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def get_object_pos(self, name: str) -> torch.Tensor:
        """World XYZ position `(num_envs, 3)` for a named SceneSpec rigid/articulated object."""
        h = self.scene_objects[name]
        if h.qpos_start is not None and h.qpos_len == 7:
            return self._qpos_t[:, h.qpos_start : h.qpos_start + 3]
        if h.body_id >= 0 and self._xpos_t is not None:
            return self._xpos_t[:, h.body_id, :]
        return torch.tensor(h.init_pos, dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.num_envs, 3)

    def get_object_quat(self, name: str) -> torch.Tensor:
        """World WXYZ quaternion `(num_envs, 4)` for a named SceneSpec rigid object."""
        h = self.scene_objects[name]
        if h.qpos_start is not None and h.qpos_len == 7:
            return self._qpos_t[:, h.qpos_start + 3 : h.qpos_start + 7]
        return torch.tensor(h.init_quat, dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.num_envs, 4)

    def get_object_lin_vel(self, name: str) -> torch.Tensor:
        """World linear velocity `(num_envs, 3)` for a movable SceneSpec rigid object."""
        h = self.scene_objects[name]
        if h.qvel_start is not None and h.qvel_len == 6:
            return self._qvel_t[:, h.qvel_start : h.qvel_start + 3]
        return torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

    def get_articulation_qpos(self, name: str) -> torch.Tensor:
        """Joint positions `(num_envs, n_dof)` for a named SceneSpec articulated prop."""
        h = self.scene_objects[name]
        if not h.joint_qpos_ids:
            return torch.zeros((self.num_envs, 0), dtype=torch.float32, device=self.device)
        return self._qpos_t[:, list(h.joint_qpos_ids)]

    def get_articulation_qvel(self, name: str) -> torch.Tensor:
        """Joint velocities `(num_envs, n_dof)` for a named SceneSpec articulated prop."""
        h = self.scene_objects[name]
        if not h.joint_qvel_ids:
            return torch.zeros((self.num_envs, 0), dtype=torch.float32, device=self.device)
        return self._qvel_t[:, list(h.joint_qvel_ids)]

    def _reset_custom_scene_objects(self, q0: torch.Tensor, v0: torch.Tensor, n: int) -> None:
        """Reset all injected SceneSpec rigid objects & articulations with optional jitter/terrain lift."""
        if not self.scene_objects:
            return
        for h in self.scene_objects.values():
            if h.kind == "rigid":
                if h.is_static or h.qpos_start is None or h.qpos_len != 7:
                    continue
                qs = h.qpos_start
                bx = torch.full((n,), float(h.init_pos[0]), dtype=torch.float32, device=self.device)
                by = torch.full((n,), float(h.init_pos[1]), dtype=torch.float32, device=self.device)
                bz = torch.full((n,), float(h.init_pos[2]), dtype=torch.float32, device=self.device)
                jx, jy, jz = h.pos_jitter_xyz
                if jx > 0.0:
                    bx = bx + (torch.rand(n, device=self.device) * 2.0 - 1.0) * float(jx)
                if jy > 0.0:
                    by = by + (torch.rand(n, device=self.device) * 2.0 - 1.0) * float(jy)
                if jz > 0.0:
                    bz = bz + (torch.rand(n, device=self.device) * 2.0 - 1.0) * float(jz)
                if h.place_on_terrain:
                    hx, hy = h.half_extents_xy
                    bz = bz + self.height_scanner.sample_footprint_max(bx, by, float(hx), float(hy))
                q0[:, qs] = bx
                q0[:, qs + 1] = by
                q0[:, qs + 2] = bz
                q0[:, qs + 3] = float(h.init_quat[0])
                q0[:, qs + 4] = float(h.init_quat[1])
                q0[:, qs + 5] = float(h.init_quat[2])
                q0[:, qs + 6] = float(h.init_quat[3])
                if h.qvel_start is not None and h.qvel_len == 6:
                    v0[:, h.qvel_start : h.qvel_start + 6] = 0.0
            elif h.kind == "articulation" and h.joint_qpos_ids:
                for jname, qa, va in zip(h.joint_names, h.joint_qpos_ids, h.joint_qvel_ids):
                    val = 0.0
                    if jname in h.init_joint_pos:
                        val = float(h.init_joint_pos[jname])
                    else:
                        suffix = jname[len(h.prefix) :] if jname.startswith(h.prefix) else jname
                        if suffix in h.init_joint_pos:
                            val = float(h.init_joint_pos[suffix])
                    if h.joint_pos_jitter > 0.0:
                        q0[:, qa] = val + (torch.rand(n, device=self.device) * 2.0 - 1.0) * float(h.joint_pos_jitter)
                    else:
                        q0[:, qa] = val
                    v0[:, va] = 0.0

    @property
    def all_dof_pos(self) -> torch.Tensor:
        return self._qpos_t[:, self.all_dof_qpos_ids]

    @property
    def all_dof_vel(self) -> torch.Tensor:
        return self._qvel_t[:, self.all_dof_qvel_ids]

    @property
    def commands(self) -> torch.Tensor:
        return self.command_manager.commands

    # --- General Contact Sensor Accessors (Manager API) ---
    @property
    def contact_forces_w(self) -> torch.Tensor:
        """World-frame net contact force `[N, nbody, 3]` (solver contacts only, no external pushes)."""
        return self.contact_sensor.net_force_w

    @property
    def contact_in_contact(self) -> torch.Tensor:
        return self.contact_sensor.in_contact

    @property
    def contact_air_time(self) -> torch.Tensor:
        return self.contact_sensor.air_time

    @property
    def contact_last_air_time(self) -> torch.Tensor:
        return self.contact_sensor.last_air_time

    @property
    def contact_first_contact(self) -> torch.Tensor:
        return self.contact_sensor.first_contact

    @property
    def contact_first_air(self) -> torch.Tensor:
        return self.contact_sensor.first_air

    @property
    def foot_contact_forces_w(self) -> torch.Tensor:
        return self.contact_sensor.net_force_w[:, self.foot_body_ids, :]

    @property
    def foot_in_contact(self) -> torch.Tensor:
        return self.contact_sensor.in_contact[:, self.foot_body_ids]

    @property
    def foot_air_time(self) -> torch.Tensor:
        return self.contact_sensor.air_time[:, self.foot_body_ids]

    @property
    def foot_last_air_time(self) -> torch.Tensor:
        return self.contact_sensor.last_air_time[:, self.foot_body_ids]

    @property
    def foot_first_contact(self) -> torch.Tensor:
        return self.contact_sensor.first_contact[:, self.foot_body_ids]

    def terrain_height_at_root(self) -> torch.Tensor:
        if self._cached_terrain_h is None:
            self._cached_terrain_h = self.height_scanner.sample_world_xy_exact(self.root_pos[:, 0], self.root_pos[:, 1])
        return self._cached_terrain_h

    def cached_height_scan(self, add_noise: bool = True) -> torch.Tensor:
        if self._cached_hscan_clean is None:
            self._cached_hscan_clean = self.height_scanner.scan(self.root_pos, self.root_quat, add_noise=False)
        rel_h = self._cached_hscan_clean
        if add_noise and self.height_scanner.noise_std > 0.0:
            rel_h = rel_h + torch.randn_like(rel_h) * self.height_scanner.noise_std
        if add_noise and self.height_scanner.dropout_prob > 0.0:
            drop = torch.rand_like(rel_h) < self.height_scanner.dropout_prob
            rel_h = torch.where(drop, torch.zeros_like(rel_h), rel_h)
        return rel_h

    def _sync_cpu_to_tensors(self) -> None:
        qpos = np.stack([d.qpos for d in self._cpu_datas], axis=0).astype(np.float32)
        qvel = np.stack([d.qvel for d in self._cpu_datas], axis=0).astype(np.float32)
        qacc = np.stack([d.qacc for d in self._cpu_datas], axis=0).astype(np.float32)
        xpos = np.stack([d.xpos for d in self._cpu_datas], axis=0).astype(np.float32)
        nefc = np.array([int(d.nefc) for d in self._cpu_datas], dtype=np.int32)
        nacon = sum(int(d.ncon) for d in self._cpu_datas)
        self._qpos_t.copy_(torch.from_numpy(qpos))
        self._qvel_t.copy_(torch.from_numpy(qvel))
        self._qacc_t.copy_(torch.from_numpy(qacc))
        self._xpos_t.copy_(torch.from_numpy(xpos))
        self._nefc_t.copy_(torch.from_numpy(nefc))
        self._nacon_t.fill_(nacon)

    def _sync_tensors_to_cpu(self, env_ids: Sequence[int], full_reset: bool = True) -> None:
        qp = self._qpos_t.detach().cpu().numpy()
        qv = self._qvel_t.detach().cpu().numpy()
        ct = self._ctrl_t.detach().cpu().numpy()
        for i in env_ids:
            if full_reset:
                mujoco.mj_resetData(self.mjm, self._cpu_datas[i])
            self._cpu_datas[i].qpos[:] = qp[i]
            self._cpu_datas[i].qvel[:] = qv[i]
            self._cpu_datas[i].ctrl[:] = ct[i]
            mujoco.mj_forward(self.mjm, self._cpu_datas[i])

    def _refresh_kinematics_gpu(self) -> None:
        if not self.use_gpu:
            return
        with wp.ScopedDevice(self.wp_device), torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
            if self._kinematics_graph is not None:
                wp.capture_launch(self._kinematics_graph, stream=self.wp_stream)
            else:
                mjw.kinematics(self.m, self.d)

    def _pin_inactive_midair_boxes(self) -> None:
        """Keep inactive Tier-1 free-joint boxes pinned at z=500m (qvel=0) so they never fall in long episodes."""
        if self.inactive_asset_policy != "midair" or not self.tier1_box_qpos_starts:
            return
        for s, (qs, vs) in enumerate(zip(self.tier1_box_qpos_starts, self.tier1_box_qvel_starts)):
            active_m = (self.tier1_slot_active[:, s] > 0.5).unsqueeze(-1)
            self._qpos_t[:, qs : qs + 7] = torch.where(
                active_m, self._qpos_t[:, qs : qs + 7], self._midair_box_qpos_consts[s]
            )
            self._qvel_t[:, vs : vs + 6] = torch.where(
                active_m, self._qvel_t[:, vs : vs + 6], self._midair_box_qvel_zero
            )

    def _run_control_step_gpu_body(self) -> None:
        """Pure-GPU control-step body captured into `_control_step_graph` (R2)."""
        self._peak_nacon_t.zero_()
        self._peak_nefc_t.zero_()
        self._accum_overflow_t.zero_()
        self.contact_sensor.begin_control_step_gpu()
        self._pin_inactive_midair_boxes()
        for _ in range(self.decimation):
            ctrl, drag = self.actuators.compute_ctrl(self._delayed_act_buf, self.joint_pos, self.joint_vel)
            self._ctrl_t.copy_(ctrl)
            if self._qfrc_applied_t is not None and self._has_drag:
                self._qfrc_applied_t.zero_()
                self._qfrc_applied_t.index_copy_(1, self.joint_qvel_ids, drag)
            mjw.step(self.m, self.d)
            self.contact_sensor.accumulate_substep_gpu(self.wp_stream)
            torch.maximum(self._peak_nacon_t, self._nacon_t[:1], out=self._peak_nacon_t)
            torch.maximum(self._peak_nefc_t, self._nefc_t, out=self._peak_nefc_t)
            torch.maximum(self._guard_peak_nacon_t, self._nacon_t[:1], out=self._guard_peak_nacon_t)
            torch.maximum(self._guard_peak_nefc_t, self._nefc_t, out=self._guard_peak_nefc_t)
            if self._overflow_t is not None:
                self._accum_overflow_t |= self._overflow_t.to(torch.int32)
        mjw.kinematics(self.m, self.d)

    def _flush_gpu_counters(self) -> None:
        """Lazily fold GPU-resident step counters into Python ints (R1)."""
        if self.use_gpu:
            vals = torch.cat(
                [self._gpu_overflow_steps_t, self._gpu_nonfinite_state_t, self._gpu_masked_env_steps_t]
            ).detach().cpu().tolist()
            self.overflow_steps += int(vals[0])
            self.nonfinite_state_steps += int(vals[1])
            self.total_masked_env_steps += int(vals[2])
            self._gpu_overflow_steps_t.zero_()
            self._gpu_nonfinite_state_t.zero_()
            self._gpu_masked_env_steps_t.zero_()

    # ------------------------------------------------------------------
    # Reset & Step
    # ------------------------------------------------------------------
    @torch.inference_mode(False)
    @torch.no_grad()
    def reset_envs(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        self.episode_length_buf[env_ids] = 0
        self.last_actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.motion_done[env_ids] = False
        self.actuators.reset(env_ids)
        self.push_scheduler.reset(env_ids)
        self.command_manager.reset(env_ids)
        self.contact_sensor.reset(env_ids)

        # Full GPU reset strictly serialized on env's unified Torch/Warp stream (P0-1 sign-off fix)
        if self.use_gpu:
            self._caller_event.record(torch.cuda.current_stream(self.device))
            self.torch_stream.wait_event(self._caller_event)
            with wp.ScopedDevice(self.wp_device), torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
                if self.caps.has_masked_reset_data and not self.cfg.use_direct_gpu_reset:
                    reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                    reset_mask[env_ids] = True
                    mjw.reset_data(self.m, self.d, wp.from_torch(reset_mask))
                else:
                    self._qacc_t[env_ids] = 0.0
                    if self._qacc_warmstart_t is not None:
                        self._qacc_warmstart_t[env_ids] = 0.0
                    if self._qfrc_applied_t is not None:
                        self._qfrc_applied_t[env_ids] = 0.0
                    if self._xfrc_applied_t is not None:
                        self._xfrc_applied_t[env_ids] = 0.0
                    if self._act_t is not None:
                        self._act_t[env_ids] = 0.0
                    if self._overflow_t is not None:
                        self._overflow_t[env_ids] = 0
                self._done_event.record(self.torch_stream)
            torch.cuda.current_stream(self.device).wait_event(self._done_event)

        # Base default state + mild noise
        q0 = self.default_qpos.unsqueeze(0).expand(n, -1).clone()
        v0 = torch.zeros((n, self.nv), dtype=torch.float32, device=self.device)

        rqa = self.root_qpos_adr
        rva = self.root_qvel_adr
        if self.motion_lib is not None:
            if self.cfg.use_rsi:
                mids, ts = self.motion_lib.sample_motions_and_times(n)
            else:
                mids = torch.randint(0, self.motion_lib.num_clips, (n,), device=self.device)
                ts = torch.zeros(n, device=self.device)
            self.motion_ids[env_ids] = mids
            self.motion_times[env_ids] = ts
            ref = self.motion_lib.query(mids, ts)
            if self.cfg.robot.floating_base:
                q0[:, rqa : rqa + 3] = ref["root_pos"]
                q0[:, rqa + 3 : rqa + 7] = ref["root_quat"]
                v0[:, rva : rva + 3] = ref["root_lin_vel"]
                v0[:, rva + 3 : rva + 6] = ref["root_ang_vel"]
            d_cnt = int(self.joint_qpos_ids.numel())
            if ref["dof_pos"].shape[1] != d_cnt:
                raise ValueError(
                    f"MotionLibrary dof count ({ref['dof_pos'].shape[1]}) != robot actuated dof count ({d_cnt}) (N30)."
                )
            q0[:, self.joint_qpos_ids] = ref["dof_pos"]
            v0[:, self.joint_qvel_ids] = ref["dof_vel"]
        else:
            if self.cfg.robot.floating_base:
                q0[:, rqa : rqa + 2] += (torch.rand((n, 2), device=self.device) - 0.5) * 0.2
                q0[:, rqa + 2] += self.height_scanner.sample_world_xy_exact(q0[:, rqa], q0[:, rqa + 1])
                q0[:, self.joint_qpos_ids] += (torch.rand((n, self.nu), device=self.device) - 0.5) * 0.08
                v0[:, self.joint_qvel_ids] = (torch.rand((n, self.nu), device=self.device) - 0.5) * 0.05
            else:
                # Classic control (e.g. CartPole): small random angle/position perturbation
                q0[:, self.all_dof_qpos_ids] += (torch.rand((n, self.all_dof_qpos_ids.numel()), device=self.device) - 0.5) * 0.12
                v0[:, self.all_dof_qvel_ids] += (torch.rand((n, self.all_dof_qvel_ids.numel()), device=self.device) - 0.5) * 0.12

        # Zero-recapture Tier-1 prop slot rebinding: mutually exclusive with Tier-2 cart, footprint-exact z,
        # and isolated parking platform (NEVER parked underground below plane! P0-2 / P0-3)
        base_x = 1.75 if self.cfg.with_tier2_cart else 1.10
        p_spawn = float(self.cfg.tier1_box_spawn_prob)
        for s, q_start in enumerate(self.tier1_box_qpos_starts):
            if p_spawn >= 1.0:
                active = torch.ones(n, device=self.device)
            else:
                active = (torch.rand(n, device=self.device) < p_spawn).float()
            if self._tier1_active_slots_t is not None:
                slot_allowed = (self._tier1_active_slots_t[env_ids] > s).float()
                active = active * slot_allowed
            self.tier1_slot_active[env_ids, s] = active
            active_bx = base_x + 0.55 * s + (torch.rand(n, device=self.device) - 0.5) * 0.24
            active_by = (torch.rand(n, device=self.device) - 0.5) * 0.8
            hs = float(self.cfg.tier1_box_half_size)
            active_bz = (hs + 0.005) + self.height_scanner.sample_footprint_max(active_bx, active_by, hs, hs)
            if self.inactive_asset_policy == "midair":
                park_bx = torch.full((n,), 60.0 + 1.5 * s, device=self.device)
                park_by = torch.full((n,), 60.0, device=self.device)
                park_bz = torch.full((n,), 500.0, device=self.device)
            else:
                park_bx = torch.full((n,), 39.0 + 1.0 * s, device=self.device)
                park_by = torch.full((n,), 40.0, device=self.device)
                park_bz = torch.full((n,), hs + 0.005, device=self.device)
            q0[:, q_start] = torch.where(active > 0.5, active_bx, park_bx)
            q0[:, q_start + 1] = torch.where(active > 0.5, active_by, park_by)
            q0[:, q_start + 2] = torch.where(active > 0.5, active_bz, park_bz)
            q0[:, q_start + 3] = 1.0
            q0[:, q_start + 4 : q_start + 7] = 0.0
            v_start = self.tier1_box_qvel_starts[s]
            v0[:, v_start : v_start + 6] = 0.0

        # Reset Tier-2 articulated cart position (park inactive carts at +50m in coalesced art+noart buckets)
        if self.tier2_cart_qpos_id is not None:
            if self._tier2_cart_active_t is not None:
                cart_active = self._tier2_cart_active_t[env_ids]
                q0[:, self.tier2_cart_qpos_id] = torch.where(
                    cart_active,
                    torch.zeros(n, dtype=torch.float32, device=self.device),
                    torch.full((n,), 50.0, dtype=torch.float32, device=self.device),
                )
            else:
                q0[:, self.tier2_cart_qpos_id] = 0.0

        # Reset custom SceneSpec rigid objects & articulations
        self._reset_custom_scene_objects(q0, v0, n)

        if self.use_gpu:
            self._caller_event.record(torch.cuda.current_stream(self.device))
            self.torch_stream.wait_event(self._caller_event)
            with wp.ScopedDevice(self.wp_device), torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
                self._qpos_t[env_ids] = q0
                self._qvel_t[env_ids] = v0
                self._ctrl_t[env_ids] = 0.0
                if self._qfrc_applied_t is not None:
                    self._qfrc_applied_t[env_ids] = 0.0
                self.event_manager.apply_reset(self, env_ids)
                if self._kinematics_graph is not None:
                    wp.capture_launch(self._kinematics_graph, stream=self.wp_stream)
                else:
                    mjw.kinematics(self.m, self.d)
                self._done_event.record(self.torch_stream)
            torch.cuda.current_stream(self.device).wait_event(self._done_event)
        else:
            self._qpos_t[env_ids] = q0
            self._qvel_t[env_ids] = v0
            self._ctrl_t[env_ids] = 0.0
            if self._qfrc_applied_t is not None:
                self._qfrc_applied_t[env_ids] = 0.0
            self._sync_tensors_to_cpu(env_ids.tolist(), full_reset=True)
            self.event_manager.apply_reset(self, env_ids)
            # Re-sync if reset hook modified tensors
            self._sync_tensors_to_cpu(env_ids.tolist(), full_reset=False)
            self._sync_cpu_to_tensors()

        if self.motion_lib is not None:
            self.ref_state = self.motion_lib.query(self.motion_ids, self.motion_times)
        self._invalidate_kinematic_cache()

    @torch.inference_mode(False)
    @torch.no_grad()
    def _reset_envs_masked_gpu(self, done_mask: torch.Tensor) -> None:
        """100% branchless GPU masked reset (ZERO .cpu().tolist() / torch.nonzero() host syncs!)."""
        m1 = done_mask
        m2 = done_mask.unsqueeze(-1)
        self.episode_length_buf.masked_fill_(m1, 0)
        self.last_actions.masked_fill_(m2, 0.0)
        self.prev_actions.masked_fill_(m2, 0.0)
        self.motion_done.masked_fill_(m1, False)
        self.actuators.reset_masked(m1)
        self.push_scheduler.reset_masked(m1)
        self.command_manager.reset_masked(m1)
        self.reward_manager.reset_masked(m1)
        self.contact_sensor.reset_masked(m1)

        q0 = self._default_qpos_full.clone()
        v0 = torch.zeros_like(self._zero_qvel_full)
        rqa = self.root_qpos_adr
        if self.cfg.robot.floating_base:
            q0[:, rqa : rqa + 2] += (torch.rand((self.num_envs, 2), device=self.device) - 0.5) * 0.2
            q0[:, rqa + 2] += self.height_scanner.sample_world_xy_exact(q0[:, rqa], q0[:, rqa + 1])
            if self._joint_qpos_slice is not None:
                q0[:, self._joint_qpos_slice] += (torch.rand((self.num_envs, self.nu), device=self.device) - 0.5) * 0.08
                v0[:, self._joint_qvel_slice] = (torch.rand((self.num_envs, self.nu), device=self.device) - 0.5) * 0.05
            else:
                q0[:, self.joint_qpos_ids] += (torch.rand((self.num_envs, self.nu), device=self.device) - 0.5) * 0.08
                v0[:, self.joint_qvel_ids] = (torch.rand((self.num_envs, self.nu), device=self.device) - 0.5) * 0.05

        if self._reset_box_hook is not None:
            self._reset_box_hook(self, m1, q0, v0)
        else:
            base_x = 1.75 if self.cfg.with_tier2_cart else 1.10
            p_spawn = float(self.cfg.tier1_box_spawn_prob)
            for s, q_start in enumerate(self.tier1_box_qpos_starts):
                if p_spawn >= 1.0:
                    active = torch.ones(self.num_envs, device=self.device)
                else:
                    active = (torch.rand(self.num_envs, device=self.device) < p_spawn).float()
                if self._tier1_active_slots_t is not None:
                    active = active * (self._tier1_active_slots_t > s).float()
                self.tier1_slot_active[:, s] = torch.where(m1, active, self.tier1_slot_active[:, s])
                active_bx = base_x + 0.55 * s + (torch.rand(self.num_envs, device=self.device) - 0.5) * 0.24
                active_by = (torch.rand(self.num_envs, device=self.device) - 0.5) * 0.8
                hs = float(self.cfg.tier1_box_half_size)
                active_bz = (hs + 0.005) + self.height_scanner.sample_footprint_max(active_bx, active_by, hs, hs)
                if self.inactive_asset_policy == "midair":
                    park_bx, park_by, park_bz = 60.0 + 1.5 * s, 60.0, 500.0
                else:
                    park_bx, park_by, park_bz = 39.0 + 1.0 * s, 40.0, hs + 0.005
                act_b = active > 0.5
                q0[:, q_start] = torch.where(act_b, active_bx, q0.new_full((self.num_envs,), park_bx))
                q0[:, q_start + 1] = torch.where(act_b, active_by, q0.new_full((self.num_envs,), park_by))
                q0[:, q_start + 2] = torch.where(act_b, active_bz, q0.new_full((self.num_envs,), park_bz))
                q0[:, q_start + 3] = 1.0
                q0[:, q_start + 4 : q_start + 7] = 0.0

        if self.tier2_cart_qpos_id is not None:
            if self._tier2_cart_active_t is not None:
                q0[:, self.tier2_cart_qpos_id] = torch.where(
                    self._tier2_cart_active_t, self._zeros_n, q0.new_full((self.num_envs,), 50.0)
                )
            else:
                q0[:, self.tier2_cart_qpos_id] = 0.0

        self._reset_custom_scene_objects(q0, v0, self.num_envs)

        self._caller_event.record(torch.cuda.current_stream(self.device))
        self.torch_stream.wait_event(self._caller_event)
        with wp.ScopedDevice(self.wp_device), torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
            mjw.reset_data(self.m, self.d, wp.from_torch(m1))
            torch.where(m2, q0, self._qpos_t, out=self._qpos_t)
            torch.where(m2, v0, self._qvel_t, out=self._qvel_t)
            self._ctrl_t.masked_fill_(m2, 0.0)
            if self._qfrc_applied_t is not None:
                self._qfrc_applied_t.masked_fill_(m2, 0.0)
            if self._kinematics_graph is not None:
                wp.capture_launch(self._kinematics_graph, stream=self.wp_stream)
            else:
                mjw.kinematics(self.m, self.d)
            self._done_event.record(self.torch_stream)
        torch.cuda.current_stream(self.device).wait_event(self._done_event)
        self._invalidate_kinematic_cache()

    @torch.inference_mode(False)
    @torch.no_grad()
    def reset(self, seed: Optional[int] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed) & 0xFFFFFFFF)
        self.reward_manager.reset_all()
        all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self.reset_envs(all_ids)
        self._cur_add_noise = False
        obs_dict = self.obs_manager.compute_all(self, add_noise=False)
        self._cur_add_noise = True
        if self.cfg.enable_amp_obs and self.cfg.robot.floating_base:
            self.last_amp_obs = extract_amp_obs(
                self.root_pos, self.root_quat, self.root_lin_vel_w, self.root_ang_vel_b, self.joint_pos, self.joint_vel
            )
            self.prev_amp_obs = self.last_amp_obs.clone()
        extras: Dict[str, Any] = {"observations": obs_dict}
        return obs_dict["policy"], extras

    @torch.inference_mode(False)
    @torch.no_grad()
    def step_launch_physics(self, actions: torch.Tensor) -> None:
        """Phase 1 of split-step execution: validate actions and launch all physics substeps asynchronously."""
        clean_act = torch.nan_to_num(actions.detach().to(device=self.device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        clean_act = torch.clamp(clean_act, -4.0, 4.0)

        self.prev_actions.copy_(self.last_actions)
        self.last_actions.copy_(clean_act)
        if self.cfg.enable_amp_obs and self.cfg.robot.floating_base:
            self.prev_amp_obs = (
                self.last_amp_obs.clone()
                if self.last_amp_obs is not None
                else extract_amp_obs(
                    self.root_pos, self.root_quat, self.root_lin_vel_w, self.root_ang_vel_b, self.joint_pos, self.joint_vel
                )
            )

        delayed_act = self.actuators.push_action(clean_act)
        self._delayed_act_buf.copy_(delayed_act)
        self._cpu_auto_reset_mask.zero_()

        if self.use_gpu:
            # Establish producer dependency from caller's current Torch stream -> bucket's unified Torch/Warp stream
            self._caller_event.record(torch.cuda.current_stream(self.device))
            self.torch_stream.wait_event(self._caller_event)
            with wp.ScopedDevice(self.wp_device), torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
                if self._fused_graph_enabled and self._control_step_graph is not None:
                    # R2: 1 single fused Warp/CUDA Graph launch executes all decimation substeps + PD + peaks + kinematics!
                    wp.capture_launch(self._control_step_graph, stream=self.wp_stream)
                else:
                    self._peak_nacon_t.zero_()
                    self._peak_nefc_t.zero_()
                    self._accum_overflow_t.zero_()
                    self.contact_sensor.begin_control_step_gpu()
                    self._pin_inactive_midair_boxes()
                    for _ in range(self.decimation):
                        ctrl, drag = self.actuators.compute_ctrl(self._delayed_act_buf, self.joint_pos, self.joint_vel)
                        self._ctrl_t.copy_(ctrl)
                        if self._qfrc_applied_t is not None and self._has_drag:
                            self._qfrc_applied_t.zero_()
                            self._qfrc_applied_t.index_copy_(1, self.joint_qvel_ids, drag)
                        wp.capture_launch(self._step_graph, stream=self.wp_stream)
                        self.contact_sensor.accumulate_substep_gpu(self.wp_stream)
                        torch.maximum(self._peak_nacon_t, self._nacon_t[:1], out=self._peak_nacon_t)
                        torch.maximum(self._peak_nefc_t, self._nefc_t, out=self._peak_nefc_t)
                        torch.maximum(self._guard_peak_nacon_t, self._nacon_t[:1], out=self._guard_peak_nacon_t)
                        torch.maximum(self._guard_peak_nefc_t, self._nefc_t, out=self._guard_peak_nefc_t)
                        if self._overflow_t is not None:
                            self._accum_overflow_t |= self._overflow_t.to(torch.int32)
                    if self._kinematics_graph is not None:
                        wp.capture_launch(self._kinematics_graph, stream=self.wp_stream)
                    else:
                        mjw.kinematics(self.m, self.d)
                self._done_event.record(self.torch_stream)
        else:
            self._peak_nacon_t.zero_()
            self._peak_nefc_t.zero_()
            self._accum_overflow_t.zero_()
            self.contact_sensor.begin_control_step_cpu()
            if self.inactive_asset_policy == "midair" and self.tier1_box_qpos_starts:
                self._pin_inactive_midair_boxes()
                qp_pin = self._qpos_t.detach().cpu().numpy()
                qv_pin = self._qvel_t.detach().cpu().numpy()
                for i, d_cpu in enumerate(self._cpu_datas):
                    for qs, vs in zip(self.tier1_box_qpos_starts, self.tier1_box_qvel_starts):
                        d_cpu.qpos[qs : qs + 7] = qp_pin[i, qs : qs + 7]
                        d_cpu.qvel[vs : vs + 6] = qv_pin[i, vs : vs + 6]
            has_drag = self._has_drag
            jv_ids = self.meta.joint_qvel_ids
            for _ in range(self.decimation):
                ctrl, drag = self.actuators.compute_ctrl(delayed_act, self.joint_pos, self.joint_vel)
                self._ctrl_t.copy_(ctrl)
                ctrl_np = self._ctrl_t.detach().cpu().numpy()
                drag_np = drag.detach().cpu().numpy() if has_drag else None
                for i, d_cpu in enumerate(self._cpu_datas):
                    t_before = float(d_cpu.time)
                    w_before = (
                        int(d_cpu.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number)
                        + int(d_cpu.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number)
                        + int(d_cpu.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
                    )
                    d_cpu.ctrl[:] = ctrl_np[i]
                    if drag_np is not None:
                        d_cpu.qfrc_applied[:] = 0.0
                        d_cpu.qfrc_applied[jv_ids] = drag_np[i]
                    mujoco.mj_step(self.mjm, d_cpu)
                    w_after = (
                        int(d_cpu.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number)
                        + int(d_cpu.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number)
                        + int(d_cpu.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
                    )
                    # Detect MuJoCo silent mj_checkPos/Vel/Acc auto-reset even at t=0.0 (P0-4 / GPT-6.3)
                    if (w_after > w_before) or (float(d_cpu.time) < t_before + 0.5 * self.sim_dt):
                        self._cpu_auto_reset_mask[i] = True
                self._sync_cpu_to_tensors()
                self.contact_sensor.accumulate_substep_cpu(self._cpu_datas)
                torch.maximum(self._peak_nacon_t, self._nacon_t[:1], out=self._peak_nacon_t)
                torch.maximum(self._peak_nefc_t, self._nefc_t, out=self._peak_nefc_t)
                torch.maximum(self._guard_peak_nacon_t, self._nacon_t[:1], out=self._guard_peak_nacon_t)
                torch.maximum(self._guard_peak_nefc_t, self._nefc_t, out=self._guard_peak_nefc_t)

    @torch.inference_mode(False)
    @torch.no_grad()
    def step_post_physics_nosync(self) -> Dict[str, Any]:
        """Phase 2a (R1 zero-sync): wait GPU event, compute telemetry, rewards, terminations, and done flag on GPU."""
        if self.use_gpu:
            torch.cuda.current_stream(self.device).wait_event(self._done_event)
        self._invalidate_kinematic_cache()

        # Advance clocks & external pushes (sync pushed qvel back to CPU MjData immediately! P0-6)
        self.episode_length_buf += 1
        self.total_steps += 1
        if self.cfg.robot.floating_base:
            n_pushed = self.push_scheduler.step(self.dt, self._qvel_t, root_qvel_adr=self.root_qvel_adr)
            if not self.use_gpu and n_pushed > 0:
                self._sync_tensors_to_cpu(self.push_scheduler.last_pushed_ids.tolist(), full_reset=False)
        self.event_manager.apply_interval(self, self.dt)

        # Advance reference motion BEFORE wrap-around: detect non-looping clip completion (P0-12)
        if self.motion_lib is not None:
            self.motion_times += self.dt
            clip_durs = self.motion_lib.clip_durations[self.motion_ids]
            clip_loops = self.motion_lib.clip_looping[self.motion_ids]
            self.motion_done = (~clip_loops) & (self.motion_times >= clip_durs)
            query_t = torch.where(clip_loops, self.motion_times, torch.minimum(self.motion_times, clip_durs))
            self.ref_state = self.motion_lib.query(self.motion_ids, query_t)

        # Contact health & NaN / Overflow Guard (uses REAL d.qacc + substep peak nacon/nefc + native d.overflow!)
        finite_state = (
            torch.isfinite(self._qpos_t).all(dim=-1)
            & torch.isfinite(self._qvel_t).all(dim=-1)
            & (~self._cpu_auto_reset_mask)
        )
        if self.use_gpu:
            health_gpu = self.telemetry.inspect_step_gpu(
                nacon_used_t=self._peak_nacon_t,
                naconmax=self.naconmax,
                per_world_nefc=self._peak_nefc_t,
                njmax=self.njmax,
                qacc=self._qacc_t,
                overflow_bits=self._accum_overflow_t if self._overflow_t is not None else None,
            )
            shared_overflow_t: torch.Tensor = health_gpu["shared_pool_overflow_t"]
            self._gpu_overflow_steps_t += shared_overflow_t.to(torch.int64).reshape(1)
            self._gpu_nonfinite_state_t += (~finite_state).sum(dtype=torch.int64).reshape(1)
            step_valid_mask: torch.Tensor = health_gpu["step_valid_mask"] & finite_state
        else:
            nacon_peak = int(self._peak_nacon_t[0].item())
            health = self.telemetry.inspect_step(
                nacon_used=nacon_peak,
                naconmax=self.naconmax,
                per_world_nefc=self._peak_nefc_t,
                njmax=self.njmax,
                qacc=self._qacc_t,
                max_penetration=None,
                foot_slip_speed=None,
                overflow_bits=None,
            )
            shared_overflow_bool = bool(health["shared_pool_overflow"])
            shared_overflow_t = torch.tensor(shared_overflow_bool, dtype=torch.bool, device=self.device)
            if shared_overflow_bool:
                self.overflow_steps += 1
            self.nonfinite_state_steps += int((~finite_state).sum().item())
            step_valid_mask = health["step_valid_mask"] & finite_state

        # Compute AMP post-step observation BEFORE auto-reset only when enabled
        amp_transition: Optional[torch.Tensor] = None
        if self.cfg.enable_amp_obs and self.cfg.robot.floating_base:
            cur_amp = extract_amp_obs(
                self.root_pos, self.root_quat, self.root_lin_vel_w, self.root_ang_vel_b, self.joint_pos, self.joint_vel
            )
            amp_raw = torch.cat([self.prev_amp_obs, cur_amp], dim=-1)
            amp_finite = torch.isfinite(amp_raw).all(dim=-1)
            step_valid_mask = step_valid_mask & amp_finite
            amp_transition = torch.where(step_valid_mask.unsqueeze(-1), amp_raw, torch.zeros_like(amp_raw))
            self.last_amp_obs = torch.where(step_valid_mask.unsqueeze(-1), cur_amp, torch.zeros_like(cur_amp))
        if self.use_gpu:
            self._gpu_masked_env_steps_t += (~step_valid_mask).sum(dtype=torch.int64).reshape(1)
        else:
            self.total_masked_env_steps += int((~step_valid_mask).sum().item())

        # Update ContactSensor BEFORE rewards & terminations (invalid steps are zeroed & frozen!)
        self.contact_sensor.update(self.dt, valid_mask=step_valid_mask)

        # Rewards & Terminations evaluated using CURRENT commands (BEFORE command resampling! P1-6)
        rewards = self.reward_manager.compute(self, self.dt, valid_mask=step_valid_mask)
        terminated, truncated = self.termination_manager.compute(self)
        if self.motion_lib is not None:
            truncated = truncated | self.motion_done

        # Strict 4-state contract: invalid steps are NOT true task terminations, mark truncated=True, valid=False
        invalid_mask = ~step_valid_mask
        terminated = terminated & step_valid_mask
        truncated = truncated | invalid_mask
        rewards = torch.where(step_valid_mask, rewards, torch.zeros_like(rewards))
        dones = terminated | truncated

        return {
            "rewards": rewards,
            "terminated": terminated,
            "truncated": truncated,
            "dones": dones,
            "any_done_t": dones.any(),
            "step_valid_mask": step_valid_mask,
            "shared_overflow_t": shared_overflow_t,
            "amp_transition": amp_transition,
        }

    @torch.inference_mode(False)
    @torch.no_grad()
    def step_apply_resets_and_obs(
        self,
        state: Dict[str, Any],
        has_done: bool,
        shared_overflow: bool,
        sync_log: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Phase 2b: capture true pre-reset terminal obs only when needed, reset done envs, and compute next obs."""
        rewards: torch.Tensor = state["rewards"]
        terminated: torch.Tensor = state["terminated"]
        truncated: torch.Tensor = state["truncated"]
        dones: torch.Tensor = state["dones"]
        step_valid_mask: torch.Tensor = state["step_valid_mask"]
        amp_transition: Optional[torch.Tensor] = state["amp_transition"]

        final_obs: Optional[torch.Tensor] = None
        final_critic_obs: Optional[torch.Tensor] = None
        ep_log: Dict[str, float] = {}

        if has_done:
            if self.cfg.compute_pre_reset_obs:
                # Capture true terminal/final observations BEFORE auto-reset (P0-14)
                self._cur_add_noise = False
                pre_reset_obs = self.obs_manager.compute_all(self, add_noise=False)
                self._cur_add_noise = True
                final_obs = pre_reset_obs["policy"]
                final_critic_obs = pre_reset_obs.get("critic", final_obs)

            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            ep_log = self.reward_manager.reset_envs(done_ids, sync_log=sync_log)
            if done_ids.numel() > 0:
                self.reset_envs(done_ids)
                if self.cfg.enable_amp_obs and self.cfg.robot.floating_base:
                    self.last_amp_obs = extract_amp_obs(
                        self.root_pos, self.root_quat, self.root_lin_vel_w, self.root_ang_vel_b, self.joint_pos, self.joint_vel
                    )

        # Command resampling AFTER rewards & terminal obs (for next observation)
        self.command_manager.step(self.dt)

        self._cur_add_noise = True
        obs_dict = self.obs_manager.compute_all(self, add_noise=True)
        policy_obs = obs_dict["policy"]
        critic_obs = obs_dict.get("critic", policy_obs)
        if final_obs is None:
            # No env finished this step (final_obs_mask is all False); avoid redundant second obs pass
            final_obs = policy_obs
            final_critic_obs = critic_obs

        # Pure time-out mask (strictly excludes simultaneous fall AND invalid physics steps! P0-14)
        pure_time_outs = truncated & (~terminated) & step_valid_mask

        step_result = StepResult(
            obs=policy_obs,
            critic_obs=critic_obs,
            reward=rewards,
            terminated=terminated,
            truncated=truncated,
            valid=step_valid_mask,
            final_obs=final_obs,
            final_critic_obs=final_critic_obs,
            final_obs_mask=dones,
            overflow_bits=self._accum_overflow_t.clone(),
            amp_transition=amp_transition,
        )

        extras: Dict[str, Any] = {
            "observations": obs_dict,
            "time_outs": pure_time_outs.float(),
            "step_valid_mask": step_valid_mask,
            "final_obs": final_obs,
            "final_critic_obs": final_critic_obs,
            "final_obs_mask": dones,
            "overflow_bits": step_result.overflow_bits,
            "shared_pool_overflow": shared_overflow,
            "step_result": step_result,
            "log": ep_log,
        }
        if amp_transition is not None:
            extras["amp_transition"] = amp_transition
        return policy_obs, rewards, terminated, truncated, extras

    @torch.inference_mode(False)
    @torch.no_grad()
    def step_apply_resets_and_obs_nosync(
        self,
        state: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Zero-sync GPU masked reset + obs path (identical for Unified & Lagrange, zero .cpu() sync!)."""
        rewards: torch.Tensor = state["rewards"]
        terminated: torch.Tensor = state["terminated"]
        truncated: torch.Tensor = state["truncated"]
        dones: torch.Tensor = state["dones"]
        step_valid_mask: torch.Tensor = state["step_valid_mask"]
        self._reset_envs_masked_gpu(dones)
        self.command_manager.step(self.dt)
        self._cur_add_noise = True
        obs_dict = self.obs_manager.compute_all(self, add_noise=True)
        policy_obs = obs_dict["policy"]
        critic_obs = obs_dict.get("critic", policy_obs)
        pure_time_outs = truncated & (~terminated) & step_valid_mask
        ovf_bits = self._accum_overflow_t
        step_result = StepResult(
            obs=policy_obs,
            critic_obs=critic_obs,
            reward=rewards,
            terminated=terminated,
            truncated=truncated,
            valid=step_valid_mask,
            final_obs=policy_obs,
            final_critic_obs=critic_obs,
            final_obs_mask=dones,
            overflow_bits=ovf_bits,
            amp_transition=None,
        )
        extras: Dict[str, Any] = {
            "observations": obs_dict,
            "time_outs": pure_time_outs.float(),
            "step_valid_mask": step_valid_mask,
            "final_obs": policy_obs,
            "final_critic_obs": critic_obs,
            "final_obs_mask": dones,
            "overflow_bits": ovf_bits,
            "shared_pool_overflow": None,
            "shared_pool_overflow_synced": False,
            "shared_pool_overflow_t": state["shared_overflow_t"],
            "step_result": step_result,
            "log": {},
        }
        return policy_obs, rewards, terminated, truncated, extras

    @torch.inference_mode(False)
    @torch.no_grad()
    def step_finalize(
        self, sync_log: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Phase 2 of split-step execution: wait physics, evaluate rewards/health, save terminal obs, auto-reset."""
        state = self.step_post_physics_nosync()
        if self._can_masked_reset and not sync_log:
            return self.step_apply_resets_and_obs_nosync(state)
        flags = torch.stack([state["any_done_t"], state["shared_overflow_t"]]).detach().cpu().tolist()
        return self.step_apply_resets_and_obs(
            state=state,
            has_done=bool(flags[0]),
            shared_overflow=bool(flags[1]),
            sync_log=sync_log,
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def step(
        self,
        actions: torch.Tensor,
        sync_log: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        self.step_launch_physics(actions)
        use_sync = self.cfg.sync_log if sync_log is None else bool(sync_log)
        return self.step_finalize(sync_log=use_sync)

    def assert_graph_pointers_stable(self) -> None:
        if self.use_gpu:
            ptrs = (
                self._qpos_t.data_ptr(),
                self._qvel_t.data_ptr(),
                self._qacc_t.data_ptr(),
                self._ctrl_t.data_ptr(),
            )
            if ptrs != self._captured_ptrs:
                raise RuntimeError("CUDA Graph buffer pointers mutated!")

    def drop_rate(self) -> float:
        return float(self.telemetry.summarize_iteration().sample_drop_rate)

    def reset_telemetry(self) -> None:
        self.telemetry.reset_iteration_stats()
        self._gpu_overflow_steps_t.zero_()
        self._gpu_nonfinite_state_t.zero_()
        self._gpu_masked_env_steps_t.zero_()
        self.overflow_steps = 0
        self.nonfinite_state_steps = 0
        self.total_masked_env_steps = 0

    def get_telemetry_breakdown(self) -> Dict[str, Any]:
        """Return strictly separated capacity, native-bit, anomaly, and final masked-row stats."""
        self._flush_gpu_counters()
        rep = self.telemetry.summarize_iteration()
        return {
            "num_envs": self.num_envs,
            "naconmax": self.naconmax,
            "njmax": self.njmax,
            "shared_pool_drop_policy": self.telemetry.shared_pool_drop_policy,
            "total_control_steps": rep.total_control_steps,
            "total_env_steps": rep.total_env_steps,
            "shared_pool_peak_ratio": round(rep.shared_pool_peak_ratio, 4),
            "per_world_nj_peak_ratio": round(rep.per_world_nj_peak_ratio, 4),
            "shared_pool_overflow_steps": rep.shared_pool_overflow_steps,
            "shared_pool_dropped_env_steps": rep.shared_pool_dropped_env_steps,
            "capacity_full_steps": rep.capacity_full_steps,
            "native_fatal_world_steps": rep.native_overflow_events,
            "native_bit_world_counts": {k: v for k, v in rep.native_bit_world_counts.items() if v > 0},
            "per_world_nj_overflow_count": rep.per_world_nj_overflow_count,
            "qacc_spike_count": rep.qacc_spike_count,
            "nonfinite_qacc_count": rep.nonfinite_qacc_count,
            "nonfinite_state_steps": self.nonfinite_state_steps,
            "telemetry_dropped_env_steps": rep.dropped_env_steps,
            "final_masked_env_steps": self.total_masked_env_steps,
            "telemetry_drop_rate": round(rep.sample_drop_rate, 6),
            "final_masked_rate": round(self.total_masked_env_steps / max(1, rep.total_env_steps), 6),
        }

    # ------------------------------------------------------------------
    # v1.4 CPU MuJoCo vs GPU MuJoCo Warp Golden Trajectory Parity
    # ------------------------------------------------------------------
    def verify_cpu_gpu_parity(self, num_steps: int = 20, env_idx: int = 0) -> Dict[str, Any]:
        """Compare physics trajectory against golden CPU MuJoCo from identical state & controls.

        Reports actual backend, rejects any NaN/Inf immediately, uses quaternion geodesic error
        (invariant to q/-q), and executes on the production CUDA stream path.
        """
        self.reset(seed=self.cfg.seed)
        d_cpu = mujoco.MjData(self.mjm)
        q0 = self._qpos_t[env_idx].detach().cpu().numpy().copy()
        v0 = self._qvel_t[env_idx].detach().cpu().numpy().copy()
        d_cpu.qpos[:] = q0
        d_cpu.qvel[:] = v0
        mujoco.mj_forward(self.mjm, d_cpu)

        max_qpos_err = 0.0
        max_qvel_err = 0.0
        max_quat_err_rad = 0.0
        first_diverge_step = -1
        rng = np.random.RandomState(123)
        rqa = self.root_qpos_adr

        for step_i in range(num_steps):
            act_np = rng.uniform(-0.3, 0.3, size=(self.nu,)).astype(np.float32)
            act_t = torch.from_numpy(act_np).to(self.device).unsqueeze(0).expand(self.num_envs, -1)
            delayed = self.actuators.push_action(act_t)
            for _ in range(self.decimation):
                ctrl, _ = self.actuators.compute_ctrl(delayed, self.joint_pos, self.joint_vel)
                ctrl_cpu = ctrl[env_idx].detach().cpu().numpy().copy()
                if self.use_gpu:
                    with wp.ScopedDevice(self.wp_device), torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
                        self._ctrl_t.copy_(ctrl)
                        if self._step_graph is not None:
                            wp.capture_launch(self._step_graph, stream=self.wp_stream)
                        else:
                            mjw.step(self.m, self.d)
                        wp.synchronize_stream(self.wp_stream)
                else:
                    self._ctrl_t.copy_(ctrl)
                    for i, dc in enumerate(self._cpu_datas):
                        dc.ctrl[:] = ctrl[i].detach().cpu().numpy()
                        mujoco.mj_step(self.mjm, dc)
                    self._sync_cpu_to_tensors()

                d_cpu.ctrl[:] = ctrl_cpu
                mujoco.mj_step(self.mjm, d_cpu)

            q_gpu = self._qpos_t[env_idx].detach().cpu().numpy()
            v_gpu = self._qvel_t[env_idx].detach().cpu().numpy()
            if not (np.all(np.isfinite(q_gpu)) and np.all(np.isfinite(v_gpu)) and np.all(np.isfinite(d_cpu.qpos))):
                return {
                    "backend": self.caps.backend,
                    "num_steps": float(step_i + 1),
                    "finite": False,
                    "max_qpos_err": float("inf"),
                    "max_qvel_err": float("inf"),
                    "max_quat_err_rad": float("inf"),
                    "first_diverge_step": step_i,
                }

            # Sign-invariant quaternion geodesic error for floating base; Euclidean error for remaining qpos
            q_diff = np.abs(q_gpu - d_cpu.qpos)
            if self.cfg.robot.floating_base:
                qg_q = q_gpu[rqa + 3 : rqa + 7]
                qc_q = d_cpu.qpos[rqa + 3 : rqa + 7]
                dot = abs(float(np.dot(qg_q, qc_q)) / max(1e-9, float(np.linalg.norm(qg_q) * np.linalg.norm(qc_q))))
                quat_err = 2.0 * math.acos(min(1.0, dot))
                max_quat_err_rad = max(max_quat_err_rad, quat_err)
                q_diff[rqa + 3 : rqa + 7] = 0.0

            q_err = float(np.max(q_diff))
            v_err = float(np.max(np.abs(v_gpu - d_cpu.qvel)))
            if first_diverge_step < 0 and (q_err > 1e-2 or max_quat_err_rad > 1e-2):
                first_diverge_step = step_i
            max_qpos_err = max(max_qpos_err, q_err)
            max_qvel_err = max(max_qvel_err, v_err)

        return {
            "backend": self.caps.backend,
            "num_steps": float(num_steps),
            "finite": True,
            "max_qpos_err": max_qpos_err,
            "max_qvel_err": max_qvel_err,
            "max_quat_err_rad": max_quat_err_rad,
            "first_diverge_step": first_diverge_step,
        }


# ---------------------------------------------------------------------------
# Built-in Standard Task Factories (CartPole, Go1 Quadruped, G1 29-DoF, DeepMimic)
# ---------------------------------------------------------------------------

def make_cartpole_env(
    num_envs: int = 512,
    device: str = "cuda:0",
    episode_length_s: float = 10.0,
) -> HumaLabManagerEnv:
    """Classic Inverted Pendulum / CartPole task via HumaLabManagerEnv."""
    cfg = ManagerEnvCfg(
        robot=cartpole_cfg(),
        num_envs=num_envs,
        episode_length_s=episode_length_s,
        actuator_sim2real=ActuatorSim2RealCfg(direct_torque_mode=True),
        nacon_per_world=4,
        njmax_per_world=16,
        device=device,
    )
    obs_terms = [
        ObservationTermCfg("cart_pos", lambda e: e._qpos_t[:, 0:1]),
        ObservationTermCfg("cart_vel", lambda e: e._qvel_t[:, 0:1]),
        ObservationTermCfg("pole_cos_sin", lambda e: torch.cat([torch.cos(e._qpos_t[:, 1:2]), torch.sin(e._qpos_t[:, 1:2])], dim=-1)),
        ObservationTermCfg("pole_vel", lambda e: e._qvel_t[:, 1:2]),
    ]
    reward_terms = [
        RewardTermCfg("alive_upright", lambda e: torch.cos(e._qpos_t[:, 1]).clamp(min=0.0), weight=50.0),
        RewardTermCfg("center_cart", lambda e: -0.2 * (e._qpos_t[:, 0] ** 2), weight=50.0),
        RewardTermCfg("action_l2", lambda e: -0.01 * (e.last_actions[:, 0] ** 2), weight=50.0),
    ]
    term_terms = [
        TerminationTermCfg("pole_fallen", lambda e: torch.abs(e._qpos_t[:, 1]) > 0.45, time_out=False),
        TerminationTermCfg("cart_oob", lambda e: torch.abs(e._qpos_t[:, 0]) > 2.2, time_out=False),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]
    return HumaLabManagerEnv(cfg, obs_terms, reward_terms, term_terms)


def make_quadruped_locomotion_env(
    num_envs: int = 512,
    terrain_kind: str = "rough",
    device: str = "cuda:0",
    xml_path: Optional[str] = None,
    enable_sim2real: bool = True,
) -> HumaLabManagerEnv:
    """Unitree Go1 12-DoF Quadruped velocity-tracking locomotion on flat/rough/mixed terrain."""
    robot = unitree_go1_cfg(xml_path=xml_path)
    terrain = HeightfieldTerrainCfg(kind=terrain_kind, rough_amplitude=0.045, scan_x=(-0.2, 0.0, 0.2, 0.4), scan_y=(-0.15, 0.0, 0.15))
    sim2real = (
        ActuatorSim2RealCfg(
            max_delay_steps=1,
            use_torque_speed_envelope=True,
            kp_scale_range=(0.9, 1.1),
            kd_scale_range=(0.9, 1.1),
            coulomb_friction_range=(0.0, 0.2),
        )
        if enable_sim2real
        else ActuatorSim2RealCfg()
    )
    push = ExternalPushCfg(enabled=enable_sim2real, interval_s=5.0, max_lin_vel_xy=0.5, max_ang_vel_z=0.3)
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=12.0,
        terrain=terrain,
        actuator_sim2real=sim2real,
        push=push,
        nacon_per_world=48,
        njmax_per_world=192,
        device=device,
    )
    caps = resolve_backend_and_device(device)
    cmd_mgr = UniformVelocityCommand(num_envs, caps.device, vx_range=(0.4, 1.2), vy_range=(-0.3, 0.3), yaw_range=(-0.6, 0.6))

    def _base_obs(group: str) -> List[ObservationTermCfg]:
        noise = 0.02 if group == "policy" else 0.0
        terms = [
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, noise_std=noise, group=group),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, noise_std=noise, group=group),
            ObservationTermCfg("cmd", lambda e: e.commands, group=group),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, noise_std=noise, group=group),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, noise_std=noise, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
            ObservationTermCfg("hscan", lambda e: e.cached_height_scan(add_noise=(group == "policy" and e._cur_add_noise)), clip=(-1.0, 1.0), group=group),
        ]
        if group == "critic":
            terms.insert(0, ObservationTermCfg("lin_vel", lambda e: e.root_lin_vel_b, scale=0.5, group="critic"))
        return terms

    obs_terms = _base_obs("policy") + _base_obs("critic")
    reward_terms = [
        RewardTermCfg("track_lin_vel", lambda e: torch.exp(-torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1) / 0.25), weight=2.5),
        RewardTermCfg("track_ang_vel", lambda e: torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.25), weight=1.0),
        RewardTermCfg("lin_vel_z_l2", lambda e: -(e.root_lin_vel_b[:, 2] ** 2), weight=1.5),
        RewardTermCfg("ang_vel_xy_l2", lambda e: -torch.sum(e.root_ang_vel_b[:, :2] ** 2, dim=-1), weight=0.05),
        RewardTermCfg("flat_orient", lambda e: -torch.sum(e.projected_gravity[:, :2] ** 2, dim=-1), weight=1.5),
        RewardTermCfg("dof_pose", lambda e: -torch.sum((e.joint_pos - e.default_joint_pos) ** 2, dim=-1), weight=0.15),
        RewardTermCfg("action_rate", lambda e: -torch.sum((e.last_actions - e.prev_actions) ** 2, dim=-1), weight=0.02),
        RewardTermCfg("torques", lambda e: -torch.sum(e.actuators.last_torque ** 2, dim=-1), weight=2e-5),
        RewardTermCfg("alive", lambda e: torch.ones(e.num_envs, device=e.device), weight=0.5),
    ]
    term_terms = [
        TerminationTermCfg("fallen_orient", lambda e: e.projected_gravity[:, 2] > -0.4, time_out=False),
        TerminationTermCfg("fallen_height", lambda e: (e.root_pos[:, 2] - e.terrain_height_at_root()) < 0.14, time_out=False),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]
    return HumaLabManagerEnv(cfg, obs_terms, reward_terms, term_terms, command_manager=cmd_mgr)


def make_g1_29dof_locomotion_env(
    num_envs: int = 512,
    terrain_kind: str = "flat",
    num_tier1_box_slots: int = 0,
    with_tier2_cart: bool = False,
    device: str = "cuda:0",
    xml_path: Optional[str] = None,
    enable_sim2real: bool = True,
    stream: Any = None,
    torch_stream: Optional[torch.cuda.Stream] = None,
    nacon_per_world: int = 72,
    njmax_per_world: int = 384,
    naconmax_override: Optional[int] = None,
    shared_pool_drop_policy: str = "bucket",
    enable_sleep: bool = False,
    inactive_asset_policy: str = "parked",
    tier2_cart_active_mask: Optional[List[bool]] = None,
    tier1_active_slots_per_env: Optional[List[int]] = None,
    use_fused_control_graph: bool = True,
    sync_log: bool = False,
    seed: int = 42,
) -> HumaLabManagerEnv:
    """Full 29-DoF Unitree G1 velocity-tracking locomotion (supports Tier-1 boxes & Tier-2 cart)."""
    robot = unitree_g1_29dof_cfg(xml_path=xml_path, legs_only=False)
    terrain = HeightfieldTerrainCfg(kind=terrain_kind, rough_amplitude=0.04, scan_x=(-0.2, 0.0, 0.2, 0.4, 0.6), scan_y=(-0.2, 0.0, 0.2))
    sim2real = (
        ActuatorSim2RealCfg(
            max_delay_steps=1,
            use_torque_speed_envelope=True,
            kp_scale_range=(0.9, 1.1),
            kd_scale_range=(0.9, 1.1),
            coulomb_friction_range=(0.0, 0.25),
        )
        if enable_sim2real
        else ActuatorSim2RealCfg()
    )
    push = ExternalPushCfg(enabled=enable_sim2real, interval_s=6.0, max_lin_vel_xy=0.4, max_ang_vel_z=0.25)
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=12.0,
        terrain=terrain,
        actuator_sim2real=sim2real,
        push=push,
        num_tier1_box_slots=num_tier1_box_slots,
        with_tier2_cart=with_tier2_cart,
        tier2_cart_active_mask=tier2_cart_active_mask,
        tier1_active_slots_per_env=tier1_active_slots_per_env,
        nacon_per_world=nacon_per_world,
        njmax_per_world=njmax_per_world,
        naconmax_override=naconmax_override,
        shared_pool_drop_policy=shared_pool_drop_policy,
        enable_sleep=enable_sleep,
        inactive_asset_policy=inactive_asset_policy,
        use_fused_control_graph=use_fused_control_graph,
        sync_log=sync_log,
        device=device,
        seed=seed,
    )
    caps = resolve_backend_and_device(device)
    cmd_mgr = UniformVelocityCommand(num_envs, caps.device, vx_range=(0.4, 1.0), vy_range=(-0.2, 0.2), yaw_range=(-0.5, 0.5))

    # Fixed identical obs schema across buckets (even when Tier-1/Tier-2 props are present!)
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
        ]
        if group == "critic":
            terms.insert(0, ObservationTermCfg("lin_vel", lambda e: e.root_lin_vel_b, scale=0.5, group="critic"))
        return terms

    obs_terms = _obs_group("policy") + _obs_group("critic")
    reward_terms = [
        RewardTermCfg("track_lin_vel", lambda e: torch.exp(-torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1) / 0.25), weight=2.5),
        RewardTermCfg("track_ang_vel", lambda e: torch.exp(-((e.root_ang_vel_b[:, 2] - e.commands[:, 2]) ** 2) / 0.25), weight=1.0),
        RewardTermCfg("base_height", lambda e: torch.exp(-(((e.root_pos[:, 2] - e.terrain_height_at_root()) - 0.74) ** 2) / 0.04), weight=1.0),
        RewardTermCfg("flat_orient", lambda e: -torch.sum(e.projected_gravity[:, :2] ** 2, dim=-1), weight=2.0),
        RewardTermCfg("lin_vel_z", lambda e: -(e.root_lin_vel_b[:, 2] ** 2), weight=1.0),
        RewardTermCfg("upper_body_pose", lambda e: -torch.sum((e.joint_pos[:, 12:] - e.default_joint_pos[12:]) ** 2, dim=-1), weight=0.4),
        RewardTermCfg("dof_pose", lambda e: -torch.sum((e.joint_pos - e.default_joint_pos) ** 2, dim=-1), weight=0.1),
        RewardTermCfg("action_rate", lambda e: -torch.sum((e.last_actions - e.prev_actions) ** 2, dim=-1), weight=0.015),
        RewardTermCfg("torques", lambda e: -torch.sum(e.actuators.last_torque ** 2, dim=-1), weight=5e-6),
        RewardTermCfg("alive", lambda e: e._ones_n, weight=0.8),
    ]
    term_terms = [
        TerminationTermCfg("fallen_orient", lambda e: e.projected_gravity[:, 2] > -0.5, time_out=False),
        TerminationTermCfg("fallen_height", lambda e: (e.root_pos[:, 2] - e.terrain_height_at_root()) < 0.42, time_out=False),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]
    return HumaLabManagerEnv(cfg, obs_terms, reward_terms, term_terms, command_manager=cmd_mgr, stream=stream, torch_stream=torch_stream)


def make_g1_29dof_deepmimic_env(
    motion_lib: GPUMotionLibrary,
    num_envs: int = 512,
    device: str = "cuda:0",
    xml_path: Optional[str] = None,
    use_rsi: bool = True,
) -> HumaLabManagerEnv:
    """Full 29-DoF Unitree G1 DeepMimic motion-imitation environment with RSI & phase obs."""
    robot = unitree_g1_29dof_cfg(xml_path=xml_path, legs_only=False)
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=num_envs,
        episode_length_s=10.0,
        terrain=HeightfieldTerrainCfg(kind="flat"),
        actuator_sim2real=ActuatorSim2RealCfg(use_torque_speed_envelope=True),
        motion_lib=motion_lib,
        use_rsi=use_rsi,
        nacon_per_world=64,
        njmax_per_world=256,
        device=device,
    )

    def _ref_dof_err(e: HumaLabManagerEnv) -> torch.Tensor:
        return e.ref_state["dof_pos"] - e.joint_pos

    def _ref_root_pos_err_local(e: HumaLabManagerEnv) -> torch.Tensor:
        return quat_rotate_inverse(e.root_quat, e.ref_state["root_pos"] - e.root_pos)

    def _obs_group(group: str) -> List[ObservationTermCfg]:
        return [
            ObservationTermCfg("root_z", lambda e: e.root_pos[:, 2:3], group=group),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, group=group),
            ObservationTermCfg("lin_vel", lambda e: e.root_lin_vel_b, scale=0.5, group=group),
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, group=group),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, group=group),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, group=group),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group=group),
            ObservationTermCfg("ref_dof_err", _ref_dof_err, group=group),
            ObservationTermCfg("ref_root_err", _ref_root_pos_err_local, clip=(-2.0, 2.0), group=group),
            ObservationTermCfg("ref_vel", lambda e: quat_rotate_inverse(e.root_quat, e.ref_state["root_lin_vel"]), scale=0.5, group=group),
            ObservationTermCfg("phase", lambda e: torch.cat([torch.sin(2.0 * math.pi * e.ref_state["phase"]), torch.cos(2.0 * math.pi * e.ref_state["phase"])], dim=-1), group=group),
        ]

    obs_terms = _obs_group("policy") + _obs_group("critic")
    reward_terms = [
        RewardTermCfg("imitation_qpos", lambda e: torch.exp(-2.0 * torch.mean((e.joint_pos - e.ref_state["dof_pos"]) ** 2, dim=-1)), weight=3.0),
        RewardTermCfg("imitation_qvel", lambda e: torch.exp(-0.1 * torch.mean((e.joint_vel - e.ref_state["dof_vel"]) ** 2, dim=-1)), weight=0.6),
        RewardTermCfg("imitation_root_z", lambda e: torch.exp(-20.0 * ((e.root_pos[:, 2] - e.ref_state["root_pos"][:, 2]) ** 2)), weight=1.0),
        RewardTermCfg("imitation_root_xy", lambda e: torch.exp(-2.0 * torch.sum((e.root_pos[:, :2] - e.ref_state["root_pos"][:, :2]) ** 2, dim=-1)), weight=1.5),
        RewardTermCfg("imitation_root_rot", lambda e: torch.exp(-2.5 * (quat_angle_diff(e.root_quat, e.ref_state["root_quat"]) ** 2)), weight=1.5),
        RewardTermCfg("imitation_root_vel", lambda e: torch.exp(-1.5 * torch.sum((e.root_lin_vel_w - e.ref_state["root_lin_vel"]) ** 2, dim=-1)), weight=1.0),
        RewardTermCfg("action_rate", lambda e: -torch.sum((e.last_actions - e.prev_actions) ** 2, dim=-1), weight=0.01),
    ]
    term_terms = [
        TerminationTermCfg("fallen", lambda e: (e.root_pos[:, 2] < 0.42) | (e.projected_gravity[:, 2] > -0.45), time_out=False),
        TerminationTermCfg("ref_drift", lambda e: torch.norm(e.root_pos[:, :2] - e.ref_state["root_pos"][:, :2], dim=-1) > 1.2, time_out=False),
        TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]
    return HumaLabManagerEnv(cfg, obs_terms, reward_terms, term_terms)
