"""Real GPU backend adapter connecting HumaLab buckets to MuJoCo Warp + NVIDIA CUDA Graphs.

Demonstrates on real Unitree G1 humanoid assets:
  1. Procedural MjSpec compilation per TopologySignature bucket (loco_only, Tier 1 box slots, Tier 2 articulated cart).
  2. Per-world batched model field expansion via `mjw.put_model(mjm, batch_sizes=...)`.
  3. Zero-copy Warp <-> PyTorch views (`wp.to_torch`) for controls, state, and Contact Health Telemetry.
  4. `wp.ScopedCapture` CUDA Graph capture & zero-recapture Tier 1 slot rebinding at episode reset.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mujoco
import torch

try:
    import mujoco_warp as mjw  # type: ignore
    import warp as wp  # type: ignore

    _HAS_MJWARP = True
except ImportError:
    mjw = None
    wp = None
    _HAS_MJWARP = False


def build_humanoid_bucket_model(
    g1_xml_path: str,
    num_box_slots: int = 0,
    with_articulated_cart: bool = False,
    timestep: float = 0.005,
) -> Tuple[mujoco.MjModel, Dict[str, List[int]]]:
    """Build a compiled MjModel for one bucket topology using MjSpec.

    Uses mjlab's exact Unitree G1 EntityCfg (real motor armatures, PD gains, collision config,
    and standing keyframe) when mjlab is installed for 100% apples-to-apples benchmarking.
    """
    try:
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
        from mjlab.entity.entity import Entity

        spec = Entity(get_g1_robot_cfg()).spec
    except ImportError:
        spec = mujoco.MjSpec.from_file(g1_xml_path)

    spec.option.timestep = timestep
    spec.option.iterations = 4
    spec.option.ls_iterations = 8
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    # Add ground plane if not already present
    has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms)
    if not has_plane:
        g_floor = spec.worldbody.add_geom()
        g_floor.name = "humalab_ground"
        g_floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        g_floor.size = [20.0, 20.0, 0.1]
        g_floor.friction = [0.9, 0.005, 0.0001]

    # Add Tier 1 fixed rigid-box prop slots
    slot_body_names: List[str] = []
    slot_geom_names: List[str] = []
    for s in range(num_box_slots):
        b = spec.worldbody.add_body()
        b.name = f"tier1_box_slot_{s}"
        b.pos = [0.65 + 0.45 * s, 0.0, 0.25]
        j = b.add_joint()
        j.name = f"tier1_box_free_{s}"
        j.type = mujoco.mjtJoint.mjJNT_FREE
        g = b.add_geom()
        g.name = f"tier1_box_geom_{s}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.16, 0.14, 0.14]
        g.mass = 3.0
        g.friction = [0.8, 0.005, 0.0001]
        slot_body_names.append(b.name)
        slot_geom_names.append(g.name)

    # Optionally add a Tier 2 articulated push-cart (changes DoF/topology -> isolated bucket!)
    if with_articulated_cart:
        cart = spec.worldbody.add_body()
        cart.name = "tier2_cart_base"
        cart.pos = [1.1, 0.0, 0.45]
        jx = cart.add_joint()
        jx.name = "cart_slide_x"
        jx.type = mujoco.mjtJoint.mjJNT_SLIDE
        jx.axis = [1.0, 0.0, 0.0]
        g_base = cart.add_geom()
        g_base.name = "cart_chassis"
        g_base.type = mujoco.mjtGeom.mjGEOM_BOX
        g_base.size = [0.30, 0.25, 0.18]
        g_base.mass = 10.0

        handle = cart.add_body()
        handle.name = "tier2_cart_handle"
        handle.pos = [-0.30, 0.0, 0.35]
        jh = handle.add_joint()
        jh.name = "cart_handle_hinge"
        jh.type = mujoco.mjtJoint.mjJNT_HINGE
        jh.axis = [0.0, 1.0, 0.0]
        jh.range = [-0.6, 0.6]
        jh.limited = True
        g_h = handle.add_geom()
        g_h.name = "cart_handle_bar"
        g_h.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g_h.size = [0.025, 0.22, 0.0]
        g_h.quat = [0.7071, 0.7071, 0.0, 0.0]
        g_h.mass = 1.5

    mjm = spec.compile()
    slot_body_ids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, n) for n in slot_body_names]
    slot_geom_ids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, n) for n in slot_geom_names]
    slot_qpos_adrs = [
        int(mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")])
        for s in range(num_box_slots)
    ]
    slot_qvel_adrs = [
        int(mjm.jnt_dofadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")])
        for s in range(num_box_slots)
    ]
    return mjm, {
        "slot_body_ids": slot_body_ids,
        "slot_geom_ids": slot_geom_ids,
        "slot_qpos_adrs": slot_qpos_adrs,
        "slot_qvel_adrs": slot_qvel_adrs,
    }


@dataclass
class MJWarpBenchmarkStats:
    name: str
    nworld: int
    nq: int
    nv: int
    nbody: int
    ngeom: int
    naconmax: int
    njmax: int
    capture_ms: float
    step_ms_mean: float
    total_fps: float
    peak_nacon: int
    peak_nefc: int
    overflow_detected: bool
    vram_allocated_mb: float
    graph_recaptures_after_rebind: int


class MJWarpCUDAGraphBucket:
    """Live MuJoCo Warp GPU bucket with CUDA Graph capture, zero-recapture Tier 1 rebinding,
    and zero-copy Contact Health Telemetry."""

    def __init__(
        self,
        name: str,
        mjm: mujoco.MjModel,
        slot_index_map: Dict[str, List[int]],
        nworld: int,
        naconmax: int,
        njmax: int,
        substeps: int = 4,
    ) -> None:
        if not _HAS_MJWARP:
            raise RuntimeError("mujoco_warp and warp are required for MJWarpCUDAGraphBucket")
        self.name = name
        self.mjm = mjm
        self.slot_index_map = slot_index_map
        self.nworld = nworld
        self.naconmax = naconmax
        self.njmax = njmax
        self.substeps = substeps

        # Expand Tier 0/1 model fields & derived fields across nworld (only on MJWarp 4.1+ with batch_sizes)
        import inspect

        batch_sizes = {
            "geom_size": nworld,
            "geom_aabb": nworld,
            "geom_rbound": nworld,
            "geom_friction": nworld,
            "geom_solref": nworld,
            "body_mass": nworld,
            "body_inertia": nworld,
        }
        sig = inspect.signature(mjw.put_model)
        if "batch_sizes" in sig.parameters:
            self.m = mjw.put_model(mjm, batch_sizes=batch_sizes)
        else:
            self.m = mjw.put_model(mjm)
        self.d = mjw.make_data(mjm, nworld=nworld, naconmax=naconmax, njmax=njmax)

        # Dedicated non-default Torch/Warp stream pair for CUDA Graph safety (P0-8)
        self.torch_stream = torch.cuda.Stream()
        self.wp_stream = wp.stream_from_torch(self.torch_stream)

        # Initialize upright pose from keyframe 0 if available, else qpos0
        init_qpos = mjm.key_qpos[0].copy() if mjm.nkey > 0 else mjm.qpos0.copy()
        self.qpos_torch = wp.to_torch(self.d.qpos)
        self.qvel_torch = wp.to_torch(self.d.qvel)
        self.qacc_torch = wp.to_torch(self.d.qacc)
        self.qacc_warmstart_torch = wp.to_torch(self.d.qacc_warmstart) if hasattr(self.d, "qacc_warmstart") else None
        self.ctrl_torch = wp.to_torch(self.d.ctrl)
        self.nacon_torch = wp.to_torch(self.d.nacon)
        self.nefc_torch = wp.to_torch(self.d.nefc)
        self.overflow_torch = wp.to_torch(self.d.overflow) if hasattr(self.d, "overflow") else None

        self.geom_size_torch = wp.to_torch(self.m.geom_size)
        self.geom_aabb_torch = wp.to_torch(self.m.geom_aabb) if hasattr(self.m, "geom_aabb") else None
        self.geom_rbound_torch = wp.to_torch(self.m.geom_rbound)
        self.body_mass_torch = wp.to_torch(self.m.body_mass)
        self.body_inertia_torch = wp.to_torch(self.m.body_inertia)

        self.qpos_torch[:] = torch.as_tensor(init_qpos, dtype=torch.float32, device="cuda").unsqueeze(0)
        self.qvel_torch.zero_()
        # Initialize ctrl via actuator_trnid -> jnt_qposadr (never assume actuator order == qpos order! P0-N07)
        if mjm.nu > 0:
            init_ctrl = torch.zeros(mjm.nu, dtype=torch.float32, device="cuda")
            for aid in range(mjm.nu):
                # Only write joint position target for position servos (biastype == AFFINE); torque actuators stay 0
                if int(mjm.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_AFFINE):
                    jid = int(mjm.actuator_trnid[aid, 0])
                    if 0 <= jid < mjm.njnt:
                        qadr = int(mjm.jnt_qposadr[jid])
                        init_ctrl[aid] = float(init_qpos[qadr])
            self.ctrl_torch[:] = init_ctrl.unsqueeze(0)
        else:
            self.ctrl_torch.zero_()

        # Record pointers to strictly prove zero CUDA Graph pointer drift on Tier 1 rebinding
        self._ptrs = (
            self.qpos_torch.data_ptr(),
            self.geom_size_torch.data_ptr(),
            self.geom_rbound_torch.data_ptr(),
            self.body_mass_torch.data_ptr(),
            self.body_inertia_torch.data_ptr(),
        )
        self.graph_capture_count = 0

        # Warmup JIT once outside capture, then capture multi-substep CUDA Graph on non-default stream
        with torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.wp_stream):
            mjw.step(self.m, self.d)
            wp.synchronize_stream(self.wp_stream)

            t0 = time.perf_counter()
            with wp.ScopedCapture(stream=self.wp_stream) as cap:
                for _ in range(self.substeps):
                    mjw.step(self.m, self.d)
            wp.synchronize_stream(self.wp_stream)
        self.capture_ms = (time.perf_counter() - t0) * 1000.0
        self.graph = cap.graph
        self.graph_capture_count = 1

    def rebind_tier1_box_slots_inplace(
        self,
        env_ids: torch.Tensor,
        slot_idx: int,
        active_mask: torch.Tensor,
        half_extents: torch.Tensor,
        masses: torch.Tensor,
    ) -> None:
        """In-place Tier 1 slot rebinding (size, aabb, rbound, mass, inertia, velocity & safe parking) with ZERO recapture."""
        b_id = self.slot_index_map["slot_body_ids"][slot_idx]
        g_id = self.slot_index_map["slot_geom_ids"][slot_idx]
        q_adr = self.slot_index_map["slot_qpos_adrs"][slot_idx]
        v_adr = self.slot_index_map.get("slot_qvel_adrs", [None] * (slot_idx + 1))[slot_idx]

        # Active worlds get target geometry, mass & exact box principal inertia; inactive get tiny valid inertia
        eff_extents = torch.where(active_mask.unsqueeze(-1), half_extents, torch.full_like(half_extents, 0.05))
        eff_mass = torch.where(active_mask, masses, torch.full_like(masses, 0.1))
        rbounds = torch.linalg.norm(eff_extents, dim=-1)

        hx, hy, hz = eff_extents[:, 0], eff_extents[:, 1], eff_extents[:, 2]
        inertia = torch.stack(
            [
                (1.0 / 3.0) * eff_mass * (hy * hy + hz * hz),
                (1.0 / 3.0) * eff_mass * (hx * hx + hz * hz),
                (1.0 / 3.0) * eff_mass * (hx * hx + hy * hy),
            ],
            dim=-1,
        )

        self.geom_size_torch[env_ids, g_id] = eff_extents
        self.geom_rbound_torch[env_ids, g_id] = rbounds
        if self.geom_aabb_torch is not None and self.geom_aabb_torch.ndim >= 3 and self.geom_aabb_torch.shape[0] == self.nworld:
            # Update local AABB half-extents [center(3), size(3)]
            self.geom_aabb_torch[env_ids, g_id, 0:3] = 0.0
            self.geom_aabb_torch[env_ids, g_id, 3:6] = eff_extents
        self.body_mass_torch[env_ids, b_id] = eff_mass
        self.body_inertia_torch[env_ids, b_id] = inertia

        # Park inactive slots horizontally away on the ground plane (NEVER below z=0 plane! P0-2)
        active_x = torch.full_like(masses, 0.65 + 0.45 * slot_idx)
        park_x = torch.full_like(masses, 50.0 + 2.0 * slot_idx)
        park_y = torch.where(active_mask, torch.zeros_like(masses), torch.full_like(masses, 50.0))
        park_z = torch.where(active_mask, hz + 0.01, torch.full_like(masses, 0.05))
        self.qpos_torch[env_ids, q_adr + 0] = torch.where(active_mask, active_x, park_x)
        self.qpos_torch[env_ids, q_adr + 1] = park_y
        self.qpos_torch[env_ids, q_adr + 2] = park_z
        self.qpos_torch[env_ids, q_adr + 3] = 1.0
        self.qpos_torch[env_ids, q_adr + 4 : q_adr + 7] = 0.0

        # Clear inherited freejoint velocity and solver warmstart (P0-7)
        if v_adr is not None:
            self.qvel_torch[env_ids, v_adr : v_adr + 6] = 0.0
            if self.qacc_warmstart_torch is not None:
                self.qacc_warmstart_torch[env_ids, v_adr : v_adr + 6] = 0.0

        cur_ptrs = (
            self.qpos_torch.data_ptr(),
            self.geom_size_torch.data_ptr(),
            self.geom_rbound_torch.data_ptr(),
            self.body_mass_torch.data_ptr(),
            self.body_inertia_torch.data_ptr(),
        )
        if cur_ptrs != self._ptrs:
            raise RuntimeError("GPU buffer address shifted during Tier 1 rebind!")

    def step_graph(self) -> None:
        wp.capture_launch(self.graph, stream=self.wp_stream)

    def read_telemetry(self) -> Tuple[int, int, bool]:
        wp.synchronize_stream(self.wp_stream)
        nacon = int(self.nacon_torch[0].item())
        peak_nefc = int(self.nefc_torch.max().item())
        from humalab.contact.telemetry import OVERFLOW_FATAL_MASK

        native_overflow = (
            bool(((self.overflow_torch & OVERFLOW_FATAL_MASK) != 0).any().item())
            if self.overflow_torch is not None
            else False
        )
        overflow = native_overflow or (nacon > self.naconmax) or (peak_nefc > self.njmax)
        return nacon, peak_nefc, overflow
