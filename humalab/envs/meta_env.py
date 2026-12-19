"""Zero-Invasive HumaLabMetaEnv for Unitree G1 12-DoF (MuJoCo Warp 4.1 + Cold-Start FR-UED).

Design philosophy:
  The simulation infrastructure transparently serves ANY upper-layer RL framework from Iter 0
  cold start — without forcing pretraining stages, custom reward hacks, or CUDA Graph recaptures.

Usage from ANY upper-layer RL loop (e.g., PPO, RSL-RL, AMP, TMP):
    env = HumaLabMetaEnv(num_envs=512, mode="meta")  # or mode="uniform"
    obs, extras = env.reset()
    for it in range(num_iters):
        for t in range(horizon):
            act = policy(obs)
            obs, rew, term, trunc, extras = env.step(act)
        ppo_update(...)
        env.on_iteration_end(policy_fn=det_policy, value_fn=critic_value)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..meta.forked_regret import (
    ColdStartForkedRegretEstimator,
    KLConstrainedBoltzmannMetaGenerator,
    PolicyFn,
    RecipeCatalog,
    ValueFn,
)
from ..meta.frontier_seeding import (
    BatchedFrontierStateHarvester,
    FrontierStatePool,
)

# 4x4x4x4 = 256 asset catalog (all Gate-1 verified physical ranges!)
CATALOG_H: Tuple[float, ...] = (0.00, 0.05, 0.10, 0.15)       # Stair step height (m)
CATALOG_D: Tuple[float, ...] = (0.26, 0.32, 0.38, 0.44)       # Stair tread depth (m)
CATALOG_M: Tuple[float, ...] = (0.001, 2.0, 4.0, 6.0)         # Forward torso payload mass (kg)
CATALOG_MU: Tuple[float, ...] = (0.55, 0.75, 0.95, 1.15)      # Foot-terrain friction

NUM_STAIRS = 6
COURSE_LEN = 3.2
STAIR_START_X = 0.45   # Clean flat runway before step 0; exact front face of step k at STAIR_START_X + k * d
STAIR_HALF_X = 0.22    # Fixed box half-length (>= max(CATALOG_D)/2 -> zero gap between steps!)
STAIR_HALF_H = 0.25    # Fixed box half-height; top face sits at mocap_pos.z + STAIR_HALF_H
STAIR_WIDTH = 3.0


def build_g1_recipe_catalog(device: torch.device | str = "cpu") -> RecipeCatalog:
    return RecipeCatalog.from_axes(
        [
            ("stair_h", CATALOG_H),
            ("stair_d", CATALOG_D),
            ("payload_kg", CATALOG_M),
            ("friction_mu", CATALOG_MU),
        ],
        device=device,
    )


def build_g1_holdout_suites(
    seed: int = 2026,
) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float]]]:
    """Fixed deterministic Hold-Out ID (64) & Hard Frontier (64, h>=0.10 & m>=2kg) suites."""
    rng = np.random.RandomState(seed)
    id_suite: List[Tuple[float, float, float, float]] = []
    hard_suite: List[Tuple[float, float, float, float]] = []
    for _ in range(64):
        id_suite.append(
            (
                float(rng.choice(CATALOG_H)),
                float(rng.choice(CATALOG_D)),
                float(rng.choice(CATALOG_M)),
                float(rng.choice(CATALOG_MU)),
            )
        )
    for _ in range(64):
        hard_suite.append(
            (
                float(rng.choice([0.10, 0.15])),
                float(rng.choice([0.26, 0.32])),
                float(rng.choice([2.0, 4.0, 6.0])),
                float(rng.choice([0.55, 0.75, 0.95])),
            )
        )
    return id_suite, hard_suite


def _quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[:, 0:1]
    qvec = q[:, 1:4]
    a = v * (2.0 * qw * qw - 1.0)
    b = torch.cross(qvec, v, dim=-1) * qw * 2.0
    c = qvec * (torch.sum(qvec * v, dim=-1, keepdim=True) * 2.0)
    return a - b + c


def _build_g1_12dof_spec(payload_mass: float = 0.001):
    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
    from mjlab.entity.entity import Entity

    spec = Entity(get_g1_robot_cfg()).spec
    spec.option.timestep = 0.005
    spec.option.iterations = 8
    spec.option.ls_iterations = 16
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    # Weld upper body (waist & arms) at compile time -> clean 12-DoF bipedal locomotion
    leg_keywords = ("hip", "knee", "ankle")
    for a in [a for a in spec.actuators if not any(k in a.target for k in leg_keywords)]:
        spec.delete(a)
    for b in spec.bodies:
        for j in list(b.joints):
            if j.type == mujoco.mjtJoint.mjJNT_HINGE and not any(k in j.name for k in leg_keywords):
                spec.delete(j)
    for k in list(spec.keys):
        spec.delete(k)

    # Ground plane
    gf = spec.worldbody.add_geom()
    gf.name = "humalab_floor"
    gf.type = mujoco.mjtGeom.mjGEOM_PLANE
    gf.size = [30.0, 30.0, 0.1]
    gf.friction = [0.9, 0.005, 0.0001]
    gf.contype = 1
    gf.conaffinity = 1

    # 6 mocap="true" fixed-size stair blocks (Gate-1 Check 1A/1B verified 17nm CPU parity!)
    for k in range(NUM_STAIRS):
        mb = spec.worldbody.add_body()
        mb.name = f"stair_mocap_{k}"
        mb.mocap = True
        mb.pos = [STAIR_START_X + (k + 0.5) * 0.35, 0.0, -0.50]
        mg = mb.add_geom()
        mg.name = f"stair_geom_{k}"
        mg.type = mujoco.mjtGeom.mjGEOM_BOX
        mg.pos = [0.0, 0.0, 0.0]
        mg.size = [0.22, STAIR_WIDTH * 0.5, STAIR_HALF_H]
        mg.friction = [0.9, 0.005, 0.0001]
        mg.contype = 1
        mg.conaffinity = 1

    # Forward torso payload body (Gate-1 Check 1D verified: synced with full mj_setConst!)
    torso = next(b for b in spec.bodies if "torso" in b.name)
    pb = torso.add_body()
    pb.name = "forward_payload"
    pb.pos = [0.20, 0.0, 0.10]
    pg = pb.add_geom()
    pg.name = "forward_payload_g"
    pg.type = mujoco.mjtGeom.mjGEOM_BOX
    pg.size = [0.12, 0.14, 0.10]
    pg.mass = payload_mass
    pg.contype = 0
    pg.conaffinity = 0
    return spec


def precompile_g1_assets(device: torch.device | str = "cuda"):
    """Compile base 12-DoF Unitree G1 MjModel + exact mj_setConst payload tables."""
    import mujoco

    dev = torch.device(device)
    mjm_base = _build_g1_12dof_spec(payload_mass=CATALOG_M[0]).compile()
    assert mjm_base.nu == 12, f"Expected 12 leg DoF, got nu={mjm_base.nu}"

    init_qpos = mjm_base.qpos0.copy()
    init_qpos[2] = 0.785  # Avoids initial foot-ground pop
    for jid in range(mjm_base.njnt):
        jname = mujoco.mj_id2name(mjm_base, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not jname:
            continue
        qadr = int(mjm_base.jnt_qposadr[jid])
        if "hip_pitch" in jname:
            init_qpos[qadr] = -0.312
        elif "knee" in jname:
            init_qpos[qadr] = 0.669
        elif "ankle_pitch" in jname:
            init_qpos[qadr] = -0.363

    pay_tables: Dict[str, List[np.ndarray]] = {
        "body_mass": [],
        "body_inertia": [],
        "body_subtreemass": [],
        "body_invweight0": [],
        "dof_invweight0": [],
    }
    for pm in CATALOG_M:
        m_pm = _build_g1_12dof_spec(payload_mass=pm).compile()
        pay_tables["body_mass"].append(m_pm.body_mass.copy())
        pay_tables["body_inertia"].append(m_pm.body_inertia.copy())
        pay_tables["body_subtreemass"].append(m_pm.body_subtreemass.copy())
        pay_tables["body_invweight0"].append(m_pm.body_invweight0.copy())
        pay_tables["dof_invweight0"].append(m_pm.dof_invweight0.copy())

    pay_tensors = {
        k: torch.as_tensor(np.stack(v, axis=0), dtype=torch.float32, device=dev)
        for k, v in pay_tables.items()
    }

    mocap_ids = [
        int(mjm_base.body_mocapid[mujoco.mj_name2id(mjm_base, mujoco.mjtObj.mjOBJ_BODY, f"stair_mocap_{k}")])
        for k in range(NUM_STAIRS)
    ]
    stair_gids = [
        mujoco.mj_name2id(mjm_base, mujoco.mjtObj.mjOBJ_GEOM, f"stair_geom_{k}")
        for k in range(NUM_STAIRS)
    ]
    floor_gid = mujoco.mj_name2id(mjm_base, mujoco.mjtObj.mjOBJ_GEOM, "humalab_floor")
    l_foot_bid = mujoco.mj_name2id(mjm_base, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_foot_bid = mujoco.mj_name2id(mjm_base, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    # Collect ALL foot collision geom IDs so per-world friction DR actually controls foot-ground friction (P0-16)
    foot_gids = [
        gid
        for gid in range(mjm_base.ngeom)
        if int(mjm_base.geom_bodyid[gid]) in (l_foot_bid, r_foot_bid)
        and (mjm_base.geom_contype[gid] != 0 or mjm_base.geom_conaffinity[gid] != 0)
    ]

    # Map actuator index i -> exact joint qpos address (mjlab orders actuators by motor type, not qpos order!)
    act_jids = [int(mjm_base.actuator_trnid[i, 0]) for i in range(mjm_base.nu)]
    act_qpos_adrs = [int(mjm_base.jnt_qposadr[jid]) for jid in act_jids]

    meta = {
        "init_qpos": torch.as_tensor(init_qpos, dtype=torch.float32, device=dev),
        "default_jpos": torch.as_tensor(init_qpos[7 : 7 + 12], dtype=torch.float32, device=dev),
        "default_ctrl": torch.as_tensor(init_qpos[act_qpos_adrs], dtype=torch.float32, device=dev),
        "mocap_ids": mocap_ids,
        "stair_gids": stair_gids,
        "floor_gid": floor_gid,
        "foot_bids": [l_foot_bid, r_foot_bid],
        "foot_gids": foot_gids,
        "pay_tensors": pay_tensors,
    }
    return mjm_base, meta


_SCAN_KERNEL = None


def _get_warp_scan_kernel():
    global _SCAN_KERNEL
    if _SCAN_KERNEL is not None:
        return _SCAN_KERNEL
    import warp as wp

    @wp.func
    def _stair_box_height(wx: float, wy: float, h: float, d: float) -> float:
        """Exact height matching the 6 finite stair boxes (x in [x0+k*d, x0+k*d+2*STAIR_HALF_X], |y|<=STAIR_WIDTH/2, P0-N02)."""
        if h <= 0.001 or wp.abs(wy) > (STAIR_WIDTH * 0.5):
            return 0.0
        best_z = 0.0
        for k in range(NUM_STAIRS):
            x_lo = STAIR_START_X + float(k) * d
            x_hi = x_lo + 2.0 * STAIR_HALF_X
            if wx >= x_lo and wx <= x_hi:
                top_z = float(k + 1) * h
                if top_z > best_z:
                    best_z = top_z
        return best_z

    @wp.kernel
    def _mocap_stairs_scan_kernel(
        base_pos: wp.array(dtype=wp.vec3),
        foot_pos: wp.array2d(dtype=wp.vec3),
        stair_h: wp.array(dtype=wp.float32),
        stair_d: wp.array(dtype=wp.float32),
        out_scan_h: wp.array2d(dtype=wp.float32),
        out_pelvis_h: wp.array(dtype=wp.float32),
        out_foot_clear: wp.array2d(dtype=wp.float32),
    ):
        eid = wp.tid()
        bp = base_pos[eid]
        h = stair_h[eid]
        d = stair_d[eid]

        ph = _stair_box_height(bp[0], bp[1], h, d)
        out_pelvis_h[eid] = ph

        for ix in range(5):
            dx = -0.10 + float(ix) * 0.16
            wx = bp[0] + dx
            for iy in range(3):
                dy = -0.16 + float(iy) * 0.16
                wy = bp[1] + dy
                sh = _stair_box_height(wx, wy, h, d)
                out_scan_h[eid, ix * 3 + iy] = sh - ph

        for f in range(2):
            fp = foot_pos[eid, f]
            fh = _stair_box_height(fp[0], fp[1], h, d)
            out_foot_clear[eid, f] = (fp[2] - 0.03) - fh

    _SCAN_KERNEL = _mocap_stairs_scan_kernel
    return _SCAN_KERNEL


class G1MocapStairsPool:
    """Zero-recapture MuJoCo Warp 4.1 GPU pool for Unitree G1 12-DoF (Gate-1 verified)."""

    def __init__(
        self,
        mjm,
        meta: Dict[str, object],
        nworld: int,
        substeps: int = 4,
        device: torch.device | str = "cuda",
    ) -> None:
        import mujoco_warp as mjw
        import warp as wp

        self.device = torch.device(device)
        self.mjm = mjm
        self.meta = meta
        self.nworld = nworld
        self.substeps = substeps
        self.nu = int(mjm.nu)
        # Sized from empirical Gate-2 telemetry (48/world overflowed broadphase when G1 fell across stairs!)
        self.naconmax = 96 * nworld
        self.njmax = 256

        bs = {
            "geom_friction": nworld,
            "body_mass": nworld,
            "body_inertia": nworld,
            "body_subtreemass": nworld,
            "body_invweight0": nworld,
            "dof_invweight0": nworld,
        }
        self.m = mjw.put_model(mjm, batch_sizes=bs)
        # Suppress stdout warning spam inside CUDA graphs; ContactHealthMonitor tracks overflows strictly on GPU
        if hasattr(self.m, "opt") and hasattr(self.m.opt, "warn_overflow"):
            self.m.opt.warn_overflow = 0
        self.d = mjw.make_data(mjm, nworld=nworld, naconmax=self.naconmax, njmax=self.njmax)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.qacc = wp.to_torch(self.d.qacc)
        self.qacc_warmstart = wp.to_torch(self.d.qacc_warmstart)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.xpos = wp.to_torch(self.d.xpos)
        self.mocap_pos = wp.to_torch(self.d.mocap_pos)
        self.nacon = wp.to_torch(self.d.nacon)
        self.nefc = wp.to_torch(self.d.nefc)
        self.overflow = wp.to_torch(self.d.overflow) if hasattr(self.d, "overflow") else None

        self.geom_friction = wp.to_torch(self.m.geom_friction)
        self.body_mass = wp.to_torch(self.m.body_mass)
        self.body_inertia = wp.to_torch(self.m.body_inertia)
        self.body_subtreemass = wp.to_torch(self.m.body_subtreemass)
        self.body_invweight0 = wp.to_torch(self.m.body_invweight0)
        self.dof_invweight0 = wp.to_torch(self.m.dof_invweight0)

        self.init_qpos = meta["init_qpos"]
        self.default_jpos = meta["default_jpos"]
        self.default_ctrl = meta["default_ctrl"]
        self.mocap_ids = meta["mocap_ids"]
        self.stair_gids = meta["stair_gids"]
        self.floor_gid = meta["floor_gid"]
        self.foot_bids = meta["foot_bids"]
        self.foot_gids = meta.get("foot_gids", [])
        self.pay_tensors = meta["pay_tensors"]
        self.pay_lut = torch.tensor(CATALOG_M, dtype=torch.float32, device=self.device)
        self.grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).expand(nworld, 3)

        # Per-world active recipe state
        self.stair_h = torch.zeros(nworld, dtype=torch.float32, device=self.device)
        self.stair_d = torch.full((nworld,), 0.32, dtype=torch.float32, device=self.device)
        self.payload_idx = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.payload_kg = torch.zeros(nworld, dtype=torch.float32, device=self.device)
        self.fric_mu = torch.full((nworld,), 0.90, dtype=torch.float32, device=self.device)
        self.cmd_vx = torch.full((nworld,), 0.60, dtype=torch.float32, device=self.device)
        self.prev_act = torch.zeros((nworld, self.nu), dtype=torch.float32, device=self.device)
        self.step_count = torch.zeros(nworld, dtype=torch.int32, device=self.device)
        self.phase_offset = torch.zeros(nworld, dtype=torch.float32, device=self.device)

        self.scan_h = torch.zeros((nworld, 15), dtype=torch.float32, device=self.device)
        self.pelvis_h = torch.zeros(nworld, dtype=torch.float32, device=self.device)
        self.foot_clear = torch.zeros((nworld, 2), dtype=torch.float32, device=self.device)
        self.prev_foot_pos = torch.zeros((nworld, 2, 3), dtype=torch.float32, device=self.device)

        self._ptrs = (
            self.qpos.data_ptr(),
            self.mocap_pos.data_ptr(),
            self.body_mass.data_ptr(),
            self.geom_friction.data_ptr(),
        )

        # Warmup & capture BOTH kinematics graph & step+kinematics graph on a dedicated non-default stream
        cap_torch_stream = torch.cuda.Stream(device=self.device)
        cap_wp_stream = wp.stream_from_torch(cap_torch_stream)
        with torch.cuda.stream(cap_torch_stream), wp.ScopedStream(cap_wp_stream):
            mjw.forward(self.m, self.d)
            mjw.step(self.m, self.d)
            mjw.kinematics(self.m, self.d)
            wp.synchronize_stream(cap_wp_stream)
            with wp.ScopedCapture(stream=cap_wp_stream) as fcap:
                mjw.kinematics(self.m, self.d)
            with wp.ScopedCapture(stream=cap_wp_stream) as cap:
                for _ in range(substeps):
                    mjw.step(self.m, self.d)
                # Refresh post-integrate kinematics so xpos matches qpos identically (P0-N03)
                mjw.kinematics(self.m, self.d)
            wp.synchronize_stream(cap_wp_stream)
        self.fwd_graph = fcap.graph
        self.graph = cap.graph
        self.graph_capture_count = 2  # Honest count: 1 kinematics graph + 1 step graph (P2-56)
        self._scan_kernel = _get_warp_scan_kernel()

        self.reset_with_recipes(
            torch.ones(nworld, dtype=torch.bool, device=self.device),
            torch.zeros(nworld, device=self.device),
            torch.full((nworld,), 0.32, device=self.device),
            torch.zeros(nworld, dtype=torch.long, device=self.device),
            torch.full((nworld,), 0.90, device=self.device),
            add_noise=False,
        )

    def reset_with_recipes(
        self,
        reset_mask: torch.Tensor,
        h_vec: torch.Tensor,
        d_vec: torch.Tensor,
        pay_idx_vec: torch.Tensor,
        mu_vec: torch.Tensor,
        add_noise: bool = True,
        cmd_vx_fixed: Optional[float] = None,
    ) -> None:
        import warp as wp

        m = reset_mask.unsqueeze(-1)
        N = self.nworld

        new_q = self.init_qpos.unsqueeze(0).expand(N, -1).clone()
        new_v = torch.zeros_like(self.qvel)
        if add_noise:
            new_q[:, 7 : 7 + self.nu] += torch.randn((N, self.nu), device=self.device) * 0.04
            new_v[:, :2] = (torch.rand((N, 2), device=self.device) - 0.5) * 0.16
            new_v[:, 6 : 6 + self.nu] = torch.randn((N, self.nu), device=self.device) * 0.08
            new_phase = torch.rand(N, device=self.device)
        else:
            new_phase = torch.zeros(N, device=self.device)
        self.qpos.copy_(torch.where(m, new_q, self.qpos))
        self.qvel.copy_(torch.where(m, new_v, self.qvel))
        self.qacc_warmstart.copy_(torch.where(m, torch.zeros_like(self.qacc_warmstart), self.qacc_warmstart))
        self.ctrl.copy_(torch.where(m, self.default_ctrl.unsqueeze(0).expand(N, -1), self.ctrl))
        self.prev_act.copy_(torch.where(m, torch.zeros_like(self.prev_act), self.prev_act))
        self.step_count.copy_(torch.where(reset_mask, torch.zeros_like(self.step_count), self.step_count))
        self.phase_offset.copy_(torch.where(reset_mask, new_phase, self.phase_offset))

        if cmd_vx_fixed is not None:
            new_vx = torch.full((N,), cmd_vx_fixed, device=self.device)
        else:
            new_vx = 0.45 + 0.35 * torch.rand(N, device=self.device)
        self.cmd_vx.copy_(torch.where(reset_mask, new_vx, self.cmd_vx))

        self.stair_h.copy_(torch.where(reset_mask, h_vec, self.stair_h))
        self.stair_d.copy_(torch.where(reset_mask, d_vec, self.stair_d))
        self.payload_idx.copy_(torch.where(reset_mask, pay_idx_vec, self.payload_idx))
        self.payload_kg.copy_(self.pay_lut[self.payload_idx])
        self.fric_mu.copy_(torch.where(reset_mask, mu_vec, self.fric_mu))

        has_stairs = self.stair_h > 0.001
        for k, mid in enumerate(self.mocap_ids):
            # Place front face (cx - STAIR_HALF_X) EXACTLY at STAIR_START_X + k * d for every d in CATALOG_D!
            cx = STAIR_START_X + k * self.stair_d + STAIR_HALF_X
            cz = torch.where(has_stairs, (k + 1) * self.stair_h - STAIR_HALF_H, torch.full_like(self.stair_h, -0.60))
            self.mocap_pos[:, mid, 0] = cx
            self.mocap_pos[:, mid, 1] = 0.0
            self.mocap_pos[:, mid, 2] = cz

        pidx = self.payload_idx
        self.body_mass.copy_(self.pay_tensors["body_mass"][pidx])
        self.body_inertia.copy_(self.pay_tensors["body_inertia"][pidx])
        self.body_subtreemass.copy_(self.pay_tensors["body_subtreemass"][pidx])
        self.body_invweight0.copy_(self.pay_tensors["body_invweight0"][pidx])
        self.dof_invweight0.copy_(self.pay_tensors["dof_invweight0"][pidx])

        # Sync per-world sliding friction to floor, stairs, AND all foot collision geoms (P0-16)!
        # Without writing foot_gids, foot priority=1 (or equal-priority max()) overrides ground friction!
        self.geom_friction[:, self.floor_gid, 0] = self.fric_mu
        for gid in self.stair_gids:
            self.geom_friction[:, gid, 0] = self.fric_mu
        for gid in self.foot_gids:
            self.geom_friction[:, gid, 0] = self.fric_mu

        # Launch kinematics on the active Torch stream so Torch<->Warp ordering is strictly serialized (P0-2)
        cur_ws = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        wp.capture_launch(self.fwd_graph, stream=cur_ws)
        fb0, fb1 = self.foot_bids
        cur_fp = torch.stack([self.xpos[:, fb0], self.xpos[:, fb1]], dim=1)
        # Only update prev_foot_pos on reset rows so surviving worlds' foot velocity history is untouched (P0-N04)
        self.prev_foot_pos.copy_(torch.where(reset_mask.view(N, 1, 1), cur_fp, self.prev_foot_pos))
        assert (
            self.qpos.data_ptr(),
            self.mocap_pos.data_ptr(),
            self.body_mass.data_ptr(),
            self.geom_friction.data_ptr(),
        ) == self._ptrs

    def apply_frontier_seeds(
        self,
        seed_indices: torch.Tensor,
        seed_states: Dict[str, torch.Tensor],
    ) -> None:
        """Overwrite resetting hard worlds with physics-verified critical frontier states (zero recapture)."""
        import warp as wp

        if seed_indices.numel() == 0:
            return
        self.qpos[seed_indices] = seed_states["qpos"]
        self.qvel[seed_indices] = seed_states["qvel"]
        self.qacc_warmstart[seed_indices] = 0.0
        self.prev_act[seed_indices] = seed_states["prev_act"]
        self.step_count[seed_indices] = seed_states["step_count"]
        self.phase_offset[seed_indices] = seed_states["phase_offset"]
        self.ctrl[seed_indices] = self.default_ctrl.unsqueeze(0) + 0.35 * seed_states["prev_act"].clamp(-3.5, 3.5)
        cur_ws = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        wp.capture_launch(self.fwd_graph, stream=cur_ws)
        fb0, fb1 = self.foot_bids
        cur_fp = torch.stack([self.xpos[:, fb0], self.xpos[:, fb1]], dim=1)
        self.prev_foot_pos[seed_indices] = cur_fp[seed_indices]

    def step_actions(self, actions: torch.Tensor) -> None:
        import warp as wp

        self.ctrl.copy_(self.default_ctrl.unsqueeze(0) + 0.35 * actions.clamp(-3.5, 3.5))
        cur_ws = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        wp.capture_launch(self.graph, stream=cur_ws)

    def commit_step_history(self, actions: torch.Tensor) -> None:
        """Update per-step foot & action history exactly ONCE per control step (P0-N04 / P1-13)."""
        fb0, fb1 = self.foot_bids
        foot_p = torch.stack([self.xpos[:, fb0], self.xpos[:, fb1]], dim=1)
        self.prev_foot_pos.copy_(foot_p)
        self.prev_act.copy_(actions)

    def compute_obs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure side-effect-free observation & slip computation (calling twice returns identical tensors! P0-N04)."""
        import warp as wp

        fb0, fb1 = self.foot_bids
        foot_p = torch.stack([self.xpos[:, fb0], self.xpos[:, fb1]], dim=1).contiguous()
        foot_v = (foot_p - self.prev_foot_pos) / (0.005 * self.substeps)

        base_p = self.qpos[:, :3].contiguous()
        base_q = self.qpos[:, 3:7]

        cur_ws = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        wp.launch(
            self._scan_kernel,
            dim=self.nworld,
            inputs=[
                wp.from_torch(base_p, dtype=wp.vec3),
                wp.from_torch(foot_p, dtype=wp.vec3),
                wp.from_torch(self.stair_h, dtype=wp.float32),
                wp.from_torch(self.stair_d, dtype=wp.float32),
            ],
            outputs=[
                wp.from_torch(self.scan_h, dtype=wp.float32),
                wp.from_torch(self.pelvis_h, dtype=wp.float32),
                wp.from_torch(self.foot_clear, dtype=wp.float32),
            ],
            stream=cur_ws,
        )

        proj_g = _quat_rotate_inverse(base_q, self.grav_w)
        lin_v = _quat_rotate_inverse(base_q, self.qvel[:, :3])
        # MuJoCo freejoint qvel[:, 3:6] is ALREADY body-frame angular velocity (DO NOT rotate again! P0-15)
        ang_v = self.qvel[:, 3:6]
        jpos_off = self.qpos[:, 7 : 7 + self.nu] - self.default_jpos.unsqueeze(0)
        jvel = self.qvel[:, 6 : 6 + self.nu] * 0.1
        soft_c = torch.exp(-torch.clamp(self.foot_clear, min=0.0) / 0.03)

        phase = (self.step_count.float() * (0.005 * self.substeps)) / 0.70 + self.phase_offset
        gait_sin = torch.sin(2.0 * math.pi * phase).unsqueeze(-1)
        gait_cos = torch.cos(2.0 * math.pi * phase).unsqueeze(-1)

        obs = torch.cat(
            [
                proj_g,                                           # 3
                ang_v * 0.25,                                     # 3
                self.cmd_vx.unsqueeze(-1),                        # 1
                gait_sin,                                         # 1
                gait_cos,                                         # 1
                jpos_off,                                         # 12
                jvel,                                             # 12
                self.prev_act,                                    # 12
                self.scan_h.clamp(-0.4, 0.4),                     # 15
                soft_c,                                           # 2
                (self.qpos[:, 2] - self.pelvis_h).unsqueeze(-1),  # 1
            ],
            dim=-1,
        )  # 63 dim

        cobs = torch.cat(
            [
                obs,
                lin_v,                                 # 3
                self.foot_clear.clamp(-0.1, 0.4),      # 2
                self.payload_kg.unsqueeze(-1) * 0.15,  # 1
                self.fric_mu.unsqueeze(-1),            # 1
            ],
            dim=-1,
        )  # 70 dim

        slip = (soft_c * (foot_v[..., :2] ** 2).sum(-1)).sum(-1)
        return obs, cobs, slip

    def compute_reward_and_done(self, act: torch.Tensor, slip: torch.Tensor):
        base_q = self.qpos[:, 3:7]
        proj_g = _quat_rotate_inverse(base_q, self.grav_w)
        lin_v = _quat_rotate_inverse(base_q, self.qvel[:, :3])
        # MuJoCo freejoint qvel[:, 3:6] is ALREADY body-frame angular velocity (P0-15)
        ang_v = self.qvel[:, 3:6]
        rel_z = self.qpos[:, 2] - self.pelvis_h

        w, qx, qy, qz = base_q[:, 0], base_q[:, 1], base_q[:, 2], base_q[:, 3]
        yaw_angle = torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        world_vx = self.qvel[:, 0]
        world_vy = self.qvel[:, 1]

        vx_err = (world_vx - self.cmd_vx) ** 2
        vy_err = world_vy ** 2
        yaw_err = ang_v[:, 2] ** 2
        heading_err = yaw_angle ** 2
        up_err = (proj_g[:, :2] ** 2).sum(-1)
        h_err = (rel_z - 0.74) ** 2
        j_err = ((self.qpos[:, 7 : 7 + self.nu] - self.default_jpos.unsqueeze(0)) ** 2).sum(-1)
        act_rate = ((act - self.prev_act) ** 2).sum(-1)

        stair_ahead = torch.clamp(self.scan_h[:, 6:].max(dim=-1).values, min=0.0)
        phase = (self.step_count.float() * (0.005 * self.substeps)) / 0.70 + self.phase_offset
        s_ph = torch.sin(2.0 * math.pi * phase)
        l_stance_des = (s_ph >= 0.0).float()
        r_stance_des = 1.0 - l_stance_des
        soft_c = torch.exp(-torch.clamp(self.foot_clear, min=0.0) / 0.03)
        swing_h_tgt = 0.09 + 1.1 * stair_ahead.clamp(0.0, 0.16)
        l_swing_rew = r_stance_des * torch.exp(-((self.foot_clear[:, 0] - swing_h_tgt) / 0.05) ** 2)
        r_swing_rew = l_stance_des * torch.exp(-((self.foot_clear[:, 1] - swing_h_tgt) / 0.05) ** 2)
        stance_match = l_stance_des * soft_c[:, 0] + r_stance_des * soft_c[:, 1]
        gait_rew = 0.25 * stance_match + 1.8 * (l_swing_rew + r_swing_rew) * (world_vx > 0.15).float()
        fwd_lin = 3.0 * torch.clamp(world_vx, min=-0.4, max=0.90)

        from humalab.contact.telemetry import OVERFLOW_FATAL_MASK, OVERFLOW_SHARED_POOL_MASK

        fatal_ov_bits = (self.overflow & OVERFLOW_FATAL_MASK) if self.overflow is not None else None
        native_ov = (fatal_ov_bits != 0) if fatal_ov_bits is not None else torch.zeros(self.nworld, dtype=torch.bool, device=self.device)
        shared_ov = (self.nacon[0] > self.naconmax) | (
            bool(((fatal_ov_bits & OVERFLOW_SHARED_POOL_MASK) != 0).any().item()) if fatal_ov_bits is not None else False
        )
        pw_ov = (
            (self.nefc > self.njmax)
            | (~torch.isfinite(self.qacc).all(-1))
            | (~torch.isfinite(self.qpos).all(-1))
            | (~torch.isfinite(self.qvel).all(-1))
            | (torch.nan_to_num(self.qacc, nan=0.0).abs().max(-1).values > 5000.0)
            | native_ov
        )
        fallen = (rel_z < 0.42) | (proj_g[:, 2] > -0.45) | (self.qpos[:, 1].abs() > 1.2)
        timeout = self.step_count >= 220

        term = fallen & (~pw_ov)
        trunc = timeout | pw_ov
        valid = (~pw_ov) & (~shared_ov)

        # Standard legged_gym/mjlab velocity-dominant reward with only_positive_rewards=True
        # (prevents both the standing-still trap AND the negative-reward early-termination suicide exploit!)
        rew = (
            4.5 * torch.exp(-vx_err / 0.25)
            + fwd_lin
            + gait_rew
            + 0.15
            - 0.60 * heading_err
            - 0.40 * vy_err
            - 0.15 * yaw_err
            - 1.50 * up_err
            - 1.50 * h_err
            - 0.04 * j_err
            - 0.01 * act_rate
            - 0.002 * (act ** 2).sum(-1)
            - 0.25 * (lin_v[:, 2] ** 2)
            - 0.05 * (ang_v[:, :2] ** 2).sum(-1)
            - 0.15 * slip
        )
        rew = torch.clamp(rew, min=0.0)
        return rew, term, trunc, valid

    # --- ForkableSimPool interface for ColdStartForkedRegretEstimator ---
    def reset_uniform_recipe(
        self,
        recipe: Tuple[float, ...],
        cmd_vx: float = 0.60,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, d, m_val, mu = recipe
        pidx = CATALOG_M.index(m_val)
        all_true = torch.ones(self.nworld, dtype=torch.bool, device=self.device)
        self.reset_with_recipes(
            all_true,
            torch.full((self.nworld,), h, device=self.device),
            torch.full((self.nworld,), d, device=self.device),
            torch.full((self.nworld,), pidx, dtype=torch.long, device=self.device),
            torch.full((self.nworld,), mu, device=self.device),
            add_noise=False,
            cmd_vx_fixed=cmd_vx,
        )
        obs, cobs, _ = self.compute_obs()
        return obs, cobs

    def step_and_eval(
        self,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.step_actions(actions)
        self.step_count += 1
        _, _, slip = self.compute_obs()
        rew, term, _, valid = self.compute_reward_and_done(actions, slip)
        self.commit_step_history(actions)
        obs, cobs, _ = self.compute_obs()
        return obs, cobs, rew, term, valid

    def snapshot_world0(self) -> Dict[str, torch.Tensor]:
        return {
            "qpos": self.qpos[0].clone(),
            "qvel": self.qvel[0].clone(),
            "qacc_warmstart": self.qacc_warmstart[0].clone(),
            "prev_foot_pos": self.prev_foot_pos[0].clone(),
            "prev_act": self.prev_act[0].clone(),
            "step_count": self.step_count[0].clone(),
            "phase_offset": self.phase_offset[0].clone(),
        }

    def snapshot_worlds(self, world_ids: Sequence[int]) -> List[Dict[str, torch.Tensor]]:
        """Snapshot multiple nominal worlds in one vectorized gather for Batched-M forking."""
        return [
            {
                "qpos": self.qpos[wid].clone(),
                "qvel": self.qvel[wid].clone(),
                "qacc_warmstart": self.qacc_warmstart[wid].clone(),
                "prev_foot_pos": self.prev_foot_pos[wid].clone(),
                "prev_act": self.prev_act[wid].clone(),
                "step_count": self.step_count[wid].clone(),
                "phase_offset": self.phase_offset[wid].clone(),
            }
            for wid in world_ids
        ]

    def reset_batched_recipes(
        self,
        recipes: Sequence[Tuple[float, ...]],
        repeats_per_recipe: int,
        cmd_vx: float = 0.60,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reset M recipes simultaneously, assigning worlds [m*K : (m+1)*K] to recipe m."""
        M = len(recipes)
        K = repeats_per_recipe
        assert M * K == self.nworld, f"Expected M*K={M * K} == nworld={self.nworld}"
        h_v = torch.tensor([r[0] for r in recipes], dtype=torch.float32, device=self.device).repeat_interleave(K)
        d_v = torch.tensor([r[1] for r in recipes], dtype=torch.float32, device=self.device).repeat_interleave(K)
        p_v = torch.tensor(
            [CATALOG_M.index(r[2]) for r in recipes], dtype=torch.long, device=self.device
        ).repeat_interleave(K)
        mu_v = torch.tensor([r[3] for r in recipes], dtype=torch.float32, device=self.device).repeat_interleave(K)
        all_true = torch.ones(self.nworld, dtype=torch.bool, device=self.device)
        self.reset_with_recipes(
            all_true,
            h_v,
            d_v,
            p_v,
            mu_v,
            add_noise=False,
            cmd_vx_fixed=cmd_vx,
        )
        obs, cobs, _ = self.compute_obs()
        return obs, cobs

    def broadcast_snapshot(self, snap: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        import warp as wp

        self.qpos[:] = snap["qpos"].unsqueeze(0)
        self.qvel[:] = snap["qvel"].unsqueeze(0)
        if "qacc_warmstart" in snap:
            self.qacc_warmstart[:] = snap["qacc_warmstart"].unsqueeze(0)
        else:
            self.qacc_warmstart.zero_()
        self.prev_act[:] = snap["prev_act"].unsqueeze(0)
        self.step_count[:] = snap["step_count"]
        self.phase_offset[:] = snap["phase_offset"]
        cur_ws = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        wp.capture_launch(self.fwd_graph, stream=cur_ws)
        if "prev_foot_pos" in snap:
            self.prev_foot_pos[:] = snap["prev_foot_pos"].unsqueeze(0)
        else:
            fb0, fb1 = self.foot_bids
            self.prev_foot_pos.copy_(torch.stack([self.xpos[:, fb0], self.xpos[:, fb1]], dim=1))
        obs, cobs, _ = self.compute_obs()
        return obs, cobs

    def broadcast_batched_snapshots(
        self,
        snaps_per_recipe: Sequence[Dict[str, torch.Tensor]],
        repeats_per_recipe: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Broadcast M per-recipe anchor snapshots to M*K worlds in ONE forward graph launch."""
        import warp as wp

        M = len(snaps_per_recipe)
        K = repeats_per_recipe
        assert M * K == self.nworld, f"Expected M*K={M * K} == nworld={self.nworld}"
        self.qpos.copy_(torch.stack([s["qpos"] for s in snaps_per_recipe], dim=0).repeat_interleave(K, dim=0))
        self.qvel.copy_(torch.stack([s["qvel"] for s in snaps_per_recipe], dim=0).repeat_interleave(K, dim=0))
        if all("qacc_warmstart" in s for s in snaps_per_recipe):
            self.qacc_warmstart.copy_(
                torch.stack([s["qacc_warmstart"] for s in snaps_per_recipe], dim=0).repeat_interleave(K, dim=0)
            )
        else:
            self.qacc_warmstart.zero_()
        self.prev_act.copy_(torch.stack([s["prev_act"] for s in snaps_per_recipe], dim=0).repeat_interleave(K, dim=0))
        self.step_count.copy_(torch.stack([s["step_count"] for s in snaps_per_recipe], dim=0).repeat_interleave(K))
        self.phase_offset.copy_(torch.stack([s["phase_offset"] for s in snaps_per_recipe], dim=0).repeat_interleave(K))
        cur_ws = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        wp.capture_launch(self.fwd_graph, stream=cur_ws)
        if all("prev_foot_pos" in s for s in snaps_per_recipe):
            self.prev_foot_pos.copy_(
                torch.stack([s["prev_foot_pos"] for s in snaps_per_recipe], dim=0).repeat_interleave(K, dim=0)
            )
        else:
            fb0, fb1 = self.foot_bids
            self.prev_foot_pos.copy_(torch.stack([self.xpos[:, fb0], self.xpos[:, fb1]], dim=1))
        obs, cobs, _ = self.compute_obs()
        return obs, cobs


class HumaLabMetaEnv:
    """Zero-invasive vectorized humanoid RL environment with built-in Cold-Start Meta-Generator.

    Supports mode="uniform" (standard uniform domain randomization over the 256-recipe catalog)
    and mode="meta" (principled Iter-0 cold-start G_H Forked-Regret Boltzmann Meta-Generator).
    Upper-layer RL code stays 100% identical across both modes!
    """

    def __init__(
        self,
        num_envs: int = 512,
        mode: str = "frontier_seed",
        ref_K: int = 64,
        meta_update_interval: int = 25,
        first_meta_iter: int = 25,
        probe_batch_size: int = 4,
        kl_budget: float = 0.18,
        trust_region_kl: float = 0.06,
        uniform_mix_alpha: float = 0.50,
        use_bootstrap: bool = False,
        bootstrap_ev_threshold: float = 0.70,
        batched_fork_pool: bool = True,
        frontier_seed_prob: float = 0.25,
        frontier_pool_capacity: int = 64,
        gamma: float = 0.99,
        substeps: int = 4,
        device: torch.device | str = "cuda",
        precompiled_assets: Optional[Tuple[object, Dict[str, object]]] = None,
    ) -> None:
        assert mode in ("uniform", "frontier_seed", "meta"), f"Invalid mode={mode}"
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.mode = mode
        self.meta_update_interval = meta_update_interval
        self.first_meta_iter = first_meta_iter
        self.probe_batch_size = probe_batch_size
        self.use_bootstrap = use_bootstrap
        self.batched_fork_pool = batched_fork_pool
        self.frontier_seed_prob = min(0.30, max(0.0, float(frontier_seed_prob)))

        if precompiled_assets is None:
            mjm, meta = precompile_g1_assets(device=self.device)
        else:
            mjm, meta = precompiled_assets
        self.mjm, self.asset_meta = mjm, meta

        self.catalog = build_g1_recipe_catalog(device=self.device)
        self.cat_h_t = torch.tensor([r[0] for r in self.catalog.raw_recipes], dtype=torch.float32, device=self.device)
        self.cat_d_t = torch.tensor([r[1] for r in self.catalog.raw_recipes], dtype=torch.float32, device=self.device)
        self.cat_p_t = torch.tensor(
            [CATALOG_M.index(r[2]) for r in self.catalog.raw_recipes], dtype=torch.long, device=self.device
        )
        self.cat_mu_t = torch.tensor([r[3] for r in self.catalog.raw_recipes], dtype=torch.float32, device=self.device)
        self.hard_recipe_ids = torch.nonzero(self.cat_h_t >= 0.099, as_tuple=False).squeeze(-1)

        self.pool = G1MocapStairsPool(mjm, meta, nworld=num_envs, substeps=substeps, device=self.device)
        if mode == "frontier_seed" and (not batched_fork_pool) and probe_batch_size > 1:
            raise ValueError(
                "mode='frontier_seed' with probe_batch_size > 1 requires batched_fork_pool=True (P1-45)."
            )
        uses_batched = (mode in ("meta", "frontier_seed")) and batched_fork_pool
        ref_nworld = (probe_batch_size * ref_K) if uses_batched else ref_K
        self.ref_pool = G1MocapStairsPool(mjm, meta, nworld=ref_nworld, substeps=substeps, device=self.device)

        self.obs_dim = 63
        self.critic_obs_dim = 70
        self.action_dim = self.pool.nu  # 12

        self.meta_gen = KLConstrainedBoltzmannMetaGenerator(
            catalog_feats=self.catalog.features,
            ctx_dim=4,
            kl_budget=kl_budget,
            trust_region_kl=trust_region_kl,
            uniform_mix_alpha=uniform_mix_alpha,
        ).to(self.device)
        self.regret_estimator = ColdStartForkedRegretEstimator(
            K=ref_K,
            gamma=gamma,
            use_bootstrap=use_bootstrap,
            bootstrap_ev_threshold=bootstrap_ev_threshold,
        )
        self.frontier_pool = FrontierStatePool(capacity=frontier_pool_capacity, device=self.device)
        self.frontier_harvester = BatchedFrontierStateHarvester(K=ref_K, gamma=gamma)
        self.total_seeded_resets = 0
        self.total_hard_resets = 0

        self.active_recipe_ids = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.ctx = torch.zeros(4, dtype=torch.float32, device=self.device)
        self.iter_count = 0
        self.last_mean_regret = 0.0
        self.total_refiner_s = 0.0
        self.total_steps = 0
        self.total_invalid_steps = 0
        self._iter_rew_sum = 0.0
        self._iter_rew_steps = 0
        self._iter_term_sum = 0.0
        self.meta_history: List[Dict[str, object]] = []

    def _sample_recipe_ids(self, n: int) -> torch.Tensor:
        if self.mode in ("uniform", "frontier_seed"):
            return torch.randint(0, self.catalog.num_recipes, (n,), device=self.device)
        return self.meta_gen.sample(n, self.ctx)

    def reset(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rids = self._sample_recipe_ids(self.num_envs)
        self.active_recipe_ids.copy_(rids)
        all_true = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.pool.reset_with_recipes(
            all_true,
            self.cat_h_t[rids],
            self.cat_d_t[rids],
            self.cat_p_t[rids],
            self.cat_mu_t[rids],
            add_noise=True,
        )
        obs, cobs, _ = self.pool.compute_obs()
        return obs, {"critic_obs": cobs, "recipe_ids": self.active_recipe_ids.clone()}

    def step(
        self,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        self.pool.step_actions(actions)
        self.pool.step_count += 1
        # Compute slip & reward BEFORE committing prev_act (so action_rate compares act vs old prev_act!)
        _, _, slip = self.pool.compute_obs()
        rew, term, trunc, valid = self.pool.compute_reward_and_done(actions, slip)
        # Commit step history ONCE before generating post-step / terminal observations (P0-N04 / P1-13)
        self.pool.commit_step_history(actions)
        nobs, ncobs, _ = self.pool.compute_obs()

        self.total_steps += self.num_envs
        self.total_invalid_steps += int((~valid).sum().item())
        self._iter_rew_sum += float(rew.mean().item())
        self._iter_rew_steps += 1
        self._iter_term_sum += float(term.float().mean().item())

        # Keep true terminal/next observation for Critic bootstrap BEFORE auto-resetting done worlds!
        rmask = term | trunc
        extras = {
            "final_obs": nobs.clone(),
            "final_critic_obs": ncobs.clone(),
            "final_obs_mask": rmask.clone(),
            "next_critic_obs": ncobs.clone(),
            "step_valid_mask": valid,
            "recipe_ids": self.active_recipe_ids.clone(),
        }

        if rmask.any():
            new_rids = self._sample_recipe_ids(self.num_envs)
            seed_indices = None
            seed_states = None
            if self.mode == "frontier_seed" and len(self.frontier_pool) > 0:
                hard_reset_mask = rmask & (self.cat_h_t[new_rids] >= 0.099)
                n_hard_resets = int(hard_reset_mask.sum().item())
                self.total_hard_resets += n_hard_resets
                if n_hard_resets > 0:
                    seed_mask = hard_reset_mask & (torch.rand(self.num_envs, device=self.device) < self.frontier_seed_prob)
                    cand_indices = torch.nonzero(seed_mask, as_tuple=False).squeeze(-1)
                    if cand_indices.numel() > 0:
                        # Strictly sample snapshots matching each world's drawn recipe_id so p(tau) stays stationary (P1-32)!
                        matched_rel, seed_states = self.frontier_pool.sample_for_recipe_ids(new_rids[cand_indices])
                        if matched_rel.numel() > 0:
                            seed_indices = cand_indices[matched_rel]
                            self.total_seeded_resets += int(seed_indices.numel())

            self.active_recipe_ids.copy_(torch.where(rmask, new_rids, self.active_recipe_ids))
            self.pool.reset_with_recipes(
                rmask,
                self.cat_h_t[new_rids],
                self.cat_d_t[new_rids],
                self.cat_p_t[new_rids],
                self.cat_mu_t[new_rids],
                add_noise=True,
            )
            if seed_indices is not None and seed_states is not None and seed_indices.numel() > 0:
                self.pool.apply_frontier_seeds(seed_indices, seed_states)
            reset_obs, reset_cobs, _ = self.pool.compute_obs()
            obs_out = torch.where(rmask.unsqueeze(-1), reset_obs, nobs)
            cobs_out = torch.where(rmask.unsqueeze(-1), reset_cobs, ncobs)
        else:
            obs_out, cobs_out = nobs, ncobs

        extras["critic_obs"] = cobs_out
        return obs_out, rew, term, trunc, extras

    def on_iteration_end(
        self,
        policy_fn: PolicyFn,
        value_fn: Optional[ValueFn] = None,
        critic_ev: Optional[float] = None,
    ) -> Dict[str, object]:
        """Single non-invasive hook called at the end of every upper-layer RL iteration."""
        self.iter_count += 1
        mean_rew = self._iter_rew_sum / max(1, self._iter_rew_steps)
        term_rate = self._iter_term_sum / max(1, self._iter_rew_steps)
        self._iter_rew_sum = 0.0
        self._iter_rew_steps = 0
        self._iter_term_sum = 0.0

        info: Dict[str, object] = {
            "iter": self.iter_count,
            "drop_rate_pct": round(100.0 * self.total_invalid_steps / max(1, self.total_steps), 4),
            "graph_captures": [self.pool.graph_capture_count, self.ref_pool.graph_capture_count],
        }
        if self.mode == "uniform":
            return info

        should_update = (
            self.iter_count == self.first_meta_iter
            or (
                self.iter_count > self.first_meta_iter
                and (self.iter_count - self.first_meta_iter) % self.meta_update_interval == 0
            )
        )
        if not should_update:
            return info

        if self.mode == "frontier_seed":
            t0 = time.perf_counter()
            perm = torch.randint(0, self.hard_recipe_ids.numel(), (self.probe_batch_size,), device=self.device)
            cand_ids = self.hard_recipe_ids[perm]
            f_stats = self.frontier_harvester.harvest_batch(
                ref_pool=self.ref_pool,
                policy_fn=policy_fn,
                recipe_ids=cand_ids,
                raw_catalog=self.catalog.raw_recipes,
                frontier_pool=self.frontier_pool,
                device=self.device,
            )
            self.total_refiner_s += time.perf_counter() - t0
            snap = {
                "iter": self.iter_count,
                "mode": "frontier_seed",
                "pool_size": f_stats["pool_size"],
                "harvested_now": f_stats["harvested_now"],
                "total_harvested": f_stats["total_harvested"],
                "mean_x": f_stats["mean_x"],
                "max_x": f_stats["max_x"],
                "mean_regret": f_stats["mean_regret"],
                "seeded_frac_pct": round(100.0 * self.total_seeded_resets / max(1, self.total_hard_resets), 1),
            }
            self.meta_history.append(snap)
            info["frontier_update"] = snap
            return info

        t0 = time.perf_counter()
        self.ctx = torch.tensor(
            [
                min(1.0, self.iter_count / 300.0),
                mean_rew / 10.0,
                1.0 - term_rate,
                min(1.0, self.last_mean_regret / 200.0),
            ],
            dtype=torch.float32,
            device=self.device,
        )

        # 100% domain-agnostic probe sampling: 50% on-policy p_phi + 50% exploratory uniform
        n_on = self.probe_batch_size // 2
        n_unif = self.probe_batch_size - n_on
        cand_ids = torch.cat(
            [
                self.meta_gen.sample(n_on, self.ctx),
                torch.randint(0, self.catalog.num_recipes, (n_unif,), device=self.device),
            ],
            dim=0,
        )

        regrets, nom_g = self.regret_estimator.estimate_batch(
            ref_pool=self.ref_pool,
            policy_fn=policy_fn,
            value_fn=value_fn,
            recipe_ids=cand_ids,
            raw_catalog=self.catalog.raw_recipes,
            device=self.device,
            critic_ev=critic_ev,
        )
        assert float(regrets.min().item()) >= -1e-6, "Provable regret lower-bound violated!"

        g_stats = self.meta_gen.update(cand_ids, regrets, self.ctx)
        self.last_mean_regret = g_stats["mean_regret"]
        self.total_refiner_s += time.perf_counter() - t0

        margs = self.catalog.marginal_probs(self.meta_gen.probs(self.ctx))
        snap = {
            "iter": self.iter_count,
            "mean_regret": round(g_stats["mean_regret"], 2),
            "max_regret": round(g_stats["max_regret"], 2),
            "mean_nom_G": round(float(nom_g.mean().item()), 2),
            "kl": round(g_stats["kl"], 3),
            "step_kl": round(g_stats["step_kl"], 4),
            "p_stair_h": margs["stair_h"],
            "p_payload": margs["payload_kg"],
        }
        self.meta_history.append(snap)
        info["meta_update"] = snap
        return info

    @torch.no_grad()
    def evaluate_suite(
        self,
        policy_fn: PolicyFn,
        recipes: Sequence[Tuple[float, float, float, float]],
        horizon: int = 200,
        cmd_vx: float = 0.60,
    ) -> Dict[str, float]:
        """Deterministic evaluation over a fixed recipe suite using ref_pool."""
        pool = self.ref_pool
        N = pool.nworld
        all_prog, all_succ, all_ret = [], [], []
        for start in range(0, len(recipes), N):
            chunk = recipes[start : start + N]
            m = len(chunk)
            h_v = torch.tensor([c[0] for c in chunk] + [0.0] * (N - m), dtype=torch.float32, device=self.device)
            d_v = torch.tensor([c[1] for c in chunk] + [0.32] * (N - m), dtype=torch.float32, device=self.device)
            p_v = torch.tensor(
                [CATALOG_M.index(c[2]) for c in chunk] + [0] * (N - m), dtype=torch.long, device=self.device
            )
            mu_v = torch.tensor([c[3] for c in chunk] + [0.9] * (N - m), dtype=torch.float32, device=self.device)

            pool.reset_with_recipes(
                torch.ones(N, dtype=torch.bool, device=self.device),
                h_v,
                d_v,
                p_v,
                mu_v,
                add_noise=False,
                cmd_vx_fixed=cmd_vx,
            )
            obs, cobs, _ = pool.compute_obs()
            alive = torch.ones(N, dtype=torch.bool, device=self.device)
            max_x = torch.zeros(N, device=self.device)
            ep_ret = torch.zeros(N, device=self.device)

            for _ in range(horizon):
                act = policy_fn(obs, cobs)
                obs, cobs, rew, term, valid = pool.step_and_eval(act)
                step_ok = alive & valid
                ep_ret = ep_ret + torch.where(step_ok, rew, torch.zeros_like(rew))
                alive = step_ok & (~term)
                max_x = torch.where(alive, torch.maximum(max_x, pool.qpos[:, 0]), max_x)

            prog = torch.clamp(max_x[:m] / COURSE_LEN, 0.0, 1.0)
            succ = alive[:m] & (max_x[:m] >= 2.0)
            all_prog.append(prog.cpu())
            all_succ.append(succ.cpu().float())
            all_ret.append(ep_ret[:m].cpu())

        p_cat = torch.cat(all_prog)
        s_cat = torch.cat(all_succ)
        r_cat = torch.cat(all_ret)
        return {
            "mean_return": round(float(r_cat.mean().item()), 1),
            "mean_progress": round(float(p_cat.mean().item()), 4),
            "success_rate": round(float(s_cat.mean().item()) * 100.0, 1),
        }

    def state_dict_meta(self) -> Dict[str, object]:
        return {
            "meta_gen": self.meta_gen.state_dict(),
            "meta_opt": self.meta_gen.opt.state_dict(),
            "frontier_pool": self.frontier_pool.state_dict(),
            "buf_x": self.meta_gen.buf_x,
            "buf_y": self.meta_gen.buf_y,
            "buf_age": self.meta_gen.buf_age,
            "fitted": self.meta_gen.fitted,
            "update_count": self.meta_gen.update_count,
            "ctx": self.ctx,
            "iter_count": self.iter_count,
            "last_mean_regret": self.last_mean_regret,
            "total_refiner_s": self.total_refiner_s,
            "total_steps": self.total_steps,
            "total_invalid_steps": self.total_invalid_steps,
            "meta_history": self.meta_history,
        }

    def load_state_dict_meta(self, state: Dict[str, object]) -> None:
        self.meta_gen.load_state_dict(state["meta_gen"])
        if "meta_opt" in state:
            self.meta_gen.opt.load_state_dict(state["meta_opt"])
        if "frontier_pool" in state:
            self.frontier_pool.load_state_dict(state["frontier_pool"])
        self.meta_gen.buf_x = state["buf_x"].to(self.device) if state["buf_x"] is not None else None
        self.meta_gen.buf_y = state["buf_y"].to(self.device) if state["buf_y"] is not None else None
        self.meta_gen.buf_age = state["buf_age"].to(self.device) if state["buf_age"] is not None else None
        self.meta_gen.fitted = bool(state["fitted"])
        self.meta_gen.update_count = int(state["update_count"])
        self.ctx = state["ctx"].to(self.device)
        self.iter_count = int(state["iter_count"])
        self.last_mean_regret = float(state["last_mean_regret"])
        self.total_refiner_s = float(state["total_refiner_s"])
        self.total_steps = int(state["total_steps"])
        self.total_invalid_steps = int(state["total_invalid_steps"])
        self.meta_history = list(state["meta_history"])
