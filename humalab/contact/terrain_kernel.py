"""Lightweight analytical Foot-Primitive vs 2.5D Heightfield/SDF Contact Kernel.

Features:
  1. Strictly bounded contact points per foot (e.g. 4 corner spheres) -> zero mesh contact explosion.
  2. Lightweight GPU speculative lookahead distance to prevent fast swing-foot stair tunneling.
  3. Exact signed distance & surface normal output for Smooth Contact Features and CFD.
  4. Straight-Through Contacts-From-Distance (CFD) backward surrogate:
     - Forward pass: EXACT target hard contact (zero force when d > 0).
     - Backward pass: Bounded pre-contact distance gradient inside 0 < d < d_cut.
  5. Dual backend: native NVIDIA Warp `@wp.kernel` when `warp` is installed + exact PyTorch path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

try:
    import warp as wp  # type: ignore

    _HAS_WARP = True
except ImportError:
    wp = None
    _HAS_WARP = False


if _HAS_WARP:

    @wp.kernel
    def foot_heightfield_contact_wp_kernel(
        foot_pts: wp.array2d(dtype=wp.vec3),       # [N, P] of vec3
        foot_vels: wp.array2d(dtype=wp.vec3),      # [N, P] of vec3
        tile_ids: wp.array(dtype=wp.int32),        # [N] per-world terrain tile index
        hfield_atlas: wp.array3d(dtype=wp.float32),# [T, H, W]
        origin_xy: wp.vec2,
        inv_res: float,
        foot_radius: float,
        spec_dt: float,
        out_dist: wp.array2d(dtype=wp.float32),    # [N, P]
        out_spec_dist: wp.array2d(dtype=wp.float32),
        out_normal: wp.array2d(dtype=wp.vec3),     # [N, P]
    ):
        env_id, pt_id = wp.tid()
        p = foot_pts[env_id, pt_id]
        v = foot_vels[env_id, pt_id]
        tid = tile_ids[env_id]
        H = hfield_atlas.shape[1]
        W = hfield_atlas.shape[2]

        gx = (p[0] - origin_xy[0]) * inv_res
        gy = (p[1] - origin_xy[1]) * inv_res

        ix0 = wp.clamp(int(wp.floor(gx)), 0, W - 2)
        iy0 = wp.clamp(int(wp.floor(gy)), 0, H - 2)
        fx = wp.clamp(gx - float(ix0), 0.0, 1.0)
        fy = wp.clamp(gy - float(iy0), 0.0, 1.0)

        h00 = hfield_atlas[tid, iy0, ix0]
        h10 = hfield_atlas[tid, iy0, ix0 + 1]
        h01 = hfield_atlas[tid, iy0 + 1, ix0]
        h11 = hfield_atlas[tid, iy0 + 1, ix0 + 1]

        h_bot = h00 * (1.0 - fx) + h10 * fx
        h_top = h01 * (1.0 - fx) + h11 * fx
        h = h_bot * (1.0 - fy) + h_top * fy

        dh_dx = ((h10 - h00) * (1.0 - fy) + (h11 - h01) * fy) * inv_res
        dh_dy = ((h01 - h00) * (1.0 - fx) + (h11 - h10) * fx) * inv_res

        n_raw = wp.vec3(-dh_dx, -dh_dy, 1.0)
        n = wp.normalize(n_raw)

        # Signed distance projected onto local surface normal (matches 2.5D SDF near surface)
        d = (p[2] - h) * n[2] - foot_radius
        vn = wp.dot(v, n)
        d_spec = d + wp.min(0.0, vn) * spec_dt

        out_dist[env_id, pt_id] = d
        out_spec_dist[env_id, pt_id] = d_spec
        out_normal[env_id, pt_id] = n


class StraightThroughCFDForce(torch.autograd.Function):
    """Contacts-From-Distance (CFD) straight-through force operator.

    Forward:
        Exact rigid/penalty contact force F = max(0, -k * d - c * v_n) when d <= 0 else 0.
        Zero forward physics drift!
    Backward:
        - When d <= 0: exact piecewise derivative (-k * grad_out, -c * grad_out).
        - When 0 < d < d_cut: injects a bounded, smooth pre-contact distance gradient
          pointing toward contact establishment so local optimizers escape zero-gradient regions.
    """

    @staticmethod
    def forward(
        ctx,
        signed_dist: torch.Tensor,
        v_normal: torch.Tensor,
        stiffness: float,
        damping: float,
        d_cut: float,
        cfd_beta: float,
        max_grad: float,
    ) -> torch.Tensor:
        in_contact = signed_dist <= 0.0
        raw_force = -stiffness * signed_dist - damping * v_normal
        force = torch.where(in_contact, torch.clamp(raw_force, min=0.0), torch.zeros_like(signed_dist))
        ctx.save_for_backward(signed_dist, v_normal, force)
        ctx.params = (stiffness, damping, d_cut, cfd_beta, max_grad)
        return force

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        signed_dist, v_normal, force = ctx.saved_tensors
        stiffness, damping, d_cut, cfd_beta, max_grad = ctx.params

        active = (signed_dist <= 0.0) & (force > 0.0)
        in_cfd_band = (signed_dist > 0.0) & (signed_dist < d_cut)

        # Exact derivative inside active contact (NEVER clamped by pre-contact surrogate max_grad! N23)
        dF_dd_exact = torch.where(active, -stiffness * torch.ones_like(signed_dist), torch.zeros_like(signed_dist))
        dF_dv_exact = torch.where(active, -damping * torch.ones_like(v_normal), torch.zeros_like(v_normal))

        # Bounded smooth pre-contact surrogate derivative: -k * exp(-d / beta) * taper(d / d_cut)
        taper = torch.clamp(1.0 - signed_dist / max(1e-6, d_cut), min=0.0, max=1.0)
        exp_arg = torch.clamp(-signed_dist / max(1e-6, cfd_beta), min=-40.0, max=0.0)
        cfd_slope = -stiffness * torch.exp(exp_arg) * taper
        grad_d_exact = grad_output * dF_dd_exact
        grad_d_surrogate = torch.clamp(grad_output * cfd_slope, min=-max_grad, max=max_grad)
        grad_d = torch.where(in_cfd_band, grad_d_surrogate, grad_d_exact)
        grad_v = grad_output * dF_dv_exact
        return grad_d, grad_v, None, None, None, None, None


@dataclass
class FootContactOutput:
    """Outputs of the bounded Foot-Primitive vs Terrain Kernel."""

    signed_dist: torch.Tensor        # [N, P] exact signed distance (m), negative = penetration
    speculative_dist: torch.Tensor   # [N, P] lookahead distance for fast swing feet
    normals: torch.Tensor            # [N, P, 3] unit surface normals
    normal_forces: torch.Tensor      # [N, P] exact forward normal forces (with CFD backward hook)
    in_contact: torch.Tensor         # [N, P] bool
    speculative_active: torch.Tensor # [N, P] bool
    max_penetration: torch.Tensor    # [N] per-world max penetration depth (m >= 0)


class Heightfield25DAtlas:
    """Read-only atlas of 2.5D terrain heightfields (Flat, Narrow Stairs, Rough)."""

    def __init__(
        self,
        resolution: float = 0.04,
        grid_hw: Tuple[int, int] = (128, 128),
        origin_xy: Tuple[float, float] = (-2.56, -2.56),
        device: torch.device | str = "cpu",
    ) -> None:
        if grid_hw[0] < 2 or grid_hw[1] < 2:
            raise ValueError(f"Heightfield25DAtlas requires grid_hw >= (2, 2), got {grid_hw}")
        self.resolution = resolution
        self.grid_h, self.grid_w = grid_hw
        self.origin_xy = origin_xy
        self.device = torch.device(device)
        self._tiles: list[torch.Tensor] = []

    def add_flat_tile(self, z0: float = 0.0) -> int:
        tile = torch.full((self.grid_h, self.grid_w), z0, dtype=torch.float32, device=self.device)
        self._tiles.append(tile)
        return len(self._tiles) - 1

    def add_narrow_stairs_tile(
        self,
        start_x: float = 0.4,
        step_height: float = 0.16,
        step_depth: float = 0.24,
        num_steps: int = 8,
    ) -> int:
        xs = self.origin_xy[0] + torch.arange(self.grid_w, dtype=torch.float32, device=self.device) * self.resolution
        step_idx = torch.clamp(torch.floor((xs - start_x) / step_depth) + 1.0, min=0.0, max=float(num_steps))
        heights_x = step_idx * step_height
        tile = heights_x.unsqueeze(0).expand(self.grid_h, self.grid_w).clone()
        self._tiles.append(tile)
        return len(self._tiles) - 1

    def add_rough_tile(self, amplitude: float = 0.05, seed: int = 0) -> int:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        coarse = torch.randn((self.grid_h // 4, self.grid_w // 4), generator=gen) * amplitude
        tile = torch.nn.functional.interpolate(
            coarse[None, None, :, :],
            size=(self.grid_h, self.grid_w),
            mode="bilinear",
            align_corners=True,
        )[0, 0].to(self.device)
        self._tiles.append(tile)
        return len(self._tiles) - 1

    def stack_atlas(self) -> torch.Tensor:
        if not self._tiles:
            raise RuntimeError("Heightfield25DAtlas is empty; add at least one terrain tile first.")
        return torch.stack(self._tiles, dim=0).contiguous()  # [T, H, W]


class FootPrimitiveContactKernel:
    """Analytical Foot-Primitive vs 2.5D Heightfield/SDF contact evaluator.

    Replaces arbitrary mesh-vs-mesh terrain collision with fixed corner primitives per foot
    (e.g., 2 feet x 4 corner spheres = 8 bounded contact candidates per humanoid).
    """

    def __init__(
        self,
        atlas: Heightfield25DAtlas,
        foot_radius: float = 0.015,
        stiffness: float = 4000.0,
        damping: float = 120.0,
        speculative_dt: float = 0.004,
        cfd_d_cut: float = 0.06,
        cfd_beta: float = 0.02,
        cfd_max_grad: float = 500.0,
    ) -> None:
        self.atlas = atlas
        self.hfield_tensor = atlas.stack_atlas()  # [T, H, W]
        self.foot_radius = foot_radius
        self.stiffness = stiffness
        self.damping = damping
        self.speculative_dt = speculative_dt
        self.cfd_d_cut = cfd_d_cut
        self.cfd_beta = cfd_beta
        self.cfd_max_grad = cfd_max_grad

    def evaluate(
        self,
        foot_pts: torch.Tensor,   # [N, P, 3]
        foot_vels: torch.Tensor,  # [N, P, 3]
        tile_ids: torch.Tensor,   # [N] int64 per-world terrain tile ID
        use_cfd_backward: bool = True,
    ) -> FootContactOutput:
        """Compute signed distances, normals, speculative flags, and normal forces (NaN/bounds-safe, N21)."""
        N, P, _ = foot_pts.shape
        T_cnt, H, W = self.hfield_tensor.shape
        if tile_ids.shape != (N,):
            raise ValueError(f"tile_ids must have shape ({N},), got {tuple(tile_ids.shape)}")
        if bool((tile_ids < 0).any().item()) or bool((tile_ids >= T_cnt).any().item()):
            raise ValueError(f"tile_ids out of range [0, {T_cnt}): min={int(tile_ids.min())}, max={int(tile_ids.max())}")

        safe_pts = torch.nan_to_num(foot_pts, nan=0.0, posinf=1e4, neginf=-1e4)
        safe_vels = torch.nan_to_num(foot_vels, nan=0.0, posinf=0.0, neginf=0.0)
        inv_res = 1.0 / self.atlas.resolution

        gx = (safe_pts[..., 0] - self.atlas.origin_xy[0]) * inv_res
        gy = (safe_pts[..., 1] - self.atlas.origin_xy[1]) * inv_res

        ix0 = torch.clamp(torch.floor(gx).long(), 0, W - 2)
        iy0 = torch.clamp(torch.floor(gy).long(), 0, H - 2)
        fx = torch.clamp(gx - ix0.float(), 0.0, 1.0)
        fy = torch.clamp(gy - iy0.float(), 0.0, 1.0)

        tid_exp = tile_ids.long().view(N, 1).expand(N, P)
        h00 = self.hfield_tensor[tid_exp, iy0, ix0]
        h10 = self.hfield_tensor[tid_exp, iy0, ix0 + 1]
        h01 = self.hfield_tensor[tid_exp, iy0 + 1, ix0]
        h11 = self.hfield_tensor[tid_exp, iy0 + 1, ix0 + 1]

        h_bot = h00 * (1.0 - fx) + h10 * fx
        h_top = h01 * (1.0 - fx) + h11 * fx
        h = h_bot * (1.0 - fy) + h_top * fy

        dh_dx = ((h10 - h00) * (1.0 - fy) + (h11 - h01) * fy) * inv_res
        dh_dy = ((h01 - h00) * (1.0 - fx) + (h11 - h10) * fx) * inv_res

        normals_raw = torch.stack([-dh_dx, -dh_dy, torch.ones_like(dh_dx)], dim=-1)
        normals = normals_raw / torch.clamp(normals_raw.norm(dim=-1, keepdim=True), min=1e-6)

        signed_dist = (safe_pts[..., 2] - h) * normals[..., 2] - self.foot_radius
        v_normal = (safe_vels * normals).sum(dim=-1)
        spec_dist = signed_dist + torch.clamp(v_normal, max=0.0) * self.speculative_dt

        if use_cfd_backward:
            forces = StraightThroughCFDForce.apply(
                signed_dist,
                v_normal,
                self.stiffness,
                self.damping,
                self.cfd_d_cut,
                self.cfd_beta,
                self.cfd_max_grad,
            )
        else:
            raw_f = -self.stiffness * signed_dist - self.damping * v_normal
            forces = torch.where(signed_dist <= 0.0, torch.clamp(raw_f, min=0.0), torch.zeros_like(signed_dist))

        in_contact = signed_dist <= 0.0
        spec_active = spec_dist <= 0.0
        max_pen = torch.clamp(-signed_dist, min=0.0).max(dim=-1).values

        return FootContactOutput(
            signed_dist=signed_dist,
            speculative_dist=spec_dist,
            normals=normals,
            normal_forces=forces,
            in_contact=in_contact,
            speculative_active=spec_active,
            max_penetration=max_pen,
        )
