"""Generic Multi-Terrain Heightfield Generator + GPU Bilinear Height Scanner.

Replaces single-purpose analytical stair scanning with a unified 2D heightfield terrain
pipeline supporting flat, rough Perlin/Gaussian noise, slopes/ramps, stairs, and stepping
stones — with both MuJoCo ``hfield`` collision geometry and O(1) vectorized GPU local-frame
height scanning (with optional Sim2Real height noise & dropout).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch


TerrainKind = Literal["flat", "rough", "slope", "stairs", "stepping_stones", "mixed"]


@dataclass
class HeightfieldTerrainCfg:
    """Declarative heightfield terrain configuration."""

    kind: TerrainKind = "flat"
    size_xy: Tuple[float, float] = (24.0, 24.0)      # Total world span (m) centered at origin
    resolution: float = 0.08                          # Grid cell size (m)
    rough_amplitude: float = 0.04                     # Rough heightfield max amplitude (m)
    slope_angle_rad: float = 0.14                     # Slope incline (rad)
    stair_step_height: float = 0.12
    stair_step_depth: float = 0.32
    stair_num_steps: int = 8
    flat_spawn_radius: float = 1.2                    # Clean flat pad around spawn origin (0, 0)
    seed: int = 42
    # Local height scanner grid around robot root
    scan_x: Tuple[float, ...] = (-0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9)
    scan_y: Tuple[float, ...] = (-0.25, 0.0, 0.25)
    scan_noise_std: float = 0.0
    scan_dropout_prob: float = 0.0


def _smooth_noise_2d(rng: np.random.RandomState, h: int, w: int, coarse: int = 16) -> np.ndarray:
    """Fast bilinear-interpolated smooth 2D noise in [-1, 1] without heavy external deps."""
    ch = max(2, h // coarse)
    cw = max(2, w // coarse)
    grid = rng.uniform(-1.0, 1.0, size=(ch, cw)).astype(np.float32)
    # Bilinear upsample via numpy
    ys = np.linspace(0, ch - 1, h, dtype=np.float32)
    xs = np.linspace(0, cw - 1, w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, ch - 1)
    x1 = np.minimum(x0 + 1, cw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = grid[y0[:, None], x0[None, :]] * (1.0 - wx) + grid[y0[:, None], x1[None, :]] * wx
    bot = grid[y1[:, None], x0[None, :]] * (1.0 - wx) + grid[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def build_multi_terrain_heightfield(
    cfg: HeightfieldTerrainCfg,
) -> Tuple[np.ndarray, float, float]:
    """Generate a 2D elevation map ``z_map [ny, nx]`` in meters (row=y, col=x).

    Returns:
        (z_map_meters [ny, nx], half_x, half_y)
    """
    sx, sy = cfg.size_xy
    nx = max(8, int(round(sx / cfg.resolution)) + 1)
    ny = max(8, int(round(sy / cfg.resolution)) + 1)
    half_x = 0.5 * sx
    half_y = 0.5 * sy

    xs = np.linspace(-half_x, half_x, nx, dtype=np.float32)
    ys = np.linspace(-half_y, half_y, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)  # [ny, nx]
    dist_origin = np.sqrt(xx * xx + yy * yy)

    rng = np.random.RandomState(cfg.seed)
    z = np.zeros((ny, nx), dtype=np.float32)

    if cfg.kind == "flat":
        pass
    elif cfg.kind == "rough":
        n_coarse = _smooth_noise_2d(rng, ny, nx, coarse=10)
        n_fine = _smooth_noise_2d(rng, ny, nx, coarse=3)
        z = cfg.rough_amplitude * (0.65 * n_coarse + 0.35 * n_fine)
        z = np.maximum(z - z.min(), 0.0)
    elif cfg.kind == "slope":
        # Pyramid ramp rising outward from flat spawn pad
        r = np.maximum(dist_origin - cfg.flat_spawn_radius, 0.0)
        z = np.tan(cfg.slope_angle_rad) * r
        z = np.minimum(z, 1.5)
    elif cfg.kind == "stairs":
        r = np.maximum(xx - cfg.flat_spawn_radius, 0.0)
        step_idx = np.floor(r / max(cfg.stair_step_depth, 0.05))
        step_idx = np.clip(step_idx, 0.0, float(cfg.stair_num_steps))
        z = step_idx * cfg.stair_step_height
    elif cfg.kind == "stepping_stones":
        # Checkerboard elevated platforms separated by shallow troughs
        cell_x = np.floor((xx + half_x) / 0.45).astype(np.int32)
        cell_y = np.floor((yy + half_y) / 0.45).astype(np.int32)
        stone_mask = ((cell_x + cell_y) % 2) == 0
        z = np.where(stone_mask, 0.14, 0.0).astype(np.float32)
    elif cfg.kind == "mixed":
        # 4 quadrants around the central flat spawn pad: rough, slope, stairs, wave
        n_rough = cfg.rough_amplitude * (
            0.7 * _smooth_noise_2d(rng, ny, nx, coarse=8) + 0.3 * _smooth_noise_2d(rng, ny, nx, coarse=3)
        )
        n_rough = np.maximum(n_rough - n_rough.min(), 0.0)
        z_slope = np.minimum(np.tan(cfg.slope_angle_rad) * np.maximum(np.abs(yy) - cfg.flat_spawn_radius, 0.0), 1.2)
        step_idx = np.clip(
            np.floor(np.maximum(xx - cfg.flat_spawn_radius, 0.0) / max(cfg.stair_step_depth, 0.05)),
            0.0,
            float(cfg.stair_num_steps),
        )
        z_stairs = step_idx * cfg.stair_step_height
        z_wave = 0.06 * (1.0 + np.sin(1.4 * xx) * np.cos(1.4 * yy))

        z = np.where((xx >= 0) & (yy >= 0), z_stairs, z)
        z = np.where((xx < 0) & (yy >= 0), n_rough, z)
        z = np.where((xx < 0) & (yy < 0), z_slope, z)
        z = np.where((xx >= 0) & (yy < 0), z_wave, z)

    # Smooth flat spawn pad at origin so robots always spawn cleanly on flat ground
    if cfg.flat_spawn_radius > 0.0 and cfg.kind != "flat":
        blend = np.clip((dist_origin - cfg.flat_spawn_radius * 0.75) / (cfg.flat_spawn_radius * 0.35 + 1e-5), 0.0, 1.0)
        z = z * blend

    return z.astype(np.float32), half_x, half_y


def inject_heightfield_into_spec(
    spec: mujoco.MjSpec,
    cfg: HeightfieldTerrainCfg,
    z_map: np.ndarray,
    half_x: float,
    half_y: float,
    friction: Tuple[float, float, float] = (0.9, 0.005, 0.0001),
) -> Tuple[float, float]:
    """Add either a fast ground plane (for flat) or a MuJoCo ``hfield`` asset+geom to ``spec``.

    Returns:
        (z_min, z_max) elevation bounds of the injected terrain.
    """
    # Remove any pre-existing worldbody ground/floor planes to prevent double-stacked floor contacts (P1-24)
    for g_existing in list(spec.worldbody.geoms):
        if g_existing.type == mujoco.mjtGeom.mjGEOM_PLANE and (g_existing.contype != 0 or g_existing.conaffinity != 0):
            spec.delete(g_existing)

    if cfg.kind == "flat":
        g = spec.worldbody.add_geom()
        g.name = "humalab_ground"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [half_x, half_y, 0.1]
        g.friction = list(friction)
        g.rgba = [0.82, 0.84, 0.87, 1.0]
        g.contype = 1
        g.conaffinity = 1
        return 0.0, 0.0

    ny, nx = z_map.shape
    z_min = float(z_map.min())
    z_max = float(z_map.max())
    z_span = max(z_max - z_min, 1e-4)
    norm_data = ((z_map - z_min) / z_span).astype(np.float32)

    hf = spec.add_hfield()
    hf.name = "humalab_terrain_hf"
    hf.nrow = ny
    hf.ncol = nx
    hf.size = [half_x, half_y, z_span, 0.1]
    hf.userdata = norm_data.ravel().tolist()

    g = spec.worldbody.add_geom()
    g.name = "humalab_ground_hf"
    g.type = mujoco.mjtGeom.mjGEOM_HFIELD
    g.hfieldname = "humalab_terrain_hf"
    g.pos = [0.0, 0.0, z_min]
    g.friction = list(friction)
    g.rgba = [0.76, 0.78, 0.82, 1.0]
    g.contype = 1
    g.conaffinity = 1
    return z_min, z_max


class GPUTerrainHeightScanner:
    """O(1) vectorized GPU bilinear heightfield scanner in the robot's heading frame."""

    def __init__(
        self,
        z_map: np.ndarray,
        half_x: float,
        half_y: float,
        scan_x: Sequence[float],
        scan_y: Sequence[float],
        device: torch.device,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
    ) -> None:
        self.device = device
        self.z_map = torch.tensor(z_map, dtype=torch.float32, device=device)  # [ny, nx]
        self.ny, self.nx = int(z_map.shape[0]), int(z_map.shape[1])
        self.half_x = float(half_x)
        self.half_y = float(half_y)
        self.noise_std = float(noise_std)
        self.dropout_prob = float(dropout_prob)

        # Build local [P, 2] grid offsets
        gx, gy = torch.meshgrid(
            torch.tensor(scan_x, dtype=torch.float32, device=device),
            torch.tensor(scan_y, dtype=torch.float32, device=device),
            indexing="ij",
        )
        self.local_pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [P, 2]
        self.num_points = int(self.local_pts.shape[0])

    def _world_to_grid(
        self, world_x: torch.Tensor, world_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sanitize NaNs and map world (x, y) to clamped grid indices, fractional coords, and in-bounds mask."""
        in_bounds = (
            torch.isfinite(world_x)
            & torch.isfinite(world_y)
            & (world_x >= -self.half_x)
            & (world_x <= self.half_x)
            & (world_y >= -self.half_y)
            & (world_y <= self.half_y)
        )
        safe_x = torch.nan_to_num(world_x, nan=0.0, posinf=self.half_x, neginf=-self.half_x)
        safe_y = torch.nan_to_num(world_y, nan=0.0, posinf=self.half_y, neginf=-self.half_y)

        u = ((safe_x + self.half_x) / (2.0 * self.half_x)) * (self.nx - 1)
        v = ((safe_y + self.half_y) / (2.0 * self.half_y)) * (self.ny - 1)
        u = torch.clamp(u, 0.0, float(self.nx - 1) - 1e-5)
        v = torch.clamp(v, 0.0, float(self.ny - 1) - 1e-5)

        x0 = torch.floor(u).long()
        y0 = torch.floor(v).long()
        x1 = torch.clamp(x0 + 1, max=self.nx - 1)
        y1 = torch.clamp(y0 + 1, max=self.ny - 1)
        wx = u - x0.float()
        wy = v - y0.float()
        return x0, y0, x1, y1, wx, wy, in_bounds

    def sample_world_xy_exact(self, world_x: torch.Tensor, world_y: torch.Tensor) -> torch.Tensor:
        """Collision-exact piecewise-linear triangle elevation matching MuJoCo HField triangulation.

        Each grid cell [x0..x1] x [y0..y1] is split along the (0,0)-(1,1) diagonal (verified against mj_ray):
          - wx >= wy: tri (0,0)-(1,0)-(1,1) -> z00*(1 - wx) + z01*(wx - wy) + z11*wy
          - wy >  wx: tri (0,0)-(0,1)-(1,1) -> z00*(1 - wy) + z10*(wy - wx) + z11*wx
        Use this for physical spawn heights, fall termination, and base height rewards.
        """
        x0, y0, x1, y1, wx, wy, _ = self._world_to_grid(world_x, world_y)
        z00 = self.z_map[y0, x0]
        z01 = self.z_map[y0, x1]
        z10 = self.z_map[y1, x0]
        z11 = self.z_map[y1, x1]
        z_lower = z00 * (1.0 - wx) + z01 * (wx - wy) + z11 * wy
        z_upper = z00 * (1.0 - wy) + z10 * (wy - wx) + z11 * wx
        return torch.where(wx >= wy, z_lower, z_upper)

    def sample_footprint_max(
        self,
        center_x: torch.Tensor,
        center_y: torch.Tensor,
        half_x: float,
        half_y: float,
    ) -> torch.Tensor:
        """Return maximum exact terrain elevation across a box footprint (center + 4 corners)."""
        offsets = ((0.0, 0.0), (-half_x, -half_y), (-half_x, half_y), (half_x, -half_y), (half_x, half_y))
        z_max = self.sample_world_xy_exact(center_x, center_y)
        for dx, dy in offsets[1:]:
            z_c = self.sample_world_xy_exact(center_x + dx, center_y + dy)
            z_max = torch.maximum(z_max, z_c)
        return z_max

    def sample_world_xy(
        self,
        world_x: torch.Tensor,
        world_y: torch.Tensor,
        exact_triangles: bool = True,
    ) -> torch.Tensor:
        """Sample terrain elevation z(x, y) safely (NaN-proof). Defaults to collision-exact triangulation."""
        if exact_triangles:
            return self.sample_world_xy_exact(world_x, world_y)
        x0, y0, x1, y1, wx, wy, _ = self._world_to_grid(world_x, world_y)
        z00 = self.z_map[y0, x0]
        z01 = self.z_map[y0, x1]
        z10 = self.z_map[y1, x0]
        z11 = self.z_map[y1, x1]
        return (z00 * (1.0 - wx) + z01 * wx) * (1.0 - wy) + (z10 * (1.0 - wx) + z11 * wx) * wy

    def is_in_bounds(self, world_x: torch.Tensor, world_y: torch.Tensor) -> torch.Tensor:
        """Return boolean mask of finite coordinates inside [-half_x, half_x] x [-half_y, half_y]."""
        return (
            torch.isfinite(world_x)
            & torch.isfinite(world_y)
            & (world_x >= -self.half_x)
            & (world_x <= self.half_x)
            & (world_y >= -self.half_y)
            & (world_y <= self.half_y)
        )

    def scan(
        self,
        root_pos: torch.Tensor,
        root_quat_wxyz: torch.Tensor,
        add_noise: bool = True,
    ) -> torch.Tensor:
        """Return relative terrain elevation ``root_z - terrain_z`` at local grid points ``[N, P]``."""
        qw, qx, qy, qz = (
            root_quat_wxyz[:, 0],
            root_quat_wxyz[:, 1],
            root_quat_wxyz[:, 2],
            root_quat_wxyz[:, 3],
        )
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy = torch.cos(yaw).unsqueeze(1)  # [N, 1]
        sy = torch.sin(yaw).unsqueeze(1)

        lx = self.local_pts[:, 0].unsqueeze(0)  # [1, P]
        ly = self.local_pts[:, 1].unsqueeze(0)

        wx = root_pos[:, 0:1] + cy * lx - sy * ly
        wy = root_pos[:, 1:2] + sy * lx + cy * ly
        z_ground = self.sample_world_xy(wx, wy)
        rel_h = root_pos[:, 2:3] - z_ground

        if add_noise and self.noise_std > 0.0:
            rel_h = rel_h + torch.randn_like(rel_h) * self.noise_std
        if add_noise and self.dropout_prob > 0.0:
            drop = torch.rand_like(rel_h) < self.dropout_prob
            rel_h = torch.where(drop, torch.zeros_like(rel_h), rel_h)
        return rel_h
