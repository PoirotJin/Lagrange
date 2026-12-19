"""Three-way ablation benchmark for contact-rich humanoid local refinement:
  1. Pure PPO Nominal Policy
  2. PPO + Forked Zero-Order Randomized Smoothing
  3. PPO + Short-Horizon Straight-Through CFD

Two benchmark tasks matching locked MVP scope:
  - Task A: Narrow-Stair Foothold (swing foot landing cleanly onto a 0.24m stair tread)
  - Task B: Dual-Arm Box Carrying (clamping & lifting a 3 kg box without slip or drop)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from ..contact.terrain_kernel import (
    FootPrimitiveContactKernel,
    Heightfield25DAtlas,
    StraightThroughCFDForce,
)
from .cfd_refiner import ShortHorizonCFDRefiner
from .zero_order import ForkedZeroOrderRefiner, RefinerMetrics


class NarrowStairFootholdTask:
    """Short-horizon swing-foot landing benchmark on a narrow stair tread using FootPrimitiveContactKernel.

    Starts with a foot hovering 4.5 cm above a narrow stair tread (inside CFD band `d_cut=0.06m`,
    so pure hard-contact gradient is initially ZERO, exposing the classic pre-contact vanishing gradient).
    """

    def __init__(self, horizon: int = 16, dt: float = 0.015, device: str = "cpu") -> None:
        self.horizon = horizon
        self.dt = dt
        self.device = torch.device(device)

        self.atlas = Heightfield25DAtlas(resolution=0.02, grid_hw=(128, 128), origin_xy=(-1.0, -1.0), device=device)
        self.stair_tile_id = self.atlas.add_narrow_stairs_tile(
            start_x=0.20, step_height=0.16, step_depth=0.24, num_steps=4
        )
        self.kernel = FootPrimitiveContactKernel(
            atlas=self.atlas,
            foot_radius=0.015,
            stiffness=3500.0,
            damping=110.0,
            cfd_d_cut=0.08,
            cfd_beta=0.03,
            cfd_max_grad=400.0,
        )
        # 4 corner spheres around foot center (0.14m long x 0.08m wide foot)
        self.corner_offsets = torch.tensor(
            [
                [-0.07, -0.04, 0.0],
                [-0.07, 0.04, 0.0],
                [0.07, -0.04, 0.0],
                [0.07, 0.04, 0.0],
            ],
            dtype=torch.float32,
            device=self.device,
        )
        # Target: center of first stair tread (x in [0.20, 0.44] -> center 0.32, z_surface = 0.16)
        self.target_xy = torch.tensor([0.32, 0.0], dtype=torch.float32, device=self.device)
        self.target_normal_force = 350.0  # Desired stance support force (~half humanoid weight)

    def nominal_ppo_actions(self) -> torch.Tensor:
        """Slightly mistimed/shallow PPO nominal velocity command [H, 3] (vx, vy, vz)."""
        acts = torch.zeros((self.horizon, 3), dtype=torch.float32, device=self.device)
        acts[:, 0] = 0.05   # Slight forward drift
        acts[:, 2] = -0.10  # Too slow downward -> foot barely touches tread in H steps
        return acts

    def rollout_batch(
        self,
        actions: torch.Tensor,  # [B, H, 3]
        use_cfd_backward: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, _ = actions.shape
        # Initial foot center: hovering 4.5 cm above stair tread top (z = 0.16 + 0.015 + 0.045 = 0.220)
        pos = torch.tensor([0.27, 0.02, 0.220], dtype=torch.float32, device=self.device).expand(B, 3).clone()
        vel = torch.zeros((B, 3), dtype=torch.float32, device=self.device)
        tile_ids = torch.full((B,), self.stair_tile_id, dtype=torch.long, device=self.device)

        total_cost = torch.zeros((B,), dtype=torch.float32, device=self.device)
        valid = torch.ones((B,), dtype=torch.bool, device=self.device)

        for t in range(H):
            # Foot velocity tracking control
            vel = 0.7 * vel + 0.3 * actions[:, t, :]
            pos = pos + self.dt * vel

            foot_pts = pos.unsqueeze(1) + self.corner_offsets.unsqueeze(0)  # [B, 4, 3]
            foot_vels = vel.unsqueeze(1).expand(B, 4, 3)

            out = self.kernel.evaluate(foot_pts, foot_vels, tile_ids, use_cfd_backward=use_cfd_backward)
            total_fz = out.normal_forces.sum(dim=-1)  # [B]

            # Penalize x/y tread centering error, impact overshoot, lateral slip, and reward stable stance force
            xy_err = ((pos[:, :2] - self.target_xy) ** 2).sum(dim=-1)
            slip_pen = (out.normal_forces.sum(dim=-1).clamp(max=1.0)) * (vel[:, :2] ** 2).sum(dim=-1)
            force_err = ((total_fz - self.target_normal_force) / self.target_normal_force) ** 2
            impact_pen = torch.clamp(total_fz - 550.0, min=0.0) ** 2 * 1e-4

            weight = 1.0 if t < H - 4 else 4.0  # Emphasize firm foothold in final window
            total_cost = total_cost + weight * (8.0 * xy_err + 1.5 * force_err + 2.0 * slip_pen + impact_pen)
            valid = valid & (out.max_penetration < 0.05) & (~torch.isnan(total_cost))

        return total_cost, valid

    def diff_rollout(self, actions: torch.Tensor) -> torch.Tensor:
        costs, _ = self.rollout_batch(actions.unsqueeze(0), use_cfd_backward=True)
        return costs[0]


class DualArmBoxCarryTask:
    """Short-horizon dual-arm box clamping & lifting benchmark with non-smooth palm-box contact.

    Two palms start 3.5 cm outside a 3 kg box (half-width 0.14m). Pure PPO nominal action squeezes
    too late so the box slips downward under gravity; local refiners must establish symmetric normal
    force quickly enough to hold the box against gravity (`mu * (F_L + F_R) >= m * g`).
    """

    def __init__(self, horizon: int = 16, dt: float = 0.015, device: str = "cpu") -> None:
        self.horizon = horizon
        self.dt = dt
        self.device = torch.device(device)
        self.box_half_y = 0.14
        self.box_mass = 3.0
        self.gravity = 9.81
        self.mu = 0.75

    def nominal_ppo_actions(self) -> torch.Tensor:
        """[H, 2] = (symmetric squeeze speed, upward lift speed); nominal squeezes too weakly."""
        acts = torch.zeros((self.horizon, 2), dtype=torch.float32, device=self.device)
        acts[:, 0] = 0.08  # Too slow inward squeeze -> box drops before contact
        acts[:, 1] = 0.12  # Nominal lift speed
        return acts

    def rollout_batch(
        self,
        actions: torch.Tensor,  # [B, H, 2] -> (inward squeeze vel, lift vel)
        use_cfd_backward: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, _ = actions.shape
        # Palm lateral distance from box center (starts at 0.14 + 0.035 = 0.175m)
        palm_y = torch.full((B,), self.box_half_y + 0.035, dtype=torch.float32, device=self.device)
        palm_z = torch.full((B,), 0.85, dtype=torch.float32, device=self.device)
        box_z = torch.full((B,), 0.85, dtype=torch.float32, device=self.device)
        box_vz = torch.zeros((B,), dtype=torch.float32, device=self.device)

        total_cost = torch.zeros((B,), dtype=torch.float32, device=self.device)
        valid = torch.ones((B,), dtype=torch.bool, device=self.device)

        for t in range(H):
            v_squeeze = actions[:, t, 0]
            v_lift = actions[:, t, 1]

            palm_y = palm_y - self.dt * v_squeeze
            palm_z = palm_z + self.dt * v_lift

            # Signed distance from palm surface to box side face
            dist = palm_y - self.box_half_y
            v_n = -v_squeeze

            if use_cfd_backward:
                f_normal = StraightThroughCFDForce.apply(dist, v_n, 2500.0, 60.0, 0.06, 0.025, 300.0)
            else:
                raw_f = -2500.0 * dist - 60.0 * v_n
                f_normal = torch.where(dist <= 0.0, torch.clamp(raw_f, min=0.0), torch.zeros_like(dist))

            # Maximum static friction holding force from BOTH palms
            f_fric_max = 2.0 * self.mu * f_normal
            # Vertical box dynamics driven by palm friction coupling vs gravity
            f_couple = torch.clamp(250.0 * (palm_z - box_z) + 30.0 * (v_lift - box_vz), min=-f_fric_max, max=f_fric_max)
            az = (f_couple / self.box_mass) - self.gravity
            box_vz = box_vz + self.dt * az
            box_z = box_z + self.dt * box_vz

            # Cost: keep box lifted toward target z=0.92, minimize palm-box slip & excessive crush force
            lift_err = (box_z - 0.92) ** 2
            slip_err = (palm_z - box_z) ** 2
            crush_pen = torch.clamp(f_normal - 45.0, min=0.0) ** 2 * 1e-3
            # Desired clamping force margin (~25N per palm -> 2 * 0.75 * 25 = 37.5N > 29.4N weight)
            grip_pen = torch.clamp(22.0 - f_normal, min=0.0) ** 2 * 5e-3

            total_cost = total_cost + (15.0 * lift_err + 10.0 * slip_err + crush_pen + grip_pen)
            valid = valid & (dist > -0.04) & (~torch.isnan(total_cost))

        return total_cost, valid

    def diff_rollout(self, actions: torch.Tensor) -> torch.Tensor:
        costs, _ = self.rollout_batch(actions.unsqueeze(0), use_cfd_backward=True)
        return costs[0]


@dataclass
class AblationSummary:
    task_name: str
    nominal_cost: float
    zo_metrics: RefinerMetrics
    cfd_metrics: RefinerMetrics


def run_three_way_ablation(device: str = "cpu") -> Dict[str, AblationSummary]:
    """Run the 3-way local refinement comparison on Narrow-Stair Foothold & Dual-Arm Box Carrying."""
    zo = ForkedZeroOrderRefiner(num_pairs=32, sigma=0.12, step_size=0.35, num_iters=6, action_residual_clip=0.6)
    cfd = ShortHorizonCFDRefiner(lr=0.15, num_iters=16, grad_clip_norm=10.0, action_residual_clip=0.6)

    results: Dict[str, AblationSummary] = {}
    for name, task in [
        ("narrow_stair_foothold", NarrowStairFootholdTask(device=device)),
        ("dual_arm_box_carry", DualArmBoxCarryTask(device=device)),
    ]:
        nominal = task.nominal_ppo_actions()
        hard_eval = lambda a, t=task: t.rollout_batch(a, use_cfd_backward=False)

        _, zo_m = zo.refine(nominal, hard_eval)
        _, cfd_m = cfd.refine(nominal, task.diff_rollout, hard_eval)

        results[name] = AblationSummary(
            task_name=name,
            nominal_cost=zo_m.baseline_cost,
            zo_metrics=zo_m,
            cfd_metrics=cfd_m,
        )
    return results
