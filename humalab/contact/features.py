"""Smooth contact feature operators to reduce PPO reward/critic variance near contact transitions."""

from __future__ import annotations

from dataclasses import dataclass

import torch


class HysteresisContactState:
    """Stateful dual-threshold contact detector to eliminate 0/1 chattering at touchdown/liftoff."""

    def __init__(
        self,
        num_envs: int,
        num_feet: int = 2,
        enter_force_n: float = 25.0,
        exit_force_n: float = 8.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.enter_force_n = enter_force_n
        self.exit_force_n = exit_force_n
        self.state = torch.zeros((num_envs, num_feet), dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.state[env_ids] = False

    def update(self, foot_normal_force: torch.Tensor) -> torch.Tensor:
        """Update and return stable hysteresis contact state [N, num_feet]."""
        enter = foot_normal_force >= self.enter_force_n
        stay = self.state & (foot_normal_force > self.exit_force_n)
        self.state = enter | stay
        return self.state


class WindowedImpulseBuffer:
    """Rolling-window normal impulse integrator replacing spiky single-frame impact penalties."""

    def __init__(
        self,
        num_envs: int,
        num_feet: int = 2,
        window_steps: int = 4,
        dt: float = 0.005,
        device: torch.device | str = "cpu",
    ) -> None:
        self.window_steps = window_steps
        self.dt = dt
        self.buf = torch.zeros((window_steps, num_envs, num_feet), dtype=torch.float32, device=device)
        self._ptr = 0

    def reset(self, env_ids: torch.Tensor) -> None:
        self.buf[:, env_ids, :] = 0.0

    def push_and_integrate(self, foot_normal_force: torch.Tensor) -> torch.Tensor:
        """Push instantaneous force [N, num_feet] and return windowed impulse [N, num_feet] (N*s)."""
        self.buf[self._ptr] = foot_normal_force
        self._ptr = (self._ptr + 1) % self.window_steps
        return self.buf.sum(dim=0) * self.dt


@dataclass
class AsymmetricCriticContactBundle:
    """Privileged contact observations fed exclusively to the asymmetric PPO Critic."""

    raw_normal_forces: torch.Tensor   # [N, num_feet]
    penetration_depth: torch.Tensor   # [N, num_feet]
    foot_slip_speed: torch.Tensor     # [N, num_feet]
    signed_clearance: torch.Tensor    # [N, num_feet]
    friction_coeff: torch.Tensor      # [N, 1]

    def to_tensor(self) -> torch.Tensor:
        return torch.cat(
            [
                self.raw_normal_forces,
                self.penetration_depth,
                self.foot_slip_speed,
                self.signed_clearance,
                self.friction_coeff,
            ],
            dim=-1,
        )


class SmoothContactFeatures:
    """Stateless smooth contact proxy functions for continuous PPO reward shaping."""

    @staticmethod
    def soft_contact_prob(normal_force: torch.Tensor, f0: float = 20.0, sigma: float = 10.0) -> torch.Tensor:
        return torch.sigmoid((normal_force - f0) / max(1e-6, sigma))

    @staticmethod
    def soft_clearance_proximity(signed_dist: torch.Tensor, sigma: float = 0.03) -> torch.Tensor:
        return torch.exp(-torch.clamp(signed_dist, min=0.0) / max(1e-6, sigma))

    @staticmethod
    def slip_energy(
        normal_force: torch.Tensor,
        tangential_vel: torch.Tensor,
        f0: float = 20.0,
        sigma: float = 10.0,
    ) -> torch.Tensor:
        p_contact = SmoothContactFeatures.soft_contact_prob(normal_force, f0=f0, sigma=sigma)
        v_sq = (tangential_vel ** 2).sum(dim=-1)
        return p_contact * v_sq
