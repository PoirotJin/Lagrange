"""Sim2Real Actuator Fidelity & External Push Perturbation Models (GPU-vectorized).

Implements key physical gaps between idealized simulation and real humanoid/quadruped hardware:
  - Per-env randomized action/communication delay ring buffer (0..max_delay control steps)
  - Explicit PD servo + DC motor torque-speed envelope (Back-EMF linear droop)
  - Per-env PD stiffness/damping scaling, joint encoder offset, Coulomb & viscous friction DR
  - Periodic external velocity-impulse push perturbations
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch


@dataclass
class ActuatorSim2RealCfg:
    """Configuration for GPU Sim2Real actuator bank."""

    max_delay_steps: int = 0                       # 0 = zero delay; e.g. 2 = 0..40ms at 50Hz
    use_torque_speed_envelope: bool = False        # Back-EMF linear droop tau_max(qd)
    kp_scale_range: Tuple[float, float] = (1.0, 1.0)
    kd_scale_range: Tuple[float, float] = (1.0, 1.0)
    joint_offset_range: Tuple[float, float] = (0.0, 0.0)
    coulomb_friction_range: Tuple[float, float] = (0.0, 0.0)
    viscous_damping_range: Tuple[float, float] = (0.0, 0.0)
    direct_torque_mode: bool = False               # True for direct-force robots (e.g. CartPole)


class Sim2RealActuatorBank:
    """Vectorized GPU actuator dynamics: delay queue + PD + torque-speed limit + friction DR."""

    def __init__(
        self,
        num_envs: int,
        kp: torch.Tensor,
        kd: torch.Tensor,
        effort_limit: torch.Tensor,
        velocity_limit: torch.Tensor,
        default_joint_pos: torch.Tensor,
        action_scale: torch.Tensor,
        cfg: ActuatorSim2RealCfg,
        device: torch.device,
        actuator_mode: Literal["torque_pd", "position_servo", "direct_force"] = "torque_pd",
    ) -> None:
        self.num_envs = num_envs
        self.nu = int(kp.numel())
        self.cfg = cfg
        self.device = device
        self.actuator_mode = "direct_force" if cfg.direct_torque_mode else actuator_mode

        if self.actuator_mode == "position_servo" and (
            cfg.use_torque_speed_envelope
            or cfg.kp_scale_range != (1.0, 1.0)
            or cfg.kd_scale_range != (1.0, 1.0)
            or cfg.coulomb_friction_range != (0.0, 0.0)
            or cfg.viscous_damping_range != (0.0, 0.0)
        ):
            raise ValueError(
                "PositionServo mode delegates PD/force limits to MuJoCo built-in servos and does not support "
                "software torque-speed envelopes, kp/kd scaling, or additive friction DR (use torque_pd mode instead)."
            )

        self.base_kp = kp.to(device=device, dtype=torch.float32)
        self.base_kd = kd.to(device=device, dtype=torch.float32)
        self.effort_limit = effort_limit.to(device=device, dtype=torch.float32)
        self.velocity_limit = velocity_limit.to(device=device, dtype=torch.float32)
        self.default_joint_pos = default_joint_pos.to(device=device, dtype=torch.float32)
        self.action_scale = action_scale.to(device=device, dtype=torch.float32)

        # Per-env randomized parameters
        self.kp_scale = torch.ones((num_envs, self.nu), device=device)
        self.kd_scale = torch.ones((num_envs, self.nu), device=device)
        self.joint_offset = torch.zeros((num_envs, self.nu), device=device)
        self.coulomb_friction = torch.zeros((num_envs, self.nu), device=device)
        self.viscous_damping = torch.zeros((num_envs, self.nu), device=device)

        # Action delay ring buffer: [num_envs, max_delay + 1, nu]
        self.buf_len = max(1, int(cfg.max_delay_steps) + 1)
        self.delay_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.action_history = torch.zeros((num_envs, self.buf_len, self.nu), device=device)
        self._env_arange = torch.arange(num_envs, dtype=torch.long, device=device)

        # Separate saturated motor output (for energy/CoT/torque penalty) from total passive drag (P1-7)
        self.last_motor_torque = torch.zeros((num_envs, self.nu), device=device)
        self.last_passive_drag = torch.zeros((num_envs, self.nu), device=device)
        self.last_torque = self.last_motor_torque
        self.last_delayed_action = torch.zeros((num_envs, self.nu), device=device)

        self.reset(self._env_arange)

    def reset(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        self.action_history[env_ids] = 0.0
        self.last_motor_torque[env_ids] = 0.0
        self.last_passive_drag[env_ids] = 0.0
        self.last_delayed_action[env_ids] = 0.0

        if self.cfg.max_delay_steps > 0:
            self.delay_steps[env_ids] = torch.randint(
                0, self.cfg.max_delay_steps + 1, (n,), device=self.device
            )
        else:
            self.delay_steps[env_ids] = 0

        def _sample(lo: float, hi: float) -> torch.Tensor:
            if abs(hi - lo) < 1e-8:
                return torch.full((n, self.nu), lo, device=self.device)
            return lo + torch.rand((n, self.nu), device=self.device) * (hi - lo)

        self.kp_scale[env_ids] = _sample(*self.cfg.kp_scale_range)
        self.kd_scale[env_ids] = _sample(*self.cfg.kd_scale_range)
        self.joint_offset[env_ids] = _sample(*self.cfg.joint_offset_range)
        self.coulomb_friction[env_ids] = _sample(*self.cfg.coulomb_friction_range)
        self.viscous_damping[env_ids] = _sample(*self.cfg.viscous_damping_range)

    def reset_masked(self, done_mask: torch.Tensor) -> None:
        """Branchless GPU masked reset (zero torch.nonzero host sync)."""
        m2 = done_mask.unsqueeze(-1)
        m3 = m2.unsqueeze(-1)
        self.action_history.masked_fill_(m3, 0.0)
        self.last_motor_torque.masked_fill_(m2, 0.0)
        self.last_passive_drag.masked_fill_(m2, 0.0)
        self.last_delayed_action.masked_fill_(m2, 0.0)
        if self.cfg.max_delay_steps > 0:
            rand_d = torch.randint(
                0, self.cfg.max_delay_steps + 1, (self.num_envs,), device=self.device, dtype=self.delay_steps.dtype
            )
            torch.where(done_mask, rand_d, self.delay_steps, out=self.delay_steps)
        else:
            self.delay_steps.masked_fill_(done_mask, 0)

        def _upd_inplace(cur: torch.Tensor, rng: Tuple[float, float]) -> None:
            lo, hi = rng
            if abs(hi - lo) < 1e-8:
                torch.where(m2, cur.new_full(cur.shape, lo), cur, out=cur)
            else:
                torch.where(
                    m2, lo + torch.rand(cur.shape, device=self.device, dtype=cur.dtype) * (hi - lo), cur, out=cur
                )

        if abs(self.cfg.kp_scale_range[1] - self.cfg.kp_scale_range[0]) >= 1e-8:
            _upd_inplace(self.kp_scale, self.cfg.kp_scale_range)
        if abs(self.cfg.kd_scale_range[1] - self.cfg.kd_scale_range[0]) >= 1e-8:
            _upd_inplace(self.kd_scale, self.cfg.kd_scale_range)
        if abs(self.cfg.joint_offset_range[1] - self.cfg.joint_offset_range[0]) >= 1e-8:
            _upd_inplace(self.joint_offset, self.cfg.joint_offset_range)
        if abs(self.cfg.coulomb_friction_range[1] - self.cfg.coulomb_friction_range[0]) >= 1e-8:
            _upd_inplace(self.coulomb_friction, self.cfg.coulomb_friction_range)
        if abs(self.cfg.viscous_damping_range[1] - self.cfg.viscous_damping_range[0]) >= 1e-8:
            _upd_inplace(self.viscous_damping, self.cfg.viscous_damping_range)

    def push_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        """Push new policy action into delay queue and return the delayed action for this control step."""
        with torch.inference_mode(False), torch.no_grad():
            act = torch.nan_to_num(raw_action.detach().clone(), nan=0.0, posinf=0.0, neginf=0.0)
            if self.buf_len > 1:
                self.action_history[:, 1:, :].copy_(self.action_history[:, :-1, :].clone())
            self.action_history[:, 0, :].copy_(act)
            delayed = self.action_history[self._env_arange, self.delay_steps]
            self.last_delayed_action.copy_(delayed)
            return self.last_delayed_action

    def compute_ctrl(
        self,
        delayed_action: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (ctrl_to_mujoco, passive_joint_drag) according to actuator_mode (P0-5 / P1-7).

        - torque_pd / direct_force: ctrl is saturated motor torque within [-effort_limit, +effort_limit];
          passive Coulomb/viscous drag is returned separately so motor saturation is never exceeded
          and torque penalties measure actual motor torque.
        - position_servo: ctrl is desired joint position q_des (rad/m); estimated PD torque is stored in
          last_motor_torque for logging while MuJoCo executes the built-in affine position servo.
        """
        with torch.inference_mode(False), torch.no_grad():
            lim = self.effort_limit.unsqueeze(0)
            if self.actuator_mode == "position_servo":
                q_des = self.default_joint_pos.unsqueeze(0) + delayed_action * self.action_scale.unsqueeze(0)
                est_tau = torch.clamp(
                    self.base_kp.unsqueeze(0) * (q_des - (joint_pos + self.joint_offset))
                    - self.base_kd.unsqueeze(0) * joint_vel,
                    min=-lim,
                    max=lim,
                )
                self.last_motor_torque.copy_(est_tau)
                self.last_passive_drag.zero_()
                return q_des, self.last_passive_drag

            if self.actuator_mode == "direct_force":
                motor_tau = delayed_action * self.action_scale.unsqueeze(0)
            else:
                q_des = self.default_joint_pos.unsqueeze(0) + delayed_action * self.action_scale.unsqueeze(0)
                q_meas = joint_pos + self.joint_offset
                kp = self.base_kp.unsqueeze(0) * self.kp_scale
                kd = self.base_kd.unsqueeze(0) * self.kd_scale
                motor_tau = kp * (q_des - q_meas) - kd * joint_vel

            # Motor saturation / DC torque-speed envelope
            if self.cfg.use_torque_speed_envelope:
                v_ratio = torch.clamp(torch.abs(joint_vel) / (self.velocity_limit.unsqueeze(0) + 1e-6), 0.0, 1.0)
                pos_lim = torch.where(joint_vel > 0.0, lim * (1.0 - v_ratio), lim)
                neg_lim = torch.where(joint_vel < 0.0, -lim * (1.0 - v_ratio), -lim)
                motor_tau = torch.clamp(motor_tau, min=neg_lim, max=pos_lim)
            else:
                motor_tau = torch.clamp(motor_tau, min=-lim, max=lim)

            # Separate passive joint friction drag (applied via qfrc_applied or net clamped torque)
            drag = torch.zeros_like(motor_tau)
            if self.cfg.coulomb_friction_range[1] > 0.0:
                drag = drag - self.coulomb_friction * torch.tanh(joint_vel * 20.0)
            if self.cfg.viscous_damping_range[1] > 0.0:
                drag = drag - self.viscous_damping * joint_vel

            self.last_motor_torque.copy_(motor_tau)
            self.last_passive_drag.copy_(drag)
            return self.last_motor_torque, self.last_passive_drag

    def compute_torques(
        self,
        delayed_action: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> torch.Tensor:
        """Backward-compatible wrapper returning motor ctrl (torque or q_des depending on mode)."""
        ctrl, _ = self.compute_ctrl(delayed_action, joint_pos, joint_vel)
        return ctrl


@dataclass
class ExternalPushCfg:
    """Periodic random velocity impulse pushes on robot root (Sim2Real disturbance rejection)."""

    enabled: bool = False
    interval_s: float = 5.0
    max_lin_vel_xy: float = 0.6
    max_ang_vel_z: float = 0.4


class ExternalPushScheduler:
    """Applies staggered random linear/angular velocity kicks to floating-base roots."""

    def __init__(self, cfg: ExternalPushCfg, num_envs: int, device: torch.device) -> None:
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self.timers = torch.rand(num_envs, device=device) * cfg.interval_s
        self.push_count = 0
        self.last_pushed_ids = torch.empty(0, dtype=torch.long, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() > 0:
            self.timers[env_ids] = (0.5 + 0.5 * torch.rand(env_ids.numel(), device=self.device)) * self.cfg.interval_s

    def reset_masked(self, done_mask: torch.Tensor) -> None:
        if self.cfg.enabled:
            new_t = (0.5 + 0.5 * torch.rand(self.num_envs, device=self.device)) * self.cfg.interval_s
            self.timers = torch.where(done_mask, new_t, self.timers)

    def step(
        self,
        dt: float,
        qvel_view: torch.Tensor,
        root_qvel_adr: int = 0,
    ) -> int:
        """Apply velocity impulse pushes, save ``last_pushed_ids`` (for CPU sync), and return count pushed."""
        if not self.cfg.enabled:
            self.last_pushed_ids = torch.empty(0, dtype=torch.long, device=self.device)
            return 0
        self.timers -= dt
        if self.device.type == "cuda":
            # Branchless GPU velocity-impulse push: zero torch.nonzero() host sync!
            due_mask = self.timers <= 0.0
            dv_xy = (2.0 * torch.rand((self.num_envs, 2), device=self.device) - 1.0) * self.cfg.max_lin_vel_xy
            dw_z = (2.0 * torch.rand((self.num_envs,), device=self.device) - 1.0) * self.cfg.max_ang_vel_z
            mask_f = due_mask.to(qvel_view.dtype)
            qvel_view[:, root_qvel_adr : root_qvel_adr + 2] += dv_xy * mask_f.unsqueeze(-1)
            qvel_view[:, root_qvel_adr + 5] += dw_z * mask_f
            self.timers = torch.where(due_mask, torch.full_like(self.timers, self.cfg.interval_s), self.timers)
            return 0
        due = torch.nonzero(self.timers <= 0.0, as_tuple=False).squeeze(-1)
        self.last_pushed_ids = due
        if due.numel() == 0:
            return 0
        n = int(due.numel())
        dv_xy = (2.0 * torch.rand((n, 2), device=self.device) - 1.0) * self.cfg.max_lin_vel_xy
        dw_z = (2.0 * torch.rand((n,), device=self.device) - 1.0) * self.cfg.max_ang_vel_z
        qvel_view[due, root_qvel_adr : root_qvel_adr + 2] += dv_xy
        qvel_view[due, root_qvel_adr + 5] += dw_z
        self.timers[due] = self.cfg.interval_s
        self.push_count += n
        return n
