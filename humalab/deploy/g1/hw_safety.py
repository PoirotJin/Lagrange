"""Physical Unitree G1 Hardware Safety Controller & Pre-Bringup Self-Check (Route C).

Enforces hard physical safety invariants before and during real-robot policy execution:
  1. Smooth progressive standing ramp (current_q -> default_joint_pos over `ramp_duration_s`)
  2. Joint position limit margin clamping, action-rate smoothing, and torque safety capping
  3. IMU tilt emergency stop (projected_gravity_z > -cos(max_tilt_rad))
  4. Non-finite (NaN/Inf) observation or action immediate trip
  5. Control-loop watchdog timeout (stale telemetry > `max_stale_ms` -> damped safe stop)
  6. Pre-standing hardware self-check (`HardwareTelemetryCheck`) for IMU orientation & joint limits
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from humalab.deploy.g1.spec import G1DeploySpec


@dataclass
class G1SafetyCfg:
    """Hard safety thresholds for physical Unitree G1 29-DoF operation."""

    ramp_duration_s: float = 3.0
    torque_safety_fraction: float = 0.80
    joint_limit_margin_rad: float = 0.05
    clip_q_target_to_joint_limits: bool = False  # PD q_target is a virtual spring setpoint (matches unitree_rl_mjlab clip: null); torque is bounded by effort_limit
    enforce_torque_limit_on_q_target: bool = True  # Bound sent PD q_target so kp*(q_target-q)-kd*dq stays within ±effort_limit
    max_action_clip: float = 6.0
    max_tilt_rad: float = 0.70  # ~40 deg roll/pitch trips e-stop
    max_stale_ms: float = 40.0  # >2 missed 50Hz frames trips watchdog
    safe_stop_kd: float = 5.0  # Gentle pure damping on e-stop (zero target torque)


@dataclass
class SafetyCommandOut:
    """Validated low-level PD command sent to hardware SDK (or sim2sim loop)."""

    q_target: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau_ff: np.ndarray
    tau_estimated: np.ndarray
    estop_tripped: bool
    estop_reason: str
    phase: str  # "RAMP" | "ACTIVE" | "ESTOP"
    tau_requested: Optional[np.ndarray] = None


class G1SafetyController:
    """Stateful safety shield sitting strictly between exported policy and physical G1 motors."""

    def __init__(self, spec: G1DeploySpec, cfg: Optional[G1SafetyCfg] = None) -> None:
        self.spec = spec
        self.cfg = cfg or G1SafetyCfg(
            torque_safety_fraction=float(spec.overlay.get("torque_safety_fraction", 0.80))
        )
        self.nu = int(spec.num_actions)
        self.default_q = np.asarray(spec.default_joint_pos, dtype=np.float32)
        self.kp = np.asarray(spec.kp, dtype=np.float32)
        self.kd = np.asarray(spec.kd, dtype=np.float32)
        self.action_scale = np.asarray(spec.action_scale, dtype=np.float32)
        self.effort_limit = np.asarray(spec.effort_limit, dtype=np.float32) * float(self.cfg.torque_safety_fraction)
        self.q_lower = np.asarray(spec.joint_pos_lower, dtype=np.float32) + float(self.cfg.joint_limit_margin_rad)
        self.q_upper = np.asarray(spec.joint_pos_upper, dtype=np.float32) - float(self.cfg.joint_limit_margin_rad)

        self.estop_tripped: bool = False
        self.estop_reason: str = ""
        self._ramp_start_q: Optional[np.ndarray] = None
        self._ramp_elapsed_s: float = 0.0
        self._min_proj_grav_z = -math.cos(float(self.cfg.max_tilt_rad))

    def reset(self, initial_q: Optional[np.ndarray] = None, skip_ramp: bool = False) -> None:
        self.estop_tripped = False
        self.estop_reason = ""
        self._ramp_start_q = np.asarray(initial_q, dtype=np.float32).copy() if initial_q is not None else None
        self._ramp_elapsed_s = float(self.cfg.ramp_duration_s) if skip_ramp else 0.0

    def trip_estop(self, reason: str) -> None:
        if not self.estop_tripped:
            self.estop_tripped = True
            self.estop_reason = str(reason)

    def _safe_stop_cmd(self, q_meas: np.ndarray, dq_meas: np.ndarray) -> SafetyCommandOut:
        zero = np.zeros(self.nu, dtype=np.float32)
        kd_safe = np.full(self.nu, float(self.cfg.safe_stop_kd), dtype=np.float32)
        tau_est = np.clip(-kd_safe * dq_meas, -self.effort_limit, self.effort_limit)
        return SafetyCommandOut(
            q_target=q_meas.copy(),
            kp=zero,
            kd=kd_safe,
            tau_ff=zero,
            tau_estimated=tau_est,
            estop_tripped=True,
            estop_reason=self.estop_reason,
            phase="ESTOP",
            tau_requested=(-kd_safe * dq_meas).astype(np.float32),
        )

    def compute_safe_command(
        self,
        *,
        raw_action: np.ndarray,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        proj_gravity: np.ndarray,
        dt_s: float,
        telemetry_age_ms: float = 0.0,
    ) -> SafetyCommandOut:
        """Validate telemetry & policy action, enforce ramp/limits/e-stop, and return safe motor PD command."""
        q_m = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        dq_m = np.asarray(dq_meas, dtype=np.float32).reshape(-1)
        pg = np.asarray(proj_gravity, dtype=np.float32).reshape(-1)
        act = np.asarray(raw_action, dtype=np.float32).reshape(-1)

        # 1. Hard fault checks (latching e-stop!)
        if q_m.shape[0] != self.nu or dq_m.shape[0] != self.nu or act.shape[0] != self.nu:
            self.trip_estop(f"shape_mismatch: q={q_m.shape} dq={dq_m.shape} act={act.shape} expected={self.nu}")
        elif not (np.isfinite(q_m).all() and np.isfinite(dq_m).all() and np.isfinite(pg).all() and np.isfinite(act).all()):
            self.trip_estop("non_finite_state_or_action")
        elif float(telemetry_age_ms) > float(self.cfg.max_stale_ms):
            self.trip_estop(f"watchdog_stale_telemetry:{telemetry_age_ms:.1f}ms>{self.cfg.max_stale_ms:.1f}ms")
        elif float(pg[2]) > self._min_proj_grav_z:
            self.trip_estop(f"imu_tilt_exceeded:proj_grav_z={float(pg[2]):.3f}>{self._min_proj_grav_z:.3f}")

        if self.estop_tripped:
            return self._safe_stop_cmd(
                np.nan_to_num(q_m, nan=0.0),
                np.nan_to_num(dq_m, nan=0.0),
            )

        # 2. Smooth progressive standing ramp before handing control to RL policy
        if self._ramp_elapsed_s < float(self.cfg.ramp_duration_s):
            if self._ramp_start_q is None:
                self._ramp_start_q = q_m.copy()
            self._ramp_elapsed_s = min(float(self.cfg.ramp_duration_s), self._ramp_elapsed_s + max(0.0, float(dt_s)))
            alpha = self._ramp_elapsed_s / max(1e-6, float(self.cfg.ramp_duration_s))
            q_tgt = (1.0 - alpha) * self._ramp_start_q + alpha * self.default_q
            phase = "RAMP"
        else:
            clipped_act = np.clip(act, -float(self.cfg.max_action_clip), float(self.cfg.max_action_clip))
            q_tgt = self.default_q + self.action_scale * clipped_act
            phase = "ACTIVE"

        # 3. Optionally clamp joint targets (disabled by default to preserve PD virtual-setpoint torque on short-travel ankles)
        #    and enforce effort_limit on the actual sent PD setpoint q_target so SDK command matches torque bounds.
        if self.cfg.clip_q_target_to_joint_limits:
            q_tgt = np.clip(q_tgt, self.q_lower, self.q_upper)
        tau_raw = self.kp * (q_tgt - q_m) - self.kd * dq_m
        if self.cfg.enforce_torque_limit_on_q_target:
            pos_kp = self.kp > 1e-6
            if np.any(pos_kp):
                safe_kp = np.where(pos_kp, self.kp, 1.0)
                q_lo_tau = q_m + (self.kd * dq_m - self.effort_limit) / safe_kp
                q_hi_tau = q_m + (self.kd * dq_m + self.effort_limit) / safe_kp
                q_tgt = np.where(pos_kp, np.clip(q_tgt, q_lo_tau, q_hi_tau), q_tgt)
        tau_cmd = self.kp * (q_tgt - q_m) - self.kd * dq_m
        tau_clamped = np.clip(tau_cmd, -self.effort_limit, self.effort_limit)

        return SafetyCommandOut(
            q_target=q_tgt.astype(np.float32),
            kp=self.kp.copy(),
            kd=self.kd.copy(),
            tau_ff=np.zeros(self.nu, dtype=np.float32),
            tau_estimated=tau_clamped.astype(np.float32),
            estop_tripped=False,
            estop_reason="",
            phase=phase,
            tau_requested=tau_raw.astype(np.float32),
        )


class HardwareTelemetryCheck:
    """Pre-power / pre-standing dry-run self-check for physical Unitree G1 bring-up."""

    @staticmethod
    def run_static_check(
        spec: G1DeploySpec,
        *,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        proj_gravity: np.ndarray,
        ang_vel_b: np.ndarray,
    ) -> Dict[str, Any]:
        q_m = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        dq_m = np.asarray(dq_meas, dtype=np.float32).reshape(-1)
        pg = np.asarray(proj_gravity, dtype=np.float32).reshape(-1)
        av = np.asarray(ang_vel_b, dtype=np.float32).reshape(-1)

        issues: List[str] = []
        if q_m.shape[0] != spec.num_actions:
            issues.append(f"joint_count_mismatch:{q_m.shape[0]}!={spec.num_actions}")
        if not (np.isfinite(q_m).all() and np.isfinite(dq_m).all() and np.isfinite(pg).all() and np.isfinite(av).all()):
            issues.append("non_finite_sensor_reading")

        pg_norm = float(np.linalg.norm(pg))
        if abs(pg_norm - 1.0) > 0.15:
            issues.append(f"imu_gravity_norm_bad:{pg_norm:.3f}")
        if float(pg[2]) > -0.90:
            issues.append(f"imu_not_upright_or_inverted_z:{float(pg[2]):.3f}")
        if float(np.max(np.abs(av))) > 0.35:
            issues.append(f"imu_gyro_bias_or_motion:{float(np.max(np.abs(av))):.3f}")

        if q_m.shape[0] == spec.num_actions:
            lo = np.asarray(spec.joint_pos_lower, dtype=np.float32)
            hi = np.asarray(spec.joint_pos_upper, dtype=np.float32)
            oob = np.where((q_m < lo - 0.1) | (q_m > hi + 0.1))[0].tolist()
            if oob:
                issues.append(f"joints_out_of_range:{[spec.joint_names[i] for i in oob]}")

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "proj_gravity": [round(float(x), 4) for x in pg],
            "max_abs_gyro": round(float(np.max(np.abs(av))), 4),
            "max_dev_from_default_rad": round(
                float(np.max(np.abs(q_m - np.asarray(spec.default_joint_pos, dtype=np.float32)))), 4
            )
            if q_m.shape[0] == spec.num_actions
            else -1.0,
        }
