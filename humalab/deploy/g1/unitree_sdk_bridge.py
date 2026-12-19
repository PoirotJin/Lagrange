"""Unitree G1 29-DoF Low-Level SDK2 Real-Robot Deployment Bridge (Route C).

Zero-PyTorch-capable 50Hz deployment controller bridging an exported Lagrange G1 policy bundle
(`policy_numpy.npz` or `policy.pt` + `deploy_spec.json` + `manifest.json`) to physical Unitree G1
29-DoF low-level motor commands (`unitree_sdk2py` DDS `rt/lowstate` / `rt/lowcmd`).

Key Safety & Pre-Spring-Festival Bring-Up Guarantees:
  1. Mandatory Pre-Standing Telemetry Self-Check (`HardwareTelemetryCheck`) before energizing joints.
  2. Smooth 3-second progressive standing ramp via `G1SafetyController` (`RAMP` -> `ACTIVE` / `ESTOP`).
  3. Dedicated `--stand-only` mode for the 1/15 physical standing bring-up (holds safe default posture
     or runs policy at `cmd=[0, 0, 0]`).
  4. Symmetric `joint_sign_map` & `imu_axis_signs` overlay mapping (1/22–1/29 deploy-only adjustments
     without retraining!).
  5. Slew-rate-limited velocity commands + latching tilt/NaN/watchdog e-stop (`kp=0, kd=safe_stop_kd`).
  6. Hardware-free `MockLoopbackTransport` for deterministic CI & pre-flight dry-run verification.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

from humalab.deploy.g1.exporter import load_exported_g1_policy
from humalab.deploy.g1.hw_safety import G1SafetyCfg, G1SafetyController, HardwareTelemetryCheck, SafetyCommandOut
from humalab.deploy.g1.obs_contract import (
    UNITREE_G1_23DOF_SDK_JOINT_ORDER,
    UNITREE_G1_23DOF_SDK_MOTOR_IDS,
    UNITREE_G1_29DOF_SDK_JOINT_ORDER,
    build_g1_obs_numpy,
    layout_has_privileged_terms,
)
from humalab.deploy.g1.spec import G1DeploySpec


@dataclass
class G1LowStateFrame:
    """Normalized low-level telemetry packet read from Unitree G1 DDS or mock transport."""

    timestamp_s: float
    q_hw: np.ndarray            # [29] motor positions in hardware SDK order (rad)
    dq_hw: np.ndarray           # [29] motor velocities in hardware SDK order (rad/s)
    imu_quat_wxyz: np.ndarray   # [4] IMU orientation quaternion [w, x, y, z]
    imu_ang_vel_b: np.ndarray   # [3] body-frame angular velocity (rad/s)
    mode_machine: int = 0       # Unitree G1 hardware mode_machine echoed back into LowCmd


@dataclass
class G1BridgeCfg:
    """Runtime configuration for physical G1 50Hz deployment loop."""

    control_hz: float = 50.0
    stand_only: bool = True                   # True = hold default_q after ramp (1/15 standing bring-up!)
    policy_stand_cmd: bool = False            # When stand_only=False & cmd=0, run RL policy at [0,0,0]
    nominal_root_z_m: float = 0.74            # Flat-ground pelvis height fed into 15-D hscan channel
    vx_limits: Tuple[float, float] = (-0.20, 0.75)
    vy_limits: Tuple[float, float] = (-0.15, 0.15)
    wz_limits: Tuple[float, float] = (-0.40, 0.40)
    cmd_slew_rate_mps2: float = 0.60          # Max linear velocity command acceleration (smooth starts/stops)
    network_interface: str = "eth0"           # Ethernet NIC connected to Unitree G1 control PC
    dds_domain_id: int = 0
    sdk_joint_order: Optional[Tuple[str, ...]] = None  # Auto-selected from spec (23-DoF or 29-DoF) when None
    strict_proprioceptive: bool = False       # Set True to refuse any legacy hscan/cart privileged obs fallback


class G1HardwareTransport(Protocol):
    """Abstract low-level transport interface (Unitree SDK2 DDS or Mock loopback)."""

    def read_low_state(self) -> Optional[G1LowStateFrame]: ...
    def write_low_cmd(
        self,
        *,
        q_hw: np.ndarray,
        kp_hw: np.ndarray,
        kd_hw: np.ndarray,
        tau_ff_hw: np.ndarray,
        mode_machine: int,
    ) -> None: ...
    def close(self) -> None: ...


def quat_wxyz_to_projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Rotate world gravity [0, 0, -1] into body frame using quaternion [w, x, y, z]."""
    w, x, y, z = [float(v) for v in np.asarray(quat_wxyz, dtype=np.float64).reshape(4)]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)
    w, x, y, z = w / n, x / n, y / n, z / n
    # R^T @ [0, 0, -1] = -[R[2,0], R[2,1], R[2,2]]
    gx = -(2.0 * (x * z - w * y))
    gy = -(2.0 * (y * z + w * x))
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.array([gx, gy, gz], dtype=np.float32)


class MockLoopbackTransport:
    """Hardware-free damped loopback transport for deterministic pre-flight & CI verification."""

    def __init__(self, spec: G1DeploySpec, initial_q_hw: Optional[np.ndarray] = None) -> None:
        self.nu = int(spec.num_actions)
        self.q_hw = (
            np.asarray(initial_q_hw, dtype=np.float32).copy()
            if initial_q_hw is not None
            else np.asarray(spec.default_joint_pos, dtype=np.float32).copy()
        )
        self.dq_hw = np.zeros(self.nu, dtype=np.float32)
        self.imu_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.imu_ang_vel_b = np.zeros(3, dtype=np.float32)
        self.last_cmd: Optional[Dict[str, np.ndarray]] = None
        self.sent_count: int = 0
        self.forced_stale_s: float = 0.0

    def read_low_state(self) -> Optional[G1LowStateFrame]:
        return G1LowStateFrame(
            timestamp_s=time.monotonic() - self.forced_stale_s,
            q_hw=self.q_hw.copy(),
            dq_hw=self.dq_hw.copy(),
            imu_quat_wxyz=self.imu_quat_wxyz.copy(),
            imu_ang_vel_b=self.imu_ang_vel_b.copy(),
            mode_machine=5,
        )

    def write_low_cmd(
        self,
        *,
        q_hw: np.ndarray,
        kp_hw: np.ndarray,
        kd_hw: np.ndarray,
        tau_ff_hw: np.ndarray,
        mode_machine: int,
    ) -> None:
        self.last_cmd = {
            "q_hw": q_hw.copy(),
            "kp_hw": kp_hw.copy(),
            "kd_hw": kd_hw.copy(),
            "tau_ff_hw": tau_ff_hw.copy(),
        }
        self.sent_count += 1
        # First-order critically damped servo tracking step so mock joints track commanded q_hw smoothly
        dt = 0.02
        active = (kp_hw > 0.0).astype(np.float32)
        self.dq_hw = active * np.clip((q_hw - self.q_hw) / 0.12, -3.0, 3.0) + (1.0 - active) * (0.7 * self.dq_hw)
        self.q_hw = self.q_hw + self.dq_hw * dt

    def close(self) -> None:
        pass


class UnitreeSDK2Transport:
    """Live Unitree G1 (23-DoF or 29-DoF) DDS transport using official `unitree_sdk2py` (`rt/lowstate` & `rt/lowcmd`)."""

    def __init__(
        self,
        network_interface: str = "eth0",
        dds_domain_id: int = 0,
        num_motors: int = 29,
        active_motor_ids: Optional[Tuple[int, ...]] = None,
    ) -> None:
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
        except ImportError as exc:
            raise RuntimeError(
                "unitree_sdk2py is not installed on this host. Install Unitree SDK2 on the G1 control PC "
                "or use MockLoopbackTransport for offline dry-run verification."
            ) from exc

        self._dds_slots = 29
        if active_motor_ids is not None:
            self._active_ids = tuple(int(i) for i in active_motor_ids)
        elif int(num_motors) == 23:
            self._active_ids = UNITREE_G1_23DOF_SDK_MOTOR_IDS
        else:
            self._active_ids = tuple(range(int(num_motors)))
        self._num_motors = len(self._active_ids)
        self._crc = CRC()
        ChannelFactoryInitialize(int(dds_domain_id), str(network_interface))
        self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._pub.Init()
        self._low_cmd = unitree_hg_msg_dds__LowCmd_()
        self._latest_frame: Optional[G1LowStateFrame] = None

        def _on_low_state(msg: Any) -> None:
            q = np.array([msg.motor_state[i].q for i in self._active_ids], dtype=np.float32)
            dq = np.array([msg.motor_state[i].dq for i in self._active_ids], dtype=np.float32)
            quat = np.array(list(msg.imu_state.quaternion[:4]), dtype=np.float32)
            gyro = np.array(list(msg.imu_state.gyroscope[:3]), dtype=np.float32)
            self._latest_frame = G1LowStateFrame(
                timestamp_s=time.monotonic(),
                q_hw=q,
                dq_hw=dq,
                imu_quat_wxyz=quat,
                imu_ang_vel_b=gyro,
                mode_machine=int(getattr(msg, "mode_machine", 0)),
            )

        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(_on_low_state, 10)

    def read_low_state(self) -> Optional[G1LowStateFrame]:
        return self._latest_frame

    def write_low_cmd(
        self,
        *,
        q_hw: np.ndarray,
        kp_hw: np.ndarray,
        kd_hw: np.ndarray,
        tau_ff_hw: np.ndarray,
        mode_machine: int,
    ) -> None:
        cmd = self._low_cmd
        cmd.mode_pr = 0
        cmd.mode_machine = int(mode_machine)
        active_set = set(self._active_ids)
        for slot in range(self._dds_slots):
            if slot not in active_set:
                mc = cmd.motor_cmd[slot]
                mc.mode = 0
                mc.q = 0.0
                mc.dq = 0.0
                mc.kp = 0.0
                mc.kd = 0.0
                mc.tau = 0.0
        for local_i, slot in enumerate(self._active_ids):
            mc = cmd.motor_cmd[slot]
            mc.mode = 1  # Enable motor servo
            mc.q = float(q_hw[local_i])
            mc.dq = 0.0
            mc.kp = float(kp_hw[local_i])
            mc.kd = float(kd_hw[local_i])
            mc.tau = float(tau_ff_hw[local_i])
        cmd.crc = self._crc.Crc(cmd)
        self._pub.Write(cmd)

    def close(self) -> None:
        pass


class G1HardwareBridge:
    """50Hz closed-loop deployment runner connecting exported G1 policy bundle + G1SafetyController + transport."""

    def __init__(
        self,
        bundle_dir: str | Path,
        transport: G1HardwareTransport,
        *,
        backend: str = "numpy",
        bridge_cfg: Optional[G1BridgeCfg] = None,
        safety_cfg: Optional[G1SafetyCfg] = None,
    ) -> None:
        self.policy_fn, self.spec, self.manifest = load_exported_g1_policy(bundle_dir, backend=backend)
        self.transport = transport
        self.cfg = bridge_cfg or G1BridgeCfg()
        self.safety = G1SafetyController(self.spec, safety_cfg)
        self.nu = int(self.spec.num_actions)

        # Build deterministic bidirectional joint index permutation between SDK order and policy/MuJoCo order
        sdk_order = self.cfg.sdk_joint_order
        if sdk_order is None:
            sdk_order = UNITREE_G1_23DOF_SDK_JOINT_ORDER if self.nu == 23 else UNITREE_G1_29DOF_SDK_JOINT_ORDER
        self._policy_to_sdk_idx, self._sdk_to_policy_idx = self._build_joint_maps(
            self.spec.joint_names, sdk_order
        )
        raw_sign = self.spec.overlay.get("joint_sign_map")
        self._joint_sign = (
            np.asarray(raw_sign, dtype=np.float32).reshape(self.nu)
            if raw_sign is not None
            else np.ones(self.nu, dtype=np.float32)
        )
        raw_imu = self.spec.overlay.get("imu_axis_signs", (1, 1, 1))
        self._imu_sign = np.asarray(raw_imu, dtype=np.float32).reshape(3)

        self.default_q = np.asarray(self.spec.default_joint_pos, dtype=np.float32)
        self.last_act = np.zeros(self.nu, dtype=np.float32)
        self.cur_cmd = np.zeros(3, dtype=np.float32)
        self.target_cmd = np.zeros(3, dtype=np.float32)
        self.global_phase: float = 0.0
        self._gait_period_s: float = 0.6
        for t in self.spec.obs_layout:
            if t.get("name") == "gait_phase":
                self._gait_period_s = float(t.get("period", 0.6))
                break
        self._preflight_passed: bool = False
        self.telemetry_log: List[Dict[str, Any]] = []

    @staticmethod
    def _build_joint_maps(
        policy_names: List[str], sdk_order: Tuple[str, ...]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact index maps if joint names match; fall back to identity for synthetic unit-test specs."""
        if set(policy_names) == set(sdk_order) and len(policy_names) == len(sdk_order):
            sdk_idx_by_name = {nm: i for i, nm in enumerate(sdk_order)}
            pol_idx_by_name = {nm: i for i, nm in enumerate(policy_names)}
            pol_to_sdk = np.array([sdk_idx_by_name[nm] for nm in policy_names], dtype=np.int64)
            sdk_to_pol = np.array([pol_idx_by_name[nm] for nm in sdk_order], dtype=np.int64)
            return pol_to_sdk, sdk_to_pol
        ident = np.arange(len(policy_names), dtype=np.int64)
        return ident, ident

    def set_velocity_command(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        self.target_cmd[0] = float(np.clip(vx, self.cfg.vx_limits[0], self.cfg.vx_limits[1]))
        self.target_cmd[1] = float(np.clip(vy, self.cfg.vy_limits[0], self.cfg.vy_limits[1]))
        self.target_cmd[2] = float(np.clip(wz, self.cfg.wz_limits[0], self.cfg.wz_limits[1]))

    def _hw_to_policy_state(self, frame: G1LowStateFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_pol = frame.q_hw[self._policy_to_sdk_idx] * self._joint_sign
        dq_pol = frame.dq_hw[self._policy_to_sdk_idx] * self._joint_sign
        pgrav = quat_wxyz_to_projected_gravity(frame.imu_quat_wxyz) * self._imu_sign
        ang_b = frame.imu_ang_vel_b * self._imu_sign
        return q_pol, dq_pol, pgrav, ang_b

    def _policy_to_hw_cmd(self, cmd_out: SafetyCommandOut) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_pol_signed = cmd_out.q_target * self._joint_sign
        tau_pol_signed = cmd_out.tau_ff * self._joint_sign
        q_hw = q_pol_signed[self._sdk_to_policy_idx]
        kp_hw = cmd_out.kp[self._sdk_to_policy_idx]
        kd_hw = cmd_out.kd[self._sdk_to_policy_idx]
        tau_hw = tau_pol_signed[self._sdk_to_policy_idx]
        return q_hw, kp_hw, kd_hw, tau_hw

    def _build_obs(
        self,
        *,
        ang_b: np.ndarray,
        pgrav: np.ndarray,
        q_pol: np.ndarray,
        dq_pol: np.ndarray,
    ) -> np.ndarray:
        return build_g1_obs_numpy(
            self.spec,
            ang_vel_b=ang_b,
            proj_grav=pgrav,
            cmd_xyz=self.cur_cmd,
            q_pol=q_pol,
            dq_pol=dq_pol,
            last_act=self.last_act,
            phase_01=self.global_phase,
            root_z_m=self.cfg.nominal_root_z_m,
            allow_legacy_privileged_fallback=(not self.cfg.strict_proprioceptive),
        )

    def run_preflight_check(self) -> Dict[str, Any]:
        """Mandatory static hardware check before energizing motors."""
        frame = self.transport.read_low_state()
        if frame is None:
            return {"passed": False, "issues": ["no_low_state_received"]}
        q_pol, dq_pol, pgrav, ang_b = self._hw_to_policy_state(frame)
        chk = HardwareTelemetryCheck.run_static_check(
            self.spec, q_meas=q_pol, dq_meas=dq_pol, proj_gravity=pgrav, ang_vel_b=ang_b
        )
        self._preflight_passed = bool(chk["passed"])
        self._last_mode_machine: int = int(frame.mode_machine)
        self._last_q_pol: np.ndarray = q_pol.copy()
        if self._preflight_passed:
            self.safety.reset(initial_q=q_pol, skip_ramp=False)
            self.last_act.fill(0.0)
            self.cur_cmd.fill(0.0)
            self.global_phase = 0.0
        return chk

    def _emit_estop_cmd(self, reason: str, *, dt_s: float) -> SafetyCommandOut:
        self.safety.trip_estop(reason)
        q_ref = getattr(self, "_last_q_pol", np.zeros(self.nu, dtype=np.float32))
        zero = np.zeros(self.nu, dtype=np.float32)
        out = self.safety.compute_safe_command(
            raw_action=zero,
            q_meas=q_ref,
            dq_meas=zero,
            proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            dt_s=dt_s,
            telemetry_age_ms=9999.0,
        )
        q_hw, kp_hw, kd_hw, tau_hw = self._policy_to_hw_cmd(out)
        self.transport.write_low_cmd(
            q_hw=q_hw,
            kp_hw=kp_hw,
            kd_hw=kd_hw,
            tau_ff_hw=tau_hw,
            mode_machine=int(getattr(self, "_last_mode_machine", 0)),
        )
        self.telemetry_log.append({
            "phase": out.phase,
            "estop": out.estop_tripped,
            "estop_reason": out.estop_reason,
            "age_ms": 9999.0,
            "cmd_vx": round(float(self.cur_cmd[0]), 3),
            "max_tau_nm": round(float(np.max(np.abs(out.tau_estimated))), 2),
            "max_tau_raw_nm": round(
                float(np.max(np.abs(out.tau_requested))) if out.tau_requested is not None else float(np.max(np.abs(out.tau_estimated))),
                2,
            ),
        })
        return out

    def step_once(self, *, dt_s: Optional[float] = None) -> SafetyCommandOut:
        """Execute one deterministic 50Hz control cycle (read -> policy -> safety -> write)."""
        if not self._preflight_passed:
            raise RuntimeError("Preflight hardware telemetry check must pass before calling step_once().")
        step_dt = float(dt_s if dt_s is not None else (1.0 / self.cfg.control_hz))
        frame = self.transport.read_low_state()
        if frame is None:
            return self._emit_estop_cmd("no_low_state_frame", dt_s=step_dt)

        self._last_mode_machine = int(frame.mode_machine)
        q_pol, dq_pol, pgrav, ang_b = self._hw_to_policy_state(frame)
        self._last_q_pol = q_pol.copy()

        # Slew-rate limit commanded velocities for gentle acceleration on real hardware
        max_dv = float(self.cfg.cmd_slew_rate_mps2) * step_dt
        self.cur_cmd = self.cur_cmd + np.clip(self.target_cmd - self.cur_cmd, -max_dv, max_dv)

        # Advance gait_phase identically to unitree_rl_mjlab C++ observations.h
        self.global_phase = math.fmod(self.global_phase + step_dt / max(self._gait_period_s, 1e-4), 1.0)

        if self.cfg.stand_only:
            raw_act = np.zeros(self.nu, dtype=np.float32)
        else:
            obs = self._build_obs(ang_b=ang_b, pgrav=pgrav, q_pol=q_pol, dq_pol=dq_pol)
            raw_act = np.asarray(self.policy_fn(obs), dtype=np.float32).reshape(self.nu)

        # Measure frame age AFTER policy inference so inference latency counts toward the watchdog budget
        age_ms = max(0.0, (time.monotonic() - frame.timestamp_s) * 1000.0)

        cmd_out = self.safety.compute_safe_command(
            raw_action=raw_act,
            q_meas=q_pol,
            dq_meas=dq_pol,
            proj_gravity=pgrav,
            dt_s=step_dt,
            telemetry_age_ms=age_ms,
        )
        if cmd_out.phase == "ACTIVE" and not self.cfg.stand_only:
            self.last_act = raw_act.copy()

        q_hw, kp_hw, kd_hw, tau_hw = self._policy_to_hw_cmd(cmd_out)
        self.transport.write_low_cmd(
            q_hw=q_hw, kp_hw=kp_hw, kd_hw=kd_hw, tau_ff_hw=tau_hw, mode_machine=frame.mode_machine
        )
        self.telemetry_log.append({
            "phase": cmd_out.phase,
            "estop": cmd_out.estop_tripped,
            "estop_reason": cmd_out.estop_reason,
            "age_ms": round(age_ms, 2),
            "cmd_vx": round(float(self.cur_cmd[0]), 3),
            "max_tau_nm": round(float(np.max(np.abs(cmd_out.tau_estimated))), 2),
            "max_tau_raw_nm": round(
                float(np.max(np.abs(cmd_out.tau_requested))) if cmd_out.tau_requested is not None else float(np.max(np.abs(cmd_out.tau_estimated))),
                2,
            ),
        })
        return cmd_out

    def run_loop(
        self,
        *,
        duration_s: float,
        realtime: bool = True,
        on_step: Optional[Callable[[int, SafetyCommandOut], None]] = None,
    ) -> Dict[str, Any]:
        """Run the 50Hz deployment loop for `duration_s` seconds (halting cleanly on ESTOP)."""
        period = 1.0 / float(self.cfg.control_hz)
        n_steps = max(1, int(round(duration_s * self.cfg.control_hz)))
        phases_seen: List[str] = []
        estop_reason = ""
        for idx in range(n_steps):
            t0 = time.monotonic()
            try:
                out = self.step_once(dt_s=period)
            except Exception as exc:
                try:
                    self._emit_estop_cmd(f"loop_exception:{type(exc).__name__}", dt_s=period)
                except Exception:
                    pass
                raise
            if not phases_seen or phases_seen[-1] != out.phase:
                phases_seen.append(out.phase)
            if on_step is not None:
                on_step(idx, out)
            if out.estop_tripped:
                estop_reason = out.estop_reason
                break
            if realtime:
                sleep_s = period - (time.monotonic() - t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        return {
            "steps_executed": len(self.telemetry_log),
            "phases_seen": phases_seen,
            "estop_tripped": bool(estop_reason),
            "estop_reason": estop_reason,
            "stand_only": self.cfg.stand_only,
            "spec_sha256": self.manifest.get("spec_sha256", ""),
        }
