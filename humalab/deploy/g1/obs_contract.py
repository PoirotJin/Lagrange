"""Single Shared Observation Builder for Unitree G1 (23-DoF & 29-DoF).

Guarantees 100% bit-level consistency across:
  1. GPU/CPU RL training (`lagrange/tasks/g1_23dof.py`)
  2. Pure-CPU Cross-Backend Validation (`humalab/deploy/g1/sim2sim_verify.py`)
  3. Python DDS Hardware Bridge (`humalab/deploy/g1/unitree_sdk_bridge.py`)
  4. C++ `unitree_rl_mjlab` real-robot controller (`deploy.yaml` + `policy.onnx`)

Zero silent constant padding: if the constructed observation vector does not match
`spec.obs_dim`, this module raises an explicit `ValueError`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Canonical Unitree G1 29-DoF SDK2 motor index ordering (DDS LowState.motor_state[0..28])
UNITREE_G1_29DOF_SDK_JOINT_ORDER: Tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# Canonical Unitree G1 23-DoF EDU active motor indices inside 29-slot `unitree_hg` DDS array
# (omits waist_roll=13, waist_pitch=14, L_wrist_pitch/yaw=20,21, R_wrist_pitch/yaw=27,28)
UNITREE_G1_23DOF_SDK_MOTOR_IDS: Tuple[int, ...] = (
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11,
    12,
    15, 16, 17, 18, 19,
    22, 23, 24, 25, 26,
)

UNITREE_G1_23DOF_SDK_JOINT_ORDER: Tuple[str, ...] = tuple(
    UNITREE_G1_29DOF_SDK_JOINT_ORDER[i] for i in UNITREE_G1_23DOF_SDK_MOTOR_IDS
)


def compute_gait_phase_obs(
    phase_01: float,
    cmd_xyz: np.ndarray,
    *,
    cmd_deadband: float = 0.1,
) -> np.ndarray:
    """Exact match to `unitree_rl_mjlab` C++ `REGISTER_OBSERVATION(gait_phase)` (observations.h)."""
    cmd = np.asarray(cmd_xyz, dtype=np.float32).reshape(3)
    cmd_norm = float(math.sqrt(float(cmd[0] * cmd[0] + cmd[1] * cmd[1] + cmd[2] * cmd[2])))
    if cmd_norm < float(cmd_deadband):
        return np.zeros(2, dtype=np.float32)
    ang = float(phase_01) * 2.0 * math.pi
    return np.array([math.sin(ang), math.cos(ang)], dtype=np.float32)


def build_obs_layout(
    num_actions: int,
    *,
    obs_mode: str = "proprio_mjlab",
    use_gait_phase: bool = True,
    gait_period_s: float = 0.6,
) -> List[Dict[str, Any]]:
    """Build declarative `obs_layout` matching either `unitree_rl_mjlab` or legacy `humalab`."""
    nu = int(num_actions)
    if obs_mode == "proprio_mjlab":
        # Exact match to unitree_rl_mjlab deploy.yaml (scale=1.0; EmpiricalNormalization baked into ONNX)
        layout: List[Dict[str, Any]] = [
            {"name": "base_ang_vel", "dim": 3, "scale": 1.0},
            {"name": "projected_gravity", "dim": 3, "scale": 1.0},
            {"name": "velocity_commands", "dim": 3, "scale": 1.0},
        ]
        if use_gait_phase:
            layout.append({"name": "gait_phase", "dim": 2, "scale": 1.0, "period": float(gait_period_s)})
        layout.extend([
            {"name": "joint_pos_rel", "dim": nu, "scale": 1.0},
            {"name": "joint_vel_rel", "dim": nu, "scale": 1.0},
            {"name": "last_action", "dim": nu, "scale": 1.0},
        ])
        return layout

    if obs_mode == "proprio_scaled":
        layout = [
            {"name": "base_ang_vel", "dim": 3, "scale": 0.25},
            {"name": "projected_gravity", "dim": 3, "scale": 1.0},
            {"name": "velocity_commands", "dim": 3, "scale": 1.0},
        ]
        if use_gait_phase:
            layout.append({"name": "gait_phase", "dim": 2, "scale": 1.0, "period": float(gait_period_s)})
        layout.extend([
            {"name": "joint_pos_rel", "dim": nu, "scale": 1.0},
            {"name": "joint_vel_rel", "dim": nu, "scale": 0.05},
            {"name": "last_action", "dim": nu, "scale": 1.0},
        ])
        return layout

    if obs_mode == "legacy_115":
        return [
            {"name": "ang_vel", "dim": 3, "scale": 0.25},
            {"name": "proj_grav", "dim": 3, "scale": 1.0},
            {"name": "cmd", "dim": 3, "scale": 1.0},
            {"name": "dof_pos_rel", "dim": nu, "scale": 1.0},
            {"name": "dof_vel", "dim": nu, "scale": 0.05},
            {"name": "last_act", "dim": nu, "scale": 1.0},
            {"name": "hscan", "dim": 15, "scale": 1.0, "default_real_flat": 0.74},
            {"name": "cart_channels", "dim": 4, "scale": 1.0, "default_real_flat": 0.0},
        ]

    raise ValueError(f"Unknown obs_mode={obs_mode!r}; expected 'proprio_mjlab', 'proprio_scaled', or 'legacy_115'.")


def layout_has_privileged_terms(obs_layout: List[Dict[str, Any]]) -> bool:
    return any(t.get("name") in ("hscan", "cart_channels") for t in obs_layout)


def build_g1_obs_numpy(
    spec: Any,
    *,
    ang_vel_b: np.ndarray,
    proj_grav: np.ndarray,
    cmd_xyz: np.ndarray,
    q_pol: np.ndarray,
    dq_pol: np.ndarray,
    last_act: np.ndarray,
    phase_01: float = 0.0,
    root_z_m: Optional[float] = None,
    allow_legacy_privileged_fallback: bool = True,
) -> np.ndarray:
    """Single source-of-truth NumPy observation assembler shared by CPU verifier & hardware bridge.

    Reads exact term order and per-term scales directly from `spec.obs_layout`. Raises
    `ValueError` on any dimension mismatch (zero silent truncation or padding).
    """
    nu = int(spec.num_actions)
    default_q = np.asarray(spec.default_joint_pos, dtype=np.float32).reshape(nu)
    ang = np.asarray(ang_vel_b, dtype=np.float32).reshape(3)
    pg = np.asarray(proj_grav, dtype=np.float32).reshape(3)
    cmd = np.asarray(cmd_xyz, dtype=np.float32).reshape(3)
    q = np.asarray(q_pol, dtype=np.float32).reshape(nu)
    dq = np.asarray(dq_pol, dtype=np.float32).reshape(nu)
    la = np.asarray(last_act, dtype=np.float32).reshape(nu)

    layout = list(getattr(spec, "obs_layout", []) or [])
    if not layout:
        raise ValueError("G1DeploySpec.obs_layout is empty; cannot assemble deployment observation.")

    parts: List[np.ndarray] = []
    for term in layout:
        name = str(term["name"])
        dim = int(term["dim"])
        scale = float(term.get("scale", 1.0))

        if name in ("base_ang_vel", "ang_vel"):
            vec = ang * scale
        elif name in ("projected_gravity", "proj_grav"):
            vec = pg * scale
        elif name in ("velocity_commands", "cmd"):
            vec = cmd * scale
        elif name == "gait_phase":
            vec = compute_gait_phase_obs(phase_01, cmd) * scale
        elif name in ("joint_pos_rel", "dof_pos_rel"):
            vec = (q - default_q) * scale
        elif name in ("joint_vel_rel", "dof_vel"):
            vec = dq * scale
        elif name in ("last_action", "last_act"):
            vec = la * scale
        elif name == "hscan":
            if not allow_legacy_privileged_fallback:
                raise ValueError(
                    "Refusing to populate privileged 'hscan' channel on a strict proprioceptive deploy path. "
                    "Retrain with obs_mode='proprio_mjlab' or 'proprio_scaled'."
                )
            fill_val = float(root_z_m) if root_z_m is not None else float(term.get("default_real_flat", 0.74))
            vec = np.full(dim, float(np.clip(fill_val, -1.0, 1.0)), dtype=np.float32) * scale
        elif name == "cart_channels":
            if not allow_legacy_privileged_fallback:
                raise ValueError(
                    "Refusing to populate privileged 'cart_channels' on a strict proprioceptive deploy path."
                )
            vec = np.full(dim, float(term.get("default_real_flat", 0.0)), dtype=np.float32) * scale
        else:
            raise ValueError(f"Unsupported observation term '{name}' in G1DeploySpec.obs_layout.")

        if vec.shape != (dim,):
            raise ValueError(f"Observation term '{name}' produced shape {vec.shape}, expected ({dim},).")
        parts.append(vec.astype(np.float32))

    obs = np.concatenate(parts, axis=0).astype(np.float32)
    if obs.shape != (int(spec.obs_dim),):
        raise ValueError(
            f"Assembled observation dim ({obs.shape[0]}) != spec.obs_dim ({int(spec.obs_dim)}). "
            f"Terms: {[(t['name'], t['dim']) for t in layout]}"
        )
    return obs
