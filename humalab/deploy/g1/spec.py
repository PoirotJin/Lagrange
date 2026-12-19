"""Single-source-of-truth Unitree G1 29-DoF deployment contract (`g1_common` + opt-in `g1_real` overlay).

Ensures joint ordering, default standing pose, PD gains, action scale, and effort limits are
derived directly from `humalab.assets.robots.unitree_g1_29dof_cfg` with zero duplication,
and validates that `g1_real` only alters whitelisted deployment parameters (DR, latency, noise, safety).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Explicit whitelist of parameters allowed to differ between `g1_paper` (Section V) and `g1_real` (Section VI).
ALLOWED_REAL_OVERRIDES = frozenset({
    "enable_deploy_dr",
    "action_delay_steps",
    "obs_ang_vel_noise_std",
    "obs_gravity_noise_std",
    "obs_dof_pos_noise_std",
    "obs_dof_vel_noise_std",
    "motor_strength_range",
    "friction_scale_range",
    "external_push_enabled",
    "kp_scale_override",
    "kd_scale_override",
    "torque_safety_fraction",
    "joint_sign_map",
    "imu_axis_signs",
})


@dataclass
class G1RealOverlayCfg:
    """Opt-in deployment overlay (`g1_real = g1_paper + overlay`). Default = OFF (exact `g1_paper` parity)."""

    enable_deploy_dr: bool = False
    action_delay_steps: int = 0  # 1-2 steps (20-40ms at 50Hz) when enabled for real hardware
    obs_ang_vel_noise_std: float = 0.0
    obs_gravity_noise_std: float = 0.0
    obs_dof_pos_noise_std: float = 0.0
    obs_dof_vel_noise_std: float = 0.0
    motor_strength_range: Tuple[float, float] = (1.0, 1.0)
    friction_scale_range: Tuple[float, float] = (1.0, 1.0)
    external_push_enabled: bool = False
    kp_scale_override: float = 1.0
    kd_scale_override: float = 1.0
    torque_safety_fraction: float = 0.85  # Hardware safety cap as fraction of nominal effort limit
    joint_sign_map: Optional[List[int]] = None  # +1/-1 per joint for hardware SDK sign alignment
    imu_axis_signs: Tuple[int, int, int] = (1, 1, 1)

    @classmethod
    def real_hardware_preset(cls) -> "G1RealOverlayCfg":
        """Recommended pre-Spring-Festival physical Unitree G1 29-DoF sim2real training & deployment preset."""
        return cls(
            enable_deploy_dr=True,
            action_delay_steps=1,
            obs_ang_vel_noise_std=0.05,
            obs_gravity_noise_std=0.03,
            obs_dof_pos_noise_std=0.015,
            obs_dof_vel_noise_std=0.15,
            motor_strength_range=(0.90, 1.10),
            friction_scale_range=(0.50, 1.25),
            external_push_enabled=True,
            kp_scale_override=1.0,
            kd_scale_override=1.0,
            torque_safety_fraction=0.80,
            joint_sign_map=None,
            imu_axis_signs=(1, 1, 1),
        )

    def overlay_sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class G1DeploySpec:
    """Immutable serialized robot contract embedded in exported policy bundles and read by hardware runtime."""

    robot_name: str
    control_dt_s: float
    sim_dt_s: float
    decimation: int
    num_actions: int
    obs_dim: int
    joint_names: List[str]
    default_joint_pos: List[float]
    kp: List[float]
    kd: List[float]
    action_scale: List[float]
    effort_limit: List[float]
    joint_pos_lower: List[float]
    joint_pos_upper: List[float]
    obs_layout: List[Dict[str, Any]]
    overlay: Dict[str, Any] = field(default_factory=dict)
    sdk_joint_ids_map: List[int] = field(default_factory=list)
    obs_mode: str = "legacy_115"

    def spec_sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "G1DeploySpec":
        d = dict(data)
        d.setdefault("sdk_joint_ids_map", list(range(int(d.get("num_actions", 29)))))
        d.setdefault("obs_mode", "legacy_115")
        return cls(**d)


def write_unitree_mjlab_deploy_yaml(
    spec: G1DeploySpec,
    out_path: str | Path,
    *,
    lin_vel_x_range: Tuple[float, float] = (-0.5, 1.0),
    lin_vel_y_range: Tuple[float, float] = (-0.5, 0.5),
    ang_vel_z_range: Tuple[float, float] = (-1.0, 1.0),
) -> Path:
    """Write a 100% drop-in `unitree_rl_mjlab` C++ controller `deploy.yaml`."""
    from .obs_contract import layout_has_privileged_terms

    if layout_has_privileged_terms(spec.obs_layout):
        raise ValueError(
            "Cannot emit a unitree_rl_mjlab C++ deploy.yaml for a policy with privileged obs "
            "(hscan/cart_channels). Train with obs_mode='proprio_mjlab' or 'proprio_scaled'."
        )

    def _fmt_floats(vals: List[float], digits: int = 4) -> str:
        return "[" + ", ".join(f"{float(v):.{digits}f}" for v in vals) + "]"

    def _fmt_ints(vals: List[int]) -> str:
        return "[" + ", ".join(str(int(v)) for v in vals) + "]"

    ids_map = spec.sdk_joint_ids_map or list(range(int(spec.num_actions)))
    lines = [
        f"joint_ids_map: {_fmt_ints(ids_map)}",
        f"step_dt: {float(spec.control_dt_s)}",
        f"stiffness: {_fmt_floats(spec.kp, 3)}",
        f"damping: {_fmt_floats(spec.kd, 3)}",
        f"default_joint_pos: {_fmt_floats(spec.default_joint_pos, 4)}",
        "",
        "commands:",
        "  base_velocity:",
        "    ranges:",
        f"      lin_vel_x: [{float(lin_vel_x_range[0])}, {float(lin_vel_x_range[1])}]",
        f"      lin_vel_y: [{float(lin_vel_y_range[0])}, {float(lin_vel_y_range[1])}]",
        f"      ang_vel_z: [{float(ang_vel_z_range[0])}, {float(ang_vel_z_range[1])}]",
        "      heading: null",
        "actions:",
        "  JointPositionAction:",
        "    clip: null",
        "    joint_names: [.*]",
        f"    scale: {_fmt_floats(spec.action_scale, 4)}",
        f"    offset: {_fmt_floats(spec.default_joint_pos, 4)}",
        "    joint_ids: null",
        "observations:",
    ]

    for term in spec.obs_layout:
        tname = str(term["name"])
        dim = int(term["dim"])
        sc = float(term.get("scale", 1.0))
        lines.append(f"  {tname}:")
        if tname == "velocity_commands":
            lines.append("    params: {command_name: base_velocity}")
        elif tname == "gait_phase":
            lines.append(f"    params: {{period: {float(term.get('period', 0.6))}}}")
        else:
            lines.append("    params: {}")
        lines.append("    clip: null")
        lines.append(f"    scale: {_fmt_floats([sc] * dim, 4)}")
        lines.append("    history_length: 1")

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def validate_real_overlay_diff(paper_cfg: Dict[str, Any], real_cfg: Dict[str, Any]) -> List[str]:
    """Return any keys that differ between paper and real configs outside ALLOWED_REAL_OVERRIDES."""
    all_keys = set(paper_cfg.keys()) | set(real_cfg.keys())
    violations: List[str] = []
    for k in sorted(all_keys):
        if paper_cfg.get(k) != real_cfg.get(k) and k not in ALLOWED_REAL_OVERRIDES:
            violations.append(k)
    return violations


def build_g1_deploy_spec(
    xml_path: str,
    *,
    obs_dim: Optional[int] = None,
    robot_variant: str = "auto",
    obs_mode: Optional[str] = None,
    use_gait_phase: bool = True,
    gait_period_s: float = 0.6,
    use_fixstand_default_pose: bool = True,
    control_dt_s: float = 0.02,
    sim_dt_s: float = 0.005,
    overlay: Optional[G1RealOverlayCfg] = None,
) -> G1DeploySpec:
    """Build single-source-of-truth G1DeploySpec directly from `humalab.assets.robots` (23-DoF or 29-DoF)."""
    import mujoco
    from humalab.assets.robots import (
        build_robot_spec,
        casbot02_23dof_cfg,
        casbot02_27dof_cfg,
        extract_robot_metadata,
        unitree_g1_23dof_cfg,
        unitree_g1_29dof_cfg,
    )
    from .obs_contract import (
        UNITREE_G1_23DOF_SDK_MOTOR_IDS,
        UNITREE_G1_29DOF_SDK_JOINT_ORDER,
        build_obs_layout,
    )

    variant = str(robot_variant).lower().strip()
    if variant == "auto":
        m_probe = mujoco.MjModel.from_xml_path(str(xml_path))
        jnames_probe = [mujoco.mj_id2name(m_probe, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(m_probe.njnt)]
        non_free = sum(
            1
            for jid in range(m_probe.njnt)
            if int(m_probe.jnt_type[jid]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        )
        is_casbot = any("pelvic_pitch" in jn for jn in jnames_probe)
        if is_casbot:
            variant = "casbot02_27dof" if non_free >= 27 else "casbot02_23dof"
        else:
            variant = "g1_23dof" if non_free == 23 else "g1_29dof"

    if variant in ("g1_23dof", "unitree_g1_23dof", "23dof"):
        rcfg = unitree_g1_23dof_cfg(
            xml_path=xml_path,
            legs_only=False,
            use_fixstand_default_pose=use_fixstand_default_pose,
        )
    elif variant in ("g1_29dof", "unitree_g1_29dof", "29dof"):
        rcfg = unitree_g1_29dof_cfg(xml_path=xml_path, legs_only=False)
    elif variant in ("casbot02_23dof", "casbot_23dof"):
        rcfg = casbot02_23dof_cfg(xml_path=xml_path)
    elif variant in ("casbot02_27dof", "casbot_27dof"):
        rcfg = casbot02_27dof_cfg(xml_path=xml_path)
    else:
        raise ValueError(
            f"Unsupported robot_variant={robot_variant!r}; expected 'auto', 'g1_23dof', 'g1_29dof', 'casbot02_23dof', or 'casbot02_27dof'."
        )

    spec = build_robot_spec(rcfg)
    mjm = spec.compile()
    meta = extract_robot_metadata(mjm, rcfg)

    ov = overlay or G1RealOverlayCfg()
    kp = (meta.kp * float(ov.kp_scale_override)).astype(np.float64)
    kd = (meta.kd * float(ov.kd_scale_override)).astype(np.float64)

    lower: List[float] = []
    upper: List[float] = []
    for jname in meta.joint_names:
        jid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0 and int(mjm.jnt_limited[jid]):
            lower.append(round(float(mjm.jnt_range[jid, 0]), 5))
            upper.append(round(float(mjm.jnt_range[jid, 1]), 5))
        else:
            lower.append(-3.14159)
            upper.append(3.14159)

    nu = int(mjm.nu)
    if obs_mode is None:
        if obs_dim is not None and int(obs_dim) == 115 and nu == 29:
            resolved_obs_mode = "legacy_115"
        elif obs_dim is not None and int(obs_dim) == 9 + 3 * nu:
            resolved_obs_mode = "proprio_mjlab"
            use_gait_phase = False
        elif obs_dim is not None and int(obs_dim) == 11 + 3 * nu:
            resolved_obs_mode = "proprio_mjlab"
            use_gait_phase = True
        else:
            resolved_obs_mode = "proprio_mjlab" if (nu != 29 or "casbot" in rcfg.name.lower()) else "legacy_115"
    else:
        resolved_obs_mode = str(obs_mode)

    obs_layout = build_obs_layout(
        nu,
        obs_mode=resolved_obs_mode,
        use_gait_phase=use_gait_phase,
        gait_period_s=gait_period_s,
    )
    resolved_obs_dim = int(sum(int(t["dim"]) for t in obs_layout))
    if obs_dim is not None and int(obs_dim) != resolved_obs_dim:
        raise ValueError(
            f"Requested obs_dim={obs_dim} disagrees with obs_mode='{resolved_obs_mode}' "
            f"(nu={nu}, use_gait_phase={use_gait_phase} -> {resolved_obs_dim})."
        )

    sdk_idx_by_name = {nm: idx for idx, nm in enumerate(UNITREE_G1_29DOF_SDK_JOINT_ORDER)}
    if all(jn in sdk_idx_by_name for jn in meta.joint_names):
        sdk_ids_map = [sdk_idx_by_name[jn] for jn in meta.joint_names]
    elif nu == 23:
        sdk_ids_map = list(UNITREE_G1_23DOF_SDK_MOTOR_IDS)
    else:
        sdk_ids_map = list(range(nu))

    return G1DeploySpec(
        robot_name=rcfg.name,
        control_dt_s=float(control_dt_s),
        sim_dt_s=float(sim_dt_s),
        decimation=max(1, int(round(control_dt_s / sim_dt_s))),
        num_actions=nu,
        obs_dim=resolved_obs_dim,
        joint_names=list(meta.joint_names),
        default_joint_pos=[round(float(x), 6) for x in meta.default_joint_pos],
        kp=[round(float(x), 4) for x in kp],
        kd=[round(float(x), 4) for x in kd],
        action_scale=[round(float(x), 5) for x in meta.action_scale],
        effort_limit=[round(float(x), 4) for x in meta.effort_limit],
        joint_pos_lower=lower,
        joint_pos_upper=upper,
        obs_layout=obs_layout,
        overlay=asdict(ov),
        sdk_joint_ids_map=sdk_ids_map,
        obs_mode=resolved_obs_mode,
    )
