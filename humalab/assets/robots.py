"""Standalone RobotAssetCfg and MjSpec builders for Humanoid, Quadruped, and Classic Control.

Decouples HumaLab completely from mjlab / IsaacLab: any MJCF robot (Unitree G1 29-DoF,
Unitree Go1 12-DoF, procedural CartPole, or custom user XML) compiles directly via
``mujoco.MjSpec`` with accurate planetary armatures, PD gains, torque/velocity limits,
and collision profiles.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import mujoco
import numpy as np


def _two_stage_reflected_inertia(
    rotor_inertias: Tuple[float, float, float],
    gears: Tuple[float, float, float],
) -> float:
    """Two-stage planetary reflected rotor inertia (kg*m^2), exact match to mjlab/Unitree specs.

    Axis convention:
      - i1: motor rotor inertia (upstream of g1 * g2 * g3; g1 must be 1.0)
      - i2: stage-1 carrier / stage-2 sun inertia (upstream of stage-2 ratio g3)
      - i3: stage-2 output carrier inertia (at output shaft, ratio 1)
    """
    i1, i2, i3 = rotor_inertias
    g1, g2, g3 = gears
    if abs(g1 - 1.0) > 1e-9:
        raise ValueError(f"Expected first-stage gear g1 == 1.0 for two-stage planetary model, got {g1}")
    return float(i1 * (g1 * g2 * g3) ** 2 + i2 * (g3 ** 2) + i3)


@dataclass(frozen=True)
class ActuatorGroupCfg:
    """Per-joint-group motor & PD controller parameters."""

    name: str
    joint_regexes: Tuple[str, ...]
    stiffness: float
    damping: float
    effort_limit: float
    velocity_limit: float = 30.0
    armature: float = 0.01
    action_scale: Optional[float] = None  # Defaults to 0.25 * effort_limit / stiffness

    def resolved_action_scale(self) -> float:
        if self.action_scale is not None:
            return float(self.action_scale)
        if self.stiffness <= 1e-6:
            return 1.0
        return float(0.25 * self.effort_limit / self.stiffness)


@dataclass
class RobotAssetCfg:
    """Declarative standalone robot embodiment configuration."""

    name: str
    xml_path: Optional[str] = None
    xml_string: Optional[str] = None
    floating_base: bool = True
    init_root_pos: Tuple[float, float, float] = (0.0, 0.0, 0.76)
    init_root_quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    init_joint_pos_regex: Dict[str, float] = field(default_factory=dict)
    actuator_groups: Tuple[ActuatorGroupCfg, ...] = ()
    keep_joint_keywords: Optional[Tuple[str, ...]] = None  # If set, welds non-matching hinge joints
    foot_geom_regex: str = ""
    foot_body_regex: str = ""
    root_body_name: str = ""
    use_torque_actuators: bool = True  # Backward-compat alias; superseded by actuator_mode if explicitly set
    actuator_mode: Optional[Literal["torque_pd", "position_servo", "direct_force"]] = None
    enable_self_collision: bool = False
    control_dt: float = 0.02
    sim_dt: float = 0.005
    solver_iterations: int = 8
    solver_ls_iterations: int = 16

    def resolved_actuator_mode(self) -> Literal["torque_pd", "position_servo", "direct_force"]:
        if self.actuator_mode is not None:
            return self.actuator_mode
        return "torque_pd" if self.use_torque_actuators else "position_servo"


# ---------------------------------------------------------------------------
# Asset XML auto-discovery (zero mjlab Python import dependency)
# ---------------------------------------------------------------------------

from .paths import resolve_asset_xml as _unified_resolve_asset_xml


def resolve_asset_xml(rel_candidates: Sequence[str], explicit_path: Optional[str] = None) -> str:
    """Locate a robot MJCF XML using the unified `LAGRANGE_ASSET_ROOT` resolver."""
    return _unified_resolve_asset_xml(rel_candidates, explicit_path=explicit_path)


# ---------------------------------------------------------------------------
# Built-in Embodiment Presets: CartPole, Unitree Go1 (12-DoF), Unitree G1 (29-DoF)
# ---------------------------------------------------------------------------

CARTPOLE_MJCF = """<mujoco model="humalab_cartpole">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.3 0.3 0.3" specular="0.1 0.1 0.1"/>
  </visual>
  <worldbody>
    <light pos="0 -3 4" dir="0 0.6 -1"/>
    <geom name="ground" type="plane" size="10 10 0.1" rgba="0.85 0.87 0.9 1" contype="0" conaffinity="0"/>
    <geom name="rail" type="capsule" fromto="-2.5 0 0.6 2.5 0 0.6" size="0.02" rgba="0.3 0.3 0.35 1" contype="0" conaffinity="0"/>
    <body name="cart" pos="0 0 0.6">
      <joint name="slider_joint" type="slide" axis="1 0 0" range="-2.4 2.4" damping="0.05"/>
      <geom name="cart_geom" type="box" size="0.18 0.10 0.08" mass="1.0" rgba="0.15 0.45 0.85 1" contype="0" conaffinity="0"/>
      <body name="pole" pos="0 0 0.08">
        <joint name="pole_hinge_joint" type="hinge" axis="0 1 0" damping="0.01"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 0.6" size="0.025" mass="0.2" rgba="0.9 0.35 0.15 1" contype="0" conaffinity="0"/>
        <site name="pole_tip" pos="0 0 0.6" size="0.03"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def cartpole_cfg() -> RobotAssetCfg:
    """Classic Inverted Pendulum / CartPole embodiment (nq=2, nv=2, nu=1, direct force control)."""
    return RobotAssetCfg(
        name="cartpole",
        xml_string=CARTPOLE_MJCF,
        floating_base=False,
        init_root_pos=(0.0, 0.0, 0.0),
        init_joint_pos_regex={"slider_joint": 0.0, "pole_hinge_joint": 0.0},
        actuator_groups=(
            ActuatorGroupCfg(
                name="cart_force",
                joint_regexes=(r"^slider_joint$",),
                stiffness=0.0,
                damping=0.0,
                effort_limit=18.0,
                velocity_limit=20.0,
                armature=0.0,
                action_scale=18.0,  # Direct force action in [-1, 1] -> [-18N, +18N]
            ),
        ),
        root_body_name="cart",
        use_torque_actuators=True,
        actuator_mode="direct_force",
        control_dt=0.02,
        sim_dt=0.005,
        solver_iterations=4,
        solver_ls_iterations=8,
    )


def unitree_go1_cfg(xml_path: Optional[str] = None) -> RobotAssetCfg:
    """Unitree Go1 12-DoF Quadruped embodiment (standalone MJCF)."""
    path = resolve_asset_xml(
        [
            "unitree_go1/xmls/go1.xml",
            "go1/go1.xml",
            "go1/scene.xml",
        ],
        explicit_path=xml_path,
    )
    rotor_i = 0.000111842
    arm_hip = rotor_i * (6.0 ** 2)
    arm_knee = rotor_i * (9.0 ** 2)
    omega = 10.0 * 2.0 * math.pi
    zeta = 2.0
    kp_hip, kd_hip = arm_hip * omega ** 2, 2.0 * zeta * arm_hip * omega
    kp_knee, kd_knee = arm_knee * omega ** 2, 2.0 * zeta * arm_knee * omega

    return RobotAssetCfg(
        name="unitree_go1_12dof",
        xml_path=path,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.30),
        init_joint_pos_regex={
            r".*thigh_joint": 0.9,
            r".*calf_joint": -1.8,
            r".*R_hip_joint": 0.1,
            r".*L_hip_joint": -0.1,
        },
        actuator_groups=(
            ActuatorGroupCfg(
                name="go1_hip_thigh",
                joint_regexes=(r".*_hip_joint$", r".*_thigh_joint$"),
                stiffness=kp_hip,
                damping=kd_hip,
                effort_limit=23.7,
                velocity_limit=30.1,
                armature=arm_hip,
            ),
            ActuatorGroupCfg(
                name="go1_calf",
                joint_regexes=(r".*_calf_joint$",),
                stiffness=kp_knee,
                damping=kd_knee,
                effort_limit=35.55,
                velocity_limit=20.06,
                armature=arm_knee,
            ),
        ),
        foot_geom_regex=r"^[FR][LR]_foot_collision$",
        foot_body_regex=r"^[FR][LR]_calf$",
        root_body_name="trunk",
        use_torque_actuators=True,
        enable_self_collision=False,
        control_dt=0.02,
        sim_dt=0.005,
        solver_iterations=8,
        solver_ls_iterations=16,
    )


def unitree_g1_29dof_cfg(
    xml_path: Optional[str] = None,
    legs_only: bool = False,
    enable_self_collision: bool = False,
) -> RobotAssetCfg:
    """Unitree G1 29-DoF Full-Body Humanoid (or 12-DoF welded upper body when legs_only=True)."""
    path = resolve_asset_xml(
        [
            "unitree_g1/xmls/g1.xml",
            "g1/g1_29dof.xml",
            "g1/g1_29dof_rev_1_0.xml",
            "g1/g1.xml",
        ],
        explicit_path=xml_path,
    )

    arm_5020 = _two_stage_reflected_inertia((0.139e-4, 0.017e-4, 0.169e-4), (1.0, 1.0 + 46.0 / 18.0, 1.0 + 56.0 / 16.0))
    arm_7520_14 = _two_stage_reflected_inertia((0.489e-4, 0.098e-4, 0.533e-4), (1.0, 4.5, 1.0 + 48.0 / 22.0))
    arm_7520_22 = _two_stage_reflected_inertia((0.489e-4, 0.109e-4, 0.738e-4), (1.0, 4.5, 5.0))
    arm_4010 = _two_stage_reflected_inertia((0.068e-4, 0.0, 0.0), (1.0, 5.0, 5.0))

    omega = 10.0 * 2.0 * math.pi
    zeta = 2.0

    def _pd(arm: float) -> Tuple[float, float]:
        return arm * omega ** 2, 2.0 * zeta * arm * omega

    kp_5020, kd_5020 = _pd(arm_5020)
    kp_7514, kd_7514 = _pd(arm_7520_14)
    kp_7522, kd_7522 = _pd(arm_7520_22)
    kp_4010, kd_4010 = _pd(arm_4010)

    groups = (
        ActuatorGroupCfg(
            name="g1_7520_14",
            joint_regexes=(r".*_hip_pitch_joint$", r".*_hip_yaw_joint$", r"^waist_yaw_joint$"),
            stiffness=kp_7514,
            damping=kd_7514,
            effort_limit=88.0,
            velocity_limit=32.0,
            armature=arm_7520_14,
        ),
        ActuatorGroupCfg(
            name="g1_7520_22",
            joint_regexes=(r".*_hip_roll_joint$", r".*_knee_joint$"),
            stiffness=kp_7522,
            damping=kd_7522,
            effort_limit=139.0,
            velocity_limit=20.0,
            armature=arm_7520_22,
        ),
        ActuatorGroupCfg(
            name="g1_ankle_parallel",
            joint_regexes=(r".*_ankle_pitch_joint$", r".*_ankle_roll_joint$"),
            stiffness=kp_5020 * 2.0,
            damping=kd_5020 * 2.0,
            effort_limit=50.0,
            velocity_limit=37.0,
            armature=arm_5020 * 2.0,
        ),
        ActuatorGroupCfg(
            name="g1_waist_parallel",
            joint_regexes=(r"^waist_pitch_joint$", r"^waist_roll_joint$"),
            stiffness=kp_5020 * 2.0,
            damping=kd_5020 * 2.0,
            effort_limit=50.0,
            velocity_limit=37.0,
            armature=arm_5020 * 2.0,
        ),
        ActuatorGroupCfg(
            name="g1_5020_arms",
            joint_regexes=(
                r".*_shoulder_pitch_joint$",
                r".*_shoulder_roll_joint$",
                r".*_shoulder_yaw_joint$",
                r".*_elbow_joint$",
                r".*_wrist_roll_joint$",
            ),
            stiffness=kp_5020,
            damping=kd_5020,
            effort_limit=25.0,
            velocity_limit=37.0,
            armature=arm_5020,
        ),
        ActuatorGroupCfg(
            name="g1_4010_wrists",
            joint_regexes=(r".*_wrist_pitch_joint$", r".*_wrist_yaw_joint$"),
            stiffness=kp_4010,
            damping=kd_4010,
            effort_limit=5.0,
            velocity_limit=22.0,
            armature=arm_4010,
        ),
    )

    return RobotAssetCfg(
        name="unitree_g1_12dof" if legs_only else "unitree_g1_29dof",
        xml_path=path,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.76),
        init_joint_pos_regex={
            r".*_hip_pitch_joint$": -0.312,
            r".*_knee_joint$": 0.669,
            r".*_ankle_pitch_joint$": -0.363,
            r".*_elbow_joint$": 0.6,
            r"left_shoulder_roll_joint$": 0.2,
            r"left_shoulder_pitch_joint$": 0.2,
            r"right_shoulder_roll_joint$": -0.2,
            r"right_shoulder_pitch_joint$": 0.2,
        },
        actuator_groups=groups,
        keep_joint_keywords=("hip", "knee", "ankle") if legs_only else None,
        foot_geom_regex=r"^(left|right)_foot[1-7]_collision$",
        foot_body_regex=r"^(left|right)_ankle_roll_link$",
        root_body_name="pelvis",
        use_torque_actuators=True,
        enable_self_collision=enable_self_collision,
        control_dt=0.02,
        sim_dt=0.005,
        solver_iterations=8,
        solver_ls_iterations=16,
    )


def unitree_g1_23dof_cfg(
    xml_path: Optional[str] = None,
    legs_only: bool = False,
    enable_self_collision: bool = False,
    use_fixstand_default_pose: bool = True,
) -> RobotAssetCfg:
    """Unitree G1 23-DoF EDU Humanoid (exact official g1_23dof.xml mass/inertia & deploy.yaml PD contract).

    23 actuated joints: 12 leg DoFs + 1 waist_yaw + 10 arm DoFs (2 x [shoulder pitch/roll/yaw, elbow, wrist_roll]).
    Default standing pose matches unitree_rl_mjlab C++ FixStand FSM for seamless real-hardware transition.
    """
    path = resolve_asset_xml(
        [
            "unitree_g1/xmls/g1_23dof.xml",
            "unitree_g1/g1_23dof.xml",
            "unitree_g1_23dof/g1_23dof.xml",
            "robots/unitree_g1/xmls/g1_23dof.xml",
        ],
        explicit_path=xml_path,
    )

    arm_5020 = _two_stage_reflected_inertia((0.139e-4, 0.017e-4, 0.169e-4), (1.0, 1.0 + 46.0 / 18.0, 1.0 + 56.0 / 16.0))
    arm_7520_14 = _two_stage_reflected_inertia((0.489e-4, 0.098e-4, 0.533e-4), (1.0, 4.5, 1.0 + 48.0 / 22.0))
    arm_7520_22 = _two_stage_reflected_inertia((0.489e-4, 0.109e-4, 0.738e-4), (1.0, 4.5, 5.0))

    omega = 10.0 * 2.0 * math.pi
    zeta = 2.0

    def _pd(arm: float) -> Tuple[float, float]:
        return arm * omega ** 2, 2.0 * zeta * arm * omega

    kp_5020, kd_5020 = _pd(arm_5020)
    kp_7514, kd_7514 = _pd(arm_7520_14)
    kp_7522, kd_7522 = _pd(arm_7520_22)

    groups = (
        ActuatorGroupCfg(
            name="g1_7520_14",
            joint_regexes=(r".*_hip_pitch_joint$", r".*_hip_yaw_joint$", r"^waist_yaw_joint$"),
            stiffness=kp_7514,
            damping=kd_7514,
            effort_limit=88.0,
            velocity_limit=32.0,
            armature=arm_7520_14,
        ),
        ActuatorGroupCfg(
            name="g1_7520_22",
            joint_regexes=(r".*_hip_roll_joint$", r".*_knee_joint$"),
            stiffness=kp_7522,
            damping=kd_7522,
            effort_limit=139.0,
            velocity_limit=20.0,
            armature=arm_7520_22,
        ),
        ActuatorGroupCfg(
            name="g1_ankle_parallel",
            joint_regexes=(r".*_ankle_pitch_joint$", r".*_ankle_roll_joint$"),
            stiffness=kp_5020 * 2.0,
            damping=kd_5020 * 2.0,
            effort_limit=50.0,
            velocity_limit=37.0,
            armature=arm_5020 * 2.0,
        ),
        ActuatorGroupCfg(
            name="g1_5020_arms",
            joint_regexes=(
                r".*_shoulder_pitch_joint$",
                r".*_shoulder_roll_joint$",
                r".*_shoulder_yaw_joint$",
                r".*_elbow_joint$",
                r".*_wrist_roll_joint$",
            ),
            stiffness=kp_5020,
            damping=kd_5020,
            effort_limit=25.0,
            velocity_limit=37.0,
            armature=arm_5020,
        ),
    )

    if use_fixstand_default_pose:
        init_joints = {
            r".*_hip_pitch_joint$": -0.10,
            r".*_knee_joint$": 0.30,
            r".*_ankle_pitch_joint$": -0.20,
            r"left_shoulder_pitch_joint$": 0.35,
            r"right_shoulder_pitch_joint$": 0.35,
            r"left_shoulder_roll_joint$": 0.18,
            r"right_shoulder_roll_joint$": -0.18,
            r".*_elbow_joint$": 0.87,
        }
        init_z = 0.78
    else:
        init_joints = {
            r".*_hip_pitch_joint$": -0.312,
            r".*_knee_joint$": 0.669,
            r".*_ankle_pitch_joint$": -0.363,
            r".*_elbow_joint$": 0.6,
            r"left_shoulder_roll_joint$": 0.2,
            r"left_shoulder_pitch_joint$": 0.2,
            r"right_shoulder_roll_joint$": -0.2,
            r"right_shoulder_pitch_joint$": 0.2,
        }
        init_z = 0.76

    return RobotAssetCfg(
        name="unitree_g1_23dof_legs" if legs_only else "unitree_g1_23dof",
        xml_path=path,
        floating_base=True,
        init_root_pos=(0.0, 0.0, init_z),
        init_joint_pos_regex=init_joints,
        actuator_groups=groups,
        keep_joint_keywords=("hip", "knee", "ankle") if legs_only else None,
        foot_geom_regex=r"^(left|right)_foot[1-7]_collision$",
        foot_body_regex=r"^(left|right)_ankle_roll_link$",
        root_body_name="pelvis",
        use_torque_actuators=True,
        enable_self_collision=enable_self_collision,
        control_dt=0.02,
        sim_dt=0.005,
        solver_iterations=8,
        solver_ls_iterations=16,
    )


def _casbot02_base_actuator_groups(*, include_wrists: bool = False, include_head: bool = False) -> Tuple[ActuatorGroupCfg, ...]:
    """Verified CASBOT 02 hardware PD gains & torque limits (matching casbot_base_mjlab/robots.py)."""
    groups: List[ActuatorGroupCfg] = [
        ActuatorGroupCfg(
            name="casbot_pelvic_pitch",
            joint_regexes=(r".*_leg_pelvic_pitch_joint$",),
            stiffness=286.0,
            damping=8.0,
            effort_limit=150.0,
            velocity_limit=25.0,
            armature=0.025,
        ),
        ActuatorGroupCfg(
            name="casbot_pelvic_roll",
            joint_regexes=(r".*_leg_pelvic_roll_joint$",),
            stiffness=284.0,
            damping=8.0,
            effort_limit=150.0,
            velocity_limit=25.0,
            armature=0.025,
        ),
        ActuatorGroupCfg(
            name="casbot_pelvic_yaw",
            joint_regexes=(r".*_leg_pelvic_yaw_joint$",),
            stiffness=180.0,
            damping=6.0,
            effort_limit=70.0,
            velocity_limit=25.0,
            armature=0.015,
        ),
        ActuatorGroupCfg(
            name="casbot_knee",
            joint_regexes=(r".*_leg_knee_pitch_joint$",),
            stiffness=490.0,
            damping=10.0,
            effort_limit=150.0,
            velocity_limit=25.0,
            armature=0.030,
        ),
        ActuatorGroupCfg(
            name="casbot_ankle_and_waist",
            joint_regexes=(r".*_leg_ankle_pitch_joint$", r".*_leg_ankle_roll_joint$", r"^waist_yaw_joint$"),
            stiffness=150.0,
            damping=6.0,
            effort_limit=70.0,
            velocity_limit=25.0,
            armature=0.012,
        ),
        ActuatorGroupCfg(
            name="casbot_shoulder_pitch",
            joint_regexes=(r".*_shoulder_pitch_joint$",),
            stiffness=131.0,
            damping=8.0,
            effort_limit=75.0,
            velocity_limit=25.0,
            armature=0.010,
        ),
        ActuatorGroupCfg(
            name="casbot_shoulder_roll",
            joint_regexes=(r".*_shoulder_roll_joint$",),
            stiffness=134.0,
            damping=8.0,
            effort_limit=75.0,
            velocity_limit=25.0,
            armature=0.010,
        ),
        ActuatorGroupCfg(
            name="casbot_shoulder_yaw",
            joint_regexes=(r".*_shoulder_yaw_joint$",),
            stiffness=97.0,
            damping=6.0,
            effort_limit=36.0,
            velocity_limit=25.0,
            armature=0.008,
        ),
        ActuatorGroupCfg(
            name="casbot_elbow",
            joint_regexes=(r".*_elbow_pitch_joint$",),
            stiffness=150.0,
            damping=10.0,
            effort_limit=75.0,
            velocity_limit=25.0,
            armature=0.010,
        ),
    ]
    if include_wrists:
        groups.append(
            ActuatorGroupCfg(
                name="casbot_wrists",
                joint_regexes=(r".*_wrist_yaw_joint$", r".*_wrist_pitch_joint$", r".*_wrist_roll_joint$"),
                stiffness=40.0,
                damping=2.0,
                effort_limit=36.0,
                velocity_limit=25.0,
                armature=0.005,
            )
        )
    if include_head:
        groups.append(
            ActuatorGroupCfg(
                name="casbot_head",
                joint_regexes=(r"^head_yaw_joint$", r"^head_pitch_joint$"),
                stiffness=40.0,
                damping=2.0,
                effort_limit=15.0,
                velocity_limit=20.0,
                armature=0.004,
            )
        )
    return tuple(groups)


_CASBOT02_DEFAULT_JOINTS: Dict[str, float] = {
    r".*_leg_pelvic_pitch_joint$": -0.245,
    r".*_leg_knee_pitch_joint$": 0.42,
    r".*_leg_ankle_pitch_joint$": -0.20,
    r".*_shoulder_pitch_joint$": -0.175,
    r"^left_shoulder_yaw_joint$": 0.36,
    r"^right_shoulder_yaw_joint$": -0.36,
}


def casbot02_23dof_cfg(
    xml_path: Optional[str] = None,
    *,
    include_head_joints: bool = False,
    enable_self_collision: bool = False,
) -> RobotAssetCfg:
    """Casbot 02 23-DoF Humanoid (ENCOS 21-DoF serial body XML or 23-DoF with head joints)."""
    path = resolve_asset_xml(
        [
            "casbot_02/xml/CASBOT02_ENCOS_5dof_skeleton_20250904.xml",
            "casbot_02/casbot02_23dof.xml",
            "casbot_02/xml/casbot02_23dof.xml",
        ],
        explicit_path=xml_path,
    )
    return RobotAssetCfg(
        name="casbot02_23dof",
        xml_path=path,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.90),
        init_joint_pos_regex=dict(_CASBOT02_DEFAULT_JOINTS),
        actuator_groups=_casbot02_base_actuator_groups(include_wrists=False, include_head=include_head_joints),
        foot_geom_regex=r"^(left|right)_leg_ankle_roll_link$",
        foot_body_regex=r"^(left|right)_leg_ankle_roll_link$",
        root_body_name="base_link",
        use_torque_actuators=True,
        enable_self_collision=enable_self_collision,
        control_dt=0.02,
        sim_dt=0.005,
        solver_iterations=8,
        solver_ls_iterations=16,
    )


def casbot02_27dof_cfg(
    xml_path: Optional[str] = None,
    *,
    enable_self_collision: bool = False,
) -> RobotAssetCfg:
    """Casbot 02 27-DoF Full-Body Humanoid (12 legs + 1 waist_yaw + 14 arms incl. 3-DoF wrists)."""
    path = resolve_asset_xml(
        [
            "casbot_02_27dof/casbot02_27dof.xml",
            "casbot_02/xml/casbot02_27dof.xml",
            "casbot02_27dof/casbot02_27dof.xml",
        ],
        explicit_path=xml_path,
    )
    return RobotAssetCfg(
        name="casbot02_27dof",
        xml_path=path,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.90),
        init_joint_pos_regex=dict(_CASBOT02_DEFAULT_JOINTS),
        actuator_groups=_casbot02_base_actuator_groups(include_wrists=True, include_head=False),
        foot_geom_regex=r"^(left|right)_ankle_roll_sphere_[1-5]_link$",
        foot_body_regex=r"^(left|right)_ankle_roll_sphere_[1-5]_link$",
        root_body_name="base_link",
        use_torque_actuators=True,
        enable_self_collision=enable_self_collision,
        control_dt=0.02,
        sim_dt=0.005,
        solver_iterations=8,
        solver_ls_iterations=16,
    )


def custom_mjcf_robot_cfg(
    name: str,
    xml_path: Optional[str] = None,
    *,
    xml_string: Optional[str] = None,
    floating_base: bool = True,
    init_root_pos: Tuple[float, float, float] = (0.0, 0.0, 0.78),
    init_joint_pos_regex: Optional[Dict[str, float]] = None,
    actuator_groups: Sequence[ActuatorGroupCfg] = (),
    default_stiffness: float = 60.0,
    default_damping: float = 3.0,
    default_effort_limit: float = 80.0,
    default_velocity_limit: float = 25.0,
    default_armature: float = 0.01,
    default_action_scale: Optional[float] = None,
    keep_joint_keywords: Optional[Tuple[str, ...]] = None,
    foot_geom_regex: str = "",
    foot_body_regex: str = "",
    root_body_name: str = "",
    actuator_mode: Literal["torque_pd", "position_servo", "direct_force"] = "torque_pd",
    enable_self_collision: bool = False,
    control_dt: float = 0.02,
    sim_dt: float = 0.005,
) -> RobotAssetCfg:
    """Zero-boilerplate RobotAssetCfg builder for arbitrary custom MJCF robots (e.g. Casbot 02, SO-101, H1)."""
    if xml_path is None and xml_string is None:
        raise ValueError(f"custom_mjcf_robot_cfg('{name}') requires xml_path or xml_string.")
    groups = tuple(actuator_groups)
    if not groups:
        groups = (
            ActuatorGroupCfg(
                name="all_joints_default",
                joint_regexes=(r".+",),
                stiffness=float(default_stiffness),
                damping=float(default_damping),
                effort_limit=float(default_effort_limit),
                velocity_limit=float(default_velocity_limit),
                armature=float(default_armature),
                action_scale=default_action_scale,
            ),
        )
    return RobotAssetCfg(
        name=str(name),
        xml_path=str(xml_path) if xml_path is not None else None,
        xml_string=xml_string,
        floating_base=bool(floating_base),
        init_root_pos=tuple(float(v) for v in init_root_pos),  # type: ignore[arg-type]
        init_joint_pos_regex=dict(init_joint_pos_regex or {}),
        actuator_groups=groups,
        keep_joint_keywords=keep_joint_keywords,
        foot_geom_regex=str(foot_geom_regex),
        foot_body_regex=str(foot_body_regex),
        root_body_name=str(root_body_name),
        use_torque_actuators=(actuator_mode == "torque_pd"),
        actuator_mode=actuator_mode,
        enable_self_collision=bool(enable_self_collision),
        control_dt=float(control_dt),
        sim_dt=float(sim_dt),
    )


def unitree_g1_21dof_cfg(
    xml_path: Optional[str] = None,
    enable_self_collision: bool = False,
) -> RobotAssetCfg:
    """Unitree G1 21-DoF Humanoid (exact RMG / ShadowMimic actuator & nominal pose spec)."""
    path = resolve_asset_xml(
        [
            "unitree_g1_23dof/g1_21dof.xml",
            "unitree_g1/g1_21dof.xml",
        ],
        explicit_path=xml_path,
    )
    groups = (
        ActuatorGroupCfg(
            name="g1_7520_14",
            joint_regexes=(r".*_hip_pitch_joint$", r".*_hip_yaw_joint$", r"^waist_yaw_joint$"),
            stiffness=40.179238,
            damping=2.557890,
            effort_limit=88.0,
            velocity_limit=32.0,
            armature=0.010177520,
        ),
        ActuatorGroupCfg(
            name="g1_7520_22",
            joint_regexes=(r".*_hip_roll_joint$", r".*_knee_joint$"),
            stiffness=99.098428,
            damping=6.308802,
            effort_limit=139.0,
            velocity_limit=20.0,
            armature=0.025101925,
        ),
        ActuatorGroupCfg(
            name="g1_ankle_parallel",
            joint_regexes=(r".*_ankle_pitch_joint$", r".*_ankle_roll_joint$"),
            stiffness=28.501246,
            damping=1.814446,
            effort_limit=50.0,
            velocity_limit=37.0,
            armature=0.007219450,
        ),
        ActuatorGroupCfg(
            name="g1_5020_arms",
            joint_regexes=(
                r".*_shoulder_pitch_joint$",
                r".*_shoulder_roll_joint$",
                r".*_shoulder_yaw_joint$",
                r".*_elbow_joint$",
            ),
            stiffness=14.250623,
            damping=0.907223,
            effort_limit=25.0,
            velocity_limit=37.0,
            armature=0.003609725,
        ),
    )
    return RobotAssetCfg(
        name="unitree_g1_21dof",
        xml_path=path,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.76),
        init_joint_pos_regex={
            r".*_hip_pitch_joint$": -0.312,
            r".*_knee_joint$": 0.669,
            r".*_ankle_pitch_joint$": -0.363,
            r".*_elbow_joint$": 0.87,
        },
        actuator_groups=groups,
        keep_joint_keywords=None,
        foot_geom_regex=r"^(left|right)_foot.*$",
        foot_body_regex=r"^(left|right)_ankle_roll_link$",
        root_body_name="pelvis",
        use_torque_actuators=True,
        enable_self_collision=enable_self_collision,
        control_dt=0.02,
        sim_dt=0.005,
        solver_iterations=8,
        solver_ls_iterations=16,
    )


def franka_panda_cfg(
    xml_path: Optional[str] = None,
    enable_self_collision: bool = False,
) -> RobotAssetCfg:
    """Franka Emika Panda 7-DoF arm + 2-finger parallel gripper (fixed-base tabletop manipulation)."""
    path = resolve_asset_xml(
        [
            "franka_emika_panda/panda_no_tendon.xml",
            "franka_emika_panda/panda.xml",
        ],
        explicit_path=xml_path,
    )
    groups = (
        ActuatorGroupCfg(
            name="panda_shoulder",
            joint_regexes=(r"^joint[1-4]$",),
            stiffness=80.0,
            damping=8.0,
            effort_limit=87.0,
            velocity_limit=2.175,
            armature=0.1,
            action_scale=0.5,
        ),
        ActuatorGroupCfg(
            name="panda_forearm",
            joint_regexes=(r"^joint[5-7]$",),
            stiffness=40.0,
            damping=4.0,
            effort_limit=12.0,
            velocity_limit=2.61,
            armature=0.05,
            action_scale=0.5,
        ),
        ActuatorGroupCfg(
            name="panda_gripper",
            joint_regexes=(r"^finger_joint[1-2]$",),
            stiffness=200.0,
            damping=10.0,
            effort_limit=40.0,
            velocity_limit=0.2,
            armature=0.01,
            action_scale=0.04,
        ),
    )
    return RobotAssetCfg(
        name="franka_panda",
        xml_path=path,
        floating_base=False,
        init_root_pos=(0.0, 0.0, 0.0),
        init_joint_pos_regex={
            r"^joint1$": 0.0,
            r"^joint2$": -0.569,
            r"^joint3$": 0.0,
            r"^joint4$": -2.810,
            r"^joint5$": 0.0,
            r"^joint6$": 3.037,
            r"^joint7$": 0.741,
            r"^finger_joint1$": 0.04,
            r"^finger_joint2$": 0.04,
        },
        actuator_groups=groups,
        keep_joint_keywords=None,
        foot_geom_regex="",
        foot_body_regex="",
        root_body_name="link0",
        use_torque_actuators=True,
        enable_self_collision=enable_self_collision,
        control_dt=0.02,
        sim_dt=0.005,
        solver_iterations=8,
        solver_ls_iterations=16,
    )


# ---------------------------------------------------------------------------
# Spec Compiler: Injects actuators, armatures, collision hygiene & defaults
# ---------------------------------------------------------------------------

@dataclass
class CompiledRobotMetadata:
    """Extracted indexing & motor arrays after compiling a RobotAssetCfg."""

    robot_name: str
    floating_base: bool
    root_body_id: int
    root_qpos_adr: int               # Starting index of robot freejoint in qpos (0 if fixed-base)
    root_qvel_adr: int               # Starting index of robot freejoint in qvel (0 if fixed-base)
    actuator_mode: Literal["torque_pd", "position_servo", "direct_force"]
    joint_names: List[str]           # Actuated joint names in actuator order
    joint_qpos_ids: np.ndarray       # [nu] index in qpos
    joint_qvel_ids: np.ndarray       # [nu] index in qvel
    all_dof_qpos_ids: np.ndarray     # [ndof_nonfree] all hinge/slide joints
    all_dof_qvel_ids: np.ndarray     # [ndof_nonfree]
    default_qpos: np.ndarray         # [nq]
    default_joint_pos: np.ndarray    # [nu]
    kp: np.ndarray                   # [nu]
    kd: np.ndarray                   # [nu]
    effort_limit: np.ndarray         # [nu]
    velocity_limit: np.ndarray       # [nu]
    action_scale: np.ndarray         # [nu]
    foot_geom_ids: List[int]
    foot_body_ids: List[int]


def _match_actuator_group(jname: str, groups: Sequence[ActuatorGroupCfg]) -> Optional[ActuatorGroupCfg]:
    for grp in groups:
        for pat in grp.joint_regexes:
            if re.search(pat, jname):
                return grp
    return None


def build_robot_spec(cfg: RobotAssetCfg) -> mujoco.MjSpec:
    """Build a MuJoCo MjSpec from a standalone RobotAssetCfg without touching mjlab."""
    if cfg.xml_string is not None:
        spec = mujoco.MjSpec.from_string(cfg.xml_string)
    elif cfg.xml_path is not None:
        spec = mujoco.MjSpec.from_file(cfg.xml_path)
    else:
        raise ValueError(f"RobotAssetCfg({cfg.name}) must specify xml_path or xml_string.")

    spec.option.timestep = cfg.sim_dt
    spec.option.iterations = cfg.solver_iterations
    spec.option.ls_iterations = cfg.solver_ls_iterations
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    # Clear any pre-existing actuators so Lagrange controls actuator ordering deterministically
    for a in list(spec.actuators):
        spec.delete(a)

    # Remove pre-existing world-owned floor/ground planes on floating-base XMLs (Lagrange owns terrain)
    if cfg.floating_base:
        for g in list(spec.worldbody.geoms):
            if (g.name or "").lower() in ("floor", "ground") and g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                spec.delete(g)

    # Optionally weld joints outside keep_joint_keywords (drop stale keyframes whose qpos/ctrl dims change)
    if cfg.keep_joint_keywords is not None:
        for k in list(spec.keys):
            spec.delete(k)
        for b in spec.bodies:
            for j in list(b.joints):
                if j.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                    if not any(k in j.name for k in cfg.keep_joint_keywords):
                        spec.delete(j)

    mode = cfg.resolved_actuator_mode()

    # Apply armature and attach actuators matching cfg.actuator_groups
    for b in spec.bodies:
        for j in b.joints:
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            grp = _match_actuator_group(j.name, cfg.actuator_groups)
            if grp is None:
                continue
            if j.type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                raise ValueError(
                    f"Actuator group '{grp.name}' matched non-scalar joint '{j.name}' (type={j.type}). "
                    "Only hinge and slide joints are supported by scalar actuators."
                )
            j.armature = grp.armature
            act = spec.add_actuator()
            act.name = f"act_{j.name}"
            act.target = j.name
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            if mode in ("torque_pd", "direct_force"):
                # Direct torque/force actuator: GPU Sim2RealActuatorBank computes PD + delay + torque-speed envelope
                act.dyntype = mujoco.mjtDyn.mjDYN_NONE
                act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                act.biastype = mujoco.mjtBias.mjBIAS_NONE
                act.gainprm[0] = 1.0
                act.ctrlrange = [-grp.effort_limit, grp.effort_limit]
                act.ctrllimited = True
            else:
                # Built-in MuJoCo position servo (ctrl is desired joint angle/pos, force clamped to effort_limit)
                act.dyntype = mujoco.mjtDyn.mjDYN_NONE
                act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                act.gainprm[0] = grp.stiffness
                act.biasprm[1] = -grp.stiffness
                act.biasprm[2] = -grp.damping
                act.forcerange = [-grp.effort_limit, grp.effort_limit]
                act.forcelimited = True
                jrange = getattr(j, "range", None)
                if jrange is not None and len(jrange) == 2 and jrange[1] > jrange[0]:
                    act.ctrlrange = [float(jrange[0]), float(jrange[1])]
                else:
                    act.ctrlrange = [-math.pi, math.pi]
                act.ctrllimited = True

    # Configure collision hygiene on ALL robot collision geoms (including unnamed XML geoms!)
    if cfg.floating_base:
        foot_re = re.compile(cfg.foot_geom_regex) if cfg.foot_geom_regex else None
        for b in spec.bodies:
            bname = b.name or ""
            for g in b.geoms:
                gname = g.name or ""
                is_foot = bool(foot_re and gname and foot_re.search(gname))
                is_unnamed_col = (not gname) and (g.contype != 0 or g.conaffinity != 0)
                is_named_col = bool(gname) and ("_collision" in gname or (g.contype != 0 or g.conaffinity != 0))
                if is_foot:
                    g.condim = 3
                    g.priority = 1
                    g.friction = [0.8, 0.005, 0.0001]
                    if not cfg.enable_self_collision:
                        g.contype = 0
                        g.conaffinity = 1
                elif is_unnamed_col or is_named_col:
                    # Skip pure visual geoms (contype==0 & conaffinity==0 & no _collision suffix)
                    if (g.contype != 0 or g.conaffinity != 0) or ("_collision" in gname):
                        g.condim = 1
                        if not cfg.enable_self_collision:
                            g.contype = 0
                            g.conaffinity = 1

    return spec


def extract_robot_metadata(
    mjm: mujoco.MjModel,
    cfg: RobotAssetCfg,
) -> CompiledRobotMetadata:
    """Extract actuator/joint indices, default pose, and motor arrays from a compiled MjModel."""
    joint_names: List[str] = []
    joint_qpos_ids: List[int] = []
    joint_qvel_ids: List[int] = []
    kp_list: List[float] = []
    kd_list: List[float] = []
    eff_list: List[float] = []
    vel_list: List[float] = []
    scale_list: List[float] = []

    for aid in range(mjm.nu):
        jid = int(mjm.actuator_trnid[aid, 0])
        jname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"j{jid}"
        grp = _match_actuator_group(jname, cfg.actuator_groups)
        assert grp is not None, f"Actuator target {jname} did not match any ActuatorGroupCfg"
        joint_names.append(jname)
        joint_qpos_ids.append(int(mjm.jnt_qposadr[jid]))
        joint_qvel_ids.append(int(mjm.jnt_dofadr[jid]))
        kp_list.append(float(grp.stiffness))
        kd_list.append(float(grp.damping))
        eff_list.append(float(grp.effort_limit))
        vel_list.append(float(grp.velocity_limit))
        scale_list.append(grp.resolved_action_scale())

    # Locate robot root body & actual freejoint qpos/qvel address (never hardcode 0..7)
    root_body_id = 1
    if cfg.root_body_name:
        bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, cfg.root_body_name)
        if bid >= 0:
            root_body_id = int(bid)

    root_qpos_adr = 0
    root_qvel_adr = 0
    if cfg.floating_base:
        found_root_free = False
        for jid in range(mjm.njnt):
            if int(mjm.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE) and int(mjm.jnt_bodyid[jid]) == root_body_id:
                root_qpos_adr = int(mjm.jnt_qposadr[jid])
                root_qvel_adr = int(mjm.jnt_dofadr[jid])
                found_root_free = True
                break
        if not found_root_free:
            # Fallback to first non-prop freejoint
            for jid in range(mjm.njnt):
                jname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
                if int(mjm.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE) and not jname.startswith(("tier1_", "tier2_", "cart_")):
                    root_qpos_adr = int(mjm.jnt_qposadr[jid])
                    root_qvel_adr = int(mjm.jnt_dofadr[jid])
                    found_root_free = True
                    break
        if not found_root_free:
            raise ValueError(f"Floating-base robot '{cfg.name}' has no freejoint attached to root body {root_body_id}.")

    # All robot non-free scalar joints (excludes tier1/tier2 & custom SceneSpec prop joints)
    _PROP_PREFIXES = ("tier1_", "tier2_", "cart_", "scene_obj_", "scene_art_")
    all_dof_qpos: List[int] = []
    all_dof_qvel: List[int] = []
    for jid in range(mjm.njnt):
        jtype = int(mjm.jnt_type[jid])
        if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        jname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jname.startswith(_PROP_PREFIXES):
            continue
        if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(
                f"Unsupported non-scalar joint '{jname}' (type={jtype}) on robot '{cfg.name}'. "
                "Only free, hinge, and slide joints are supported."
            )
        all_dof_qpos.append(int(mjm.jnt_qposadr[jid]))
        all_dof_qvel.append(int(mjm.jnt_dofadr[jid]))

    # Default qpos starts from compiled mjm.qpos0 so untouched joints & extra freejoints keep valid unit quats!
    default_qpos = np.array(mjm.qpos0, dtype=np.float32, copy=True)
    if cfg.floating_base:
        default_qpos[root_qpos_adr : root_qpos_adr + 3] = cfg.init_root_pos
        q_wxyz = np.asarray(cfg.init_root_quat_wxyz, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_wxyz))
        if q_norm < 1e-6:
            raise ValueError(f"init_root_quat_wxyz has zero norm: {cfg.init_root_quat_wxyz}")
        default_qpos[root_qpos_adr + 3 : root_qpos_adr + 7] = q_wxyz / q_norm
    for jid in range(mjm.njnt):
        if int(mjm.jnt_type[jid]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        jname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jname.startswith(_PROP_PREFIXES):
            continue
        for pat, val in cfg.init_joint_pos_regex.items():
            if re.search(pat, jname):
                default_qpos[int(mjm.jnt_qposadr[jid])] = float(val)
                break

    default_joint_pos = default_qpos[np.array(joint_qpos_ids, dtype=np.int64)]

    foot_geom_ids: List[int] = []
    if cfg.foot_geom_regex:
        fre = re.compile(cfg.foot_geom_regex)
        for gid in range(mjm.ngeom):
            gname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if fre.search(gname):
                foot_geom_ids.append(gid)
        if not foot_geom_ids:
            # Fallback: geoms belonging to foot_body_regex bodies with collision enabled
            if cfg.foot_body_regex:
                bre_fb = re.compile(cfg.foot_body_regex)
                for gid in range(mjm.ngeom):
                    bname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, int(mjm.geom_bodyid[gid])) or ""
                    if bre_fb.search(bname) and (mjm.geom_contype[gid] != 0 or mjm.geom_conaffinity[gid] != 0):
                        foot_geom_ids.append(gid)
        if not foot_geom_ids:
            raise ValueError(
                f"foot_geom_regex='{cfg.foot_geom_regex}' matched 0 geoms in robot '{cfg.name}'. "
                "Verify geom names in the MJCF XML or update foot_geom_regex."
            )

    foot_body_ids: List[int] = []
    if cfg.foot_body_regex:
        bre = re.compile(cfg.foot_body_regex)
        for bid in range(mjm.nbody):
            bname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bre.search(bname):
                foot_body_ids.append(bid)

    return CompiledRobotMetadata(
        robot_name=cfg.name,
        floating_base=cfg.floating_base,
        root_body_id=root_body_id,
        root_qpos_adr=root_qpos_adr,
        root_qvel_adr=root_qvel_adr,
        actuator_mode=cfg.resolved_actuator_mode(),
        joint_names=joint_names,
        joint_qpos_ids=np.array(joint_qpos_ids, dtype=np.int64),
        joint_qvel_ids=np.array(joint_qvel_ids, dtype=np.int64),
        all_dof_qpos_ids=np.array(all_dof_qpos, dtype=np.int64),
        all_dof_qvel_ids=np.array(all_dof_qvel, dtype=np.int64),
        default_qpos=default_qpos,
        default_joint_pos=default_joint_pos,
        kp=np.array(kp_list, dtype=np.float32),
        kd=np.array(kd_list, dtype=np.float32),
        effort_limit=np.array(eff_list, dtype=np.float32),
        velocity_limit=np.array(vel_list, dtype=np.float32),
        action_scale=np.array(scale_list, dtype=np.float32),
        foot_geom_ids=foot_geom_ids,
        foot_body_ids=foot_body_ids,
    )
