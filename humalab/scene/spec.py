"""Declarative 4-Class SceneSpec & Unified MjSpec Environment Factory for Lagrange.

Allows researchers to compose arbitrary robots, rigid objects (primitives or external MJCF
XMLs, static or movable), articulated props (drawers, doors, carts, or external MJCF XMLs
via MuJoCo's native `MjSpec.attach`), terrains, and onboard cameras WITHOUT editing
`humalab/core/sim_env.py`.

Core 4 classes:
  1. `RobotSpec`             — wraps any built-in or custom MJCF robot + actuator/sensor cfg
  2. `RigidObjectSpec`       — primitive or XML rigid body (movable free-joint or static obstacle)
  3. `ArticulatedObjectSpec` — XML or procedural `MjSpec` articulated prop (drawer/door/cart)
  4. `SceneSpec`             — combines robot, terrain, rigid objects, articulations, and cameras

Factories:
  - `build_scene_env(scene, ...)`                  -> single-bucket `HumaLabManagerEnv` (+ optional `VisionEnvWrapper`)
  - `build_heterogeneous_scene_env(scenes, ...)`   -> multi-bucket `HumaLabBucketedEnv` (+ optional Stage-1 AutoCal)
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np
import torch

from humalab.assets.robots import (
    ActuatorGroupCfg,
    RobotAssetCfg,
    cartpole_cfg,
    casbot02_23dof_cfg,
    casbot02_27dof_cfg,
    custom_mjcf_robot_cfg,
    franka_panda_cfg,
    unitree_g1_21dof_cfg,
    unitree_g1_23dof_cfg,
    unitree_g1_29dof_cfg,
    unitree_go1_cfg,
)
from humalab.contact.sensor import ContactSensorCfg
from humalab.core.actuators import ActuatorSim2RealCfg, ExternalPushCfg
from humalab.core.managers import (
    CommandManager,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from humalab.terrain import HeightfieldTerrainCfg


def _set_joint_damping(joint: Any, val: float) -> None:
    try:
        joint.damping = float(val)
    except TypeError:
        joint.damping = [float(val), 0.0, 0.0]


# ---------------------------------------------------------------------------
# 1. RobotSpec
# ---------------------------------------------------------------------------
@dataclass
class RobotSpec:
    """Declarative robot specification wrapping any built-in or custom MJCF embodiment."""

    robot: RobotAssetCfg
    actuator_sim2real: ActuatorSim2RealCfg = field(default_factory=ActuatorSim2RealCfg)
    contact_sensor: ContactSensorCfg = field(default_factory=ContactSensorCfg)
    push: ExternalPushCfg = field(default_factory=ExternalPushCfg)

    @classmethod
    def g1_23dof(
        cls,
        xml_path: Optional[str] = None,
        *,
        use_fixstand_default_pose: bool = True,
        enable_sim2real: bool = True,
        contact_sensor: Optional[ContactSensorCfg] = None,
        push: Optional[ExternalPushCfg] = None,
    ) -> "RobotSpec":
        return cls(
            robot=unitree_g1_23dof_cfg(
                xml_path=xml_path,
                use_fixstand_default_pose=use_fixstand_default_pose,
            ),
            actuator_sim2real=(
                ActuatorSim2RealCfg(
                    max_delay_steps=2,
                    kp_scale_range=(0.90, 1.10),
                    kd_scale_range=(0.90, 1.10),
                    joint_offset_range=(-0.015, 0.015),
                )
                if enable_sim2real
                else ActuatorSim2RealCfg()
            ),
            contact_sensor=contact_sensor or ContactSensorCfg(),
            push=push or ExternalPushCfg(enabled=enable_sim2real),
        )

    @classmethod
    def g1_29dof(
        cls,
        xml_path: Optional[str] = None,
        *,
        enable_sim2real: bool = True,
        contact_sensor: Optional[ContactSensorCfg] = None,
        push: Optional[ExternalPushCfg] = None,
    ) -> "RobotSpec":
        return cls(
            robot=unitree_g1_29dof_cfg(xml_path=xml_path),
            actuator_sim2real=(
                ActuatorSim2RealCfg(
                    max_delay_steps=1,
                    kp_scale_range=(0.90, 1.10),
                    kd_scale_range=(0.90, 1.10),
                )
                if enable_sim2real
                else ActuatorSim2RealCfg()
            ),
            contact_sensor=contact_sensor or ContactSensorCfg(),
            push=push or ExternalPushCfg(enabled=enable_sim2real),
        )

    @classmethod
    def g1_21dof(
        cls,
        xml_path: Optional[str] = None,
        *,
        enable_sim2real: bool = True,
    ) -> "RobotSpec":
        return cls(
            robot=unitree_g1_21dof_cfg(xml_path=xml_path),
            actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=1 if enable_sim2real else 0),
            push=ExternalPushCfg(enabled=enable_sim2real),
        )

    @classmethod
    def casbot02_23dof(
        cls,
        xml_path: Optional[str] = None,
        *,
        include_head_joints: bool = False,
        enable_sim2real: bool = True,
        contact_sensor: Optional[ContactSensorCfg] = None,
        push: Optional[ExternalPushCfg] = None,
    ) -> "RobotSpec":
        return cls(
            robot=casbot02_23dof_cfg(xml_path=xml_path, include_head_joints=include_head_joints),
            actuator_sim2real=(
                ActuatorSim2RealCfg(
                    max_delay_steps=2,
                    kp_scale_range=(0.90, 1.10),
                    kd_scale_range=(0.90, 1.10),
                    joint_offset_range=(-0.015, 0.015),
                )
                if enable_sim2real
                else ActuatorSim2RealCfg()
            ),
            contact_sensor=contact_sensor or ContactSensorCfg(enabled=True, contact_force_threshold=2.0),
            push=push or ExternalPushCfg(enabled=enable_sim2real),
        )

    @classmethod
    def casbot02_27dof(
        cls,
        xml_path: Optional[str] = None,
        *,
        enable_sim2real: bool = True,
        contact_sensor: Optional[ContactSensorCfg] = None,
        push: Optional[ExternalPushCfg] = None,
    ) -> "RobotSpec":
        return cls(
            robot=casbot02_27dof_cfg(xml_path=xml_path),
            actuator_sim2real=(
                ActuatorSim2RealCfg(
                    max_delay_steps=2,
                    kp_scale_range=(0.90, 1.10),
                    kd_scale_range=(0.90, 1.10),
                    joint_offset_range=(-0.015, 0.015),
                )
                if enable_sim2real
                else ActuatorSim2RealCfg()
            ),
            contact_sensor=contact_sensor or ContactSensorCfg(enabled=True, contact_force_threshold=2.0),
            push=push or ExternalPushCfg(enabled=enable_sim2real),
        )

    @classmethod
    def go1(
        cls,
        xml_path: Optional[str] = None,
        *,
        enable_sim2real: bool = True,
    ) -> "RobotSpec":
        return cls(
            robot=unitree_go1_cfg(xml_path=xml_path),
            actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=1 if enable_sim2real else 0),
            push=ExternalPushCfg(enabled=enable_sim2real),
        )

    @classmethod
    def franka(
        cls,
        xml_path: Optional[str] = None,
        *,
        enable_sim2real: bool = False,
    ) -> "RobotSpec":
        return cls(
            robot=franka_panda_cfg(xml_path=xml_path),
            actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=1 if enable_sim2real else 0),
            push=ExternalPushCfg(enabled=False),
        )

    @classmethod
    def cartpole(cls) -> "RobotSpec":
        return cls(
            robot=cartpole_cfg(),
            actuator_sim2real=ActuatorSim2RealCfg(direct_torque_mode=True),
            push=ExternalPushCfg(enabled=False),
        )

    @classmethod
    def from_mjcf(
        cls,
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
        default_armature: float = 0.01,
        keep_joint_keywords: Optional[Tuple[str, ...]] = None,
        foot_geom_regex: str = "",
        foot_body_regex: str = "",
        root_body_name: str = "",
        actuator_mode: Literal["torque_pd", "position_servo", "direct_force"] = "torque_pd",
        enable_sim2real: bool = False,
        contact_sensor: Optional[ContactSensorCfg] = None,
    ) -> "RobotSpec":
        """Load any external MJCF robot (e.g. Casbot 02, SO-101, H1) in one call."""
        return cls(
            robot=custom_mjcf_robot_cfg(
                name=name,
                xml_path=xml_path,
                xml_string=xml_string,
                floating_base=floating_base,
                init_root_pos=init_root_pos,
                init_joint_pos_regex=init_joint_pos_regex,
                actuator_groups=actuator_groups,
                default_stiffness=default_stiffness,
                default_damping=default_damping,
                default_effort_limit=default_effort_limit,
                default_armature=default_armature,
                keep_joint_keywords=keep_joint_keywords,
                foot_geom_regex=foot_geom_regex,
                foot_body_regex=foot_body_regex,
                root_body_name=root_body_name,
                actuator_mode=actuator_mode,
            ),
            actuator_sim2real=ActuatorSim2RealCfg(
                max_delay_steps=1 if enable_sim2real else 0,
                direct_torque_mode=(actuator_mode == "direct_force"),
            ),
            contact_sensor=contact_sensor or ContactSensorCfg(),
            push=ExternalPushCfg(enabled=False),
        )


# ---------------------------------------------------------------------------
# 2. RigidObjectSpec
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RigidObjectSpec:
    """Declarative rigid prop or static obstacle (primitive or external MJCF XML)."""

    name: str
    shape: Literal["box", "sphere", "cylinder", "capsule", "xml"] = "box"
    size: Tuple[float, ...] = (0.16, 0.16, 0.16)
    xml_path: Optional[str] = None
    xml_string: Optional[str] = None
    pos: Tuple[float, float, float] = (1.2, 0.0, 0.2)
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    pos_jitter_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass_kg: float = 2.0
    friction: Tuple[float, float, float] = (0.8, 0.005, 0.0001)
    rgba: Tuple[float, float, float, float] = (0.85, 0.55, 0.20, 1.0)
    is_static: bool = False
    place_on_terrain: bool = True
    contype: int = 1
    conaffinity: int = 1


# ---------------------------------------------------------------------------
# 3. ArticulatedObjectSpec
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArticulatedObjectSpec:
    """Declarative articulated prop attached via MuJoCo MjSpec.attach or builder hook."""

    name: str
    xml_path: Optional[str] = None
    xml_string: Optional[str] = None
    builder: Optional[Callable[[mujoco.MjSpec, str], None]] = None
    pos: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    init_joint_pos: Dict[str, float] = field(default_factory=dict)
    joint_pos_jitter: float = 0.0

    @classmethod
    def drawer(
        cls,
        name: str = "drawer",
        *,
        pos: Tuple[float, float, float] = (0.65, 0.0, 0.25),
        slide_range: Tuple[float, float] = (0.0, 0.22),
        damping: float = 1.5,
        init_open: float = 0.0,
    ) -> "ArticulatedObjectSpec":
        """Built-in articulated 1-DoF tabletop sliding drawer (zero external XML needed)."""
        lo, hi = float(slide_range[0]), float(slide_range[1])
        xml = f"""<mujoco model="{name}">
  <worldbody>
    <body name="cabinet" pos="0 0 0">
      <geom name="cabinet_box" type="box" size="0.16 0.18 0.12" pos="0.16 0 0" rgba="0.45 0.48 0.55 1" contype="1" conaffinity="1"/>
      <body name="tray" pos="0 0 0">
        <joint name="slide" type="slide" axis="-1 0 0" limited="true" range="{lo} {hi}" damping="{float(damping)}"/>
        <geom name="tray_front" type="box" size="0.015 0.14 0.09" pos="0 0 0" mass="0.8" rgba="0.25 0.60 0.85 1" contype="1" conaffinity="1"/>
        <geom name="tray_handle" type="capsule" fromto="-0.03 -0.05 0 -0.03 0.05 0" size="0.012" mass="0.1" rgba="0.92 0.78 0.22 1" contype="1" conaffinity="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
        return cls(
            name=name,
            xml_string=xml,
            pos=pos,
            init_joint_pos={"slide": float(init_open)},
        )

    @classmethod
    def hinged_door(
        cls,
        name: str = "door",
        *,
        pos: Tuple[float, float, float] = (1.1, 0.0, 0.0),
        width: float = 0.75,
        height: float = 1.40,
        hinge_range_rad: Tuple[float, float] = (0.0, 1.57),
        damping: float = 1.0,
        init_angle: float = 0.0,
    ) -> "ArticulatedObjectSpec":
        """Built-in 1-DoF hinged door obstacle."""
        lo, hi = float(hinge_range_rad[0]), float(hinge_range_rad[1])
        hw, hh = float(width) * 0.5, float(height) * 0.5
        xml = f"""<mujoco model="{name}">
  <worldbody>
    <body name="post" pos="0 {-hw:.4f} {hh:.4f}">
      <geom name="post_geom" type="box" size="0.04 0.04 {hh:.4f}" rgba="0.35 0.38 0.42 1" contype="1" conaffinity="1"/>
      <body name="panel" pos="0 0 0">
        <joint name="hinge" type="hinge" axis="0 0 1" limited="true" range="{lo} {hi}" damping="{float(damping)}"/>
        <geom name="panel_geom" type="box" size="0.025 {hw:.4f} {hh:.4f}" pos="0 {hw:.4f} 0" mass="4.5" rgba="0.72 0.52 0.32 1" contype="1" conaffinity="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
        return cls(
            name=name,
            xml_string=xml,
            pos=pos,
            init_joint_pos={"hinge": float(init_angle)},
        )

    @classmethod
    def push_cart(
        cls,
        name: str = "cart",
        *,
        pos: Tuple[float, float, float] = (1.0, 0.0, 0.45),
        mass_kg: float = 8.0,
        slide_damping: float = 2.0,
    ) -> "ArticulatedObjectSpec":
        """Built-in 2-DoF wheeled push-cart articulated prop."""
        xml = f"""<mujoco model="{name}">
  <worldbody>
    <body name="chassis" pos="0 0 0">
      <joint name="slide_x" type="slide" axis="1 0 0" damping="{float(slide_damping)}"/>
      <geom name="chassis_geom" type="box" size="0.22 0.30 0.35" mass="{float(mass_kg)}" rgba="0.25 0.65 0.55 1" contype="1" conaffinity="1"/>
      <body name="handle" pos="-0.25 0 0.35">
        <joint name="handle_hinge" type="hinge" axis="0 1 0" limited="true" range="-0.4 0.4" damping="0.5"/>
        <geom name="handle_bar" type="capsule" size="0.025 0.25" mass="0.8" rgba="0.9 0.85 0.25 1" contype="1" conaffinity="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
        return cls(
            name=name,
            xml_string=xml,
            pos=pos,
            init_joint_pos={"slide_x": 0.0, "handle_hinge": 0.0},
        )


# ---------------------------------------------------------------------------
# 4. SceneSpec
# ---------------------------------------------------------------------------
@dataclass
class SceneSpec:
    """Complete declarative scene specification (Robot + Terrain + Props + Optional Cameras)."""

    name: str
    robot: RobotSpec
    terrain: HeightfieldTerrainCfg = field(default_factory=HeightfieldTerrainCfg)
    rigid_objects: Tuple[RigidObjectSpec, ...] = ()
    articulations: Tuple[ArticulatedObjectSpec, ...] = ()
    cameras: Tuple[Any, ...] = ()
    camera_noise: Optional[Any] = None
    episode_length_s: float = 10.0
    nacon_per_world: int = 64
    njmax_per_world: int = 256
    naconmax_override: Optional[int] = None
    spec_modifier: Optional[Callable[[mujoco.MjSpec], None]] = None
    contact_sensor_override: Optional[ContactSensorCfg] = None
    use_fused_control_graph: bool = True


# ---------------------------------------------------------------------------
# Compiled Object Handle & MjSpec Injection
# ---------------------------------------------------------------------------
@dataclass
class SceneObjectHandle:
    """Resolved indices for a custom rigid object or articulated prop inside compiled MjModel."""

    name: str
    kind: Literal["rigid", "articulation"]
    prefix: str
    body_id: int
    is_static: bool = False
    qpos_start: Optional[int] = None
    qpos_len: int = 0
    qvel_start: Optional[int] = None
    qvel_len: int = 0
    joint_names: Tuple[str, ...] = ()
    joint_qpos_ids: Tuple[int, ...] = ()
    joint_qvel_ids: Tuple[int, ...] = ()
    init_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    init_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    pos_jitter_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    place_on_terrain: bool = False
    init_joint_pos: Dict[str, float] = field(default_factory=dict)
    joint_pos_jitter: float = 0.0
    half_extents_xy: Tuple[float, float] = (0.05, 0.05)


_GEOM_TYPE_MAP = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
}


def _geom_size_3(shape: str, size: Tuple[float, ...]) -> List[float]:
    if shape == "box":
        if len(size) == 1:
            return [float(size[0]), float(size[0]), float(size[0])]
        if len(size) == 3:
            return [float(size[0]), float(size[1]), float(size[2])]
        raise ValueError(f"Box size expects 1 or 3 floats, got {size}")
    if shape == "sphere":
        return [float(size[0]), 0.0, 0.0]
    if shape in ("cylinder", "capsule"):
        if len(size) < 2:
            raise ValueError(f"{shape} size expects (radius, half_length), got {size}")
        return [float(size[0]), float(size[1]), 0.0]
    return [0.1, 0.1, 0.1]


def _load_child_spec(xml_path: Optional[str], xml_string: Optional[str], name: str) -> mujoco.MjSpec:
    if xml_string is not None:
        child = mujoco.MjSpec.from_string(xml_string)
    elif xml_path is not None:
        child = mujoco.MjSpec.from_file(xml_path)
    else:
        raise ValueError(f"Spec '{name}' requires xml_path or xml_string.")
    # Strip prop actuators & keyframes so the robot's action space (mjm.nu) stays strictly invariant
    for a in list(child.actuators):
        child.delete(a)
    for k in list(child.keys):
        child.delete(k)
    return child


def inject_scene_objects_into_mjspec(
    spec: mujoco.MjSpec,
    rigid_objects: Sequence[RigidObjectSpec] = (),
    articulations: Sequence[ArticulatedObjectSpec] = (),
    spec_modifier: Optional[Callable[[mujoco.MjSpec], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Inject arbitrary RigidObjectSpec & ArticulatedObjectSpec entries directly into a MuJoCo MjSpec.

    Returns metadata recipes keyed by object name for post-compile `resolve_scene_object_handles()`.
    """
    injected: Dict[str, Dict[str, Any]] = {}
    if rigid_objects or articulations or spec_modifier is not None:
        # Adding new bodies/DoFs invalidates any pre-existing robot XML keyframes
        for k in list(spec.keys):
            spec.delete(k)

    for obj in rigid_objects:
        if obj.name in injected:
            raise ValueError(f"Duplicate scene object name '{obj.name}'.")
        prefix = f"scene_obj_{obj.name}_"
        q_wxyz = np.asarray(obj.quat_wxyz, dtype=np.float64)
        q_norm = float(np.linalg.norm(q_wxyz))
        q_wxyz = (q_wxyz / q_norm) if q_norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])

        if obj.shape == "xml":
            child = _load_child_spec(obj.xml_path, obj.xml_string, obj.name)
            top_bodies = list(child.worldbody.bodies)
            if not top_bodies:
                raise ValueError(f"RigidObjectSpec('{obj.name}') XML must define at least one <body>.")
            root_b = top_bodies[0]
            if obj.is_static:
                for b in child.bodies:
                    for j in list(b.joints):
                        child.delete(j)
            else:
                has_free = any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in root_b.joints)
                if not has_free:
                    fj = root_b.add_joint()
                    fj.name = "free"
                    fj.type = mujoco.mjtJoint.mjJNT_FREE
            frame = spec.worldbody.add_frame(pos=list(obj.pos), quat=q_wxyz.tolist())
            spec.attach(child, prefix=prefix, frame=frame)
            body_name_hint = f"{prefix}{root_b.name}"
            hx, hy = (0.10, 0.10)
        else:
            b = spec.worldbody.add_body()
            b.name = f"{prefix}body"
            b.pos = [float(v) for v in obj.pos]
            b.quat = [float(v) for v in q_wxyz]
            if not obj.is_static:
                j = b.add_joint()
                j.name = f"{prefix}free"
                j.type = mujoco.mjtJoint.mjJNT_FREE
            g = b.add_geom()
            g.name = f"{prefix}geom"
            g.type = _GEOM_TYPE_MAP[obj.shape]
            sz = _geom_size_3(obj.shape, obj.size)
            g.size = sz
            if not obj.is_static:
                g.mass = float(obj.mass_kg)
            g.friction = [float(v) for v in obj.friction]
            g.rgba = [float(v) for v in obj.rgba]
            g.contype = int(obj.contype)
            g.conaffinity = int(obj.conaffinity)
            body_name_hint = b.name
            hx = sz[0]
            hy = sz[1] if obj.shape == "box" else sz[0]

        injected[obj.name] = {
            "kind": "rigid",
            "prefix": prefix,
            "body_name_hint": body_name_hint,
            "is_static": bool(obj.is_static),
            "init_pos": tuple(float(v) for v in obj.pos),
            "init_quat": tuple(float(v) for v in q_wxyz),
            "pos_jitter_xyz": tuple(float(v) for v in obj.pos_jitter_xyz),
            "place_on_terrain": bool(obj.place_on_terrain),
            "half_extents_xy": (float(hx), float(hy)),
        }

    for art in articulations:
        if art.name in injected:
            raise ValueError(f"Duplicate scene object name '{art.name}'.")
        prefix = f"scene_art_{art.name}_"
        q_wxyz = np.asarray(art.quat_wxyz, dtype=np.float64)
        q_norm = float(np.linalg.norm(q_wxyz))
        q_wxyz = (q_wxyz / q_norm) if q_norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])

        if art.builder is not None:
            art.builder(spec, prefix)
            body_name_hint = ""
        else:
            child = _load_child_spec(art.xml_path, art.xml_string, art.name)
            top_bodies = list(child.worldbody.bodies)
            body_name_hint = f"{prefix}{top_bodies[0].name}" if top_bodies else ""
            frame = spec.worldbody.add_frame(pos=list(art.pos), quat=q_wxyz.tolist())
            spec.attach(child, prefix=prefix, frame=frame)

        injected[art.name] = {
            "kind": "articulation",
            "prefix": prefix,
            "body_name_hint": body_name_hint,
            "is_static": False,
            "init_pos": tuple(float(v) for v in art.pos),
            "init_quat": tuple(float(v) for v in q_wxyz),
            "init_joint_pos": dict(art.init_joint_pos),
            "joint_pos_jitter": float(art.joint_pos_jitter),
        }

    if spec_modifier is not None:
        spec_modifier(spec)

    return injected


def resolve_scene_object_handles(
    mjm: mujoco.MjModel,
    injected_meta: Dict[str, Dict[str, Any]],
) -> Dict[str, SceneObjectHandle]:
    """Resolve compiled MjModel body/qpos/qvel indices for every injected SceneSpec object."""
    handles: Dict[str, SceneObjectHandle] = {}
    for name, meta in injected_meta.items():
        prefix = str(meta["prefix"])
        hint = str(meta.get("body_name_hint", ""))
        bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, hint) if hint else -1
        if bid < 0:
            for i in range(1, mjm.nbody):
                bname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, i) or ""
                if bname.startswith(prefix):
                    bid = i
                    break

        jnames: List[str] = []
        jq_ids: List[int] = []
        jv_ids: List[int] = []
        qpos_start: Optional[int] = None
        qpos_len = 0
        qvel_start: Optional[int] = None
        qvel_len = 0

        for jid in range(mjm.njnt):
            jname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            jbody = int(mjm.jnt_bodyid[jid])
            jbname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, jbody) or ""
            if not (jname.startswith(prefix) or jbname.startswith(prefix)):
                continue
            jtype = int(mjm.jnt_type[jid])
            qa = int(mjm.jnt_qposadr[jid])
            va = int(mjm.jnt_dofadr[jid])
            jnames.append(jname)
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                qpos_start = qa
                qpos_len = 7
                qvel_start = va
                qvel_len = 6
            elif jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                jq_ids.append(qa)
                jv_ids.append(va)
                if qpos_start is None:
                    qpos_start = qa
                    qvel_start = va
                qpos_len += 1
                qvel_len += 1

        handles[name] = SceneObjectHandle(
            name=name,
            kind=meta["kind"],
            prefix=prefix,
            body_id=int(bid),
            is_static=bool(meta.get("is_static", False)),
            qpos_start=qpos_start,
            qpos_len=qpos_len,
            qvel_start=qvel_start,
            qvel_len=qvel_len,
            joint_names=tuple(jnames),
            joint_qpos_ids=tuple(jq_ids),
            joint_qvel_ids=tuple(jv_ids),
            init_pos=tuple(meta.get("init_pos", (0.0, 0.0, 0.0))),
            init_quat=tuple(meta.get("init_quat", (1.0, 0.0, 0.0, 0.0))),
            pos_jitter_xyz=tuple(meta.get("pos_jitter_xyz", (0.0, 0.0, 0.0))),
            place_on_terrain=bool(meta.get("place_on_terrain", False)),
            init_joint_pos=dict(meta.get("init_joint_pos", {})),
            joint_pos_jitter=float(meta.get("joint_pos_jitter", 0.0)),
            half_extents_xy=tuple(meta.get("half_extents_xy", (0.05, 0.05))),
        )
    return handles


# ---------------------------------------------------------------------------
# Unified Scene Environment Factories
# ---------------------------------------------------------------------------
def _aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def build_scene_env(
    scene: SceneSpec,
    *,
    num_envs: int,
    obs_terms: Sequence[ObservationTermCfg],
    reward_terms: Sequence[RewardTermCfg],
    termination_terms: Sequence[TerminationTermCfg],
    command_manager: Optional[CommandManager] = None,
    event_terms: Sequence[EventTermCfg] = (),
    device: str = "cuda:0",
    seed: int = 42,
    torch_stream: Optional[torch.cuda.Stream] = None,
    attach_vision: bool = True,
    sync_log: bool = False,
) -> Any:
    """Build a ready-to-train `HumaLabManagerEnv` (or `VisionEnvWrapper`) from a `SceneSpec`."""
    from humalab.core.sim_env import HumaLabManagerEnv, ManagerEnvCfg

    cfg = ManagerEnvCfg(
        robot=scene.robot.robot,
        num_envs=int(num_envs),
        episode_length_s=float(scene.episode_length_s),
        terrain=scene.terrain,
        actuator_sim2real=scene.robot.actuator_sim2real,
        push=scene.robot.push,
        contact_sensor=scene.contact_sensor_override or scene.robot.contact_sensor,
        custom_rigid_objects=scene.rigid_objects,
        custom_articulations=scene.articulations,
        spec_modifier=scene.spec_modifier,
        nacon_per_world=int(scene.nacon_per_world),
        njmax_per_world=int(scene.njmax_per_world),
        naconmax_override=scene.naconmax_override,
        use_fused_control_graph=bool(scene.use_fused_control_graph),
        sync_log=bool(sync_log),
        device=str(device),
        seed=int(seed),
    )
    env = HumaLabManagerEnv(
        cfg=cfg,
        obs_terms=obs_terms,
        reward_terms=reward_terms,
        termination_terms=termination_terms,
        command_manager=command_manager,
        event_terms=event_terms,
        torch_stream=torch_stream,
    )
    if attach_vision and scene.cameras:
        from lagrange.sensors.multi_bucket_camera import VisionEnvWrapper

        cam_cfg = scene.cameras[0] if len(scene.cameras) == 1 else list(scene.cameras)
        return VisionEnvWrapper(env, camera_cfg=cam_cfg, noise_cfg=scene.camera_noise)
    return env


def build_heterogeneous_scene_env(
    scenes: Sequence[Tuple[SceneSpec, Union[float, int]]],
    *,
    num_envs: int,
    obs_terms: Sequence[ObservationTermCfg],
    reward_terms: Sequence[RewardTermCfg],
    termination_terms: Sequence[TerminationTermCfg],
    command_manager_factory: Optional[Callable[[int, SceneSpec], Optional[CommandManager]]] = None,
    event_terms: Sequence[EventTermCfg] = (),
    device: str = "cuda:0",
    seed: int = 42,
    auto_calibrate: bool = True,
    shuffle: bool = True,
    shared_stream: bool = False,
    attach_vision: bool = True,
    sync_log: bool = False,
) -> Any:
    """Compile arbitrary single-embodiment `SceneSpec` topologies into a multi-bucket GPU env.

    Args:
        scenes: Sequence of `(SceneSpec, weight_or_count)` pairs. If all values are `float`
            summing roughly to 1.0, allocates proportionally to `num_envs`; otherwise treats
            positive ints as explicit per-bucket env counts (sum must equal `num_envs`).
    """
    from humalab.contact.adaptive_budget import calibrate_bucket_contact_budget
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv

    if not scenes:
        raise ValueError("build_heterogeneous_scene_env requires at least one (SceneSpec, weight) pair.")

    weights = [w for _, w in scenes]
    all_int_counts = all(isinstance(w, int) and w > 0 for w in weights) and sum(int(w) for w in weights) == int(num_envs)
    counts: List[int] = []
    if all_int_counts:
        counts = [int(w) for w in weights]
    else:
        w_sum = float(sum(float(w) for w in weights))
        if w_sum <= 0.0:
            raise ValueError(f"Scene weights must be positive, got {weights}")
        rem = int(num_envs)
        for i, w in enumerate(weights):
            if i == len(weights) - 1:
                c = max(1, rem)
            else:
                c = max(1, int(round(int(num_envs) * (float(w) / w_sum))))
                c = min(c, rem - (len(weights) - 1 - i))
            counts.append(c)
            rem -= c

    total_n = sum(counts)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(total_n).tolist() if shuffle else list(range(total_n))

    calibrated_budgets: List[Tuple[int, int]] = []
    use_gpu_cal = auto_calibrate and str(device).startswith("cuda") and torch.cuda.is_available()
    for b_i, ((sc, _), n_b) in enumerate(zip(scenes, counts)):
        pw, nj = int(sc.nacon_per_world), int(sc.njmax_per_world)
        if use_gpu_cal:
            probe_n = min(256, max(16, n_b // 4))
            probe_sc = SceneSpec(
                name=f"{sc.name}_probe",
                robot=sc.robot,
                terrain=sc.terrain,
                rigid_objects=sc.rigid_objects,
                articulations=sc.articulations,
                cameras=(),
                episode_length_s=sc.episode_length_s,
                nacon_per_world=max(128, pw),
                njmax_per_world=max(384, nj),
                naconmax_override=_aligned64(probe_n * max(128, pw)),
                spec_modifier=sc.spec_modifier,
                use_fused_control_graph=sc.use_fused_control_graph,
            )
            cm = command_manager_factory(probe_n, probe_sc) if command_manager_factory else None
            pe = build_scene_env(
                probe_sc,
                num_envs=probe_n,
                obs_terms=obs_terms,
                reward_terms=reward_terms,
                termination_terms=termination_terms,
                command_manager=cm,
                event_terms=event_terms,
                device=device,
                seed=seed + b_i,
                attach_vision=False,
            )
            cal = calibrate_bucket_contact_budget(
                pe,
                bucket_name=sc.name,
                probe_steps=30,
                safety_factor=1.35,
                min_nacon_per_world=max(24, pw // 2),
                min_njmax=max(128, nj // 2),
                max_nacon_per_world=max(224, pw * 2),
                max_njmax=max(512, nj * 2),
                seed=seed + b_i,
            )
            pw, nj = int(cal.nacon_per_world), int(cal.njmax)
            del pe
            gc.collect()
            torch.cuda.empty_cache()
        calibrated_budgets.append((pw, nj))

    bucket_specs: List[BucketSpec] = []
    scene_by_idx: List[SceneSpec] = []
    off = 0
    for b_i, ((sc, _), n_b, (pw, nj)) in enumerate(zip(scenes, counts, calibrated_budgets)):
        gids = perm[off : off + n_b]
        off += n_b
        bucket_specs.append(
            BucketSpec(
                name=sc.name,
                num_envs=n_b,
                terrain_kind=sc.terrain.kind,
                nacon_per_world=pw,
                njmax_per_world=nj,
                naconmax_override=sc.naconmax_override or _aligned64(n_b * pw),
                seed=int(seed) + b_i,
                global_env_ids=gids,
                use_fused_control_graph=bool(sc.use_fused_control_graph),
            )
        )
        scene_by_idx.append(sc)

    def _factory(b_idx: int, bspec: BucketSpec, ts: Optional[torch.cuda.Stream]):
        sc = scene_by_idx[b_idx]
        sc_live = SceneSpec(
            name=sc.name,
            robot=sc.robot,
            terrain=sc.terrain,
            rigid_objects=sc.rigid_objects,
            articulations=sc.articulations,
            cameras=(),
            episode_length_s=sc.episode_length_s,
            nacon_per_world=bspec.nacon_per_world,
            njmax_per_world=bspec.njmax_per_world,
            naconmax_override=bspec.naconmax_override,
            spec_modifier=sc.spec_modifier,
            use_fused_control_graph=bspec.use_fused_control_graph,
        )
        cm = command_manager_factory(bspec.num_envs, sc_live) if command_manager_factory else None
        return build_scene_env(
            sc_live,
            num_envs=bspec.num_envs,
            obs_terms=obs_terms,
            reward_terms=reward_terms,
            termination_terms=termination_terms,
            command_manager=cm,
            event_terms=event_terms,
            device=device,
            seed=(bspec.seed if bspec.seed is not None else int(seed) + b_idx),
            torch_stream=ts,
            attach_vision=False,
            sync_log=sync_log,
        )

    env = HumaLabBucketedEnv(
        buckets=bucket_specs,
        device=device,
        shared_stream=shared_stream,
        sync_log=sync_log,
        env_factory=_factory,
    )

    # Optionally wrap with zero-sync MultiBucketCameraManager if every scene declares a camera
    if attach_vision and all(len(sc.cameras) > 0 for sc, _ in scenes):
        from lagrange.sensors.multi_bucket_camera import VisionEnvWrapper

        cam_cfgs = [sc.cameras[0] for sc, _ in scenes]
        return VisionEnvWrapper(env, camera_cfg=cam_cfgs, noise_cfg=scenes[0][0].camera_noise)
    return env
