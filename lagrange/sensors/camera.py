"""GPU-Native Batch Camera Sensor for Lagrange (powered by MuJoCo Warp 4.1.0).

Supports three seamless execution backends for visual-locomotion and manipulation:
  1. `mjwarp_render`  : Native MJWarp 4.1.0 `RenderContext` (`camlight` -> `refit_bvh` ->
                        `render` -> `get_depth` / `get_rgb` / `get_segmentation`).
                        Full GPU RGB + Depth + Segmentation with zero-copy Warp->Torch views.
  2. `mjwarp_raycast` : Zero-XML-edit virtual body-mounted Depth camera via `mjw.rays`.
                        Works on ANY already-compiled Lagrange bucket even when `mjm.ncam == 0`!
  3. `cpu_raycast`    : Headless pure-CPU `mujoco.mj_multiRay` fallback (zero OpenGL/X11),
                        so unit tests, Mac development, and Viser CPU previews work identically.

Also provides:
  - Ready-to-use presets (`g1_chest_d435i`, `g1_head_ego`, `go1_front_depth`,
    `franka_wrist_rgbd`, `franka_third_person`).
  - `inject_cameras_into_spec` & `build_camera_augmented_xml` for zero-fork XML/MjSpec
    camera injection.
  - GPU-vectorized Sim2Real camera noise, stereo edge-dropout, and FIFO frame-delay buffer
    with clean per-env episode-reset flushing (`CameraNoiseCfg.realsense_d435i()`).
"""

from __future__ import annotations

import math
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

try:
    import mujoco_warp as mjw  # type: ignore
    import warp as wp  # type: ignore
    from mujoco_warp._src.types import vec6 as _mjw_vec6  # type: ignore

    _HAS_MJWARP_RENDER = hasattr(mjw, "create_render_context") and hasattr(mjw, "render")
    _HAS_MJWARP_RAYS = hasattr(mjw, "rays")
except Exception:
    mjw = None
    wp = None
    _mjw_vec6 = None
    _HAS_MJWARP_RENDER = False
    _HAS_MJWARP_RAYS = False


# ---------------------------------------------------------------------------
# Camera orientation math (MuJoCo convention: camera looks along -Z, +Y is up)
# ---------------------------------------------------------------------------
def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def look_at_xyaxes(
    forward: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> Tuple[float, float, float, float, float, float]:
    """Compute MuJoCo `xyaxes` (cam_x, cam_y) given a desired viewing `forward` direction.

    In MuJoCo camera coordinates:
      +X = image right, +Y = image up, -Z = optical viewing axis (`forward`).
    """
    fwd = _normalize(np.asarray(forward, dtype=np.float64))
    up = _normalize(np.asarray(up_hint, dtype=np.float64))
    if abs(float(np.dot(fwd, up))) > 0.999:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    cam_x = _normalize(np.cross(fwd, up))
    cam_y = _normalize(np.cross(cam_x, fwd))
    return (
        float(cam_x[0]),
        float(cam_x[1]),
        float(cam_x[2]),
        float(cam_y[0]),
        float(cam_y[1]),
        float(cam_y[2]),
    )


def xyaxes_to_rotmat(xyaxes: Sequence[float]) -> np.ndarray:
    """Convert 6-element MuJoCo `xyaxes` to a 3x3 rotation matrix R (columns = [X, Y, Z])."""
    ax = np.asarray(xyaxes, dtype=np.float64).reshape(6)
    cx = _normalize(ax[:3])
    cy_raw = ax[3:6]
    cy = _normalize(cy_raw - np.dot(cy_raw, cx) * cx)
    cz = _normalize(np.cross(cx, cy))
    return np.stack([cx, cy, cz], axis=1)  # columns = local camera axes in parent frame


def rotmat_to_quat_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _pitch_forward_xyaxes(pitch_down_deg: float) -> Tuple[float, float, float, float, float, float]:
    """Forward (+X) pitched downward by `pitch_down_deg` degrees in body frame (+Z up)."""
    rad = math.radians(pitch_down_deg)
    return look_at_xyaxes((math.cos(rad), 0.0, -math.sin(rad)), (0.0, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Declarative Camera & Sim2Real Noise Configs
# ---------------------------------------------------------------------------
@dataclass
class CameraCfg:
    """Configuration for one robot-mounted or fixed batch camera sensor."""

    name: str = "ego_depth"
    width: int = 64
    height: int = 64
    fovy: float = 58.0  # RealSense D435i vertical FOV ~58 deg

    # Modalities
    render_depth: bool = True
    render_rgb: bool = False
    render_seg: bool = False

    # Depth range & output scaling
    min_depth: float = 0.15
    max_depth: float = 5.0
    normalize_depth: bool = False  # If True, output in [0, 1] via (d - min)/(max - min)

    # Update rate decimation (e.g., 2 = 25 Hz or 5 = 10 Hz on a 50 Hz RL loop)
    render_decimation: int = 1

    # Mount pose in `body_name` frame (used for spec/XML injection AND virtual raycast mode)
    body_name: str = "torso_link"
    fallback_body_names: Tuple[str, ...] = ("pelvis", "trunk", "hand", "link7", "world")
    pos: Tuple[float, float, float] = (0.12, 0.0, 0.25)
    xyaxes: Tuple[float, float, float, float, float, float] = _pitch_forward_xyaxes(30.0)
    exclude_mount_body_in_raycast: bool = True

    # MJWarp RenderContext performance knobs
    use_shadows: bool = False
    use_textures: bool = True
    use_fast_math: bool = True
    use_precomputed_rays: bool = True
    use_ambient_lighting: bool = True
    samples_per_pixel: int = 1
    enabled_geom_groups: Tuple[int, ...] = (0, 1, 2)
    backend: str = "warp"  # "warp" (CUDA-Graph compatible) or "optix"

    # Execution mode: "auto" chooses mjwarp_render if camera exists in MjModel,
    # else mjwarp_raycast on GPU (zero-XML-edit!), else cpu_raycast on CPU.
    mode: str = "auto"

    # --- Built-in Robotics Presets ---
    @classmethod
    def g1_chest_d435i(
        cls,
        width: int = 64,
        height: int = 64,
        render_rgb: bool = False,
        render_depth: bool = True,
        render_decimation: int = 2,
        **kwargs: Any,
    ) -> "CameraCfg":
        """Unitree G1 chest/torso RealSense D435i pitched down 30 deg for visual locomotion."""
        return cls(
            name="g1_chest_d435i",
            width=width,
            height=height,
            fovy=58.0,
            render_depth=render_depth,
            render_rgb=render_rgb,
            min_depth=0.18,
            max_depth=4.5,
            render_decimation=render_decimation,
            body_name="torso_link",
            fallback_body_names=("pelvis", "world"),
            pos=(0.12, 0.0, 0.24),
            xyaxes=_pitch_forward_xyaxes(30.0),
            **kwargs,
        )

    @classmethod
    def g1_head_ego(
        cls,
        width: int = 64,
        height: int = 64,
        render_rgb: bool = True,
        render_depth: bool = True,
        render_decimation: int = 2,
        **kwargs: Any,
    ) -> "CameraCfg":
        """Unitree G1 head-mounted ego-centric RGB-D camera pitched down 22 deg."""
        return cls(
            name="g1_head_ego",
            width=width,
            height=height,
            fovy=62.0,
            render_depth=render_depth,
            render_rgb=render_rgb,
            min_depth=0.20,
            max_depth=6.0,
            render_decimation=render_decimation,
            body_name="head_link",
            fallback_body_names=("torso_link", "pelvis", "world"),
            pos=(0.08, 0.0, 0.05),
            xyaxes=_pitch_forward_xyaxes(22.0),
            **kwargs,
        )

    @classmethod
    def go1_front_depth(
        cls,
        width: int = 64,
        height: int = 64,
        render_rgb: bool = False,
        render_depth: bool = True,
        render_decimation: int = 2,
        **kwargs: Any,
    ) -> "CameraCfg":
        """Unitree Go1 front-nose depth camera pitched down 20 deg for rough-terrain parkour."""
        return cls(
            name="go1_front_depth",
            width=width,
            height=height,
            fovy=60.0,
            render_depth=render_depth,
            render_rgb=render_rgb,
            min_depth=0.12,
            max_depth=4.0,
            render_decimation=render_decimation,
            body_name="trunk",
            fallback_body_names=("world",),
            pos=(0.24, 0.0, 0.02),
            xyaxes=_pitch_forward_xyaxes(20.0),
            **kwargs,
        )

    @classmethod
    def franka_wrist_rgbd(
        cls,
        width: int = 64,
        height: int = 64,
        render_rgb: bool = True,
        render_depth: bool = True,
        render_decimation: int = 1,
        **kwargs: Any,
    ) -> "CameraCfg":
        """Franka Panda eye-in-hand wrist RGB-D camera looking along the gripper (+Z)."""
        # In Franka `hand` frame, fingers point along +Z.
        return cls(
            name="franka_wrist_rgbd",
            width=width,
            height=height,
            fovy=60.0,
            render_depth=render_depth,
            render_rgb=render_rgb,
            min_depth=0.05,
            max_depth=2.0,
            render_decimation=render_decimation,
            body_name="hand",
            fallback_body_names=("link7", "world"),
            pos=(0.06, 0.0, 0.02),
            xyaxes=look_at_xyaxes((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
            **kwargs,
        )

    @classmethod
    def franka_third_person(
        cls,
        width: int = 84,
        height: int = 84,
        render_rgb: bool = True,
        render_depth: bool = True,
        render_decimation: int = 1,
        **kwargs: Any,
    ) -> "CameraCfg":
        """Fixed angled tabletop workspace RGB-D camera for Franka manipulation."""
        # Placed at (1.15, -0.55, 0.85) looking toward tabletop center (0.50, 0.0, 0.12)
        return cls(
            name="franka_third_person",
            width=width,
            height=height,
            fovy=52.0,
            render_depth=render_depth,
            render_rgb=render_rgb,
            min_depth=0.10,
            max_depth=3.0,
            render_decimation=render_decimation,
            body_name="world",
            fallback_body_names=("world",),
            pos=(1.15, -0.55, 0.85),
            xyaxes=look_at_xyaxes((-0.65, 0.55, -0.73), (0.0, 0.0, 1.0)),
            exclude_mount_body_in_raycast=False,
            **kwargs,
        )


CAMERA_PRESETS: Dict[str, Any] = {
    "g1_chest_d435i": CameraCfg.g1_chest_d435i,
    "g1_head_ego": CameraCfg.g1_head_ego,
    "go1_front_depth": CameraCfg.go1_front_depth,
    "franka_wrist_rgbd": CameraCfg.franka_wrist_rgbd,
    "franka_third_person": CameraCfg.franka_third_person,
}


def resolve_camera_preset(name: str, **overrides: Any) -> CameraCfg:
    if name not in CAMERA_PRESETS:
        raise KeyError(f"Unknown camera preset '{name}'. Available: {sorted(CAMERA_PRESETS.keys())}")
    return CAMERA_PRESETS[name](**overrides)


@dataclass
class CameraNoiseCfg:
    """GPU-vectorized Sim2Real camera noise, stereo edge holes, and FIFO latency."""

    enabled: bool = False
    frame_delay_steps: int = 0  # Number of capture steps to delay (FIFO ring buffer)
    depth_gaussian_std: float = 0.012  # Additive Gaussian std (m)
    depth_quad_noise: float = 0.004  # Stereo range-squared noise coef (m / m^2)
    dropout_prob: float = 0.015  # Random invalid pixel dropout -> max_depth
    edge_dropout_prob: float = 0.12  # Dropout probability near depth discontinuities
    edge_grad_thresh: float = 0.18  # Metric depth jump threshold (m) defining an edge
    rgb_brightness_jitter: float = 0.12  # Per-world multiplicative brightness jitter
    rgb_gaussian_std: float = 0.015  # Additive pixel noise in [0, 1]

    @classmethod
    def realsense_d435i(cls, frame_delay_steps: int = 1) -> "CameraNoiseCfg":
        """Realistic Intel RealSense D435i stereo depth noise + 1-frame latency preset."""
        return cls(
            enabled=True,
            frame_delay_steps=frame_delay_steps,
            depth_gaussian_std=0.015,
            depth_quad_noise=0.005,
            dropout_prob=0.02,
            edge_dropout_prob=0.18,
            edge_grad_thresh=0.15,
            rgb_brightness_jitter=0.15,
            rgb_gaussian_std=0.02,
        )


# ---------------------------------------------------------------------------
# Zero-Fork XML / MjSpec Camera Injection Helpers
# ---------------------------------------------------------------------------
def _find_spec_body(spec: mujoco.MjSpec, name: str, fallbacks: Sequence[str]) -> Any:
    for cand in [name, *fallbacks]:
        if cand == "world":
            return spec.worldbody
        try:
            b = spec.body(cand)
            if b is not None:
                return b
        except Exception:
            pass
    return spec.worldbody


def inject_cameras_into_spec(
    spec: mujoco.MjSpec,
    cameras: Sequence[CameraCfg],
    ensure_light: bool = True,
) -> mujoco.MjSpec:
    """Inject one or more `CameraCfg` cameras directly into a `mujoco.MjSpec` before compile."""
    existing_cams = {c.name for c in spec.cameras}
    for cfg in cameras:
        if cfg.name in existing_cams:
            continue
        body = _find_spec_body(spec, cfg.body_name, cfg.fallback_body_names)
        cam = body.add_camera()
        cam.name = cfg.name
        cam.pos = list(cfg.pos)
        cam.quat = list(rotmat_to_quat_wxyz(xyaxes_to_rotmat(cfg.xyaxes)))
        cam.fovy = float(cfg.fovy)
        cam.resolution = [int(cfg.width), int(cfg.height)]
        existing_cams.add(cfg.name)

    if ensure_light and any(c.render_rgb for c in cameras) and len(list(spec.lights)) == 0:
        light = spec.worldbody.add_light()
        light.name = "lagrange_default_sun"
        light.pos = [0.0, 0.0, 4.0]
        light.dir = [0.2, -0.2, -1.0]
        light.directional = True
        light.diffuse = [0.85, 0.85, 0.85]
        light.ambient = [0.30, 0.30, 0.30]
    return spec


def build_camera_augmented_xml(
    xml_path: str,
    cameras: Sequence[CameraCfg],
    out_path: Optional[str] = None,
) -> str:
    """Create a camera-augmented copy of an MJCF XML file while preserving asset paths.

    Useful for enabling full `mjwarp_render` (RGB + Depth + Segmentation) on any existing
    Lagrange task (`g1-4topo`, `franka-clutter`, etc.) without editing the original robot XML.
    """
    src_path = Path(xml_path).resolve()
    tree = ET.parse(src_path)
    root = tree.getroot()

    # Resolve relative compiler meshdir/texturedir so the augmented XML works from any dir
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    for attr in ("meshdir", "texturedir", "assetdir"):
        val = compiler.get(attr)
        if val is not None and not Path(val).is_absolute():
            compiler.set(attr, str((src_path.parent / val).resolve()))
    if compiler.get("meshdir") is None:
        # Check if sibling meshes/ folder or same dir holds assets
        compiler.set("meshdir", str(src_path.parent))

    # Also resolve relative <include file="..."/> and <mesh file="..."/> / <texture file="..."/>
    for elem in root.iter():
        if elem.tag in ("include", "hfield"):
            f = elem.get("file")
            if f and not Path(f).is_absolute():
                elem.set("file", str((src_path.parent / f).resolve()))

    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    body_map: Dict[str, ET.Element] = {"world": worldbody}
    for b in worldbody.iter("body"):
        bn = b.get("name")
        if bn:
            body_map[bn] = b

    existing_cams = {c.get("name") for c in root.iter("camera") if c.get("name")}
    for cfg in cameras:
        if cfg.name in existing_cams:
            continue
        target_body = worldbody
        for cand in [cfg.body_name, *cfg.fallback_body_names]:
            if cand in body_map:
                target_body = body_map[cand]
                break
        cam_el = ET.SubElement(target_body, "camera")
        cam_el.set("name", cfg.name)
        cam_el.set("pos", " ".join(f"{v:.6f}" for v in cfg.pos))
        cam_el.set("xyaxes", " ".join(f"{v:.6f}" for v in cfg.xyaxes))
        cam_el.set("fovy", f"{cfg.fovy:.4f}")
        cam_el.set("resolution", f"{int(cfg.width)} {int(cfg.height)}")
        existing_cams.add(cfg.name)

    if any(c.render_rgb for c in cameras) and worldbody.find("light") is None:
        light_el = ET.SubElement(worldbody, "light")
        light_el.set("name", "lagrange_default_sun")
        light_el.set("pos", "0 0 4")
        light_el.set("dir", "0.2 -0.2 -1")
        light_el.set("directional", "true")
        light_el.set("diffuse", "0.85 0.85 0.85")
        light_el.set("ambient", "0.30 0.30 0.30")

    if out_path is None:
        tmp = tempfile.NamedTemporaryFile(
            prefix=f"lagrange_cam_{src_path.stem}_",
            suffix=".xml",
            delete=False,
        )
        out_file = Path(tmp.name)
        tmp.close()
    else:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

    tree.write(str(out_file), encoding="utf-8", xml_declaration=True)
    return str(out_file)


# ---------------------------------------------------------------------------
# Pinhole Ray Grid & Depth Colormap Utilities
# ---------------------------------------------------------------------------
def build_pinhole_ray_directions_local(
    width: int,
    height: int,
    fovy_deg: float,
) -> np.ndarray:
    """Compute unit pinhole ray directions (H*W, 3) in local MuJoCo camera coords (-Z forward)."""
    tan_half_y = math.tan(0.5 * math.radians(fovy_deg))
    aspect = float(width) / max(float(height), 1.0)
    tan_half_x = tan_half_y * aspect

    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    # Image pixel (0, 0) is top-left -> x = -tan_x .. +tan_x, y = +tan_y .. -tan_y
    xs = (2.0 * u - 1.0) * tan_half_x
    ys = (1.0 - 2.0 * v) * tan_half_y
    xx, yy = np.meshgrid(xs, ys)
    zz = -np.ones_like(xx)
    dirs = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    return (dirs / np.maximum(norms, 1e-8)).astype(np.float32)


def depth_to_preview_rgb_uint8(
    depth: np.ndarray,
    min_depth: float = 0.15,
    max_depth: float = 5.0,
) -> np.ndarray:
    """Convert an (H, W) metric or [0, 1] depth image to a crisp HxWx3 uint8 turbo-like heatmap."""
    d = np.asarray(depth, dtype=np.float32)
    if float(np.nanmax(d)) <= 1.05 and max_depth > 1.5:
        norm = np.clip(d, 0.0, 1.0)
    else:
        norm = np.clip((d - min_depth) / max(max_depth - min_depth, 1e-6), 0.0, 1.0)
    # Invert so close objects are bright warm (yellow/red) and far background is deep blue/dark
    x = 1.0 - norm
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Single-Bucket GPU/CPU Batch Camera Sensor
# ---------------------------------------------------------------------------
def _quat_wxyz_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    """Convert batched `(N, 4)` unit quaternions `(w, x, y, z)` to `(N, 3, 3)` rotation matrices."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


class BucketCameraSensor:
    """Batch camera sensor bound to one Lagrange simulation bucket `(mjm, m, d)`.

    Provides two-phase async capture (`capture_async` -> `finalize`) so multi-bucket
    environments can overlap BVH refitting & raytracing across independent CUDA streams.
    """

    def __init__(
        self,
        mjm: mujoco.MjModel,
        num_envs: int,
        cfg: CameraCfg,
        noise_cfg: Optional[CameraNoiseCfg] = None,
        mjw_model: Any = None,
        mjw_data: Any = None,
        cpu_datas: Optional[List[mujoco.MjData]] = None,
        device: str = "cuda:0",
        wp_stream: Any = None,
        torch_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        self.mjm = mjm
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.noise_cfg = noise_cfg if noise_cfg is not None else CameraNoiseCfg(enabled=False)
        self.m = mjw_model
        self.d = mjw_data
        self.cpu_datas = cpu_datas
        self.device = torch.device(device if (torch.cuda.is_available() and str(device).startswith("cuda")) else "cpu")
        self.wp_stream = wp_stream
        self.torch_stream = torch_stream

        self.width = int(cfg.width)
        self.height = int(cfg.height)
        self.n_rays = self.width * self.height

        # Resolve camera ID in MjModel if present
        self.cam_id = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, cfg.name))
        if self.cam_id < 0 and int(mjm.ncam) > 0 and cfg.mode == "mjwarp_render":
            self.cam_id = 0

        # Resolve mount body ID (for virtual raycast & CPU fallback)
        self.mount_body_id = 0
        for cand in [cfg.body_name, *cfg.fallback_body_names]:
            if cand == "world":
                self.mount_body_id = 0
                break
            bid = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, cand))
            if bid >= 0:
                self.mount_body_id = bid
                break

        # Choose execution mode
        self.mode = self._resolve_mode(cfg.mode)
        self._step_counter = 0
        self._has_captured = False

        # Pre-compute mount transform in body frame
        self._local_pos_np = np.asarray(cfg.pos, dtype=np.float32)
        self._local_rot_np = xyaxes_to_rotmat(cfg.xyaxes).astype(np.float32)
        self._local_rays_np = build_pinhole_ray_directions_local(self.width, self.height, cfg.fovy)
        # Rotate pinhole rays from camera frame into mount-body frame once
        self._body_rays_np = (self._local_rays_np @ self._local_rot_np.T).astype(np.float32)

        # GPU/Warp buffers (allocated per active backend)
        self.rc: Any = None
        self._depth_wp: Any = None
        self._rgb_wp: Any = None
        self._seg_wp: Any = None
        self._ray_pnt_t: Optional[torch.Tensor] = None
        self._ray_vec_t: Optional[torch.Tensor] = None
        self._ray_dist_wp: Any = None
        self._ray_geomid_wp: Any = None
        self._ray_normal_wp: Any = None
        self._ray_bodyexclude_wp: Any = None
        self._ray_geomgroup: Any = None
        self._local_pos_t = torch.tensor(self._local_pos_np, dtype=torch.float32, device=self.device)
        self._body_rays_t = torch.tensor(self._body_rays_np, dtype=torch.float32, device=self.device)

        # Latest clean tensors (before noise/delay)
        self._raw_depth: Optional[torch.Tensor] = None
        self._raw_rgb: Optional[torch.Tensor] = None
        self._raw_seg: Optional[torch.Tensor] = None

        # Cached noisy/delayed output dict
        self._last_output: Dict[str, torch.Tensor] = {}

        # FIFO delay ring buffers (length = frame_delay_steps + 1)
        self._delay_steps = int(self.noise_cfg.frame_delay_steps) if self.noise_cfg.enabled else 0
        self._delay_depth: Optional[torch.Tensor] = None
        self._delay_rgb: Optional[torch.Tensor] = None
        self._delay_ptr = 0

        self._init_backend()

    def _resolve_mode(self, requested: str) -> str:
        use_gpu = (
            self.device.type == "cuda"
            and self.m is not None
            and self.d is not None
        )
        if requested == "auto":
            if use_gpu and _HAS_MJWARP_RENDER and self.cam_id >= 0:
                return "mjwarp_render"
            if use_gpu and _HAS_MJWARP_RAYS:
                if self.cfg.render_rgb or self.cfg.render_seg:
                    # Virtual raycast supports depth (and geomid seg), not shaded RGB.
                    pass
                return "mjwarp_raycast"
            return "cpu_raycast"
        if requested == "mjwarp_render":
            if not (use_gpu and _HAS_MJWARP_RENDER):
                raise RuntimeError("`mjwarp_render` requires CUDA + MJWarp 4.1.0 + GPU model/data.")
            if self.cam_id < 0:
                raise ValueError(
                    f"Camera '{self.cfg.name}' not found in MjModel (ncam={self.mjm.ncam}). "
                    "Inject cameras via `inject_cameras_into_spec` / `build_camera_augmented_xml` "
                    "or use `mode='mjwarp_raycast'` / `mode='auto'`."
                )
            return "mjwarp_render"
        if requested == "mjwarp_raycast":
            if not (use_gpu and _HAS_MJWARP_RAYS):
                raise RuntimeError("`mjwarp_raycast` requires CUDA + MJWarp 4.1.0 + GPU model/data.")
            return "mjwarp_raycast"
        return "cpu_raycast"

    def _init_backend(self) -> None:
        if self.mode == "mjwarp_render":
            import inspect as _inspect

            rc_sig = _inspect.signature(mjw.create_render_context)
            rc_params = set(rc_sig.parameters.keys())
            cam_active_ann = str(rc_sig.parameters["cam_active"].annotation) if "cam_active" in rc_sig.parameters else ""
            if "bool" in cam_active_ann and "int" not in cam_active_ann:
                cam_active_val: Any = [i == int(self.cam_id) for i in range(max(1, int(self.mjm.ncam)))]
            else:
                cam_active_val = [self.cam_id]
            rc_kwargs: Dict[str, Any] = {
                "nworld": self.num_envs,
                "cam_res": (self.width, self.height),
                "render_rgb": bool(self.cfg.render_rgb),
                "render_depth": bool(self.cfg.render_depth),
                "render_seg": bool(self.cfg.render_seg),
                "use_textures": bool(self.cfg.use_textures),
                "use_fast_math": bool(self.cfg.use_fast_math),
                "use_shadows": bool(self.cfg.use_shadows),
                "use_ambient_lighting": bool(self.cfg.use_ambient_lighting),
                "enabled_geom_groups": list(self.cfg.enabled_geom_groups),
                "cam_active": cam_active_val,
                "use_precomputed_rays": bool(self.cfg.use_precomputed_rays),
            }
            if "samples_per_pixel" in rc_params:
                rc_kwargs["samples_per_pixel"] = int(self.cfg.samples_per_pixel)
            if "backend" in rc_params:
                rc_kwargs["backend"] = str(self.cfg.backend)
            with wp.ScopedStream(self.wp_stream) if self.wp_stream is not None else _nullcontext():
                self.rc = mjw.create_render_context(self.mjm, **rc_kwargs)
                if self.cfg.render_depth:
                    self._depth_wp = wp.zeros((self.num_envs, self.height, self.width), dtype=wp.float32)
                    self._raw_depth = wp.to_torch(self._depth_wp)
                if self.cfg.render_rgb:
                    self._rgb_wp = wp.zeros((self.num_envs, self.height, self.width), dtype=wp.vec3)
                    self._raw_rgb = wp.to_torch(self._rgb_wp)
                if self.cfg.render_seg:
                    self._seg_wp = wp.zeros((self.num_envs, self.height, self.width), dtype=wp.vec2i)
                    self._raw_seg = wp.to_torch(self._seg_wp)

        elif self.mode == "mjwarp_raycast":
            with wp.ScopedStream(self.wp_stream) if self.wp_stream is not None else _nullcontext():
                self._ray_pnt_t = torch.zeros((self.num_envs, self.n_rays, 3), dtype=torch.float32, device=self.device)
                self._ray_vec_t = torch.zeros((self.num_envs, self.n_rays, 3), dtype=torch.float32, device=self.device)
                self._ray_dist_wp = wp.zeros((self.num_envs, self.n_rays), dtype=wp.float32)
                self._ray_geomid_wp = wp.zeros((self.num_envs, self.n_rays), dtype=wp.int32)
                self._ray_normal_wp = wp.zeros((self.num_envs, self.n_rays), dtype=wp.vec3)
                ex_id = int(self.mount_body_id) if (self.cfg.exclude_mount_body_in_raycast and self.mount_body_id > 0) else -1
                self._ray_bodyexclude_wp = wp.full(self.n_rays, ex_id, dtype=wp.int32)
                grp = [0.0] * 6
                for g in self.cfg.enabled_geom_groups:
                    if 0 <= int(g) < 6:
                        grp[int(g)] = 1.0
                self._ray_geomgroup = _mjw_vec6(*grp) if _mjw_vec6 is not None else None
                self._raw_depth = torch.full(
                    (self.num_envs, self.height, self.width),
                    float(self.cfg.max_depth),
                    dtype=torch.float32,
                    device=self.device,
                )
                if self.cfg.render_seg:
                    self._raw_seg = torch.full(
                        (self.num_envs, self.height, self.width, 2),
                        -1,
                        dtype=torch.int32,
                        device=self.device,
                    )
        else:
            # Pure CPU raycast fallback (works everywhere with zero OpenGL/X11)
            self._raw_depth = torch.full(
                (self.num_envs, self.height, self.width),
                float(self.cfg.max_depth),
                dtype=torch.float32,
                device=self.device,
            )
            if self.cfg.render_seg:
                self._raw_seg = torch.full(
                    (self.num_envs, self.height, self.width, 2),
                    -1,
                    dtype=torch.int32,
                    device=self.device,
                )
            self._cpu_geomgroup = np.zeros(6, dtype=np.uint8)
            for g in self.cfg.enabled_geom_groups:
                if 0 <= int(g) < 6:
                    self._cpu_geomgroup[int(g)] = 1

        # Allocate FIFO delay ring buffers if needed
        if self._delay_steps > 0:
            ring_len = self._delay_steps + 1
            if self.cfg.render_depth:
                self._delay_depth = torch.full(
                    (ring_len, self.num_envs, self.height, self.width),
                    float(self.cfg.max_depth),
                    dtype=torch.float32,
                    device=self.device,
                )
            if self.cfg.render_rgb and self.mode == "mjwarp_render":
                self._delay_rgb = torch.zeros(
                    (ring_len, self.num_envs, self.height, self.width, 3),
                    dtype=torch.float32,
                    device=self.device,
                )

    def rebind_mjwarp(self, mjw_model: Any, mjw_data: Any) -> None:
        """Rebind cached MJWarp model/data handles (e.g. across contact-pool resize)."""
        self.m = mjw_model
        self.d = mjw_data
        if mjw_data is not None and self.mode == "mjwarp_render" and getattr(self, "rc", None) is not None and mjw is not None:
            ts_ctx = torch.cuda.stream(self.torch_stream) if self.torch_stream is not None else _nullcontext()
            wp_ctx = wp.ScopedStream(self.wp_stream) if self.wp_stream is not None else _nullcontext()
            with ts_ctx, wp_ctx:
                mjw.camlight(self.m, self.d)
                mjw.refit_bvh(self.m, self.d, self.rc)

    @classmethod
    def from_env(
        cls,
        env: Any,
        cfg: CameraCfg,
        noise_cfg: Optional[CameraNoiseCfg] = None,
    ) -> "BucketCameraSensor":
        """Attach a `BucketCameraSensor` directly to a single-bucket `HumaLabManagerEnv`."""
        import weakref

        sensor = cls(
            mjm=env.mjm,
            num_envs=int(env.num_envs),
            cfg=cfg,
            noise_cfg=noise_cfg,
            mjw_model=getattr(env, "m", None),
            mjw_data=getattr(env, "d", None),
            cpu_datas=getattr(env, "_cpu_datas", None),
            device=str(getattr(env, "device", "cpu")),
            wp_stream=getattr(env, "wp_stream", None),
            torch_stream=getattr(env, "torch_stream", None),
        )
        if hasattr(env, "register_resize_hook"):
            sensor_ref = weakref.ref(sensor)

            def _on_env_resize(_env: Any, m: Any, d: Any) -> bool:
                s = sensor_ref()
                if s is None:
                    return False
                s.rebind_mjwarp(m, d)
                return True

            env.register_resize_hook(_on_env_resize)
        return sensor

    def _should_render_this_step(self, force: bool) -> bool:
        if force or not self._has_captured:
            return True
        dec = max(1, int(self.cfg.render_decimation))
        return (self._step_counter % dec) == 0

    def capture_async(self, force: bool = False) -> bool:
        """Phase 1: Launch rendering asynchronously on this bucket's dedicated CUDA stream.

        Returns True if a new render was launched, False if skipped by `render_decimation`.
        """
        will_render = self._should_render_this_step(force=force)
        self._step_counter += 1
        if not will_render:
            return False

        if self.mode == "mjwarp_render":
            ts_ctx = torch.cuda.stream(self.torch_stream) if self.torch_stream is not None else _nullcontext()
            wp_ctx = wp.ScopedStream(self.wp_stream) if self.wp_stream is not None else _nullcontext()
            with ts_ctx, wp_ctx:
                mjw.camlight(self.m, self.d)
                mjw.refit_bvh(self.m, self.d, self.rc)
                mjw.render(self.m, self.d, self.rc)
                # Note: cam_active=[self.cam_id] maps local render camera_index = 0
                if self.cfg.render_depth and self._depth_wp is not None:
                    mjw.get_depth(self.rc, 0, float(self.cfg.max_depth), self._depth_wp)
                if self.cfg.render_rgb and self._rgb_wp is not None:
                    mjw.get_rgb(self.rc, 0, self._rgb_wp)
                if self.cfg.render_seg and self._seg_wp is not None:
                    mjw.get_segmentation(self.rc, 0, self._seg_wp)

        elif self.mode == "mjwarp_raycast":
            ts_ctx = torch.cuda.stream(self.torch_stream) if self.torch_stream is not None else _nullcontext()
            wp_ctx = wp.ScopedStream(self.wp_stream) if self.wp_stream is not None else _nullcontext()
            with ts_ctx, wp_ctx:
                xpos = wp.to_torch(self.d.xpos)[:, self.mount_body_id, :]  # (N, 3)
                if hasattr(self.d, "xmat"):
                    xmat = wp.to_torch(self.d.xmat)[:, self.mount_body_id, :, :]  # (N, 3, 3)
                else:
                    xquat = wp.to_torch(self.d.xquat)[:, self.mount_body_id, :]  # (N, 4) wxyz
                    xmat = _quat_wxyz_to_rotmat_torch(xquat)
                # World camera origin = xpos + xmat @ local_pos
                cam_pos = xpos + torch.einsum("nij,j->ni", xmat, self._local_pos_t)  # (N, 3)
                # World ray directions = xmat @ body_rays
                ray_dirs = torch.einsum("nij,rj->nri", xmat, self._body_rays_t)  # (N, R, 3)
                self._ray_pnt_t.copy_(cam_pos.unsqueeze(1).expand(-1, self.n_rays, -1))
                self._ray_vec_t.copy_(ray_dirs)

                pnt_wp = wp.from_torch(self._ray_pnt_t, dtype=wp.vec3)
                vec_wp = wp.from_torch(self._ray_vec_t, dtype=wp.vec3)
                mjw.rays(
                    self.m,
                    self.d,
                    pnt_wp,
                    vec_wp,
                    self._ray_geomgroup,
                    True,
                    self._ray_bodyexclude_wp,
                    self._ray_dist_wp,
                    self._ray_geomid_wp,
                    self._ray_normal_wp,
                )

        else:
            self._capture_cpu_raycast()

        self._has_captured = True
        return True

    def _capture_cpu_raycast(self) -> None:
        if self.cpu_datas is None or len(self.cpu_datas) == 0:
            # Create a transient default MjData if none was provided
            d0 = mujoco.MjData(self.mjm)
            mujoco.mj_forward(self.mjm, d0)
            datas = [d0] * self.num_envs
        else:
            datas = self.cpu_datas

        ex_id = int(self.mount_body_id) if (self.cfg.exclude_mount_body_in_raycast and self.mount_body_id > 0) else -1
        geomid_buf = np.empty(self.n_rays, dtype=np.int32)
        dist_buf = np.empty(self.n_rays, dtype=np.float64)
        depth_out = np.empty((self.num_envs, self.height, self.width), dtype=np.float32)
        seg_out = np.full((self.num_envs, self.height, self.width, 2), -1, dtype=np.int32) if self.cfg.render_seg else None

        for i in range(self.num_envs):
            di = datas[min(i, len(datas) - 1)]
            if self.cam_id >= 0:
                cam_pos = np.asarray(di.cam_xpos[self.cam_id], dtype=np.float64)
                cam_rot = np.asarray(di.cam_xmat[self.cam_id], dtype=np.float64).reshape(3, 3)
                world_dirs = (self._local_rays_np @ cam_rot.T).astype(np.float64)
            else:
                bpos = np.asarray(di.xpos[self.mount_body_id], dtype=np.float64)
                brot = np.asarray(di.xmat[self.mount_body_id], dtype=np.float64).reshape(3, 3)
                cam_pos = bpos + brot @ self._local_pos_np.astype(np.float64)
                world_dirs = (self._body_rays_np @ brot.T).astype(np.float64)

            vec_flat = np.ascontiguousarray(world_dirs.ravel(), dtype=np.float64)
            try:
                mujoco.mj_multiRay(
                    self.mjm,
                    di,
                    cam_pos,
                    vec_flat,
                    self._cpu_geomgroup,
                    1,  # flg_static
                    ex_id,
                    geomid_buf,
                    dist_buf,
                    self.n_rays,
                    float(self.cfg.max_depth),
                )
            except TypeError:
                mujoco.mj_multiRay(
                    self.mjm,
                    di,
                    cam_pos,
                    vec_flat,
                    self._cpu_geomgroup,
                    1,  # flg_static
                    ex_id,
                    geomid_buf,
                    dist_buf,
                    None,
                    self.n_rays,
                    float(self.cfg.max_depth),
                )
            valid = dist_buf > 0.0
            d_m = np.where(valid, dist_buf, float(self.cfg.max_depth)).astype(np.float32)
            depth_out[i] = np.clip(d_m, float(self.cfg.min_depth), float(self.cfg.max_depth)).reshape(self.height, self.width)
            if seg_out is not None:
                gid = geomid_buf.reshape(self.height, self.width)
                seg_out[i, :, :, 0] = gid
                seg_out[i, :, :, 1] = np.where(gid >= 0, int(mujoco.mjtObj.mjOBJ_GEOM), -1)

        self._raw_depth = torch.from_numpy(depth_out).to(self.device)
        if seg_out is not None:
            self._raw_seg = torch.from_numpy(seg_out).to(self.device)

    def _apply_depth_noise(self, depth_m: torch.Tensor) -> torch.Tensor:
        nc = self.noise_cfg
        if not nc.enabled:
            return depth_m
        out = depth_m.clone()
        if nc.depth_gaussian_std > 0.0 or nc.depth_quad_noise > 0.0:
            sigma = nc.depth_gaussian_std + nc.depth_quad_noise * (out * out)
            out = out + torch.randn_like(out) * sigma
        if nc.edge_dropout_prob > 0.0 and out.shape[-1] > 2 and out.shape[-2] > 2:
            gx = torch.abs(out[:, :, 1:] - out[:, :, :-1])
            gy = torch.abs(out[:, 1:, :] - out[:, :-1, :])
            edge = torch.zeros_like(out, dtype=torch.bool)
            edge[:, :, 1:] |= gx > nc.edge_grad_thresh
            edge[:, 1:, :] |= gy > nc.edge_grad_thresh
            drop_edge = edge & (torch.rand_like(out) < nc.edge_dropout_prob)
            out = torch.where(drop_edge, torch.full_like(out, float(self.cfg.max_depth)), out)
        if nc.dropout_prob > 0.0:
            drop = torch.rand_like(out) < nc.dropout_prob
            out = torch.where(drop, torch.full_like(out, float(self.cfg.max_depth)), out)
        return out.clamp(float(self.cfg.min_depth), float(self.cfg.max_depth))

    def _apply_rgb_noise(self, rgb: torch.Tensor) -> torch.Tensor:
        nc = self.noise_cfg
        if not nc.enabled:
            return rgb
        out = rgb.clone()
        if nc.rgb_brightness_jitter > 0.0:
            gain = 1.0 + (torch.rand((out.shape[0], 1, 1, 1), device=out.device) * 2.0 - 1.0) * nc.rgb_brightness_jitter
            out = out * gain
        if nc.rgb_gaussian_std > 0.0:
            out = out + torch.randn_like(out) * nc.rgb_gaussian_std
        return out.clamp(0.0, 1.0)

    def finalize(self, rendered: bool = True) -> Dict[str, torch.Tensor]:
        """Phase 2: Wait on bucket stream, convert metric depth, apply noise/delay, return dict."""
        if not rendered and self._last_output:
            return self._last_output

        if self.torch_stream is not None and self.device.type == "cuda":
            torch.cuda.current_stream(self.device).wait_stream(self.torch_stream)

        out: Dict[str, torch.Tensor] = {}

        if self.cfg.render_depth:
            if self.mode == "mjwarp_render":
                # MJWarp get_depth outputs normalized val / max_depth in [0, 1]; 0.0 = miss/sky
                norm_d = self._raw_depth  # (N, H, W)
                metric_d = norm_d * float(self.cfg.max_depth)
                # Replace background miss (<= 1e-6) with max_depth
                metric_d = torch.where(metric_d <= 1e-6, torch.full_like(metric_d, float(self.cfg.max_depth)), metric_d)
                metric_d = metric_d.clamp(float(self.cfg.min_depth), float(self.cfg.max_depth))
            elif self.mode == "mjwarp_raycast":
                raw = wp.to_torch(self._ray_dist_wp).reshape(self.num_envs, self.height, self.width)
                metric_d = torch.where(raw > 0.0, raw, torch.full_like(raw, float(self.cfg.max_depth)))
                metric_d = metric_d.clamp(float(self.cfg.min_depth), float(self.cfg.max_depth))
                self._raw_depth = metric_d
            else:
                metric_d = self._raw_depth

            noisy_d = self._apply_depth_noise(metric_d)
            if self._delay_depth is not None:
                ring_len = self._delay_depth.shape[0]
                self._delay_depth[self._delay_ptr].copy_(noisy_d)
                read_idx = (self._delay_ptr - self._delay_steps) % ring_len
                delayed_d = self._delay_depth[read_idx].clone()
            else:
                delayed_d = noisy_d

            if self.cfg.normalize_depth:
                span = max(float(self.cfg.max_depth) - float(self.cfg.min_depth), 1e-6)
                out["depth"] = ((delayed_d - float(self.cfg.min_depth)) / span).clamp(0.0, 1.0)
            else:
                out["depth"] = delayed_d

        if self.cfg.render_rgb and self._raw_rgb is not None:
            noisy_rgb = self._apply_rgb_noise(self._raw_rgb)
            if self._delay_rgb is not None:
                ring_len = self._delay_rgb.shape[0]
                self._delay_rgb[self._delay_ptr].copy_(noisy_rgb)
                read_idx = (self._delay_ptr - self._delay_steps) % ring_len
                out["rgb"] = self._delay_rgb[read_idx].clone()
            else:
                out["rgb"] = noisy_rgb

        if self.cfg.render_seg:
            if self.mode == "mjwarp_render" and self._raw_seg is not None:
                out["seg"] = self._raw_seg.clone()
            elif self.mode == "mjwarp_raycast" and self._ray_geomid_wp is not None:
                gid = wp.to_torch(self._ray_geomid_wp).reshape(self.num_envs, self.height, self.width)
                otype = torch.where(gid >= 0, torch.full_like(gid, int(mujoco.mjtObj.mjOBJ_GEOM)), torch.full_like(gid, -1))
                out["seg"] = torch.stack([gid, otype], dim=-1)
            elif self._raw_seg is not None:
                out["seg"] = self._raw_seg.clone()

        if self._delay_steps > 0:
            self._delay_ptr = (self._delay_ptr + 1) % (self._delay_steps + 1)

        self._last_output = out
        return out

    def capture(self, force: bool = False) -> Dict[str, torch.Tensor]:
        """Synchronous convenience wrapper (`capture_async` + `finalize`)."""
        rendered = self.capture_async(force=force)
        return self.finalize(rendered=rendered)

    def reset_masked(
        self,
        done_mask: torch.Tensor,
        *,
        use_latest_capture: bool = False,
    ) -> None:
        """100% branchless GPU masked FIFO & output flush (ZERO `.any()` / `torch.nonzero()` host sync!).

        When `use_latest_capture=True` (called right after `finalize()` on a rendered step), fills
        every delay slot of reset environments with their fresh post-reset capture and updates
        `self._last_output` in-place so episode step 0 sees the clean post-reset frame.
        When `use_latest_capture=False` (e.g. skipped decimation frame), clears both delay slots
        and `self._last_output` for reset rows so previous-episode pixels/depths never leak.
        """
        m = done_mask.to(device=self.device, dtype=torch.bool)
        if m.shape != (self.num_envs,):
            raise ValueError(f"Expected done_mask shape ({self.num_envs},), got {tuple(m.shape)}")

        if self._delay_steps > 0:
            ring_len = self._delay_steps + 1
            latest_idx = (self._delay_ptr - 1) % ring_len

            if self._delay_depth is not None:
                m_d = m.view(1, self.num_envs, 1, 1)
                if use_latest_capture:
                    fresh_d = self._delay_depth[latest_idx : latest_idx + 1].clone()
                else:
                    fresh_d = torch.full(
                        (1, self.num_envs, self.height, self.width),
                        float(self.cfg.max_depth),
                        device=self.device,
                        dtype=self._delay_depth.dtype,
                    )
                torch.where(m_d, fresh_d, self._delay_depth, out=self._delay_depth)
                if use_latest_capture and "depth" in self._last_output:
                    fresh_out = self._delay_depth[latest_idx]
                    if self.cfg.normalize_depth:
                        span = max(float(self.cfg.max_depth) - float(self.cfg.min_depth), 1e-6)
                        fresh_out = ((fresh_out - float(self.cfg.min_depth)) / span).clamp(0.0, 1.0)
                    self._last_output["depth"] = torch.where(
                        m.view(self.num_envs, 1, 1), fresh_out, self._last_output["depth"]
                    )

            if self._delay_rgb is not None:
                m_r = m.view(1, self.num_envs, 1, 1, 1)
                if use_latest_capture:
                    fresh_r = self._delay_rgb[latest_idx : latest_idx + 1].clone()
                else:
                    fresh_r = torch.zeros(
                        (1, self.num_envs, self.height, self.width, 3),
                        device=self.device,
                        dtype=self._delay_rgb.dtype,
                    )
                torch.where(m_r, fresh_r, self._delay_rgb, out=self._delay_rgb)
                if use_latest_capture and "rgb" in self._last_output:
                    self._last_output["rgb"] = torch.where(
                        m.view(self.num_envs, 1, 1, 1),
                        self._delay_rgb[latest_idx],
                        self._last_output["rgb"],
                    )

        if not use_latest_capture and self._last_output:
            if "depth" in self._last_output:
                d_out = self._last_output["depth"]
                neutral_d = 1.0 if self.cfg.normalize_depth else float(self.cfg.max_depth)
                self._last_output["depth"] = torch.where(
                    m.view(self.num_envs, 1, 1),
                    torch.full_like(d_out, neutral_d),
                    d_out,
                )
            if "rgb" in self._last_output:
                r_out = self._last_output["rgb"]
                self._last_output["rgb"] = torch.where(
                    m.view(self.num_envs, 1, 1, 1),
                    torch.zeros_like(r_out),
                    r_out,
                )
            if "seg" in self._last_output:
                s_out = self._last_output["seg"]
                self._last_output["seg"] = torch.where(
                    m.view(self.num_envs, 1, 1, 1),
                    torch.full_like(s_out, -1),
                    s_out,
                )

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> None:
        """Flush delayed FIFO frames for reset environments so prior episodes never leak."""
        if self._delay_steps <= 0:
            return
        if env_ids is None:
            if self._delay_depth is not None:
                self._delay_depth.fill_(float(self.cfg.max_depth))
            if self._delay_rgb is not None:
                self._delay_rgb.zero_()
            self._delay_ptr = 0
            return
        if env_ids.numel() == 0:
            return
        ids = env_ids.to(device=self.device, dtype=torch.long)
        if self._delay_depth is not None:
            # Fill all delay slots for reset envs with their fresh post-reset capture if available,
            # or max_depth until the next capture.
            fill_d = self._raw_depth[ids] if self._raw_depth is not None else float(self.cfg.max_depth)
            if isinstance(fill_d, torch.Tensor):
                self._delay_depth[:, ids] = fill_d.unsqueeze(0)
            else:
                self._delay_depth[:, ids] = fill_d
        if self._delay_rgb is not None:
            if self._raw_rgb is not None:
                self._delay_rgb[:, ids] = self._raw_rgb[ids].unsqueeze(0)
            else:
                self._delay_rgb[:, ids] = 0.0

    def render_preview_uint8(self, env_idx: int = 0, modality: str = "auto") -> np.ndarray:
        """Return an (H, W, 3) uint8 preview image suitable for Viser GUI or PNG export."""
        if not self._last_output:
            self.capture(force=True)
        use_rgb = (modality == "rgb") or (modality == "auto" and "rgb" in self._last_output)
        if use_rgb and "rgb" in self._last_output:
            img = self._last_output["rgb"][env_idx].detach().cpu().numpy()
            return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
        if "depth" in self._last_output:
            d = self._last_output["depth"][env_idx].detach().cpu().numpy()
            return depth_to_preview_rgb_uint8(d, self.cfg.min_depth, self.cfg.max_depth)
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None
