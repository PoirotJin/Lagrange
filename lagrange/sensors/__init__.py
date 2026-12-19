"""GPU-native batch camera sensors & multi-bucket rendering for Lagrange."""

from .camera import (
    CAMERA_PRESETS,
    BucketCameraSensor,
    CameraCfg,
    CameraNoiseCfg,
    build_camera_augmented_xml,
    depth_to_preview_rgb_uint8,
    inject_cameras_into_spec,
    look_at_xyaxes,
    resolve_camera_preset,
)
from .multi_bucket_camera import MultiBucketCameraManager, VisionEnvWrapper

__all__ = [
    "CAMERA_PRESETS",
    "CameraCfg",
    "CameraNoiseCfg",
    "BucketCameraSensor",
    "MultiBucketCameraManager",
    "VisionEnvWrapper",
    "inject_cameras_into_spec",
    "build_camera_augmented_xml",
    "depth_to_preview_rgb_uint8",
    "look_at_xyaxes",
    "resolve_camera_preset",
]
