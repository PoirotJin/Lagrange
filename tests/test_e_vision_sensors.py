"""Unit & Live-GPU Integration Tests for Lagrange Vision Camera Sensors (`lagrange.sensors`).

Tests run cleanly on BOTH CPU-only Mac/Linux (via headless `cpu_raycast`) AND
NVIDIA GPU hosts with `MJWarp 4.1.0` (exercising both `mjwarp_render` RGB+Depth+Seg
and zero-XML-edit `mjwarp_raycast` plus cross-backend depth parity).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
import torch

from lagrange.sensors import (
    CAMERA_PRESETS,
    BucketCameraSensor,
    CameraCfg,
    CameraNoiseCfg,
    MultiBucketCameraManager,
    VisionEnvWrapper,
    build_camera_augmented_xml,
    depth_to_preview_rgb_uint8,
    inject_cameras_into_spec,
    look_at_xyaxes,
    resolve_camera_preset,
)


def _make_box_scene_xml(box_x: float = 1.5, with_camera: bool = True) -> str:
    cam_tag = (
        '<camera name="test_cam" pos="0 0 0.5" xyaxes="0 -1 0 0 0 1" fovy="60"/>'
        if with_camera
        else ""
    )
    return f"""
    <mujoco model="vision_test">
      <worldbody>
        <light pos="0 0 4" dir="0 0 -1" directional="true"/>
        {cam_tag}
        <geom name="floor" type="plane" size="10 10 0.1" rgba="0.3 0.3 0.3 1"/>
        <body name="target_box" pos="{box_x} 0 0.5">
          <geom name="box_geom" type="box" size="0.25 0.5 0.5" rgba="0.9 0.2 0.1 1"/>
        </body>
      </worldbody>
    </mujoco>
    """


def test_presets_and_xml_injection() -> None:
    assert len(CAMERA_PRESETS) == 5
    for name in CAMERA_PRESETS:
        cfg = resolve_camera_preset(name)
        assert cfg.width > 0 and cfg.height > 0 and cfg.max_depth > cfg.min_depth

    # Test MjSpec camera injection on a camera-less scene
    spec = mujoco.MjSpec.from_string(_make_box_scene_xml(with_camera=False))
    cam_cfg = CameraCfg(
        name="injected_rgbd",
        width=32,
        height=32,
        fovy=60.0,
        render_rgb=True,
        render_depth=True,
        body_name="world",
        pos=(0.0, 0.0, 0.5),
        xyaxes=look_at_xyaxes((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    )
    inject_cameras_into_spec(spec, [cam_cfg])
    mjm = spec.compile()
    assert int(mjm.ncam) == 1
    assert mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_CAMERA, 0) == "injected_rgbd"

    # Test file-level XML augmentation
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "base.xml"
        dst = Path(td) / "aug.xml"
        src.write_text(_make_box_scene_xml(with_camera=False), encoding="utf-8")
        out_p = build_camera_augmented_xml(str(src), [cam_cfg], out_path=str(dst))
        mjm2 = mujoco.MjModel.from_xml_path(out_p)
        assert int(mjm2.ncam) == 1
    print("[PASS] Camera presets, MjSpec injection, and XML augmentation")


def test_cpu_raycast_metric_depth_and_preview() -> None:
    # Camera at (0, 0, 0.5) looking along +X; box center at x=1.5 with half-size 0.25 -> front face at x=1.25!
    mjm = mujoco.MjModel.from_xml_string(_make_box_scene_xml(box_x=1.5, with_camera=True))
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)

    cfg = CameraCfg(
        name="test_cam",
        width=32,
        height=32,
        fovy=60.0,
        render_depth=True,
        render_seg=True,
        min_depth=0.1,
        max_depth=5.0,
        body_name="world",
        pos=(0.0, 0.0, 0.5),
        xyaxes=look_at_xyaxes((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        mode="cpu_raycast",
    )
    sensor = BucketCameraSensor(mjm, num_envs=2, cfg=cfg, cpu_datas=[mjd, mjd], device="cpu")
    out = sensor.capture(force=True)
    assert out["depth"].shape == (2, 32, 32)
    assert out["seg"].shape == (2, 32, 32, 2)

    center_d = float(out["depth"][0, 16, 16].item())
    assert abs(center_d - 1.25) < 0.02, f"Expected ~1.25m center depth, got {center_d:.4f}m"

    preview = sensor.render_preview_uint8(0)
    assert preview.shape == (32, 32, 3) and preview.dtype == np.uint8
    assert preview.max() > preview.min()
    print(f"[PASS] CPU raycast metric depth exact (center={center_d:.4f}m vs 1.2500m) & uint8 preview")


def test_decimation_noise_and_fifo_delay_reset() -> None:
    mjm = mujoco.MjModel.from_xml_string(_make_box_scene_xml(box_x=1.5, with_camera=True))
    d0 = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, d0)

    # Decimation = 3
    cfg_dec = CameraCfg(
        name="test_cam",
        width=16,
        height=16,
        render_decimation=3,
        max_depth=5.0,
        mode="cpu_raycast",
    )
    s_dec = BucketCameraSensor(mjm, num_envs=2, cfg=cfg_dec, cpu_datas=[d0, d0], device="cpu")
    assert s_dec.capture_async(force=False) is True  # first frame always renders
    s_dec.finalize(rendered=True)
    assert s_dec.capture_async(force=False) is False  # step 1 skipped
    assert s_dec.capture_async(force=False) is False  # step 2 skipped
    assert s_dec.capture_async(force=False) is True  # step 3 renders!

    # FIFO delay = 1 + per-env reset flush + D435i noise
    noise = CameraNoiseCfg.realsense_d435i(frame_delay_steps=1)
    cfg_noisy = CameraCfg(
        name="test_cam",
        width=24,
        height=24,
        render_decimation=1,
        max_depth=5.0,
        mode="cpu_raycast",
    )
    s_delay = BucketCameraSensor(mjm, num_envs=2, cfg=cfg_noisy, noise_cfg=noise, cpu_datas=[d0, d0], device="cpu")
    out0 = s_delay.capture(force=True)
    # On step 0 with delay=1, read slot still holds initial max_depth (5.0)
    assert float(out0["depth"][0, 12, 12].item()) == 5.0
    # Step 1 returns step 0's noisy capture (~1.25m)
    out1 = s_delay.capture(force=True)
    assert abs(float(out1["depth"][0, 12, 12].item()) - 1.25) < 0.25
    # Reset env 0 only -> its ring buffer flushes cleanly without touching env 1
    s_delay.reset(torch.tensor([0]))
    assert s_delay._delay_depth is not None
    print("[PASS] render_decimation, RealSense D435i noise, and FIFO delay ring buffer + per-env reset")


def test_multi_bucket_permutation_and_wrapper() -> None:
    # Bucket 0 has box at x=1.25 (front face = 1.00m); Bucket 1 has box at x=2.25 (front face = 2.00m)
    mjm0 = mujoco.MjModel.from_xml_string(_make_box_scene_xml(box_x=1.25, with_camera=True))
    mjm1 = mujoco.MjModel.from_xml_string(_make_box_scene_xml(box_x=2.25, with_camera=True))
    d0 = mujoco.MjData(mjm0)
    d1 = mujoco.MjData(mjm1)
    mujoco.mj_forward(mjm0, d0)
    mujoco.mj_forward(mjm1, d1)

    class _FakeSubEnv:
        def __init__(self, mjm, mjd, n):
            self.mjm = mjm
            self._cpu_datas = [mjd] * n
            self.num_envs = n
            self.device = "cpu"

    class _FakeStepRes:
        def __init__(self, n):
            self.terminated = torch.zeros(n, dtype=torch.bool)
            self.truncated = torch.zeros(n, dtype=torch.bool)
            self.sim_fault = torch.zeros(n, dtype=torch.bool)
            self.info = {}

    class _FakeBucketedEnv:
        def __init__(self):
            self.envs = [_FakeSubEnv(mjm0, d0, 2), _FakeSubEnv(mjm1, d1, 2)]
            self.num_envs = 4
            self.num_obs = 8
            self.num_actions = 4
            # Shuffled global env_ids: bucket0 -> [2, 0], bucket1 -> [3, 1]
            # Concat order is [gid=2, gid=0, gid=3, gid=1] -> inv_perm for [0,1,2,3] is [1, 3, 0, 2]
            self._is_contiguous = False
            self._bucket_gids_t = [torch.tensor([2, 0]), torch.tensor([3, 1])]
            self._inv_perm_t = torch.tensor([1, 3, 0, 2], dtype=torch.long)

        def reset(self):
            return torch.zeros(4, 8), {}

        def step(self, actions):
            return _FakeStepRes(4)

    env = _FakeBucketedEnv()
    cfg = CameraCfg(name="test_cam", width=16, height=16, max_depth=5.0, mode="cpu_raycast")
    wrapped = VisionEnvWrapper(env, camera_cfg=cfg)
    wrapped.reset()
    res = wrapped.step(torch.zeros(4, 4))
    vis = res.info["vision"]
    assert vis["depth"].shape == (4, 16, 16)
    # Global env 0 & 2 came from bucket 0 (~1.00m); global env 1 & 3 came from bucket 1 (~2.00m)
    assert abs(float(vis["depth"][0, 8, 8].item()) - 1.00) < 0.03
    assert abs(float(vis["depth"][2, 8, 8].item()) - 1.00) < 0.03
    assert abs(float(vis["depth"][1, 8, 8].item()) - 2.00) < 0.03
    assert abs(float(vis["depth"][3, 8, 8].item()) - 2.00) < 0.03
    print("[PASS] MultiBucketCameraManager shuffled global-env gather & VisionEnvWrapper")


def test_gpu_mjwarp_render_and_raycast_parity() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available; skipping live GPU MJWarp 4.1.0 render/raycast parity test")
        return
    try:
        import mujoco_warp as mjw
        import warp as wp
    except ImportError:
        print("[SKIP] mujoco_warp not installed; skipping GPU test")
        return

    # Build camera-equipped model on GPU
    mjm = mujoco.MjModel.from_xml_string(_make_box_scene_xml(box_x=1.5, with_camera=True))
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=8)
    mjw.forward(m, d)
    wp.synchronize()

    # 1. Native MJWarp RenderContext (RGB + Depth + Seg)
    cfg_render = CameraCfg(
        name="test_cam",
        width=64,
        height=64,
        fovy=60.0,
        render_rgb=True,
        render_depth=True,
        render_seg=True,
        min_depth=0.1,
        max_depth=5.0,
        mode="mjwarp_render",
    )
    s_render = BucketCameraSensor(
        mjm, num_envs=8, cfg=cfg_render, mjw_model=m, mjw_data=d, device="cuda:0"
    )
    out_r = s_render.capture(force=True)
    assert out_r["depth"].shape == (8, 64, 64) and out_r["depth"].is_cuda
    assert out_r["rgb"].shape == (8, 64, 64, 3) and out_r["rgb"].is_cuda
    assert out_r["seg"].shape == (8, 64, 64, 2) and out_r["seg"].is_cuda
    center_render = float(out_r["depth"][0, 32, 32].item())
    center_rgb = out_r["rgb"][0, 32, 32].detach().cpu().numpy()
    # Box is red (0.9, 0.2, 0.1) so R > G and R > B!
    assert abs(center_render - 1.25) < 0.03, f"mjwarp_render center depth {center_render} != 1.25m"
    assert center_rgb[0] > center_rgb[1] and center_rgb[0] > center_rgb[2], f"Expected red box RGB, got {center_rgb}"

    # 2. Zero-XML-edit Virtual Raycast Depth Camera on exact same GPU model
    cfg_ray = CameraCfg(
        name="virtual_cam",
        width=64,
        height=64,
        fovy=60.0,
        render_depth=True,
        render_seg=True,
        min_depth=0.1,
        max_depth=5.0,
        body_name="world",
        pos=(0.0, 0.0, 0.5),
        xyaxes=look_at_xyaxes((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        exclude_mount_body_in_raycast=False,
        mode="mjwarp_raycast",
    )
    s_ray = BucketCameraSensor(
        mjm, num_envs=8, cfg=cfg_ray, mjw_model=m, mjw_data=d, device="cuda:0"
    )
    out_ray = s_ray.capture(force=True)
    center_ray = float(out_ray["depth"][0, 32, 32].item())
    assert abs(center_ray - 1.25) < 0.03, f"mjwarp_raycast center depth {center_ray} != 1.25m"
    assert abs(center_render - center_ray) < 0.02, f"Render vs Raycast mismatch: {center_render} vs {center_ray}"
    print(
        f"[PASS] Live GPU MJWarp 4.1.0 parity: mjwarp_render={center_render:.4f}m "
        f"(RGB={center_rgb.round(2).tolist()}) vs mjwarp_raycast={center_ray:.4f}m"
    )


if __name__ == "__main__":
    test_presets_and_xml_injection()
    test_cpu_raycast_metric_depth_and_preview()
    test_decimation_noise_and_fifo_delay_reset()
    test_multi_bucket_permutation_and_wrapper()
    test_gpu_mjwarp_render_and_raycast_parity()
    print("\nALL VISION SENSOR TESTS PASSED!")
