#!/usr/bin/env python3
"""Benchmark & Visual Sanity Check for Lagrange GPU Batch Vision (`lagrange.sensors`).

Measures real GPU throughput (physics + batch camera rendering) & peak VRAM on:
  1. G1 29-DoF 4-Topo Visual Locomotion (64x64 Depth, decimation=1 & 2, zero-XML raycast + native RenderContext)
  2. Franka Panda 4-Topo Manipulation (64x64 Wrist/Third-Person RGB-D via native MJWarp 4.1.0 RenderContext)

Optionally saves rendered Depth & RGB preview PNGs so camera angles, FOV, and object visibility
can be visually inspected right away.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from lagrange.sensors import (
    CameraCfg,
    CameraNoiseCfg,
    MultiBucketCameraManager,
    VisionEnvWrapper,
    build_camera_augmented_xml,
    depth_to_preview_rgb_uint8,
)
from lagrange.tasks.builtins import resolve_robot_xml


def _vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024.0**3))


def _save_png(path: Path, img_u8: np.ndarray) -> None:
    try:
        import imageio.v2 as imageio

        imageio.imwrite(str(path), img_u8)
    except Exception:
        try:
            from PIL import Image

            Image.fromarray(img_u8).save(str(path))
        except Exception:
            np.save(str(path.with_suffix(".npy")), img_u8)


def bench_g1_visual_locomotion(
    num_envs: int,
    steps: int,
    res: int,
    decimation: int,
    use_render_context: bool,
    save_dir: Path | None,
) -> Dict[str, Any]:
    from hetero_interactive_env import InteractiveBucketedEnv
    from humalab.core.bucketed_env import BucketSpec

    base_xml = resolve_robot_xml(["unitree_g1/g1_mocap_29dof.xml", "unitree_g1/xmls/g1.xml"])
    cam_cfg = CameraCfg.g1_chest_d435i(
        width=res,
        height=res,
        render_rgb=use_render_context,
        render_depth=True,
        render_decimation=decimation,
        mode=("mjwarp_render" if use_render_context else "mjwarp_raycast"),
    )
    xml_path = build_camera_augmented_xml(base_xml, [cam_cfg]) if use_render_context else base_xml

    n_f = int(round(num_envs * 0.50))
    n_r = int(round(num_envs * 0.20))
    n_c = int(round(num_envs * 0.20))
    n_b = num_envs - n_f - n_r - n_c
    n_b0 = n_f + n_c
    specs = [
        BucketSpec("b0_flat_cart", n_b0, "flat", 0, True, False, 32, 192, max(64, n_b0 * 32), "bucket",
                   tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair"),
        BucketSpec("b1_rough", n_r, "rough", 0, False, False, 32, 192, max(64, n_r * 32), "bucket"),
        BucketSpec("b2_box12", n_b, "flat", 12, False, False, 96, 384, max(64, n_b * 96), "bucket"),
    ]
    torch.cuda.reset_peak_memory_stats()
    env = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=xml_path)
    wrapped = VisionEnvWrapper(env, camera_cfg=cam_cfg, noise_cfg=CameraNoiseCfg.realsense_d435i(frame_delay_steps=1))
    wrapped.reset()

    act = torch.zeros((num_envs, env.num_actions), device="cuda:0", dtype=torch.float32)
    # Warmup
    for _ in range(5):
        wrapped.step(act)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for t in range(steps):
        act.fill_(0.15 * float(np.sin(0.2 * t)))
        res_step = wrapped.step(act)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    fps = (num_envs * steps) / max(dt, 1e-6)
    vis = wrapped.get_vision_obs()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        tag = f"g1_{cam_cfg.mode}_{res}x{res}"
        for b_i, b_name in enumerate(["flat_cart", "rough", "box12"]):
            d_img = wrapped.camera_manager.render_preview_uint8(b_i, 0, modality="depth")
            _save_png(save_dir / f"{tag}_{b_name}_depth.png", d_img)
            if "rgb" in vis:
                r_img = wrapped.camera_manager.render_preview_uint8(b_i, 0, modality="rgb")
                _save_png(save_dir / f"{tag}_{b_name}_rgb.png", r_img)

    stats = {
        "benchmark": f"g1_4topo_{cam_cfg.mode}",
        "num_envs": num_envs,
        "resolution": f"{res}x{res}",
        "decimation": decimation,
        "modes": wrapped.camera_manager.modes,
        "modalities": sorted(vis.keys()),
        "fps": round(fps, 1),
        "ms_per_step": round(1000.0 * dt / steps, 3),
        "torch_peak_vram_gb": round(_vram_gb(), 3),
        "depth_mean_m": round(float(vis["depth"].mean().item()), 3),
        "depth_min_m": round(float(vis["depth"].min().item()), 3),
        "depth_max_m": round(float(vis["depth"].max().item()), 3),
    }
    del wrapped, env
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def bench_franka_rgbd(
    num_envs: int,
    steps: int,
    res: int,
    decimation: int,
    save_dir: Path | None,
) -> Dict[str, Any]:
    import run_a1_franka_credible as franka_mod

    base_xml = resolve_robot_xml(["franka_emika_panda/panda_no_tendon.xml"])
    cam_wrist = CameraCfg.franka_wrist_rgbd(
        width=res, height=res, render_rgb=True, render_depth=True, render_decimation=decimation, mode="mjwarp_render"
    )
    cam_third = CameraCfg.franka_third_person(
        width=res, height=res, render_rgb=True, render_depth=True, render_decimation=decimation, mode="mjwarp_render"
    )
    xml_path = build_camera_augmented_xml(base_xml, [cam_wrist, cam_third])

    orig_resolver = franka_mod._resolve_franka_xml
    franka_mod._resolve_franka_xml = lambda: xml_path
    try:
        torch.cuda.reset_peak_memory_stats()
        env = franka_mod.build_franka_4topo_system("lagrange_autocal", num_envs=num_envs, seed=42)
    finally:
        franka_mod._resolve_franka_xml = orig_resolver

    wrapped = VisionEnvWrapper(env, camera_cfg=cam_third)
    wrapped.reset()

    act = torch.zeros((num_envs, env.num_actions), device="cuda:0", dtype=torch.float32)
    for _ in range(5):
        wrapped.step(act)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for t in range(steps):
        act.fill_(0.15 * float(np.sin(0.2 * t)))
        res_step = wrapped.step(act)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    fps = (num_envs * steps) / max(dt, 1e-6)
    vis = wrapped.get_vision_obs()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for b_i, b_name in enumerate(["cube1_drawer", "clutter6", "pile16"]):
            _save_png(save_dir / f"franka_rgbd_{res}x{res}_{b_name}_rgb.png", wrapped.camera_manager.render_preview_uint8(b_i, 0, modality="rgb"))
            _save_png(save_dir / f"franka_rgbd_{res}x{res}_{b_name}_depth.png", wrapped.camera_manager.render_preview_uint8(b_i, 0, modality="depth"))

    stats = {
        "benchmark": "franka_4topo_mjwarp_render_rgbd",
        "num_envs": num_envs,
        "resolution": f"{res}x{res}",
        "decimation": decimation,
        "modes": wrapped.camera_manager.modes,
        "modalities": sorted(vis.keys()),
        "fps": round(fps, 1),
        "ms_per_step": round(1000.0 * dt / steps, 3),
        "torch_peak_vram_gb": round(_vram_gb(), 3),
        "depth_mean_m": round(float(vis["depth"].mean().item()), 3),
        "rgb_mean": round(float(vis["rgb"].mean().item()), 3),
    }
    del wrapped, env
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Lagrange multi-bucket GPU batch camera rendering.")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--save-previews", type=str, default=None)
    args = ap.parse_args()

    save_dir = Path(args.save_previews) if args.save_previews else None
    results = []
    results.append(bench_g1_visual_locomotion(args.num_envs, args.steps, args.res, decimation=2, use_render_context=False, save_dir=save_dir))
    results.append(bench_g1_visual_locomotion(args.num_envs, args.steps, args.res, decimation=2, use_render_context=True, save_dir=save_dir))
    results.append(bench_g1_visual_locomotion(args.num_envs, args.steps, args.res, decimation=1, use_render_context=True, save_dir=None))
    results.append(bench_franka_rgbd(args.num_envs, args.steps, args.res, decimation=1, save_dir=save_dir))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
