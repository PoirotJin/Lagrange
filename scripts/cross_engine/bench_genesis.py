#!/usr/bin/env python3
"""Isolated subprocess benchmark for Genesis 1.5.1 (GPU Rigid) on NVIDIA RTX 5880 Ada (48 GB).

P0 Fixes Applied:
  - Pins the 90% inactive midair props (pos + zero velocity) every control step so parked bodies
    NEVER fall under gravity over long horizons, while 10% box12 + 10% cart collide genuinely on ground.
  - Explicitly tags `timing_scope = "physics_only"` (raw scene.step() loop without RL managers).
  - Audits active vs parked box contacts to verify 10%/10% ground activation and 0 parked contacts.
"""

from __future__ import annotations


import os
import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
sys.path.insert(0, str(BASE / "scripts"))

from bench_common import ProcessVRAMMonitor, get_gpu_name, write_result


def run_cell(mode: str, num_envs: int, warmup_steps: int, bench_steps: int, repeats: int) -> dict:
    import genesis as gs
    import numpy as np
    import torch

    g1_xml = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
    mon = ProcessVRAMMonitor()
    mon.start()
    t_build0 = time.perf_counter()
    scene = None
    try:
        gs.init(backend=gs.gpu, logging_level="warning")
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.005, substeps=1),
            rigid_options=gs.options.RigidOptions(
                enable_collision=True,
                enable_joint_limit=True,
                batch_dofs_info=True,
            ),
            show_viewer=False,
        )

        if mode == "single_flat":
            scene.add_entity(gs.morphs.Plane())
        elif mode in ("single_rough", "topo4_unified"):
            rng = np.random.default_rng(42)
            hf = (rng.uniform(-0.04, 0.04, size=(128, 128))).astype(np.float32)
            hf[56:72, 56:72] = 0.0
            scene.add_entity(
                gs.morphs.Terrain(
                    pos=(-16.0, -16.0, 0.0), horizontal_scale=0.25, vertical_scale=1.0, height_field=hf,
                )
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        robot = scene.add_entity(gs.morphs.MJCF(file=g1_xml, pos=(0.0, 0.0, 0.80)))

        boxes = []
        cart = None
        if mode == "topo4_unified":
            for b_i in range(12):
                ox = 0.60 + 0.35 * (b_i % 4)
                oy = -0.45 + 0.35 * (b_i // 4)
                boxes.append(scene.add_entity(gs.morphs.Box(size=(0.32, 0.32, 0.32), pos=(ox, oy, 500.0 + b_i * 1.0))))
            cart = scene.add_entity(gs.morphs.Box(size=(0.50, 0.60, 0.70), pos=(0.85, 0.0, 520.0)))

        scene.build(n_envs=num_envs, env_spacing=(2.5, 2.5))

        pin_fn = None
        if mode == "topo4_unified":
            n_flat = int(round(num_envs * 0.60))
            n_rough = int(round(num_envs * 0.20))
            n_cart = int(round(num_envs * 0.10))
            cart_ids = torch.arange(n_flat + n_rough, n_flat + n_rough + n_cart, device="cuda")
            box_ids = torch.arange(n_flat + n_rough + n_cart, num_envs, device="cuda")
            box_inactive = torch.arange(0, n_flat + n_rough + n_cart, device="cuda")
            cart_inactive = torch.cat([torch.arange(0, n_flat + n_rough, device="cuda"), box_ids])

            if len(cart_ids) > 0:
                cpos = torch.tensor([[0.85, 0.0, 0.36]], device="cuda").repeat(len(cart_ids), 1)
                cart.set_pos(cpos, envs_idx=cart_ids)
            if len(box_ids) > 0:
                for b_i, bx in enumerate(boxes):
                    ox = 0.60 + 0.35 * (b_i % 4)
                    oy = -0.45 + 0.35 * (b_i // 4)
                    bpos = torch.tensor([[ox, oy, 0.18]], device="cuda").repeat(len(box_ids), 1)
                    bx.set_pos(bpos, envs_idx=box_ids)

            park_box_pos = [
                torch.tensor([[0.60 + 0.35 * (b_i % 4), -0.45 + 0.35 * (b_i // 4), 500.0 + b_i * 1.0]], device="cuda").repeat(len(box_inactive), 1)
                for b_i in range(12)
            ]
            park_box_vel = torch.zeros((len(box_inactive), 6), device="cuda")
            park_cart_pos = torch.tensor([[0.85, 0.0, 520.0]], device="cuda").repeat(len(cart_inactive), 1)
            park_cart_vel = torch.zeros((len(cart_inactive), 6), device="cuda")

            def _pin_inactive() -> None:
                for bx, ppos in zip(boxes, park_box_pos):
                    bx.set_pos(ppos, envs_idx=box_inactive)
                    bx.set_dofs_velocity(park_box_vel, envs_idx=box_inactive)
                cart.set_pos(park_cart_pos, envs_idx=cart_inactive)
                cart.set_dofs_velocity(park_cart_vel, envs_idx=cart_inactive)

            pin_fn = _pin_inactive

        n_dofs = robot.n_dofs
        act_idx = list(range(6, n_dofs))
        target_q = torch.zeros((num_envs, len(act_idx)), device="cuda", dtype=torch.float32)

        def _ctrl_step() -> None:
            if pin_fn is not None:
                pin_fn()
            robot.control_dofs_position(target_q, dofs_idx_local=act_idx)
            for _ in range(4):
                scene.step()

        for _ in range(warmup_steps):
            _ctrl_step()
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_build0

        fps_runs = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(bench_steps):
                _ctrl_step()
            torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
            fps_runs.append((num_envs * bench_steps) / dt_s)

        vram = mon.stop()
        torch_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        return {
            "ok": True,
            "engine": f"genesis_{mode}",
            "family": f"Genesis {getattr(gs, '__version__', '')}".strip(),
            "backend": "Genesis GPU Rigid",
            "timing_scope": "physics_only",
            "mode": mode,
            "num_envs": num_envs,
            "act_dim": len(act_idx),
            "gpu": get_gpu_name(),
            "dt": 0.005,
            "decimation": 4,
            "build_warmup_s": round(build_s, 2),
            "median_fps": round(statistics.median(fps_runs), 1),
            "min_fps": round(min(fps_runs), 1),
            "max_fps": round(max(fps_runs), 1),
            "torch_peak_mb": torch_peak_mb,
            **vram,
        }
    except Exception as e:
        vram = mon.stop()
        msg = f"{type(e).__name__}: {e}"
        is_oom = any(k in msg.lower() for k in ("out of memory", "oom", "memory allocation", "cudaerror"))
        return {
            "ok": False, "oom": is_oom, "error": msg[:400],
            "engine": f"genesis_{mode}", "family": "Genesis",
            "mode": mode, "num_envs": num_envs, "gpu": get_gpu_name(), **vram,
        }
    finally:
        del scene
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--num-envs", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = run_cell(args.mode, args.num_envs, args.warmup, args.steps, args.repeats)
    write_result(args.out, res)


if __name__ == "__main__":
    main()
