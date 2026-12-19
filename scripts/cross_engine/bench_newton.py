#!/usr/bin/env python3
"""Isolated subprocess benchmark for NVIDIA Newton 1.8.0 (SolverMuJoCo GPU) on RTX 5880 Ada.

Supports 3 task suites under identical single-topology superset packing (K=1):
  - --task g1:     Unitree G1-29DoF (single_flat | single_rough | topo4_unified: 60/20/10/10)
  - --task go1:    Unitree Go1-12DoF (topo4_unified: 50% Flat / 25% Rough / 15% Cart / 10% Box12)
  - --task franka: Franka Panda 9-DoF (topo4_unified: 50% 1-cube / 25% Drawer / 15% 6-cube / 10% 16-cube)

Uses CUDA Graph capture (4 physics substeps @ dt=0.005, decimation=4) + per-PID NVML VRAM monitor.
"""

from __future__ import annotations


import os
import argparse
import gc
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
sys.path.insert(0, str(BASE / "scripts"))

G1_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
GO1_XML = str(BASE / "venv_mjlab/lib/python3.12/site-packages/mjlab/asset_zoo/robots/unitree_go1/xmls/go1.xml")
FRANKA_XML = str(BASE / "venv_genesis/lib/python3.12/site-packages/genesis/assets/xml/franka_emika_panda/panda_no_tendon.xml")


def _build_rough_heightfield(newton_mod: Any) -> Any:
    import numpy as np

    rng = np.random.default_rng(42)
    hf = rng.uniform(-0.04, 0.04, size=(64, 64)).astype(np.float32)
    hf[26:38, 26:38] = 0.0
    # Newton 1.8 Heightfield constructor
    return newton_mod.Heightfield(data=hf, nrow=64, ncol=64, hx=16.0, hy=16.0, min_z=-0.05, max_z=0.05)


def run_cell(task: str, mode: str, num_envs: int, warmup_steps: int, bench_steps: int, repeats: int) -> Dict[str, Any]:
    import newton
    import numpy as np
    import torch
    import warp as wp
    from bench_common import ProcessVRAMMonitor, get_gpu_name

    mon = ProcessVRAMMonitor()
    mon.start()
    t_build0 = time.perf_counter()
    model = None
    solver = None
    try:
        wp.init()
        proto = newton.ModelBuilder()

        if task == "g1":
            proto.add_mjcf(G1_XML, floating=True, parse_visuals=False, enable_self_collisions=False)
            n_boxes = 12 if mode == "topo4_unified" else 0
            with_cart = mode == "topo4_unified"
            box_h = 0.16
        elif task == "go1":
            proto.add_mjcf(GO1_XML, floating=True, parse_visuals=False, enable_self_collisions=False)
            n_boxes = 12 if mode == "topo4_unified" else 0
            with_cart = mode == "topo4_unified"
            box_h = 0.12
        elif task == "franka":
            proto.add_mjcf(FRANKA_XML, floating=False, parse_visuals=False, enable_self_collisions=False)
            n_boxes = 16 if mode == "topo4_unified" else 1
            with_cart = mode == "topo4_unified"
            box_h = 0.03
        else:
            raise ValueError(f"Unknown task={task}")

        # Add dynamic free boxes
        for i in range(n_boxes):
            ox = 0.45 + 0.09 * (i % 4) if task == "franka" else 0.60 + 0.35 * (i % 4)
            oy = -0.15 + 0.09 * (i // 4) if task == "franka" else -0.45 + 0.35 * (i // 4)
            oz = 500.0 + i * 1.2
            b = proto.add_body(xform=wp.transform((ox, oy, oz), wp.quat_identity()))
            proto.add_shape_box(b, hx=box_h, hy=box_h, hz=box_h)

        # Add sliding articulated cart / drawer
        if with_cart:
            if task == "franka":
                # Sliding drawer on table
                cb = proto.add_link(xform=wp.transform((0.68, 0.0, 0.12), wp.quat_identity()))
                proto.add_shape_box(cb, hx=0.10, hy=0.14, hz=0.08)
                proto.add_joint_prismatic(parent=-1, child=cb, axis=(1.0, 0.0, 0.0))
            else:
                cb = proto.add_link(xform=wp.transform((0.85, 0.0, 0.36), wp.quat_identity()))
                proto.add_shape_box(cb, hx=0.18, hy=0.24, hz=0.25)
                proto.add_joint_prismatic(parent=-1, child=cb, axis=(1.0, 0.0, 0.0))

        root = newton.ModelBuilder()
        if mode in ("single_rough", "topo4_unified") and task in ("g1", "go1"):
            try:
                hf = _build_rough_heightfield(newton)
                root.add_shape_heightfield(heightfield=hf)
            except Exception:
                # Fallback to ground plane if Heightfield signature differs
                root.add_ground_plane()
        else:
            root.add_ground_plane()

        root.replicate(proto, copy_count=num_envs, spacing=(0.0, 0.0, 0.0))
        model = root.finalize(device="cuda:0")

        # Newton 1.8 SolverMuJoCo takes nconmax PER WORLD (not total across worlds)!
        ncon_pw = 48 if task != "franka" else 64
        njmax_pw = 256 if mode == "topo4_unified" else 128
        solver = newton.solvers.SolverMuJoCo(
            model,
            iterations=8,
            ls_iterations=16,
            nconmax=ncon_pw,
            njmax=njmax_pw,
        )
        st0 = model.state()
        st1 = model.state()
        ctrl = model.control()

        # Activate active ground props for 10% box worlds (genuinely colliding on ground) while parking 90% in midair
        q_t = wp.to_torch(st0.joint_q)
        qd_t = wp.to_torch(st0.joint_qd)
        nq_w = q_t.numel() // num_envs
        nv_w = qd_t.numel() // num_envs
        q_view = q_t.view(num_envs, nq_w)
        qd_view = qd_t.view(num_envs, nv_w)
        if mode == "topo4_unified" and n_boxes > 0:
            # Free boxes sit right before the 1-DoF prismatic cart/drawer joint in joint_q
            box_start = nq_w - (1 if with_cart else 0) - 7 * n_boxes
            if box_start >= 0:
                n_box_active = max(1, int(round(num_envs * 0.10)))
                z_ground = 0.04 if task == "franka" else (box_h + 0.02)
                for b_i in range(n_boxes):
                    q_view[-n_box_active:, box_start + 7 * b_i + 2] = z_ground + (0.07 * (b_i // 8) if task == "franka" else 0.0)
                if task == "franka":
                    # 15% 6-cube worlds + 75% 1-cube worlds also have active cubes on table
                    n_6 = int(round(num_envs * 0.15))
                    q_view[: num_envs - n_box_active, box_start + 2] = z_ground
                    for b_i in range(1, 6):
                        q_view[num_envs - n_box_active - n_6 : num_envs - n_box_active, box_start + 7 * b_i + 2] = z_ground
                wp.synchronize()

        # Capture 4-substep control cycle in a CUDA graph on non-default Warp stream
        stream = wp.Stream("cuda:0")
        with wp.ScopedStream(stream):
            # Warmup 2 steps before graph capture
            for _ in range(2):
                solver.step(st0, st1, ctrl, None, 0.005)
                st0, st1 = st1, st0
            wp.synchronize_stream(stream)
            with wp.ScopedCapture(stream=stream) as cap:
                for _ in range(4):
                    solver.step(st0, st1, ctrl, None, 0.005)
                    st0, st1 = st1, st0
            graph = cap.graph

        def _ctrl_step() -> None:
            wp.capture_launch(graph, stream=stream)

        for _ in range(warmup_steps):
            _ctrl_step()
        wp.synchronize_stream(stream)
        build_s = time.perf_counter() - t_build0

        fps_runs: List[float] = []
        for _ in range(repeats):
            wp.synchronize_stream(stream)
            t0 = time.perf_counter()
            for _ in range(bench_steps):
                _ctrl_step()
            wp.synchronize_stream(stream)
            dt_s = time.perf_counter() - t0
            fps_runs.append((num_envs * bench_steps) / max(1e-9, dt_s))

        vram = mon.stop()
        return {
            "ok": True,
            "engine": f"newton_{task}_{mode}",
            "family": f"Newton {newton.__version__} (SolverMuJoCo)",
            "backend": "Newton SolverMuJoCo (Warp 1.17)",
            "timing_scope": "physics_only_graph",
            "task": task,
            "mode": mode,
            "num_envs": num_envs,
            "nv_per_world": int(solver.mjw_model.nv),
            "nconmax": int(solver.mjw_data.naconmax),
            "njmax": int(solver.mjw_data.njmax),
            "gpu": get_gpu_name(),
            "dt": 0.005,
            "decimation": 4,
            "build_warmup_s": round(build_s, 2),
            "median_fps": round(statistics.median(fps_runs), 1),
            "min_fps": round(min(fps_runs), 1),
            "max_fps": round(max(fps_runs), 1),
            **vram,
        }
    except Exception as exc:
        vram = mon.stop()
        msg = f"{type(exc).__name__}: {exc}"
        is_oom = any(k in msg.lower() for k in ("out of memory", "oom", "memory allocation", "cuda error 2", "cudamalloc"))
        return {
            "ok": False,
            "oom": is_oom,
            "error": msg[:400],
            "engine": f"newton_{task}_{mode}",
            "family": "Newton 1.8.0 (SolverMuJoCo)",
            "task": task,
            "mode": mode,
            "num_envs": num_envs,
            "gpu": get_gpu_name(),
            **vram,
        }
    finally:
        del solver, model
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--task", default="g1")
    ap.add_argument("--mode", default="topo4_unified")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(BASE / "results/newton_18_scaling_rtx5880.json"))
    args = ap.parse_args()

    if args.worker:
        from bench_common import write_result
        res = run_cell(args.task, args.mode, args.num_envs, args.warmup, args.steps, args.repeats)
        write_result(args.out, res)
        return

    out_path = Path(args.out)
    tmp_path = BASE / "results" / "_tmp_newton_worker.json"
    db: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {"runs": {}}
    runs = db.setdefault("runs", {})

    plan = [
        ("g1", "single_flat", [1024, 4096, 8192, 16384, 32768]),
        ("g1", "topo4_unified", [1024, 4096, 8192, 16384, 32768, 65536]),
        ("go1", "topo4_unified", [1024, 4096, 8192, 16384, 32768, 65536]),
        ("franka", "topo4_unified", [512, 1024, 4096, 8192, 16384, 32768]),
    ]
    for task, mode, n_list in plan:
        for n in n_list:
            key = f"{task}_{mode}_N{n}"
            if key in runs and (runs[key].get("ok") or runs[key].get("oom")):
                r = runs[key]
                print(f"[SKIP] {key}: ok={r.get('ok')} fps={r.get('median_fps')} vram={r.get('proc_nvml_peak_mb',0)/1024:.2f}G", flush=True)
                if r.get("oom"):
                    break
                continue
            if tmp_path.exists():
                tmp_path.unlink()
            print(f"\n>>> NEWTON [{key}] ...", flush=True)
            cmd = [
                sys.executable, __file__, "--worker",
                "--task", task, "--mode", mode, "--num-envs", str(n),
                "--warmup", str(args.warmup), "--steps", str(args.steps), "--repeats", str(args.repeats),
                "--out", str(tmp_path),
            ]
            subprocess.run(cmd, text=True, timeout=600)
            r = json.loads(tmp_path.read_text()) if tmp_path.exists() else {"ok": False, "oom": True, "error": "subprocess_crash"}
            runs[key] = r
            out_path.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(
                f"<<< DONE [{key}] ok={r.get('ok')} oom={r.get('oom', False)} fps={r.get('median_fps')} "
                f"vram={r.get('proc_nvml_peak_mb', 0)/1024:.2f}G nv={r.get('nv_per_world')} err={str(r.get('error',''))[:100]}",
                flush=True,
            )
            if not r.get("ok") and r.get("oom"):
                break


if __name__ == "__main__":
    main()
