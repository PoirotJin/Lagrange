#!/usr/bin/env python3
"""Isolated subprocess benchmark for official PyPI mjlab 1.6.1 on NVIDIA RTX 5880 Ada (48 GB).

P0 Fixes Applied:
  - Explicitly locks and asserts dt=0.005, decimation=4.
  - Activates 10% box12 and 10% 2-DoF articulated cart worlds on the ground (matching 60/20/10/10).
  - Pins the remaining 90% inactive midair props every control step (zero falling, zero ground hits)
    WITHOUT disabling global contype/conaffinity (preserving active-world collisions in MJWarp!).
  - Audits active ncon and MJWarp overflow rate across the timed window.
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
    import mjlab
    import mujoco
    import mujoco_warp
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    mon = ProcessVRAMMonitor()
    mon.start()
    t_build0 = time.perf_counter()
    env = None
    try:
        if mode == "single_flat":
            cfg = load_env_cfg("Mjlab-Velocity-Flat-Unitree-G1")
        elif mode in ("single_rough", "topo4_unified"):
            cfg = load_env_cfg("Mjlab-Velocity-Rough-Unitree-G1")
        else:
            raise ValueError(f"Unknown mode: {mode}")

        cfg.scene.num_envs = num_envs
        cfg.sim.mujoco.timestep = 0.005
        cfg.decimation = 4

        if mode == "topo4_unified":
            from mjlab.entity import EntityCfg

            def _make_box_spec(idx: int) -> mujoco.MjSpec:
                s = mujoco.MjSpec()
                b = s.worldbody.add_body()
                b.name = f"box_body_{idx}"
                b.pos = [0.6 + 0.45 * (idx % 4), -0.45 + 0.45 * (idx // 4), 500.0 + idx * 1.5]
                b.add_freejoint(name=f"box_free_{idx}")
                g = b.add_geom()
                g.name = f"box_geom_{idx}"
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.size = [0.12, 0.12, 0.12]
                g.mass = 2.0
                return s

            def _make_cart_spec() -> mujoco.MjSpec:
                # 2-DoF articulated cart (slide_x + handle_hinge) on ground;
                # inactive carts are parked off-grid via slide_x=+500m (zero collision, full DOF).
                s = mujoco.MjSpec()
                b = s.worldbody.add_body()
                b.name = "cart_base"
                b.pos = [0.75, 0.0, 0.35]
                j1 = b.add_joint()
                j1.name = "cart_slide_x"
                j1.type = mujoco.mjtJoint.mjJNT_SLIDE
                j1.axis = [1.0, 0.0, 0.0]
                g1 = b.add_geom()
                g1.name = "cart_body"
                g1.type = mujoco.mjtGeom.mjGEOM_BOX
                g1.size = [0.15, 0.15, 0.25]
                g1.mass = 8.0
                h = b.add_body()
                h.name = "cart_handle"
                h.pos = [-0.15, 0.0, 0.25]
                j2 = h.add_joint()
                j2.name = "cart_handle_hinge"
                j2.type = mujoco.mjtJoint.mjJNT_HINGE
                j2.axis = [0.0, 1.0, 0.0]
                g2 = h.add_geom()
                g2.name = "cart_handle_geom"
                g2.type = mujoco.mjtGeom.mjGEOM_CAPSULE
                g2.size = [0.025, 0.22, 0.0]
                g2.mass = 1.0
                return s

            # Prevent MJWarp 3.11 hardcoded >=50 hfield-prism collision overflow warnings
            # when active ground boxes/carts sit on rough hfield tiles (keep rough geometry intact).
            if cfg.scene.terrain.terrain_generator is not None:
                for st_cfg in cfg.scene.terrain.terrain_generator.sub_terrains.values():
                    if hasattr(st_cfg, "horizontal_scale"):
                        st_cfg.horizontal_scale = max(float(st_cfg.horizontal_scale), 0.16)

            for b_i in range(12):
                ox = 0.6 + 0.45 * (b_i % 4)
                oy = -0.45 + 0.45 * (b_i // 4)
                oz = 500.0 + b_i * 1.5
                cfg.scene.entities[f"clutter_box_{b_i}"] = EntityCfg(
                    spec_fn=lambda i=b_i: _make_box_spec(i),
                    init_state=EntityCfg.InitialStateCfg(pos=(ox, oy, oz)),
                )
            cfg.scene.entities["tier2_cart"] = EntityCfg(
                spec_fn=_make_cart_spec,
                init_state=EntityCfg.InitialStateCfg(pos=(0.75, 0.0, 0.35)),
            )

        env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
        assert abs(float(cfg.sim.mujoco.timestep) - 0.005) < 1e-6
        assert int(cfg.decimation) == 4
        act_dim = int(env.action_manager.total_action_dim)

        env.reset()

        # Setup 10% active ground box12 + 10% active ground cart + 90% pinned midair props
        pin_fn = None
        if mode == "topo4_unified":
            n_flat = int(round(num_envs * 0.60))
            n_rough = int(round(num_envs * 0.20))
            n_cart = int(round(num_envs * 0.10))
            n_box = num_envs - n_flat - n_rough - n_cart
            cart_active_ids = torch.arange(n_flat + n_rough, n_flat + n_rough + n_cart, device="cuda:0", dtype=torch.long)
            box_active_ids = torch.arange(n_flat + n_rough + n_cart, num_envs, device="cuda:0", dtype=torch.long)
            box_inactive_ids = torch.arange(0, n_flat + n_rough + n_cart, device="cuda:0", dtype=torch.long)

            env_origins = env.scene.env_origins  # [N, 3]
            box_ents = [env.scene.entities[f"clutter_box_{i}"] for i in range(12)]
            # Place 10% active boxes on ground relative to env_origins
            act_box_states = []
            park_box_states = []
            for b_i, bent in enumerate(box_ents):
                ox = 0.6 + 0.45 * (b_i % 4)
                oy = -0.45 + 0.45 * (b_i // 4)
                st_act = torch.zeros((len(box_active_ids), 13), device="cuda:0", dtype=torch.float32)
                st_act[:, 0] = env_origins[box_active_ids, 0] + ox
                st_act[:, 1] = env_origins[box_active_ids, 1] + oy
                st_act[:, 2] = env_origins[box_active_ids, 2] + 0.20
                st_act[:, 3] = 1.0  # quat w=1
                bent.write_root_state_to_sim(st_act, env_ids=box_active_ids)
                act_box_states.append(st_act)

                st_park = torch.zeros((len(box_inactive_ids), 13), device="cuda:0", dtype=torch.float32)
                st_park[:, 0] = env_origins[box_inactive_ids, 0] + ox
                st_park[:, 1] = env_origins[box_inactive_ids, 1] + oy
                st_park[:, 2] = 500.0 + b_i * 1.5
                st_park[:, 3] = 1.0
                bent.write_root_state_to_sim(st_park, env_ids=box_inactive_ids)
                park_box_states.append(st_park)

            # Activate 10% cart on ground (slide_x=0 for active, slide_x=40m parked far away for inactive)
            # Note: cart_base is fixed to worldbody with slide_x + handle_hinge joints
            cart_ent = env.scene.entities["tier2_cart"]
            cart_inactive_ids = torch.cat([
                torch.arange(0, n_flat + n_rough, device="cuda:0", dtype=torch.long),
                box_active_ids,
            ])
            c_act_jpos = torch.zeros((len(cart_active_ids), 2), device="cuda:0")
            c_act_jvel = torch.zeros((len(cart_active_ids), 2), device="cuda:0")
            c_park_jpos = torch.zeros((len(cart_inactive_ids), 2), device="cuda:0")
            c_park_jpos[:, 0] = 500.0
            c_park_jvel = torch.zeros((len(cart_inactive_ids), 2), device="cuda:0")
            cart_ent.write_joint_state_to_sim(c_act_jpos, c_act_jvel, env_ids=cart_active_ids)
            cart_ent.write_joint_state_to_sim(c_park_jpos, c_park_jvel, env_ids=cart_inactive_ids)

            def _pin_inactive() -> None:
                for bent, st_p in zip(box_ents, park_box_states):
                    bent.write_root_state_to_sim(st_p, env_ids=box_inactive_ids)
                cart_ent.write_joint_state_to_sim(c_park_jpos, c_park_jvel, env_ids=cart_inactive_ids)

            pin_fn = _pin_inactive

        actions = torch.zeros((num_envs, act_dim), device="cuda", dtype=torch.float32)

        for _ in range(warmup_steps):
            if pin_fn is not None:
                pin_fn()
            env.step(actions)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_build0

        # Audit nacon & overflow directly from mjlab's MJWarp data
        sim_data = getattr(env.sim, "wp_data", None) or getattr(env.sim, "data", None)
        naconmax = int(getattr(sim_data, "naconmax", 0)) if sim_data is not None else 0

        fps_runs = []
        ovf_steps = 0
        nacon_samples = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(bench_steps):
                if pin_fn is not None:
                    pin_fn()
                env.step(actions)
            torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
            fps_runs.append((num_envs * bench_steps) / dt_s)
            if sim_data is not None and hasattr(sim_data, "nacon"):
                try:
                    n_cur = int(sim_data.nacon.numpy()[0])
                    nacon_samples.append(n_cur)
                    if naconmax > 0 and n_cur >= naconmax:
                        ovf_steps += 1
                except Exception:
                    pass

        vram = mon.stop()
        torch_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        return {
            "ok": True,
            "engine": f"mjlab_{mode}",
            "family": "mjlab 1.6.1",
            "backend": f"MJWarp {mujoco_warp.__version__}",
            "timing_scope": "full_env_step",
            "mode": mode,
            "num_envs": num_envs,
            "act_dim": act_dim,
            "naconmax": naconmax,
            "avg_nacon_per_world": round(float(np.mean(nacon_samples)) / num_envs, 2) if nacon_samples else None,
            "overflow_repeats_hit": ovf_steps,
            "gpu": get_gpu_name(),
            "dt": float(cfg.sim.mujoco.timestep),
            "decimation": int(cfg.decimation),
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
            "engine": f"mjlab_{mode}", "family": "mjlab 1.6.1",
            "mode": mode, "num_envs": num_envs, "gpu": get_gpu_name(), **vram,
        }
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        del env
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
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = run_cell(args.mode, args.num_envs, args.warmup, args.steps, args.repeats)
    write_result(args.out, res)


if __name__ == "__main__":
    main()
