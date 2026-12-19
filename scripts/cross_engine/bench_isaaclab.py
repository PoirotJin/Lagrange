#!/usr/bin/env python3
"""Isolated subprocess benchmark for official Isaac Lab 2.3.2 (PhysX GPU) on NVIDIA RTX 5880 Ada (48 GB).

P0 Fixes Applied:
  - Explicitly locks and asserts dt=0.005, decimation=4.
  - Activates 10% box12 and 10% cart worlds on the ground (with gravity enabled!),
    while pinning the 90% inactive midair props every control step (zero falling, zero ground contacts).
  - Scales PhysX GPU contact/patch capacities cleanly at high N and logs configured capacities.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--num-envs", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mon = ProcessVRAMMonitor()
    mon.start()
    t_build0 = time.perf_counter()

    app_launcher = None
    simulation_app = None
    env = None
    try:
        from isaaclab.app import AppLauncher
        app_launcher = AppLauncher(headless=True)
        simulation_app = app_launcher.app

        import gymnasium as gym
        import isaaclab
        import isaaclab_tasks  # noqa: F401
        import torch
        from isaaclab_tasks.utils import parse_env_cfg

        if args.mode == "single_flat":
            task_id = "Isaac-Velocity-Flat-G1-v0"
            cfg = parse_env_cfg(task_id, device="cuda:0", num_envs=args.num_envs)
        elif args.mode == "single_rough":
            task_id = "Isaac-Velocity-Rough-G1-v0"
            cfg = parse_env_cfg(task_id, device="cuda:0", num_envs=args.num_envs)
        elif args.mode == "topo4_unified":
            import isaaclab.sim as sim_utils
            from isaaclab.assets import RigidObjectCfg
            task_id = "Isaac-Velocity-Rough-G1-v0"
            cfg = parse_env_cfg(task_id, device="cuda:0", num_envs=args.num_envs)
            # Gravity enabled so 10% ground-activated worlds collide genuinely; 90% inactive pinned in midair
            for b_i in range(12):
                ox = 0.60 + 0.35 * (b_i % 4)
                oy = -0.45 + 0.35 * (b_i // 4)
                setattr(
                    cfg.scene,
                    f"clutter_box_{b_i}",
                    RigidObjectCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/ClutterBox_{b_i}",
                        spawn=sim_utils.CuboidCfg(
                            size=(0.32, 0.32, 0.32),
                            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
                            mass_props=sim_utils.MassPropertiesCfg(mass=2.0),
                            collision_props=sim_utils.CollisionPropertiesCfg(),
                        ),
                        init_state=RigidObjectCfg.InitialStateCfg(pos=(ox, oy, 50.0 + b_i * 0.8)),
                    ),
                )
            setattr(
                cfg.scene,
                "tier2_cart",
                RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/Tier2Cart",
                    spawn=sim_utils.CuboidCfg(
                        size=(0.50, 0.60, 0.70),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
                        mass_props=sim_utils.MassPropertiesCfg(mass=8.0),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.85, 0.0, 62.0)),
                ),
            )
        else:
            raise ValueError(f"Unknown mode: {args.mode}")

        cfg.sim.dt = 0.005
        cfg.decimation = 4
        # Ensure PhysX contact/patch buffers scale smoothly with N to avoid silent PhysX contact drops
        if hasattr(cfg.sim, "physx"):
            cfg.sim.physx.gpu_max_rigid_contact_count = max(
                int(getattr(cfg.sim.physx, "gpu_max_rigid_contact_count", 1 << 23)),
                int(args.num_envs * 128),
            )
            cfg.sim.physx.gpu_max_rigid_patch_count = max(
                int(getattr(cfg.sim.physx, "gpu_max_rigid_patch_count", 1 << 19)),
                int(args.num_envs * 32),
            )

        env = gym.make(task_id, cfg=cfg)
        assert abs(float(cfg.sim.dt) - 0.005) < 1e-6
        assert int(cfg.decimation) == 4
        env.reset()

        pin_fn = None
        if args.mode == "topo4_unified":
            N = args.num_envs
            n_flat = int(round(N * 0.60))
            n_rough = int(round(N * 0.20))
            n_cart = int(round(N * 0.10))
            cart_active_ids = torch.arange(n_flat + n_rough, n_flat + n_rough + n_cart, device="cuda:0", dtype=torch.long)
            box_active_ids = torch.arange(n_flat + n_rough + n_cart, N, device="cuda:0", dtype=torch.long)
            box_inactive_ids = torch.arange(0, n_flat + n_rough + n_cart, device="cuda:0", dtype=torch.long)
            cart_inactive_ids = torch.cat([
                torch.arange(0, n_flat + n_rough, device="cuda:0", dtype=torch.long),
                box_active_ids,
            ])

            scene = env.unwrapped.scene
            origins = scene.env_origins  # [N, 3]
            box_objs = [scene[f"clutter_box_{i}"] for i in range(12)]
            cart_obj = scene["tier2_cart"]

            park_box_states = []
            for b_i, bobj in enumerate(box_objs):
                ox = 0.60 + 0.35 * (b_i % 4)
                oy = -0.45 + 0.35 * (b_i // 4)
                st_act = torch.zeros((len(box_active_ids), 13), device="cuda:0")
                st_act[:, 0] = origins[box_active_ids, 0] + ox
                st_act[:, 1] = origins[box_active_ids, 1] + oy
                st_act[:, 2] = origins[box_active_ids, 2] + 0.20
                st_act[:, 3] = 1.0
                bobj.write_root_state_to_sim(st_act, env_ids=box_active_ids)

                st_park = torch.zeros((len(box_inactive_ids), 13), device="cuda:0")
                st_park[:, 0] = origins[box_inactive_ids, 0] + ox
                st_park[:, 1] = origins[box_inactive_ids, 1] + oy
                st_park[:, 2] = 50.0 + b_i * 0.8
                st_park[:, 3] = 1.0
                bobj.write_root_state_to_sim(st_park, env_ids=box_inactive_ids)
                park_box_states.append(st_park)

            st_c_act = torch.zeros((len(cart_active_ids), 13), device="cuda:0")
            st_c_act[:, 0] = origins[cart_active_ids, 0] + 0.85
            st_c_act[:, 1] = origins[cart_active_ids, 1]
            st_c_act[:, 2] = origins[cart_active_ids, 2] + 0.38
            st_c_act[:, 3] = 1.0
            cart_obj.write_root_state_to_sim(st_c_act, env_ids=cart_active_ids)

            st_c_park = torch.zeros((len(cart_inactive_ids), 13), device="cuda:0")
            st_c_park[:, 0] = origins[cart_inactive_ids, 0] + 0.85
            st_c_park[:, 1] = origins[cart_inactive_ids, 1]
            st_c_park[:, 2] = 62.0
            st_c_park[:, 3] = 1.0
            cart_obj.write_root_state_to_sim(st_c_park, env_ids=cart_inactive_ids)

            def _pin_inactive() -> None:
                for bobj, st_p in zip(box_objs, park_box_states):
                    bobj.write_root_state_to_sim(st_p, env_ids=box_inactive_ids)
                cart_obj.write_root_state_to_sim(st_c_park, env_ids=cart_inactive_ids)

            pin_fn = _pin_inactive

        act_dim = env.unwrapped.action_manager.total_action_dim
        actions = torch.zeros((args.num_envs, act_dim), device="cuda", dtype=torch.float32)

        for _ in range(args.warmup):
            if pin_fn is not None:
                pin_fn()
            env.step(actions)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_build0

        fps_runs = []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.steps):
                if pin_fn is not None:
                    pin_fn()
                env.step(actions)
            torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
            fps_runs.append((args.num_envs * args.steps) / dt_s)

        vram = mon.stop()
        torch_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        res = {
            "ok": True,
            "engine": f"isaaclab_{args.mode}",
            "family": f"Isaac Lab {getattr(isaaclab, '__version__', '')}".strip(),
            "backend": "PhysX GPU",
            "timing_scope": "full_env_step",
            "mode": args.mode,
            "task_id": task_id,
            "num_envs": args.num_envs,
            "act_dim": int(act_dim),
            "physx_max_contacts": int(cfg.sim.physx.gpu_max_rigid_contact_count) if hasattr(cfg.sim, "physx") else None,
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
        write_result(args.out, res)
    except Exception as e:
        vram = mon.stop()
        msg = f"{type(e).__name__}: {e}"
        is_oom = any(k in msg.lower() for k in ("out of memory", "oom", "memory allocation", "cudaerror", "gpu buffer"))
        res = {
            "ok": False, "oom": is_oom, "error": msg[:400],
            "engine": f"isaaclab_{args.mode}", "family": "Isaac Lab (PhysX)",
            "mode": args.mode, "num_envs": args.num_envs, "gpu": get_gpu_name(), **vram,
        }
        write_result(args.out, res)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if simulation_app is not None:
            try:
                simulation_app.close()
            except Exception:
                pass
        gc.collect()


if __name__ == "__main__":
    main()
