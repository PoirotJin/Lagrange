#!/usr/bin/env python3
"""Lagrange P0 Counterfactual E3: Bounded External Reference — Within-Framework Heterogeneous Tax & Expressiveness Matrix.

Strictly adheres to scientific guardrails:
  - NO invalid cross-engine PPO rankings and NO cross-version MJWarp accuracy/FPS comparisons.
  - Primary quantitative metric is **Within-Framework Heterogeneous Tax**:
      `FPS_hetero / FPS_homo` and `VRAM_hetero / VRAM_homo` measured INSIDE each framework on the
      exact same RTX 5880 Ada GPU under deterministic dynamic sinusoidal actions (NEVER zero-action!).
  - Exact version stamping for every runtime (`Lagrange MJWarp 4.1.0`, `mjlab MJWarp 3.10.0.3`,
    `Newton 1.8.0 / MJWarp 3.17.0`, plus docs-verified `Isaac Lab 3.0` expressiveness row).

Workloads (all isolated subprocesses + per-PID NVML VRAM):
  1. Lagrange (`MJWarp 4.1.0`, venv_lagrange) — Franka 4-Topo (N = 4096, 16384):
       - `lagrange_franka_homo_1cube`   (homogeneous 1-cube baseline)
       - `lagrange_franka_unified_4topo`(single-graph superset 16-cube+drawer)
       - `lagrange_franka_fused_autocal`(Lagrange K*=3 coalesced + Stage-1/2 AutoCal)
  2. mjlab (`mjlab 1.6.1 / MJWarp 3.10.0.3`, conda mjlab) — Unitree G1 4-Topo (N = 4096, 16384):
       - `mjlab_g1_homo_flat`           (homogeneous flat G1 baseline)
       - `mjlab_g1_unified_4topo`       (single-graph superset rough + 12 boxes + cart)
       - `mjlab_g1_indep4_serial`       (4 separate mjlab ManagerBasedRlEnv instances stepped serially)
  3. Newton (`Newton 1.8.0 / MJWarp 3.17.0`, venv_newton) — Franka 4-Topo (N = 4096, 16384) + Expressiveness Probes:
       - `newton_franka_homo_1cube`     (homogeneous 1-cube baseline)
       - `newton_franka_unified_4topo`  (single-graph superset 16-cube+drawer)
       - `newton_probe_hetero_franka`   (empirical probe: `ModelBuilder.add_world` with 1/1+drawer/6/16 cubes in SolverMuJoCo)
       - `newton_probe_cross_morph`     (empirical probe: `ModelBuilder.add_world` with Go1 + G1 in SolverMuJoCo)
"""

from __future__ import annotations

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

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _resolve_asset(rel: str) -> str:
    for root in (REPO_ROOT / "assets", Path("./outputs/assets")):
        p = root / rel
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"Asset not found: {rel}")


# ---------------------------------------------------------------------------
# Worker 1: Lagrange (MJWarp 4.1.0) within-framework Franka heterogeneous tax
# ---------------------------------------------------------------------------
def worker_lagrange(cfg: Dict[str, Any], out_path: str) -> None:
    import mujoco
    import mujoco_warp
    import torch
    from bench_common import ProcessVRAMMonitor, get_gpu_name, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
    from run_a1_franka_credible import aligned64, build_franka_4topo_system, make_franka_bucket_env

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    cal_budgets = cfg.get("cal_budgets")
    mon = ProcessVRAMMonitor()
    mon.start()
    t0_build = time.perf_counter()
    env = None
    try:
        if mode == "homo_1cube":
            pw = int(cal_budgets["b0_1cube_drawer"]["nacon_per_world"]) if cal_budgets else 24
            nj = int(cal_budgets["b0_1cube_drawer"]["njmax"]) if cal_budgets else 256
            b0 = make_franka_bucket_env(
                num_envs=num_envs, num_cubes=1, with_drawer=False,
                cube_active_slots_per_env=[1] * num_envs, drawer_active_mask=None,
                nacon_per_world=pw, njmax_per_world=nj, naconmax_override=aligned64(num_envs * pw),
                torch_stream=torch.cuda.Stream(device="cuda:0"), seed=42,
            )
            env = MultiEmbodimentBucketedEnv([b0], bucket_names=["homo_1cube"], append_bucket_onehot=False)
        elif mode == "unified_4topo":
            env = build_franka_4topo_system("unified_oracle", num_envs, seed=42, cal_budgets=cal_budgets)
        elif mode == "fused_autocal":
            env = build_franka_4topo_system("lagrange_autocal", num_envs, seed=42, cal_budgets=cal_budgets)
        else:
            raise ValueError(mode)

        guard = MonotonicHighWaterGuard(env, fill_threshold=0.90) if mode == "fused_autocal" else None
        env.reset(seed=42)
        g = torch.Generator(device="cuda:0")
        g.manual_seed(2027)
        phase = torch.rand((num_envs, env.num_actions), device="cuda:0", generator=g) * (2.0 * math.pi)
        for t in range(15):
            env.step(0.55 * torch.sin(0.25 * float(t) + phase))
        if guard is not None:
            guard.check_and_grow_at_rollout_boundary(iteration=0)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0_build

        fps_runs = []
        for r_i in range(3):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for t in range(40):
                env.step(0.55 * torch.sin(0.25 * float(15 + r_i * 40 + t) + phase))
            torch.cuda.synchronize()
            fps_runs.append((num_envs * 40) / max(1e-9, time.perf_counter() - ts))
            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(iteration=r_i + 1)
        vram = mon.stop()
        write_result(out_path, {
            "ok": True,
            "framework": "lagrange",
            "versions": {"mujoco": mujoco.__version__, "mujoco_warp": mujoco_warp.__version__},
            "mode": mode,
            "num_envs": num_envs,
            "build_s": round(build_s, 2),
            "dynamic_median_fps": round(statistics.median(fps_runs), 1),
            "drop_rate": round(env.drop_rate(), 6),
            "gpu": get_gpu_name(),
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        msg = f"{type(exc).__name__}: {exc}"
        write_result(out_path, {"ok": False, "framework": "lagrange", "mode": mode, "num_envs": num_envs, "error": msg[:400], **vram})
    finally:
        del env
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Worker 2: mjlab (MJ 3.10.0 / MJWarp 3.10.0.3) within-framework G1 tax
# ---------------------------------------------------------------------------
def _make_mjlab_env(kind: str, num_envs: int):
    import mujoco
    from mjlab.entity import EntityCfg
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    if kind in ("flat", "cart", "box12"):
        cfg = load_env_cfg("Mjlab-Velocity-Flat-Unitree-G1")
    elif kind in ("rough", "unified_4topo"):
        cfg = load_env_cfg("Mjlab-Velocity-Rough-Unitree-G1")
    else:
        raise ValueError(kind)

    cfg.scene.num_envs = num_envs
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4

    def _make_box_spec(idx: int) -> mujoco.MjSpec:
        s = mujoco.MjSpec()
        b = s.worldbody.add_body()
        b.name = f"box_body_{idx}"
        b.pos = [0.6 + 0.45 * (idx % 4), -0.45 + 0.45 * (idx // 4), 0.20 if kind == "box12" else 500.0 + idx * 1.5]
        b.add_freejoint(name=f"box_free_{idx}")
        g = b.add_geom()
        g.name = f"box_geom_{idx}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.12, 0.12, 0.12]
        g.mass = 2.0
        return s

    def _make_cart_spec() -> mujoco.MjSpec:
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

    if kind == "unified_4topo" and cfg.scene.terrain.terrain_generator is not None:
        for st_cfg in cfg.scene.terrain.terrain_generator.sub_terrains.values():
            if hasattr(st_cfg, "horizontal_scale"):
                st_cfg.horizontal_scale = max(float(st_cfg.horizontal_scale), 0.16)

    if kind in ("box12", "unified_4topo"):
        for b_i in range(12):
            ox = 0.6 + 0.45 * (b_i % 4)
            oy = -0.45 + 0.45 * (b_i // 4)
            oz = 0.20 if kind == "box12" else (500.0 + b_i * 1.5)
            cfg.scene.entities[f"clutter_box_{b_i}"] = EntityCfg(
                spec_fn=lambda i=b_i: _make_box_spec(i),
                init_state=EntityCfg.InitialStateCfg(pos=(ox, oy, oz)),
            )
    if kind in ("cart", "unified_4topo"):
        cfg.scene.entities["tier2_cart"] = EntityCfg(
            spec_fn=_make_cart_spec,
            init_state=EntityCfg.InitialStateCfg(pos=(0.75, 0.0, 0.35)),
        )
    return ManagerBasedRlEnv(cfg=cfg, device="cuda:0")


def worker_mjlab(cfg: Dict[str, Any], out_path: str) -> None:
    import mjlab
    import mujoco
    import mujoco_warp
    import torch
    from bench_common import ProcessVRAMMonitor, get_gpu_name, write_result

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    mon = ProcessVRAMMonitor()
    mon.start()
    t0_build = time.perf_counter()
    envs: List[Any] = []
    try:
        pin_fn = None
        if mode == "homo_flat":
            envs = [_make_mjlab_env("flat", num_envs)]
            envs[0].reset()
        elif mode == "unified_4topo":
            env = _make_mjlab_env("unified_4topo", num_envs)
            env.reset()
            n_flat = int(round(num_envs * 0.60))
            n_rough = int(round(num_envs * 0.20))
            n_cart = int(round(num_envs * 0.10))
            cart_active_ids = torch.arange(n_flat + n_rough, n_flat + n_rough + n_cart, device="cuda:0", dtype=torch.long)
            box_active_ids = torch.arange(n_flat + n_rough + n_cart, num_envs, device="cuda:0", dtype=torch.long)
            box_inactive_ids = torch.arange(0, n_flat + n_rough + n_cart, device="cuda:0", dtype=torch.long)
            env_origins = env.scene.env_origins
            box_ents = [env.scene.entities[f"clutter_box_{i}"] for i in range(12)]
            park_box_states = []
            for b_i, bent in enumerate(box_ents):
                ox = 0.6 + 0.45 * (b_i % 4)
                oy = -0.45 + 0.45 * (b_i // 4)
                st_act = torch.zeros((len(box_active_ids), 13), device="cuda:0")
                st_act[:, 0] = env_origins[box_active_ids, 0] + ox
                st_act[:, 1] = env_origins[box_active_ids, 1] + oy
                st_act[:, 2] = env_origins[box_active_ids, 2] + 0.20
                st_act[:, 3] = 1.0
                bent.write_root_state_to_sim(st_act, env_ids=box_active_ids)
                st_park = torch.zeros((len(box_inactive_ids), 13), device="cuda:0")
                st_park[:, 0] = env_origins[box_inactive_ids, 0] + ox
                st_park[:, 1] = env_origins[box_inactive_ids, 1] + oy
                st_park[:, 2] = 500.0 + b_i * 1.5
                st_park[:, 3] = 1.0
                bent.write_root_state_to_sim(st_park, env_ids=box_inactive_ids)
                park_box_states.append(st_park)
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
            envs = [env]
        elif mode == "indep4_serial":
            n_f = int(round(num_envs * 0.60))
            n_r = int(round(num_envs * 0.20))
            n_c = int(round(num_envs * 0.10))
            n_b = num_envs - n_f - n_r - n_c
            for knd, n_k in (("flat", n_f), ("rough", n_r), ("cart", n_c), ("box12", n_b)):
                e = _make_mjlab_env(knd, n_k)
                e.reset()
                envs.append(e)
        else:
            raise ValueError(mode)

        act_dim = int(envs[0].action_manager.total_action_dim)
        g = torch.Generator(device="cuda:0")
        g.manual_seed(2027)
        phases = [torch.rand((int(e.num_envs), act_dim), device="cuda:0", generator=g) * (2.0 * math.pi) for e in envs]

        def _step_all(step_idx: int) -> None:
            if pin_fn is not None:
                pin_fn()
            for e, ph in zip(envs, phases):
                e.step(0.55 * torch.sin(0.25 * float(step_idx) + ph))

        for t in range(15):
            _step_all(t)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0_build

        fps_runs = []
        for r_i in range(3):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for t in range(40):
                _step_all(15 + r_i * 40 + t)
            torch.cuda.synchronize()
            fps_runs.append((num_envs * 40) / max(1e-9, time.perf_counter() - ts))

        vram = mon.stop()
        write_result(out_path, {
            "ok": True,
            "framework": "mjlab",
            "versions": {
                "mjlab": getattr(mjlab, "__version__", "1.6.1"),
                "mujoco": mujoco.__version__,
                "mujoco_warp": mujoco_warp.__version__,
            },
            "mode": mode,
            "num_envs": num_envs,
            "num_instances": len(envs),
            "build_s": round(build_s, 2),
            "dynamic_median_fps": round(statistics.median(fps_runs), 1),
            "gpu": get_gpu_name(),
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        msg = f"{type(exc).__name__}: {exc}"
        is_oom = any(k in msg.lower() for k in ("out of memory", "oom", "memory allocation", "cudaerror"))
        write_result(out_path, {"ok": False, "oom": is_oom, "framework": "mjlab", "mode": mode, "num_envs": num_envs, "error": msg[:400], **vram})
    finally:
        for e in envs:
            try:
                e.close()
            except Exception:
                pass
        envs.clear()
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Worker 3: Newton (1.8.0 / MJWarp 3.17.0) within-framework Franka tax & probes
# ---------------------------------------------------------------------------
def _make_newton_franka_proto(newton_mod, wp, franka_xml: str, num_cubes: int, with_drawer: bool):
    proto = newton_mod.ModelBuilder()
    proto.add_mjcf(franka_xml, floating=False, parse_visuals=False, enable_self_collisions=False)
    box_h = 0.03
    for i in range(num_cubes):
        layer = i // 8
        slot = i % 8
        ox = 0.42 + 0.075 * (slot % 4)
        oy = -0.10 + 0.075 * (slot // 4)
        oz = 0.035 + 0.065 * layer
        b = proto.add_body(xform=wp.transform((ox, oy, oz), wp.quat_identity()))
        proto.add_shape_box(b, hx=box_h, hy=box_h, hz=box_h)
    if with_drawer:
        cb = proto.add_link(xform=wp.transform((0.68, 0.0, 0.12), wp.quat_identity()))
        proto.add_shape_box(cb, hx=0.10, hy=0.14, hz=0.08)
        proto.add_joint_prismatic(parent=-1, child=cb, axis=(1.0, 0.0, 0.0))
    return proto


def worker_newton(cfg: Dict[str, Any], out_path: str) -> None:
    import mujoco_warp
    import newton
    import torch
    import warp as wp
    from bench_common import ProcessVRAMMonitor, get_gpu_name, write_result

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    franka_xml = _resolve_asset("franka_emika_panda/panda_no_tendon.xml")
    g1_xml = _resolve_asset("unitree_g1/g1_mocap_29dof.xml")
    go1_xml = _resolve_asset("unitree_go1/xmls/go1.xml")

    mon = ProcessVRAMMonitor()
    mon.start()
    t0_build = time.perf_counter()
    model = None
    solver = None
    try:
        wp.init()
        if mode == "probe_hetero_franka":
            # Empirical expressiveness probe: try adding 4 distinct Franka topologies via add_world into ONE SolverMuJoCo
            p1 = _make_newton_franka_proto(newton, wp, franka_xml, 1, False)
            pd = _make_newton_franka_proto(newton, wp, franka_xml, 1, True)
            p6 = _make_newton_franka_proto(newton, wp, franka_xml, 6, False)
            p16 = _make_newton_franka_proto(newton, wp, franka_xml, 16, False)
            root = newton.ModelBuilder()
            root.add_ground_plane()
            root.add_world(p1)
            root.add_world(pd)
            root.add_world(p6)
            root.add_world(p16)
            model = root.finalize(device="cuda:0")
            solver = newton.solvers.SolverMuJoCo(model, iterations=8, ls_iterations=16, nconmax=160, njmax=512)
            st0, st1, ctrl = model.state(), model.state(), model.control()
            solver.step(st0, st1, ctrl, None, 0.005)
            wp.synchronize()
            vram = mon.stop()
            write_result(out_path, {
                "ok": True,
                "supported": True,
                "framework": "newton",
                "versions": {"newton": newton.__version__, "mujoco_warp": mujoco_warp.__version__},
                "mode": mode,
                "mjw_nworld": int(solver.mjw_data.nworld),
                "mjw_nv": int(solver.mjw_model.nv),
                "mjw_nbody": int(solver.mjw_model.nbody),
                **vram,
            })
            return

        if mode == "probe_cross_morph":
            # Empirical expressiveness probe: try Go1 + G1 in ONE SolverMuJoCo via add_world
            p_go1 = newton.ModelBuilder()
            p_go1.add_mjcf(go1_xml, floating=True, parse_visuals=False, enable_self_collisions=False)
            p_g1 = newton.ModelBuilder()
            p_g1.add_mjcf(g1_xml, floating=True, parse_visuals=False, enable_self_collisions=False)
            root = newton.ModelBuilder()
            root.add_ground_plane()
            root.add_world(p_go1)
            root.add_world(p_g1)
            model = root.finalize(device="cuda:0")
            solver = newton.solvers.SolverMuJoCo(model, iterations=8, ls_iterations=16, nconmax=96, njmax=256)
            st0, st1, ctrl = model.state(), model.state(), model.control()
            solver.step(st0, st1, ctrl, None, 0.005)
            wp.synchronize()
            vram = mon.stop()
            write_result(out_path, {
                "ok": True,
                "supported": True,
                "framework": "newton",
                "versions": {"newton": newton.__version__, "mujoco_warp": mujoco_warp.__version__},
                "mode": mode,
                "mjw_nworld": int(solver.mjw_data.nworld),
                "mjw_nv": int(solver.mjw_model.nv),
                **vram,
            })
            return

        if mode == "homo_1cube":
            proto = _make_newton_franka_proto(newton, wp, franka_xml, 1, False)
            ncon_pw, njmax_pw = 32, 256
        elif mode == "unified_4topo":
            proto = _make_newton_franka_proto(newton, wp, franka_xml, 16, True)
            ncon_pw, njmax_pw = 160, 512
        else:
            raise ValueError(mode)

        root = newton.ModelBuilder()
        root.add_ground_plane()
        root.replicate(proto, copy_count=num_envs, spacing=(0.0, 0.0, 0.0))
        model = root.finalize(device="cuda:0")
        solver = newton.solvers.SolverMuJoCo(model, iterations=8, ls_iterations=16, nconmax=ncon_pw, njmax=njmax_pw)
        st0, st1, ctrl = model.state(), model.state(), model.control()

        # Park inactive boxes in unified_4topo to match 50/25/15/10 active object counts
        q_t = wp.to_torch(st0.joint_q)
        nq_w = q_t.numel() // num_envs
        q_view = q_t.view(num_envs, nq_w)
        if mode == "unified_4topo":
            n_1 = int(round(num_envs * 0.50))
            n_d = int(round(num_envs * 0.25))
            n_6 = int(round(num_envs * 0.15))
            box_start = nq_w - 1 - 7 * 16
            if box_start >= 0:
                # 1-cube + drawer worlds park boxes 1..15 at z=500m
                for b_i in range(1, 16):
                    q_view[: n_1 + n_d, box_start + 7 * b_i + 2] = 500.0 + b_i
                # 6-cube worlds park boxes 6..15 at z=500m
                for b_i in range(6, 16):
                    q_view[n_1 + n_d : n_1 + n_d + n_6, box_start + 7 * b_i + 2] = 500.0 + b_i
                wp.synchronize()

        # Dynamic sinusoidal joint targets (NEVER zero-action!)
        ctrl_t = wp.to_torch(ctrl.joint_f)
        ndof_tot = ctrl_t.numel()
        ndof_w = ndof_tot // num_envs
        ctrl_view = ctrl_t.view(num_envs, ndof_w)
        g = torch.Generator(device="cuda:0")
        g.manual_seed(2027)
        phase = torch.rand((num_envs, min(9, ndof_w)), device="cuda:0", generator=g) * (2.0 * math.pi)

        stream = wp.Stream("cuda:0")
        with wp.ScopedStream(stream):
            for _ in range(2):
                solver.step(st0, st1, ctrl, None, 0.005)
                st0, st1 = st1, st0
            wp.synchronize_stream(stream)
            with wp.ScopedCapture(stream=stream) as cap:
                for _ in range(4):
                    solver.step(st0, st1, ctrl, None, 0.005)
                    st0, st1 = st1, st0
            graph = cap.graph

        def _ctrl_step(step_idx: int) -> None:
            ctrl_view[:, : phase.shape[1]] = 4.0 * torch.sin(0.25 * float(step_idx) + phase)
            wp.capture_launch(graph, stream=stream)

        for t in range(15):
            _ctrl_step(t)
        wp.synchronize_stream(stream)
        build_s = time.perf_counter() - t0_build

        fps_runs = []
        for r_i in range(3):
            wp.synchronize_stream(stream)
            ts = time.perf_counter()
            for t in range(40):
                _ctrl_step(15 + r_i * 40 + t)
            wp.synchronize_stream(stream)
            fps_runs.append((num_envs * 40) / max(1e-9, time.perf_counter() - ts))

        vram = mon.stop()
        write_result(out_path, {
            "ok": True,
            "framework": "newton",
            "versions": {"newton": newton.__version__, "mujoco_warp": mujoco_warp.__version__},
            "mode": mode,
            "num_envs": num_envs,
            "timing_scope": "physics_only_graph",
            "mjw_nv": int(solver.mjw_model.nv),
            "mjw_naconmax": int(solver.mjw_data.naconmax),
            "build_s": round(build_s, 2),
            "dynamic_median_fps": round(statistics.median(fps_runs), 1),
            "gpu": get_gpu_name(),
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        msg = f"{type(exc).__name__}: {exc}"
        is_oom = any(k in msg.lower() for k in ("out of memory", "oom", "memory allocation", "cuda error 2", "cudamalloc"))
        write_result(out_path, {
            "ok": False,
            "supported": False if mode.startswith("probe_") else None,
            "oom": is_oom,
            "framework": "newton",
            "mode": mode,
            "num_envs": num_envs,
            "error": msg[:500],
            **vram,
        })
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
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--result-json", type=str, default="./outputs/runs/e3_bounded_external_ref_rtx5880.json")
    ap.add_argument("--lagrange-py", type=str, default="./outputs/venv_lagrange/bin/python")
    ap.add_argument("--mjlab-py", type=str, default="./miniconda3/envs/mjlab/bin/python")
    ap.add_argument("--newton-py", type=str, default="./outputs/venv_newton/bin/python")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        fw = cfg["framework"]
        if fw == "lagrange":
            worker_lagrange(cfg, args.out)
        elif fw == "mjlab":
            worker_mjlab(cfg, args.out)
        elif fw == "newton":
            worker_newton(cfg, args.out)
        elif fw == "calibrate_lagrange":
            from bench_common import write_result
            from run_a1_franka_credible import run_stage1_calibration
            write_result(args.out, run_stage1_calibration(seed=42, probe_n=256))
        else:
            raise ValueError(fw)
        return

    from humalab.eval.metrics import collect_provenance

    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.parent / "_tmp_e3_worker.json"

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={"benchmark": "e3_bounded_external_ref"},
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    db: Dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {"runs": {}}
    db["provenance"] = prov

    if "lagrange_stage1_cal" not in db:
        if tmp_json.exists():
            tmp_json.unlink()
        subprocess.run(
            [args.lagrange_py, __file__, "--worker", json.dumps({"framework": "calibrate_lagrange"}), "--out", str(tmp_json)],
            check=True,
        )
        db["lagrange_stage1_cal"] = json.loads(tmp_json.read_text())
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
    cal_budgets = db["lagrange_stage1_cal"]["buckets"]

    plan = [
        # Lagrange (MJWarp 4.1.0) — Franka within-framework tax
        ("lagrange_franka_homo_1cube_N4096", args.lagrange_py, {"framework": "lagrange", "mode": "homo_1cube", "num_envs": 4096, "cal_budgets": cal_budgets}),
        ("lagrange_franka_unified_4topo_N4096", args.lagrange_py, {"framework": "lagrange", "mode": "unified_4topo", "num_envs": 4096, "cal_budgets": cal_budgets}),
        ("lagrange_franka_fused_autocal_N4096", args.lagrange_py, {"framework": "lagrange", "mode": "fused_autocal", "num_envs": 4096, "cal_budgets": cal_budgets}),
        ("lagrange_franka_homo_1cube_N16384", args.lagrange_py, {"framework": "lagrange", "mode": "homo_1cube", "num_envs": 16384, "cal_budgets": cal_budgets}),
        ("lagrange_franka_unified_4topo_N16384", args.lagrange_py, {"framework": "lagrange", "mode": "unified_4topo", "num_envs": 16384, "cal_budgets": cal_budgets}),
        ("lagrange_franka_fused_autocal_N16384", args.lagrange_py, {"framework": "lagrange", "mode": "fused_autocal", "num_envs": 16384, "cal_budgets": cal_budgets}),
        # mjlab (MJ 3.10.0 / MJWarp 3.10.0.3) — G1 within-framework tax
        ("mjlab_g1_homo_flat_N4096", args.mjlab_py, {"framework": "mjlab", "mode": "homo_flat", "num_envs": 4096}),
        ("mjlab_g1_unified_4topo_N4096", args.mjlab_py, {"framework": "mjlab", "mode": "unified_4topo", "num_envs": 4096}),
        ("mjlab_g1_indep4_serial_N4096", args.mjlab_py, {"framework": "mjlab", "mode": "indep4_serial", "num_envs": 4096}),
        ("mjlab_g1_homo_flat_N16384", args.mjlab_py, {"framework": "mjlab", "mode": "homo_flat", "num_envs": 16384}),
        ("mjlab_g1_unified_4topo_N16384", args.mjlab_py, {"framework": "mjlab", "mode": "unified_4topo", "num_envs": 16384}),
        ("mjlab_g1_indep4_serial_N16384", args.mjlab_py, {"framework": "mjlab", "mode": "indep4_serial", "num_envs": 16384}),
        # Newton (1.8.0 / MJWarp 3.17.0) — Expressiveness probes + Franka within-framework tax
        ("newton_probe_hetero_franka", args.newton_py, {"framework": "newton", "mode": "probe_hetero_franka", "num_envs": 4}),
        ("newton_probe_cross_morph", args.newton_py, {"framework": "newton", "mode": "probe_cross_morph", "num_envs": 2}),
        ("newton_franka_homo_1cube_N4096", args.newton_py, {"framework": "newton", "mode": "homo_1cube", "num_envs": 4096}),
        ("newton_franka_unified_4topo_N4096", args.newton_py, {"framework": "newton", "mode": "unified_4topo", "num_envs": 4096}),
        ("newton_franka_homo_1cube_N16384", args.newton_py, {"framework": "newton", "mode": "homo_1cube", "num_envs": 16384}),
        ("newton_franka_unified_4topo_N16384", args.newton_py, {"framework": "newton", "mode": "unified_4topo", "num_envs": 16384}),
    ]

    runs = db.setdefault("runs", {})
    for key, py_exe, cfg in plan:
        if key in runs and (runs[key].get("ok") or runs[key].get("oom") or key.startswith("newton_probe_")):
            r = runs[key]
            print(f"[SKIP] {key:38s} ok={r.get('ok')} fps={r.get('dynamic_median_fps')} vram={r.get('effective_peak_mb', 0)/1024:.2f}G", flush=True)
            continue
        if tmp_json.exists():
            tmp_json.unlink()
        print(f">>> E3 [{key}] ...", flush=True)
        subprocess.run([py_exe, __file__, "--worker", json.dumps(cfg), "--out", str(tmp_json)], text=True, timeout=600)
        r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "subprocess_crash"}
        runs[key] = r
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(
            f"<<< DONE [{key:38s}] ok={r.get('ok')} fps={r.get('dynamic_median_fps')} "
            f"vram={r.get('effective_peak_mb', 0)/1024:.2f}G err={str(r.get('error', ''))[:100]}",
            flush=True,
        )

    # Compute Within-Framework Heterogeneous Tax summary
    def _tax(homo_k: str, het_k: str) -> Dict[str, Any]:
        h = runs.get(homo_k, {})
        t = runs.get(het_k, {})
        if not (h.get("ok") and t.get("ok")):
            return {"ok": False, "homo_ok": h.get("ok"), "het_ok": t.get("ok"), "het_oom": t.get("oom"), "het_err": t.get("error")}
        h_vram = max(1e-3, h["effective_peak_mb"] / 1024.0)
        t_vram = max(1e-3, t["effective_peak_mb"] / 1024.0)
        return {
            "ok": True,
            "homo_fps": h["dynamic_median_fps"],
            "het_fps": t["dynamic_median_fps"],
            "fps_retention_ratio": round(t["dynamic_median_fps"] / max(1e-6, h["dynamic_median_fps"]), 3),
            "homo_vram_gb": round(h_vram, 2),
            "het_vram_gb": round(t_vram, 2),
            "vram_multiplier": round(t_vram / h_vram, 2),
        }

    tax_summary = {
        "lagrange_franka_N4096_unified_tax": _tax("lagrange_franka_homo_1cube_N4096", "lagrange_franka_unified_4topo_N4096"),
        "lagrange_franka_N4096_autocal_tax": _tax("lagrange_franka_homo_1cube_N4096", "lagrange_franka_fused_autocal_N4096"),
        "lagrange_franka_N16384_unified_tax": _tax("lagrange_franka_homo_1cube_N16384", "lagrange_franka_unified_4topo_N16384"),
        "lagrange_franka_N16384_autocal_tax": _tax("lagrange_franka_homo_1cube_N16384", "lagrange_franka_fused_autocal_N16384"),
        "mjlab_g1_N4096_unified_tax": _tax("mjlab_g1_homo_flat_N4096", "mjlab_g1_unified_4topo_N4096"),
        "mjlab_g1_N4096_indep4_serial_tax": _tax("mjlab_g1_homo_flat_N4096", "mjlab_g1_indep4_serial_N4096"),
        "mjlab_g1_N16384_unified_tax": _tax("mjlab_g1_homo_flat_N16384", "mjlab_g1_unified_4topo_N16384"),
        "mjlab_g1_N16384_indep4_serial_tax": _tax("mjlab_g1_homo_flat_N16384", "mjlab_g1_indep4_serial_N16384"),
        "newton_franka_N4096_unified_tax": _tax("newton_franka_homo_1cube_N4096", "newton_franka_unified_4topo_N4096"),
        "newton_franka_N16384_unified_tax": _tax("newton_franka_homo_1cube_N16384", "newton_franka_unified_4topo_N16384"),
        "newton_expressiveness_probes": {
            "hetero_franka_add_world": {
                "supported": runs.get("newton_probe_hetero_franka", {}).get("supported"),
                "error": runs.get("newton_probe_hetero_franka", {}).get("error"),
            },
            "cross_morph_add_world": {
                "supported": runs.get("newton_probe_cross_morph", {}).get("supported"),
                "error": runs.get("newton_probe_cross_morph", {}).get("error"),
            },
        },
        "isaaclab_3_0_docs_reference": {
            "locally_benchmarked": False,
            "notes": (
                "Isaac Lab 3.0 provides standalone OVPhysX & Newton (--physics newton_mjwarp) no-Kit paths "
                "and MultiAssetSpawnerCfg for variable assets; MJWarp-native dynamic Stage-1/2 contact-pool "
                "auto-calibration & live L_inf=0 resizing are unique to Lagrange."
            ),
        },
    }
    db["within_framework_tax_summary"] = tax_summary
    out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== E3 WITHIN-FRAMEWORK HETEROGENEOUS TAX SUMMARY ===", flush=True)
    print(json.dumps(tax_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
