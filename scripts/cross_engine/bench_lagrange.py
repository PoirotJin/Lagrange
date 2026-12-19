#!/usr/bin/env python3
"""Isolated subprocess benchmark for Lagrange (Single-Topo K=1, Unified K=1,
and Compiled Lagrange K*=3) on NVIDIA RTX 5880 Ada (48 GB).

Enforces exact iso-memory total contact pool (`naconmax_override`) between
Unified and Lagrange K*=3, matched box12 `njmax=320` (preventing silent constraint
truncation on Unified), explicit dt/decimation assertions, and per-step overflow audits.
"""

from __future__ import annotations


import os
import argparse
import gc
import math
import statistics
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
sys.path.insert(0, str(BASE / "humalab"))
sys.path.insert(0, str(BASE / "scripts"))

from bench_common import ProcessVRAMMonitor, get_gpu_name, write_result


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def run_cell(mode: str, num_envs: int, warmup_steps: int, bench_steps: int, repeats: int) -> dict:
    import mujoco_warp
    import numpy as np
    import torch
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    g1_xml = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
    mon = ProcessVRAMMonitor()
    mon.start()

    t_build0 = time.perf_counter()
    env = None
    try:
        n_flat = int(round(num_envs * 0.60))
        n_rough = int(round(num_envs * 0.20))
        n_cart = int(round(num_envs * 0.10))
        n_box = num_envs - n_flat - n_rough - n_cart
        n_b0 = n_flat + n_cart
        # Exact iso-memory contact budgets shared between Unified and Lagrange K*=3
        c_b0 = aligned64(32.0 * n_b0)
        c_b1 = aligned64(32.0 * n_rough)
        c_b2 = aligned64(96.0 * n_box)
        c_tot_4topo = c_b0 + c_b1 + c_b2

        if mode == "single_flat":
            c_tot = aligned64(32.0 * num_envs)
            env = make_g1_29dof_locomotion_env(
                num_envs=num_envs, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
                xml_path=g1_xml, nacon_per_world=32, njmax_per_world=128, naconmax_override=c_tot,
                sync_log=False, use_fused_control_graph=True, seed=42,
            )
            n_buckets = 1
        elif mode == "single_rough":
            c_tot = aligned64(32.0 * num_envs)
            env = make_g1_29dof_locomotion_env(
                num_envs=num_envs, terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False,
                xml_path=g1_xml, nacon_per_world=32, njmax_per_world=144, naconmax_override=c_tot,
                sync_log=False, use_fused_control_graph=True, seed=42,
            )
            n_buckets = 1
        elif mode == "topo4_unified":
            c_tot = c_tot_4topo
            rng = np.random.default_rng(42)
            perm = rng.permutation(num_envs)
            active_slots = [0] * num_envs
            cart_mask = [False] * num_envs
            for idx in perm[n_flat + n_rough : n_flat + n_rough + n_cart]:
                cart_mask[int(idx)] = True
            for idx in perm[n_flat + n_rough + n_cart :]:
                active_slots[int(idx)] = 12
            env = make_g1_29dof_locomotion_env(
                num_envs=num_envs, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
                inactive_asset_policy="midair", xml_path=g1_xml,
                nacon_per_world=max(1, c_tot // num_envs), njmax_per_world=320,
                naconmax_override=c_tot, sync_log=False, use_fused_control_graph=True, seed=42,
            )
            n_buckets = 1
        elif mode == "topo4_lagrange_k3":
            c_tot = c_tot_4topo
            rng = np.random.default_rng(42)
            perm = rng.permutation(num_envs).tolist()
            gids_b0 = perm[:n_b0]
            gids_b1 = perm[n_b0 : n_b0 + n_rough]
            gids_b2 = perm[n_b0 + n_rough :]
            cart_mask_b0 = [False] * n_flat + [True] * n_cart
            specs = [
                BucketSpec(
                    name="b0_flat_cart", num_envs=n_b0, terrain_kind="flat",
                    num_tier1_box_slots=0, with_tier2_cart=True, tier2_cart_active_mask=cart_mask_b0,
                    inactive_asset_policy="midair", nacon_per_world=32, njmax_per_world=144,
                    naconmax_override=c_b0, global_env_ids=gids_b0, use_fused_control_graph=True,
                ),
                BucketSpec(
                    name="b1_rough", num_envs=n_rough, terrain_kind="rough",
                    num_tier1_box_slots=0, with_tier2_cart=False, inactive_asset_policy="midair",
                    nacon_per_world=32, njmax_per_world=144, naconmax_override=c_b1,
                    global_env_ids=gids_b1, use_fused_control_graph=True,
                ),
                BucketSpec(
                    name="b2_box12", num_envs=n_box, terrain_kind="flat",
                    num_tier1_box_slots=12, with_tier2_cart=False, inactive_asset_policy="midair",
                    nacon_per_world=96, njmax_per_world=320, naconmax_override=c_b2,
                    global_env_ids=gids_b2, use_fused_control_graph=True,
                ),
            ]
            env = HumaLabBucketedEnv(
                buckets=specs, device="cuda:0", xml_path=g1_xml, shared_stream=True, sync_log=False,
            )
            n_buckets = 3
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Explicit dt/decimation assertion
        inner = env.envs[0] if hasattr(env, "envs") else env
        assert abs(float(inner.sim_dt) - 0.005) < 1e-6, f"Expected sim_dt=0.005, got {inner.sim_dt}"
        assert int(inner.decimation) == 4, f"Expected decimation=4, got {inner.decimation}"

        env.reset()
        actions = torch.zeros((num_envs, 29), device="cuda", dtype=torch.float32)

        for _ in range(warmup_steps):
            env.step(actions)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_build0

        # Reset telemetry before timed measurement for exact overflow & active-contact audit
        if hasattr(env, "reset_telemetry"):
            env.reset_telemetry()

        fps_runs = []
        ovf_steps = 0
        nacon_samples = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(bench_steps):
                _, _, _, _, ex = env.step(actions)
                if ex.get("shared_pool_overflow", False):
                    ovf_steps += 1
            torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
            fps_runs.append((num_envs * bench_steps) / dt_s)
            if hasattr(env, "envs"):
                nacon_samples.append(sum(int(e._peak_nacon_t[0].item()) for e in env.envs))
            else:
                nacon_samples.append(int(env._peak_nacon_t[0].item()))

        vram = mon.stop()
        torch_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        total_steps = repeats * bench_steps
        return {
            "ok": True,
            "engine": f"lagrange_{mode}",
            "family": "Lagrange",
            "backend": f"MJWarp {mujoco_warp.__version__}",
            "timing_scope": "full_env_step",
            "mode": mode,
            "num_envs": num_envs,
            "num_buckets": n_buckets,
            "c_total": c_tot,
            "gpu": get_gpu_name(),
            "dt": 0.005,
            "decimation": 4,
            "build_warmup_s": round(build_s, 2),
            "median_fps": round(statistics.median(fps_runs), 1),
            "min_fps": round(min(fps_runs), 1),
            "max_fps": round(max(fps_runs), 1),
            "overflow_steps": ovf_steps,
            "overflow_rate_pct": round(100.0 * ovf_steps / max(1, total_steps), 3),
            "avg_nacon_per_world": round(float(np.mean(nacon_samples)) / num_envs, 2),
            "torch_peak_mb": torch_peak_mb,
            **vram,
        }
    except Exception as e:
        vram = mon.stop()
        msg = f"{type(e).__name__}: {e}"
        is_oom = any(k in msg.lower() for k in ("out of memory", "oom", "memory allocation", "cudaerror"))
        return {
            "ok": False, "oom": is_oom, "error": msg[:400],
            "engine": f"lagrange_{mode}", "family": "Lagrange",
            "mode": mode, "num_envs": num_envs, "gpu": get_gpu_name(), **vram,
        }
    finally:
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
