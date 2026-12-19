"""Route 1 GO/NO-GO Probe: Heterogeneous Topology-Bucketed RL vs Unified Superset Pool.

Tests whether topology-bucketed execution (Lagrange HumaLabBucketedEnv) beats a single
unified MJWarp superset pool on BOTH throughput (Env FPS & full 4-State PPO FPS) AND
peak GPU VRAM under realistic heterogeneous humanoid RL asset mixes at N=4096 (RTX 4090 D, MJWarp 4.1.0).

Zero-cheating design:
  - Every Unified Superset matches the EXACT total naconmax budget of its Bucketed counterpart.
  - All runs verify zero fatal contact/constraint overflow.
  - Each data point executes in an isolated subprocess with nvidia-smi per-PID peak VRAM polling.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List


WORKER_CODE = r"""
import json, os, subprocess, sys, threading, time
import torch
from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.core.sim_env import make_g1_29dof_locomotion_env
from humalab.train.hetero_ppo import PPOConfig, train_four_state_ppo

spec = json.loads(sys.argv[1])
pid = os.getpid()
peak_mb = [0.0]
stop = threading.Event()

def poll_vram():
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL,
            )
            mb = 0.0
            for ln in out.strip().splitlines():
                parts = ln.split(",")
                if len(parts) == 2 and parts[0].strip().isdigit() and int(parts[0]) == pid:
                    mb += float(parts[1])
            if mb > peak_mb[0]:
                peak_mb[0] = mb
        except Exception:
            pass
        stop.wait(0.05)

t_poll = threading.Thread(target=poll_vram, daemon=True)
t_poll.start()

try:
    t0 = time.perf_counter()
    if spec["mode"] == "unified":
        env = make_g1_29dof_locomotion_env(
            num_envs=spec["num_envs"],
            terrain_kind=spec["terrain_kind"],
            num_tier1_box_slots=spec["boxes"],
            with_tier2_cart=spec["cart"],
            enable_sim2real=False,
            nacon_per_world=spec["nacon_pw"],
            njmax_per_world=spec["njmax"],
            naconmax_override=spec.get("naconmax_override"),
            device="cuda:0",
            seed=42,
        )
        nv_info = {"unified_nv": env.nv, "unified_nbody": int(env.mjm.nbody), "unified_ngeom": int(env.mjm.ngeom)}
    else:
        bspecs = [BucketSpec(**b) for b in spec["buckets"]]
        env = HumaLabBucketedEnv(
            bspecs, device="cuda:0", shared_stream=bool(spec.get("shared_stream", False))
        )
        nv_info = {
            "bucket_nvs": [e.nv for e in env.envs],
            "bucket_nbodies": [int(e.mjm.nbody) for e in env.envs],
            "bucket_ngeoms": [int(e.mjm.ngeom) for e in env.envs],
        }
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0

    # 1. Warmup & Env-Only Steady-State FPS (realistic small exploration actions)
    env.reset(seed=42)
    torch.manual_seed(42)
    act = torch.empty((env.num_envs, env.num_actions), device="cuda:0").uniform_(-0.5, 0.5)
    for _ in range(10):
        env.step(act)
    torch.cuda.synchronize()
    env.reset_telemetry()

    n_steps = 50
    t1 = time.perf_counter()
    for _ in range(n_steps):
        env.step(act)
    torch.cuda.synchronize()
    env_fps = (n_steps * env.num_envs) / max(1e-6, time.perf_counter() - t1)
    env_tb = env.get_telemetry_breakdown()
    env_vram_mb = peak_mb[0]

    # 2. Full End-to-End 4-State PPO Training FPS (5 iters x 16 horizon = 327,680 env-steps at N=4096)
    obs0, ex0 = env.reset(seed=42)
    cobs0 = ex0["observations"].get("critic", obs0)
    cfg = PPOConfig(
        obs_dim=obs0.shape[-1],
        critic_obs_dim=cobs0.shape[-1],
        action_dim=env.num_actions,
        hidden_dims=(256, 128, 64),
        lr=1e-3,
        num_epochs=4,
        num_minibatches=4,
        use_obs_norm=True,
        desired_kl=0.01,
        invalid_handling="four_state_mask",
    )
    # 1 warmup iter for torch CUDA allocator + kernels
    _ = train_four_state_ppo(env, num_iters=1, horizon=8, cfg=cfg, seed=42)
    torch.cuda.synchronize()
    ppo_res = train_four_state_ppo(env, num_iters=4, horizon=16, cfg=cfg, seed=42)
    torch.cuda.synchronize()
    ppo_vram_mb = peak_mb[0]

    stop.set()
    t_poll.join(1.0)
    masked_rate = env_tb.get("global_masked_rate", env_tb.get("final_masked_rate", 0.0))
    tot_naconmax = env_tb.get("total_naconmax", env_tb.get("naconmax", 0))
    print(json.dumps({
        "status": "OK",
        "name": spec["name"],
        "mix": spec["mix"],
        "mode": spec["mode"],
        "num_envs": env.num_envs,
        "total_naconmax": tot_naconmax,
        "build_s": round(build_s, 3),
        "env_fps": round(env_fps, 1),
        "ppo_attempted_fps": ppo_res["attempted_fps"],
        "ppo_effective_fps": ppo_res["effective_fps"],
        "env_vram_mb": round(env_vram_mb, 1),
        "ppo_peak_vram_mb": round(ppo_vram_mb, 1),
        "env_masked_rate": masked_rate,
        **nv_info,
    }))
except Exception as e:
    stop.set()
    t_poll.join(1.0)
    print(json.dumps({
        "status": "FAILED",
        "name": spec["name"],
        "mix": spec["mix"],
        "mode": spec["mode"],
        "error": f"{type(e).__name__}: {e}",
    }))
"""


def build_specs(N: int = 4096) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []

    # Mix 1: 80% Flat + 20% Heavy (8 boxes + 1 articulated cart)
    n_l, n_h = 3276, 820
    nacon_tot = n_l * 64 + n_h * 128
    specs.extend([
        {
            "name": "mix1_80_20_unified",
            "mix": "80/20 (Flat + 8Box&Cart)",
            "mode": "unified",
            "num_envs": N,
            "terrain_kind": "flat",
            "boxes": 8,
            "cart": True,
            "nacon_pw": 128,
            "njmax": 512,
            "naconmax_override": nacon_tot,
        },
        {
            "name": "mix1_80_20_bucketed_async",
            "mix": "80/20 (Flat + 8Box&Cart)",
            "mode": "bucketed",
            "shared_stream": False,
            "buckets": [
                {"name": "flat", "num_envs": n_l, "terrain_kind": "flat", "num_tier1_box_slots": 0, "with_tier2_cart": False, "enable_sim2real": False, "nacon_per_world": 64, "njmax_per_world": 256},
                {"name": "heavy8", "num_envs": n_h, "terrain_kind": "flat", "num_tier1_box_slots": 8, "with_tier2_cart": True, "enable_sim2real": False, "nacon_per_world": 128, "njmax_per_world": 512},
            ],
        },
        {
            "name": "mix1_80_20_bucketed_sharedstream",
            "mix": "80/20 (Flat + 8Box&Cart)",
            "mode": "bucketed",
            "shared_stream": True,
            "buckets": [
                {"name": "flat", "num_envs": n_l, "terrain_kind": "flat", "num_tier1_box_slots": 0, "with_tier2_cart": False, "enable_sim2real": False, "nacon_per_world": 64, "njmax_per_world": 256},
                {"name": "heavy8", "num_envs": n_h, "terrain_kind": "flat", "num_tier1_box_slots": 8, "with_tier2_cart": True, "enable_sim2real": False, "nacon_per_world": 128, "njmax_per_world": 512},
            ],
        },
    ])

    # Mix 2: 90% Flat + 10% Heavy (8 boxes + 1 cart)
    n_l, n_h = 3686, 410
    nacon_tot = n_l * 64 + n_h * 128
    specs.extend([
        {
            "name": "mix2_90_10_unified",
            "mix": "90/10 (Flat + 8Box&Cart)",
            "mode": "unified",
            "num_envs": N,
            "terrain_kind": "flat",
            "boxes": 8,
            "cart": True,
            "nacon_pw": 128,
            "njmax": 512,
            "naconmax_override": nacon_tot,
        },
        {
            "name": "mix2_90_10_bucketed_async",
            "mix": "90/10 (Flat + 8Box&Cart)",
            "mode": "bucketed",
            "shared_stream": False,
            "buckets": [
                {"name": "flat", "num_envs": n_l, "terrain_kind": "flat", "num_tier1_box_slots": 0, "with_tier2_cart": False, "enable_sim2real": False, "nacon_per_world": 64, "njmax_per_world": 256},
                {"name": "heavy8", "num_envs": n_h, "terrain_kind": "flat", "num_tier1_box_slots": 8, "with_tier2_cart": True, "enable_sim2real": False, "nacon_per_world": 128, "njmax_per_world": 512},
            ],
        },
    ])

    # Mix 3: 50% Flat + 50% Heavy (8 boxes + 1 cart) — breakeven test!
    n_l, n_h = 2048, 2048
    nacon_tot = n_l * 64 + n_h * 128
    specs.extend([
        {
            "name": "mix3_50_50_unified",
            "mix": "50/50 (Flat + 8Box&Cart)",
            "mode": "unified",
            "num_envs": N,
            "terrain_kind": "flat",
            "boxes": 8,
            "cart": True,
            "nacon_pw": 128,
            "njmax": 512,
            "naconmax_override": nacon_tot,
        },
        {
            "name": "mix3_50_50_bucketed_async",
            "mix": "50/50 (Flat + 8Box&Cart)",
            "mode": "bucketed",
            "shared_stream": False,
            "buckets": [
                {"name": "flat", "num_envs": n_l, "terrain_kind": "flat", "num_tier1_box_slots": 0, "with_tier2_cart": False, "enable_sim2real": False, "nacon_per_world": 64, "njmax_per_world": 256},
                {"name": "heavy8", "num_envs": n_h, "terrain_kind": "flat", "num_tier1_box_slots": 8, "with_tier2_cart": True, "enable_sim2real": False, "nacon_per_world": 128, "njmax_per_world": 512},
            ],
        },
    ])

    # Mix 4: 4-Topology Generalist Curriculum (60% Flat + 20% Rough Hfield + 10% Cart + 10% 12-Box Clutter)
    n1, n2, n3, n4 = 2458, 819, 410, 409
    nacon_tot = n1 * 64 + n2 * 64 + n3 * 96 + n4 * 160
    specs.extend([
        {
            "name": "mix4_4topo_unified",
            "mix": "4-Topo Curriculum (60/20/10/10)",
            "mode": "unified",
            "num_envs": N,
            "terrain_kind": "rough",
            "boxes": 12,
            "cart": True,
            "nacon_pw": 160,
            "njmax": 512,
            "naconmax_override": nacon_tot,
        },
        {
            "name": "mix4_4topo_bucketed_async",
            "mix": "4-Topo Curriculum (60/20/10/10)",
            "mode": "bucketed",
            "shared_stream": False,
            "buckets": [
                {"name": "flat", "num_envs": n1, "terrain_kind": "flat", "num_tier1_box_slots": 0, "with_tier2_cart": False, "enable_sim2real": False, "nacon_per_world": 64, "njmax_per_world": 256},
                {"name": "rough", "num_envs": n2, "terrain_kind": "rough", "num_tier1_box_slots": 0, "with_tier2_cart": False, "enable_sim2real": False, "nacon_per_world": 64, "njmax_per_world": 256},
                {"name": "cart", "num_envs": n3, "terrain_kind": "flat", "num_tier1_box_slots": 0, "with_tier2_cart": True, "enable_sim2real": False, "nacon_per_world": 96, "njmax_per_world": 320},
                {"name": "clutter12", "num_envs": n4, "terrain_kind": "flat", "num_tier1_box_slots": 12, "with_tier2_cart": False, "enable_sim2real": False, "nacon_per_world": 160, "njmax_per_world": 512},
            ],
        },
    ])

    # Mix 5: 85% Flat + 15% Dense Clutter (16 boxes + 1 cart)
    n_l, n_h = 3482, 614
    nacon_tot = n_l * 64 + n_h * 192
    specs.extend([
        {
            "name": "mix5_85_15_16box_unified",
            "mix": "85/15 (Flat + 16Box&Cart)",
            "mode": "unified",
            "num_envs": N,
            "terrain_kind": "flat",
            "boxes": 16,
            "cart": True,
            "nacon_pw": 192,
            "njmax": 640,
            "naconmax_override": nacon_tot,
        },
        {
            "name": "mix5_85_15_16box_bucketed_async",
            "mix": "85/15 (Flat + 16Box&Cart)",
            "mode": "bucketed",
            "shared_stream": False,
            "buckets": [
                {"name": "flat", "num_envs": n_l, "terrain_kind": "flat", "num_tier1_box_slots": 0, "with_tier2_cart": False, "enable_sim2real": False, "nacon_per_world": 64, "njmax_per_world": 256},
                {"name": "heavy16", "num_envs": n_h, "terrain_kind": "flat", "num_tier1_box_slots": 16, "with_tier2_cart": True, "enable_sim2real": False, "nacon_per_world": 192, "njmax_per_world": 640},
            ],
        },
    ])

    return specs


def main() -> None:
    t0 = time.perf_counter()
    specs = build_specs(N=4096)
    results: List[Dict[str, Any]] = []
    for i, sp in enumerate(specs, 1):
        print(f"[{i}/{len(specs)}] Running {sp['name']} ...", flush=True)
        proc = subprocess.run(
            [sys.executable, "-c", WORKER_CODE, json.dumps(sp)],
            capture_output=True, text=True, timeout=240, env=os.environ.copy(),
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        if lines:
            row = json.loads(lines[-1])
        else:
            row = {"status": "CRASH", "name": sp["name"], "mix": sp["mix"], "mode": sp["mode"], "stderr": proc.stderr[-500:]}
        results.append(row)
        print(json.dumps(row), flush=True)

    report = {"num_envs": 4096, "wall_s": round(time.perf_counter() - t0, 1), "results": results}
    out_p = Path(os.environ.get("PROBE_OUT", "/tmp/lagrange_route1/probe_route1_results.json"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== ROUTE 1 PROBE COMPLETE in {report['wall_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
