"""Week 2 Day 1 Diagnostic & P0 Verification Probe (NVIDIA L4, MJWarp 4.1.0).

Answers every P0/P1 diagnostic check before launching Week 2 multi-seed PPO learning curves:
  Part 1 (N=4096, 3-repeat median/IQR + NVML SM clock + Full PPO with CUDA Event breakdown):
    - Built-in inactive_asset_policy ("midair" pinned inside CUDA Graph, "sleep") with ZERO skip_ppo!
    - Matched-action standing Gaussian actions for Env FPS vs PPO FPS (eliminates action-distribution mismatch).
    - Weighted R3 coalesced capacity (B4/B5 total_naconmax conserved at 367k!).
  Part 2 (Multi-Stream vs Single-Stream + Single-Bucket T(n) Curve):
    - C3_K4_multistream vs C3_K4_serialstream at N=4096.
    - Single-bucket Flat T(n) for n in {256, 512, 1024, 2048, 4096}.
  Part 3 (R3 Exhaustive 4-Topo Partition Enumeration + Cost-Model MAPE + 98/2 K*=1 Check):
    - Measures all 5 legal Bell-number partitions of 4-Topo (rough isolated) on L4.
    - Verifies R3 greedy pick == empirical global optimum and checks R3 K*=1 on N=256 98/2.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


WORKER_CODE = r"""
import json, os, statistics, subprocess, sys, threading, time
import torch
from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.core.sim_env import make_g1_29dof_locomotion_env
from humalab.scene import (
    ArticulatedPropSpec,
    BoxPropSpec,
    EnvAssetRecipe,
    FlatTerrainSpec,
    RoughHeightfieldSpec,
    SceneCompiler,
    compile_recipes_to_env,
)
from humalab.train.hetero_ppo import PPOConfig, train_four_state_ppo

spec = json.loads(sys.argv[1])
pid = os.getpid()
peak_mb = [0.0]
sm_clocks = []
temps = []
stop = threading.Event()

def poll_nvml():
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
            clk_out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
            c_str, t_str = [x.strip() for x in clk_out.split(",")]
            sm_clocks.append(float(c_str))
            temps.append(float(t_str))
        except Exception:
            pass
        stop.wait(0.1)

t_poll = threading.Thread(target=poll_nvml, daemon=True)
t_poll.start()

def build_recipes(kind: str, N: int, shuffled: bool = False):
    raw = []
    if kind == "mix_80_20":
        n_l = int(N * 0.8)
        for _ in range(n_l):
            raw.append((FlatTerrainSpec(), ()))
        for _ in range(N - n_l):
            props = tuple(BoxPropSpec(asset_id=f"b{k}") for k in range(8)) + (ArticulatedPropSpec(asset_id="cart"),)
            raw.append((FlatTerrainSpec(), props))
    elif kind == "mix_4topo":
        n1 = int(N * 0.6)
        n2 = int(N * 0.2)
        n3 = int(N * 0.1)
        n4 = N - n1 - n2 - n3
        for _ in range(n1):
            raw.append((FlatTerrainSpec(), ()))
        for _ in range(n2):
            raw.append((RoughHeightfieldSpec(seed=42), ()))
        for _ in range(n3):
            raw.append((FlatTerrainSpec(), (ArticulatedPropSpec(asset_id="cart"),)))
        for _ in range(n4):
            raw.append((FlatTerrainSpec(), tuple(BoxPropSpec(asset_id=f"b{k}") for k in range(12))))
    elif kind == "mix_98_2_small":
        n_heavy = max(1, int(round(N * 0.02)))
        for _ in range(N - n_heavy):
            raw.append((FlatTerrainSpec(), ()))
        for _ in range(n_heavy):
            raw.append((FlatTerrainSpec(), (BoxPropSpec(asset_id="b0"), BoxPropSpec(asset_id="b1"))))
    else:
        raise ValueError(kind)
    if shuffled:
        import random
        rng = random.Random(2026)
        rng.shuffle(raw)
    return [EnvAssetRecipe(env_id=eid, terrain=terr, props=props) for eid, (terr, props) in enumerate(raw)]

try:
    t0 = time.perf_counter()
    mode = spec["mode"]
    extra = {}

    if mode == "unified":
        N = int(spec["num_envs"])
        n_light = int(spec.get("light_envs", 0))
        boxes = int(spec.get("boxes", 0))
        cart = bool(spec.get("cart", False))
        t1_slots = ([0] * n_light + [boxes] * (N - n_light)) if (n_light > 0 and boxes > 0) else None
        t2_mask = ([False] * n_light + [True] * (N - n_light)) if (n_light > 0 and cart) else None
        env = make_g1_29dof_locomotion_env(
            num_envs=N,
            terrain_kind=spec["terrain_kind"],
            num_tier1_box_slots=boxes,
            with_tier2_cart=cart,
            enable_sim2real=False,
            nacon_per_world=int(spec["nacon_pw"]),
            njmax_per_world=int(spec["njmax"]),
            naconmax_override=spec.get("naconmax_override"),
            inactive_asset_policy=str(spec.get("inactive_asset_policy", "parked")),
            tier1_active_slots_per_env=t1_slots,
            tier2_cart_active_mask=t2_mask,
            device="cuda:0",
            seed=42,
        )
        extra["fused_graph_enabled"] = bool(env._fused_graph_enabled)
        extra["nv"] = int(env.nv)
        extra["naconmax"] = int(env.naconmax)
    elif mode == "compiler":
        recipes = build_recipes(spec["recipe_kind"], int(spec["num_envs"]), shuffled=bool(spec.get("shuffled", False)))
        comp = SceneCompiler(max_tier1_slots=2)
        t_c0 = time.perf_counter()
        env = compile_recipes_to_env(
            recipes,
            compiler=comp,
            device="cuda:0",
            enable_sim2real=False,
            enable_coalescing=bool(spec.get("enable_coalescing", False)),
            launch_cost_world_eq=float(spec.get("launch_cost_world_eq", 1200.0)),
            shared_stream=bool(spec.get("shared_stream", False)),
        )
        extra["compile_wall_s"] = round(time.perf_counter() - t_c0, 3)
        extra["compile_summary"] = env.compile_summary()
        extra["fused_graph_enabled"] = all(bool(e._fused_graph_enabled) for e in env.envs)
        extra["naconmax"] = int(sum(e.naconmax for e in env.envs))
    elif mode == "k_scale":
        K = int(spec["K"])
        N = int(spec["num_envs"])
        base = N // K
        bspecs = [
            BucketSpec(
                name=f"flat_{k}",
                num_envs=base + (N - base * K if k == K - 1 else 0),
                terrain_kind="flat",
                enable_sim2real=False,
                nacon_per_world=64,
                njmax_per_world=256,
            )
            for k in range(K)
        ]
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=bool(spec.get("shared_stream", False)))
        extra["K"] = K
        extra["shared_stream"] = bool(spec.get("shared_stream", False))
        extra["fused_graph_enabled"] = all(bool(e._fused_graph_enabled) for e in env.envs)
    elif mode == "manual_4topo_partition":
        # Explicit partition of 4-Topo (N=4096: 2457 flat, 819 rough, 409 cart, 411 12-box) for exhaustive Bell enumeration
        N = 4096
        n_f, n_r, n_c, n_b = 2457, 819, 409, 411
        part_id = spec["partition_id"]
        # Rough is always isolated (hard terrain invariant)
        b_rough = BucketSpec("rough", n_r, "rough", 0, False, False, 64, 256, n_r * 64)
        if part_id == "P1_K4_all_sep":
            bspecs = [
                BucketSpec("flat", n_f, "flat", 0, False, False, 64, 256, n_f * 64),
                BucketSpec("cart", n_c, "flat", 0, True, False, 128, 512, n_c * 128),
                b_rough,
                BucketSpec("box12", n_b, "flat", 12, False, False, 256, 1024, n_b * 256),
            ]
        elif part_id == "P2_K3_flat_cart":
            bspecs = [
                BucketSpec("flat_cart", n_f + n_c, "flat", 0, True, False, 74, 512, n_f * 64 + n_c * 128,
                           tier2_cart_active_mask=[False] * n_f + [True] * n_c),
                b_rough,
                BucketSpec("box12", n_b, "flat", 12, False, False, 256, 1024, n_b * 256),
            ]
        elif part_id == "P3_K3_flat_box12":
            bspecs = [
                BucketSpec("flat_box12", n_f + n_b, "flat", 12, False, False, 92, 1024, n_f * 64 + n_b * 256,
                           tier1_active_slots_per_env=[0] * n_f + [12] * n_b, inactive_asset_policy="midair"),
                BucketSpec("cart", n_c, "flat", 0, True, False, 128, 512, n_c * 128),
                b_rough,
            ]
        elif part_id == "P4_K3_cart_box12":
            bspecs = [
                BucketSpec("flat", n_f, "flat", 0, False, False, 64, 256, n_f * 64),
                BucketSpec("cart_box12", n_c + n_b, "flat", 12, True, False, 192, 1024, n_c * 128 + n_b * 256,
                           tier2_cart_active_mask=[True] * n_c + [False] * n_b,
                           tier1_active_slots_per_env=[0] * n_c + [12] * n_b, inactive_asset_policy="midair"),
                b_rough,
            ]
        elif part_id == "P5_K2_all_flat_merged":
            bspecs = [
                BucketSpec("all_flat", n_f + n_c + n_b, "flat", 12, True, False, 96, 1024, n_f * 64 + n_c * 128 + n_b * 256,
                           tier2_cart_active_mask=[False] * n_f + [True] * n_c + [False] * n_b,
                           tier1_active_slots_per_env=[0] * (n_f + n_c) + [12] * n_b, inactive_asset_policy="midair"),
                b_rough,
            ]
        else:
            raise ValueError(part_id)
        env = HumaLabBucketedEnv(bspecs, device="cuda:0")
        extra["partition_id"] = part_id
        extra["compile_summary"] = env.compile_summary()
        extra["fused_graph_enabled"] = all(bool(e._fused_graph_enabled) for e in env.envs)
        extra["naconmax"] = int(sum(e.naconmax for e in env.envs))
        # Compute R3 predicted cost for MAPE check
        comp = SceneCompiler(max_tier1_slots=2)
        pred_cost = 0.0
        for s_b, e_b in zip(bspecs, env.envs):
            t_sig = "rough_hfield:0" if s_b.terrain_kind == "rough" else "flat:0"
            pred_cost += comp.estimate_bucket_cost(s_b.num_envs, int(e_b.nv), t_sig)
        pred_cost += len(bspecs) * 1200.0
        extra["r3_pred_cost"] = round(pred_cost, 1)
    else:
        raise ValueError(mode)

    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0

    # Matched-action Env FPS (3 repeats x 40 steps with small Gaussian N(0, 0.05) standing actions)
    env.reset(seed=42)
    torch.manual_seed(42)
    act_pool = [torch.randn((env.num_envs, env.num_actions), device="cuda:0") * 0.05 for _ in range(8)]
    for i in range(16):
        env.step(act_pool[i % 8])
    torch.cuda.synchronize()
    env.reset_telemetry()

    n_rep = int(spec.get("repeats", 3))
    n_steps = int(spec.get("steps", 40))
    rep_fps = []
    rep_ms = []
    for r in range(n_rep):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for st_i in range(n_steps):
            env.step(act_pool[st_i % 8])
        torch.cuda.synchronize()
        dt_s = max(1e-6, time.perf_counter() - t1)
        rep_fps.append((n_steps * env.num_envs) / dt_s)
        rep_ms.append(1000.0 * dt_s / n_steps)

    env_fps_med = statistics.median(rep_fps)
    env_ms_med = statistics.median(rep_ms)
    env_fps_iqr = (max(rep_fps) - min(rep_fps)) if len(rep_fps) >= 2 else 0.0
    env_tb = env.get_telemetry_breakdown()
    env_vram_mb = peak_mb[0]

    # Full PPO with CUDA Event profiling (NO skip_ppo on main cases!)
    ppo_att_fps = None
    ppo_eff_fps = None
    prof_bd = {}
    if not spec.get("skip_ppo", False):
        obs0, ex0 = env.reset(seed=42)
        cobs0 = ex0["observations"].get("critic", obs0)
        cfg = PPOConfig(
            obs_dim=obs0.shape[-1], critic_obs_dim=cobs0.shape[-1], action_dim=env.num_actions,
            hidden_dims=(256, 128, 64), lr=1e-3, num_epochs=4, num_minibatches=4,
            use_obs_norm=True, desired_kl=0.01, invalid_handling="four_state_mask",
        )
        _ = train_four_state_ppo(env, num_iters=1, horizon=8, cfg=cfg, seed=42, profile=False)
        torch.cuda.synchronize()
        ppo_res = train_four_state_ppo(env, num_iters=4, horizon=16, cfg=cfg, seed=42, profile=True)
        torch.cuda.synchronize()
        ppo_att_fps = ppo_res["attempted_fps"]
        ppo_eff_fps = ppo_res["effective_fps"]
        prof_bd = ppo_res["profile_breakdown"]

    ppo_vram_mb = peak_mb[0]
    stop.set()
    t_poll.join(1.0)
    masked_rate = env_tb.get("global_masked_rate", env_tb.get("final_masked_rate", 0.0))
    clk_med = round(statistics.median(sm_clocks), 1) if sm_clocks else None
    clk_min = round(min(sm_clocks), 1) if sm_clocks else None
    temp_max = round(max(temps), 1) if temps else None
    print(json.dumps({
        "status": "OK",
        "name": spec["name"],
        "group": spec["group"],
        "num_envs": env.num_envs,
        "build_s": round(build_s, 3),
        "env_fps_median": round(env_fps_med, 1),
        "env_fps_spread": round(env_fps_iqr, 1),
        "env_ms_per_step": round(env_ms_med, 3),
        "ppo_attempted_fps": ppo_att_fps,
        "ppo_effective_fps": ppo_eff_fps,
        "profile_breakdown": prof_bd,
        "env_vram_mb": round(env_vram_mb, 1),
        "ppo_peak_vram_mb": round(ppo_vram_mb, 1),
        "env_masked_rate": masked_rate,
        "sm_clock_med_mhz": clk_med,
        "sm_clock_min_mhz": clk_min,
        "gpu_temp_max_c": temp_max,
        **extra,
    }))
except Exception as e:
    stop.set()
    t_poll.join(1.0)
    import traceback
    print(json.dumps({
        "status": "FAILED",
        "name": spec["name"],
        "group": spec["group"],
        "error": f"{type(e).__name__}: {e}",
        "tb": traceback.format_exc()[-500:],
    }))
"""


def build_specs() -> List[Dict[str, Any]]:
    N = 4096
    n_l80 = int(N * 0.8)
    return [
        # Part 1: Full-PPO Fair H2H (built-in midair/sleep, matched actions, CUDA Event breakdown, weighted R3 cap)
        {
            "name": "P1_A2_80_20_unified_midair_builtin",
            "group": "part1_h2h_ppo",
            "mode": "unified",
            "num_envs": N,
            "terrain_kind": "flat",
            "boxes": 8,
            "cart": True,
            "light_envs": n_l80,
            "inactive_asset_policy": "midair",
            "nacon_pw": 128,
            "njmax": 512,
            "naconmax_override": n_l80 * 64 + (N - n_l80) * 128,
        },
        {
            "name": "P1_A4_80_20_compiler_K2",
            "group": "part1_h2h_ppo",
            "mode": "compiler",
            "recipe_kind": "mix_80_20",
            "num_envs": N,
            "enable_coalescing": True,
        },
        {
            "name": "P1_B1_4topo_unified_midair_builtin",
            "group": "part1_h2h_ppo",
            "mode": "unified",
            "num_envs": N,
            "terrain_kind": "rough",
            "boxes": 12,
            "cart": True,
            "light_envs": int(N * 0.9),
            "inactive_asset_policy": "midair",
            "nacon_pw": 160,
            "njmax": 512,
            "naconmax_override": 367232,  # Exact same total_naconmax budget as B2/B4!
        },
        {
            "name": "P1_B2_4topo_compiler_K4",
            "group": "part1_h2h_ppo",
            "mode": "compiler",
            "recipe_kind": "mix_4topo",
            "num_envs": N,
            "enable_coalescing": False,
        },
        {
            "name": "P1_B4_4topo_coalesced_K3_weighted",
            "group": "part1_h2h_ppo",
            "mode": "compiler",
            "recipe_kind": "mix_4topo",
            "num_envs": N,
            "enable_coalescing": True,
        },
        {
            "name": "P1_B5_4topo_coalesced_shuffled_K3",
            "group": "part1_h2h_ppo",
            "mode": "compiler",
            "recipe_kind": "mix_4topo",
            "num_envs": N,
            "shuffled": True,
            "enable_coalescing": True,
        },
        # Part 2: Multi-stream vs Single-stream + Single-bucket T(n) Curve
        {"name": "P2_K4_multistream", "group": "part2_streams_tn", "mode": "k_scale", "K": 4, "num_envs": N, "shared_stream": False, "skip_ppo": True},
        {"name": "P2_K4_serialstream", "group": "part2_streams_tn", "mode": "k_scale", "K": 4, "num_envs": N, "shared_stream": True, "skip_ppo": True},
        {"name": "P2_Tn_256", "group": "part2_streams_tn", "mode": "k_scale", "K": 1, "num_envs": 256, "skip_ppo": True},
        {"name": "P2_Tn_512", "group": "part2_streams_tn", "mode": "k_scale", "K": 1, "num_envs": 512, "skip_ppo": True},
        {"name": "P2_Tn_1024", "group": "part2_streams_tn", "mode": "k_scale", "K": 1, "num_envs": 1024, "skip_ppo": True},
        {"name": "P2_Tn_2048", "group": "part2_streams_tn", "mode": "k_scale", "K": 1, "num_envs": 2048, "skip_ppo": True},
        {"name": "P2_Tn_4096", "group": "part2_streams_tn", "mode": "k_scale", "K": 1, "num_envs": 4096, "skip_ppo": True},
        # Part 3: Exhaustive 4-Topo Bell Enumeration (all 5 legal partitions) + 98/2 K*=1 Check
        {"name": "P3_Bell_P1_K4_all_sep", "group": "part3_r3_optimality", "mode": "manual_4topo_partition", "partition_id": "P1_K4_all_sep", "skip_ppo": True},
        {"name": "P3_Bell_P2_K3_flat_cart", "group": "part3_r3_optimality", "mode": "manual_4topo_partition", "partition_id": "P2_K3_flat_cart", "skip_ppo": True},
        {"name": "P3_Bell_P3_K3_flat_box12", "group": "part3_r3_optimality", "mode": "manual_4topo_partition", "partition_id": "P3_K3_flat_box12", "skip_ppo": True},
        {"name": "P3_Bell_P4_K3_cart_box12", "group": "part3_r3_optimality", "mode": "manual_4topo_partition", "partition_id": "P4_K3_cart_box12", "skip_ppo": True},
        {"name": "P3_Bell_P5_K2_all_flat", "group": "part3_r3_optimality", "mode": "manual_4topo_partition", "partition_id": "P5_K2_all_flat_merged", "skip_ppo": True},
        {"name": "P3_98_2_N256_R3_K1", "group": "part3_r3_optimality", "mode": "compiler", "recipe_kind": "mix_98_2_small", "num_envs": 256, "enable_coalescing": True, "skip_ppo": True},
        {"name": "P3_98_2_N256_NoCoal_K2", "group": "part3_r3_optimality", "mode": "compiler", "recipe_kind": "mix_98_2_small", "num_envs": 256, "enable_coalescing": False, "skip_ppo": True},
    ]


def main() -> None:
    t0 = time.perf_counter()
    specs = build_specs()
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
            row = {"status": "CRASH", "name": sp["name"], "group": sp["group"], "stderr": proc.stderr[-500:]}
        results.append(row)
        print(json.dumps(row), flush=True)

    report = {"wall_s": round(time.perf_counter() - t0, 1), "results": results}
    out_p = Path(os.environ.get("PROBE_OUT", "/tmp/probe_week2_day1.json"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== WEEK 2 DAY 1 PROBE COMPLETE in {report['wall_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
