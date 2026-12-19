"""Week 1 Fairness & Compiler Verification Probe (RTX 4090 D, N=4096, MJWarp 4.1.0).

Answers 3 key reviewer questions directly on GPU:
  1. Strongest Single-Pool Baseline Fairness Check (80/20 Flat + 8Box&Cart, N=4096):
     - Unified_Standard_Parked: standard parked boxes on floor
     - Unified_ZeroContact_Midair: unused 80% light worlds hold boxes at z=500m (ZERO box-floor contacts!)
     - Unified_MJWarp_Sleep: enables MuJoCo 4.1 native mjENBL_SLEEP island sleeping!
     - Lagrange_SceneCompiler_2Bucket: compiled directly from 4096 EnvAssetRecipes!
  2. End-to-End SceneCompiler -> HumaLabBucketedEnv (4-Topo Curriculum, N=4096):
     - Contiguous vs Randomly Shuffled/Interleaved global env_ids!
     - Unified_4Topo_ZeroContact_Midair vs Lagrange_SceneCompiler_4Bucket!
  3. Bucket-Count Overhead Scaling (K = 1, 2, 4, 8 at fixed N=4096):
     - Measures exact pure multi-bucket launch/merge overhead floor on homogeneous Flat G1.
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
import json, os, subprocess, sys, threading, time
import mujoco
import torch
import mujoco_warp as mjw
import warp as wp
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

def build_recipes(kind: str, N: int, shuffled: bool = False):
    recipes = []
    if kind == "mix_80_20":
        n_l = int(N * 0.8)
        raw = []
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
        raw = []
        for _ in range(n1):
            raw.append((FlatTerrainSpec(), ()))
        for _ in range(n2):
            raw.append((RoughHeightfieldSpec(seed=42), ()))
        for _ in range(n3):
            raw.append((FlatTerrainSpec(), (ArticulatedPropSpec(asset_id="cart"),)))
        for _ in range(n4):
            raw.append((FlatTerrainSpec(), tuple(BoxPropSpec(asset_id=f"b{k}") for k in range(12))))
    else:
        raise ValueError(kind)
    if shuffled:
        import random
        rng = random.Random(2026)
        rng.shuffle(raw)
    for eid, (terr, props) in enumerate(raw):
        recipes.append(EnvAssetRecipe(env_id=eid, terrain=terr, props=props))
    return recipes

try:
    t0 = time.perf_counter()
    mode = spec["mode"]
    extra_info = {}

    if mode.startswith("unified"):
        env = make_g1_29dof_locomotion_env(
            num_envs=spec["num_envs"],
            terrain_kind=spec["terrain_kind"],
            num_tier1_box_slots=spec["boxes"],
            with_tier2_cart=spec["cart"],
            enable_sim2real=False,
            nacon_per_world=spec["nacon_pw"],
            njmax_per_world=spec["njmax"],
            naconmax_override=spec.get("naconmax_override"),
            enable_sleep=(mode == "unified_sleep"),
            device="cuda:0",
            seed=42,
        )
        sleep_bit = getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", None)
        extra_info["sleep_enabled"] = bool(mode == "unified_sleep" and sleep_bit is not None and (int(env.mjm.opt.enableflags) & int(sleep_bit)))
        extra_info["nv"] = int(env.nv)
        extra_info["fused_graph_enabled"] = bool(env._fused_graph_enabled)
        if env._fused_graph_error:
            extra_info["fused_graph_error"] = env._fused_graph_error
    elif mode == "compiler":
        recipes = build_recipes(spec["recipe_kind"], spec["num_envs"], shuffled=bool(spec.get("shuffled", False)))
        t_c0 = time.perf_counter()
        comp = SceneCompiler(max_tier1_slots=2)
        env = compile_recipes_to_env(
            recipes,
            compiler=comp,
            device="cuda:0",
            enable_sim2real=False,
            enable_coalescing=bool(spec.get("enable_coalescing", False)),
            launch_cost_world_eq=float(spec.get("launch_cost_world_eq", 1200.0)),
        )
        extra_info["compile_wall_s"] = round(time.perf_counter() - t_c0, 3)
        extra_info["compile_summary"] = env.compile_summary()
        extra_info["fused_graph_enabled"] = all(bool(e._fused_graph_enabled) for e in env.envs)
        errs = [e._fused_graph_error for e in env.envs if e._fused_graph_error]
        if errs:
            extra_info["fused_graph_errors"] = errs
    elif mode == "k_scale":
        K = int(spec["K"])
        N = int(spec["num_envs"])
        base = N // K
        bspecs = []
        for k in range(K):
            nk = base + (N - base * K if k == K - 1 else 0)
            bspecs.append(BucketSpec(
                name=f"flat_{k}", num_envs=nk, terrain_kind="flat",
                enable_sim2real=False, nacon_per_world=64, njmax_per_world=256,
            ))
        env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=bool(spec.get("shared_stream", False)))
        extra_info["K"] = K
        extra_info["fused_graph_enabled"] = all(bool(e._fused_graph_enabled) for e in env.envs)
        errs = [e._fused_graph_error for e in env.envs if e._fused_graph_error]
        if errs:
            extra_info["fused_graph_errors"] = errs
    else:
        raise ValueError(mode)

    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0

    env.reset(seed=42)
    # Zero-contact midair park hook for strongest possible single-pool baseline fairness test:
    # For the light worlds (0..n_light-1), keep unused boxes suspended at z=500m with qvel=0 so they generate ZERO contacts!
    n_light = int(spec.get("zero_contact_light_envs", 0))
    def park_light_midair():
        if n_light > 0 and hasattr(env, "tier1_box_qpos_starts"):
            for s, qs in enumerate(env.tier1_box_qpos_starts):
                env._qpos_t[:n_light, qs + 0] = 60.0 + 1.5 * s
                env._qpos_t[:n_light, qs + 1] = 60.0
                env._qpos_t[:n_light, qs + 2] = 500.0
                env._qpos_t[:n_light, qs + 3] = 1.0
                env._qpos_t[:n_light, qs + 4 : qs + 7] = 0.0
                vs = env.tier1_box_qvel_starts[s]
                env._qvel_t[:n_light, vs : vs + 6] = 0.0

    # Let sleep settle if unified_sleep
    torch.manual_seed(42)
    act = torch.empty((env.num_envs, env.num_actions), device="cuda:0").uniform_(-0.5, 0.5)
    for _ in range(20 if mode == "unified_sleep" else 10):
        park_light_midair()
        env.step(act)
    torch.cuda.synchronize()
    env.reset_telemetry()

    n_steps = 50
    nacon_buf = torch.zeros(n_steps, dtype=torch.int32, device="cuda:0") if hasattr(env, "_peak_nacon_t") else None
    t1 = time.perf_counter()
    for step_i in range(n_steps):
        park_light_midair()
        env.step(act)
        if nacon_buf is not None:
            nacon_buf[step_i] = env._peak_nacon_t[0]
    torch.cuda.synchronize()
    env_fps = (n_steps * env.num_envs) / max(1e-6, time.perf_counter() - t1)
    env_tb = env.get_telemetry_breakdown()
    env_vram_mb = peak_mb[0]
    if nacon_buf is not None:
        extra_info["mean_active_nacon"] = round(float(nacon_buf.float().mean().item()), 1)

    # Full end-to-end 4-State PPO FPS (except pure zero-contact midair hack where auto-reset resets boxes unless wrapped)
    ppo_att_fps = None
    ppo_eff_fps = None
    if not spec.get("skip_ppo", False):
        obs0, ex0 = env.reset(seed=42)
        cobs0 = ex0["observations"].get("critic", obs0)
        cfg = PPOConfig(
            obs_dim=obs0.shape[-1], critic_obs_dim=cobs0.shape[-1], action_dim=env.num_actions,
            hidden_dims=(256, 128, 64), lr=1e-3, num_epochs=4, num_minibatches=4,
            use_obs_norm=True, desired_kl=0.01, invalid_handling="four_state_mask",
        )
        _ = train_four_state_ppo(env, num_iters=1, horizon=8, cfg=cfg, seed=42)
        torch.cuda.synchronize()
        ppo_res = train_four_state_ppo(env, num_iters=4, horizon=16, cfg=cfg, seed=42)
        torch.cuda.synchronize()
        ppo_att_fps = ppo_res["attempted_fps"]
        ppo_eff_fps = ppo_res["effective_fps"]

    ppo_vram_mb = peak_mb[0]
    stop.set()
    t_poll.join(1.0)
    masked_rate = env_tb.get("global_masked_rate", env_tb.get("final_masked_rate", 0.0))
    print(json.dumps({
        "status": "OK",
        "name": spec["name"],
        "group": spec["group"],
        "mode": mode,
        "num_envs": env.num_envs,
        "build_s": round(build_s, 3),
        "env_fps": round(env_fps, 1),
        "ppo_attempted_fps": ppo_att_fps,
        "ppo_effective_fps": ppo_eff_fps,
        "env_vram_mb": round(env_vram_mb, 1),
        "ppo_peak_vram_mb": round(ppo_vram_mb, 1),
        "env_masked_rate": masked_rate,
        **extra_info,
    }))
except Exception as e:
    stop.set()
    t_poll.join(1.0)
    print(json.dumps({
        "status": "FAILED",
        "name": spec["name"],
        "group": spec["group"],
        "mode": spec["mode"],
        "error": f"{type(e).__name__}: {e}",
    }))
"""


def build_specs(N: int = 4096) -> List[Dict[str, Any]]:
    n_l80 = int(N * 0.8)
    return [
        # Group A: Strongest Single-Pool Baseline Fairness Check (80/20 Flat + 8Box&Cart)
        {
            "name": "A1_80_20_unified_parked",
            "group": "A_fairness_80_20",
            "mode": "unified",
            "num_envs": N,
            "terrain_kind": "flat",
            "boxes": 8,
            "cart": True,
            "nacon_pw": 128,
            "njmax": 512,
            "naconmax_override": n_l80 * 64 + (N - n_l80) * 128,
            "skip_ppo": True,
        },
        {
            "name": "A2_80_20_unified_zero_contact_midair",
            "group": "A_fairness_80_20",
            "mode": "unified_midair",
            "num_envs": N,
            "terrain_kind": "flat",
            "boxes": 8,
            "cart": True,
            "nacon_pw": 128,
            "njmax": 512,
            "naconmax_override": n_l80 * 64 + (N - n_l80) * 128,
            "zero_contact_light_envs": n_l80,
            "skip_ppo": True,
        },
        {
            "name": "A3_80_20_unified_mjwarp_sleep",
            "group": "A_fairness_80_20",
            "mode": "unified_sleep",
            "num_envs": N,
            "terrain_kind": "flat",
            "boxes": 8,
            "cart": True,
            "nacon_pw": 128,
            "njmax": 512,
            "naconmax_override": n_l80 * 64 + (N - n_l80) * 128,
            "skip_ppo": True,
        },
        {
            "name": "A4_80_20_compiler_contiguous",
            "group": "A_fairness_80_20",
            "mode": "compiler",
            "recipe_kind": "mix_80_20",
            "shuffled": False,
            "num_envs": N,
        },
        # Group B: 4-Topo Curriculum — Zero-Contact Midair Superset vs SceneCompiler (Contiguous & Shuffled!)
        {
            "name": "B1_4topo_unified_zero_contact_midair",
            "group": "B_compiler_4topo",
            "mode": "unified_midair",
            "num_envs": N,
            "terrain_kind": "rough",
            "boxes": 12,
            "cart": True,
            "nacon_pw": 160,
            "njmax": 512,
            "naconmax_override": 314528,
            "zero_contact_light_envs": int(N * 0.9),  # 90% of worlds have NO 12-box clutter!
            "skip_ppo": True,
        },
        {
            "name": "B2_4topo_compiler_contiguous",
            "group": "B_compiler_4topo",
            "mode": "compiler",
            "recipe_kind": "mix_4topo",
            "shuffled": False,
            "num_envs": N,
        },
        {
            "name": "B3_4topo_compiler_shuffled_interleaved",
            "group": "B_compiler_4topo",
            "mode": "compiler",
            "recipe_kind": "mix_4topo",
            "shuffled": True,
            "num_envs": N,
        },
        {
            "name": "B4_4topo_compiler_coalesced_K3",
            "group": "B_compiler_4topo",
            "mode": "compiler",
            "recipe_kind": "mix_4topo",
            "shuffled": False,
            "enable_coalescing": True,
            "launch_cost_world_eq": 1200.0,
            "num_envs": N,
        },
        {
            "name": "B5_4topo_compiler_coalesced_shuffled_K3",
            "group": "B_compiler_4topo",
            "mode": "compiler",
            "recipe_kind": "mix_4topo",
            "shuffled": True,
            "enable_coalescing": True,
            "launch_cost_world_eq": 1200.0,
            "num_envs": N,
        },
        # Group C: Pure Multi-Bucket Launch Overhead Scaling (K = 1, 2, 4, 8 on homogeneous Flat N=4096)
        {"name": "C1_flat_K1", "group": "C_k_scaling", "mode": "k_scale", "K": 1, "num_envs": N},
        {"name": "C2_flat_K2", "group": "C_k_scaling", "mode": "k_scale", "K": 2, "num_envs": N},
        {"name": "C3_flat_K4", "group": "C_k_scaling", "mode": "k_scale", "K": 4, "num_envs": N},
        {"name": "C4_flat_K8", "group": "C_k_scaling", "mode": "k_scale", "K": 8, "num_envs": N},
    ]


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
            row = {"status": "CRASH", "name": sp["name"], "group": sp["group"], "stderr": proc.stderr[-500:]}
        results.append(row)
        print(json.dumps(row), flush=True)

    report = {"num_envs": 4096, "wall_s": round(time.perf_counter() - t0, 1), "results": results}
    out_p = Path(os.environ.get("PROBE_OUT", "/tmp/lagrange_week1/probe_week1_results.json"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== WEEK 1 PROBE COMPLETE in {report['wall_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
