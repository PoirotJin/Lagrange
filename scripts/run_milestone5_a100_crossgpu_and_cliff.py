#!/usr/bin/env python3
"""Milestone 5 (Cross-GPU Generalization + chi_sync Fine Cliff & Permutation Check).

Directly closes BOTH final /discuss top-ROI recommendations before paper freeze:
  5A (Codex #1 ROI, 9/10): Cross-GPU generalization on A100 (or second GPU)
     - 4-Topo N in {4096, 16384, 32768} (Unified_Midair vs Lagrange R3 K*=3, sync_log=False)
     - Pure physics CUDA-Graph speedup at N=4096
     - Zero-shot transfer of L4-frozen eta_midair=0.8276 on Box12 N=4096 (p_heavy in {0.10, 0.30, 0.60})
  5B (Claude #1 ROI): chi_sync fine transition {3.0, 3.5, 4.0, 4.5, 5.0} + shuffled world-order
     permutation check at chi=3.0 and chi=5.0.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def aligned64(x: float) -> int:
    return max(64, int(np.ceil(float(x) / 64.0) * 64))


def nvml_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return 0.0


def save_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def run_5a_cross_gpu() -> Dict[str, Any]:
    import warp as wp
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env
    from humalab.scene.compiler import SceneCompiler
    from scripts.run_milestone3_l1_l4 import build_4topo_shuffled

    out: Dict[str, Any] = {"scaling_4topo": [], "physics_graph_4096": {}, "frozen_eta_transfer_box12": []}

    # 1. 4-Topo N in {4096, 16384, 32768} (OOM-safe for 16GB T4!)
    for N in (4096, 16384, 32768):
        row: Dict[str, Any] = {"N": N, "arms": {}}
        for arch in ("unified_midair", "bucketed_k3_coalesced"):
            gc.collect()
            torch.cuda.empty_cache()
            try:
                t0 = time.perf_counter()
                env, K, c_tot, _ = build_4topo_shuffled(N, arch, rho=1.25, seed=42)
                torch.cuda.synchronize()
                build_s = time.perf_counter() - t0
                env.reset()
                zero_a = torch.zeros((N, 29), device="cuda:0")
                for _ in range(10):
                    env.step(zero_a)
                torch.cuda.synchronize()
                reps = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    for _ in range(30):
                        env.step(zero_a)
                    torch.cuda.synchronize()
                    reps.append(round((30 * N) / (time.perf_counter() - t0), 1))
                vram = nvml_mb()
                arm_res: Dict[str, Any] = {
                    "status": "OK", "K": K, "c_tot": c_tot, "build_s": round(build_s, 2),
                    "median_fps": round(float(np.median(reps)), 1), "fps_runs": reps,
                    "vram_mb": round(vram, 1),
                }
                if N == 4096:
                    sub_envs = env.envs if hasattr(env, "envs") else [env]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(60):
                        for se in sub_envs:
                            wp.capture_launch(se._control_step_graph, stream=se.wp_stream)
                    torch.cuda.synchronize()
                    dt_p = time.perf_counter() - t0
                    out["physics_graph_4096"][arch] = {
                        "physics_ms_per_step": round(1000.0 * dt_p / 60, 3),
                        "physics_fps": round((60 * N) / dt_p, 1),
                    }
                row["arms"][arch] = arm_res
                del env
            except Exception as exc:
                row["arms"][arch] = {"status": "OOM" if "memory" in str(exc).lower() else "ERROR", "error": str(exc)[:300], "vram_mb": round(nvml_mb(), 1)}
            gc.collect()
            torch.cuda.empty_cache()
        if row["arms"]["unified_midair"].get("status") == "OK" and row["arms"]["bucketed_k3_coalesced"].get("status") == "OK":
            u_fps = row["arms"]["unified_midair"]["median_fps"]
            k_fps = row["arms"]["bucketed_k3_coalesced"]["median_fps"]
            u_vr = row["arms"]["unified_midair"]["vram_mb"]
            k_vr = row["arms"]["bucketed_k3_coalesced"]["vram_mb"]
            row["speedup"] = round(k_fps / max(1e-9, u_fps), 4)
            row["vram_delta_pct"] = round(100.0 * (k_vr - u_vr) / max(1e-9, u_vr), 1)
        out["scaling_4topo"].append(row)
        print(f"  [5A-Scale] N={N}: Uni={row['arms']['unified_midair'].get('median_fps', row['arms']['unified_midair'].get('status'))} vs K3={row['arms']['bucketed_k3_coalesced'].get('median_fps', row['arms']['bucketed_k3_coalesced'].get('status'))} -> {row.get('speedup','OOM')}", flush=True)

    # 2. Zero-shot transfer of L4-frozen eta_midair=0.8276 on Box12 N=4096 (p_heavy in {0.10, 0.30, 0.60})
    N = 4096
    eta_l4 = 0.8276
    for p_heavy in (0.10, 0.30, 0.60):
        n_H = int(round(N * p_heavy))
        n_L = N - n_H
        c_L = aligned64(1.25 * n_L * 24)
        c_H = aligned64(1.25 * n_H * 72)
        c_tot = c_L + c_H

        # Ask R3 with L4-frozen eta_midair whether to split or merge
        # (Use exact same cost formula: base G1 29-DoF + 6 DoF/box, active vs midair cost)
        cost_split = (n_L * 29.0 + n_H * (29.0 + 72.0)) * 1.0 + 0.08 * N * 29.0  # dispatch overhead alpha=0.08
        cost_merge = (n_L * (29.0 + eta_l4 * 72.0) + n_H * (29.0 + 72.0))
        r3_pred_K = 2 if cost_split < cost_merge else 1

        meas: Dict[str, float] = {}
        for mode_name in ("unified_k1", "split_k2"):
            gc.collect()
            torch.cuda.empty_cache()
            if mode_name == "unified_k1":
                active_slots = [0] * n_L + [12] * n_H
                env = make_g1_29dof_locomotion_env(
                    num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
                    enable_sim2real=False, nacon_per_world=max(1, c_tot // N), njmax_per_world=512,
                    naconmax_override=c_tot, shared_pool_drop_policy="bucket",
                    inactive_asset_policy="midair", tier1_active_slots_per_env=active_slots,
                    sync_log=False, device="cuda:0", seed=42,
                )
            else:
                bspecs = [
                    BucketSpec("flat", n_L, "flat", 0, False, False, max(1, c_L // n_L), 256, c_L, "bucket", seed=42),
                    BucketSpec("box12", n_H, "flat", 12, False, False, max(1, c_H // n_H), 512, c_H, "bucket", seed=43),
                ]
                env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)
            env.reset()
            zero_a = torch.zeros((N, 29), device="cuda:0")
            for _ in range(15):
                env.step(zero_a)
            torch.cuda.synchronize()
            reps = []
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(50):
                    env.step(zero_a)
                torch.cuda.synchronize()
                reps.append((50 * N) / (time.perf_counter() - t0))
            meas[mode_name] = round(float(np.median(reps)), 1)
            del env
            gc.collect()
            torch.cuda.empty_cache()

        best_fps = max(meas.values())
        chosen_fps = meas["split_k2"] if r3_pred_K == 2 else meas["unified_k1"]
        regret_pct = round(100.0 * (best_fps - chosen_fps) / best_fps, 2)
        pt = {
            "p_heavy": p_heavy, "eta_l4_frozen": eta_l4, "r3_pred_K": r3_pred_K,
            "unified_k1_fps": meas["unified_k1"], "split_k2_fps": meas["split_k2"],
            "regret_pct": regret_pct,
        }
        out["frozen_eta_transfer_box12"].append(pt)
        print(f"  [5A-Transfer] p_heavy={p_heavy:.2f}: Uni={meas['unified_k1']} vs Split={meas['split_k2']}, R3->K={r3_pred_K}, regret={regret_pct}%", flush=True)

    return out


def run_5b_fine_cliff_and_permutation(N: int = 4096, steps: int = 120) -> Dict[str, Any]:
    """Sweep chi_sync in {3.0, 3.5, 4.0, 4.5, 5.0} + shuffled world-order test at chi=3.0 & 5.0."""
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    n_L = int(N * 0.80)
    n_H = N - n_L
    torch.manual_seed(2026)
    act_seq = (1.5 * torch.randn((steps, N, 29), device="cuda:0")).clamp(-4.0, 4.0)

    # Profile baseline demands
    c_L_hi = aligned64(n_L * 24)
    c_H_hi = aligned64(n_H * 128)
    env_L = make_g1_29dof_locomotion_env(
        num_envs=n_L, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=24, njmax_per_world=256,
        naconmax_override=c_L_hi, shared_pool_drop_policy="bucket",
        sync_log=False, device="cuda:0", seed=77,
    )
    env_H = make_g1_29dof_locomotion_env(
        num_envs=n_H, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=128, njmax_per_world=512,
        naconmax_override=c_H_hi, shared_pool_drop_policy="bucket",
        sync_log=False, device="cuda:0", seed=78,
    )
    env_L.reset()
    env_H.reset()
    dL_trace, dH_trace = [], []
    for t in range(steps):
        env_L.step(act_seq[t, :n_L])
        env_H.step(act_seq[t, n_L:])
        dL_trace.append(int(env_L._peak_nacon_t.item()))
        dH_trace.append(int(env_H._peak_nacon_t.item()))
    del env_L, env_H
    gc.collect()
    torch.cuda.empty_cache()

    dL_arr = np.asarray(dL_trace, dtype=np.int64)
    dH_arr = np.asarray(dH_trace, dtype=np.int64)
    dTot_arr = dL_arr + dH_arr
    max_dL, max_dH, peak_sync = int(dL_arr.max()), int(dH_arr.max()), int(dTot_arr.max())
    C_L = aligned64(max_dL * 1.15)
    slack_arr = np.maximum(1, C_L - dL_arr)

    def solve_c_h(target_chi: float) -> Tuple[int, float, float]:
        best_ch, best_err = 64, 1e9
        for cand in range(64, max(128, max_dH) + 64, 64):
            chi = float(np.max(np.maximum(0, dH_arr - cand) / slack_arr))
            if abs(chi - target_chi) < best_err:
                best_err, best_ch = abs(chi - target_chi), cand
        chi = float(np.max(np.maximum(0, dH_arr - best_ch) / slack_arr))
        gex = float(peak_sync / max(1, C_L + best_ch))
        return best_ch, chi, gex

    rng = np.random.RandomState(999)
    shuf_perm = rng.permutation(N).tolist()
    shuf_L = set(shuf_perm[:n_L])
    shuf_H = set(shuf_perm[n_L:])
    shuf_L_idx = torch.tensor(sorted(shuf_L), dtype=torch.long, device="cuda:0")
    shuf_H_idx = torch.tensor(sorted(shuf_H), dtype=torch.long, device="cuda:0")

    points = []
    configs = [
        (3.0, "contiguous"), (3.5, "contiguous"), (4.0, "contiguous"),
        (4.5, "contiguous"), (5.0, "contiguous"),
        (3.0, "shuffled"), (4.0, "shuffled"), (5.0, "shuffled"),
    ]
    for target_chi, layout in configs:
        C_H, act_chi, gex = solve_c_h(target_chi)
        C_tot = C_L + C_H
        pt: Dict[str, Any] = {
            "target_chi_sync": target_chi, "layout": layout,
            "actual_chi_sync": round(act_chi, 4), "global_peak_demand_ratio": round(gex, 4),
            "C_L": C_L, "C_H": C_H, "C_total": C_tot, "arms": {},
        }
        for arm in ("unified_midair", "lagrange_k2"):
            gc.collect()
            torch.cuda.empty_cache()
            if arm == "unified_midair":
                if layout == "contiguous":
                    active_slots = [0] * n_L + [12] * n_H
                else:
                    active_slots = [12 if i in shuf_H else 0 for i in range(N)]
                env = make_g1_29dof_locomotion_env(
                    num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
                    enable_sim2real=False, nacon_per_world=max(1, C_tot // N), njmax_per_world=512,
                    naconmax_override=C_tot, shared_pool_drop_policy="bucket",
                    inactive_asset_policy="midair", tier1_active_slots_per_env=active_slots,
                    sync_log=False, device="cuda:0", seed=77,
                )
            else:
                gL = list(range(n_L)) if layout == "contiguous" else sorted(shuf_L)
                gH = list(range(n_L, N)) if layout == "contiguous" else sorted(shuf_H)
                bspecs = [
                    BucketSpec("light", n_L, "flat", 0, False, False, max(1, C_L // n_L), 256, C_L, "bucket", seed=77, global_env_ids=gL),
                    BucketSpec("heavy", n_H, "flat", 12, False, False, max(1, C_H // n_H), 512, C_H, "bucket", seed=78, global_env_ids=gH),
                ]
                env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)

            env.reset()
            light_inv, heavy_inv, tot_val, ovf_steps, max_nacon_seen = 0, 0, 0, 0, 0
            for t in range(steps):
                _, _, _, _, extras = env.step(act_seq[t])
                vm = extras["step_valid_mask"].to(torch.bool)
                if layout == "contiguous":
                    light_inv += int((~vm[:n_L]).sum().item())
                    heavy_inv += int((~vm[n_L:]).sum().item())
                else:
                    light_inv += int((~vm[shuf_L_idx]).sum().item())
                    heavy_inv += int((~vm[shuf_H_idx]).sum().item())
                tot_val += int(vm.sum().item())
                if hasattr(env, "envs"):
                    pk = sum(int(b._peak_nacon_t.item()) for b in env.envs)
                    step_ovf = any(int(b._peak_nacon_t.item()) >= int(b.naconmax) for b in env.envs)
                else:
                    pk = int(env._peak_nacon_t.item())
                    step_ovf = pk >= int(env.naconmax)
                max_nacon_seen = max(max_nacon_seen, pk)
                if step_ovf:
                    ovf_steps += 1
            pt["arms"][arm] = {
                "light_collateral_pct": round(100.0 * light_inv / (steps * n_L), 4),
                "heavy_invalid_pct": round(100.0 * heavy_inv / (steps * n_H), 4),
                "valid_transition_ratio_pct": round(100.0 * tot_val / (steps * N), 4),
                "global_overflow_steps": ovf_steps,
                "max_nacon_seen": max_nacon_seen,
            }
            del env
            gc.collect()
            torch.cuda.empty_cache()
        points.append(pt)
        print(f"  [5B] chi={target_chi:.1f} ({layout}): Uni_L={pt['arms']['unified_midair']['light_collateral_pct']}% (ovf={pt['arms']['unified_midair']['global_overflow_steps']}, max_nacon={pt['arms']['unified_midair']['max_nacon_seen']}/{C_tot}) | "
              f"K2_L={pt['arms']['lagrange_k2']['light_collateral_pct']}% (valid={pt['arms']['lagrange_k2']['valid_transition_ratio_pct']}%)", flush=True)

    return {
        "profile": {"max_dL": max_dL, "max_dH": max_dH, "peak_sync": peak_sync, "C_L": C_L},
        "points": points,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/milestone5_crossgpu_l4_a100.json")
    args = ap.parse_args()
    out_path = Path(args.out)
    t0 = time.perf_counter()
    rep: Dict[str, Any] = {
        "meta": {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
        },
        "part5a_cross_gpu": None,
        "part5b_fine_cliff": None,
    }
    save_json(out_path, rep)
    print("=== MILESTONE 5: Cross-GPU Generalization + Fine Cliff & World-Order Check ===", flush=True)
    try:
        rep["part5a_cross_gpu"] = run_5a_cross_gpu()
    except Exception:
        rep["part5a_cross_gpu"] = {"status": "ERROR", "error": traceback.format_exc()}
    save_json(out_path, rep)

    try:
        rep["part5b_fine_cliff"] = run_5b_fine_cliff_and_permutation(N=4096, steps=120)
    except Exception:
        rep["part5b_fine_cliff"] = {"status": "ERROR", "error": traceback.format_exc()}
    rep["meta"]["total_wall_s"] = round(time.perf_counter() - t0, 2)
    save_json(out_path, rep)
    Path("/content/m5.done").write_text("DONE\n")
    print(f"=== MILESTONE 5 COMPLETE in {rep['meta']['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
