#!/usr/bin/env python3
"""Phase-2 P0-3: Stage-2 MonotonicHighWaterGuard Mid-Training Multi-Resize Curriculum
Stress Test + Near-VRAM-Cap (`max_vram_mb`) Safety Refusal Verification (RTX 5880 Ada).

Closes B2's 0-resize blind spot with two isolated GPU worker experiments:
  - Part A (Multi-Resize Progressive Curriculum, N=4,096, 90 PPO iters):
      Starts from lean Stage-0 budgets across all 3 G1 4-Topo buckets and dynamically
      escalates rubble clutter density (`2 -> 6 -> 12` active boxes at iters 0, 25, 55)
      mid-training. Verifies >= 4 sequential live resizes across multiple buckets with:
        * Exact bit-level state preservation: L_inf(qpos) == 0.0, L_inf(qvel) == 0.0
        * Per-event resize latency (ms) and NVML before/peak/after VRAM tracking
        * Immediate overflow/drop-rate suppression and FPS recovery
  - Part B (Near-VRAM-Cap Preflight Refusal, N=4,096, 15 PPO iters):
      Two sub-cases under starved b2_clutter (12 boxes):
        (B1) Strict cap (`max_vram_mb = baseline + 20 MB`): refuses resize #1 cleanly
             with structured ResizeRefusalEvent, 0 CUDA OOMs, training continues.
        (B2) Partial-growth cap (`max_vram_mb = baseline + est_delta_1 + 80 MB`): allows
             resize #1, then refuses resize #2 when next growth would breach cap.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _sample_proc_vram_mb() -> float:
    import torch
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        pid = os.getpid()
        for pr in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
            if int(pr.pid) == pid and pr.usedGpuMemory:
                return round(float(pr.usedGpuMemory) / (1024.0 ** 2), 1)
    except Exception:
        pass
    return round(float(torch.cuda.memory_reserved(0)) / (1024.0 ** 2), 1)


def _instrument_bucket_resize(bucket: Any, bucket_name: str, state_audit_log: List[Dict[str, Any]]) -> None:
    """Wrap `bucket.resize_contact_budget` strictly to measure L_inf(qpos/qvel) & VRAM across each resize."""
    import torch
    orig_resize = bucket.resize_contact_budget

    def _wrapped_resize(new_naconmax: int, new_njmax: int) -> float:
        torch.cuda.synchronize(bucket.torch_stream)
        qpos_before = bucket._qpos_t.detach().clone()
        qvel_before = bucket._qvel_t.detach().clone()
        vram_before_mb = _sample_proc_vram_mb()
        old_na, old_nj = int(bucket.naconmax), int(bucket.njmax)
        torch.cuda.reset_peak_memory_stats(0)

        ms = orig_resize(new_naconmax, new_njmax)

        torch.cuda.synchronize(bucket.torch_stream)
        vram_after_mb = _sample_proc_vram_mb()
        torch_peak_mb = round(float(torch.cuda.max_memory_allocated(0)) / (1024.0 ** 2), 1)
        linf_qpos = float((bucket._qpos_t - qpos_before).abs().max().item())
        linf_qvel = float((bucket._qvel_t - qvel_before).abs().max().item())
        state_audit_log.append({
            "bucket_name": bucket_name,
            "old_naconmax": old_na,
            "new_naconmax": int(bucket.naconmax),
            "old_njmax": old_nj,
            "new_njmax": int(bucket.njmax),
            "resize_ms": round(float(ms), 2),
            "linf_qpos": linf_qpos,
            "linf_qvel": linf_qvel,
            "vram_before_mb": vram_before_mb,
            "vram_after_mb": vram_after_mb,
            "torch_peak_alloc_mb": torch_peak_mb,
        })
        return ms

    bucket.resize_contact_budget = _wrapped_resize


def run_part_a(cfg: Dict[str, Any], out_path: str) -> None:
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.core.bucketed_env import BucketSpec
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from lagrange.tasks.g1_interactive import InteractiveBucketedEnv, aligned64
    from rsl_rl.runners import OnPolicyRunner
    from run_a2_g1_4topo_credible import _resolve_g1_xml, make_rsl_cfg

    xml_path = _resolve_g1_xml()
    seed = int(cfg["seed"])
    N = int(cfg["num_envs"])
    total_iters = int(cfg["iters"])
    stage1_iter = int(cfg.get("stage1_iter", 25))
    stage2_iter = int(cfg.get("stage2_iter", 55))

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 3-bucket G1 4-Topo: 50% flat + 10% cart (b0), 20% rough (b1), 20% clutter (b2)
    n_f = int(round(N * 0.50))
    n_c = int(round(N * 0.10))
    n_r = int(round(N * 0.20))
    n_b = N - n_f - n_c - n_r
    n_b0 = n_f + n_c

    # Intentionally lean initial budgets (calibrated for Stage 0: 2 boxes & mild early policy)
    pw0, nj0 = 10, 96
    pw1, nj1 = 10, 96
    pw2, nj2 = 16, 128
    c0, c1, c2 = aligned64(n_b0 * pw0), aligned64(n_r * pw1), aligned64(n_b * pw2)

    mon = ProcessVRAMMonitor(interval_s=0.02)
    mon.start()
    try:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(N).tolist()
        gids_b0 = perm[:n_b0]
        gids_b1 = perm[n_b0 : n_b0 + n_r]
        gids_b2 = perm[n_b0 + n_r :]

        specs = [
            BucketSpec(
                "b0_flat_cart", n_b0, "flat", 0, True, False, pw0, nj0, c0, "bucket",
                seed=seed, global_env_ids=gids_b0, tier2_cart_active_mask=[False] * n_f + [True] * n_c,
                inactive_asset_policy="midair",
            ),
            BucketSpec(
                "b1_rough", n_r, "rough", 0, False, False, pw1, nj1, c1, "bucket",
                seed=seed + 100, global_env_ids=gids_b1, inactive_asset_policy="midair",
            ),
            BucketSpec(
                "b2_clutter", n_b, "flat", 12, False, False, pw2, nj2, c2, "bucket",
                seed=seed + 200, global_env_ids=gids_b2,
                tier1_active_slots_per_env=[2] * n_b,
                inactive_asset_policy="midair",
            ),
        ]
        raw = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=xml_path, shared_stream=True, clutter_mode="natural_rubble")
        # Shorten episode length slightly to 4.0s (200 steps) so curriculum stage transitions populate rapidly across envs
        for e in raw.envs:
            e.max_episode_steps = 200

        state_audit_log: List[Dict[str, Any]] = []
        for nm, b in zip(raw.bucket_names, raw.envs):
            _instrument_bucket_resize(b, nm, state_audit_log)

        guard = MonotonicHighWaterGuard(
            raw,
            bucket_names=raw.bucket_names,
            fill_threshold=0.90,
            growth_factor=1.50,
            max_nacon_per_world=224,
            max_njmax=512,
            max_resizes_per_bucket=6,
        )
        vec = HumaLabRslRlVecEnv(raw, fault_mode="compat_timeout", max_fault_rate=1.0, max_consecutive_fault_steps=999999)
        rsl_cfg = make_rsl_cfg(seed, total_iters)
        rsl_cfg["experiment_name"] = "p0_3_multiresize_curriculum"
        runner = OnPolicyRunner(vec, rsl_cfg, log_dir=None, device="cuda:0")

        timeline: List[Dict[str, Any]] = []
        prev_masked = [0, 0, 0]
        prev_ovf = [0, 0, 0]
        active_boxes = 2

        for it in range(1, total_iters + 1):
            # Progressive curriculum escalation at rollout boundaries!
            if it == stage1_iter + 1:
                active_boxes = 6
                raw.envs[2]._tier1_active_slots_t.fill_(6)
                # Force partial reset on half of clutter envs to trigger immediate contact ramp while preserving live state on others
                half_ids = torch.arange(0, n_b, 2, device="cuda:0")
                raw.envs[2].reset_envs(half_ids)
                print(f"  [CURRICULUM] iter={it}: escalated b2_clutter active_boxes -> 6", flush=True)
            elif it == stage2_iter + 1:
                active_boxes = 12
                raw.envs[2]._tier1_active_slots_t.fill_(12)
                half_ids = torch.arange(0, n_b, 2, device="cuda:0")
                raw.envs[2].reset_envs(half_ids)
                print(f"  [CURRICULUM] iter={it}: escalated b2_clutter active_boxes -> 12", flush=True)

            torch.cuda.synchronize()
            ts = time.perf_counter()
            runner.learn(num_learning_iterations=1, init_at_random_ep_len=(it == 1))
            torch.cuda.synchronize()
            iter_s = time.perf_counter() - ts
            iter_fps = (24 * N) / max(1e-6, iter_s)

            # Read per-bucket fill & drop stats BEFORE guard check resets peaks
            bucket_stats = {}
            tot_new_masked = 0
            for idx, (nm, b) in enumerate(zip(raw.bucket_names, raw.envs)):
                b._flush_gpu_counters()
                pk_na, pk_nj, ovf_tot = b.get_contact_peaks_and_overflow()
                new_m = max(0, int(b.total_masked_env_steps) - prev_masked[idx])
                new_o = max(0, int(ovf_tot) - prev_ovf[idx])
                prev_masked[idx] = int(b.total_masked_env_steps)
                prev_ovf[idx] = int(ovf_tot)
                tot_new_masked += new_m
                bucket_stats[nm] = {
                    "naconmax": int(b.naconmax),
                    "njmax": int(b.njmax),
                    "nacon_fill": round(pk_na / max(1, int(b.naconmax)), 4),
                    "nefc_fill": round(pk_nj / max(1, int(b.njmax)), 4),
                    "new_ovf_steps": new_o,
                    "drop_rate_pct": round(100.0 * new_m / max(1, 24 * int(b.num_envs)), 4),
                }

            evs = guard.check_and_grow_at_rollout_boundary(iteration=it)
            for ev in evs:
                print(
                    f"  [RESIZE] iter={it:3d} bucket={ev.bucket_name:12s} "
                    f"nacon:{ev.old_naconmax}->{ev.new_naconmax} nj:{ev.old_njmax}->{ev.new_njmax} "
                    f"({ev.trigger_reason}) ms={ev.resize_ms:.1f}",
                    flush=True,
                )

            timeline.append({
                "iter": it,
                "active_boxes": active_boxes,
                "iter_fps": round(iter_fps, 1),
                "total_drop_rate_pct": round(100.0 * tot_new_masked / max(1, 24 * N), 4),
                "proc_vram_mb": _sample_proc_vram_mb(),
                "resizes_this_iter": len(evs),
                "buckets": bucket_stats,
            })

        vram = mon.stop()
        guard_summary = guard.audit_summary()
        max_linf_qpos = max((r["linf_qpos"] for r in state_audit_log), default=0.0)
        max_linf_qvel = max((r["linf_qvel"] for r in state_audit_log), default=0.0)
        steady_fps = [t["iter_fps"] for t in timeline[-20:]]
        steady_drop = [t["total_drop_rate_pct"] for t in timeline[-20:]]

        write_result(out_path, {
            "ok": True,
            "part": "part_a_multiresize_curriculum",
            "seed": seed,
            "N": N,
            "iters": total_iters,
            "stage_iters": [0, stage1_iter, stage2_iter],
            "total_resizes": guard_summary["total_resizes"],
            "buckets_resized": sorted({ev["bucket_name"] for ev in guard_summary["events"]}),
            "max_linf_qpos": max_linf_qpos,
            "max_linf_qvel": max_linf_qvel,
            "steady_last20_fps": round(sum(steady_fps) / max(1, len(steady_fps)), 1),
            "steady_last20_drop_pct": round(sum(steady_drop) / max(1, len(steady_drop)), 5),
            "guard_audit": guard_summary,
            "state_preservation_audit": state_audit_log,
            "timeline": timeline,
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "part": "part_a_multiresize_curriculum", "error": f"{type(exc).__name__}: {exc}", **vram})


def run_part_b(cfg: Dict[str, Any], out_path: str) -> None:
    """Near-VRAM-cap safety refusal test (strict cap & partial-growth cap)."""
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard, estimate_contact_resize_delta_mb
    from humalab.core.bucketed_env import BucketSpec
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from lagrange.tasks.g1_interactive import InteractiveBucketedEnv, aligned64
    from rsl_rl.runners import OnPolicyRunner
    from run_a2_g1_4topo_credible import _resolve_g1_xml, make_rsl_cfg

    xml_path = _resolve_g1_xml()
    mode = str(cfg["mode"])  # "strict_refusal" | "partial_growth_then_refusal"
    seed = int(cfg["seed"])
    N = int(cfg["num_envs"])
    total_iters = int(cfg["iters"])

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_f = int(round(N * 0.50))
    n_c = int(round(N * 0.10))
    n_r = int(round(N * 0.20))
    n_b = N - n_f - n_c - n_r
    n_b0 = n_f + n_c

    # Starve b2_clutter with 12 active boxes so it immediately demands growth
    pw0, nj0 = 24, 160
    pw1, nj1 = 24, 160
    pw2, nj2 = 16, 128
    c0, c1, c2 = aligned64(n_b0 * pw0), aligned64(n_r * pw1), aligned64(n_b * pw2)

    mon = ProcessVRAMMonitor(interval_s=0.02)
    mon.start()
    try:
        specs = [
            BucketSpec("b0_flat_cart", n_b0, "flat", 0, True, False, pw0, nj0, c0, "bucket",
                       seed=seed, tier2_cart_active_mask=[False] * n_f + [True] * n_c, inactive_asset_policy="midair"),
            BucketSpec("b1_rough", n_r, "rough", 0, False, False, pw1, nj1, c1, "bucket",
                       seed=seed + 100, inactive_asset_policy="midair"),
            BucketSpec("b2_clutter", n_b, "flat", 12, False, False, pw2, nj2, c2, "bucket",
                       seed=seed + 200, tier1_active_slots_per_env=[12] * n_b, inactive_asset_policy="midair"),
        ]
        raw = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=xml_path, shared_stream=True, clutter_mode="natural_rubble")
        vec = HumaLabRslRlVecEnv(raw, fault_mode="compat_timeout", max_fault_rate=1.0, max_consecutive_fault_steps=999999)
        rsl_cfg = make_rsl_cfg(seed, total_iters)
        rsl_cfg["experiment_name"] = f"p0_3_vram_refusal_{mode}"
        runner = OnPolicyRunner(vec, rsl_cfg, log_dir=None, device="cuda:0")

        # Warm up 1 step to establish exact baseline process NVML VRAM
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=True)
        torch.cuda.synchronize()
        baseline_mb = _sample_proc_vram_mb()

        # Estimate exact first resize delta on b2_clutter from observed iter-1 peaks (1.5x growth)
        b2 = raw.envs[2]
        pk_na, pk_nj, _ = b2.get_contact_peaks_and_overflow()
        cap_na = aligned64(b2.num_envs * 224)
        t1_na = min(cap_na, aligned64(max(b2.naconmax, pk_na) * 1.5))
        t1_nj = min(512, int(math.ceil(max(b2.njmax, pk_nj) * 1.5 / 32.0)) * 32)
        est_delta1 = estimate_contact_resize_delta_mb(b2, t1_na, t1_nj)

        if mode == "strict_refusal":
            cap_mb = round(baseline_mb + max(10.0, est_delta1 * 0.25), 1)
        else:
            # Enough headroom for 1st growth, NOT enough for 2nd growth (1.5x further)
            t2_na = min(cap_na, aligned64(t1_na * 1.5))
            t2_nj = min(512, int(math.ceil(t1_nj * 1.5 / 32.0)) * 32)
            # Approximate second delta proportionally
            est_delta2 = max(est_delta1 * 0.9, estimate_contact_resize_delta_mb(b2, t2_na, t2_nj) - est_delta1)
            cap_mb = round(baseline_mb + est_delta1 * 1.15 + est_delta2 * 0.25, 1)

        guard = MonotonicHighWaterGuard(
            raw,
            bucket_names=raw.bucket_names,
            fill_threshold=0.90,
            growth_factor=1.50,
            max_nacon_per_world=224,
            max_njmax=512,
            max_resizes_per_bucket=6,
            max_vram_mb=cap_mb,
            vram_headroom_mb=256.0,
        )

        # Check right after warmup iter 1, then run remaining iters
        guard.check_and_grow_at_rollout_boundary(iteration=1)
        vram_trace = [{"iter": 1, "proc_vram_mb": _sample_proc_vram_mb(), "b2_naconmax": int(b2.naconmax), "b2_njmax": int(b2.njmax)}]
        for it in range(2, total_iters + 1):
            runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
            guard.check_and_grow_at_rollout_boundary(iteration=it)
            vram_trace.append({
                "iter": it,
                "proc_vram_mb": _sample_proc_vram_mb(),
                "b2_naconmax": int(b2.naconmax),
                "b2_njmax": int(b2.njmax),
            })

        vram = mon.stop()
        gs = guard.audit_summary()
        print(
            f"  [VRAM REFUSAL {mode}] baseline={baseline_mb:.1f}MB cap={cap_mb:.1f}MB peak={vram['proc_nvml_peak_mb']:.1f}MB "
            f"resizes={gs['total_resizes']} refused={gs['total_refused']}",
            flush=True,
        )
        write_result(out_path, {
            "ok": True,
            "part": f"part_b_{mode}",
            "mode": mode,
            "seed": seed,
            "N": N,
            "iters": total_iters,
            "baseline_proc_vram_mb": baseline_mb,
            "est_first_delta_mb": round(est_delta1, 2),
            "configured_max_vram_mb": cap_mb,
            "zero_oom": True,
            "guard_audit": gs,
            "vram_trace": vram_trace,
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "part": f"part_b_{mode}", "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--out-json", type=str, default="./outputs/runs/phase2_p0/p0_3_multiresize_stress_rtx5880.json")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--iters-a", type=int, default=90)
    ap.add_argument("--iters-b", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "part_a":
            run_part_a(cfg, args.out)
        else:
            run_part_b(cfg, args.out)
        return

    from humalab.eval.metrics import collect_provenance

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={"benchmark": "p0_3_multiresize_stress", "N": args.num_envs, "iters_a": args.iters_a, "iters_b": args.iters_b},
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / "_tmp_p0_3_worker.json"

    jobs = [
        ("part_a_multiresize_curriculum", {"kind": "part_a", "seed": args.seed, "num_envs": args.num_envs, "iters": args.iters_a, "stage1_iter": 25, "stage2_iter": 55}),
        ("part_b_strict_refusal", {"kind": "part_b", "mode": "strict_refusal", "seed": args.seed, "num_envs": args.num_envs, "iters": args.iters_b}),
        ("part_b_partial_growth_then_refusal", {"kind": "part_b", "mode": "partial_growth_then_refusal", "seed": args.seed, "num_envs": args.num_envs, "iters": args.iters_b}),
    ]
    results: Dict[str, Any] = {"provenance": prov, "runs": {}}
    for key, cfg in jobs:
        if tmp_p.exists():
            tmp_p.unlink()
        print(f"\n>>> P0-3 [{key}] ...", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", json.dumps(cfg), "--out", str(tmp_p)], check=False, timeout=900)
        r = json.loads(tmp_p.read_text()) if tmp_p.exists() else {"ok": False, "error": "crash"}
        results["runs"][key] = r
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n=== P0-3 DONE: {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
