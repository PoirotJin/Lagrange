#!/usr/bin/env python3
"""Route B2 (`feat/lagrange-v2`): Long-Horizon Model-Free PPO Locomotion Endurance & Convergence Verification.

Validates Lagrange over full long-horizon RL training (Unitree G1-29DoF 4-Topo Interactive:
50% Flat / 20% Rough / 20% Cart / 10% Box12 Clutter; unmodified rsl-rl-lib 6.1.0 PPO):
  - Paired arms: `lagrange` (K*=3, Stage-1 Auto-Cal + Stage-2 MonotonicHighWaterGuard)
                 vs `unified` (K=1, matched C_total)
  - Scale: N = 8,192, 2,000 iterations x 3 paired seeds [42, 43, 44] (= 393.2M env steps/seed)
  - Endurance & Zero-Drift Telemetry (sampled every 50 iterations):
      * Chunk kFPS & kFPS drift (last 500 iters vs iters 100..600)
      * PyTorch allocated/reserved VRAM + per-PID NVML peak + CPU RSS (leak detection)
      * Cumulative overflow_steps, fault_rate_pct, and Stage-2 Guard resize events
  - Asymptotic Policy Quality:
      * Periodic GPU 4-Topo evaluation curves at [200, 500, 1000, 1500, 2000] iters
      * Fixed independent 4-Topology CPU MuJoCo 4.1.0 Referee (bug-fixed pre-reset `still_alive`
        tracking so terminated envs never overwrite `end_x` with auto-reset origin 0.0!)
        run on BOTH iter=200 and final iter=2000 checkpoints to quantify 200->2000 gain!
      * Saves iter=200 and iter=2000 actor checkpoints for all Lagrange seeds.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)


def eval_g1_4topo_cpu_referee_fixed(policy_fn, xml_path: str, cmd_vx: float = 0.65, horizon: int = 250, n_envs: int = 8) -> Dict[str, Any]:
    """Independent pure-CPU MuJoCo 4.1.0 4-Topo referee with FIXED pre-reset `still_alive` tracking."""
    import torch
    from hetero_interactive_env import make_g1_interactive_bucket_env
    from humalab.eval.metrics import locomotion_gate_metrics
    from tensordict import TensorDict

    specs = [
        ("flat", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False, nacon_per_world=64, njmax_per_world=256)),
        ("rough", dict(terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False, nacon_per_world=64, njmax_per_world=256)),
        ("cart", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True, nacon_per_world=96, njmax_per_world=256)),
        ("clutter", dict(terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False, nacon_per_world=160, njmax_per_world=512)),
    ]
    out: Dict[str, Any] = {}
    for name, kw in specs:
        e = make_g1_interactive_bucket_env(num_envs=n_envs, xml_path=xml_path, device="cpu", seed=999, **kw)
        e.reset(seed=999)
        e.command_manager.commands[:, 0] = cmd_vx
        e.command_manager.commands[:, 1] = 0.0
        e.command_manager.commands[:, 2] = 0.0
        if name == "cart":
            e._cart_goal_x.fill_(1.25)
        e._cur_add_noise = False
        obs = e.obs_manager.compute_all(e, add_noise=False)["policy"]

        alive = torch.ones(n_envs, dtype=torch.bool)
        ep_ret = torch.zeros(n_envs, dtype=torch.float32)
        vel_sq = torch.zeros(n_envs, dtype=torch.float32)
        steps_alive = torch.zeros(n_envs, dtype=torch.float32)
        start_x = e.root_pos[:, 0].clone()
        end_x = start_x.clone()
        max_x = start_x.clone()
        start_cart = e.cart_pos_x.clone()
        max_cart = start_cart.clone()

        with torch.no_grad():
            for _ in range(horizon):
                td = TensorDict({"actor": obs.to("cuda:0")}, batch_size=[n_envs], device="cuda:0")
                act = policy_fn(td).to("cpu")
                obs, rew, term, trunc, _ = e.step(act)
                e.command_manager.commands[:, 0] = cmd_vx
                e.command_manager.commands[:, 1] = 0.0
                e.command_manager.commands[:, 2] = 0.0
                e._cur_add_noise = False
                obs = e.obs_manager.compute_all(e, add_noise=False)["policy"]

                # CRITICAL FIX: `e.step()` auto-resets terminated envs back to origin x~0!
                # Update position/velocity metrics ONLY for `still_alive = alive & (~term) & (~trunc)`
                # so terminated envs preserve their true last-alive x instead of overwriting with 0.0!
                still_alive = alive & (~term) & (~trunc)
                ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
                v_err = torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1)
                vel_sq += torch.where(still_alive, v_err, torch.zeros_like(v_err))
                steps_alive += still_alive.float()
                end_x = torch.where(still_alive, e.root_pos[:, 0], end_x)
                max_x = torch.where(still_alive, torch.maximum(max_x, e.root_pos[:, 0]), max_x)
                max_cart = torch.where(still_alive, torch.maximum(max_cart, e.cart_pos_x), max_cart)
                alive = still_alive

        rmse = float(torch.sqrt(vel_sq.sum() / torch.clamp(steps_alive.sum(), min=1.0)).item())
        fwd_m = float((end_x - start_x).mean().item())
        ep_s = float(steps_alive.mean().item()) * float(e.dt)
        alive_pct = 100.0 * float(steps_alive.mean().item()) / float(horizon)
        gate = locomotion_gate_metrics(
            forward_m=fwd_m,
            episode_s=ep_s,
            cmd_vx=cmd_vx,
            vel_rmse=rmse,
            alive_pct=alive_pct,
        )
        gate["full_horizon_survival_pct"] = round(100.0 * float(alive.float().mean().item()), 2)
        gate["return"] = round(float(ep_ret.mean().item()), 3)
        gate["max_dx_m"] = round(float((max_x - start_x).mean().item()), 3)
        if name == "cart":
            gate["cart_disp_m"] = round(float((max_cart - start_cart).mean().item()), 3)
            gate["cart_goal_success_pct"] = round(100.0 * float((max_cart >= (e._cart_goal_x - 0.15)).float().mean().item()), 2)
        if name == "clutter":
            gate["clutter_traversal_success_pct"] = round(100.0 * float(((max_x - start_x) >= 1.5).float().mean().item()), 2)
        out[name] = gate
    out["weighted_return"] = round(
        0.5 * out["flat"]["return"] + 0.2 * out["rough"]["return"] + 0.2 * out["cart"]["return"] + 0.1 * out["clutter"]["return"],
        3,
    )
    return out


def run_worker(cfg: Dict[str, Any], out_path: str) -> None:
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from hetero_interactive_env import (
        InteractiveBucketedEnv,
        InteractiveEvaluator,
        aligned64,
        make_g1_interactive_bucket_env,
    )
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.core.bucketed_env import BucketSpec
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from rsl_rl.runners import OnPolicyRunner
    from run_a2_g1_4topo_credible import _resolve_g1_xml, make_rsl_cfg
    from tensordict import TensorDict

    xml_path = _resolve_g1_xml()
    arm = str(cfg["arm"])
    seed = int(cfg["seed"])
    N = int(cfg["num_envs"])
    total_iters = int(cfg["iters"])
    snap_iters = sorted({int(x) for x in cfg["snap_iters"] if 0 < int(x) <= total_iters} | {total_iters})
    cal_budgets = cfg.get("cal_budgets")
    ckpt_dir = Path(cfg["ckpt_dir"]) if cfg.get("ckpt_dir") else None

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_f, n_r, n_c = int(round(N * 0.50)), int(round(N * 0.20)), int(round(N * 0.20))
    n_b = N - n_f - n_r - n_c
    n_b0 = n_f + n_c

    pw0 = int(cal_budgets["b0_flat_cart"]["nacon_per_world"])
    pw1 = int(cal_budgets["b1_rough"]["nacon_per_world"])
    pw2 = int(cal_budgets["b2_clutter"]["nacon_per_world"])
    nj0 = int(cal_budgets["b0_flat_cart"]["njmax"])
    nj1 = int(cal_budgets["b1_rough"]["njmax"])
    nj2 = int(cal_budgets["b2_clutter"]["njmax"])

    c0, c1, c2 = aligned64(n_b0 * pw0), aligned64(n_r * pw1), aligned64(n_b * pw2)
    c_tot = c0 + c1 + c2

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        t_build0 = time.perf_counter()
        guard = None
        if arm == "unified":
            rng = np.random.default_rng(seed)
            perm = rng.permutation(N)
            active_slots = [0] * N
            cart_mask = [False] * N
            for idx in perm[n_f + n_r : n_f + n_r + n_c]:
                cart_mask[int(idx)] = True
            for idx in perm[n_f + n_r + n_c :]:
                active_slots[int(idx)] = 12
            raw = make_g1_interactive_bucket_env(
                num_envs=N, terrain_kind="rough", num_tier1_box_slots=12, with_tier2_cart=True,
                tier1_active_slots_per_env=active_slots, tier2_cart_active_mask=cart_mask,
                inactive_asset_policy="midair", xml_path=xml_path,
                nacon_per_world=max(1, c_tot // N), njmax_per_world=max(nj0, nj1, nj2), naconmax_override=c_tot,
                seed=seed,
            )
            k_buckets = 1
        elif arm == "lagrange":
            rng = np.random.default_rng(seed)
            perm = rng.permutation(N).tolist()
            gids_b0 = perm[:n_b0]
            gids_b1 = perm[n_b0 : n_b0 + n_r]
            gids_b2 = perm[n_b0 + n_r :]
            specs = [
                BucketSpec("b0_flat_cart", n_b0, "flat", 0, True, False, pw0, nj0, c0, "bucket",
                           seed=seed, global_env_ids=gids_b0, tier2_cart_active_mask=[False] * n_f + [True] * n_c,
                           inactive_asset_policy="midair"),
                BucketSpec("b1_rough", n_r, "rough", 0, False, False, pw1, nj1, c1, "bucket",
                           seed=seed + 100, global_env_ids=gids_b1, inactive_asset_policy="midair"),
                BucketSpec("b2_clutter", n_b, "flat", 12, False, False, pw2, nj2, c2, "bucket",
                           seed=seed + 200, global_env_ids=gids_b2, inactive_asset_policy="midair"),
            ]
            raw = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=xml_path, shared_stream=True, clutter_mode="natural_rubble")
            guard = MonotonicHighWaterGuard(raw, bucket_names=["b0_flat_cart", "b1_rough", "b2_clutter"], fill_threshold=0.90)
            k_buckets = 3
        else:
            raise ValueError(arm)

        vec = HumaLabRslRlVecEnv(raw, fault_mode="compat_timeout", max_fault_rate=1.0, max_consecutive_fault_steps=999999)
        rsl_cfg = make_rsl_cfg(seed, total_iters)
        rsl_cfg["experiment_name"] = f"b2_ppo_long_{arm}"
        runner = OnPolicyRunner(vec, rsl_cfg, log_dir=None, device="cuda:0")
        build_s = round(time.perf_counter() - t_build0, 2)

        snapshots = []
        endurance_log = []
        train_wall_s = 0.0
        done_iters = 0
        chunk_period = 50 if total_iters >= 100 else max(1, total_iters // 2)

        while done_iters < total_iters:
            if done_iters < 5:
                chunk = 1
            else:
                next_sn = next((m for m in snap_iters if m > done_iters), total_iters)
                next_tick = ((done_iters // chunk_period) + 1) * chunk_period
                target = min(next_sn, next_tick, total_iters)
                chunk = max(1, target - done_iters)

            torch.cuda.synchronize()
            ts = time.perf_counter()
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=(done_iters == 0))
            torch.cuda.synchronize()
            dt_chunk = time.perf_counter() - ts
            train_wall_s += dt_chunk
            done_iters += chunk

            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(iteration=done_iters)

            if done_iters >= 5 and (done_iters % chunk_period == 0 or done_iters in snap_iters):
                chunk_fps = (chunk * 24 * N) / max(1e-6, dt_chunk)
                cum_fps = (done_iters * 24 * N) / max(1e-6, train_wall_s)
                rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                torch_alloc_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
                torch_res_mb = torch.cuda.memory_reserved() / (1024.0 ** 2)
                endurance_log.append({
                    "iter": done_iters,
                    "wall_s": round(train_wall_s, 1),
                    "chunk_fps": round(chunk_fps, 1),
                    "cum_fps": round(cum_fps, 1),
                    "torch_alloc_mb": round(torch_alloc_mb, 1),
                    "torch_reserved_mb": round(torch_res_mb, 1),
                    "cpu_rss_mb": round(rss_mb, 1),
                    "guard_resizes": len(guard.events) if guard is not None else 0,
                })
                if done_iters % 200 == 0 or done_iters in snap_iters:
                    print(
                        f"  [{arm:8s} s{seed}] it={done_iters:4d}/{total_iters} wall={train_wall_s:6.1f}s "
                        f"chunk_fps={chunk_fps:8.0f} cum_fps={cum_fps:8.0f} rss={rss_mb:6.0f}MB",
                        flush=True,
                    )

            if done_iters in snap_iters:
                sd_cpu = {k: v.detach().cpu().clone() for k, v in runner.alg.actor.state_dict().items()}
                snapshots.append((done_iters, round(train_wall_s, 2), sd_cpu))

        vram = mon.stop()
        if hasattr(raw, "envs"):
            for e in raw.envs:
                e._flush_gpu_counters()
            ovf_steps = sum(e.overflow_steps for e in raw.envs)
            masked_env_steps = sum(e.total_masked_env_steps for e in raw.envs)
        else:
            raw._flush_gpu_counters()
            ovf_steps = raw.overflow_steps
            masked_env_steps = raw.total_masked_env_steps
        guard_audit = guard.audit_summary() if guard is not None else None

        # Compute throughput & RSS drift (late window vs early steady window)
        early_pts = [p["chunk_fps"] for p in endurance_log if 100 <= p["iter"] <= 600]
        late_pts = [p["chunk_fps"] for p in endurance_log if p["iter"] > max(600, total_iters - 500)]
        kfps_drift_pct = (
            round(100.0 * (sum(late_pts) / len(late_pts) / max(1e-6, sum(early_pts) / len(early_pts)) - 1.0), 2)
            if (early_pts and late_pts)
            else 0.0
        )
        rss_early = endurance_log[min(2, len(endurance_log) - 1)]["cpu_rss_mb"] if endurance_log else 0.0
        rss_final = endurance_log[-1]["cpu_rss_mb"] if endurance_log else 0.0

        saved_ckpts: Dict[str, str] = {}
        if ckpt_dir is not None and arm == "lagrange":
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            for it_k, _, sd_cpu in snapshots:
                if it_k in (200, total_iters):
                    cp = ckpt_dir / f"b2_lagrange_g1_4topo_it{it_k}_s{seed}.pt"
                    torch.save(
                        {
                            "arm": arm, "seed": seed, "N": N, "iters": it_k,
                            "obs_dim": 115, "act_dim": 29,
                            "actor_state_dict": sd_cpu, "rsl_cfg": rsl_cfg,
                        },
                        cp,
                    )
                    saved_ckpts[f"it{it_k}"] = str(cp)

        actor_eval = runner.get_inference_policy(device="cuda:0")
        torch.cuda.synchronize()
        del runner, vec, raw
        gc.collect()
        torch.cuda.empty_cache()

        evaluator = InteractiveEvaluator(xml_path=xml_path, device="cuda:0", seed=777)
        curve = []
        ev = {}
        for it_k, wall_k, sd_cpu in snapshots:
            actor_eval.load_state_dict({k: v.to("cuda:0") for k, v in sd_cpu.items()})
            ev = evaluator.evaluate(lambda o: actor_eval(TensorDict({"actor": o}, batch_size=[o.shape[0]])))
            curve.append({
                "iter": it_k,
                "env_steps": it_k * 24 * N,
                "train_wall_s": wall_k,
                "weighted_return": ev["weighted_return"],
                "weighted_survival_pct": ev["weighted_survival_pct"],
                "cart_goal_success_pct": ev["cart"]["cart_goal_success_pct"],
                "cart_disp_m": ev["cart"]["cart_disp_m"],
                "clutter_traversal_success_pct": ev["clutter"]["clutter_traversal_success_pct"],
                "flat_vel_rmse": ev["flat"]["vel_rmse"],
                "rough_vel_rmse": ev["rough"]["vel_rmse"],
                "flat_net_dx_m": ev["flat"]["net_dx_m"],
                "rough_net_dx_m": ev["rough"]["net_dx_m"],
            })
        del evaluator
        gc.collect()
        torch.cuda.empty_cache()

        # Independent fixed CPU MuJoCo 4.1.0 referee on final snapshot (and iter=200 if present)
        cpu_ref_by_iter: Dict[str, Any] = {}
        for it_k, _, sd_cpu in snapshots:
            if it_k in (200, total_iters):
                actor_eval.load_state_dict({k: v.to("cuda:0") for k, v in sd_cpu.items()})
                cpu_ref_by_iter[f"it{it_k}"] = eval_g1_4topo_cpu_referee_fixed(actor_eval, xml_path=xml_path, cmd_vx=0.65, horizon=250, n_envs=8)

        tot_env_steps = total_iters * 24 * N
        e2e_fps = round(tot_env_steps / max(1e-6, train_wall_s), 1)
        write_result(out_path, {
            "ok": True,
            "arm": arm,
            "seed": seed,
            "N": N,
            "K": k_buckets,
            "iters": total_iters,
            "c_total": c_tot,
            "build_s": build_s,
            "train_wall_s": round(train_wall_s, 2),
            "e2e_fps": e2e_fps,
            "kfps_drift_pct": kfps_drift_pct,
            "rss_growth_mb": round(rss_final - rss_early, 1),
            "overflow_steps": int(ovf_steps),
            "fault_rate_pct": round(100.0 * masked_env_steps / max(1, tot_env_steps), 4),
            "guard_audit": guard_audit,
            "saved_ckpts": saved_ckpts,
            "gpu_final_eval": ev,
            "cpu_mujoco_referee_final": cpu_ref_by_iter[f"it{total_iters}"],
            "cpu_mujoco_referee_by_iter": cpu_ref_by_iter,
            "curve": curve,
            "endurance_log": endurance_log,
            **vram,
        })
    except Exception as exc:
        import traceback

        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "arm": arm, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--result-json", type=str, default="./outputs/runs/b2_ppo_locomotion_long_rtx5880.json")
    ap.add_argument("--ckpt-dir", type=str, default="./outputs/runs/checkpoints_b2_ppo")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--arms", type=str, default="lagrange,unified")
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--snap-iters", type=str, default="200,500,1000,1500,2000")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "calibrate":
            from bench_common import write_result
            from run_a2_g1_4topo_credible import _resolve_g1_xml, run_stage1_calibration

            write_result(args.out, run_stage1_calibration(_resolve_g1_xml(), probe_n=256))
        else:
            run_worker(cfg, args.out)
        return

    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.parent / "_tmp_b2_ppo_worker.json"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    snap_iters = [int(x) for x in args.snap_iters.split(",") if x.strip()]

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={
            "benchmark": "b2_ppo_locomotion_long",
            "seeds": seeds,
            "arms": arms,
            "N": args.num_envs,
            "iters": args.iters,
            "snap_iters": snap_iters,
        },
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    db: Dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {"runs": {}}
    db["provenance"] = prov

    if "stage1_calibration" not in db:
        if tmp_json.exists():
            tmp_json.unlink()
        subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "calibrate"}), "--out", str(tmp_json)], check=True)
        db["stage1_calibration"] = json.loads(tmp_json.read_text())
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"[STAGE 1 CAL] wall={db['stage1_calibration']['calibration_wall_s']}s", flush=True)
    cal_budgets = db["stage1_calibration"]["buckets"]

    runs = db.setdefault("runs", {})
    for s in seeds:
        for arm in arms:
            key = f"{arm}_N{args.num_envs}_it{args.iters}_s{s}"
            if key in runs and runs[key].get("ok"):
                r = runs[key]
                cr = r["cpu_mujoco_referee_final"]
                print(
                    f"[SKIP] {key:28s} | FPS={r['e2e_fps']:8.0f} | drift={r['kfps_drift_pct']:+.1f}% | "
                    f"VRAM={r['effective_peak_mb']/1024:.2f}G | CPU Flat={cr['flat']['cmd_achievement_ratio']*100:.1f}% Rough={cr['rough']['cmd_achievement_ratio']*100:.1f}%",
                    flush=True,
                )
                continue
            if tmp_json.exists():
                tmp_json.unlink()
            print(f"\n>>> B2 PPO LONG-HORIZON [{key}] ...", flush=True)
            subprocess.run(
                [
                    sys.executable, __file__, "--worker",
                    json.dumps({
                        "kind": "train", "arm": arm, "seed": s, "num_envs": args.num_envs,
                        "iters": args.iters, "snap_iters": snap_iters,
                        "cal_budgets": cal_budgets, "ckpt_dir": args.ckpt_dir,
                    }),
                    "--out", str(tmp_json),
                ],
                text=True,
                timeout=14400,
            )
            r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
            runs[key] = r
            out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
            if r.get("ok"):
                cr = r["cpu_mujoco_referee_final"]
                print(
                    f"<<< DONE [{key:28s}] | FPS={r['e2e_fps']:8.0f} ({r['train_wall_s']:.0f}s, drift={r['kfps_drift_pct']:+.1f}%) | "
                    f"VRAM={r['effective_peak_mb']/1024:.2f}G | Fault={r['fault_rate_pct']:.4f}% | "
                    f"CPU Flat={cr['flat']['cmd_achievement_ratio']*100:.1f}% Rough={cr['rough']['cmd_achievement_ratio']*100:.1f}% (alive {cr['rough']['alive_pct']:.0f}%) "
                    f"Cart={cr['cart']['cart_disp_m']:.2f}m Clut={cr['clutter']['clutter_traversal_success_pct']:.0f}%",
                    flush=True,
                )
            else:
                print(f"<<< FAIL [{key:28s}]: {r.get('error')}", flush=True)

    summary: Dict[str, Any] = {}
    for arm in arms:
        recs = [runs[f"{arm}_N{args.num_envs}_it{args.iters}_s{s}"] for s in seeds if f"{arm}_N{args.num_envs}_it{args.iters}_s{s}" in runs and runs[f"{arm}_N{args.num_envs}_it{args.iters}_s{s}"].get("ok")]
        if recs:
            summary[arm] = {
                "n_seeds": len(recs),
                "e2e_fps": iqm_bootstrap_ci([r["e2e_fps"] for r in recs]),
                "train_wall_s": iqm_bootstrap_ci([r["train_wall_s"] for r in recs]),
                "kfps_drift_pct": iqm_bootstrap_ci([r["kfps_drift_pct"] for r in recs]),
                "vram_gb": iqm_bootstrap_ci([r["effective_peak_mb"] / 1024.0 for r in recs]),
                "fault_rate_pct": iqm_bootstrap_ci([r["fault_rate_pct"] for r in recs]),
                "gpu_weighted_return": iqm_bootstrap_ci([r["gpu_final_eval"]["weighted_return"] for r in recs]),
                "gpu_cart_success_pct": iqm_bootstrap_ci([r["gpu_final_eval"]["cart"]["cart_goal_success_pct"] for r in recs]),
                "gpu_clutter_success_pct": iqm_bootstrap_ci([r["gpu_final_eval"]["clutter"]["clutter_traversal_success_pct"] for r in recs]),
                "cpu_flat_cmd_ratio": iqm_bootstrap_ci([r["cpu_mujoco_referee_final"]["flat"]["cmd_achievement_ratio"] for r in recs]),
                "cpu_rough_cmd_ratio": iqm_bootstrap_ci([r["cpu_mujoco_referee_final"]["rough"]["cmd_achievement_ratio"] for r in recs]),
                "cpu_rough_alive_pct": iqm_bootstrap_ci([r["cpu_mujoco_referee_final"]["rough"]["alive_pct"] for r in recs]),
                "cpu_cart_disp_m": iqm_bootstrap_ci([r["cpu_mujoco_referee_final"]["cart"]["cart_disp_m"] for r in recs]),
                "cpu_clutter_success_pct": iqm_bootstrap_ci([r["cpu_mujoco_referee_final"]["clutter"]["clutter_traversal_success_pct"] for r in recs]),
            }
    if "lagrange" in summary and "unified" in summary:
        summary["comparison"] = {
            "e2e_speedup_iqm": round(summary["lagrange"]["e2e_fps"]["iqm"] / max(1e-6, summary["unified"]["e2e_fps"]["iqm"]), 3),
            "vram_reduction_pct": round(100.0 * (1.0 - summary["lagrange"]["vram_gb"]["iqm"] / max(1e-6, summary["unified"]["vram_gb"]["iqm"])), 2),
        }
    db["summary"] = summary
    out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== B2 LONG-HORIZON PPO SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
