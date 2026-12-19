#!/usr/bin/env python3
"""Route A2 (Lagrange v1.5): Credible G1 4-Topology Interactive Heterogeneous Main Table.

5 Paired Seeds (42..46) of `lagrange` (K*=3, Stage-1 Auto-Calibrated + MonotonicHighWaterGuard) vs
`unified` (K=1, matched C_total) + 3 Seeds of `flat_only` (42..44) at N=16,384 (200 iters = 78.64M steps/seed):
  - Enforces clean Git worktree + humalab.__file__ isolation + full provenance stamping.
  - 100% unmodified rsl-rl-lib 6.1.0 PPO, identical 115-D actor / 118-D critic obs & rewards.
  - Evaluates checkpoints [40, 80, 120, 160, 200] on high-capacity GPU 4-Topo evaluator (Time-to-Target curves)
    AND evaluates every final policy on an independent 4-Topology CPU MuJoCo 4.1.0 Referee with
    anti-reward-hacking locomotion gate metrics (`forward_m`, `cmd_achievement_ratio`, `normalized_tracking_gain`),
    `cart_disp_m`, `cart_goal_success_pct`, and `clutter_traversal_success_pct`.
  - Saves the best Lagrange 4-Topo actor checkpoint + provenance manifest for Route C sim2sim/sim2real verification.
  - Aggregates all metrics with ddof=1 sample std + rliable IQM + 95% bootstrap CI.
"""

from __future__ import annotations


import os
import argparse
import gc
import json
import math
import subprocess
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _resolve_g1_xml() -> str:
    for p in (
        REPO_ROOT / "assets/unitree_g1/g1_mocap_29dof.xml",
        Path(os.environ.get("LAGRANGE_ASSET_ROOT", "./assets") + "/unitree_g1/g1_mocap_29dof.xml"),
    ):
        if p.exists():
            return str(p)
    raise FileNotFoundError("Could not find Unitree G1 29-DoF XML (g1_mocap_29dof.xml).")


def make_rsl_cfg(seed: int, iters: int) -> Dict[str, Any]:
    return {
        "seed": seed,
        "num_steps_per_env": 24,
        "max_iterations": iters,
        "save_interval": 999999,
        "experiment_name": "a2_g1_4topo_credible",
        "run_name": f"s{seed}",
        "logger": "tensorboard",
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "max_grad_norm": 1.0,
        },
    }


def eval_g1_4topo_cpu_referee(policy_fn, xml_path: str, cmd_vx: float = 0.65, horizon: int = 250) -> Dict[str, Any]:
    """Independent pure-CPU MuJoCo 4.1.0 referee across all 4 G1 topologies with anti-standing locomotion gates."""
    import numpy as np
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
        e = make_g1_interactive_bucket_env(num_envs=4, xml_path=xml_path, device="cpu", seed=999, **kw)
        obs, _ = e.reset(seed=999)
        # Fixed deterministic forward command vx=cmd_vx (0.65 m/s) for anti-standing locomotion gate
        e.command_manager.commands[:, 0] = cmd_vx
        e.command_manager.commands[:, 1] = 0.0
        e.command_manager.commands[:, 2] = 0.0
        if name == "cart":
            e._cart_goal_x.fill_(1.25)
        e._cur_add_noise = False
        obs = e.obs_manager.compute_all(e, add_noise=False)["policy"]

        n = 4
        alive = torch.ones(n, dtype=torch.bool)
        ep_ret = torch.zeros(n, dtype=torch.float32)
        vel_sq = torch.zeros(n, dtype=torch.float32)
        steps_alive = torch.zeros(n, dtype=torch.float32)
        start_x = e.root_pos[:, 0].clone()
        end_x = start_x.clone()
        max_x = start_x.clone()
        start_cart = e.cart_pos_x.clone()
        max_cart = start_cart.clone()

        with torch.no_grad():
            for _ in range(horizon):
                td = TensorDict({"actor": obs.to("cuda:0")}, batch_size=[n], device="cuda:0")
                act = policy_fn(td).to("cpu")
                obs, rew, term, trunc, _ = e.step(act)
                # Keep command pinned during evaluation (prevents random command resample)
                e.command_manager.commands[:, 0] = cmd_vx
                e.command_manager.commands[:, 1] = 0.0
                e.command_manager.commands[:, 2] = 0.0
                e._cur_add_noise = False
                obs = e.obs_manager.compute_all(e, add_noise=False)["policy"]

                ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
                v_err = torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1)
                vel_sq += torch.where(alive, v_err, torch.zeros_like(v_err))
                steps_alive += alive.float()
                end_x = torch.where(alive, e.root_pos[:, 0], end_x)
                max_x = torch.where(alive, torch.maximum(max_x, e.root_pos[:, 0]), max_x)
                max_cart = torch.where(alive, torch.maximum(max_cart, e.cart_pos_x), max_cart)
                alive = alive & (~term) & (~trunc)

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


def run_stage1_calibration(xml_path: str, probe_n: int = 256) -> Dict[str, Any]:
    import torch
    from hetero_interactive_env import aligned64, make_g1_interactive_bucket_env
    from humalab.contact.adaptive_budget import calibrate_bucket_contact_budget

    t0 = time.perf_counter()
    probes = [
        ("b0_flat_cart", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True, tier2_cart_active_mask=[False] * (probe_n * 5 // 7) + [True] * (probe_n - probe_n * 5 // 7))),
        ("b1_rough", dict(terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False)),
        ("b2_clutter", dict(terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False)),
    ]
    budgets: Dict[str, Any] = {}
    for bname, kw in probes:
        env = make_g1_interactive_bucket_env(
            num_envs=probe_n,
            nacon_per_world=192,
            njmax_per_world=512,
            naconmax_override=aligned64(probe_n * 192),
            xml_path=xml_path,
            seed=42,
            **kw,
        )
        cal = calibrate_bucket_contact_budget(
            env,
            bucket_name=bname,
            probe_steps=40,
            random_action_std=0.85,
            safety_factor=1.35,
            min_nacon_per_world=24,
            min_njmax=160,
            max_nacon_per_world=224,
            max_njmax=512,
            seed=42,
        )
        budgets[bname] = asdict(cal)
        del env
        gc.collect()
        torch.cuda.empty_cache()
    return {"calibration_wall_s": round(time.perf_counter() - t0, 2), "probe_n": probe_n, "buckets": budgets}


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
    from tensordict import TensorDict

    xml_path = _resolve_g1_xml()
    arm = str(cfg["arm"])
    seed = int(cfg["seed"])
    N = int(cfg["num_envs"])
    total_iters = int(cfg["iters"])
    eval_every = int(cfg.get("eval_every", 40))
    cal_budgets = cfg.get("cal_budgets")
    ckpt_dir = Path(cfg["ckpt_dir"]) if cfg.get("ckpt_dir") else None

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_f, n_r, n_c = int(round(N * 0.50)), int(round(N * 0.20)), int(round(N * 0.20))
    n_b = N - n_f - n_r - n_c
    n_b0 = n_f + n_c

    if cal_budgets:
        pw0 = int(cal_budgets["b0_flat_cart"]["nacon_per_world"])
        pw1 = int(cal_budgets["b1_rough"]["nacon_per_world"])
        pw2 = int(cal_budgets["b2_clutter"]["nacon_per_world"])
        nj0 = int(cal_budgets["b0_flat_cart"]["njmax"])
        nj1 = int(cal_budgets["b1_rough"]["njmax"])
        nj2 = int(cal_budgets["b2_clutter"]["njmax"])
    else:
        pw0, pw1, pw2 = 24, 24, 120
        nj0, nj1, nj2 = 160, 160, 384

    c0, c1, c2 = aligned64(n_b0 * pw0), aligned64(n_r * pw1), aligned64(n_b * pw2)
    c_tot = c0 + c1 + c2

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        t_build0 = time.perf_counter()
        guard = None
        if arm == "flat_only":
            raw = make_g1_interactive_bucket_env(
                num_envs=N, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
                nacon_per_world=pw0, njmax_per_world=nj0, naconmax_override=aligned64(N * pw0),
                xml_path=xml_path, seed=seed,
            )
            k_buckets = 1
        elif arm == "unified":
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
        runner = OnPolicyRunner(vec, make_rsl_cfg(seed, total_iters), log_dir=None, device="cuda:0")
        build_s = round(time.perf_counter() - t_build0, 2)

        snapshots = []
        train_wall_s = 0.0
        done_iters = 0
        next_snap = eval_every
        while done_iters < total_iters:
            if done_iters < 5:
                chunk = 1
            else:
                chunk = min(next_snap - done_iters, total_iters - done_iters)
                if chunk <= 0:
                    chunk = min(eval_every, total_iters - done_iters)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=(done_iters == 0))
            torch.cuda.synchronize()
            train_wall_s += time.perf_counter() - ts
            done_iters += chunk
            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(iteration=done_iters)
            if done_iters >= next_snap or done_iters == total_iters:
                sd_cpu = {k: v.detach().cpu().clone() for k, v in runner.alg.actor.state_dict().items()}
                snapshots.append((done_iters, round(train_wall_s, 2), sd_cpu))
                while next_snap <= done_iters:
                    next_snap += eval_every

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

        # Save final actor checkpoint for Lagrange arms so Route C can export & verify directly
        saved_ckpt = None
        if ckpt_dir is not None and arm == "lagrange":
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"a2_lagrange_g1_4topo_s{seed}.pt"
            torch.save(
                {
                    "arm": arm,
                    "seed": seed,
                    "N": N,
                    "iters": total_iters,
                    "obs_dim": 115,
                    "act_dim": 29,
                    "actor_state_dict": snapshots[-1][2],
                    "rsl_cfg": make_rsl_cfg(seed, total_iters),
                },
                ckpt_path,
            )
            saved_ckpt = str(ckpt_path)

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

        # Final policy independent pure-CPU MuJoCo 4.1.0 4-Topo referee (anti-standing gate!)
        actor_eval.load_state_dict({k: v.to("cuda:0") for k, v in snapshots[-1][2].items()})
        cpu_ref = eval_g1_4topo_cpu_referee(actor_eval, xml_path=xml_path, cmd_vx=0.65, horizon=250)

        tot_env_steps = total_iters * 24 * N
        e2e_fps = round(tot_env_steps / train_wall_s, 1)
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
            "overflow_steps": int(ovf_steps),
            "fault_rate_pct": round(100.0 * masked_env_steps / max(1, tot_env_steps), 4),
            "guard_audit": guard_audit,
            "saved_ckpt": saved_ckpt,
            "gpu_final_eval": ev,
            "cpu_mujoco_referee": cpu_ref,
            "curve": curve,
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
    ap.add_argument("--result-json", type=str, default="./outputs/runs/a2_g1_4topo_credible_rtx5880.json")
    ap.add_argument("--ckpt-dir", type=str, default="./outputs/runs/checkpoints_a2")
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--flat-seeds", type=str, default="42,43,44")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--num-envs", type=int, default=16384)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "calibrate":
            from bench_common import write_result
            write_result(args.out, run_stage1_calibration(_resolve_g1_xml(), probe_n=256))
        else:
            run_worker(cfg, args.out)
        return

    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.parent / "_tmp_a2_g1_worker.json"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    flat_seeds = [int(s) for s in args.flat_seeds.split(",") if s.strip()]
    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={"benchmark": "a2_g1_4topo_credible", "seeds": seeds, "flat_seeds": flat_seeds, "N": args.num_envs, "iters": args.iters},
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
    jobs = [("flat_only", s) for s in flat_seeds]
    for s in seeds:
        jobs.append(("unified", s))
        jobs.append(("lagrange", s))

    for arm, seed in jobs:
        key = f"{arm}_s{seed}"
        if key in runs and runs[key].get("ok"):
            r = runs[key]
            print(f"[SKIP] {key:14s} | FPS={r['e2e_fps']:8.0f} | VRAM={r['effective_peak_mb']/1024:5.2f}G | CPU_Flat={r['cpu_mujoco_referee']['flat']['cmd_achievement_ratio']*100:.1f}%", flush=True)
            continue
        if tmp_json.exists():
            tmp_json.unlink()
        print(f"\n>>> A2 G1-4TOPO [{key}] (N={args.num_envs}, iters={args.iters}) ...", flush=True)
        subprocess.run(
            [
                sys.executable, __file__, "--worker",
                json.dumps({
                    "kind": "train", "arm": arm, "seed": seed, "num_envs": args.num_envs,
                    "iters": args.iters, "eval_every": args.eval_every,
                    "cal_budgets": cal_budgets, "ckpt_dir": args.ckpt_dir,
                }),
                "--out", str(tmp_json),
            ],
            text=True,
            timeout=2400,
        )
        r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
        runs[key] = r
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        if r.get("ok"):
            cr = r["cpu_mujoco_referee"]
            print(
                f"<<< DONE [{key:14s}] | FPS={r['e2e_fps']:8.0f} ({r['train_wall_s']:.0f}s) | VRAM={r['effective_peak_mb']/1024:5.2f}G | "
                f"Fault={r['fault_rate_pct']:.4f}% | CPU Flat={cr['flat']['cmd_achievement_ratio']*100:.1f}% Rough={cr['rough']['cmd_achievement_ratio']*100:.1f}% "
                f"Cart={cr['cart']['cart_disp_m']:.2f}m ({cr['cart']['cart_goal_success_pct']:.0f}%) Clut={cr['clutter']['clutter_traversal_success_pct']:.0f}%",
                flush=True,
            )
        else:
            print(f"<<< FAIL [{key:14s}]: {r.get('error')}", flush=True)

    # Aggregate ddof=1 + IQM + 95% CI
    summary: Dict[str, Any] = {}
    for arm, slist in (("lagrange", seeds), ("unified", seeds), ("flat_only", flat_seeds)):
        recs = [runs[f"{arm}_s{s}"] for s in slist if f"{arm}_s{s}" in runs and runs[f"{arm}_s{s}"].get("ok")]
        if recs:
            summary[arm] = {
                "n_seeds": len(recs),
                "e2e_fps": iqm_bootstrap_ci([r["e2e_fps"] for r in recs]),
                "train_wall_s": iqm_bootstrap_ci([r["train_wall_s"] for r in recs]),
                "vram_gb": iqm_bootstrap_ci([r["effective_peak_mb"] / 1024.0 for r in recs]),
                "fault_rate_pct": iqm_bootstrap_ci([r["fault_rate_pct"] for r in recs]),
                "gpu_weighted_return": iqm_bootstrap_ci([r["gpu_final_eval"]["weighted_return"] for r in recs]),
                "gpu_cart_success_pct": iqm_bootstrap_ci([r["gpu_final_eval"]["cart"]["cart_goal_success_pct"] for r in recs]),
                "gpu_clutter_success_pct": iqm_bootstrap_ci([r["gpu_final_eval"]["clutter"]["clutter_traversal_success_pct"] for r in recs]),
                "cpu_flat_cmd_ratio": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["flat"]["cmd_achievement_ratio"] for r in recs]),
                "cpu_rough_cmd_ratio": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["rough"]["cmd_achievement_ratio"] for r in recs]),
                "cpu_flat_alive_pct": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["flat"]["alive_pct"] for r in recs]),
                "cpu_rough_alive_pct": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["rough"]["alive_pct"] for r in recs]),
                "cpu_cart_disp_m": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["cart"]["cart_disp_m"] for r in recs]),
                "cpu_clutter_success_pct": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["clutter"]["clutter_traversal_success_pct"] for r in recs]),
            }
    if "lagrange" in summary and "unified" in summary:
        summary["comparison"] = {
            "e2e_speedup_iqm": round(summary["lagrange"]["e2e_fps"]["iqm"] / max(1e-6, summary["unified"]["e2e_fps"]["iqm"]), 3),
            "vram_reduction_pct": round(100.0 * (1.0 - summary["lagrange"]["vram_gb"]["iqm"] / max(1e-6, summary["unified"]["vram_gb"]["iqm"])), 2),
        }
    db["summary_5seed"] = summary
    out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== A2 G1 4-TOPO 5-SEED SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
