#!/usr/bin/env python3
"""Phase-2 P0-2: Online 4-State GAE (`validity_aware`) + Clean Oracle + Stage-2 Guard
5-Arm Closed-Loop Fault Audit on Unitree G1-29DoF (Real Failure Terminations, RTX 5880 Ada).

Fixes the two weaknesses of E2 Part B (Franka `term=never` using rsl_rl `compat_timeout`):
  1. Task with genuine failure terminations (`fallen_orient`, `fallen_height`) and un-hackable
     independent pure-CPU MuJoCo 4.1.0 Referee displacement/traversal metrics:
       Unitree G1-29DoF 2-Bucket (`50% Flat + 50% Dense 12-Box Rubble`), N=4,096.
  2. 100% bit-identical shared PPO engine (`humalab.train.hetero_ppo.PPOTrainer`,
     [256, 256, 128] ELU, Welford `RunningObsNorm`, adaptive KL, pre-reset `V(final_critic_obs)`)
     across ALL 5 arms x 3 paired seeds [42, 43, 44]:
       (1) clean_oracle          : generous b1_clutter njmax=512 (0% overflow), four_state_mask
       (2) stress_naive_term     : starved b1_clutter njmax=S, zero_rew_term (standard naive RL)
       (3) stress_compat_timeout : starved b1_clutter njmax=S, compat_timeout (rsl_rl adapter)
       (4) stress_4state_gae     : starved b1_clutter njmax=S, four_state_mask (true 4-state GAE)
       (5) lagrange_guard        : starved b1_clutter njmax=S, four_state_mask + MonotonicHighWaterGuard
"""

from __future__ import annotations


import os
import argparse
import gc
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    raise FileNotFoundError("Could not find g1_mocap_29dof.xml")


def build_g1_2bucket_env(
    num_envs: int,
    b1_njmax: int,
    b1_nacon_pw: int,
    xml_path: str,
    seed: int,
    clutter_frac: float = 0.25,
    compute_pre_reset_obs: bool = True,
):
    """Build (1-f) Flat + f Dense 12-Box Rubble G1-29DoF 2-bucket env (real failure terminations)."""
    import numpy as np
    from humalab.core.bucketed_env import BucketSpec
    from lagrange.tasks.g1_interactive import InteractiveBucketedEnv, aligned64

    n_b1 = max(64, int(round(num_envs * float(clutter_frac))))
    n_b0 = num_envs - n_b1
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_envs).tolist()
    specs = [
        BucketSpec(
            "b0_flat", n_b0, "flat", 0, False, False,
            nacon_per_world=32, njmax_per_world=192, naconmax_override=aligned64(n_b0 * 32),
            shared_pool_drop_policy="bucket", seed=seed, global_env_ids=perm[:n_b0],
            inactive_asset_policy="midair",
        ),
        BucketSpec(
            "b1_clutter", n_b1, "flat", 12, False, False,
            nacon_per_world=b1_nacon_pw, njmax_per_world=b1_njmax,
            naconmax_override=aligned64(n_b1 * b1_nacon_pw),
            shared_pool_drop_policy="per_world", seed=seed + 100, global_env_ids=perm[n_b0:],
            inactive_asset_policy="midair",
        ),
    ]
    env = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=xml_path, shared_stream=True, clutter_mode="natural_rubble")
    for e in env.envs:
        e.cfg.compute_pre_reset_obs = bool(compute_pre_reset_obs)
        e._can_masked_reset = False
    return env


def eval_g1_2topo_gpu(policy_fn, xml_path: str, n_per_topo: int = 64, horizon: int = 250, seed: int = 777) -> Dict[str, Any]:
    """High-capacity GPU evaluator on Flat & Dense 12-Box Rubble with fixed still_alive tracking."""
    import torch
    from lagrange.tasks.g1_interactive import make_g1_interactive_bucket_env

    specs = [
        ("flat", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False, nacon_per_world=64, njmax_per_world=256)),
        ("clutter", dict(terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False, nacon_per_world=160, njmax_per_world=512)),
    ]
    out: Dict[str, Any] = {}
    for name, kw in specs:
        e = make_g1_interactive_bucket_env(num_envs=n_per_topo, xml_path=xml_path, device="cuda:0", seed=seed, **kw)
        obs, _ = e.reset(seed=seed)
        e.command_manager.commands[:, 0] = 0.65
        e.command_manager.commands[:, 1] = 0.0
        e.command_manager.commands[:, 2] = 0.0
        e._cur_add_noise = False
        obs = e.obs_manager.compute_all(e, add_noise=False)["policy"]

        alive = torch.ones(n_per_topo, dtype=torch.bool, device=e.device)
        ep_ret = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
        vel_sq = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
        steps_alive = torch.zeros(n_per_topo, dtype=torch.float32, device=e.device)
        start_x = e.root_pos[:, 0].clone()
        end_x = start_x.clone()
        max_x = start_x.clone()

        with torch.no_grad():
            for _ in range(horizon):
                act = policy_fn(obs)
                obs, rew, term, trunc, _ = e.step(act)
                e.command_manager.commands[:, 0] = 0.65
                e.command_manager.commands[:, 1] = 0.0
                e.command_manager.commands[:, 2] = 0.0
                e._cur_add_noise = False
                obs = e.obs_manager.compute_all(e, add_noise=False)["policy"]

                still_alive = alive & (~term) & (~trunc)
                ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
                v_err = torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1)
                vel_sq += torch.where(still_alive, v_err, torch.zeros_like(v_err))
                steps_alive += still_alive.float()
                end_x = torch.where(still_alive, e.root_pos[:, 0], end_x)
                max_x = torch.where(still_alive, torch.maximum(max_x, e.root_pos[:, 0]), max_x)
                alive = still_alive

        rmse = float(torch.sqrt(vel_sq.sum() / torch.clamp(steps_alive.sum(), min=1.0)).item())
        fwd_m = float((end_x - start_x).mean().item())
        ep_s = float(steps_alive.mean().item()) * float(e.dt)
        cmd_ratio = (fwd_m / max(1e-6, ep_s)) / 0.65
        rec = {
            "return": round(float(ep_ret.mean().item()), 3),
            "alive_pct": round(100.0 * float(steps_alive.mean().item()) / float(horizon), 2),
            "full_horizon_survival_pct": round(100.0 * float(alive.float().mean().item()), 2),
            "vel_rmse": round(rmse, 4),
            "forward_m": round(fwd_m, 3),
            "max_dx_m": round(float((max_x - start_x).mean().item()), 3),
            "cmd_achievement_ratio": round(cmd_ratio, 4),
        }
        if name == "clutter":
            rec["clutter_traversal_success_pct"] = round(100.0 * float(((max_x - start_x) >= 1.5).float().mean().item()), 2)
        out[name] = rec
        torch.cuda.synchronize()
        del e
        torch.cuda.empty_cache()
    out["mean_return"] = round(0.5 * (out["flat"]["return"] + out["clutter"]["return"]), 3)
    return out


def eval_g1_2topo_cpu_referee(policy_fn, xml_path: str, cmd_vx: float = 0.65, horizon: int = 250, n_envs: int = 8) -> Dict[str, Any]:
    """Independent pure-CPU MuJoCo 4.1.0 Referee (fixed still_alive tracking, n_envs=8)."""
    import torch
    from humalab.eval.metrics import locomotion_gate_metrics
    from lagrange.tasks.g1_interactive import make_g1_interactive_bucket_env

    specs = [
        ("flat", dict(terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False, nacon_per_world=64, njmax_per_world=256)),
        ("clutter", dict(terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False, nacon_per_world=160, njmax_per_world=512)),
    ]
    out: Dict[str, Any] = {}
    for name, kw in specs:
        e = make_g1_interactive_bucket_env(num_envs=n_envs, xml_path=xml_path, device="cpu", seed=999, **kw)
        e.reset(seed=999)
        e.command_manager.commands[:, 0] = cmd_vx
        e.command_manager.commands[:, 1] = 0.0
        e.command_manager.commands[:, 2] = 0.0
        e._cur_add_noise = False
        obs = e.obs_manager.compute_all(e, add_noise=False)["policy"]

        alive = torch.ones(n_envs, dtype=torch.bool)
        ep_ret = torch.zeros(n_envs, dtype=torch.float32)
        vel_sq = torch.zeros(n_envs, dtype=torch.float32)
        steps_alive = torch.zeros(n_envs, dtype=torch.float32)
        start_x = e.root_pos[:, 0].clone()
        end_x = start_x.clone()
        max_x = start_x.clone()

        with torch.no_grad():
            for _ in range(horizon):
                act = policy_fn(obs.to("cuda:0")).to("cpu")
                obs, rew, term, trunc, _ = e.step(act)
                e.command_manager.commands[:, 0] = cmd_vx
                e.command_manager.commands[:, 1] = 0.0
                e.command_manager.commands[:, 2] = 0.0
                e._cur_add_noise = False
                obs = e.obs_manager.compute_all(e, add_noise=False)["policy"]

                still_alive = alive & (~term) & (~trunc)
                ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
                v_err = torch.sum((e.root_lin_vel_b[:, :2] - e.commands[:, :2]) ** 2, dim=-1)
                vel_sq += torch.where(still_alive, v_err, torch.zeros_like(v_err))
                steps_alive += still_alive.float()
                end_x = torch.where(still_alive, e.root_pos[:, 0], end_x)
                max_x = torch.where(still_alive, torch.maximum(max_x, e.root_pos[:, 0]), max_x)
                alive = still_alive

        rmse = float(torch.sqrt(vel_sq.sum() / torch.clamp(steps_alive.sum(), min=1.0)).item())
        fwd_m = float((end_x - start_x).mean().item())
        ep_s = float(steps_alive.mean().item()) * float(e.dt)
        alive_pct = 100.0 * float(steps_alive.mean().item()) / float(horizon)
        gate = locomotion_gate_metrics(forward_m=fwd_m, episode_s=ep_s, cmd_vx=cmd_vx, vel_rmse=rmse, alive_pct=alive_pct)
        gate["full_horizon_survival_pct"] = round(100.0 * float(alive.float().mean().item()), 2)
        gate["return"] = round(float(ep_ret.mean().item()), 3)
        gate["max_dx_m"] = round(float((max_x - start_x).mean().item()), 3)
        if name == "clutter":
            gate["clutter_traversal_success_pct"] = round(100.0 * float(((max_x - start_x) >= 1.5).float().mean().item()), 2)
        out[name] = gate
    out["mean_return"] = round(0.5 * (out["flat"]["return"] + out["clutter"]["return"]), 3)
    return out


def run_probe_starve(num_envs: int, xml_path: str) -> None:
    """Quick 30s probe to measure organic per-world NEFC distribution & drop rate across njmax candidates."""
    import torch
    from humalab.train.hetero_ppo import PPOConfig, PPOTrainer

    for nj in (160, 192, 224, 256, 512):
        env = build_g1_2bucket_env(num_envs=num_envs, b1_njmax=nj, b1_nacon_pw=140, xml_path=xml_path, seed=42)
        obs, ex = env.reset(seed=42)
        cobs = ex["observations"].get("critic", obs)
        cfg = PPOConfig(
            obs_dim=obs.shape[-1], critic_obs_dim=cobs.shape[-1], action_dim=env.num_actions,
            hidden_dims=(256, 256, 128), lr=1e-3, desired_kl=0.01, num_epochs=5, num_minibatches=4,
            value_coef=1.0, entropy_coef=0.005, use_obs_norm=True, invalid_handling="four_state_mask",
        )
        trainer = PPOTrainer(cfg, device="cuda:0")
        t0 = time.perf_counter()
        b1_drops = []
        for _ in range(8):
            batch, obs, cobs = trainer.collect_rollout(env, obs, cobs, horizon=24)
            trainer.update(**batch)
            b1 = env.envs[1]
            b1._flush_gpu_counters()
            pk_na, pk_nj, ovf = b1.get_contact_peaks_and_overflow()
            b1_drops.append((pk_na, pk_nj, ovf, b1.total_masked_env_steps))
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        b1 = env.envs[1]
        tot_b1_steps = 8 * 24 * b1.num_envs
        drop_pct = 100.0 * b1.total_masked_env_steps / max(1, tot_b1_steps)
        fps = (8 * 24 * num_envs) / max(1e-6, wall)
        print(
            f"[PROBE njmax={nj:3d}] FPS={fps:8.0f} | b1_drop={drop_pct:6.3f}% | "
            f"b1_peak_nefc={b1_drops[-1][1]} b1_peak_nacon={b1_drops[-1][0]}/{b1.naconmax}",
            flush=True,
        )
        del trainer, env
        gc.collect()
        torch.cuda.empty_cache()


def run_worker(cfg: Dict[str, Any], out_path: str) -> None:
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.train.hetero_ppo import PPOConfig, PPOTrainer

    xml_path = _resolve_g1_xml()
    arm = str(cfg["arm"])
    seed = int(cfg["seed"])
    N = int(cfg["num_envs"])
    total_iters = int(cfg["iters"])
    starved_njmax = int(cfg["starved_njmax"])
    b1_nacon_pw = int(cfg.get("b1_nacon_pw", 140))
    clutter_frac = float(cfg.get("clutter_frac", 0.25))
    lr = float(cfg.get("lr", 5e-4))
    dkl_raw = float(cfg.get("desired_kl", 0.0))
    desired_kl = dkl_raw if dkl_raw > 0.0 else None

    torch.manual_seed(seed)
    np.random.seed(seed)

    arm_spec = {
        "clean_oracle":          (512,           "four_state_mask", False),
        "stress_naive_term":     (starved_njmax, "zero_rew_term",   False),
        "stress_compat_timeout": (starved_njmax, "compat_timeout",  False),
        "stress_4state_gae":     (starved_njmax, "four_state_mask", False),
        "lagrange_guard":        (starved_njmax, "four_state_mask", True),
    }
    init_njmax, inv_mode, use_guard = arm_spec[arm]

    mon = ProcessVRAMMonitor(interval_s=0.05)
    mon.start()
    try:
        raw = build_g1_2bucket_env(
            num_envs=N, b1_njmax=init_njmax, b1_nacon_pw=b1_nacon_pw,
            xml_path=xml_path, seed=seed, clutter_frac=clutter_frac, compute_pre_reset_obs=True,
        )
        guard = (
            MonotonicHighWaterGuard(
                raw, bucket_names=raw.bucket_names, fill_threshold=0.90,
                growth_factor=1.50, max_nacon_per_world=224, max_njmax=512, max_resizes_per_bucket=6,
            )
            if use_guard
            else None
        )

        obs, ex = raw.reset(seed=seed)
        # Stagger initial episode lengths identically across all 5 arms
        g_ep = torch.Generator(device="cuda:0")
        g_ep.manual_seed(seed + 77)
        for e in raw.envs:
            e.episode_length_buf.copy_(torch.randint(0, e.max_episode_steps, (e.num_envs,), generator=g_ep, device="cuda:0"))
        cobs = ex["observations"].get("critic", obs)

        ppo_cfg = PPOConfig(
            obs_dim=obs.shape[-1],
            critic_obs_dim=cobs.shape[-1],
            action_dim=raw.num_actions,
            hidden_dims=(256, 256, 128),
            lr=lr,
            gamma=0.99,
            lam=0.95,
            clip_eps=0.2,
            entropy_coef=0.005,
            value_coef=1.0,
            max_grad_norm=1.0,
            num_epochs=5,
            num_minibatches=4,
            use_obs_norm=True,
            invalid_handling=inv_mode,
            desired_kl=desired_kl,
        )
        trainer = PPOTrainer(ppo_cfg, device="cuda:0")
        # Match rsl_rl init_std=0.8 (log_std = ln(0.8) = -0.2231) for fair G1 exploration
        with torch.no_grad():
            trainer.policy.log_std.fill_(-0.22314355)

        prev_b1_masked = 0
        gae_sign_flips: List[float] = []
        gae_prev_l1: List[float] = []
        iter_log: List[Dict[str, Any]] = []
        train_wall_s = 0.0

        for it in range(1, total_iters + 1):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            batch, obs, cobs = trainer.collect_rollout(raw, obs, cobs, horizon=24)
            stats = trainer.update(**batch)
            torch.cuda.synchronize()
            train_wall_s += time.perf_counter() - ts

            if guard is not None:
                evs = guard.check_and_grow_at_rollout_boundary(iteration=it)
                for ev in evs:
                    print(
                        f"  [GUARD {arm} s{seed}] it={it} {ev.bucket_name} na:{ev.old_naconmax}->{ev.new_naconmax} "
                        f"nj:{ev.old_njmax}->{ev.new_njmax} ({ev.trigger_reason}) ms={ev.resize_ms:.1f}",
                        flush=True,
                    )

            if it % 30 == 0 or it == 1:
                print(
                    f"  [{arm:21s} s{seed}] it={it:3d}/{total_iters} wall={train_wall_s:5.1f}s b1_nj={raw.envs[1].njmax}",
                    flush=True,
                )

            if stats.get("prev_invalid_count", 0.0) > 0:
                gae_sign_flips.append(float(stats["prev_invalid_sign_flip_pct"]))
                gae_prev_l1.append(float(stats["prev_invalid_l1_err"]))

            if it in (1, 5, 10, 25, 50, 100, 150, total_iters):
                raw.envs[1]._flush_gpu_counters()
                b1_m = int(raw.envs[1].total_masked_env_steps)
                iter_log.append({
                    "iter": it,
                    "wall_s": round(train_wall_s, 1),
                    "b1_njmax": int(raw.envs[1].njmax),
                    "b1_cum_drop_pct": round(100.0 * b1_m / max(1, it * 24 * raw.envs[1].num_envs), 4),
                    "valid_frac": round(float(stats["valid_frac"]), 4),
                    "mean_step_rew": round(float(batch["rewards"][batch["step_valid_mask"]].mean().item()) if batch["step_valid_mask"].any() else 0.0, 4),
                    "critic_ev": round(float(stats["critic_ev"]), 4),
                })

        vram = mon.stop()
        for e in raw.envs:
            e._flush_gpu_counters()
        tot_steps = total_iters * 24 * N
        b0_steps = total_iters * 24 * raw.envs[0].num_envs
        b1_steps = total_iters * 24 * raw.envs[1].num_envs
        b0_drop_pct = round(100.0 * raw.envs[0].total_masked_env_steps / max(1, b0_steps), 4)
        b1_drop_pct = round(100.0 * raw.envs[1].total_masked_env_steps / max(1, b1_steps), 4)
        tot_drop_pct = round(100.0 * sum(e.total_masked_env_steps for e in raw.envs) / max(1, tot_steps), 4)
        b1_final_njmax = int(raw.envs[1].njmax)
        guard_audit = guard.audit_summary() if guard is not None else None

        policy = trainer.policy
        policy.eval()
        del raw
        gc.collect()
        torch.cuda.empty_cache()

        gpu_eval = eval_g1_2topo_gpu(policy.act_deterministic, xml_path=xml_path, n_per_topo=64, horizon=250, seed=777)
        cpu_ref = eval_g1_2topo_cpu_referee(policy.act_deterministic, xml_path=xml_path, cmd_vx=0.65, horizon=250, n_envs=8)

        e2e_fps = round(tot_steps / max(1e-6, train_wall_s), 1)
        write_result(out_path, {
            "ok": True,
            "arm": arm,
            "seed": seed,
            "N": N,
            "iters": total_iters,
            "invalid_handling": inv_mode,
            "use_guard": use_guard,
            "b1_init_njmax": init_njmax,
            "b1_final_njmax": b1_final_njmax,
            "train_wall_s": round(train_wall_s, 2),
            "e2e_fps": e2e_fps,
            "b0_drop_pct": b0_drop_pct,
            "b1_drop_pct": b1_drop_pct,
            "total_drop_pct": tot_drop_pct,
            "mean_prev_invalid_sign_flip_pct": round(sum(gae_sign_flips) / len(gae_sign_flips), 2) if gae_sign_flips else 0.0,
            "mean_prev_invalid_l1_err": round(sum(gae_prev_l1) / len(gae_prev_l1), 4) if gae_prev_l1 else 0.0,
            "guard_audit": guard_audit,
            "gpu_eval": gpu_eval,
            "cpu_referee": cpu_ref,
            "iter_log": iter_log,
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "arm": arm, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-starve", action="store_true")
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--out-json", type=str, default="./outputs/runs/phase2_p0/p0_2_online_4state_gae_g1_rtx5880.json")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--arms", type=str, default="clean_oracle,stress_naive_term,stress_compat_timeout,stress_4state_gae,lagrange_guard")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=180)
    ap.add_argument("--clutter-frac", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--desired-kl", type=float, default=0.0)
    ap.add_argument("--starved-njmax", type=int, default=160)
    ap.add_argument("--b1-nacon-pw", type=int, default=140)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.probe_starve:
        run_probe_starve(args.num_envs, _resolve_g1_xml())
        return
    if args.worker:
        run_worker(json.loads(args.worker), args.out)
        return

    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={
            "benchmark": "p0_2_online_4state_gae_g1",
            "seeds": seeds,
            "arms": arms,
            "N": args.num_envs,
            "iters": args.iters,
            "clutter_frac": args.clutter_frac,
            "lr": args.lr,
            "desired_kl": args.desired_kl,
            "starved_njmax": args.starved_njmax,
            "b1_nacon_pw": args.b1_nacon_pw,
        },
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / "_tmp_p0_2_worker.json"

    db: Dict[str, Any] = json.loads(out_p.read_text()) if out_p.exists() else {"runs": {}}
    db["provenance"] = prov
    runs = db.setdefault("runs", {})

    for s in seeds:
        for arm in arms:
            key = f"{arm}_s{s}"
            if key in runs and runs[key].get("ok"):
                r = runs[key]
                cr = r["cpu_referee"]
                print(
                    f"[SKIP] {key:26s} | b1_drop={r['b1_drop_pct']:6.3f}% nj={r['b1_final_njmax']:3d} "
                    f"FPS={r['e2e_fps']:7.0f} | GPU Clut={r['gpu_eval']['clutter']['clutter_traversal_success_pct']:5.1f}% "
                    f"| CPU Flat={cr['flat']['cmd_achievement_ratio']*100:5.1f}% Clut={cr['clutter']['clutter_traversal_success_pct']:5.1f}% (dx={cr['clutter']['max_dx_m']:.2f}m)",
                    flush=True,
                )
                continue
            if tmp_p.exists():
                tmp_p.unlink()
            print(f"\n>>> P0-2 G1 ONLINE FAULT AUDIT [{key}] (N={args.num_envs}, iters={args.iters}, starved_nj={args.starved_njmax}) ...", flush=True)
            subprocess.run(
                [
                    sys.executable, __file__, "--worker",
                    json.dumps({
                        "arm": arm, "seed": s, "num_envs": args.num_envs, "iters": args.iters,
                        "clutter_frac": args.clutter_frac, "lr": args.lr, "desired_kl": args.desired_kl,
                        "starved_njmax": args.starved_njmax, "b1_nacon_pw": args.b1_nacon_pw,
                    }),
                    "--out", str(tmp_p),
                ],
                text=True,
                timeout=1200,
            )
            r = json.loads(tmp_p.read_text()) if tmp_p.exists() else {"ok": False, "error": "crash"}
            runs[key] = r
            out_p.write_text(json.dumps(db, indent=2), encoding="utf-8")
            if r.get("ok"):
                cr = r["cpu_referee"]
                ge = r["gpu_eval"]
                print(
                    f"<<< DONE [{key:26s}] | b1_drop={r['b1_drop_pct']:6.3f}% nj={r['b1_init_njmax']}->{r['b1_final_njmax']} "
                    f"FPS={r['e2e_fps']:7.0f} ({r['train_wall_s']:.0f}s) | GPU Clut={ge['clutter']['clutter_traversal_success_pct']:5.1f}% (dx={ge['clutter']['max_dx_m']:.2f}m) "
                    f"| CPU Flat={cr['flat']['cmd_achievement_ratio']*100:5.1f}% (alive {cr['flat']['alive_pct']:.0f}%) "
                    f"Clut={cr['clutter']['clutter_traversal_success_pct']:5.1f}% (dx={cr['clutter']['max_dx_m']:.2f}m, ret={cr['clutter']['return']:.1f})",
                    flush=True,
                )
            else:
                print(f"<<< FAIL [{key:26s}]: {r.get('error')}", flush=True)

    summary: Dict[str, Any] = {}
    for arm in arms:
        recs = [runs[f"{arm}_s{s}"] for s in seeds if f"{arm}_s{s}" in runs and runs[f"{arm}_s{s}"].get("ok")]
        if recs:
            summary[arm] = {
                "n_seeds": len(recs),
                "e2e_fps": iqm_bootstrap_ci([r["e2e_fps"] for r in recs]),
                "b1_drop_pct": iqm_bootstrap_ci([r["b1_drop_pct"] for r in recs]),
                "b1_final_njmax": iqm_bootstrap_ci([r["b1_final_njmax"] for r in recs]),
                "gpu_flat_cmd_ratio": iqm_bootstrap_ci([r["gpu_eval"]["flat"]["cmd_achievement_ratio"] for r in recs]),
                "gpu_clutter_succ_pct": iqm_bootstrap_ci([r["gpu_eval"]["clutter"]["clutter_traversal_success_pct"] for r in recs]),
                "gpu_clutter_max_dx_m": iqm_bootstrap_ci([r["gpu_eval"]["clutter"]["max_dx_m"] for r in recs]),
                "gpu_clutter_return": iqm_bootstrap_ci([r["gpu_eval"]["clutter"]["return"] for r in recs]),
                "cpu_flat_cmd_ratio": iqm_bootstrap_ci([r["cpu_referee"]["flat"]["cmd_achievement_ratio"] for r in recs]),
                "cpu_flat_alive_pct": iqm_bootstrap_ci([r["cpu_referee"]["flat"]["alive_pct"] for r in recs]),
                "cpu_clutter_succ_pct": iqm_bootstrap_ci([r["cpu_referee"]["clutter"]["clutter_traversal_success_pct"] for r in recs]),
                "cpu_clutter_max_dx_m": iqm_bootstrap_ci([r["cpu_referee"]["clutter"]["max_dx_m"] for r in recs]),
                "cpu_clutter_alive_pct": iqm_bootstrap_ci([r["cpu_referee"]["clutter"]["alive_pct"] for r in recs]),
                "cpu_clutter_return": iqm_bootstrap_ci([r["cpu_referee"]["clutter"]["return"] for r in recs]),
            }
    db["summary"] = summary
    out_p.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== P0-2 G1 5-ARM ONLINE FAULT AUDIT SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
