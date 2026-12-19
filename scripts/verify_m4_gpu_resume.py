#!/usr/bin/env python3
"""Milestone 4: Real Single-GPU `save -> kill -> resume` Automated Verification.

Runs THREE genuinely separate OS subprocesses on CUDA (RTX 5880 Ada, MJWarp 4.1.0):
  1. Process 1 (`p1`): Build 2-bucket GPU env + PerBucketNormalizedEnv + MonotonicHighWaterGuard
     + lightweight actor/critic/optimizer, run dynamic steps to update Welford stats & optimizer
     and trigger a genuine live GPU Guard resize, save `latest.pt` via `save_training_checkpoint`
     (+ atomic `best.pt`), record post-save RNG probes, and exit (simulating preemption/kill).
  2. Process 2 (`p2`): Fresh OS process (normal VRAM cap). Call `load_training_checkpoint` and
     verify exact restoration of `best_metric`/`best_iteration`, actor/critic/optimizer weights
     (`max_abs_diff == 0.0`), per-bucket normalizer `mean/var/count` (`max_abs_diff == 0.0`),
     grown GPU contact budgets (`naconmax`, `njmax`), bit-for-bit RNG continuity (`torch.rand(4)`,
     `np.random.rand(4)`), and clean subsequent GPU `env.step()`.
  3. Process 3 (`p3`): Fresh OS process with tight `max_vram_mb=1.0`. Call `load_training_checkpoint`
     and verify preflight cleanly refuses the over-budget restore (`len(guard.refused_events) >= 1`,
     `trigger_reason == "checkpoint_restore"`, 0 OOMs, initial budget preserved, stepping works).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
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


def _build_env_and_runner(seed: int = 42, init_njmax: int = 128, max_vram_mb: float | None = None):
    warnings.filterwarnings("ignore")
    import torch
    import torch.nn as nn
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.core.bucketed_env import BucketSpec
    from humalab.core.obs_norm import PerBucketNormalizedEnv
    from lagrange.tasks.g1_interactive import InteractiveBucketedEnv, aligned64

    N = 256
    n0, n1 = 128, 128
    xml_path = _resolve_g1_xml()
    specs = [
        BucketSpec(
            "b0_flat", n0, "flat", 0, False, False, 24, 160, aligned64(n0 * 24), "bucket",
            seed=seed, inactive_asset_policy="midair",
        ),
        BucketSpec(
            "b1_clutter", n1, "flat", 12, False, False, 24, init_njmax, aligned64(n1 * 24), "bucket",
            seed=seed + 100, tier1_active_slots_per_env=[12] * n1, inactive_asset_policy="midair",
        ),
    ]
    raw = InteractiveBucketedEnv(specs, device="cuda:0", xml_path=xml_path, shared_stream=True, clutter_mode="natural_rubble")
    raw.num_buckets = len(raw.envs)
    raw.num_obs = int(raw.envs[0].num_obs)
    raw.num_privileged_obs = int(raw.envs[0].num_privileged_obs)
    raw._bucket_gids_t = [
        torch.arange(0, n0, dtype=torch.long, device="cuda:0"),
        torch.arange(n0, n0 + n1, dtype=torch.long, device="cuda:0"),
    ]
    norm_env = PerBucketNormalizedEnv(raw)
    norm_env.num_obs = int(raw.envs[0].num_obs)
    norm_env.num_privileged_obs = int(raw.envs[0].num_privileged_obs)
    norm_env.num_actions = int(raw.envs[0].num_actions)

    guard = MonotonicHighWaterGuard(
        raw,
        bucket_names=raw.bucket_names,
        fill_threshold=0.90,
        growth_factor=1.50,
        max_nacon_per_world=224,
        max_njmax=512,
        max_resizes_per_bucket=4,
        max_vram_mb=max_vram_mb,
        vram_headroom_mb=0.0 if max_vram_mb is not None else 256.0,
    )

    actor = nn.Sequential(nn.Linear(norm_env.num_obs, 32), nn.ELU(), nn.Linear(32, norm_env.num_actions)).to("cuda:0")
    critic = nn.Sequential(nn.Linear(norm_env.num_privileged_obs, 32), nn.ELU(), nn.Linear(32, 1)).to("cuda:0")
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)
    alg = SimpleNamespace(actor=actor, critic=critic, optimizer=opt)
    runner = SimpleNamespace(alg=alg, current_learning_iteration=0)
    return raw, norm_env, guard, runner


def _run_p1(work_dir: Path) -> None:
    import numpy as np
    import torch
    from lagrange.training.lifecycle import save_training_checkpoint

    torch.manual_seed(42)
    np.random.seed(42)
    raw, norm_env, guard, runner = _build_env_and_runner(seed=42, init_njmax=128, max_vram_mb=None)
    obs, _ = norm_env.reset(seed=42)
    b1 = raw.envs[1]
    init_na, init_nj = int(b1.naconmax), int(b1.njmax)

    # Dynamic steps to populate Welford stats and trigger a genuine live GPU Guard resize
    env_phase = torch.linspace(0.0, 6.2831853, raw.num_envs, device="cuda:0").unsqueeze(1)
    dof_phase = torch.linspace(0.0, 3.1415926, raw.num_actions, device="cuda:0").unsqueeze(0)
    for k in range(24):
        act = 1.15 * torch.sin(0.32 * k + env_phase + dof_phase)
        obs, _, _, _, _ = norm_env.step(act)

    # Run 1 optimizer step so Adam buffers (exp_avg, exp_avg_sq, step) are populated
    opt = runner.alg.optimizer
    opt.zero_grad()
    p_loss = runner.alg.actor(obs).pow(2).mean()
    c_in = torch.zeros((raw.num_envs, norm_env.num_privileged_obs), device="cuda:0")
    c_in[:, :obs.shape[1]] = obs
    v_loss = runner.alg.critic(c_in).pow(2).mean()
    (p_loss + v_loss).backward()
    opt.step()

    evs = guard.check_and_grow_at_rollout_boundary(iteration=1)
    grown_na, grown_nj = int(b1.naconmax), int(b1.njmax)
    assert grown_nj > init_nj or grown_na > init_na, f"Expected live Guard resize, stayed at na={grown_na}, nj={grown_nj}"

    latest_pt = work_dir / "latest.pt"
    best_pt = work_dir / "best.pt"
    save_training_checkpoint(
        latest_pt,
        runner=runner,
        env=norm_env,
        task_name="m4_gpu_resume_verify",
        seed=42,
        iteration=7,
        total_env_steps=24 * raw.num_envs,
        elapsed_wall_s=1.23,
        rsl_cfg={},
        train_config={},
        guard=guard,
        best_metric=12.345,
        best_iteration=7,
    )
    tmp_best = work_dir / "best.pt.tmp"
    tmp_best.write_bytes(latest_pt.read_bytes())
    os.replace(str(tmp_best), str(best_pt))

    # Post-save RNG probes (must match Process 2 bit-for-bit!)
    torch_probe = torch.rand(4).tolist()
    np_probe = np.random.rand(4).tolist()

    # Save exact reference tensors for Process 2 comparison
    torch.save({
        "actor": {k: v.detach().cpu() for k, v in runner.alg.actor.state_dict().items()},
        "critic": {k: v.detach().cpu() for k, v in runner.alg.critic.state_dict().items()},
        "optimizer": runner.alg.optimizer.state_dict(),
        "env_norm": norm_env.state_dict(),
    }, str(work_dir / "p1_ref_tensors.pt"))

    meta = {
        "ok": True,
        "init_b1_naconmax": init_na,
        "init_b1_njmax": init_nj,
        "grown_b1_naconmax": grown_na,
        "grown_b1_njmax": grown_nj,
        "num_live_resizes": len(evs),
        "live_resize_ms": round(sum(float(e.resize_ms) for e in evs), 2),
        "best_metric": 12.345,
        "best_iteration": 7,
        "torch_rng_probe": torch_probe,
        "np_rng_probe": np_probe,
    }
    (work_dir / "p1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[P1 PASS]", json.dumps(meta), flush=True)


def _max_nested_diff(a: Any, b: Any) -> float:
    import torch
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return float((a.detach().cpu().float() - b.detach().cpu().float()).abs().max().item()) if a.numel() else 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        return max((_max_nested_diff(a[k], b[k]) for k in a if k in b), default=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return max((_max_nested_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    return 0.0


def _run_p2(work_dir: Path) -> None:
    import numpy as np
    import torch
    from lagrange.training.lifecycle import load_training_checkpoint

    p1 = json.loads((work_dir / "p1_meta.json").read_text())
    ref = torch.load(str(work_dir / "p1_ref_tensors.pt"), map_location="cpu", weights_only=False)

    # Deliberately different seed before resume to prove RNG & weights come strictly from checkpoint
    torch.manual_seed(999)
    np.random.seed(999)
    raw, norm_env, guard, runner = _build_env_and_runner(seed=999, init_njmax=128, max_vram_mb=None)
    b1 = raw.envs[1]
    assert int(b1.njmax) == 128

    info = load_training_checkpoint(
        work_dir / "latest.pt",
        runner=runner,
        env=norm_env,
        guard=guard,
        device="cuda:0",
        restore_rng=True,
    )

    torch_probe = torch.rand(4).tolist()
    np_probe = np.random.rand(4).tolist()

    actor_diff = _max_nested_diff(runner.alg.actor.state_dict(), ref["actor"])
    critic_diff = _max_nested_diff(runner.alg.critic.state_dict(), ref["critic"])
    opt_diff = _max_nested_diff(runner.alg.optimizer.state_dict(), ref["optimizer"])
    norm_diff = _max_nested_diff(norm_env.state_dict(), ref["env_norm"])
    torch_rng_diff = max(abs(a - b) for a, b in zip(torch_probe, p1["torch_rng_probe"]))
    np_rng_diff = max(abs(a - b) for a, b in zip(np_probe, p1["np_rng_probe"]))

    # Verify subsequent GPU stepping is clean & finite
    obs, rew, _, _, _ = norm_env.step(torch.zeros((raw.num_envs, raw.num_actions), device="cuda:0"))
    finite_step = bool(torch.isfinite(obs).all().item() and torch.isfinite(rew).all().item())

    out = {
        "ok": (
            info["best_metric"] == 12.345
            and info["best_iteration"] == 7
            and actor_diff == 0.0
            and critic_diff == 0.0
            and opt_diff == 0.0
            and norm_diff == 0.0
            and int(b1.naconmax) == p1["grown_b1_naconmax"]
            and int(b1.njmax) == p1["grown_b1_njmax"]
            and torch_rng_diff == 0.0
            and np_rng_diff == 0.0
            and finite_step
        ),
        "best_metric_restored": info["best_metric"],
        "best_iteration_restored": info["best_iteration"],
        "restored_b1_naconmax": int(b1.naconmax),
        "restored_b1_njmax": int(b1.njmax),
        "actor_max_abs_diff": actor_diff,
        "critic_max_abs_diff": critic_diff,
        "optimizer_max_abs_diff": opt_diff,
        "normalizer_max_abs_diff": norm_diff,
        "torch_rng_max_abs_diff": torch_rng_diff,
        "np_rng_max_abs_diff": np_rng_diff,
        "post_resume_step_finite": finite_step,
        "oom": False,
    }
    (work_dir / "p2_meta.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[P2 " + ("PASS" if out["ok"] else "FAIL") + "]", json.dumps(out), flush=True)
    if not out["ok"]:
        sys.exit(2)


def _run_p3(work_dir: Path) -> None:
    import torch
    from lagrange.training.lifecycle import load_training_checkpoint

    raw, norm_env, guard, runner = _build_env_and_runner(seed=123, init_njmax=128, max_vram_mb=1.0)
    b1 = raw.envs[1]
    init_na, init_nj = int(b1.naconmax), int(b1.njmax)

    load_training_checkpoint(
        work_dir / "latest.pt",
        runner=runner,
        env=norm_env,
        guard=guard,
        device="cuda:0",
        restore_rng=True,
    )

    refused = guard.refused_events
    ref_reasons = [str(e.trigger_reason) for e in refused]
    obs, rew, _, _, _ = norm_env.step(torch.zeros((raw.num_envs, raw.num_actions), device="cuda:0"))
    finite_step = bool(torch.isfinite(obs).all().item() and torch.isfinite(rew).all().item())

    out = {
        "ok": (
            len(refused) >= 1
            and any(r == "checkpoint_restore" for r in ref_reasons)
            and int(b1.naconmax) == init_na
            and int(b1.njmax) == init_nj
            and finite_step
        ),
        "num_refused": len(refused),
        "trigger_reasons": ref_reasons,
        "stayed_b1_naconmax": int(b1.naconmax),
        "stayed_b1_njmax": int(b1.njmax),
        "post_refusal_step_finite": finite_step,
        "oom": False,
    }
    (work_dir / "p3_meta.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[P3 " + ("PASS" if out["ok"] else "FAIL") + "]", json.dumps(out), flush=True)
    if not out["ok"]:
        sys.exit(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "p1", "p2", "p3"], default="all")
    ap.add_argument("--work-dir", type=str, default="/tmp/m4_gpu_resume_work")
    ap.add_argument("--out-json", type=str, default="./outputs/m4_gpu_resume_verify.json")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "p1":
        _run_p1(work_dir)
        return
    if args.phase == "p2":
        _run_p2(work_dir)
        return
    if args.phase == "p3":
        _run_p3(work_dir)
        return

    results: Dict[str, Any] = {}
    for ph in ("p1", "p2", "p3"):
        print(f"\n>>> M4 GPU RESUME [{ph}] ...", flush=True)
        cp = subprocess.run([sys.executable, __file__, "--phase", ph, "--work-dir", str(work_dir)], check=False, timeout=240)
        mp = work_dir / f"{ph}_meta.json"
        results[ph] = json.loads(mp.read_text()) if mp.exists() else {"ok": False, "returncode": cp.returncode}

    results["overall_pass"] = all(bool(results[ph].get("ok")) for ph in ("p1", "p2", "p3"))
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== M4 GPU RESUME VERIFICATION SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    if not results["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
