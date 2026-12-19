"""CPU MuJoCo 4.1.0 Policy Evaluation Runner for `lagrange eval` (Route D outer shell)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _resolve_eval_ckpt(ckpt: Optional[str]) -> Optional[str]:
    if not ckpt:
        return None
    p = Path(ckpt).expanduser()
    if p.is_dir() and not (p / "deploy_spec.json").exists():
        for cand in (
            p / "checkpoints" / "best.pt",
            p / "checkpoints" / "latest.pt",
            p / "actor_final.pt",
        ):
            if cand.exists():
                return str(cand)
    return str(p)


def evaluate_task_cpu(
    task_name: str,
    *,
    ckpt: Optional[str] = None,
    topologies: Optional[List[str]] = None,
    steps: int = 250,
    cmd_vx: float = 0.65,
    seed: int = 999,
) -> Dict[str, Any]:
    """Evaluate a checkpoint/bundle/run-dir (or zero-action baseline) across task topologies on pure-CPU MuJoCo 4.1.0."""
    import torch
    from humalab.core.obs_norm import PerBucketRunningObsNormalizer
    from humalab.eval.metrics import locomotion_gate_metrics
    from lagrange.tasks import get_task
    from lagrange.training.lifecycle import capture_rng_state, restore_rng_state
    from lagrange.viewer.viser_viewer import _load_play_policy

    rng_snapshot = capture_rng_state()
    try:
        return _evaluate_task_cpu_impl(
            task_name,
            ckpt=ckpt,
            topologies=topologies,
            steps=steps,
            cmd_vx=cmd_vx,
            seed=seed,
            torch=torch,
            PerBucketRunningObsNormalizer=PerBucketRunningObsNormalizer,
            locomotion_gate_metrics=locomotion_gate_metrics,
            get_task=get_task,
            _load_play_policy=_load_play_policy,
        )
    finally:
        restore_rng_state(rng_snapshot)


def _evaluate_task_cpu_impl(
    task_name: str,
    *,
    ckpt: Optional[str],
    topologies: Optional[List[str]],
    steps: int,
    cmd_vx: float,
    seed: int,
    torch: Any,
    PerBucketRunningObsNormalizer: Any,
    locomotion_gate_metrics: Any,
    get_task: Any,
    _load_play_policy: Any,
) -> Dict[str, Any]:
    resolved_ckpt = _resolve_eval_ckpt(ckpt)
    ckpt_meta: Optional[Dict[str, Any]] = None
    per_bucket_norm: Optional[PerBucketRunningObsNormalizer] = None
    if resolved_ckpt and Path(resolved_ckpt).is_file():
        ckpt_meta = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
        norm_st = ckpt_meta.get("env_normalizer_state") if isinstance(ckpt_meta, dict) else None
        if isinstance(norm_st, dict) and isinstance(norm_st.get("policy_norm"), dict):
            pn = norm_st["policy_norm"]
            per_bucket_norm = PerBucketRunningObsNormalizer(
                num_buckets=int(pn["num_buckets"]),
                obs_dim=int(pn["obs_dim"]),
                active_dims=list(pn["active_dims"]),
                device="cpu",
                clip=float(pn.get("clip", 10.0)),
                eps=float(pn.get("eps", 1e-4)),
            )
            per_bucket_norm.load_state_dict(pn)

    spec = get_task(task_name)
    topo_list = topologies if topologies else list(spec.topologies)
    results: Dict[str, Any] = {}
    pol_label = "zero-hold"

    for topo_idx, topo in enumerate(topo_list):
        env = spec.build_cpu_play_env_fn(topology=topo, seed=seed)
        obs_t, _ = env.reset(seed=seed)
        pol_obs_dim = int(ckpt_meta["obs_dim"]) if (isinstance(ckpt_meta, dict) and "obs_dim" in ckpt_meta) else int(env.num_obs)
        pol_act_dim = int(ckpt_meta["act_dim"]) if (isinstance(ckpt_meta, dict) and "act_dim" in ckpt_meta) else int(env.num_actions)
        pol_label, pol_fn = _load_play_policy(
            resolved_ckpt, obs_dim=pol_obs_dim, act_dim=pol_act_dim, hidden_dims=spec.hidden_dims
        )
        bucket_idx = spec.topologies.index(topo) if topo in spec.topologies else topo_idx

        def _adapt_obs(raw_obs_np: np.ndarray) -> np.ndarray:
            arr = np.asarray(raw_obs_np, dtype=np.float32).reshape(-1)
            if arr.shape[0] == pol_obs_dim and per_bucket_norm is None:
                return arr
            padded = np.zeros(pol_obs_dim, dtype=np.float32)
            n_copy = min(arr.shape[0], pol_obs_dim)
            padded[:n_copy] = arr[:n_copy]
            if per_bucket_norm is not None:
                n_b = per_bucket_norm.num_buckets
                max_raw = pol_obs_dim - n_b
                if 0 <= bucket_idx < n_b and max_raw + bucket_idx < pol_obs_dim:
                    padded[max_raw + bucket_idx] = 1.0
                return per_bucket_norm.normalize_numpy(bucket_idx, padded)
            return padded
        if getattr(env, "command_manager", None) is not None:
            env.command_manager.commands[:, 0] = cmd_vx
            env.command_manager.commands[:, 1] = 0.0
            env.command_manager.commands[:, 2] = 0.0
            env._cur_add_noise = False
            obs_t = env.obs_manager.compute_all(env, add_noise=False)["policy"]

        is_floating = bool(env.cfg.robot.floating_base)
        start_x = float(env.root_pos[0, 0].item()) if is_floating else 0.0
        end_x = start_x
        max_x = start_x
        tot_ret = 0.0
        vel_sq = 0.0
        steps_alive = 0
        alive = True

        with torch.no_grad():
            for _ in range(steps):
                act_np = pol_fn(_adapt_obs(obs_t[0].detach().cpu().numpy()))[: int(env.num_actions)]
                act_t = torch.from_numpy(act_np).unsqueeze(0).float()
                obs_t, rew_t, term_t, trunc_t, _ = env.step(act_t)
                if getattr(env, "command_manager", None) is not None:
                    env.command_manager.commands[:, 0] = cmd_vx
                    env.command_manager.commands[:, 1] = 0.0
                    env.command_manager.commands[:, 2] = 0.0
                    env._cur_add_noise = False
                    obs_t = env.obs_manager.compute_all(env, add_noise=False)["policy"]

                still_alive = alive and (not bool(term_t[0].item())) and (not bool(trunc_t[0].item()))
                if alive:
                    tot_ret += float(rew_t[0].item())
                if still_alive:
                    steps_alive += 1
                    if is_floating:
                        cur_x = float(env.root_pos[0, 0].item())
                        end_x = cur_x
                        max_x = max(max_x, cur_x)
                        if getattr(env, "command_manager", None) is not None:
                            dv = env.root_lin_vel_b[0, :2] - env.commands[0, :2]
                            vel_sq += float((dv * dv).sum().item())
                alive = still_alive
                if not alive:
                    break

        rec: Dict[str, Any] = {
            "return": round(tot_ret, 3),
            "steps_alive": steps_alive,
            "alive_pct": round(100.0 * steps_alive / max(1, steps), 2),
        }
        if is_floating and getattr(env, "command_manager", None) is not None:
            rmse = math.sqrt(vel_sq / max(1, steps_alive))
            gate = locomotion_gate_metrics(
                forward_m=end_x - start_x,
                episode_s=steps_alive * float(env.dt),
                cmd_vx=cmd_vx,
                vel_rmse=rmse,
                alive_pct=rec["alive_pct"],
            )
            rec.update(gate)
            rec["max_dx_m"] = round(max_x - start_x, 3)
        results[topo] = rec

    return {
        "task": task_name,
        "policy": pol_label,
        "steps": steps,
        "cmd_vx": cmd_vx,
        "seed": seed,
        "topologies": results,
    }


def format_eval_table(report: Dict[str, Any]) -> str:
    lines = [
        f"Lagrange CPU Eval | task={report['task']} | policy={report['policy']} | steps={report['steps']} | cmd_vx={report['cmd_vx']}",
        "-" * 92,
        f"{'Topology':14s} {'Return':>8s} {'Alive%':>8s} {'Fwd(m)':>8s} {'CmdRat%':>9s} {'VelRMSE':>9s} {'Gate':>8s}",
        "-" * 92,
    ]
    for topo, r in report["topologies"].items():
        fwd = f"{r['forward_m']:+.2f}" if "forward_m" in r else "   N/A"
        ratio = f"{r['cmd_achievement_ratio']*100:6.1f}%" if "cmd_achievement_ratio" in r else "      N/A"
        rmse = f"{r['vel_rmse_mps']:.3f}" if "vel_rmse_mps" in r else "      N/A"
        gate = "PASS" if r.get("passes_locomotion_gate") else ("FAIL" if "passes_locomotion_gate" in r else "N/A")
        lines.append(f"{topo:14s} {r['return']:8.2f} {r['alive_pct']:7.1f}% {fwd:>8s} {ratio:>9s} {rmse:>9s} {gate:>8s}")
    return "\n".join(lines)
