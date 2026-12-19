"""Unified 4-Framework Humanoid RL Convergence & Throughput Benchmark Protocol.

Standardizes apples-to-apples evaluation across:
  - HumaLab  (MuJoCo Warp 4.1 + Multi-Stream Buckets + Trust-Region Cold-Start G_H Meta-Env)
  - mjlab    (MuJoCo Warp 4.1 single-topology baseline)
  - Genesis  (Genesis 1.5+ Taichi/Quadrants GPU backend)
  - IsaacLab (NVIDIA PhysX 5 / Omniverse, for 4090 / 5880 Ada / A100 / L40S Linux hosts)

All four engines share the same control frequency (50 Hz = 0.005s x 4 substeps),
same Unitree G1 12-DoF/29-DoF velocity-tracking reward, same PPO+TMP hyperparameters,
and the exact same deterministic Hold-Out Flat / ID (64) / Hard Frontier (64) suites.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class BenchmarkConfig:
    """Locked cross-framework benchmark hyperparameters."""

    robot: str = "unitree_g1_12dof"
    num_envs: int = 512
    horizon: int = 24
    sim_dt: float = 0.005
    substeps: int = 4  # 50 Hz control
    total_iters: int = 1500
    eval_every: int = 50
    seed: int = 0
    lr: float = 4e-4
    max_lr: float = 6e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    num_epochs: int = 4
    num_minibatches: int = 4
    meta_update_interval: int = 25
    trust_region_kl: float = 0.04


@dataclass
class BenchmarkResult:
    """Standardized JSON-serializable result record for any framework arm."""

    arm: str
    engine: str
    gpu: str
    iters: int
    build_time_s: float
    pure_ctrl_fps: float
    e2e_ctrl_fps: float
    total_wall_s: float
    refiner_frac_pct: float = 0.0
    graph_captures: List[int] = field(default_factory=lambda: [1, 1])
    drop_rate_pct: float = 0.0
    id_prog_auc: float = 0.0
    hard_prog_auc: float = 0.0
    id_ret_auc: float = 0.0
    hard_ret_auc: float = 0.0
    final_id: Dict[str, float] = field(default_factory=dict)
    final_hard: Dict[str, float] = field(default_factory=dict)
    curve: List[Dict[str, Any]] = field(default_factory=list)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


def _trapezoid(y: Sequence[float], x: Optional[Sequence[float]] = None) -> float:
    """NumPy 1.26 & 2.x compatible trapezoidal integration (N35)."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    if x is not None:
        return float(fn(y, x))
    return float(fn(y))


def compute_curve_aucs(curve: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Compute normalized trapezoidal AUC over actual x-axis ticks (N35)."""
    if not curve:
        return {"id_prog_auc": None, "hard_prog_auc": None, "id_ret_auc": None, "hard_ret_auc": None}
    has_id = all("id" in e for e in curve)
    has_hd = all("hard" in e for e in curve)
    xs: Optional[List[float]] = None
    for xk in ("iter", "transitions", "wall_s"):
        if all(xk in e for e in curve):
            xs = [float(e[xk]) for e in curve]
            break
    span = (xs[-1] - xs[0]) if (xs is not None and len(xs) >= 2 and xs[-1] > xs[0]) else float(max(1, len(curve) - 1))
    out: Dict[str, Optional[float]] = {}
    if has_id:
        ys_p = [float(e["id"]["mean_progress"]) for e in curve]
        ys_r = [float(e["id"]["mean_return"]) for e in curve]
        out["id_prog_auc"] = round(ys_p[0] if len(ys_p) == 1 else _trapezoid(ys_p, xs) / span, 4)
        out["id_ret_auc"] = round(ys_r[0] if len(ys_r) == 1 else _trapezoid(ys_r, xs) / span, 1)
    else:
        out["id_prog_auc"] = None
        out["id_ret_auc"] = None
    if has_hd:
        ys_p = [float(e["hard"]["mean_progress"]) for e in curve]
        ys_r = [float(e["hard"]["mean_return"]) for e in curve]
        out["hard_prog_auc"] = round(ys_p[0] if len(ys_p) == 1 else _trapezoid(ys_p, xs) / span, 4)
        out["hard_ret_auc"] = round(ys_r[0] if len(ys_r) == 1 else _trapezoid(ys_r, xs) / span, 1)
    else:
        out["hard_prog_auc"] = None
        out["hard_ret_auc"] = None
    return out


def format_comparison_markdown(results: Sequence[Dict[str, Any]]) -> str:
    """Format a clean Markdown comparison table across engines."""
    header = (
        "| Arm | Build (s) | Pure ctrl_FPS | E2E ctrl_FPS | Wall (s) | "
        "ID Prog AUC | Hard Prog AUC | Final ID Prog | Final Hard Prog | Refiner % |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = [header]
    for r in results:
        curve = r.get("curve") or []
        aucs = compute_curve_aucs(curve)
        last = curve[-1] if curve else {}
        fid = last.get("id", last.get("flat", {})).get("mean_progress")
        fhd = last.get("hard", {}).get("mean_progress")
        id_auc_s = f"{aucs['id_prog_auc']:.4f}" if aucs["id_prog_auc"] is not None else "N/A"
        hd_auc_s = f"{aucs['hard_prog_auc']:.4f}" if aucs["hard_prog_auc"] is not None else "N/A"
        fid_s = f"{fid:.4f}" if fid is not None else "N/A"
        fhd_s = f"{fhd:.4f}" if fhd is not None else "N/A"
        rows.append(
            f"| `{r['arm']}` | {r.get('build_time_s', 0):.1f} | {r.get('pure_ctrl_fps', 0):,.0f} | "
            f"{r.get('e2e_ctrl_fps', 0):,.0f} | {r.get('total_wall_s', 0):.1f} | "
            f"{id_auc_s} | {hd_auc_s} | {fid_s} | {fhd_s} | {r.get('refiner_frac_pct', 0.0):.1f}% |"
        )
    return "\n".join(rows)


def get_isaaclab_aligned_command(cfg: BenchmarkConfig, rough: bool = True) -> str:
    """Return the exact aligned IsaacLab CLI invocation for Linux RTX/A100 hosts."""
    task = "Isaac-Velocity-Rough-G1-v0" if rough else "Isaac-Velocity-Flat-G1-v0"
    return (
        f"./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py "
        f"--task {task} --num_envs {cfg.num_envs} --max_iterations {cfg.total_iters} "
        f"--seed {cfg.seed} --headless"
    )
