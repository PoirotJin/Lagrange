"""Standardized scientific evaluation, statistics (ddof=1, IQM + 95% bootstrap CI),
anti-reward-hacking locomotion gates, and hardware/config provenance stamping.

Every formal Lagrange v1.5+ benchmark MUST record these metrics and provenance
so all claims are traceable to exact code/config/hardware hashes.
"""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np


def sample_mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """Return `(mean, sample_std)` strictly using Bessel's correction (`ddof=1`)."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute mean/std of empty sequence.")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def iqm_bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute rliable-style Interquartile Mean (IQM) and stratified bootstrap 95% CI."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute IQM of empty sequence.")

    def _iqm(x: np.ndarray) -> float:
        xs = np.sort(x)
        n = xs.size
        if n < 4:
            return float(np.mean(xs))
        lo = int(np.floor(0.25 * n))
        hi = int(np.ceil(0.75 * n))
        return float(np.mean(xs[lo:hi]))

    point = _iqm(arr)
    mean, std = sample_mean_std(arr)
    if arr.size == 1:
        return {
            "n": 1,
            "mean": round(mean, 5),
            "std_ddof1": 0.0,
            "iqm": round(point, 5),
            "ci_low": round(point, 5),
            "ci_high": round(point, 5),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = np.array([_iqm(arr[row]) for row in idx], dtype=np.float64)
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return {
        "n": int(arr.size),
        "mean": round(mean, 5),
        "std_ddof1": round(std, 5),
        "iqm": round(point, 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
    }


def locomotion_gate_metrics(
    *,
    forward_m: float,
    episode_s: float,
    cmd_vx: float,
    vel_rmse: float,
    alive_pct: float,
    min_cmd_ratio: float = 0.70,
    min_alive_pct: float = 95.0,
) -> Dict[str, Any]:
    """Anti-reward-hacking locomotion metrics (prevents standing-still policies from passing).

    Args:
        forward_m: Net forward displacement along commanded heading (meters).
        episode_s: Actual evaluated episode duration (seconds).
        cmd_vx: Commanded forward velocity (m/s).
        vel_rmse: Root linear velocity tracking RMSE (m/s).
        alive_pct: Percentage of episode survived without termination (0-100).
    """
    mean_fwd_vel = float(forward_m) / max(1e-6, float(episode_s))
    cmd_abs = max(1e-6, abs(float(cmd_vx)))
    cmd_ratio = mean_fwd_vel / float(cmd_vx) if abs(float(cmd_vx)) > 1e-6 else 0.0
    # Standing-still baseline has RMSE == |cmd_vx| -> normalized_tracking_gain == 0.0
    norm_track_gain = 1.0 - float(vel_rmse) / cmd_abs
    passes_gate = bool(cmd_ratio >= min_cmd_ratio and float(alive_pct) >= min_alive_pct)
    return {
        "forward_m": round(float(forward_m), 4),
        "mean_forward_vel_mps": round(mean_fwd_vel, 4),
        "cmd_vx_mps": round(float(cmd_vx), 4),
        "cmd_achievement_ratio": round(cmd_ratio, 4),
        "vel_rmse_mps": round(float(vel_rmse), 4),
        "normalized_tracking_gain": round(norm_track_gain, 4),
        "alive_pct": round(float(alive_pct), 2),
        "passes_locomotion_gate": passes_gate,
    }


def _run_cmd(cmd: Sequence[str], cwd: Optional[str] = None) -> str:
    try:
        out = subprocess.check_output(cmd, cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=5)
        return out.strip()
    except Exception:
        return ""


def collect_provenance(
    *,
    repo_root: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    require_clean_git: bool = False,
) -> Dict[str, Any]:
    """Capture machine, GPU driver/clock, library versions, git SHA/branch, humalab.__file__, and config hash."""
    import humalab

    cfg_bytes = json.dumps(config or {}, sort_keys=True, default=str).encode("utf-8")
    cfg_sha256 = hashlib.sha256(cfg_bytes).hexdigest()[:16]

    resolved_root = str(Path(repo_root).resolve()) if repo_root else None
    humalab_file = str(Path(humalab.__file__).resolve())
    if resolved_root:
        try:
            Path(humalab_file).relative_to(Path(resolved_root))
        except ValueError as exc:
            raise RuntimeError(
                f"Import isolation violation: humalab.__file__={humalab_file} is outside repo_root={resolved_root}"
            ) from exc

    git_sha = _run_cmd(["git", "rev-parse", "--short=12", "HEAD"], cwd=resolved_root) if resolved_root else ""
    git_full_sha = _run_cmd(["git", "rev-parse", "HEAD"], cwd=resolved_root) if resolved_root else ""
    git_branch = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=resolved_root) if resolved_root else ""
    git_porcelain = _run_cmd(["git", "status", "--porcelain"], cwd=resolved_root) if resolved_root else ""
    git_dirty = bool(git_porcelain) if resolved_root else None
    if require_clean_git and resolved_root:
        if not git_sha:
            raise RuntimeError(f"Formal run requires a Git repository at {resolved_root}")
        if git_dirty:
            raise RuntimeError(f"Formal run requires a clean Git worktree at {resolved_root}:\n{git_porcelain}")

    gpu_info = _run_cmd([
        "nvidia-smi",
        "--query-gpu=name,driver_version,clocks.sm,clocks.max.sm,memory.total",
        "--format=csv,noheader",
    ])

    libs: Dict[str, str] = {}
    for mod in ("torch", "mujoco", "mujoco_warp", "warp", "numpy", "rsl_rl"):
        try:
            m = __import__(mod)
            libs[mod] = str(getattr(m, "__version__", "unknown"))
        except Exception:
            pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu_query": gpu_info,
        "git_sha": git_sha,
        "git_full_sha": git_full_sha,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "humalab_file": humalab_file,
        "config_sha256": cfg_sha256,
        "libs": libs,
    }
