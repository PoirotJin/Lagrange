"""Lagrange Doctor — One-command environment, GPU, import-isolation, asset, and contact-pool diagnostics."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mod_version(name: str) -> Optional[str]:
    try:
        m = __import__(name)
        return str(getattr(m, "__version__", "installed"))
    except Exception:
        return None


def _cmd(args: List[str], cwd: Optional[str] = None) -> str:
    try:
        return subprocess.check_output(args, cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except Exception:
        return ""


def collect_doctor_report(task_name: Optional[str] = None, probe_gpu: bool = False, num_envs: int = 4096) -> Dict[str, Any]:
    """Run comprehensive Lagrange runtime & environment health checks."""
    import humalab

    report: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "humalab_file": str(Path(humalab.__file__).resolve()),
        "repo_root": str(REPO_ROOT),
        "import_isolated": Path(humalab.__file__).resolve().is_relative_to(REPO_ROOT),
        "git": {
            "sha": _cmd(["git", "rev-parse", "--short=12", "HEAD"], cwd=str(REPO_ROOT)),
            "branch": _cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(REPO_ROOT)),
            "dirty": bool(_cmd(["git", "status", "--porcelain"], cwd=str(REPO_ROOT))),
        },
        "packages": {
            pkg: _mod_version(pkg)
            for pkg in ("torch", "mujoco", "mujoco_warp", "warp", "numpy", "rsl_rl", "skrl", "gymnasium", "viser")
        },
        "gpu": {
            "cuda_available": False,
            "device_name": "",
            "total_vram_gb": 0.0,
            "nvidia_smi": _cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader"]),
        },
        "assets": {},
    }

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["gpu"]["cuda_available"] = True
            report["gpu"]["device_name"] = props.name
            report["gpu"]["total_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass

    from humalab.assets.paths import (
        CANONICAL_ASSET_ENV_VAR,
        DEPRECATED_ASSET_ENV_VARS,
        inspect_builtin_assets,
    )

    asset_manifest = inspect_builtin_assets(include_sha256=True)
    report["asset_env"] = {
        "canonical_var": CANONICAL_ASSET_ENV_VAR,
        "canonical_value": os.environ.get(CANONICAL_ASSET_ENV_VAR, ""),
        "deprecated_vars_set": {v: os.environ.get(v, "") for v in DEPRECATED_ASSET_ENV_VARS if os.environ.get(v)},
    }
    report["asset_manifest"] = asset_manifest
    for label, entry in asset_manifest.items():
        report["assets"][label] = entry["path"] if entry["status"] == "OK" else "MISSING"

    # Optional live GPU bucket & contact-pool probe
    if task_name and probe_gpu and report["gpu"]["cuda_available"]:
        import gc
        import torch
        from lagrange.tasks import get_task

        spec = get_task(task_name)
        env = spec.build_env_fn(num_envs=num_envs, device="cuda:0", seed=42)
        buckets_info = []
        sub_envs = getattr(env, "envs", [env])
        sub_names = getattr(env, "bucket_names", [spec.name])
        for nm, be in zip(sub_names, sub_envs):
            buckets_info.append({
                "bucket": nm,
                "num_envs": int(be.num_envs),
                "nv": int(be.mjm.nv),
                "naconmax": int(be.naconmax),
                "njmax": int(be.njmax),
            })
        report["task_probe"] = {
            "task": spec.name,
            "num_envs": int(env.num_envs),
            "num_buckets": len(sub_envs),
            "obs_dim": int(env.num_obs),
            "act_dim": int(env.num_actions),
            "cuda_allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2),
            "buckets": buckets_info,
        }
        del env
        gc.collect()
        torch.cuda.empty_cache()

    return report


def format_doctor_report(rep: Dict[str, Any]) -> str:
    lines = [
        "Lagrange Runtime Doctor",
        "=" * 64,
        f"Python / OS      : {rep['python']}  ({rep['platform']})",
        f"Git Worktree     : branch={rep['git']['branch'] or 'N/A'}  sha={rep['git']['sha'] or 'N/A'}  dirty={rep['git']['dirty']}",
        f"Import Isolation : {'OK' if rep['import_isolated'] else 'WARNING'} ({rep['humalab_file']})",
        f"GPU              : {rep['gpu']['device_name'] or 'CPU-only'} ({rep['gpu']['total_vram_gb']} GB)"
        + (f"  | smi: {rep['gpu']['nvidia_smi']}" if rep["gpu"]["nvidia_smi"] else ""),
        "-" * 64,
        "Packages:",
    ]
    for k, v in rep["packages"].items():
        status = v if v else "not installed"
        lines.append(f"  {k:14s} : {status}")
    lines.append("-" * 64)
    aenv = rep.get("asset_env", {})
    lines.append(
        f"Robot XML Assets ({aenv.get('canonical_var', 'LAGRANGE_ASSET_ROOT')}={aenv.get('canonical_value') or '<unset>'}):"
    )
    if aenv.get("deprecated_vars_set"):
        lines.append(f"  [WARN] Deprecated asset env vars set: {list(aenv['deprecated_vars_set'].keys())}")
    manifest = rep.get("asset_manifest", {})
    for k, v in rep["assets"].items():
        mark = "OK" if v != "MISSING" else "MISSING"
        sha = manifest.get(k, {}).get("sha256", "")
        sha_tag = f"  sha256={sha[:12]}" if sha else ""
        lines.append(f"  {k:18s} : [{mark:7s}] {v}{sha_tag}")
    if "task_probe" in rep:
        tp = rep["task_probe"]
        lines.append("-" * 64)
        lines.append(f"Live GPU Probe: task={tp['task']}  N={tp['num_envs']}  K={tp['num_buckets']}  obs={tp['obs_dim']}  act={tp['act_dim']}  alloc={tp['cuda_allocated_gb']} GB")
        lines.append(f"  {'Bucket':20s} {'Envs':>7s} {'nv':>5s} {'naconmax':>10s} {'njmax':>7s}")
        for b in tp["buckets"]:
            lines.append(f"  {b['bucket']:20s} {b['num_envs']:7d} {b['nv']:5d} {b['naconmax']:10d} {b['njmax']:7d}")
    lines.append("=" * 64)
    return "\n".join(lines)
