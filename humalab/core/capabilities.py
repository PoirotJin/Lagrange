"""Centralized Backend/Device Resolver, MJWarp Capability Matrix, and Unified StepResult Contract.

Eliminates inconsistent backend/device checks across ManagerEnv, BucketedEnv, CommandManager,
and MetaEnv, and cleanly separates MJWarp 4.1+ capabilities from MJWarp 3.9.x and CPU fallback.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

try:
    import warp as wp  # type: ignore

    _HAS_WARP = True
except ImportError:
    wp = None
    _HAS_WARP = False

try:
    import mujoco_warp as mjw  # type: ignore

    _HAS_MJWARP = True
except ImportError:
    mjw = None
    _HAS_MJWARP = False


@dataclass(frozen=True)
class MJWarpCapabilities:
    """Runtime capability flags distinguishing MJWarp 4.1+, MJWarp 3.9.x, and CPU MuJoCo."""

    backend: str  # "mjwarp" | "cpu"
    device: torch.device
    mjwarp_version: str
    warp_version: str
    has_native_overflow: bool
    has_masked_reset_data: bool
    has_set_const: bool
    has_put_model_batch_sizes: bool


@dataclass
class StepResult:
    """Unified, unambiguous environment step contract (Lagrange Core v1.4).

    Separates four mutually distinct states for every vectorized world:
      - normal:   valid=True,  terminated=False, truncated=False
      - term:     valid=True,  terminated=True,  truncated=*     (no bootstrap)
      - timeout:  valid=True,  terminated=False, truncated=True  (bootstrap V(final_critic_obs))
      - invalid:  valid=False, terminated=False, truncated=True  (no bootstrap, excluded from loss)
    """

    obs: torch.Tensor
    critic_obs: torch.Tensor
    reward: torch.Tensor

    terminated: torch.Tensor
    truncated: torch.Tensor
    valid: torch.Tensor

    final_obs: torch.Tensor
    final_critic_obs: torch.Tensor
    final_obs_mask: torch.Tensor

    overflow_bits: torch.Tensor
    amp_transition: Optional[torch.Tensor] = None


def resolve_backend_and_device(requested_device: str | torch.device = "cuda:0") -> MJWarpCapabilities:
    """Single source of truth for backend selection and MJWarp version capabilities."""
    req_str = str(requested_device)
    wants_gpu = "cuda" in req_str.lower()
    use_gpu = bool(wants_gpu and _HAS_WARP and _HAS_MJWARP and torch.cuda.is_available())
    resolved_dev = torch.device(req_str if use_gpu else "cpu")

    if not use_gpu:
        return MJWarpCapabilities(
            backend="cpu",
            device=resolved_dev,
            mjwarp_version="none",
            warp_version=str(getattr(wp, "__version__", "none")) if _HAS_WARP else "none",
            has_native_overflow=False,
            has_masked_reset_data=False,
            has_set_const=False,
            has_put_model_batch_sizes=False,
        )

    import inspect

    mjw_ver = str(getattr(mjw, "__version__", "unknown"))
    wp_ver = str(getattr(wp, "__version__", "unknown"))

    has_overflow = hasattr(mjw, "OverflowType") or hasattr(getattr(mjw, "_src", None), "types")
    try:
        from mujoco_warp._src import types as _mjw_types  # type: ignore

        has_overflow = hasattr(_mjw_types, "OverflowType")
    except Exception:
        pass

    has_masked_reset = hasattr(mjw, "reset_data")
    has_set_const = hasattr(mjw, "set_const")
    has_batch_sizes = False
    try:
        sig = inspect.signature(mjw.put_model)
        has_batch_sizes = "batch_sizes" in sig.parameters
    except Exception:
        has_batch_sizes = False

    return MJWarpCapabilities(
        backend="mjwarp",
        device=resolved_dev,
        mjwarp_version=mjw_ver,
        warp_version=wp_ver,
        has_native_overflow=has_overflow,
        has_masked_reset_data=has_masked_reset,
        has_set_const=has_set_const,
        has_put_model_batch_sizes=has_batch_sizes,
    )


def file_sha256(path: Optional[str | Path]) -> str:
    """Return hex SHA-256 of a file path, or 'inline' if None/missing."""
    if path is None:
        return "inline"
    p = Path(path)
    if not p.is_file():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance(xml_path: Optional[str] = None, seed: Optional[int] = None) -> Dict[str, Any]:
    """Capture dependency versions, GPU identity, and XML digest for reproducible experiments."""
    import mujoco
    import numpy as np

    info: Dict[str, Any] = {
        "lagrange_version": "1.4.0",
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "mujoco_version": mujoco.__version__,
        "warp_version": str(getattr(wp, "__version__", "none")) if _HAS_WARP else "none",
        "mjwarp_version": str(getattr(mjw, "__version__", "none")) if _HAS_MJWARP else "none",
        "xml_path": str(xml_path) if xml_path else None,
        "xml_sha256": file_sha256(xml_path),
        "seed": seed,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_uuid"] = str(getattr(props, "uuid", "unknown"))
    return info
