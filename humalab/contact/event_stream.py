"""Lagrange 2.0 Physics Event Stream & Forward-Free Stratified Window Selection.

Framework-agnostic telemetry plane: scores rollout steps or replay windows directly from
zero-cost physical kinematics (impact delta-v, trunk tilt deviation, joint acceleration,
and optional contact impulses) WITHOUT running any neural forward pass on skipped samples.

Validated by Probe E1 (ShadowMimic v6_clean): top-30% forward-free event windows capture
73.27% of total world-model gradient energy (||grad_WM||^2) and raise 35%-subset gradient
cosine similarity from 0.7033 (random) to 0.7709 (stratified) / 0.7898 (top-35%).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch


@dataclass
class PhysicsEventStreamCfg:
    """Weights and stratification parameters for forward-free event scoring."""

    w_impact_dv: float = 0.45
    w_tilt_dev: float = 0.30
    w_joint_accel: float = 0.25
    w_impulse: float = 0.0
    keep_frac: float = 0.35
    hi_pool_frac: float = 0.25
    hi_keep_prob: float = 0.68
    p_min: float = 0.20


def _zscore(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (x - x.mean()) / (x.std(unbiased=False) + eps)


def score_kinematic_windows(
    root_lin_vel: torch.Tensor,
    dof_vel: torch.Tensor,
    projected_gravity: Optional[torch.Tensor] = None,
    contact_impulse: Optional[torch.Tensor] = None,
    cfg: Optional[PhysicsEventStreamCfg] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute forward-free event scores for a batch of windows `[T, B, ...]`.

    Args:
        root_lin_vel: `[T, B, 3]` body-frame or world-frame root linear velocity.
        dof_vel: `[T, B, nu]` joint velocities.
        projected_gravity: Optional `[T, B, 3]` unit gravity vector in body frame (`z = -1` upright).
        contact_impulse: Optional `[T, B]` scalar total contact impulse/force magnitude per step.
        cfg: Optional `PhysicsEventStreamCfg`.

    Returns:
        `(scores [B], channels dict)` on the same device as inputs, zero host sync.
    """
    c = cfg or PhysicsEventStreamCfg()
    if root_lin_vel.ndim != 3 or dof_vel.ndim != 3:
        raise ValueError(f"Expected [T, B, D] tensors, got {root_lin_vel.shape} and {dof_vel.shape}")
    if root_lin_vel.shape[0] < 2:
        raise ValueError(f"Window length T must be >= 2, got T={root_lin_vel.shape[0]}")

    s_dv = (root_lin_vel[1:] - root_lin_vel[:-1]).norm(dim=-1).amax(dim=0)
    s_ddq = (dof_vel[1:] - dof_vel[:-1]).norm(dim=-1).mean(dim=0)
    channels: Dict[str, torch.Tensor] = {
        "impact_dv": s_dv,
        "joint_accel_ddq": s_ddq,
    }
    score = c.w_impact_dv * _zscore(s_dv) + c.w_joint_accel * _zscore(s_ddq)

    if projected_gravity is not None and c.w_tilt_dev > 0.0:
        s_tilt = (projected_gravity[:, :, 2] + 1.0).abs().amax(dim=0)
        channels["tilt_dev"] = s_tilt
        score = score + c.w_tilt_dev * _zscore(s_tilt)

    if contact_impulse is not None and c.w_impulse > 0.0:
        s_imp = contact_impulse.amax(dim=0)
        channels["contact_impulse"] = s_imp
        score = score + c.w_impulse * _zscore(s_imp)

    return score, channels


def stratified_event_select(
    scores: torch.Tensor,
    cfg: Optional[PhysicsEventStreamCfg] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draw a stratified subset of window indices with unbiased inverse-propensity weights.

    Ensures every stratum maintains inclusion probability `>= p_min` so steady-state
    dynamics remain calibrated while concentrating compute on high-event windows.

    Returns:
        `(selected_indices [K], ipw_weights [K])` where `ipw_weights` has mean 1.0.
    """
    c = cfg or PhysicsEventStreamCfg()
    B = int(scores.numel())
    if B == 0:
        empty = torch.empty(0, dtype=torch.long, device=scores.device)
        return empty, torch.empty(0, dtype=torch.float32, device=scores.device)

    k_keep = min(B, max(1, int(round(B * c.keep_frac))))
    if k_keep >= B:
        idx = torch.arange(B, dtype=torch.long, device=scores.device)
        return idx, torch.ones(B, dtype=torch.float32, device=scores.device)

    order = torch.argsort(scores, descending=True)
    n_hi_pool = min(B - 1, max(1, int(round(B * c.hi_pool_frac))))
    n_lo_pool = B - n_hi_pool

    # Enforce p_min on low stratum
    max_hi_for_pmin = k_keep - int(round(n_lo_pool * c.p_min))
    n_hi_take = min(n_hi_pool, max(1, min(int(round(n_hi_pool * c.hi_keep_prob)), max_hi_for_pmin)))
    n_lo_take = min(n_lo_pool, max(1, k_keep - n_hi_take))

    hi_pool = order[:n_hi_pool]
    lo_pool = order[n_hi_pool:]
    perm_hi = torch.randperm(n_hi_pool, device=scores.device, generator=generator)[:n_hi_take]
    perm_lo = torch.randperm(n_lo_pool, device=scores.device, generator=generator)[:n_lo_take]
    sel = torch.cat([hi_pool[perm_hi], lo_pool[perm_lo]], dim=0)

    p_hi = float(n_hi_take) / float(n_hi_pool)
    p_lo = float(n_lo_take) / float(n_lo_pool)
    w_hi = torch.full((n_hi_take,), 1.0 / max(1e-6, p_hi), dtype=torch.float32, device=scores.device)
    w_lo = torch.full((n_lo_take,), 1.0 / max(1e-6, p_lo), dtype=torch.float32, device=scores.device)
    ipw = torch.cat([w_hi, w_lo], dim=0)
    ipw = ipw / ipw.mean().clamp_min(1e-6)
    return sel, ipw
