"""Lagrange Two-Stage Monotonic Adaptive Contact Budget (Stage 1 Auto-Cal + Stage 2 VRAM-Safe Guard).

Stage 1 — Dynamic-Load P99.9 Auto-Calibration (`calibrate_bucket_contact_budget`):
    Probes each bucket under `max(random_kick_load, optional_policy_load)` to measure
    true dynamic contact (`nacon`) and constraint (`nefc`) P99.9 demand (never zero-action!),
    returning aligned `(nacon_per_world, njmax_per_world, naconmax_override)` with safety
    factor `rho` (default 1.25).

Stage 2 — Rollout-Boundary Monotonic High-Water Guard (`MonotonicHighWaterGuard`):
    Never splits or synchronizes inside a fused CUDA Graph rollout. At rollout boundaries
    (between PPO iterations), checks each bucket's GPU peak fill ratio (`>= 0.90`) or
    overflow trigger; BEFORE reallocating, runs a hard VRAM preflight check against both
    user-configured `max_vram_mb` and live GPU free memory (`vram_headroom_mb`) so shared
    GPUs never silently OOM hours into training. All resizes and refusals are recorded in
    an auditable event log and preserved across checkpoint/resume via `state_dict()`.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _aligned(val: float, mult: int, floor: int) -> int:
    return max(floor, int(math.ceil(float(val) / float(mult))) * mult)


@dataclass
class CalibratedBucketBudget:
    """Output of Stage 1 dynamic P99.9 contact/constraint calibration."""

    bucket_name: str
    num_envs: int
    nacon_p999_random: float
    nacon_p999_policy: float
    nefc_p999_random: float
    nefc_p999_policy: float
    safety_factor: float
    nacon_per_world: int
    naconmax: int
    njmax: int


def calibrate_bucket_contact_budget(
    env: Any,
    *,
    bucket_name: str = "bucket_0",
    probe_steps: int = 40,
    random_action_std: float = 0.85,
    policy_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    safety_factor: float = 1.25,
    min_nacon_per_world: int = 16,
    min_njmax: int = 96,
    max_nacon_per_world: int = 256,
    max_njmax: int = 640,
    seed: int = 42,
) -> CalibratedBucketBudget:
    """Stage 1: Measure dynamic contact & constraint P99.9 under random kicks and optional policy."""
    n = int(env.num_envs)
    act_dim = int(env.num_actions)
    dev = env.device

    def _probe(use_policy: bool) -> Tuple[float, float]:
        obs, _ = env.reset(seed=seed)
        g = torch.Generator(device=dev)
        g.manual_seed(seed + (101 if use_policy else 0))
        nacon_samples: List[int] = []
        nefc_samples: List[float] = []
        with torch.no_grad():
            for _ in range(probe_steps):
                if use_policy and policy_fn is not None:
                    act = policy_fn(obs)
                else:
                    act = torch.randn((n, act_dim), device=dev, generator=g) * float(random_action_std)
                obs, _, _, _, _ = env.step(act)
                if env.use_gpu:
                    torch.cuda.synchronize(env.torch_stream)
                    nacon_samples.append(int(env._peak_nacon_t.item()))
                    nefc_samples.append(float(torch.quantile(env._peak_nefc_t.float(), 0.999).item()))
                else:
                    nacon_samples.append(0)
                    nefc_samples.append(0.0)
        p999_nacon = float(np.quantile(nacon_samples, 0.999)) if nacon_samples else 0.0
        p999_nefc = float(np.quantile(nefc_samples, 0.999)) if nefc_samples else 0.0
        return p999_nacon, p999_nefc

    nacon_r, nefc_r = _probe(use_policy=False)
    nacon_p, nefc_p = _probe(use_policy=True) if policy_fn is not None else (0.0, 0.0)

    peak_nacon = max(nacon_r, nacon_p)
    peak_nefc = max(nefc_r, nefc_p)

    raw_naconmax = min(n * max_nacon_per_world, peak_nacon * safety_factor)
    naconmax = _aligned(raw_naconmax, 64, floor=_aligned(n * min_nacon_per_world, 64, 64))
    nacon_pw = max(min_nacon_per_world, min(max_nacon_per_world, int(math.ceil(naconmax / max(1, n)))))
    njmax = min(max_njmax, _aligned(peak_nefc * safety_factor, 32, floor=min_njmax))

    return CalibratedBucketBudget(
        bucket_name=bucket_name,
        num_envs=n,
        nacon_p999_random=round(nacon_r, 1),
        nacon_p999_policy=round(nacon_p, 1),
        nefc_p999_random=round(nefc_r, 1),
        nefc_p999_policy=round(nefc_p, 1),
        safety_factor=float(safety_factor),
        nacon_per_world=nacon_pw,
        naconmax=naconmax,
        njmax=njmax,
    )


@dataclass
class ResizeEvent:
    """Auditable record of a rollout-boundary monotonic contact budget growth."""

    iteration: int
    bucket_name: str
    trigger_reason: str
    old_naconmax: int
    new_naconmax: int
    old_njmax: int
    new_njmax: int
    peak_nacon_fill: float
    peak_nefc_fill: float
    new_overflow_steps: int
    resize_ms: float


@dataclass
class ResizeRefusalEvent:
    """Auditable record of a resize refused by VRAM safety preflight."""

    iteration: int
    bucket_name: str
    trigger_reason: str
    refusal_reason: str
    current_naconmax: int
    requested_naconmax: int
    current_njmax: int
    requested_njmax: int
    estimated_delta_mb: float
    current_used_mb: float
    device_free_mb: Optional[float]
    max_vram_mb: Optional[float]


def _bucket_has_convex_props(bucket: Any) -> bool:
    """Detect whether a bucket allocates MJWarp CCD/EPA convex-contact scratchpads."""
    cfg = getattr(bucket, "cfg", None)
    if cfg is not None:
        if int(getattr(cfg, "num_tier1_box_slots", 0)) > 0 or bool(getattr(cfg, "with_tier2_cart", False)):
            return True
    if len(getattr(bucket, "tier1_box_body_ids", ())) > 0:
        return True
    if getattr(bucket, "tier2_cart_qpos_id", None) is not None:
        return True
    return False


def estimate_contact_resize_delta_mb(bucket: Any, target_naconmax: int, target_njmax: int) -> float:
    """Conservative CCD-aware estimate of additional GPU VRAM (MB) required to grow a bucket."""
    old_na = int(getattr(bucket, "naconmax", 0))
    old_nj = int(getattr(bucket, "njmax", 0))
    n_envs = max(1, int(getattr(bucket, "num_envs", 1)))
    delta_na = max(0, int(target_naconmax) - old_na)
    delta_nj = max(0, int(target_njmax) - old_nj)

    per_contact_mb = 0.0168 if _bucket_has_convex_props(bucket) else 0.0005
    # Per-world constraint Jacobian / efc buffers + CCD scratchpad growth, with 1.15x safety margin
    raw_delta = (float(delta_na) * per_contact_mb) + (float(n_envs) * float(delta_nj) * 0.0004)
    return max(0.0, raw_delta * 1.15)


def default_vram_probe_mb(bucket: Any) -> Tuple[float, Optional[float]]:
    """Return `(current_used_mb, device_free_mb)` on CUDA (uses NVML/mem_get_info when available)."""
    dev = getattr(bucket, "device", None)
    if not torch.cuda.is_available() or dev is None or not str(dev).startswith("cuda"):
        return 0.0, None
    try:
        free_b, total_b = torch.cuda.mem_get_info(dev)
        device_free_mb = float(free_b) / (1024.0 * 1024.0)
        device_used_mb = float(total_b - free_b) / (1024.0 * 1024.0)
    except Exception:
        device_free_mb = None
        device_used_mb = 0.0

    # Prefer process-level NVML usage when pynvml is present; otherwise max(torch_reserved, device_used)
    proc_used_mb: Optional[float] = None
    try:
        import os
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        idx = torch.device(dev).index or 0
        handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
        pid = os.getpid()
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if int(proc.pid) == pid and proc.usedGpuMemory is not None:
                proc_used_mb = float(proc.usedGpuMemory) / (1024.0 * 1024.0)
                break
    except Exception:
        proc_used_mb = None

    if proc_used_mb is not None:
        current_used_mb = proc_used_mb
    else:
        torch_res_mb = float(torch.cuda.memory_reserved(dev)) / (1024.0 * 1024.0)
        current_used_mb = max(torch_res_mb, device_used_mb)
    return current_used_mb, device_free_mb


class MonotonicHighWaterGuard:
    """Stage 2: Rollout-boundary monotonic high-water contact pool guard with hard VRAM preflight."""

    def __init__(
        self,
        env_or_buckets: Any,
        *,
        bucket_names: Optional[Sequence[str]] = None,
        fill_threshold: float = 0.90,
        growth_factor: float = 1.50,
        max_nacon_per_world: int = 256,
        max_njmax: int = 640,
        max_resizes_per_bucket: int = 4,
        max_vram_mb: Optional[float] = None,
        vram_headroom_mb: float = 512.0,
        vram_probe_fn: Optional[Callable[[Any], Tuple[float, Optional[float]]]] = None,
    ) -> None:
        # Unwrap transparent wrappers like PerBucketNormalizedEnv / VisionEnvWrapper
        base = env_or_buckets
        while not hasattr(base, "envs") and not hasattr(base, "buckets") and not isinstance(base, (list, tuple)):
            inner = getattr(base, "_env", None) or getattr(base, "env", None)
            if inner is None:
                break
            base = inner

        if hasattr(base, "envs"):
            self._buckets: List[Any] = list(base.envs)
            names = list(
                bucket_names
                if bucket_names is not None
                else getattr(base, "bucket_names", [f"b{i}" for i in range(len(self._buckets))])
            )
        elif hasattr(base, "buckets"):
            self._buckets = list(base.buckets)
            names = list(bucket_names) if bucket_names is not None else [f"b{i}" for i in range(len(self._buckets))]
        elif isinstance(base, (list, tuple)):
            self._buckets = list(base)
            names = list(bucket_names) if bucket_names is not None else [f"b{i}" for i in range(len(self._buckets))]
        else:
            self._buckets = [base]
            names = list(bucket_names) if bucket_names is not None else ["b0"]

        self.bucket_names: List[str] = list(names)
        self.fill_threshold = float(fill_threshold)
        self.growth_factor = float(growth_factor)
        self.max_nacon_per_world = int(max_nacon_per_world)
        self.max_njmax = int(max_njmax)
        self.max_resizes_per_bucket = int(max_resizes_per_bucket)
        self.max_vram_mb: Optional[float] = float(max_vram_mb) if max_vram_mb is not None else None
        self.vram_headroom_mb: float = float(max(0.0, vram_headroom_mb))
        self._vram_probe_fn = vram_probe_fn or default_vram_probe_mb

        self._initial_budgets: Dict[str, Dict[str, int]] = {
            nm: {"naconmax": int(b.naconmax), "njmax": int(b.njmax), "num_envs": int(b.num_envs)}
            for nm, b in zip(self.bucket_names, self._buckets)
        }
        self._last_ovf_steps: List[int] = [0 for _ in self._buckets]
        self._resize_counts: List[int] = [0 for _ in self._buckets]
        self.events: List[ResizeEvent] = []
        self.refused_events: List[ResizeRefusalEvent] = []

    def _preflight_vram_check(
        self,
        bucket: Any,
        target_nacon: int,
        target_nj: int,
    ) -> Tuple[bool, str, float, float, Optional[float]]:
        """Check whether growing `bucket` to `(target_nacon, target_nj)` fits within VRAM guardrails."""
        est_delta_mb = estimate_contact_resize_delta_mb(bucket, target_nacon, target_nj)
        current_used_mb, device_free_mb = self._vram_probe_fn(bucket)

        if self.max_vram_mb is not None and (current_used_mb + est_delta_mb) > self.max_vram_mb:
            return (
                False,
                f"exceeds_max_vram_mb({current_used_mb:.1f}+{est_delta_mb:.1f}>{self.max_vram_mb:.1f})",
                est_delta_mb,
                current_used_mb,
                device_free_mb,
            )

        if device_free_mb is not None and (est_delta_mb + self.vram_headroom_mb) > device_free_mb:
            return (
                False,
                f"insufficient_free_vram({est_delta_mb:.1f}+{self.vram_headroom_mb:.1f}>{device_free_mb:.1f})",
                est_delta_mb,
                current_used_mb,
                device_free_mb,
            )

        return True, "ok", est_delta_mb, current_used_mb, device_free_mb

    def check_and_grow_at_rollout_boundary(self, iteration: int) -> List[ResizeEvent]:
        """Inspect GPU peak fill & overflow counters once per rollout; monotonically resize if VRAM-safe."""
        new_events: List[ResizeEvent] = []
        for idx, (nm, b) in enumerate(zip(self.bucket_names, self._buckets)):
            if not getattr(b, "use_gpu", False):
                continue
            peak_nacon, peak_nefc, ovf_tot = b.get_contact_peaks_and_overflow()
            new_ovf = max(0, ovf_tot - self._last_ovf_steps[idx])
            self._last_ovf_steps[idx] = ovf_tot

            nacon_fill = float(peak_nacon) / float(max(1, b.naconmax))
            nefc_fill = float(peak_nefc) / float(max(1, b.njmax))

            reasons: List[str] = []
            target_nacon = int(b.naconmax)
            target_nj = int(b.njmax)
            cap_nacon = _aligned(b.num_envs * self.max_nacon_per_world, 64, 64)

            if nacon_fill >= self.fill_threshold or new_ovf > 0:
                if b.naconmax < cap_nacon:
                    reasons.append(
                        f"nacon_fill={nacon_fill:.2f}" if nacon_fill >= self.fill_threshold else f"ovf={new_ovf}"
                    )
                    target_nacon = min(cap_nacon, _aligned(max(b.naconmax, peak_nacon) * self.growth_factor, 64, 64))
            if nefc_fill >= self.fill_threshold or new_ovf > 0:
                if b.njmax < self.max_njmax:
                    reasons.append(
                        f"nefc_fill={nefc_fill:.2f}" if nefc_fill >= self.fill_threshold else f"ovf={new_ovf}"
                    )
                    target_nj = min(self.max_njmax, _aligned(max(b.njmax, peak_nefc) * self.growth_factor, 32, 96))

            if reasons and self._resize_counts[idx] < self.max_resizes_per_bucket and (
                target_nacon > b.naconmax or target_nj > b.njmax
            ):
                ok_vram, ref_reason, est_delta_mb, cur_used_mb, dev_free_mb = self._preflight_vram_check(
                    b, target_nacon, target_nj
                )
                if not ok_vram:
                    ref_ev = ResizeRefusalEvent(
                        iteration=int(iteration),
                        bucket_name=nm,
                        trigger_reason="+".join(reasons),
                        refusal_reason=ref_reason,
                        current_naconmax=int(b.naconmax),
                        requested_naconmax=int(target_nacon),
                        current_njmax=int(b.njmax),
                        requested_njmax=int(target_nj),
                        estimated_delta_mb=round(est_delta_mb, 2),
                        current_used_mb=round(cur_used_mb, 2),
                        device_free_mb=round(dev_free_mb, 2) if dev_free_mb is not None else None,
                        max_vram_mb=self.max_vram_mb,
                    )
                    self.refused_events.append(ref_ev)
                    warnings.warn(
                        f"[MonotonicHighWaterGuard] Refused resize on bucket '{nm}' at iter {iteration}: "
                        f"{ref_reason} (requested naconmax {b.naconmax}->{target_nacon}, njmax {b.njmax}->{target_nj}).",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    b.reset_contact_peaks()
                    continue

                old_na, old_nj = int(b.naconmax), int(b.njmax)
                ms = b.resize_contact_budget(target_nacon, target_nj)
                self._resize_counts[idx] += 1
                ev = ResizeEvent(
                    iteration=int(iteration),
                    bucket_name=nm,
                    trigger_reason="+".join(reasons),
                    old_naconmax=old_na,
                    new_naconmax=int(b.naconmax),
                    old_njmax=old_nj,
                    new_njmax=int(b.njmax),
                    peak_nacon_fill=round(nacon_fill, 4),
                    peak_nefc_fill=round(nefc_fill, 4),
                    new_overflow_steps=new_ovf,
                    resize_ms=round(ms, 2),
                )
                self.events.append(ev)
                new_events.append(ev)
            else:
                b.reset_contact_peaks()
        return new_events

    def state_dict(self) -> Dict[str, Any]:
        """Serialize Guard counters, budgets, and audit history for checkpointing."""
        return {
            "bucket_names": list(self.bucket_names),
            "fill_threshold": self.fill_threshold,
            "growth_factor": self.growth_factor,
            "max_nacon_per_world": self.max_nacon_per_world,
            "max_njmax": self.max_njmax,
            "max_resizes_per_bucket": self.max_resizes_per_bucket,
            "max_vram_mb": self.max_vram_mb,
            "vram_headroom_mb": self.vram_headroom_mb,
            "last_ovf_steps": list(self._last_ovf_steps),
            "resize_counts": list(self._resize_counts),
            "initial_budgets": dict(self._initial_budgets),
            "current_budgets": {
                nm: {"naconmax": int(b.naconmax), "njmax": int(b.njmax), "num_envs": int(b.num_envs)}
                for nm, b in zip(self.bucket_names, self._buckets)
            },
            "events": [asdict(e) for e in self.events],
            "refused_events": [asdict(e) for e in self.refused_events],
        }

    def load_state_dict(self, state: Dict[str, Any], *, apply_budgets: bool = True) -> None:
        """Restore Guard history and optionally grow bucket budgets to match saved high-water marks."""
        if "resize_counts" in state and len(state["resize_counts"]) == len(self._buckets):
            self._resize_counts = [int(x) for x in state["resize_counts"]]
        if "last_ovf_steps" in state and len(state["last_ovf_steps"]) == len(self._buckets):
            self._last_ovf_steps = [int(x) for x in state["last_ovf_steps"]]
        if "events" in state:
            self.events = [ResizeEvent(**ev) for ev in state["events"]]
        if "refused_events" in state:
            self.refused_events = [ResizeRefusalEvent(**ev) for ev in state["refused_events"]]
        if apply_budgets and isinstance(state.get("current_budgets"), dict):
            saved_b = state["current_budgets"]
            for nm, b in zip(self.bucket_names, self._buckets):
                if nm in saved_b and getattr(b, "use_gpu", False):
                    t_na = int(saved_b[nm].get("naconmax", b.naconmax))
                    t_nj = int(saved_b[nm].get("njmax", b.njmax))
                    if t_na > int(b.naconmax) or t_nj > int(b.njmax):
                        ok_vram, ref_reason, est_delta_mb, cur_used_mb, dev_free_mb = self._preflight_vram_check(
                            b, t_na, t_nj
                        )
                        if not ok_vram:
                            self.refused_events.append(
                                ResizeRefusalEvent(
                                    iteration=-1,
                                    bucket_name=nm,
                                    trigger_reason="checkpoint_restore",
                                    refusal_reason=ref_reason,
                                    current_naconmax=int(b.naconmax),
                                    requested_naconmax=int(t_na),
                                    current_njmax=int(b.njmax),
                                    requested_njmax=int(t_nj),
                                    estimated_delta_mb=round(est_delta_mb, 2),
                                    current_used_mb=round(cur_used_mb, 2),
                                    device_free_mb=round(dev_free_mb, 2) if dev_free_mb is not None else None,
                                    max_vram_mb=self.max_vram_mb,
                                )
                            )
                            warnings.warn(
                                f"[MonotonicHighWaterGuard] Refused checkpoint budget restore on bucket '{nm}': "
                                f"{ref_reason} (requested naconmax {b.naconmax}->{t_na}, njmax {b.njmax}->{t_nj}).",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            continue
                        b.resize_contact_budget(t_na, t_nj)

    def audit_summary(self) -> Dict[str, Any]:
        final_budgets = {
            nm: {"naconmax": int(b.naconmax), "njmax": int(b.njmax), "num_envs": int(b.num_envs)}
            for nm, b in zip(self.bucket_names, self._buckets)
        }
        return {
            "total_resizes": len(self.events),
            "total_resize_ms": round(sum(e.resize_ms for e in self.events), 2),
            "total_refused": len(self.refused_events),
            "max_vram_mb": self.max_vram_mb,
            "vram_headroom_mb": self.vram_headroom_mb,
            "initial_budgets": self._initial_budgets,
            "final_budgets": final_budgets,
            "events": [asdict(e) for e in self.events],
            "refused_events": [asdict(e) for e in self.refused_events],
        }
