"""Contact Health Telemetry & Strict 4-State GAE Overflow Guard (Lagrange Core v1.4).

Separates four mutually distinct step outcomes:
  - normal:   valid=True,  terminated=False, truncated=False -> bootstrap V(s_{t+1}), continue GAE, in loss
  - term:     valid=True,  terminated=True,  truncated=*     -> bootstrap 0, break GAE, in loss
  - timeout:  valid=True,  terminated=False, truncated=True  -> bootstrap V(final_obs), break GAE, in loss
  - invalid:  valid=False, terminated=False, truncated=True  -> NO bootstrap, break GAE, EXCLUDED from loss

Integrates MJWarp 4.1+ native ``d.overflow[nworld]`` bitmasks (BROADPHASE, NARROWPHASE, NEFC,
NJMAX_NNZ, HFIELD, CCD, BADQACC, EPA_HORIZON), distinguishes ``capacity_full`` (==) from true
``overflow`` (> or native bitmask), and guarantees zero NaN*0 leakage in GAE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, Tuple

import torch


# Exact MJWarp 4.1.0 OverflowType bit layout:
#   NEFC=1<<0, NJMAX_NNZ=1<<1, BROADPHASE=1<<2, NARROWPHASE=1<<3, CCD=1<<4,
#   HFIELD=1<<5, CONTACT_MATCH=1<<6, NVMAX=1<<7, EPA_HORIZON=1<<8,
#   ITERATIONS=1<<9 (non-fatal solver iter cap), LS_ITERATIONS=1<<10 (non-fatal ls iter cap),
#   TACTILE=1<<11, BADQACC=1<<12
OVERFLOW_BIT_NAMES: Dict[str, int] = {
    "NEFC": 1 << 0,
    "NJMAX_NNZ": 1 << 1,
    "BROADPHASE": 1 << 2,
    "NARROWPHASE": 1 << 3,
    "CCD": 1 << 4,
    "HFIELD": 1 << 5,
    "CONTACT_MATCH": 1 << 6,
    "NVMAX": 1 << 7,
    "EPA_HORIZON": 1 << 8,
    "ITERATIONS": 1 << 9,
    "LS_ITERATIONS": 1 << 10,
    "TACTILE": 1 << 11,
    "BADQACC": 1 << 12,
}
OVERFLOW_SHARED_POOL_MASK: int = (1 << 2) | (1 << 3)  # BROADPHASE | NARROWPHASE (0xC)
OVERFLOW_NON_FATAL_MASK: int = (1 << 9) | (1 << 10)   # ITERATIONS | LS_ITERATIONS
OVERFLOW_FATAL_MASK: int = ~OVERFLOW_NON_FATAL_MASK


@dataclass
class ContactHealthReport:
    """Aggregated telemetry over one rollout window / PPO iteration."""

    shared_pool_peak_ratio: float
    shared_pool_overflow_steps: int
    capacity_full_steps: int
    per_world_nj_peak_ratio: float
    per_world_anomaly_count: int
    native_overflow_events: int
    max_penetration_m: Optional[float]
    mean_foot_slip_mps: Optional[float]
    sample_drop_rate: float
    needs_capacity_upgrade: bool
    drop_rate_alarm: bool
    # Strictly separated root-cause counters (v1.4.1 audit fix: never conflate drop_rate with overflow!)
    total_control_steps: int = 0
    total_env_steps: int = 0
    dropped_env_steps: int = 0
    shared_pool_dropped_env_steps: int = 0
    per_world_nj_overflow_count: int = 0
    qacc_spike_count: int = 0
    nonfinite_qacc_count: int = 0
    native_bit_world_counts: Dict[str, int] = field(default_factory=dict)


class ContactHealthMonitor:
    """Tracks per-step contact health across buckets and flags native/capacity overflow & instability."""

    def __init__(
        self,
        qacc_limit: float = 5000.0,
        drop_rate_alarm_threshold: float = 1e-4,  # 0.01%
        upgrade_fill_threshold: float = 0.85,
        treat_capacity_full_as_overflow: bool = False,
        shared_pool_drop_policy: Literal["bucket", "per_world"] = "bucket",
    ) -> None:
        if shared_pool_drop_policy not in ("bucket", "per_world"):
            raise ValueError(f"Unsupported shared_pool_drop_policy: {shared_pool_drop_policy!r}")
        self.qacc_limit = float(qacc_limit)
        self.drop_rate_alarm_threshold = float(drop_rate_alarm_threshold)
        self.upgrade_fill_threshold = float(upgrade_fill_threshold)
        self.treat_capacity_full_as_overflow = bool(treat_capacity_full_as_overflow)
        self.shared_pool_drop_policy = shared_pool_drop_policy
        self.reset_iteration_stats()

    def reset_iteration_stats(self) -> None:
        self.total_control_steps = 0
        self.total_env_steps = 0
        self.dropped_env_steps = 0
        self.shared_pool_overflow_steps = 0
        self.shared_pool_dropped_env_steps = 0
        self.capacity_full_steps = 0
        self.per_world_anomaly_count = 0
        self.per_world_nj_overflow_count = 0
        self.qacc_spike_count = 0
        self.nonfinite_qacc_count = 0
        self.native_overflow_events = 0
        self.native_bit_world_counts: Dict[str, int] = {k: 0 for k in OVERFLOW_BIT_NAMES}
        self.shared_pool_peak_ratio = 0.0
        self.per_world_nj_peak_ratio = 0.0
        self.max_penetration_m: Optional[float] = None
        self._slip_sum = 0.0
        self._slip_count = 0
        # Deferred GPU accumulators (zero hot-path .item() CPU-GPU syncs; flushed on summarize_iteration)
        self._gpu_device: Optional[torch.device] = None
        self._gpu_pending_steps: int = 0
        self._gpu_pending_env_steps: int = 0
        self._gpu_stats: Optional[Dict[str, torch.Tensor]] = None
        self._gpu_bit_masks: Optional[torch.Tensor] = None

    def _ensure_gpu_accumulators(self, dev: torch.device) -> Dict[str, torch.Tensor]:
        if self._gpu_stats is None or self._gpu_device != dev:
            self._gpu_device = dev
            self._gpu_stats = {
                "shared_pool_peak_ratio": torch.zeros(1, dtype=torch.float32, device=dev),
                "per_world_nj_peak_ratio": torch.zeros(1, dtype=torch.float32, device=dev),
                "shared_pool_overflow_steps": torch.zeros(1, dtype=torch.int64, device=dev),
                "shared_pool_dropped_env_steps": torch.zeros(1, dtype=torch.int64, device=dev),
                "capacity_full_steps": torch.zeros(1, dtype=torch.int64, device=dev),
                "per_world_nj_overflow_count": torch.zeros(1, dtype=torch.int64, device=dev),
                "nonfinite_qacc_count": torch.zeros(1, dtype=torch.int64, device=dev),
                "qacc_spike_count": torch.zeros(1, dtype=torch.int64, device=dev),
                "per_world_anomaly_count": torch.zeros(1, dtype=torch.int64, device=dev),
                "dropped_env_steps": torch.zeros(1, dtype=torch.int64, device=dev),
                "native_overflow_events": torch.zeros(1, dtype=torch.int64, device=dev),
                "native_bit_world_counts": torch.zeros(len(OVERFLOW_BIT_NAMES), dtype=torch.int64, device=dev),
            }
            self._gpu_bit_masks = torch.tensor(
                list(OVERFLOW_BIT_NAMES.values()), dtype=torch.int32, device=dev
            ).view(1, -1)
        return self._gpu_stats

    def flush_gpu_stats(self) -> None:
        """Materialize deferred GPU telemetry counters into host attributes (single batched D2H read)."""
        if self._gpu_stats is None or self._gpu_pending_steps == 0:
            return
        st = self._gpu_stats
        self.total_control_steps += self._gpu_pending_steps
        self.total_env_steps += self._gpu_pending_env_steps
        self._gpu_pending_steps = 0
        self._gpu_pending_env_steps = 0

        peaks_cpu = torch.cat([st["shared_pool_peak_ratio"], st["per_world_nj_peak_ratio"]]).detach().cpu().tolist()
        self.shared_pool_peak_ratio = max(self.shared_pool_peak_ratio, float(peaks_cpu[0]))
        self.per_world_nj_peak_ratio = max(self.per_world_nj_peak_ratio, float(peaks_cpu[1]))

        scalar_keys = (
            "shared_pool_overflow_steps",
            "shared_pool_dropped_env_steps",
            "capacity_full_steps",
            "per_world_nj_overflow_count",
            "nonfinite_qacc_count",
            "qacc_spike_count",
            "per_world_anomaly_count",
            "dropped_env_steps",
            "native_overflow_events",
        )
        counts_cpu = torch.cat([st[k] for k in scalar_keys] + [st["native_bit_world_counts"]]).detach().cpu().tolist()
        for idx, k in enumerate(scalar_keys):
            setattr(self, k, getattr(self, k) + int(counts_cpu[idx]))
        bit_offset = len(scalar_keys)
        for b_idx, bname in enumerate(OVERFLOW_BIT_NAMES.keys()):
            self.native_bit_world_counts[bname] += int(counts_cpu[bit_offset + b_idx])

        for t in st.values():
            t.zero_()

    def inspect_step_gpu(
        self,
        nacon_used_t: torch.Tensor,                        # [1] int32 on GPU
        naconmax: int,
        per_world_nefc: torch.Tensor,                      # [N] int32 on GPU
        njmax: int,
        qacc: torch.Tensor,                                # [N, nv] float32 on GPU
        overflow_bits: Optional[torch.Tensor] = None,      # [N] int32 on GPU
        shared_overflow_bits_mask: int = OVERFLOW_SHARED_POOL_MASK,
        fatal_overflow_bits_mask: int = OVERFLOW_FATAL_MASK,
    ) -> Dict[str, torch.Tensor]:
        """Zero-host-sync GPU telemetry inspection (bit-exact equivalent of inspect_step).

        Executes 100% asynchronously on GPU without a single `.item()` or `cudaStreamSynchronize`.
        Accumulated counters are flushed lazily in `summarize_iteration()`.
        """
        N = int(per_world_nefc.shape[0])
        dev = per_world_nefc.device
        st = self._ensure_gpu_accumulators(dev)
        self._gpu_pending_steps += 1
        self._gpu_pending_env_steps += N

        nacon_val = nacon_used_t.reshape(1).to(dtype=torch.int64)
        pool_ratio_t = nacon_val.to(torch.float32) / float(max(1, naconmax))
        torch.maximum(st["shared_pool_peak_ratio"], pool_ratio_t, out=st["shared_pool_peak_ratio"])
        if N > 0:
            nj_ratio_t = per_world_nefc.max().reshape(1).to(torch.float32) / float(max(1, njmax))
            torch.maximum(st["per_world_nj_peak_ratio"], nj_ratio_t, out=st["per_world_nj_peak_ratio"])

        cap_full_t = nacon_val == int(naconmax)
        st["capacity_full_steps"] += cap_full_t.to(torch.int64)

        if overflow_bits is not None:
            raw_ob = overflow_bits.to(device=dev, dtype=torch.int32)
            if raw_ob.ndim == 0:
                bit_hits = ((raw_ob.view(1, 1) & self._gpu_bit_masks) != 0).to(torch.int64).squeeze(0) * N
                st["native_bit_world_counts"] += bit_hits
                fatal_val = (raw_ob & int(fatal_overflow_bits_mask)) != 0
                native_shared_t = fatal_val.reshape(1)
                native_any = fatal_val.expand(N)
            else:
                bit_hits = ((raw_ob.unsqueeze(-1) & self._gpu_bit_masks) != 0).sum(dim=0, dtype=torch.int64)
                st["native_bit_world_counts"] += bit_hits
                ob = raw_ob & int(fatal_overflow_bits_mask)
                native_any = ob != 0
                native_shared_t = ((ob & int(shared_overflow_bits_mask)) != 0).any().reshape(1)
            st["native_overflow_events"] += native_any.sum(dtype=torch.int64).reshape(1)
        else:
            native_any = torch.zeros(N, dtype=torch.bool, device=dev)
            native_shared_t = torch.zeros(1, dtype=torch.bool, device=dev)

        shared_overflow_t = (nacon_val > int(naconmax)) | native_shared_t
        if self.treat_capacity_full_as_overflow:
            shared_overflow_t = shared_overflow_t | cap_full_t

        per_world_nj_overflow = (
            (per_world_nefc >= njmax) if self.treat_capacity_full_as_overflow else (per_world_nefc > njmax)
        )
        has_nan = (~torch.isfinite(qacc)).any(dim=-1)
        safe_qacc = torch.nan_to_num(qacc, nan=0.0, posinf=0.0, neginf=0.0)
        qacc_spike = safe_qacc.abs().max(dim=-1).values > self.qacc_limit
        per_world_anomaly = per_world_nj_overflow | has_nan | qacc_spike | native_any

        nj_cnt = per_world_nj_overflow.sum(dtype=torch.int64).reshape(1)
        nan_cnt = has_nan.sum(dtype=torch.int64).reshape(1)
        spike_cnt = qacc_spike.sum(dtype=torch.int64).reshape(1)
        anom_cnt = per_world_anomaly.sum(dtype=torch.int64).reshape(1)

        st["per_world_nj_overflow_count"] += nj_cnt
        st["nonfinite_qacc_count"] += nan_cnt
        st["qacc_spike_count"] += spike_cnt
        st["per_world_anomaly_count"] += anom_cnt
        st["shared_pool_overflow_steps"] += shared_overflow_t.to(torch.int64)

        zero_i64 = torch.zeros(1, dtype=torch.int64, device=dev)
        if self.shared_pool_drop_policy == "bucket":
            n_i64 = torch.full((1,), N, dtype=torch.int64, device=dev)
            step_valid_mask = (~per_world_anomaly) & (~shared_overflow_t.squeeze(0))
            st["shared_pool_dropped_env_steps"] += torch.where(shared_overflow_t, n_i64, zero_i64)
            st["dropped_env_steps"] += torch.where(shared_overflow_t, n_i64, anom_cnt)
        else:
            step_valid_mask = ~per_world_anomaly
            st["shared_pool_dropped_env_steps"] += torch.where(shared_overflow_t, anom_cnt, zero_i64)
            st["dropped_env_steps"] += anom_cnt

        return {
            "capacity_full_t": cap_full_t.squeeze(0),
            "shared_pool_overflow_t": shared_overflow_t.squeeze(0),
            "native_fatal_mask": native_any,
            "per_world_nj_overflow": per_world_nj_overflow,
            "qacc_spike": qacc_spike,
            "has_nan": has_nan,
            "per_world_anomaly": per_world_anomaly,
            "step_valid_mask": step_valid_mask,
        }

    def inspect_step(
        self,
        nacon_used: int,
        naconmax: int,
        per_world_nefc: torch.Tensor,                      # [N]
        njmax: int,
        qacc: torch.Tensor,                                # [N, nv] (MUST be real d.qacc, never qvel!)
        max_penetration: Optional[torch.Tensor] = None,    # [N] or None if unmeasured
        foot_slip_speed: Optional[torch.Tensor] = None,    # [N] or None if unmeasured
        overflow_bits: Optional[torch.Tensor] = None,      # [N] int32 MJWarp 4.1 native d.overflow
        shared_overflow_bits_mask: int = OVERFLOW_SHARED_POOL_MASK,  # BROADPHASE | NARROWPHASE (0xC)
        fatal_overflow_bits_mask: int = OVERFLOW_FATAL_MASK,         # Excludes non-fatal ITERATIONS | LS_ITERATIONS
    ) -> Dict[str, torch.Tensor | bool]:
        """Inspect a single bucket step and return health masks for GAE & reset handling."""
        N = int(per_world_nefc.shape[0])
        dev = per_world_nefc.device
        self.total_control_steps += 1
        self.total_env_steps += N

        pool_ratio = float(nacon_used) / max(1, naconmax)
        nj_ratio = float(per_world_nefc.max().item()) / max(1, njmax) if N > 0 else 0.0
        self.shared_pool_peak_ratio = max(self.shared_pool_peak_ratio, pool_ratio)
        self.per_world_nj_peak_ratio = max(self.per_world_nj_peak_ratio, nj_ratio)

        if max_penetration is not None and max_penetration.numel() > 0:
            pen_val = float(torch.nan_to_num(max_penetration, nan=0.0).max().item())
            self.max_penetration_m = pen_val if self.max_penetration_m is None else max(self.max_penetration_m, pen_val)
        if foot_slip_speed is not None and foot_slip_speed.numel() > 0:
            finite_slip = torch.isfinite(foot_slip_speed)
            if finite_slip.any():
                self._slip_sum += float(foot_slip_speed[finite_slip].sum().item())
                self._slip_count += int(finite_slip.sum().item())

        # Distinguish capacity_full (==) from true overflow (> or native MJWarp 4.1 fatal overflow_bits != 0)
        capacity_full = (nacon_used == naconmax)
        if capacity_full:
            self.capacity_full_steps += 1

        native_any = torch.zeros(N, dtype=torch.bool, device=dev)
        native_shared = False
        if overflow_bits is not None:
            raw_ob = overflow_bits.to(device=dev)
            if raw_ob.ndim == 0:
                raw_val = int(raw_ob.item())
                if raw_val != 0:
                    for bname, bmask in OVERFLOW_BIT_NAMES.items():
                        if raw_val & bmask:
                            self.native_bit_world_counts[bname] += N
                fatal_val = raw_val & int(fatal_overflow_bits_mask)
                native_shared = bool(fatal_val != 0)
                if native_shared:
                    native_any.fill_(True)
            else:
                # Only iterate per-bit when any world actually has a non-zero bit (zero overhead on clean steps)
                any_bit = int(raw_ob.bitwise_or_reduce().item()) if hasattr(raw_ob, "bitwise_or_reduce") else int(raw_ob.max().item() | raw_ob.min().item())
                if any_bit != 0:
                    for bname, bmask in OVERFLOW_BIT_NAMES.items():
                        cnt = int(((raw_ob & bmask) != 0).sum().item())
                        if cnt > 0:
                            self.native_bit_world_counts[bname] += cnt
                ob = raw_ob & int(fatal_overflow_bits_mask)
                native_any = ob != 0
                native_shared = bool(((ob & shared_overflow_bits_mask) != 0).any().item())
            self.native_overflow_events += int(native_any.sum().item())

        shared_overflow = (
            (nacon_used > naconmax)
            or (self.treat_capacity_full_as_overflow and capacity_full)
            or native_shared
        )
        per_world_nj_overflow = (
            (per_world_nefc >= njmax) if self.treat_capacity_full_as_overflow else (per_world_nefc > njmax)
        )
        has_nan = (~torch.isfinite(qacc)).any(dim=-1)
        safe_qacc = torch.nan_to_num(qacc, nan=0.0, posinf=0.0, neginf=0.0)
        qacc_spike = safe_qacc.abs().max(dim=-1).values > self.qacc_limit
        per_world_anomaly = per_world_nj_overflow | has_nan | qacc_spike | native_any

        self.per_world_nj_overflow_count += int(per_world_nj_overflow.sum().item())
        self.nonfinite_qacc_count += int(has_nan.sum().item())
        self.qacc_spike_count += int(qacc_spike.sum().item())
        self.per_world_anomaly_count += int(per_world_anomaly.sum().item())

        if shared_overflow:
            self.shared_pool_overflow_steps += 1
            if self.shared_pool_drop_policy == "bucket":
                self.shared_pool_dropped_env_steps += N
                self.dropped_env_steps += N
                step_valid_mask = torch.zeros(N, dtype=torch.bool, device=dev)
            else:
                # Strong control: drop ONLY worlds explicitly flagged by native bits / per-world anomalies
                dropped = int(per_world_anomaly.sum().item())
                self.shared_pool_dropped_env_steps += dropped
                self.dropped_env_steps += dropped
                step_valid_mask = ~per_world_anomaly
        else:
            step_valid_mask = ~per_world_anomaly
            self.dropped_env_steps += int(per_world_anomaly.sum().item())

        return {
            "capacity_full": capacity_full,
            "shared_pool_overflow": shared_overflow,
            "native_fatal_mask": native_any,
            "per_world_nj_overflow": per_world_nj_overflow,
            "qacc_spike": qacc_spike,
            "has_nan": has_nan,
            "per_world_anomaly": per_world_anomaly,
            "step_valid_mask": step_valid_mask,
        }

    def summarize_iteration(self) -> ContactHealthReport:
        self.flush_gpu_stats()
        drop_rate = self.dropped_env_steps / max(1, self.total_env_steps)
        mean_slip: Optional[float] = (self._slip_sum / self._slip_count) if self._slip_count > 0 else None
        needs_upgrade = (
            self.shared_pool_overflow_steps > 0
            or self.native_overflow_events > 0
            or self.shared_pool_peak_ratio >= self.upgrade_fill_threshold
            or self.per_world_nj_peak_ratio >= self.upgrade_fill_threshold
        )
        return ContactHealthReport(
            shared_pool_peak_ratio=self.shared_pool_peak_ratio,
            shared_pool_overflow_steps=self.shared_pool_overflow_steps,
            capacity_full_steps=self.capacity_full_steps,
            per_world_nj_peak_ratio=self.per_world_nj_peak_ratio,
            per_world_anomaly_count=self.per_world_anomaly_count,
            native_overflow_events=self.native_overflow_events,
            max_penetration_m=self.max_penetration_m,
            mean_foot_slip_mps=mean_slip,
            sample_drop_rate=drop_rate,
            needs_capacity_upgrade=needs_upgrade,
            drop_rate_alarm=drop_rate > self.drop_rate_alarm_threshold,
            total_control_steps=self.total_control_steps,
            total_env_steps=self.total_env_steps,
            dropped_env_steps=self.dropped_env_steps,
            shared_pool_dropped_env_steps=self.shared_pool_dropped_env_steps,
            per_world_nj_overflow_count=self.per_world_nj_overflow_count,
            qacc_spike_count=self.qacc_spike_count,
            nonfinite_qacc_count=self.nonfinite_qacc_count,
            native_bit_world_counts=dict(self.native_bit_world_counts),
        )


class GAEOverflowGuard:
    """Computes exact 4-state GAE advantages across normal, terminated, timeout, and invalid steps.

    Uses ``torch.where`` everywhere so NaN rewards/values on invalid or terminated rows can NEVER
    leak backward via ``NaN * 0 == NaN``.
    """

    @staticmethod
    def compute_gae(
        rewards: torch.Tensor,                        # [T, N]
        values: torch.Tensor,                         # [T, N]
        next_values: torch.Tensor,                    # [T, N] V(s_{t+1}) of post-step state (or next ep if done)
        terminated: torch.Tensor,                     # [T, N] bool -> true task failure (no bootstrap)
        truncated: torch.Tensor,                      # [T, N] bool -> time-limit truncation
        step_valid_mask: torch.Tensor,                # [T, N] bool -> False on overflow/NaN (no bootstrap, excluded)
        gamma: float = 0.99,
        lam: float = 0.95,
        final_values: Optional[torch.Tensor] = None,  # [T, N] V(final_critic_obs) before reset (defaults to next_values)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (advantages, returns, loss_mask) with zero leakage from invalid or NaN steps."""
        T, N = rewards.shape
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)
        loss_mask = torch.zeros((T, N), dtype=torch.bool, device=rewards.device)
        last_gae = torch.zeros(N, dtype=rewards.dtype, device=rewards.device)
        zero_n = torch.zeros(N, dtype=rewards.dtype, device=rewards.device)

        fin_vals = next_values if final_values is None else final_values

        for t in reversed(range(T)):
            term_t = terminated[t].bool()
            trunc_t = truncated[t].bool()
            raw_valid = step_valid_mask[t].bool()

            # Pure timeout uses V(final_critic_obs); normal step uses V(s_{t+1}); terminated/invalid use 0
            timeout_t = trunc_t & (~term_t)
            v_next_sel = torch.where(timeout_t, fin_vals[t], next_values[t])

            # Ensure all quantities actually consumed by a valid step are finite!
            need_boot = ~term_t
            boot_ok = (~need_boot) | torch.isfinite(v_next_sel)
            valid_t = raw_valid & torch.isfinite(rewards[t]) & torch.isfinite(values[t]) & boot_ok

            safe_rew = torch.where(valid_t, rewards[t], zero_n)
            safe_val = torch.where(valid_t, values[t], zero_n)
            v_boot = torch.where(valid_t & need_boot, v_next_sel, zero_n)

            delta = torch.where(valid_t, safe_rew + gamma * v_boot - safe_val, zero_n)
            cont_t = valid_t & (~(term_t | trunc_t))
            gae_t = torch.where(valid_t, delta + gamma * lam * torch.where(cont_t, last_gae, zero_n), zero_n)

            advantages[t] = gae_t
            returns[t] = torch.where(valid_t, gae_t + safe_val, zero_n)
            loss_mask[t] = valid_t
            last_gae = gae_t

        return advantages, returns, loss_mask
