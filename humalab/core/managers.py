"""Modular Manager-Based RL API (Observation / Reward / Termination / Command / Event).

Zero-overhead GPU tensor managers inspired by IsaacLab / mjlab, allowing users to compose
arbitrary humanoid, quadruped, or classic-control tasks without touching simulator internals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch


# ---------------------------------------------------------------------------
# Observation Manager (multi-group: policy, critic, amp, etc.)
# ---------------------------------------------------------------------------

@dataclass
class ObservationTermCfg:
    name: str
    func: Callable[[Any], torch.Tensor]
    scale: float = 1.0
    noise_std: float = 0.0
    clip: Optional[Tuple[float, float]] = None
    group: str = "policy"


class ObservationManager:
    """Concatenates modular observation terms per group on GPU with optional noise/clipping."""

    def __init__(self, terms: Sequence[ObservationTermCfg]) -> None:
        self.groups: Dict[str, List[ObservationTermCfg]] = {}
        for t in terms:
            self.groups.setdefault(t.group, []).append(t)
        self._group_dims: Dict[str, int] = {}

    def compute_group(self, env: Any, group: str = "policy", add_noise: bool = True) -> torch.Tensor:
        if group not in self.groups:
            raise KeyError(f"Observation group '{group}' not found (available: {list(self.groups)})")
        parts: List[torch.Tensor] = []
        for term in self.groups[group]:
            val = term.func(env)
            if val.ndim == 1:
                val = val.unsqueeze(-1)
            if term.scale != 1.0:
                val = val * term.scale
            if add_noise and term.noise_std > 0.0:
                val = val + torch.randn_like(val) * term.noise_std
            if term.clip is not None:
                val = torch.clamp(val, term.clip[0], term.clip[1])
            parts.append(val)
        out = torch.cat(parts, dim=-1)
        self._group_dims[group] = int(out.shape[-1])
        return out

    def compute_all(self, env: Any, add_noise: bool = True) -> Dict[str, torch.Tensor]:
        return {g: self.compute_group(env, g, add_noise=add_noise) for g in self.groups}

    def group_dim(self, group: str) -> int:
        return self._group_dims[group]


# ---------------------------------------------------------------------------
# Reward Manager
# ---------------------------------------------------------------------------

@dataclass
class RewardTermCfg:
    name: str
    func: Callable[[Any], torch.Tensor]
    weight: float = 1.0


class RewardManager:
    """Evaluates weighted reward terms and accumulates per-episode diagnostics on GPU."""

    def __init__(self, terms: Sequence[RewardTermCfg], num_envs: int, device: torch.device) -> None:
        self.terms = list(terms)
        names = [t.name for t in self.terms]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate reward term names are forbidden (N29): {names}")
        self.num_envs = num_envs
        self.device = device
        self._zeros = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.episode_sums: Dict[str, torch.Tensor] = {
            t.name: torch.zeros(num_envs, dtype=torch.float32, device=device) for t in self.terms
        }

    def compute(self, env: Any, dt: float, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        total = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        zeros = self._zeros
        for t in self.terms:
            if t.weight == 0.0:
                continue
            raw = t.func(env)
            if raw.ndim == 2 and raw.shape == (self.num_envs, 1):
                raw = raw.squeeze(-1)
            if raw.shape != (self.num_envs,):
                raise ValueError(f"Reward term '{t.name}' returned shape {tuple(raw.shape)}, expected ({self.num_envs},)")
            val = raw * (t.weight * dt)
            if valid_mask is not None:
                val = torch.where(valid_mask, val, zeros)
            val = torch.where(torch.isfinite(val), val, zeros)
            total = total + val
            self.episode_sums[t.name].add_(val)
        return total

    def reset_all(self) -> None:
        for buf in self.episode_sums.values():
            buf.zero_()

    def reset_envs(self, env_ids: torch.Tensor, sync_log: bool = True) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        if env_ids.numel() == 0:
            return stats
        if sync_log and len(self.episode_sums) > 0:
            names = list(self.episode_sums.keys())
            means = torch.stack([self.episode_sums[n][env_ids].mean() for n in names]).detach().cpu().tolist()
            for name, val in zip(names, means):
                stats[f"rew/{name}"] = float(val)
        for buf in self.episode_sums.values():
            buf[env_ids] = 0.0
        return stats

    def reset_masked(self, done_mask: torch.Tensor) -> None:
        """Branchless GPU masked episode_sums clear (zero sync)."""
        for buf in self.episode_sums.values():
            buf.masked_fill_(done_mask, 0.0)


# ---------------------------------------------------------------------------
# Termination Manager (true failure vs time-out truncation)
# ---------------------------------------------------------------------------

@dataclass
class TerminationTermCfg:
    name: str
    func: Callable[[Any], torch.Tensor]
    time_out: bool = False  # True -> truncated (DO bootstrap), False -> terminated (NO bootstrap)


class TerminationManager:
    """Separates task failure terminations from time-limit truncations."""

    def __init__(self, terms: Sequence[TerminationTermCfg], num_envs: int, device: torch.device) -> None:
        self.terms = list(terms)
        names = [t.name for t in self.terms]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate termination term names are forbidden (N29): {names}")
        self.num_envs = num_envs
        self.device = device
        # Keep per-term counts on GPU to eliminate per-step .item() sync stalls (P1-1)
        self.last_term_counts_t: Dict[str, torch.Tensor] = {}

    @property
    def last_term_counts(self) -> Dict[str, int]:
        return {k: int(v.item()) for k, v in self.last_term_counts_t.items()}

    def compute(self, env: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for t in self.terms:
            flag = t.func(env)
            if flag.ndim == 2 and flag.shape == (self.num_envs, 1):
                flag = flag.squeeze(-1)
            if flag.shape != (self.num_envs,):
                raise ValueError(f"Termination term '{t.name}' returned shape {tuple(flag.shape)}, expected ({self.num_envs},)")
            flag = flag.bool()
            self.last_term_counts_t[t.name] = flag.sum()
            if t.time_out:
                truncated = truncated | flag
            else:
                terminated = terminated | flag
        return terminated, truncated


# ---------------------------------------------------------------------------
# Command Manager
# ---------------------------------------------------------------------------

class CommandManager:
    """Base command generator managing per-env task goals (e.g. target velocities)."""

    def __init__(self, num_envs: int, command_dim: int, device: torch.device) -> None:
        self.num_envs = num_envs
        self.command_dim = command_dim
        self.device = device
        self.commands = torch.zeros((num_envs, command_dim), dtype=torch.float32, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        pass

    def reset_masked(self, done_mask: torch.Tensor) -> None:
        pass

    def step(self, dt: float) -> None:
        pass


class UniformVelocityCommand(CommandManager):
    """Standard 3D locomotion command generator (vx, vy, yaw_rate) with periodic resampling."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        vx_range: Tuple[float, float] = (0.4, 1.2),
        vy_range: Tuple[float, float] = (-0.3, 0.3),
        yaw_range: Tuple[float, float] = (-0.6, 0.6),
        resample_time_s: float = 4.0,
        standing_prob: float = 0.05,
    ) -> None:
        super().__init__(num_envs, 3, device)
        self.vx_range = vx_range
        self.vy_range = vy_range
        self.yaw_range = yaw_range
        self.resample_time_s = resample_time_s
        self.standing_prob = standing_prob
        self.time_left = torch.zeros(num_envs, dtype=torch.float32, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        u = torch.rand((n, 3), device=self.device)
        vx = self.vx_range[0] + u[:, 0] * (self.vx_range[1] - self.vx_range[0])
        vy = self.vy_range[0] + u[:, 1] * (self.vy_range[1] - self.vy_range[0])
        wz = self.yaw_range[0] + u[:, 2] * (self.yaw_range[1] - self.yaw_range[0])
        cmd = torch.stack([vx, vy, wz], dim=-1)
        if self.standing_prob > 0.0:
            stand = torch.rand(n, device=self.device) < self.standing_prob
            cmd[stand] = 0.0
        self.commands[env_ids] = cmd
        self.time_left[env_ids] = self.resample_time_s

    def reset_masked(self, done_mask: torch.Tensor) -> None:
        """Branchless GPU masked command reset (zero torch.nonzero sync)."""
        u = torch.rand((self.num_envs, 3), device=self.device)
        vx = self.vx_range[0] + u[:, 0] * (self.vx_range[1] - self.vx_range[0])
        vy = self.vy_range[0] + u[:, 1] * (self.vy_range[1] - self.vy_range[0])
        wz = self.yaw_range[0] + u[:, 2] * (self.yaw_range[1] - self.yaw_range[0])
        cmd = torch.stack([vx, vy, wz], dim=-1)
        if self.standing_prob > 0.0:
            stand = torch.rand(self.num_envs, device=self.device) < self.standing_prob
            cmd = torch.where(stand.unsqueeze(-1), torch.zeros_like(cmd), cmd)
        self.commands = torch.where(done_mask.unsqueeze(-1), cmd, self.commands)
        self.time_left = torch.where(done_mask, torch.full_like(self.time_left, self.resample_time_s), self.time_left)

    def step(self, dt: float) -> None:
        self.time_left -= dt
        if self.device.type == "cuda":
            # Branchless GPU resample: eliminates per-step torch.nonzero() host sync!
            due_mask = self.time_left <= 0.0
            u = torch.rand((self.num_envs, 3), device=self.device)
            vx = self.vx_range[0] + u[:, 0] * (self.vx_range[1] - self.vx_range[0])
            vy = self.vy_range[0] + u[:, 1] * (self.vy_range[1] - self.vy_range[0])
            wz = self.yaw_range[0] + u[:, 2] * (self.yaw_range[1] - self.yaw_range[0])
            cmd = torch.stack([vx, vy, wz], dim=-1)
            if self.standing_prob > 0.0:
                stand = torch.rand(self.num_envs, device=self.device) < self.standing_prob
                cmd = torch.where(stand.unsqueeze(-1), torch.zeros_like(cmd), cmd)
            self.commands = torch.where(due_mask.unsqueeze(-1), cmd, self.commands)
            self.time_left = torch.where(due_mask, torch.full_like(self.time_left, self.resample_time_s), self.time_left)
            return
        due = torch.nonzero(self.time_left <= 0.0, as_tuple=False).squeeze(-1)
        if due.numel() > 0:
            self.reset(due)


# ---------------------------------------------------------------------------
# Event Manager (Domain Randomization, Push Perturbations, Slot Rebinding)
# ---------------------------------------------------------------------------

@dataclass
class EventTermCfg:
    name: str
    mode: Literal["startup", "reset", "interval"]
    func: Callable[[Any, Optional[torch.Tensor]], None]
    interval_s: float = 5.0


class EventManager:
    """Dispatches startup, per-reset, and periodic-interval randomization/perturbation hooks."""

    def __init__(self, terms: Sequence[EventTermCfg], num_envs: int, device: torch.device) -> None:
        self.terms = list(terms)
        names = [t.name for t in self.terms]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate event term names are forbidden (N29): {names}")
        self.num_envs = num_envs
        self.device = device
        self._timers: Dict[str, torch.Tensor] = {}
        for t in self.terms:
            if t.mode == "interval":
                # Stagger initial timers across envs to avoid synchronized spikes
                self._timers[t.name] = torch.rand(num_envs, device=device) * t.interval_s

    def apply_startup(self, env: Any) -> None:
        for t in self.terms:
            if t.mode == "startup":
                t.func(env, None)

    def apply_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        for t in self.terms:
            if t.mode == "reset":
                t.func(env, env_ids)
            elif t.mode == "interval":
                self._timers[t.name][env_ids] = (
                    0.5 + 0.5 * torch.rand(env_ids.numel(), device=self.device)
                ) * t.interval_s

    def apply_interval(self, env: Any, dt: float) -> None:
        for t in self.terms:
            if t.mode != "interval":
                continue
            timer = self._timers[t.name]
            timer -= dt
            due = torch.nonzero(timer <= 0.0, as_tuple=False).squeeze(-1)
            if due.numel() > 0:
                t.func(env, due)
                timer[due] = t.interval_s
