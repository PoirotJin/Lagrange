"""Lagrange 2.0 Elastic World Runtime (EWR):
  1. `TransactionalOverflowRescue`: Slim P95 contact pool + tiny chunked high-capacity
     Rescue Pool that transactionally rolls back and replays ONLY overflowed worlds
     in the same control step — preserving R_oracle accuracy at slim-pool VRAM!
  2. `ComputeValueScheduler`: Dynamic curriculum router over pre-captured elastic
     topology pools weighting each topology by `LP_k / (GPU_cost_k ^ alpha)` with
     an exploration floor `p_min`, maximizing learning progress per GPU wall-clock second.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


class TransactionalOverflowRescue:
    """Zero-drop transactional rollback-and-replay wrapper over a slim `HumaLabManagerEnv`
    and a small high-capacity rescue `HumaLabManagerEnv` (`n_chunk` worlds).
    """

    def __init__(self, main_env: Any, rescue_env: Any) -> None:
        self.main_env = main_env
        self.rescue_env = rescue_env
        self.n_chunk = int(rescue_env.num_envs)
        self.device = main_env.device
        self._snap_qpos = torch.empty_like(main_env._qpos_t)
        self._snap_qvel = torch.empty_like(main_env._qvel_t)
        self._aux_state_attrs: Tuple[str, ...] = (
            "episode_length_buf",
            "_last_action",
            "commands",
            "_step_count",
        )
        self._snap_aux: Dict[str, torch.Tensor] = {}
        for attr in self._aux_state_attrs:
            m_buf = getattr(main_env, attr, None)
            r_buf = getattr(rescue_env, attr, None)
            if (
                isinstance(m_buf, torch.Tensor)
                and isinstance(r_buf, torch.Tensor)
                and m_buf.shape[0] == main_env.num_envs
                and r_buf.shape[0] == rescue_env.num_envs
                and m_buf.shape[1:] == r_buf.shape[1:]
            ):
                self._snap_aux[attr] = torch.empty_like(m_buf)
        self._act_chunk = torch.zeros((self.n_chunk, rescue_env.num_actions), dtype=torch.float32, device=self.device)
        self.total_env_steps: int = 0
        self.raw_overflow_worlds: int = 0
        self.rescued_worlds: int = 0
        self.rescue_rounds: int = 0

    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Execute one transactional control step: snapshot -> main step -> chunked rescue of spilled worlds."""
        self._snap_qpos.copy_(self.main_env._qpos_t)
        self._snap_qvel.copy_(self.main_env._qvel_t)
        for attr, snap_buf in self._snap_aux.items():
            snap_buf.copy_(getattr(self.main_env, attr))

        obs, rew, term, trunc, extras = self.main_env.step(actions)
        self.total_env_steps += int(self.main_env.num_envs)

        valid_mask = extras.get("step_valid_mask")
        if valid_mask is None:
            return obs, rew, term, trunc, extras

        step_res = extras.get("step_result")
        ovf_mask = getattr(step_res, "overflow_mask", None) if step_res is not None else extras.get("overflow_mask")
        if isinstance(ovf_mask, torch.Tensor) and ovf_mask.shape == valid_mask.shape:
            spilled_mask = (~valid_mask) & ovf_mask.bool()
        else:
            spilled_mask = ~valid_mask

        spilled_ids = spilled_mask.nonzero(as_tuple=False).flatten()
        n_sp = int(spilled_ids.numel())
        if n_sp == 0:
            return obs, rew, term, trunc, extras

        self.raw_overflow_worlds += n_sp
        new_valid = valid_mask.clone()
        new_rew = rew.clone()
        new_term = term.clone()
        new_trunc = trunc.clone()
        new_obs = obs.clone()

        extras = dict(extras)
        new_obs_dict: Optional[Dict[str, Any]] = None
        if isinstance(extras.get("observations"), dict):
            new_obs_dict = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in extras["observations"].items()
            }
            extras["observations"] = new_obs_dict
        for key in ("critic_obs", "final_obs", "final_critic_obs"):
            if isinstance(extras.get(key), torch.Tensor):
                extras[key] = extras[key].clone()

        rescued_this_step = 0
        for off in range(0, n_sp, self.n_chunk):
            chunk_ids = spilled_ids[off : off + self.n_chunk]
            m = int(chunk_ids.numel())
            self.rescue_rounds += 1
            self.rescue_env._qpos_t[:m].copy_(self._snap_qpos.index_select(0, chunk_ids))
            self.rescue_env._qvel_t[:m].copy_(self._snap_qvel.index_select(0, chunk_ids))
            for attr, snap_buf in self._snap_aux.items():
                getattr(self.rescue_env, attr)[:m].copy_(snap_buf.index_select(0, chunk_ids))
            if getattr(self.rescue_env, "_qacc_warmstart_t", None) is not None:
                self.rescue_env._qacc_warmstart_t[:m].zero_()
            if getattr(self.rescue_env, "_overflow_t", None) is not None:
                self.rescue_env._overflow_t[:m].zero_()

            self._act_chunk.zero_()
            self._act_chunk[:m].copy_(actions.index_select(0, chunk_ids))
            r_obs, r_rew, r_term, r_trunc, r_ex = self.rescue_env.step(self._act_chunk)
            ok_r = r_ex["step_valid_mask"][:m]
            good_local = ok_r.nonzero(as_tuple=False).flatten()
            if good_local.numel() > 0:
                n_good = int(good_local.numel())
                self.rescued_worlds += n_good
                rescued_this_step += n_good
                main_ids = chunk_ids.index_select(0, good_local)
                # Commit rescued states in-place via index_copy_ / index_fill_ (advanced-index .copy_() mutates a copy!)
                self.main_env._qpos_t.index_copy_(0, main_ids, self.rescue_env._qpos_t.index_select(0, good_local))
                self.main_env._qvel_t.index_copy_(0, main_ids, self.rescue_env._qvel_t.index_select(0, good_local))
                for attr in self._snap_aux:
                    getattr(self.main_env, attr).index_copy_(
                        0, main_ids, getattr(self.rescue_env, attr).index_select(0, good_local)
                    )
                if getattr(self.main_env, "_overflow_t", None) is not None:
                    self.main_env._overflow_t.index_fill_(0, main_ids, 0)
                new_obs.index_copy_(0, main_ids, r_obs.index_select(0, good_local))
                new_rew.index_copy_(0, main_ids, r_rew.index_select(0, good_local))
                new_term.index_copy_(0, main_ids, r_term.index_select(0, good_local))
                new_trunc.index_copy_(0, main_ids, r_trunc.index_select(0, good_local))
                new_valid.index_fill_(0, main_ids, True)

                if new_obs_dict is not None and isinstance(r_ex.get("observations"), dict):
                    for k, v in new_obs_dict.items():
                        rv = r_ex["observations"].get(k)
                        if (
                            isinstance(v, torch.Tensor)
                            and isinstance(rv, torch.Tensor)
                            and v.shape[0] == self.main_env.num_envs
                            and rv.shape[1:] == v.shape[1:]
                        ):
                            v.index_copy_(0, main_ids, rv.index_select(0, good_local))
                for key in ("critic_obs", "final_obs", "final_critic_obs"):
                    mv = extras.get(key)
                    rv = r_ex.get(key)
                    if (
                        isinstance(mv, torch.Tensor)
                        and isinstance(rv, torch.Tensor)
                        and mv.shape[0] == self.main_env.num_envs
                        and rv.shape[1:] == mv.shape[1:]
                    ):
                        mv.index_copy_(0, main_ids, rv.index_select(0, good_local))

        extras["step_valid_mask"] = new_valid
        extras["rescued_count"] = rescued_this_step
        extras["spilled_count"] = n_sp
        if step_res is not None and hasattr(step_res, "valid_mask"):
            try:
                step_res.valid_mask = new_valid
            except Exception:
                pass
        return new_obs, new_rew, new_term, new_trunc, extras

    def stats(self) -> Dict[str, Any]:
        unrescued = max(0, self.raw_overflow_worlds - self.rescued_worlds)
        return {
            "total_env_steps": self.total_env_steps,
            "raw_overflow_worlds": self.raw_overflow_worlds,
            "rescued_worlds": self.rescued_worlds,
            "rescue_rounds": self.rescue_rounds,
            "rescue_success_pct": round(100.0 * self.rescued_worlds / max(1, self.raw_overflow_worlds), 2)
            if self.raw_overflow_worlds > 0
            else 100.0,
            "effective_drop_pct": round(100.0 * unrescued / max(1, self.total_env_steps), 5),
        }


@dataclass
class ComputeValueSchedulerCfg:
    """Configuration for Lagrange 2.0 Compute-Value Curriculum (`LP_k / cost_k^alpha`)."""

    mode: str = "ewr_cv"  # "static" | "lp_only" | "cost_only" | "ewr_cv"
    cost_exponent: float = 0.65
    min_prob_per_topo: float = 0.08
    ema_alpha: float = 0.15
    lp_alpha: float = 0.25
    delta_scale: float = 20.0
    seed: int = 42


class ComputeValueScheduler:
    """Tracks per-topology EMA reward, learning progress, and calibrated GPU cost to
    route rollout slots dynamically across pre-captured elastic CUDA-Graph pools.
    """

    def __init__(
        self,
        topo_names: Sequence[str],
        cost_ms: Dict[str, float],
        static_probs: Optional[Dict[str, float]] = None,
        cfg: Optional[ComputeValueSchedulerCfg] = None,
    ) -> None:
        self.topo_names: List[str] = list(topo_names)
        self.cost_ms: Dict[str, float] = {k: float(max(1e-3, cost_ms[k])) for k in self.topo_names}
        self.cfg = cfg or ComputeValueSchedulerCfg()
        if static_probs is not None:
            self.static_probs = {k: float(static_probs[k]) for k in self.topo_names}
        else:
            u = 1.0 / max(1, len(self.topo_names))
            self.static_probs = {k: u for k in self.topo_names}
        self.ema_rew: Dict[str, float] = {k: 0.0 for k in self.topo_names}
        self.prev_ema_rew: Dict[str, float] = {k: 0.0 for k in self.topo_names}
        self.lp_est: Dict[str, float] = {k: 1.0 for k in self.topo_names}
        self.visit_counts: Dict[str, int] = {k: 0 for k in self.topo_names}
        self._rng = np.random.default_rng(self.cfg.seed)

    def probabilities(self) -> np.ndarray:
        K = len(self.topo_names)
        floor_tot = min(0.95, self.cfg.min_prob_per_topo * K)
        if self.cfg.mode == "static":
            p = np.array([self.static_probs[k] for k in self.topo_names], dtype=np.float64)
        elif self.cfg.mode == "cost_only":
            inv_c = np.array([1.0 / max(1.0, self.cost_ms[k]) for k in self.topo_names], dtype=np.float64)
            p = (floor_tot / K) + (1.0 - floor_tot) * (inv_c / inv_c.sum())
        elif self.cfg.mode == "lp_only":
            lps = np.array([max(0.05, self.lp_est[k]) for k in self.topo_names], dtype=np.float64)
            p = (floor_tot / K) + (1.0 - floor_tot) * (lps / lps.sum())
        elif self.cfg.mode == "ewr_cv":
            scores = np.array(
                [max(0.05, self.lp_est[k]) / (max(1.0, self.cost_ms[k]) ** self.cfg.cost_exponent) for k in self.topo_names],
                dtype=np.float64,
            )
            p = (floor_tot / K) + (1.0 - floor_tot) * (scores / scores.sum())
        else:
            raise ValueError(f"Unknown mode={self.cfg.mode!r}")
        return p / p.sum()

    def sample_topologies(self, num_slots: int) -> List[str]:
        p = self.probabilities()
        chosen = list(self._rng.choice(self.topo_names, size=num_slots, replace=True, p=p))
        for k in chosen:
            self.visit_counts[k] += 1
        return chosen

    def observe(self, topo: str, mean_reward: float, mean_abs_td_error: float) -> None:
        self.prev_ema_rew[topo] = self.ema_rew[topo]
        a = self.cfg.ema_alpha
        self.ema_rew[topo] = (1.0 - a) * self.ema_rew[topo] + a * float(mean_reward)
        delta_r = abs(self.ema_rew[topo] - self.prev_ema_rew[topo]) * self.cfg.delta_scale
        b = self.cfg.lp_alpha
        self.lp_est[topo] = (1.0 - b) * self.lp_est[topo] + b * (delta_r + float(mean_abs_td_error))
