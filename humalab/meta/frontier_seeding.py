"""Frontier State-Reset Seeding (Ecological Niche B) powered by Batched-M Physics Forking.

100% transparent to ANY unmodified upper-layer RL framework (rsl-rl-lib, skrl, sb3, etc.):
- Keeps the global scenario/terrain distribution p(tau) 100% STATIONARY (zero EmpiricalNormalization
  shock and zero catastrophic forgetting of flat/easy terrains).
- Uses the Batched-M (M x K = 256) single-graph physics forker solely to discover physics-verified
  critical pre-crossing states on hard scenarios (e.g., h >= 0.10m stairs) where a short local
  action residual overcomes a failure point and continues stably afterward.
- Harvests snapshots at a critical pre-crossing offset (e.g., 6 steps into the winning fork, NOT
  already stably standing past the obstacle) so the actor must still execute the climbing/landing
  maneuver itself (Reverse Curriculum Generation).
- On hard-scenario resets, transparently seeds <= 25% of resets from the ring buffer while keeping
  >= 75% native t=0 starts and 100% native-start hold-out evaluation.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import torch

from .forked_regret import ForkableSimPool, PolicyFn


@dataclass
class FrontierSnapshot:
    """Complete physical & policy-context snapshot for deterministic reset seeding."""

    recipe_id: int
    qpos: torch.Tensor
    qvel: torch.Tensor
    prev_act: torch.Tensor
    step_count: torch.Tensor
    phase_offset: torch.Tensor
    regret_gain: float
    progress_x: float
    born_epoch: int = 0


class FrontierStatePool:
    """GPU bounded FIFO pool storing physics-verified critical frontier states with age-decay & TTL eviction.

    v1.4 Fixes (P1-5 / P1-32 / P1-33):
      - True bounded FIFO ``deque(maxlen=capacity)`` guarantees newest samples are NEVER overwritten on advance_epoch.
      - Supports exact per-recipe sampling via ``sample_for_recipe_ids`` so Frontier seeding NEVER distorts
        the stationary global recipe distribution p(tau).
    """

    def __init__(
        self,
        capacity: int = 64,
        age_half_life: float = 8.0,
        max_age: int = 24,
        device: torch.device | str = "cuda",
    ) -> None:
        if capacity < 1:
            raise ValueError(f"FrontierStatePool capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self.age_half_life = float(age_half_life)
        self.max_age = int(max_age)
        self.device = torch.device(device)
        self._items: Deque[FrontierSnapshot] = deque(maxlen=self.capacity)
        self.epoch: int = 0
        self.total_harvested: int = 0

    def __len__(self) -> int:
        return len(self._items)

    def advance_epoch(self) -> int:
        """Advance harvest epoch and evict stale snapshots older than ``max_age`` while preserving FIFO order."""
        self.epoch += 1
        if self.max_age > 0 and self._items:
            kept = [it for it in self._items if (self.epoch - it.born_epoch) <= self.max_age]
            self._items = deque(kept, maxlen=self.capacity)
        return len(self._items)

    def add(self, snap: FrontierSnapshot) -> None:
        snap.born_epoch = self.epoch
        self._items.append(snap)
        self.total_harvested += 1

    def _sample_from_list(self, candidates: List[FrontierSnapshot], n: int) -> List[FrontierSnapshot]:
        ages = torch.tensor([max(0, self.epoch - c.born_epoch) for c in candidates], dtype=torch.float32)
        weights = torch.pow(0.5, ages / max(1e-3, self.age_half_life))
        probs = weights / weights.sum()
        idx = torch.multinomial(probs, n, replacement=True).tolist()
        return [candidates[i] for i in idx]

    def _stack_chosen(self, chosen: List[FrontierSnapshot]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rids = torch.tensor([c.recipe_id for c in chosen], dtype=torch.long, device=self.device)
        stacked = {
            "qpos": torch.stack([c.qpos for c in chosen], dim=0).to(self.device),
            "qvel": torch.stack([c.qvel for c in chosen], dim=0).to(self.device),
            "prev_act": torch.stack([c.prev_act for c in chosen], dim=0).to(self.device),
            "step_count": torch.stack([c.step_count for c in chosen], dim=0).to(self.device),
            "phase_offset": torch.stack([c.phase_offset for c in chosen], dim=0).to(self.device),
        }
        return rids, stacked

    def sample_batch(self, n: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Sample n frontier snapshots with exponential recency weighting ready for masked reset copy."""
        assert len(self._items) > 0, "Cannot sample from empty FrontierStatePool"
        chosen = self._sample_from_list(list(self._items), n)
        return self._stack_chosen(chosen)

    def sample_for_recipe_ids(
        self, target_recipe_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Sample snapshots strictly matching each requested recipe_id (preserves stationary p(tau)! P1-32).

        Returns ``(matched_local_indices, stacked_states_or_None)``. Unmatched recipes fall back to native t=0 start.
        """
        if not self._items or target_recipe_ids.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=self.device), None
        by_rid: Dict[int, List[FrontierSnapshot]] = {}
        for it in self._items:
            by_rid.setdefault(int(it.recipe_id), []).append(it)
        matched_pos: List[int] = []
        chosen: List[FrontierSnapshot] = []
        for pos, rid_val in enumerate(target_recipe_ids.tolist()):
            cands = by_rid.get(int(rid_val))
            if cands:
                matched_pos.append(pos)
                chosen.append(self._sample_from_list(cands, 1)[0])
        if not chosen:
            return torch.empty(0, dtype=torch.long, device=self.device), None
        _, stacked = self._stack_chosen(chosen)
        return torch.tensor(matched_pos, dtype=torch.long, device=self.device), stacked

    def state_dict(self) -> Dict[str, object]:
        return {
            "epoch": self.epoch,
            "total_harvested": self.total_harvested,
            "items": [
                {
                    "recipe_id": c.recipe_id,
                    "qpos": c.qpos.detach().cpu(),
                    "qvel": c.qvel.detach().cpu(),
                    "prev_act": c.prev_act.detach().cpu(),
                    "step_count": c.step_count.detach().cpu(),
                    "phase_offset": c.phase_offset.detach().cpu(),
                    "regret_gain": c.regret_gain,
                    "progress_x": c.progress_x,
                    "born_epoch": c.born_epoch,
                }
                for c in self._items
            ],
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.epoch = int(state.get("epoch", 0))
        self.total_harvested = int(state.get("total_harvested", 0))
        loaded = [
            FrontierSnapshot(
                recipe_id=int(d["recipe_id"]),
                qpos=d["qpos"].to(self.device),
                qvel=d["qvel"].to(self.device),
                prev_act=d["prev_act"].to(self.device),
                step_count=d["step_count"].to(self.device),
                phase_offset=d["phase_offset"].to(self.device),
                regret_gain=float(d["regret_gain"]),
                progress_x=float(d["progress_x"]),
                born_epoch=int(d["born_epoch"]),
            )
            for d in state.get("items", [])
        ]
        self._items = deque(loaded[-self.capacity :], maxlen=self.capacity)

    def summary(self) -> Dict[str, float]:
        if not self._items:
            return {"pool_size": 0, "total_harvested": self.total_harvested, "mean_x": 0.0, "max_x": 0.0}
        xs = [c.progress_x for c in self._items]
        return {
            "pool_size": len(self._items),
            "total_harvested": self.total_harvested,
            "mean_x": round(sum(xs) / len(xs), 3),
            "max_x": round(max(xs), 3),
        }


class BatchedFrontierStateHarvester:
    """Uses Batched-M (M x K) single-graph physics forking to harvest critical frontier states.

    Zero Critic dependency (pure finite-horizon G_H), zero modifications to upper-layer RL.
    """

    def __init__(
        self,
        K: int = 64,
        cem_iters: int = 2,
        horizon_nom: int = 120,
        horizon_fork: int = 40,
        anchor_lead: int = 14,
        harvest_offset: int = 6,
        min_regret_gain: float = 4.0,
        min_forward_dx: float = 0.08,
        max_seed_step_count: int = 100,
        gamma: float = 0.99,
        num_knots: int = 4,
        cmd_vx: float = 0.60,
        sigma_range: Tuple[float, float] = (0.06, 0.65),
    ) -> None:
        self.K = K
        self.cem_iters = cem_iters
        self.horizon_nom = horizon_nom
        self.horizon_fork = horizon_fork
        self.anchor_lead = anchor_lead
        self.harvest_offset = min(harvest_offset, horizon_fork - 1)
        self.min_regret_gain = min_regret_gain
        self.min_forward_dx = min_forward_dx
        self.max_seed_step_count = max_seed_step_count
        self.gamma = gamma
        self.num_knots = num_knots
        self.cmd_vx = cmd_vx
        self.sigma_range = sigma_range

    @torch.no_grad()
    def harvest_batch(
        self,
        ref_pool: ForkableSimPool,
        policy_fn: PolicyFn,
        recipe_ids: torch.Tensor,
        raw_catalog: Sequence[Tuple[float, ...]],
        frontier_pool: FrontierStatePool,
        device: torch.device | str = "cuda",
    ) -> Dict[str, float]:
        """Search M hard recipes in ONE Batched-M CUDA Graph and add verified critical states to frontier_pool."""
        dev = torch.device(device)
        frontier_pool.advance_epoch()
        M = int(recipe_ids.numel())
        K = self.K
        H = self.horizon_fork
        nu = ref_pool.nu
        assert ref_pool.nworld == M * K, f"Expected batched ref_pool.nworld={M * K}, got {ref_pool.nworld}"

        recipes = [raw_catalog[int(recipe_ids[i].item())] for i in range(M)]
        nom_world_ids = [m * K for m in range(M)]
        nom_idx_t = torch.tensor(nom_world_ids, dtype=torch.long, device=dev)

        t_grid = torch.linspace(0.0, float(self.num_knots - 1), H, device=dev)
        k0_idx = torch.clamp(torch.floor(t_grid).long(), 0, self.num_knots - 2)
        k1_idx = k0_idx + 1
        alpha = (t_grid - k0_idx.float()).view(H, 1, 1, 1)
        gammas = self.gamma ** torch.arange(H, dtype=torch.float32, device=dev)

        base_sigmas = torch.logspace(
            math.log10(self.sigma_range[0]),
            math.log10(self.sigma_range[1]),
            K,
            device=dev,
        )
        base_sigmas[0] = 0.0

        # 1. Simultaneous nominal rollout for all M hard recipes
        obs, cobs = ref_pool.reset_batched_recipes(recipes, repeats_per_recipe=K, cmd_vx=self.cmd_vx)
        snaps_by_m: List[List[Dict[str, torch.Tensor]]] = [[] for _ in range(M)]
        nom_rews_by_m: List[List[float]] = [[] for _ in range(M)]
        fail_step_m = [-1] * M
        active_m = [True] * M

        for t in range(self.horizon_nom):
            if not any(active_m):
                break
            batch_snaps = ref_pool.snapshot_worlds(nom_world_ids)
            for m in range(M):
                if active_m[m]:
                    snaps_by_m[m].append(batch_snaps[m])

            act = policy_fn(obs, cobs)
            obs, cobs, rew, term, valid = ref_pool.step_and_eval(act)
            packed = torch.stack(
                [rew[nom_idx_t], term[nom_idx_t].float(), valid[nom_idx_t].float()], dim=0
            ).cpu().tolist()
            r_list, t_list, v_list = packed
            for m in range(M):
                if not active_m[m]:
                    continue
                is_valid = v_list[m] > 0.5
                nom_rews_by_m[m].append(float(r_list[m]) if is_valid else 0.0)
                if (t_list[m] > 0.5) or (not is_valid):
                    fail_step_m[m] = t
                    active_m[m] = False

        # 2. Pick critical failure-approach anchor for each recipe m
        anchor_snaps: List[Dict[str, torch.Tensor]] = []
        anchor_x: List[float] = []
        for m in range(M):
            if fail_step_m[m] >= 0:
                anchor_t = max(0, fail_step_m[m] - self.anchor_lead)
            else:
                # Survived nominal horizon -> fork at weakest H-step window (still hard transition!)
                T_len = len(nom_rews_by_m[m])
                anchor_t = 0
                if T_len > H:
                    best_low = float("inf")
                    stride = max(1, (T_len - H) // 6)
                    for st in range(0, T_len - H + 1, stride):
                        g_win = sum((self.gamma ** j) * nom_rews_by_m[m][st + j] for j in range(H))
                        if g_win < best_low:
                            best_low = g_win
                            anchor_t = st
            snap = snaps_by_m[m][anchor_t]
            anchor_snaps.append(snap)
            anchor_x.append(float(snap["qpos"][0].item()) if snap["qpos"].numel() > 0 else 0.0)

        # 3. Simultaneous M x K CEM search; capture critical pre-crossing state on final round!
        knots_mean = torch.zeros((M, self.num_knots, nu), device=dev)
        sigmas = base_sigmas.unsqueeze(0).expand(M, K).clone()
        elite_k = min(8, max(2, K // 8))

        harvested_now = 0
        mean_regret = 0.0
        cand_offset_qpos = None
        cand_offset_qvel = None
        cand_offset_prev_act = None
        cand_offset_step = None
        cand_offset_phase = None

        for cem_round in range(self.cem_iters):
            knot_noise = torch.randn((M, K, self.num_knots, nu), device=dev) * sigmas.view(M, K, 1, 1)
            knot_noise[:, 0].zero_()
            knots = knots_mean.unsqueeze(1) + knot_noise
            knots[:, 0].zero_()

            obs_f, cobs_f = ref_pool.broadcast_batched_snapshots(anchor_snaps, repeats_per_recipe=K)
            alive = torch.ones((M, K), dtype=torch.bool, device=dev)
            g_accum = torch.zeros((M, K), dtype=torch.float32, device=dev)
            is_last = cem_round == (self.cem_iters - 1)

            for t in range(H):
                if is_last and t == self.harvest_offset:
                    # Capture ALL M*K candidate states right at the critical pre-crossing offset!
                    cand_offset_qpos = ref_pool.qpos.clone()
                    cand_offset_qvel = ref_pool.qvel.clone()
                    cand_offset_prev_act = ref_pool.prev_act.clone()
                    cand_offset_step = ref_pool.step_count.clone()
                    cand_offset_phase = ref_pool.phase_offset.clone()

                eps_t = (1.0 - alpha[t]) * knots[:, :, k0_idx[t], :] + alpha[t] * knots[:, :, k1_idx[t], :]
                act_nom = policy_fn(obs_f, cobs_f)
                act_mk = act_nom + eps_t.reshape(M * K, nu)
                obs_f, cobs_f, rew_f, term_f, valid_f = ref_pool.step_and_eval(act_mk)
                rew_mk = rew_f.view(M, K)
                term_mk = term_f.view(M, K)
                valid_mk = valid_f.view(M, K)
                step_ok = alive & valid_mk
                g_accum = g_accum + gammas[t] * torch.where(step_ok, rew_mk, torch.zeros_like(rew_mk))
                alive = step_ok & (~term_mk)

            reg_vec = torch.clamp(g_accum.max(dim=1).values - g_accum[:, 0], min=0.0)
            mean_regret = float(reg_vec.mean().item())

            if is_last and cand_offset_qpos is not None:
                # Filter & harvest strictly verified critical frontier snapshots!
                end_x = ref_pool.qpos[:, 0].view(M, K)
                for m in range(M):
                    # Mask out non-surviving trajectories when picking harvest winner
                    scores_m = torch.where(alive[m], g_accum[m], torch.full_like(g_accum[m], -1e9))
                    best_k = int(torch.argmax(scores_m).item())
                    if best_k == 0 or (not bool(alive[m, best_k].item())):
                        continue
                    reg_gain = float((g_accum[m, best_k] - g_accum[m, 0]).item())
                    dx = float(end_x[m, best_k].item()) - anchor_x[m]
                    if reg_gain < self.min_regret_gain or dx < self.min_forward_dx:
                        continue

                    wid = m * K + best_k
                    s_step = torch.clamp(cand_offset_step[wid], max=self.max_seed_step_count)
                    snap_x = float(cand_offset_qpos[wid, 0].item())
                    frontier_pool.add(
                        FrontierSnapshot(
                            recipe_id=int(recipe_ids[m].item()),
                            qpos=cand_offset_qpos[wid].clone(),
                            qvel=cand_offset_qvel[wid].clone(),
                            prev_act=cand_offset_prev_act[wid].clone(),
                            step_count=s_step.clone(),
                            phase_offset=cand_offset_phase[wid].clone(),
                            regret_gain=reg_gain,
                            progress_x=snap_x,
                        )
                    )
                    harvested_now += 1
            else:
                elite_idx = torch.topk(g_accum, k=elite_k, dim=1).indices
                gather_idx = elite_idx.view(M, elite_k, 1, 1).expand(M, elite_k, self.num_knots, nu)
                elites = torch.gather(knots, dim=1, index=gather_idx)
                knots_mean = elites.mean(dim=1)
                elite_std = elites.std(dim=1).mean(dim=(1, 2)).clamp(min=0.05, max=0.50)
                sigmas = (elite_std.unsqueeze(1) * 1.1).expand(M, K).clone()
                sigmas[:, 0] = 0.0

        stats = frontier_pool.summary()
        stats["harvested_now"] = harvested_now
        stats["mean_regret"] = round(mean_regret, 2)
        return stats
