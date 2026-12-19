"""Forked Parallel Zero-Order (Randomized Smoothing) Local Residual Refiner.

Operates strictly on target hard forward physics (zero AD required, directly compatible
with MuJoCo Warp parallel worlds) with a mandatory forward acceptance gate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Tuple

import torch


@dataclass
class RefinerMetrics:
    """Standardized audit metrics for comparing local contact-rich optimizers."""

    baseline_cost: float
    refined_cost: float
    improved: bool
    cost_reduction: float
    accepted_steps: int
    total_steps: int
    wall_ms: float
    num_forward_evals: int

    @property
    def accept_rate(self) -> float:
        return self.accepted_steps / max(1, self.total_steps)


class ForkedZeroOrderRefiner:
    """Antithetic Randomized Smoothing + Elite Residual Refiner over forked parallel worlds."""

    def __init__(
        self,
        num_pairs: int = 32,
        sigma: float = 0.08,
        step_size: float = 0.25,
        num_iters: int = 4,
        action_residual_clip: float = 0.4,
        seed: int = 0,
    ) -> None:
        self.num_pairs = num_pairs
        self.sigma = sigma
        self.step_size = step_size
        self.num_iters = num_iters
        self.action_residual_clip = action_residual_clip
        self.seed = seed

    @torch.no_grad()
    def refine(
        self,
        nominal_actions: torch.Tensor,  # [H, nu]
        batch_rollout_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, RefinerMetrics]:
        """Optimize action residual around `nominal_actions` via parallel antithetic rollouts.

        Args:
            nominal_actions: [H, nu] nominal sequence from PPO policy.
            batch_rollout_fn: takes [B, H, nu] -> returns (costs [B], valid_mask [B] bool)
                              evaluated strictly under target hard forward physics.
        """
        t0 = time.perf_counter()
        device = nominal_actions.device
        H, nu = nominal_actions.shape
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        # Evaluate nominal baseline under target hard physics (check baseline validity & finiteness! N24)
        base_costs, base_valid = batch_rollout_fn(nominal_actions.unsqueeze(0))
        base_ok = bool(base_valid[0].item()) and bool(torch.isfinite(base_costs[0]).item())
        baseline_cost = float(base_costs[0].item()) if base_ok else float("inf")

        best_actions = nominal_actions.clone()
        best_cost = baseline_cost
        accepted = 0
        total_evals = 1
        cur_sigma = self.sigma

        for _ in range(self.num_iters):
            eps = torch.randn((self.num_pairs, H, nu), generator=gen).to(device)
            pos = torch.clamp(
                best_actions.unsqueeze(0) + cur_sigma * eps,
                min=nominal_actions.unsqueeze(0) - self.action_residual_clip,
                max=nominal_actions.unsqueeze(0) + self.action_residual_clip,
            )
            neg = torch.clamp(
                best_actions.unsqueeze(0) - cur_sigma * eps,
                min=nominal_actions.unsqueeze(0) - self.action_residual_clip,
                max=nominal_actions.unsqueeze(0) + self.action_residual_clip,
            )
            cands = torch.cat([pos, neg], dim=0)  # [2*M, H, nu]
            costs, valid = batch_rollout_fn(cands)
            total_evals += cands.shape[0]

            c_pos, c_neg = costs[: self.num_pairs], costs[self.num_pairs :]
            valid_fin = valid & torch.isfinite(costs)
            v_pair = valid_fin[: self.num_pairs] & valid_fin[self.num_pairs :]

            # Antithetic randomized smoothing directional gradient (correction=0 prevents NaN on 1 pair! N24)
            proposals = []
            if v_pair.any():
                diff = (c_pos[v_pair] - c_neg[v_pair])
                diff_std = float(diff.std(correction=0).item()) + 1e-6
                norm_diff = diff / diff_std
                grad_rs = (norm_diff[:, None, None] * eps[v_pair]).mean(dim=0) / (2.0 * cur_sigma)
                grad_norm = float(grad_rs.norm().item()) + 1e-6
                step_cand = torch.clamp(
                    best_actions - self.step_size * (grad_rs / max(1.0, grad_norm)),
                    min=nominal_actions - self.action_residual_clip,
                    max=nominal_actions + self.action_residual_clip,
                )
                proposals.append(step_cand)

            # Also include best valid elite sample directly
            if valid_fin.any():
                masked_costs = torch.where(valid_fin, costs, torch.full_like(costs, float("inf")))
                elite_idx = int(torch.argmin(masked_costs).item())
                proposals.append(cands[elite_idx])

            if proposals:
                prop_batch = torch.stack(proposals, dim=0)
                prop_costs, prop_valid = batch_rollout_fn(prop_batch)
                total_evals += prop_batch.shape[0]
                prop_ok = prop_valid & torch.isfinite(prop_costs)
                prop_masked = torch.where(prop_ok, prop_costs, torch.full_like(prop_costs, float("inf")))
                best_p_idx = int(torch.argmin(prop_masked).item())
                best_p_cost = float(prop_masked[best_p_idx].item())

                # Mandatory target hard-physics acceptance gate
                if best_p_cost < best_cost - 1e-6:
                    best_cost = best_p_cost
                    best_actions = prop_batch[best_p_idx].clone()
                    accepted += 1
                else:
                    cur_sigma *= 0.7  # Shrink smoothing radius when trust region stalls

        wall_ms = (time.perf_counter() - t0) * 1000.0
        metrics = RefinerMetrics(
            baseline_cost=baseline_cost,
            refined_cost=best_cost,
            improved=(best_cost < baseline_cost - 1e-6),
            cost_reduction=baseline_cost - best_cost,
            accepted_steps=accepted,
            total_steps=self.num_iters,
            wall_ms=wall_ms,
            num_forward_evals=total_evals,
        )
        return best_actions, metrics
