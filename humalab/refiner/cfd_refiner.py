"""Short-Horizon Straight-Through CFD Local Residual Refiner.

Uses exact target hard forward physics + bounded pre-contact CFD surrogate backward gradients,
strictly guarded by a trust-region line search and target forward acceptance gate.
"""

from __future__ import annotations

import time
from typing import Callable, Tuple

import torch

from .zero_order import RefinerMetrics


class ShortHorizonCFDRefiner:
    """Gradient-based short-horizon local optimizer using Straight-Through CFD backward hooks.

    Uses Adam-style diagonal preconditioning (crucial when vertical contact stiffness gradients
    are orders of magnitude larger than lateral positioning gradients) paired with a mandatory
    target hard-physics forward acceptance gate.
    """

    def __init__(
        self,
        lr: float = 0.12,
        num_iters: int = 16,
        grad_clip_norm: float = 10.0,
        action_residual_clip: float = 0.4,
        beta1: float = 0.7,
        beta2: float = 0.9,
        backtrack_factors: Tuple[float, ...] = (1.0, 0.3, 0.1, 0.03, 0.01),
    ) -> None:
        self.lr = lr
        self.num_iters = num_iters
        self.grad_clip_norm = grad_clip_norm
        self.action_residual_clip = action_residual_clip
        self.beta1 = beta1
        self.beta2 = beta2
        self.backtrack_factors = backtrack_factors

    def refine(
        self,
        nominal_actions: torch.Tensor,  # [H, nu]
        diff_rollout_fn: Callable[[torch.Tensor], torch.Tensor],
        verify_rollout_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, RefinerMetrics]:
        """Optimize residual actions using CFD backward gradients + hard-physics forward verification."""
        t0 = time.perf_counter()
        with torch.no_grad():
            base_costs, base_valid = verify_rollout_fn(nominal_actions.unsqueeze(0))
            base_ok = bool(base_valid[0].item()) and bool(torch.isfinite(base_costs[0]).item())
            baseline_cost = float(base_costs[0].item()) if base_ok else float("inf")

        best_actions = nominal_actions.detach().clone()
        best_cost = baseline_cost
        accepted = 0
        total_evals = 1
        trust_lr = self.lr

        m = torch.zeros_like(best_actions)
        v = torch.zeros_like(best_actions)

        for step_idx in range(1, self.num_iters + 1):
            act_var = best_actions.detach().clone().requires_grad_(True)
            cost = diff_rollout_fn(act_var)
            cost.backward()
            total_evals += 1

            grad = act_var.grad
            if grad is None or torch.isnan(grad).any() or torch.isinf(grad).any():
                break

            g_norm = float(grad.norm().item())
            if g_norm < 1e-8:
                break
            if g_norm > self.grad_clip_norm:
                grad = grad * (self.grad_clip_norm / g_norm)

            # Adaptive momentum restart across non-smooth contact-mode switches
            if float((m * grad).sum().item()) < 0.0:
                m.zero_()
            # Diagonal preconditioning balances stiff contact-normal axes vs lateral axes
            m = self.beta1 * m + (1.0 - self.beta1) * grad
            v = self.beta2 * v + (1.0 - self.beta2) * (grad * grad)
            m_hat = m / (1.0 - self.beta1 ** step_idx)
            v_hat = v / (1.0 - self.beta2 ** step_idx)
            precond_step = m_hat / (torch.sqrt(v_hat) + 1e-6)

            with torch.no_grad():
                cands = torch.stack(
                    [
                        torch.clamp(
                            best_actions - (trust_lr * alpha) * precond_step,
                            min=nominal_actions - self.action_residual_clip,
                            max=nominal_actions + self.action_residual_clip,
                        )
                        for alpha in self.backtrack_factors
                    ],
                    dim=0,
                )
                cand_costs, cand_valid = verify_rollout_fn(cands)
                total_evals += cands.shape[0]
                cand_ok = cand_valid & torch.isfinite(cand_costs)
                masked = torch.where(cand_ok, cand_costs, torch.full_like(cand_costs, float("inf")))
                best_idx = int(torch.argmin(masked).item())
                best_cand_cost = float(masked[best_idx].item())

                if best_cand_cost < best_cost - 1e-6:
                    best_cost = best_cand_cost
                    best_actions = cands[best_idx].clone()
                    accepted += 1
                    trust_lr = min(self.lr * 1.5, max(0.01, trust_lr * self.backtrack_factors[best_idx] * 1.25))
                else:
                    # Reset momentum on contact-wall rejection & shrink trust radius
                    m.zero_()
                    trust_lr *= 0.4
                    if trust_lr < 1e-3:
                        break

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
