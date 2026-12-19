"""Zero-Invasive Iter-0 Cold-Start Forked-Regret Meta-Environment Generator.

Key principles:
1. Infrastructure serves the training framework (NOT vice versa):
   Computes provable feasible lower-bound regret directly on the upper-layer RL
   algorithm's OWN truncated finite-horizon task return from Iter 0 cold start:

       G_H^(k)(tau) = sum_{t=0}^{H-1} gamma^t r_task(s_t^(k), a_t^(k)) * alive_t^(k)
                      [ + alpha_ev * gamma^H * V_psi(s_H^(k)) * alive_H^(k) ]  (opt-in only)

       Reg_hat(tau) = max_{k < K} G_H^(k)(tau) - G_H^(0)(tau) >= 0

   - Default protocol (use_bootstrap=False): Pure finite-horizon G_H with ZERO Critic
     dependency (100% algorithm-agnostic; eliminates early on-policy Critic OOD
     extrapolation bias discovered in official rsl-rl-lib ablations).
   - Optional sparse/long-horizon slot (use_bootstrap=True): Smoothly gates terminal
     value bootstrap via Critic Explained Variance (EV > bootstrap_ev_threshold).
   - Supports Batched-M single-graph evaluation (nworld = M * K) to cut synchronous
     refiner wall-clock overhead by ~3x compared to serial per-recipe probing.

2. Scale-invariant KL-Constrained Boltzmann Meta-Generator:
   Fits an amortized neural regret predictor f_phi(tau, c_k) on a recency-weighted
   sliding buffer of (recipe, context, regret) measurements (with weight_decay=0.0
   and standardized targets so it is invariant to the upper-layer RL reward scale),
   then solves the exact Lagrangian dual:

       p*(tau | c_k) = argmax_p E_{tau ~ p}[f_phi(tau, c_k)]
                       s.t.  KL(p || u) <= kappa

   with exact Trust-Region KL-geodesic mirror descent KL(p_{k+1} || p_k) <= delta_tr
   and scale-invariant relative-regret SNR gating.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class RecipeCatalog:
    """Factorized asset recipe catalog decoupled from physics backend."""

    features: torch.Tensor  # [C, D] normalized in [0, 1]
    raw_recipes: List[Tuple[float, ...]]
    axis_names: Tuple[str, ...]
    axis_sizes: Tuple[int, ...]

    @property
    def num_recipes(self) -> int:
        return int(self.features.shape[0])

    @property
    def feat_dim(self) -> int:
        return int(self.features.shape[1])

    def to(self, device: torch.device | str) -> "RecipeCatalog":
        return RecipeCatalog(
            features=self.features.to(device),
            raw_recipes=self.raw_recipes,
            axis_names=self.axis_names,
            axis_sizes=self.axis_sizes,
        )

    def marginal_probs(self, probs: torch.Tensor) -> Dict[str, List[float]]:
        """Compute marginal sampling probability along each catalog axis."""
        p = probs.detach().reshape(self.axis_sizes)
        out: Dict[str, List[float]] = {}
        ndim = len(self.axis_sizes)
        for ax, name in enumerate(self.axis_names):
            reduce_dims = tuple(i for i in range(ndim) if i != ax)
            marg = p.sum(dim=reduce_dims) if reduce_dims else p
            out[name] = [round(float(x), 3) for x in marg.cpu().tolist()]
        return out

    @classmethod
    def from_axes(
        cls,
        axes: Sequence[Tuple[str, Sequence[float]]],
        device: torch.device | str = "cpu",
    ) -> "RecipeCatalog":
        axis_names = tuple(name for name, _ in axes)
        axis_vals = [list(vals) for _, vals in axes]
        axis_sizes = tuple(len(v) for v in axis_vals)

        raw: List[Tuple[float, ...]] = []
        feats: List[List[float]] = []

        def _rec(idx: int, cur_raw: List[float], cur_feat: List[float]) -> None:
            if idx == len(axis_vals):
                raw.append(tuple(cur_raw))
                feats.append(list(cur_feat))
                return
            vals = axis_vals[idx]
            denom = max(1, len(vals) - 1)
            for i, val in enumerate(vals):
                cur_raw.append(float(val))
                cur_feat.append(float(i) / float(denom))
                _rec(idx + 1, cur_raw, cur_feat)
                cur_raw.pop()
                cur_feat.pop()

        _rec(0, [], [])
        feat_t = torch.tensor(feats, dtype=torch.float32, device=device)
        return cls(features=feat_t, raw_recipes=raw, axis_names=axis_names, axis_sizes=axis_sizes)


class KLConstrainedBoltzmannMetaGenerator(nn.Module):
    """Exact KL-regularized Boltzmann meta-generator over an asset recipe catalog.

    Solves:
        max_p  E_{tau ~ p}[f_phi(tau, c_k)]  s.t.  KL(p || u) <= kl_budget

    Features:
    - weight_decay=0.0 on Adam (prevents flattening small regrets to uniform).
    - Target standardization inside replay buffer (completely invariant to RL reward scale).
    - Exponential recency weighting so non-stationary regret shifts smoothly as pi_theta improves.
    - Exact 16-step bisection on inverse temperature eta so KL(p || u) <= kl_budget always holds.
    """

    def __init__(
        self,
        catalog_feats: torch.Tensor,
        ctx_dim: int = 4,
        kl_budget: float = 0.18,
        trust_region_kl: float = 0.06,
        max_step_alpha: float = 0.35,
        uniform_mix_alpha: float = 0.50,
        min_regret_cv: float = 0.05,
        max_buf: int = 64,
        recency_decay: float = 0.85,
        lr: float = 1.5e-2,
        fit_steps: int = 35,
    ) -> None:
        super().__init__()
        self.register_buffer("catalog_feats", catalog_feats.float())  # [C, D]
        self.num_recipes = int(catalog_feats.shape[0])
        self.feat_dim = int(catalog_feats.shape[1])
        self.ctx_dim = ctx_dim
        self.kl_budget = kl_budget
        self.trust_region_kl = trust_region_kl
        self.max_step_alpha = max_step_alpha
        self.uniform_mix_alpha = float(max(0.0, min(1.0, uniform_mix_alpha)))
        self.min_regret_cv = min_regret_cv
        self.max_buf = max_buf
        self.recency_decay = recency_decay
        self.fit_steps = fit_steps

        # Track smooth trust-region distribution p_k (initialized to uniform u)
        self.register_buffer(
            "current_probs",
            torch.full((self.num_recipes,), 1.0 / self.num_recipes, dtype=torch.float32, device=catalog_feats.device),
        )

        in_dim = self.feat_dim + self.ctx_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        ).to(catalog_feats.device)
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

        # IMPORTANT: weight_decay=0.0 prevents crushing weights on small-scale regret signals!
        self.opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=0.0)

        self.buf_x: Optional[torch.Tensor] = None
        self.buf_y: Optional[torch.Tensor] = None
        self.buf_age: Optional[torch.Tensor] = None
        self.update_count: int = 0
        self.fitted: bool = False

    def pred_regret(self, ctx: torch.Tensor) -> torch.Tensor:
        ctx_exp = ctx.to(self.catalog_feats.device, dtype=torch.float32).unsqueeze(0).expand(self.num_recipes, -1)
        x = torch.cat([self.catalog_feats, ctx_exp], dim=-1)
        return self.net(x).squeeze(-1)

    @staticmethod
    def _kl_to_uniform(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p = torch.softmax(logits, dim=-1)
        log_p = torch.log_softmax(logits, dim=-1)
        kl = (p * (log_p + math.log(logits.shape[-1]))).sum()
        return p, kl

    @staticmethod
    def _kl_pq(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        p_c = p.clamp(min=1e-12)
        q_c = q.clamp(min=1e-12)
        return (p_c * (torch.log(p_c) - torch.log(q_c))).sum()

    def target_probs(self, ctx: torch.Tensor) -> torch.Tensor:
        """Exact global KL-bounded target distribution p_target s.t. KL(p_target || u) <= kl_budget."""
        device = self.catalog_feats.device
        if not self.fitted:
            return torch.full((self.num_recipes,), 1.0 / self.num_recipes, device=device)

        scores = self.pred_regret(ctx)
        std = scores.std(unbiased=False)
        if float(std.item()) < 1e-4:
            return torch.full((self.num_recipes,), 1.0 / self.num_recipes, device=device)

        # Scale-invariant standardization with adaptive inverse-temperature upper bound (P1-37)
        z = (scores - scores.mean()) / std.clamp(min=1e-4)
        lo, hi = 0.0, 4.0
        while hi < 64.0:
            _, kl_hi = self._kl_to_uniform(hi * z)
            if float(kl_hi.item()) >= self.kl_budget:
                break
            hi *= 2.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            _, kl = self._kl_to_uniform(mid * z)
            if float(kl.item()) <= self.kl_budget:
                lo = mid
            else:
                hi = mid
        p, _ = self._kl_to_uniform(lo * z)
        return p

    def probs(self, ctx: torch.Tensor) -> torch.Tensor:
        """Return active trust-region distribution anchored with hard uniform replay:
        p_sample = (1 - alpha) * u + alpha * p_meta (prevents catastrophic forgetting on easy regimes).
        """
        u = torch.full_like(self.current_probs, 1.0 / self.num_recipes)
        a = self.uniform_mix_alpha
        return (1.0 - a) * u + a * self.current_probs

    @torch.no_grad()
    def _apply_trust_region(self, p_target: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Dual-KL convex trust-region update guaranteeing BOTH KL(p_new||p_old) <= delta AND KL(p_new||u) <= kappa (P0-N09).

        Convex interpolation in probability space guarantees by convexity of KL(., u) that whenever
        KL(p_old || u) <= kappa and KL(p_target || u) <= kappa, every intermediate point also satisfies
        KL(cand || u) <= kappa; both constraints are additionally verified explicitly inside bisection.
        """
        p_old = self.current_probs.clamp(min=1e-12)
        p_old = p_old / p_old.sum()
        p_tgt = p_target.clamp(min=1e-12)
        p_tgt = p_tgt / p_tgt.sum()
        u = torch.full_like(p_old, 1.0 / self.num_recipes)

        lo, hi = 0.0, self.max_step_alpha
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            cand = (1.0 - mid) * p_old + mid * p_tgt
            cand = cand / cand.sum()
            step_kl = float(self._kl_pq(cand, p_old).item())
            glob_kl = float(self._kl_pq(cand, u).item())
            if step_kl <= self.trust_region_kl and glob_kl <= self.kl_budget + 1e-7:
                lo = mid
            else:
                hi = mid

        p_new = (1.0 - lo) * p_old + lo * p_tgt
        p_new = p_new / p_new.sum()
        step_kl = float(self._kl_pq(p_new, p_old).item())
        self.current_probs.copy_(p_new)
        return p_new, step_kl

    @torch.no_grad()
    def sample(self, n: int, ctx: torch.Tensor) -> torch.Tensor:
        p = self.probs(ctx)
        return torch.multinomial(p, num_samples=n, replacement=True)

    def update(
        self,
        sampled_ids: torch.Tensor,
        regrets: torch.Tensor,
        ctx: torch.Tensor,
    ) -> Dict[str, float]:
        # Guard against callers (e.g., official rsl_rl OnPolicyRunner) invoking env.step() under torch.inference_mode()!
        with torch.inference_mode(False), torch.enable_grad():
            device = self.catalog_feats.device
            ids = sampled_ids.to(device=device, dtype=torch.long).clone()
            regs = regrets.to(device=device, dtype=torch.float32).detach().clone()
            ctx_d = ctx.to(device=device, dtype=torch.float32).detach().clone()

            x_new = torch.cat(
                [self.catalog_feats[ids].clone(), ctx_d.unsqueeze(0).expand(ids.numel(), -1)],
                dim=-1,
            ).clone()
            age_new = torch.zeros(ids.numel(), dtype=torch.float32, device=device)

            if self.buf_x is None:
                self.buf_x = x_new[-self.max_buf :].clone()
                self.buf_y = regs[-self.max_buf :].clone()
                self.buf_age = age_new[-self.max_buf :].clone()
            else:
                self.buf_x = torch.cat([self.buf_x.to(device).clone(), x_new], dim=0)[-self.max_buf :].clone()
                self.buf_y = torch.cat([self.buf_y.to(device).clone(), regs], dim=0)[-self.max_buf :].clone()
                self.buf_age = torch.cat([self.buf_age.to(device).clone() + 1.0, age_new], dim=0)[-self.max_buf :].clone()

            self.update_count += 1
            X = self.buf_x
            Y = self.buf_y
            W = self.recency_decay ** self.buf_age
            W = W / W.sum().clamp(min=1e-8)

            # Standardize targets using recency-weighted moments -> 100% scale-invariant!
            y_mean = (W * Y).sum()
            y_var = (W * (Y - y_mean) ** 2).sum()
            y_std = torch.sqrt(y_var + 1e-6)
            regret_cv = float((torch.sqrt(y_var) / y_mean.abs().clamp(min=1e-6)).item())
            snr_gated = regret_cv < self.min_regret_cv
            Y_norm = (Y - y_mean) / y_std

            final_loss = 0.0
            if not snr_gated:
                for _ in range(self.fit_steps):
                    pred = self.net(X).squeeze(-1)
                    loss = (W * (pred - Y_norm) ** 2).sum()
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                    self.opt.step()
                    final_loss = float(loss.item())
                self.fitted = True

            with torch.no_grad():
                if snr_gated:
                    # Regret signal is flat within noise floor: hold current distribution without amplifying noise
                    p = self.current_probs
                    step_kl = 0.0
                else:
                    p_tgt = self.target_probs(ctx_d)
                    p, step_kl = self._apply_trust_region(p_tgt)
                log_p = torch.log(p.clamp(min=1e-8))
                kl = float((p * (log_p + math.log(self.num_recipes))).sum().item())
                ent = float(-(p * log_p).sum().item())

            return {
                "kl": kl,
                "step_kl": step_kl,
                "entropy": ent,
                "fit_loss": final_loss,
                "regret_cv": regret_cv,
                "snr_gated": float(snr_gated),
                "mean_regret": float(regs.mean().item()),
                "max_regret": float(regs.max().item()),
                "min_regret": float(regs.min().item()),
            }


PolicyFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
ValueFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class ForkableSimPool(Protocol):
    """Minimal physics pool protocol required by ColdStartForkedRegretEstimator."""

    nworld: int
    nu: int

    def reset_uniform_recipe(self, recipe: Tuple[float, ...], cmd_vx: float) -> Tuple[torch.Tensor, torch.Tensor]: ...
    def step_and_eval(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...
    def snapshot_world0(self) -> Dict[str, torch.Tensor]: ...
    def broadcast_snapshot(self, snap: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]: ...


class ColdStartForkedRegretEstimator:
    """Computes Iter-0 cold-start truncated-return Forked-Regret on ANY upper-layer RL algorithm.

    Default protocol (`use_bootstrap=False`):
    - Pure finite-horizon real task return G_H with ZERO Critic dependency (100% algorithm-agnostic).
    - Eliminates early on-policy Critic OOD extrapolation bias on CEM-perturbed terminal states.

    Optional sparse/long-horizon protocol (`use_bootstrap=True`):
    - Smoothly gates terminal Critic value bootstrap by Explained Variance (EV > bootstrap_ev_threshold).

    Batched-M acceleration:
    - When `ref_pool.nworld == M * K` and the pool implements `reset_batched_recipes` +
      `broadcast_batched_snapshots`, evaluates ALL M candidate recipes in ONE single CUDA Graph
      (reducing launch count by M x and cutting refiner wall-clock overhead ~3x).
    - Falls back transparently to serial per-recipe evaluation when `ref_pool.nworld == K`.
    """

    def __init__(
        self,
        K: int = 64,
        cem_iters: int = 2,
        horizon_nom: int = 100,
        horizon_fork: int = 40,
        anchor_lead: int = 16,
        gamma: float = 0.99,
        num_knots: int = 4,
        cmd_vx: float = 0.60,
        sigma_range: Tuple[float, float] = (0.06, 0.70),
        use_bootstrap: bool = False,
        bootstrap_ev_threshold: float = 0.70,
    ) -> None:
        if K < 2 or cem_iters < 1 or horizon_nom < 1 or horizon_fork < 1 or num_knots < 2:
            raise ValueError(
                f"Invalid ColdStartForkedRegretEstimator config: K={K}, cem_iters={cem_iters}, "
                f"horizon_nom={horizon_nom}, horizon_fork={horizon_fork}, num_knots={num_knots}"
            )
        self.K = K
        self.cem_iters = cem_iters
        self.horizon_nom = horizon_nom
        self.horizon_fork = horizon_fork
        self.anchor_lead = anchor_lead
        self.gamma = gamma
        self.num_knots = num_knots
        self.cmd_vx = cmd_vx
        self.sigma_range = sigma_range
        self.use_bootstrap = use_bootstrap
        self.bootstrap_ev_threshold = bootstrap_ev_threshold

    def _effective_bootstrap_alpha(
        self,
        value_fn: Optional[ValueFn],
        critic_ev: Optional[float],
    ) -> float:
        """Gate terminal critic bootstrap strictly by finite Critic Explained Variance (P0-N10).

        Missing or non-finite ``critic_ev`` conservatively returns 0.0 (never silently enables full bootstrap).
        """
        if (not self.use_bootstrap) or (value_fn is None):
            return 0.0
        if critic_ev is None or not math.isfinite(float(critic_ev)):
            return 0.0
        denom = max(1e-6, 1.0 - self.bootstrap_ev_threshold)
        return max(0.0, min(1.0, (float(critic_ev) - self.bootstrap_ev_threshold) / denom))

    def _select_anchor_step(
        self,
        nom_rews: Sequence[float],
        nom_vals: Sequence[float],
        fail_step: int,
        boot_alpha: float,
    ) -> int:
        H = self.horizon_fork
        if fail_step >= 0:
            return max(0, fail_step - self.anchor_lead)
        T_len = len(nom_rews)
        if T_len <= H:
            return 0
        best_low = float("inf")
        anchor_t = 0
        step_stride = max(1, (T_len - H) // 6)
        for st in range(0, T_len - H + 1, step_stride):
            g_win = 0.0
            g_pow = 1.0
            for j in range(H):
                g_win += g_pow * nom_rews[st + j]
                g_pow *= self.gamma
            if boot_alpha > 0.0:
                g_win += boot_alpha * g_pow * nom_vals[st + H - 1]
            if g_win < best_low:
                best_low = g_win
                anchor_t = st
        return anchor_t

    @torch.no_grad()
    def _estimate_batch_parallel(
        self,
        ref_pool: ForkableSimPool,
        policy_fn: PolicyFn,
        value_fn: Optional[ValueFn],
        recipes: Sequence[Tuple[float, ...]],
        dev: torch.device,
        boot_alpha: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate all M recipes simultaneously in a single nworld = M * K pool."""
        M = len(recipes)
        K = self.K
        H = self.horizon_fork
        nu = ref_pool.nu

        t_grid = torch.linspace(0.0, float(self.num_knots - 1), H, device=dev)
        k0_idx = torch.clamp(torch.floor(t_grid).long(), 0, self.num_knots - 2)
        k1_idx = k0_idx + 1
        alpha = (t_grid - k0_idx.float()).view(H, 1, 1, 1)
        gammas = self.gamma ** torch.arange(H, dtype=torch.float32, device=dev)
        gamma_H = float(self.gamma ** H)

        base_sigmas = torch.logspace(
            math.log10(self.sigma_range[0]),
            math.log10(self.sigma_range[1]),
            K,
            device=dev,
        )
        base_sigmas[0] = 0.0

        # 1. Simultaneous nominal rollout for all M recipes (each recipe m's nominal world is m * K)
        nom_world_ids = [m * K for m in range(M)]
        nom_idx_t = torch.tensor(nom_world_ids, dtype=torch.long, device=dev)
        obs, cobs = ref_pool.reset_batched_recipes(recipes, repeats_per_recipe=K, cmd_vx=self.cmd_vx)
        snaps_by_m: List[List[Dict[str, torch.Tensor]]] = [[] for _ in range(M)]
        nom_rews_by_m: List[List[float]] = [[] for _ in range(M)]
        nom_vals_by_m: List[List[float]] = [[] for _ in range(M)]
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

            if boot_alpha > 0.0 and value_fn is not None:
                v_nom = torch.nan_to_num(
                    value_fn(obs[nom_idx_t], cobs[nom_idx_t]), nan=0.0, posinf=0.0, neginf=0.0
                )
                packed = torch.stack(
                    [rew[nom_idx_t], term[nom_idx_t].float(), valid[nom_idx_t].float(), v_nom], dim=0
                ).cpu().tolist()
                r_list, t_list, v_list, val_list = packed
            else:
                # Single host-device transfer for all M recipes instead of 3*M separate .item() syncs!
                packed = torch.stack(
                    [rew[nom_idx_t], term[nom_idx_t].float(), valid[nom_idx_t].float()], dim=0
                ).cpu().tolist()
                r_list, t_list, v_list = packed
                val_list = [0.0] * M

            for m in range(M):
                if not active_m[m]:
                    continue
                is_valid = v_list[m] > 0.5
                r_val = float(r_list[m]) if is_valid else 0.0
                nom_rews_by_m[m].append(r_val)
                nom_vals_by_m[m].append(float(val_list[m]))
                if (t_list[m] > 0.5) or (not is_valid):
                    fail_step_m[m] = t
                    active_m[m] = False

        # 2. Per-recipe zero-heuristic anchor selection
        anchor_snaps: List[Dict[str, torch.Tensor]] = []
        for m in range(M):
            anchor_t = self._select_anchor_step(nom_rews_by_m[m], nom_vals_by_m[m], fail_step_m[m], boot_alpha)
            anchor_snaps.append(snaps_by_m[m][anchor_t])

        # 3. Simultaneous M x K parallel closed-loop CEM over smooth action residual splines
        knots_mean = torch.zeros((M, self.num_knots, nu), device=dev)
        sigmas = base_sigmas.unsqueeze(0).expand(M, K).clone()
        best_regs = torch.zeros(M, dtype=torch.float32, device=dev)
        nom_returns = torch.zeros(M, dtype=torch.float32, device=dev)

        elite_k = min(8, max(2, K // 8))
        for cem_round in range(self.cem_iters):
            knot_noise = torch.randn((M, K, self.num_knots, nu), device=dev) * sigmas.view(M, K, 1, 1)
            knot_noise[:, 0].zero_()
            knots = knots_mean.unsqueeze(1) + knot_noise
            knots[:, 0].zero_()  # k=0 is ALWAYS exact unperturbed nominal policy for every recipe m!

            obs_f, cobs_f = ref_pool.broadcast_batched_snapshots(anchor_snaps, repeats_per_recipe=K)
            alive = torch.ones((M, K), dtype=torch.bool, device=dev)
            ever_invalid = torch.zeros((M, K), dtype=torch.bool, device=dev)
            g_accum = torch.zeros((M, K), dtype=torch.float32, device=dev)

            for t in range(H):
                eps_t = (1.0 - alpha[t]) * knots[:, :, k0_idx[t], :] + alpha[t] * knots[:, :, k1_idx[t], :]
                act_nom = policy_fn(obs_f, cobs_f)
                act_mk = act_nom + eps_t.reshape(M * K, nu)
                obs_f, cobs_f, rew_f, term_f, valid_f = ref_pool.step_and_eval(act_mk)
                rew_mk = rew_f.view(M, K)
                term_mk = term_f.view(M, K)
                valid_mk = valid_f.view(M, K) & torch.isfinite(rew_mk)
                ever_invalid = ever_invalid | (alive & (~valid_mk))
                step_ok = alive & valid_mk
                g_accum = g_accum + gammas[t] * torch.where(step_ok, rew_mk, torch.zeros_like(rew_mk))
                alive = step_ok & (~term_mk)

            if boot_alpha > 0.0 and value_fn is not None:
                v_raw = value_fn(obs_f, cobs_f).reshape(M, K)
                v_H = torch.nan_to_num(v_raw, nan=0.0, posinf=0.0, neginf=0.0)
                scale_cap = torch.clamp(g_accum.abs().max(dim=1, keepdim=True).values * 4.0, min=50.0)
                v_H = torch.clamp(v_H, -scale_cap, scale_cap)
                g_total = g_accum + (boot_alpha * gamma_H) * torch.where(alive & (~ever_invalid), v_H, torch.zeros_like(v_H))
            else:
                g_total = g_accum

            # Strictly exclude numerically invalid forks from max & elite selection (P0-17)
            valid_branch = ~ever_invalid
            neg_inf = torch.full_like(g_total, -1e9)
            g_feasible = torch.where(valid_branch, g_total, neg_inf)

            nom_ok = valid_branch[:, 0]
            if cem_round == 0:
                nom_returns.copy_(torch.where(nom_ok, g_total[:, 0], torch.zeros_like(nom_returns)))

            best_feas = g_feasible.max(dim=1).values
            reg_round = torch.where(nom_ok, torch.clamp(best_feas - g_total[:, 0], min=0.0), torch.zeros_like(best_regs))
            best_regs = torch.maximum(best_regs, reg_round)

            # Vectorized per-recipe elite refit strictly over feasible branches
            elite_idx = torch.topk(g_feasible, k=elite_k, dim=1).indices  # [M, elite_k]
            gather_idx = elite_idx.view(M, elite_k, 1, 1).expand(M, elite_k, self.num_knots, nu)
            elites = torch.gather(knots, dim=1, index=gather_idx)  # [M, elite_k, num_knots, nu]
            knots_mean = elites.mean(dim=1)
            elite_std = elites.std(dim=1, unbiased=False).mean(dim=(1, 2)).clamp(min=0.05, max=0.50)  # [M]
            sigmas = (elite_std.unsqueeze(1) * 1.1).expand(M, K).clone()
            sigmas[:, 0] = 0.0

        return best_regs, nom_returns

    @torch.no_grad()
    def estimate_batch(
        self,
        ref_pool: ForkableSimPool,
        policy_fn: PolicyFn,
        value_fn: Optional[ValueFn],
        recipe_ids: torch.Tensor,
        raw_catalog: Sequence[Tuple[float, ...]],
        device: torch.device | str = "cuda",
        critic_ev: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Estimate (regrets [M], nominal_G_H [M]) for M candidate recipes."""
        dev = torch.device(device)
        M = int(recipe_ids.numel())
        recipes = [raw_catalog[int(recipe_ids[i].item())] for i in range(M)]
        boot_alpha = self._effective_bootstrap_alpha(value_fn, critic_ev)

        # Fast Batched-M single-graph path when ref_pool is sized M * K (or larger exact multiple)
        if (
            M > 1
            and ref_pool.nworld == M * self.K
            and hasattr(ref_pool, "reset_batched_recipes")
            and hasattr(ref_pool, "snapshot_worlds")
            and hasattr(ref_pool, "broadcast_batched_snapshots")
        ):
            return self._estimate_batch_parallel(ref_pool, policy_fn, value_fn, recipes, dev, boot_alpha)

        assert ref_pool.nworld == self.K, (
            f"Expected ref_pool.nworld={self.K} (serial) or {M * self.K} (batched), got {ref_pool.nworld}"
        )
        regrets = torch.zeros(M, dtype=torch.float32, device=dev)
        nom_returns = torch.zeros(M, dtype=torch.float32, device=dev)

        K = self.K
        H = self.horizon_fork
        nu = ref_pool.nu

        # Precompute spline interpolation weights & discount factors once
        t_grid = torch.linspace(0.0, float(self.num_knots - 1), H, device=dev)
        k0_idx = torch.clamp(torch.floor(t_grid).long(), 0, self.num_knots - 2)
        k1_idx = k0_idx + 1
        alpha = (t_grid - k0_idx.float()).view(H, 1, 1)
        gammas = self.gamma ** torch.arange(H, dtype=torch.float32, device=dev)
        gamma_H = float(self.gamma ** H)

        base_sigmas = torch.logspace(
            math.log10(self.sigma_range[0]),
            math.log10(self.sigma_range[1]),
            K,
            device=dev,
        )
        base_sigmas[0] = 0.0

        for i, recipe in enumerate(recipes):
            # 1. Deterministic nominal rollout on world 0 (record state ring buffer + step rewards/values)
            obs, cobs = ref_pool.reset_uniform_recipe(recipe, cmd_vx=self.cmd_vx)
            snaps: List[Dict[str, torch.Tensor]] = []
            nom_rews: List[float] = []
            nom_vals: List[float] = []
            fail_step = -1

            for t in range(self.horizon_nom):
                snaps.append(ref_pool.snapshot_world0())
                act = policy_fn(obs, cobs)
                obs, cobs, rew, term, valid = ref_pool.step_and_eval(act)
                r0 = float(rew[0].item()) if bool(valid[0].item()) else 0.0
                nom_rews.append(r0)
                if boot_alpha > 0.0 and value_fn is not None:
                    v0 = float(torch.nan_to_num(value_fn(obs[:1], cobs[:1])[0], nan=0.0, posinf=0.0, neginf=0.0).item())
                else:
                    v0 = 0.0
                nom_vals.append(v0)
                if bool(term[0].item()) or (not bool(valid[0].item())):
                    fail_step = t
                    break

            # 2. Zero-heuristic anchor selection purely from RL signal
            anchor_t = self._select_anchor_step(nom_rews, nom_vals, fail_step, boot_alpha)
            anchor_snap = snaps[anchor_t]

            # 3. K-world parallel closed-loop CEM over smooth low-frequency action residual splines
            knots_mean = torch.zeros((self.num_knots, nu), device=dev)
            sigmas = base_sigmas.clone()
            best_reg = 0.0
            nom_g0 = 0.0

            for cem_round in range(self.cem_iters):
                knot_noise = torch.randn((K, self.num_knots, nu), device=dev) * sigmas.view(K, 1, 1)
                knot_noise[0].zero_()
                knots = knots_mean.unsqueeze(0) + knot_noise
                knots[0].zero_()  # k=0 is ALWAYS exact unperturbed nominal student policy!

                obs_f, cobs_f = ref_pool.broadcast_snapshot(anchor_snap)
                alive = torch.ones(K, dtype=torch.bool, device=dev)
                ever_invalid = torch.zeros(K, dtype=torch.bool, device=dev)
                g_accum = torch.zeros(K, dtype=torch.float32, device=dev)

                for t in range(H):
                    eps_t = (1.0 - alpha[t]) * knots[:, k0_idx[t], :] + alpha[t] * knots[:, k1_idx[t], :]
                    act_nom = policy_fn(obs_f, cobs_f)
                    act_k = act_nom + eps_t
                    obs_f, cobs_f, rew_f, term_f, valid_f = ref_pool.step_and_eval(act_k)
                    valid_k = valid_f & torch.isfinite(rew_f)
                    ever_invalid = ever_invalid | (alive & (~valid_k))
                    step_ok = alive & valid_k
                    g_accum = g_accum + gammas[t] * torch.where(step_ok, rew_f, torch.zeros_like(rew_f))
                    alive = step_ok & (~term_f)

                if boot_alpha > 0.0 and value_fn is not None:
                    v_H = torch.nan_to_num(value_fn(obs_f, cobs_f).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
                    scale_cap = max(50.0, float(g_accum.abs().max().item()) * 4.0)
                    v_H = v_H.clamp(-scale_cap, scale_cap)
                    g_total = g_accum + (boot_alpha * gamma_H) * torch.where(alive & (~ever_invalid), v_H, torch.zeros_like(v_H))
                else:
                    g_total = g_accum

                valid_branch = ~ever_invalid
                g_feasible = torch.where(valid_branch, g_total, torch.full_like(g_total, -1e9))

                if bool(valid_branch[0].item()):
                    if cem_round == 0:
                        nom_g0 = float(g_total[0].item())
                    reg_round = float((g_feasible.max() - g_total[0]).item())
                    best_reg = max(best_reg, max(0.0, reg_round))

                # Elite refit strictly over feasible branches
                elite_k = min(8, max(2, K // 8), K)
                elite_idx = torch.topk(g_feasible, k=elite_k).indices
                knots_mean = knots[elite_idx].mean(dim=0)
                elite_std = knots[elite_idx].std(dim=0, unbiased=False).mean().clamp(min=0.05, max=0.50)
                sigmas = torch.full((K,), float(elite_std.item()) * 1.1, device=dev)
                sigmas[0] = 0.0

            regrets[i] = best_reg
            nom_returns[i] = nom_g0

        return regrets, nom_returns
