"""Asymmetric Actor-Critic PPO trainer integrated with Strict 4-State GAEOverflowGuard.

Supports bit-identical shared architecture/optimizer across contact-isolation ablation arms:
  - ``invalid_handling="four_state_mask"`` (Arms B / D / R):
      * Invalid steps (overflow / NaN / qacc spike) cut GAE recursion, never bootstrap,
        are excluded from PPO/value loss, and NEVER update running obs normalizers.
      * Pure timeouts strictly bootstrap ``V(final_critic_obs)`` captured pre-reset.
      * Non-finite obs/actions/log-probs are merged into ``step_valid_mask`` BEFORE GAE.
  - ``invalid_handling="compat_timeout"``:
      * Compatibility timeout degradation matching unmodified ``rsl_rl`` (``fault_mode="compat_timeout"``):
        invalid steps receive zero reward and bootstrap ``V(s_t)`` as a pure timeout
        (``delta_t = -(1-gamma)V(s_t)``), breaking GAE recursion while remaining in loss & obs norm.
  - ``invalid_handling="zero_rew_term"`` (Arms A / C):
      * Invalid steps are reset with zero reward and treated as standard task terminations
        (the exact naive handling in standard vectorized RL runners), while preserving
        pre-reset ``V(final_critic_obs)`` on pure timeouts so the ONLY variable is invalid-step handling.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn

from ..contact.telemetry import GAEOverflowGuard


@dataclass
class PPOConfig:
    obs_dim: int
    critic_obs_dim: int
    action_dim: int
    hidden_dims: tuple[int, ...] = (256, 128, 64)
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.005
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    num_epochs: int = 4
    num_minibatches: int = 4
    use_obs_norm: bool = False
    obs_norm_clip: float = 10.0
    invalid_handling: Literal["four_state_mask", "compat_timeout", "zero_rew_term"] = "four_state_mask"
    desired_kl: Optional[float] = None  # Optional adaptive LR matching RSL-RL


class RunningObsNorm(nn.Module):
    """Welford running mean/variance normalizer updated strictly on valid finite rows."""

    def __init__(self, dim: int, eps: float = 1e-4, clip: float = 10.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.eps = float(eps)
        self.clip = float(clip)

    @torch.no_grad()
    def update(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> None:
        flat = x.reshape(-1, x.shape[-1])
        finite = torch.isfinite(flat).all(dim=-1)
        if valid_mask is not None:
            finite = finite & valid_mask.reshape(-1).bool()
        if not finite.any():
            return
        v = flat[finite]
        b_cnt = float(v.shape[0])
        b_mean = v.mean(dim=0)
        b_var = v.var(dim=0, unbiased=False) if v.shape[0] > 1 else torch.zeros_like(b_mean)
        tot = float(self.count.item()) + b_cnt
        delta = b_mean - self.mean
        new_mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + (delta ** 2) * (self.count * b_cnt / tot)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot, min=1e-6))
        self.count.fill_(tot)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) / torch.sqrt(self.var + 1e-6)
        return out.clamp(-self.clip, self.clip)


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> None:
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(d, h))
            layers.append(nn.ELU())
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AsymmetricActorCritic(nn.Module):
    """Single-embodiment humanoid Actor-Critic with privileged contact inputs on Critic."""

    def __init__(self, cfg: PPOConfig) -> None:
        super().__init__()
        self.actor = _MLP(cfg.obs_dim, cfg.hidden_dims, cfg.action_dim)
        self.critic = _MLP(cfg.critic_obs_dim, cfg.hidden_dims, 1)
        self.log_std = nn.Parameter(torch.full((cfg.action_dim,), -1.2))
        self.obs_norm = RunningObsNorm(cfg.obs_dim, clip=cfg.obs_norm_clip) if cfg.use_obs_norm else None
        self.critic_norm = RunningObsNorm(cfg.critic_obs_dim, clip=cfg.obs_norm_clip) if cfg.use_obs_norm else None

    def _norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.obs_norm.normalize(obs) if self.obs_norm is not None else obs

    def _norm_cobs(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_norm.normalize(critic_obs) if self.critic_norm is not None else critic_obs

    @torch.no_grad()
    def value_only(self, critic_obs: torch.Tensor) -> torch.Tensor:
        safe_c = torch.nan_to_num(critic_obs, nan=0.0, posinf=0.0, neginf=0.0)
        return self.critic(self._norm_cobs(safe_c)).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        safe_o = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return self.actor(self._norm_obs(safe_o))

    @torch.no_grad()
    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor):
        safe_o = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        safe_c = torch.nan_to_num(critic_obs, nan=0.0, posinf=0.0, neginf=0.0)
        mean = self.actor(self._norm_obs(safe_o))
        std = torch.exp(self.log_std.clamp(-3.0, 0.5)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(self._norm_cobs(safe_c)).squeeze(-1)
        return action, log_prob, value

    def evaluate(self, obs: torch.Tensor, critic_obs: torch.Tensor, actions: torch.Tensor):
        mean = self.actor(self._norm_obs(obs))
        std = torch.exp(self.log_std.clamp(-3.0, 0.5)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(self._norm_cobs(critic_obs)).squeeze(-1)
        return log_prob, entropy, value


class PPOTrainer:
    """Zero-copy GPU PPO updater strictly honoring 4-State GAEOverflowGuard (or zero_rew_term ablation)."""

    def __init__(self, cfg: PPOConfig, device: torch.device | str = "cuda") -> None:
        if cfg.invalid_handling not in ("four_state_mask", "compat_timeout", "zero_rew_term"):
            raise ValueError(f"Unsupported invalid_handling: {cfg.invalid_handling!r}")
        self.cfg = cfg
        self.device = torch.device(device)
        self.policy = AsymmetricActorCritic(cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.current_lr = float(cfg.lr)

    @staticmethod
    @torch.no_grad()
    def compute_gae_discrepancy(
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        step_valid_mask: torch.Tensor,
        final_values: Optional[torch.Tensor],
        gamma: float = 0.99,
        lam: float = 0.95,
    ) -> Dict[str, float]:
        """Quantify offline GAE distortion (sign flips & L1 error) between four_state_mask vs zero_rew_term
        on the EXACT SAME rollout transitions."""
        adv_4s, _, mask_4s = GAEOverflowGuard.compute_gae(
            rewards, values, next_values, terminated, truncated, step_valid_mask,
            gamma=gamma, lam=lam, final_values=final_values,
        )
        # Naive baseline: treat invalid steps as valid zero-reward terminations
        inv = ~step_valid_mask.bool()
        term_naive = terminated.bool() | inv
        trunc_naive = truncated.bool() & (~inv)
        rew_naive = torch.where(inv, torch.zeros_like(rewards), rewards)
        valid_naive = torch.ones_like(step_valid_mask, dtype=torch.bool)
        adv_naive, _, _ = GAEOverflowGuard.compute_gae(
            rew_naive, values, next_values, term_naive, trunc_naive, valid_naive,
            gamma=gamma, lam=lam, final_values=final_values,
        )
        # Inspect valid healthy steps (especially those immediately preceding an invalid step!)
        healthy = mask_4s & torch.isfinite(adv_naive)
        if not healthy.any():
            return {"adv_l1_err_all": 0.0, "adv_sign_flip_pct_all": 0.0, "prev_invalid_count": 0.0, "prev_invalid_sign_flip_pct": 0.0, "prev_invalid_l1_err": 0.0}
        diff = (adv_4s - adv_naive).abs()
        flips = (adv_4s * adv_naive) < 0.0
        out = {
            "adv_l1_err_all": float(diff[healthy].mean().item()),
            "adv_sign_flip_pct_all": float(100.0 * flips[healthy].float().mean().item()),
        }
        if rewards.shape[0] > 1:
            prev_of_inv = healthy[:-1] & inv[1:]
            cnt = int(prev_of_inv.sum().item())
            out["prev_invalid_count"] = float(cnt)
            if cnt > 0:
                out["prev_invalid_sign_flip_pct"] = float(100.0 * flips[:-1][prev_of_inv].float().mean().item())
                out["prev_invalid_l1_err"] = float(diff[:-1][prev_of_inv].mean().item())
            else:
                out["prev_invalid_sign_flip_pct"] = 0.0
                out["prev_invalid_l1_err"] = 0.0
        else:
            out["prev_invalid_count"] = 0.0
            out["prev_invalid_sign_flip_pct"] = 0.0
            out["prev_invalid_l1_err"] = 0.0
        return out

    def update(
        self,
        obs: torch.Tensor,                             # [T, N, obs_dim]
        critic_obs: torch.Tensor,                      # [T, N, critic_obs_dim]
        actions: torch.Tensor,                         # [T, N, action_dim]
        old_log_probs: torch.Tensor,                   # [T, N]
        rewards: torch.Tensor,                         # [T, N]
        values: torch.Tensor,                          # [T, N]
        next_values: torch.Tensor,                     # [T, N]
        terminated: torch.Tensor,                      # [T, N] bool
        truncated: torch.Tensor,                       # [T, N] bool
        step_valid_mask: torch.Tensor,                 # [T, N] bool
        final_values: Optional[torch.Tensor] = None,   # [T, N] V(final_critic_obs) for pure timeouts
    ) -> Dict[str, float]:
        # Detach all rollout data to enforce no-grad rollout contract (N31)
        obs = obs.detach()
        critic_obs = critic_obs.detach()
        actions = actions.detach()
        old_log_probs = old_log_probs.detach()
        rewards = rewards.detach()
        values = values.detach()
        next_values = next_values.detach()
        if final_values is not None:
            final_values = final_values.detach()

        with torch.no_grad():
            # CRITICAL FIX (Codex audit): merge finite obs/critic_obs/actions/old_log_probs
            # BEFORE GAE recursion so corrupted pre-step states cut the GAE chain cleanly!
            obs_ok = torch.isfinite(obs).all(dim=-1) & torch.isfinite(critic_obs).all(dim=-1)
            act_ok = torch.isfinite(actions).all(dim=-1) & torch.isfinite(old_log_probs)
            pre_gae_finite = obs_ok & act_ok
            raw_valid = step_valid_mask.bool()

            gae_diag = self.compute_gae_discrepancy(
                rewards, values, next_values, terminated, truncated,
                raw_valid & pre_gae_finite, final_values,
                gamma=self.cfg.gamma, lam=self.cfg.lam,
            )

            if self.cfg.invalid_handling == "four_state_mask":
                eff_valid = raw_valid & pre_gae_finite
                eff_term = terminated.bool()
                eff_trunc = truncated.bool()
                eff_rew = rewards
                eff_fin_vals = final_values
            elif self.cfg.invalid_handling == "compat_timeout":
                # Compatibility timeout degradation (matching unmodified rsl_rl compat_timeout):
                # zero out invalid-step reward and bootstrap V(s_t) as a pure timeout so
                # delta_t = -(1 - gamma) * V(s_t), breaking GAE recursion while keeping the row in loss.
                inv = ~raw_valid
                eff_term = terminated.bool() & (~inv)
                eff_trunc = truncated.bool() | inv
                eff_rew = torch.where(inv, torch.zeros_like(rewards), rewards)
                eff_valid = pre_gae_finite
                base_fin = next_values if final_values is None else final_values
                eff_fin_vals = torch.where(inv, values, base_fin)
            else:
                # Naive ablation ("zero_rew_term"): treat physics-invalid rows as valid zero-reward terminations
                # (still guarding strictly non-finite tensors so Adam never receives NaN inputs)
                inv = ~raw_valid
                eff_term = terminated.bool() | inv
                eff_trunc = truncated.bool() & (~inv)
                eff_rew = torch.where(inv, torch.zeros_like(rewards), rewards)
                eff_valid = pre_gae_finite
                eff_fin_vals = final_values

            adv, ret, loss_mask = GAEOverflowGuard.compute_gae(
                rewards=eff_rew,
                values=values,
                next_values=next_values,
                terminated=eff_term,
                truncated=eff_trunc,
                step_valid_mask=eff_valid,
                gamma=self.cfg.gamma,
                lam=self.cfg.lam,
                final_values=eff_fin_vals,
            )

            valid_flat = loss_mask.reshape(-1)
            if not valid_flat.any():
                return {
                    "policy_loss": 0.0,
                    "value_loss": 0.0,
                    "approx_kl": 0.0,
                    "grad_norm_max": 0.0,
                    "critic_ev": 0.0,
                    "valid_frac": 0.0,
                    "valid_rows": 0.0,
                    "attempted_rows": float(rewards.numel()),
                    **gae_diag,
                }

            adv_flat = adv.reshape(-1)
            adv_valid = adv_flat[valid_flat]
            adv_mean = adv_valid.mean()
            adv_std = adv_valid.std(unbiased=False) + 1e-8
            adv_norm = torch.where(valid_flat, (adv_flat - adv_mean) / adv_std, torch.zeros_like(adv_flat))

            # Explained variance on valid rows
            ret_valid = ret.reshape(-1)[valid_flat]
            val_valid = values.reshape(-1)[valid_flat]
            var_y = float(ret_valid.var(unbiased=False).item())
            critic_ev = 1.0 - float((ret_valid - val_valid).var(unbiased=False).item()) / var_y if var_y > 1e-8 else 0.0

        T, N = rewards.shape
        B = T * N
        obs_f = obs.reshape(B, -1)
        cobs_f = critic_obs.reshape(B, -1)
        act_f = actions.reshape(B, -1)
        old_lp_f = old_log_probs.reshape(B)
        ret_f = ret.reshape(B)

        mb_size = max(1, B // self.cfg.num_minibatches)
        p_loss_acc = 0.0
        v_loss_acc = 0.0
        kl_acc = 0.0
        grad_norm_max = 0.0
        n_updates = 0

        for _ in range(self.cfg.num_epochs):
            perm = torch.randperm(B, device=self.device)
            for start in range(0, B, mb_size):
                raw_idx = perm[start : start + mb_size]
                # Filter to valid finite rows BEFORE forward pass; skip optimizer step on empty minibatch (P0-11)
                idx = raw_idx[valid_flat[raw_idx]]
                if idx.numel() == 0:
                    continue

                new_lp, ent, val = self.policy.evaluate(obs_f[idx], cobs_f[idx], act_f[idx])
                log_ratio = (new_lp - old_lp_f[idx]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                surr1 = ratio * adv_norm[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_norm[idx]

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = ((val - ret_f[idx]) ** 2).mean()
                entropy_loss = -ent.mean()

                loss = policy_loss + self.cfg.value_coef * value_loss + self.cfg.entropy_coef * entropy_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm).item())
                self.optimizer.step()

                if self.cfg.desired_kl is not None and approx_kl > 0.0:
                    if approx_kl > self.cfg.desired_kl * 2.0:
                        self.current_lr = max(1e-5, self.current_lr / 1.5)
                    elif approx_kl < self.cfg.desired_kl / 2.0:
                        self.current_lr = min(1e-2, self.current_lr * 1.5)
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = self.current_lr

                p_loss_acc += float(policy_loss.item())
                v_loss_acc += float(value_loss.item())
                kl_acc += approx_kl
                grad_norm_max = max(grad_norm_max, gn)
                n_updates += 1

        # Update running obs normalizer AFTER PPO epochs (frozen during rollout + update so epoch-0 ratio == 1!)
        if self.policy.obs_norm is not None and self.policy.critic_norm is not None:
            norm_mask = loss_mask if self.cfg.invalid_handling == "four_state_mask" else pre_gae_finite
            self.policy.obs_norm.update(obs, norm_mask)
            self.policy.critic_norm.update(critic_obs, norm_mask)

        return {
            "policy_loss": p_loss_acc / max(1, n_updates),
            "value_loss": v_loss_acc / max(1, n_updates),
            "approx_kl": kl_acc / max(1, n_updates),
            "grad_norm_max": grad_norm_max,
            "critic_ev": critic_ev,
            "valid_frac": float(valid_flat.float().mean().item()),
            "valid_rows": float(valid_flat.sum().item()),
            "attempted_rows": float(B),
            **gae_diag,
        }

    @staticmethod
    def _ensure_pre_reset_obs(env: Any) -> None:
        """Ensure true pre-reset final_critic_obs is captured on timeouts for exact 4-state GAE."""
        seen: set[int] = set()
        stack: List[Any] = [env]
        while stack:
            cur = stack.pop()
            if cur is None or id(cur) in seen:
                continue
            seen.add(id(cur))
            cfg = getattr(cur, "cfg", None)
            if cfg is not None and hasattr(cfg, "compute_pre_reset_obs") and not bool(cfg.compute_pre_reset_obs):
                cfg.compute_pre_reset_obs = True
                if hasattr(cur, "_can_masked_reset"):
                    cur._can_masked_reset = False
            for sub in getattr(cur, "envs", ()) or ():
                stack.append(sub)
            for wrap_attr in ("_env", "env", "main_env"):
                inner = getattr(cur, wrap_attr, None)
                if inner is not None:
                    stack.append(inner)

    @torch.no_grad()
    def collect_rollout(
        self,
        env: Any,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        horizon: int,
        profile: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Collect one T-step rollout strictly capturing pre-reset V(final_critic_obs) and step_valid_mask."""
        self._ensure_pre_reset_obs(env)
        N = obs.shape[0]
        dev = self.device
        buf_obs = torch.empty((horizon, N, obs.shape[-1]), dtype=torch.float32, device=dev)
        buf_cobs = torch.empty((horizon, N, critic_obs.shape[-1]), dtype=torch.float32, device=dev)
        buf_act = torch.empty((horizon, N, self.cfg.action_dim), dtype=torch.float32, device=dev)
        buf_lp = torch.empty((horizon, N), dtype=torch.float32, device=dev)
        buf_rew = torch.empty((horizon, N), dtype=torch.float32, device=dev)
        buf_val = torch.empty((horizon, N), dtype=torch.float32, device=dev)
        buf_nval = torch.empty((horizon, N), dtype=torch.float32, device=dev)
        buf_fval = torch.empty((horizon, N), dtype=torch.float32, device=dev)
        buf_term = torch.empty((horizon, N), dtype=torch.bool, device=dev)
        buf_trunc = torch.empty((horizon, N), dtype=torch.bool, device=dev)
        buf_valid = torch.empty((horizon, N), dtype=torch.bool, device=dev)

        use_cuda_prof = bool(profile and obs.is_cuda)
        prof_events: List[Tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []
        cpu_act_s = 0.0
        cpu_env_s = 0.0
        cpu_val_s = 0.0
        reset_steps = 0

        cur_obs = obs
        cur_cobs = critic_obs
        for t in range(horizon):
            if use_cuda_prof:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev2 = torch.cuda.Event(enable_timing=True)
                ev3 = torch.cuda.Event(enable_timing=True)
                ev0.record()
            elif profile:
                t_a0 = time.perf_counter()

            act, lp, val = self.policy.act(cur_obs, cur_cobs)

            if use_cuda_prof:
                ev1.record()
            elif profile:
                t_e0 = time.perf_counter()
                cpu_act_s += t_e0 - t_a0

            next_obs, rew, term, trunc, ex = env.step(act)

            if use_cuda_prof:
                ev2.record()
            elif profile:
                t_v0 = time.perf_counter()
                cpu_env_s += t_v0 - t_e0

            next_cobs = ex["observations"].get("critic", next_obs)
            valid = ex.get("step_valid_mask", torch.ones(N, dtype=torch.bool, device=dev))
            fin_cobs = ex.get("final_critic_obs", next_cobs)

            nval = self.policy.value_only(next_cobs)
            # Zero-sync branch: when no env finished, env returns fin_cobs is next_cobs;
            # only evaluate V(final_critic_obs) when an env actually terminated/truncated (NO .any() GPU sync!)
            if fin_cobs is next_cobs:
                fval = nval
            else:
                reset_steps += 1
                fval = self.policy.value_only(fin_cobs)

            buf_obs[t] = cur_obs
            buf_cobs[t] = cur_cobs
            buf_act[t] = act
            buf_lp[t] = lp
            buf_rew[t] = rew
            buf_val[t] = val
            buf_nval[t] = nval
            buf_fval[t] = fval
            buf_term[t] = term.bool()
            buf_trunc[t] = trunc.bool()
            buf_valid[t] = valid.bool()

            if use_cuda_prof:
                ev3.record()
                prof_events.append((ev0, ev1, ev2, ev3))
            elif profile:
                cpu_val_s += time.perf_counter() - t_v0

            cur_obs = next_obs
            cur_cobs = next_cobs

        if profile:
            if use_cuda_prof:
                torch.cuda.synchronize()
                act_ms = sum(e0.elapsed_time(e1) for e0, e1, _, _ in prof_events) / max(1, horizon)
                env_ms = sum(e1.elapsed_time(e2) for _, e1, e2, _ in prof_events) / max(1, horizon)
                val_ms = sum(e2.elapsed_time(e3) for _, _, e2, e3 in prof_events) / max(1, horizon)
            else:
                act_ms = 1000.0 * cpu_act_s / max(1, horizon)
                env_ms = 1000.0 * cpu_env_s / max(1, horizon)
                val_ms = 1000.0 * cpu_val_s / max(1, horizon)
            self._last_rollout_profile = {
                "act_ms_per_step": round(act_ms, 3),
                "env_step_ms_per_step": round(env_ms, 3),
                "val_buf_ms_per_step": round(val_ms, 3),
                "reset_step_frac": round(reset_steps / max(1, horizon), 4),
            }

        batch = {
            "obs": buf_obs,
            "critic_obs": buf_cobs,
            "actions": buf_act,
            "old_log_probs": buf_lp,
            "rewards": buf_rew,
            "values": buf_val,
            "next_values": buf_nval,
            "final_values": buf_fval,
            "terminated": buf_term,
            "truncated": buf_trunc,
            "step_valid_mask": buf_valid,
        }
        return batch, cur_obs, cur_cobs


def train_four_state_ppo(
    env: Any,
    num_iters: int = 50,
    horizon: int = 24,
    cfg: Optional[PPOConfig] = None,
    seed: int = 42,
    profile: bool = False,
    checkpoint_path: Optional[str] = None,
    checkpoint_every: int = 0,
    resume_from: Optional[str] = None,
) -> Dict[str, Any]:
    """End-to-end training loop wired directly to Lagrange's 4-state StepResult contract."""
    torch.manual_seed(seed)
    obs, ex = env.reset(seed=seed)
    cobs = ex["observations"].get("critic", obs)
    if cfg is None:
        cfg = PPOConfig(
            obs_dim=obs.shape[-1],
            critic_obs_dim=cobs.shape[-1],
            action_dim=env.num_actions,
            hidden_dims=(256, 128, 64),
            lr=1e-3,
            num_epochs=5,
            num_minibatches=4,
            use_obs_norm=True,
            desired_kl=0.01,
            invalid_handling="four_state_mask",
        )
    trainer = PPOTrainer(cfg, device=obs.device)
    start_iter = 0
    history: List[Dict[str, float]] = []
    tot_attempted = 0
    tot_valid = 0
    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location=obs.device, weights_only=False)
        trainer.policy.load_state_dict(ckpt["policy"])
        trainer.optimizer.load_state_dict(ckpt["optimizer"])
        trainer.current_lr = float(ckpt.get("current_lr", cfg.lr))
        start_iter = int(ckpt.get("iter", 0))
        history = list(ckpt.get("history", []))
        tot_attempted = int(ckpt.get("tot_attempted", 0))
        tot_valid = int(ckpt.get("tot_valid", 0))

    if hasattr(env, "reset_telemetry"):
        env.reset_telemetry()

    rollout_profs: List[Dict[str, float]] = []
    update_ms_list: List[float] = []
    t0 = time.perf_counter()
    for it in range(start_iter + 1, num_iters + 1):
        batch, obs, cobs = trainer.collect_rollout(env, obs, cobs, horizon=horizon, profile=profile)
        if profile:
            rollout_profs.append(dict(getattr(trainer, "_last_rollout_profile", {})))
            if obs.is_cuda:
                u0 = torch.cuda.Event(enable_timing=True)
                u1 = torch.cuda.Event(enable_timing=True)
                u0.record()
            else:
                tu0 = time.perf_counter()
        stats = trainer.update(**batch)
        if profile:
            if obs.is_cuda:
                u1.record()
                torch.cuda.synchronize()
                update_ms_list.append(u0.elapsed_time(u1) / max(1, horizon))
            else:
                update_ms_list.append(1000.0 * (time.perf_counter() - tu0) / max(1, horizon))

        tot_attempted += int(stats["attempted_rows"])
        tot_valid += int(stats["valid_rows"])
        stats["iter"] = float(it)
        stats["mean_step_rew"] = float(batch["rewards"][batch["step_valid_mask"]].mean().item()) if batch["step_valid_mask"].any() else 0.0
        history.append(stats)

        if checkpoint_path is not None and checkpoint_every > 0 and (it % checkpoint_every == 0 or it == num_iters):
            torch.save(
                {
                    "iter": it,
                    "policy": trainer.policy.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "current_lr": trainer.current_lr,
                    "tot_attempted": tot_attempted,
                    "tot_valid": tot_valid,
                    "history": history,
                },
                checkpoint_path,
            )

    if obs.is_cuda:
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    ran_iters = max(0, num_iters - start_iter)
    ran_attempted = ran_iters * horizon * int(obs.shape[0])
    prof_summary: Dict[str, float] = {}
    if profile and rollout_profs:
        for k in ("act_ms_per_step", "env_step_ms_per_step", "val_buf_ms_per_step", "reset_step_frac"):
            prof_summary[k] = round(sum(p[k] for p in rollout_profs) / len(rollout_profs), 3)
        prof_summary["ppo_update_ms_per_step"] = round(sum(update_ms_list) / max(1, len(update_ms_list)), 3)
    return {
        "invalid_handling": cfg.invalid_handling,
        "num_iters": num_iters,
        "wall_s": round(wall_s, 3),
        "attempted_env_steps": tot_attempted,
        "valid_env_steps": tot_valid,
        "attempted_fps": round(ran_attempted / max(1e-6, wall_s), 1),
        "effective_fps": round(tot_valid / max(1e-6, wall_s), 1) if start_iter == 0 else round(ran_attempted / max(1e-6, wall_s), 1),
        "profile_breakdown": prof_summary,
        "telemetry": env.get_telemetry_breakdown() if hasattr(env, "get_telemetry_breakdown") else {},
        "history": history,
        "trainer": trainer,
    }
