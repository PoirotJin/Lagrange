"""Adversarial Motion Priors (AMP, Peng et al.) trainer over Lagrange v1.4 + GPUMotionLibrary.

v1.4 Correctness Guarantees:
  - Full DDP initialization via ``broadcast_parameters`` (weights + RunningNorm buffers)
  - DDP-synchronized ``RunningNorm`` across ranks, FROZEN during rollout + PPO update (ratio==1 at step 0!)
  - Exact 4-state GAE using ``V(final_critic_obs)`` on pure timeouts and excluding invalid/overflowed steps
  - Capacity-safe ring buffer accepting only finite valid transitions (never poisons discriminator)
  - DDP gradient sync BEFORE global gradient clipping, with deterministic collective order
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ..contact.telemetry import GAEOverflowGuard
from ..motion.motion_lib import GPUMotionLibrary
from ..train.ddp import DDPContext, broadcast_parameters, sync_gradients


@dataclass
class AMPConfig:
    num_iters: int = 120
    horizon: int = 24
    task_reward_weight: float = 0.5
    style_reward_weight: float = 0.5
    disc_lr: float = 1e-4
    disc_batch_size: int = 1024
    disc_updates_per_iter: int = 4
    disc_grad_penalty: float = 5.0
    policy_lr: float = 3e-4
    ppo_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.005
    hidden_dims: Tuple[int, ...] = (256, 256)
    disc_hidden_dims: Tuple[int, ...] = (256, 256)
    replay_capacity: int = 32768


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor, ddp_ctx: Optional[DDPContext] = None) -> None:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        finite_mask = torch.isfinite(x).all(dim=-1)
        x_valid = x[finite_mask]
        local_n = int(x_valid.shape[0])
        if local_n > 0:
            local_sum = x_valid.sum(dim=0, dtype=torch.float64)
            local_sq = (x_valid.to(torch.float64) ** 2).sum(dim=0)
        else:
            local_sum = torch.zeros(self.mean.shape[0], dtype=torch.float64, device=self.mean.device)
            local_sq = torch.zeros(self.mean.shape[0], dtype=torch.float64, device=self.mean.device)

        if ddp_ctx is not None and ddp_ctx.enabled and ddp_ctx.world_size > 1:
            packed = torch.cat(
                [
                    torch.tensor([float(local_n)], dtype=torch.float64, device=self.mean.device),
                    local_sum.to(self.mean.device),
                    local_sq.to(self.mean.device),
                ]
            )
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            b_count = float(packed[0].item())
            d = self.mean.shape[0]
            g_sum = packed[1 : 1 + d]
            g_sq = packed[1 + d : 1 + 2 * d]
        else:
            b_count = float(local_n)
            g_sum = local_sum.to(self.mean.device)
            g_sq = local_sq.to(self.mean.device)

        if b_count <= 0.0:
            return
        b_mean = (g_sum / b_count).to(self.mean.dtype)
        b_var = torch.clamp((g_sq / b_count) - b_mean.to(torch.float64) ** 2, min=0.0).to(self.var.dtype)
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean.add_(delta * (b_count / tot))
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + delta.pow(2) * self.count * b_count / tot
        self.var.copy_(torch.clamp(m2 / tot, min=1e-8))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + self.eps), -5.0, 5.0)


def _ring_push(
    buf: torch.Tensor,
    ptr: int,
    size: int,
    batch: torch.Tensor,
) -> Tuple[int, int]:
    """Capacity-safe ring buffer append handling batches larger than buffer capacity (N32)."""
    n = int(batch.shape[0])
    if n == 0:
        return ptr, size
    cap = int(buf.shape[0])
    if n >= cap:
        buf.copy_(batch[-cap:])
        return 0, cap
    end = ptr + n
    if end <= cap:
        buf[ptr:end] = batch
    else:
        first = cap - ptr
        buf[ptr:] = batch[:first]
        buf[: end - cap] = batch[first:]
    return end % cap, min(cap, size + n)


class AMPDiscriminator(nn.Module):
    """Least-Squares GAN Discriminator over concatenated (s_t, s_{t+1}) motion transitions."""

    def __init__(self, amp_trans_dim: int, hidden_dims: Tuple[int, ...] = (256, 256)) -> None:
        super().__init__()
        self.norm = RunningNorm(amp_trans_dim)
        layers: List[nn.Module] = []
        d = amp_trans_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(d, h), nn.ELU()])
            d = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(self.norm(x))).squeeze(-1)

    @torch.no_grad()
    def style_reward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.clamp(1.0 - 0.25 * (logits - 1.0) ** 2, min=0.0)


class AMPActorCritic(nn.Module):
    def __init__(self, obs_dim: int, critic_dim: int, act_dim: int, hidden_dims: Tuple[int, ...] = (256, 256)) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        self.critic_norm = RunningNorm(critic_dim)

        def _mlp(in_d: int, out_d: int) -> nn.Sequential:
            layers: List[nn.Module] = []
            d = in_d
            for h in hidden_dims:
                layers.extend([nn.Linear(d, h), nn.ELU()])
                d = h
            layers.append(nn.Linear(d, out_d))
            return nn.Sequential(*layers)

        self.actor_mean = _mlp(obs_dim, act_dim)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.7))
        self.critic = _mlp(critic_dim, 1)

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.obs_norm(obs))
        std = torch.exp(torch.clamp(self.actor_logstd, -3.0, 0.5))
        dist_n = torch.distributions.Normal(mean, std)
        if deterministic:
            return mean, dist_n.log_prob(mean).sum(dim=-1)
        act = dist_n.sample()
        return act, dist_n.log_prob(act).sum(dim=-1)

    def evaluate(
        self, obs: torch.Tensor, cobs: torch.Tensor, act: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.obs_norm(obs))
        std = torch.exp(torch.clamp(self.actor_logstd, -3.0, 0.5))
        dist_n = torch.distributions.Normal(mean, std)
        logp = dist_n.log_prob(act).sum(dim=-1)
        ent = dist_n.entropy().sum(dim=-1)
        val = self.critic(self.critic_norm(cobs)).squeeze(-1)
        return logp, ent, val

    def value(self, cobs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(cobs)).squeeze(-1)


def train_amp(
    env: Any,
    motion_lib: GPUMotionLibrary,
    cfg: Optional[AMPConfig] = None,
    ddp_ctx: Optional[DDPContext] = None,
) -> Dict[str, Any]:
    """Train an AMP policy + discriminator directly on any HumaLabManagerEnv or HumaLabBucketedEnv."""
    cfg = cfg or AMPConfig()
    if cfg.horizon < 1 or cfg.num_minibatches < 1 or cfg.ppo_epochs < 1 or cfg.disc_updates_per_iter < 0:
        raise ValueError(f"Invalid AMPConfig counts: {cfg}")

    dev = env.device
    obs, extras = env.reset()
    cobs = extras["observations"].get("critic", obs)

    # Ensure pre-reset final_critic_obs is captured for exact 4-state GAE timeout bootstrapping
    for _cand in [env, *(getattr(env, "envs", ()) or ()), getattr(env, "_env", None)]:
        _c_cfg = getattr(_cand, "cfg", None)
        if _c_cfg is not None and hasattr(_c_cfg, "compute_pre_reset_obs") and not bool(_c_cfg.compute_pre_reset_obs):
            _c_cfg.compute_pre_reset_obs = True
            if hasattr(_cand, "_can_masked_reset"):
                _cand._can_masked_reset = False

    # Probe AMP transition dim from expert library (ensure device alignment)
    expert_probe = motion_lib.sample_amp_transitions(8, dt=env.dt).to(dev)
    amp_trans_dim = int(expert_probe.shape[-1])

    ac = AMPActorCritic(env.num_obs, env.num_privileged_obs, env.num_actions, cfg.hidden_dims).to(dev)
    disc = AMPDiscriminator(amp_trans_dim, cfg.disc_hidden_dims).to(dev)
    # Broadcast parameters AND RunningNorm buffers across all DDP ranks before iter 1 (P0-13)
    if ddp_ctx is not None:
        broadcast_parameters(ac, ddp_ctx)
        broadcast_parameters(disc, ddp_ctx)

    opt_ac = torch.optim.Adam(ac.parameters(), lr=cfg.policy_lr)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=cfg.disc_lr)

    buf_cap = max(256, int(cfg.replay_capacity))
    policy_amp_buf = torch.zeros((buf_cap, amp_trans_dim), device=dev)
    buf_ptr = 0
    buf_size = 0

    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for it in range(1, cfg.num_iters + 1):
        obs_b = torch.zeros((cfg.horizon, env.num_envs, env.num_obs), device=dev)
        cobs_b = torch.zeros((cfg.horizon, env.num_envs, env.num_privileged_obs), device=dev)
        act_b = torch.zeros((cfg.horizon, env.num_envs, env.num_actions), device=dev)
        logp_b = torch.zeros((cfg.horizon, env.num_envs), device=dev)
        val_b = torch.zeros((cfg.horizon, env.num_envs), device=dev)
        final_val_b = torch.zeros((cfg.horizon, env.num_envs), device=dev)
        rew_b = torch.zeros((cfg.horizon, env.num_envs), device=dev)
        term_b = torch.zeros((cfg.horizon, env.num_envs), dtype=torch.bool, device=dev)
        trunc_b = torch.zeros((cfg.horizon, env.num_envs), dtype=torch.bool, device=dev)
        valid_b = torch.zeros((cfg.horizon, env.num_envs), dtype=torch.bool, device=dev)
        task_r_sum = 0.0
        style_r_sum = 0.0

        # Rollout with FROZEN obs_norm / critic_norm so logp_b and PPO epoch 0 match identically (P1-10)
        with torch.no_grad():
            for t in range(cfg.horizon):
                obs_b[t] = obs
                cobs_b[t] = cobs
                act, logp = ac.act(obs)
                val = ac.value(cobs)
                act_b[t] = act
                logp_b[t] = logp
                val_b[t] = val

                obs, task_rew, term, trunc, ex = env.step(act)
                cobs = ex["observations"].get("critic", obs)
                step_valid = ex.get("step_valid_mask", torch.ones(env.num_envs, dtype=torch.bool, device=dev)).bool()
                amp_tr = ex["amp_transition"]

                # Filter valid finite AMP transitions before replay insertion & style reward (P0-10)
                amp_ok = step_valid & torch.isfinite(amp_tr).all(dim=-1)
                valid_tr = amp_tr[amp_ok]
                if valid_tr.numel() > 0:
                    buf_ptr, buf_size = _ring_push(policy_amp_buf, buf_ptr, buf_size, valid_tr)

                safe_amp_tr = torch.where(amp_ok.unsqueeze(-1), amp_tr, torch.zeros_like(amp_tr))
                style_rew = torch.where(amp_ok, disc.style_reward(safe_amp_tr) * env.dt, torch.zeros_like(task_rew))
                blended = cfg.task_reward_weight * task_rew + cfg.style_reward_weight * style_rew
                rew_b[t] = torch.where(amp_ok, blended, torch.zeros_like(blended))
                term_b[t] = term.bool()
                trunc_b[t] = trunc.bool()
                valid_b[t] = amp_ok

                fin_cobs = ex.get("final_critic_obs", cobs)
                final_val_b[t] = ac.value(fin_cobs)

                if amp_ok.any():
                    task_r_sum += float(task_rew[amp_ok].mean().item())
                    style_r_sum += float(style_rew[amp_ok].mean().item())

            last_val = ac.value(cobs)
            next_val_b = torch.empty_like(val_b)
            if cfg.horizon > 1:
                next_val_b[:-1] = val_b[1:]
            next_val_b[-1] = last_val

            # Exact 4-state GAE using V(final_critic_obs) on pure timeouts and cutting chain on done/invalid (P0-14)
            adv_b, ret_b, loss_mask_b = GAEOverflowGuard.compute_gae(
                rewards=rew_b,
                values=val_b,
                next_values=next_val_b,
                terminated=term_b,
                truncated=trunc_b,
                step_valid_mask=valid_b,
                gamma=cfg.gamma,
                lam=cfg.gae_lambda,
                final_values=final_val_b,
            )

        # 1. Update AMP Discriminator (LSGAN + R1 Gradient Penalty)
        # Globally coordinate across DDP ranks so no rank enters/skips all_reduce alone (prevents deadlock).
        disc_loss_val = 0.0
        expert_acc = 0.0
        policy_acc = 0.0
        can_update_disc = (cfg.disc_updates_per_iter > 0) and (buf_size > 0)
        if cfg.disc_updates_per_iter > 0 and ddp_ctx is not None and getattr(ddp_ctx, "world_size", 1) > 1:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                min_buf_t = torch.tensor([int(buf_size)], dtype=torch.int64, device=dev)
                dist.all_reduce(min_buf_t, op=dist.ReduceOp.MIN)
                can_update_disc = int(min_buf_t.item()) > 0
        if can_update_disc:
            for _ in range(cfg.disc_updates_per_iter):
                bs = min(cfg.disc_batch_size, buf_size)
                p_idx = torch.randint(0, buf_size, (bs,), device=dev)
                pol_batch = policy_amp_buf[p_idx]
                exp_batch = motion_lib.sample_amp_transitions(bs, dt=env.dt).to(dev)

                disc.norm.update(torch.cat([pol_batch, exp_batch], dim=0), ddp_ctx=ddp_ctx)
                exp_in = exp_batch.detach().requires_grad_(True)
                d_exp = disc(exp_in)
                d_pol = disc(pol_batch.detach())

                loss_exp = torch.mean((d_exp - 1.0) ** 2)
                loss_pol = torch.mean((d_pol + 1.0) ** 2)
                grad_exp = torch.autograd.grad(
                    outputs=d_exp.sum(), inputs=exp_in, create_graph=True, retain_graph=True
                )[0]
                grad_pen = torch.mean(grad_exp.pow(2).sum(dim=-1))
                d_loss = 0.5 * (loss_exp + loss_pol) + cfg.disc_grad_penalty * grad_pen

                opt_disc.zero_grad(set_to_none=True)
                d_loss.backward()
                if ddp_ctx is not None:
                    sync_gradients(disc, ddp_ctx)
                opt_disc.step()

                disc_loss_val += float(d_loss.item())
                expert_acc += float((d_exp > 0.0).float().mean().item())
                policy_acc += float((d_pol < 0.0).float().mean().item())

            disc_loss_val /= cfg.disc_updates_per_iter
            expert_acc /= cfg.disc_updates_per_iter
            policy_acc /= cfg.disc_updates_per_iter

        # 2. PPO Update (stats frozen, valid rows only, DDP sync BEFORE clip, unbiased=False std)
        b_obs = obs_b.reshape(-1, env.num_obs)
        b_cobs = cobs_b.reshape(-1, env.num_privileged_obs)
        b_act = act_b.reshape(-1, env.num_actions)
        b_logp = logp_b.reshape(-1)
        b_adv = adv_b.reshape(-1)
        b_ret = ret_b.reshape(-1)
        b_valid = loss_mask_b.reshape(-1)

        if b_valid.any():
            adv_valid = b_adv[b_valid]
            adv_mean = adv_valid.mean()
            adv_std = adv_valid.std(unbiased=False) + 1e-8
            b_adv = torch.where(b_valid, (b_adv - adv_mean) / adv_std, torch.zeros_like(b_adv))

        total_n = int(b_obs.shape[0])
        mb_size = max(1, total_n // cfg.num_minibatches)
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(total_n, device=dev)
            for start in range(0, total_n, mb_size):
                raw_idx = perm[start : start + mb_size]
                idx = raw_idx[b_valid[raw_idx]]
                local_cnt = int(idx.numel())

                opt_ac.zero_grad(set_to_none=True)
                if local_cnt > 0:
                    new_logp, ent, new_v = ac.evaluate(b_obs[idx], b_cobs[idx], b_act[idx])
                    ratio = torch.exp(torch.clamp(new_logp - b_logp[idx], -10.0, 10.0))
                    surr1 = ratio * b_adv[idx]
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * b_adv[idx]
                    p_loss = -torch.min(surr1, surr2).mean()
                    v_loss = 0.5 * F.mse_loss(new_v, b_ret[idx])
                    loss = p_loss + 0.5 * v_loss - cfg.entropy_coef * ent.mean()
                    loss.backward()

                # Always enter DDP gradient sync in identical order; clip AFTER sync; skip only if global_cnt==0
                if ddp_ctx is not None:
                    global_cnt = sync_gradients(ac, ddp_ctx, local_sample_count=local_cnt)
                else:
                    global_cnt = local_cnt

                if global_cnt > 0:
                    nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                    opt_ac.step()

        # 3. Update actor/critic RunningNorm ONCE per iteration on valid observations (DDP-synchronized!)
        ac.obs_norm.update(b_obs[b_valid], ddp_ctx=ddp_ctx)
        ac.critic_norm.update(b_cobs[b_valid], ddp_ctx=ddp_ctx)

        if it == 1 or it % max(1, cfg.num_iters // 6) == 0 or it == cfg.num_iters:
            history.append(
                {
                    "iter": float(it),
                    "task_rew_per_step": task_r_sum / cfg.horizon,
                    "style_rew_per_step": style_r_sum / cfg.horizon,
                    "disc_loss": disc_loss_val,
                    "expert_acc": expert_acc,
                    "policy_acc": policy_acc,
                    "valid_frac": float(b_valid.float().mean().item()),
                }
            )

    wall_s = time.perf_counter() - t0
    total_steps = cfg.num_iters * cfg.horizon * env.num_envs
    return {
        "wall_s": wall_s,
        "e2e_fps": total_steps / max(1e-6, wall_s),
        "history": history,
        "actor_critic": ac,
        "discriminator": disc,
        "policy_fn": lambda o: ac.act(o, deterministic=True)[0],
    }
