"""SuperMimic: Differentiable World Model + Short-Horizon BPTT Whole-Body Tracking on HumaLab.

Faithful reference implementation of the SuperMimic paradigm (Liao et al., CoRL Oral):
  1. Collects real rigid-body transitions ``(s_t, a_t, s_{t+1})`` from HumaLabManagerEnv
     (29-DoF G1 on MuJoCo Warp 4.1) into a GPU dynamics replay buffer.
  2. Trains a single lightweight, differentiable residual world model
     ``s_hat_{t+1} = s_t + f_phi(s_t, a_t)`` on multi-step rollout consistency loss.
  3. Trains the whole-body tracking policy ``pi_theta(s_t, s_ref_{t+1})`` via **analytic
     Backpropagation-Through-Time (BPTT)** across short imagined rollouts (H=8..12 steps)
     directly through the differentiable world model!
  4. Evaluates & collects fresh on-policy trajectories in the real MuJoCo Warp simulator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..motion.motion_lib import GPUMotionLibrary, quat_rotate_inverse


@dataclass
class SuperMimicConfig:
    num_iters: int = 80
    real_rollout_steps: int = 16
    wm_updates_per_iter: int = 16
    wm_batch_size: int = 1024
    wm_lr: float = 5e-4
    bptt_updates_per_iter: int = 8
    bptt_horizon: int = 8
    bptt_batch_size: int = 512
    policy_lr: float = 3e-4
    gamma: float = 0.98
    wm_hidden: int = 512
    policy_hidden: int = 256
    replay_capacity: int = 131072


def extract_compact_dyn_state(env: Any) -> torch.Tensor:
    """Differentiable compact dynamics state vector (size = 10 + 2 * nu):
    ``[root_z (1), proj_grav (3), lin_vel_b (3), ang_vel_b (3), dof_pos (nu), dof_vel (nu)]``.
    """
    return torch.cat(
        [
            env.root_pos[:, 2:3],
            env.projected_gravity,
            env.root_lin_vel_b,
            env.root_ang_vel_b,
            env.joint_pos,
            env.joint_vel,
        ],
        dim=-1,
    )


def extract_ref_target(ref: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Reference target vector matching ``extract_compact_dyn_state`` layout."""
    grav = torch.zeros_like(ref["root_pos"])
    grav[:, 2] = -1.0
    proj_g = quat_rotate_inverse(ref["root_quat"], grav)
    lin_b = quat_rotate_inverse(ref["root_quat"], ref["root_lin_vel"])
    return torch.cat(
        [
            ref["root_pos"][:, 2:3],
            proj_g,
            lin_b,
            ref["root_ang_vel"],
            ref["dof_pos"],
            ref["dof_vel"],
        ],
        dim=-1,
    )


class DifferentiableWorldModel(nn.Module):
    """Residual MLP differentiable rigid-body dynamics model: s_{t+1} = s_t + delta(s_t, a_t)."""

    def __init__(self, state_dim: int, act_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(state_dim))
        self.register_buffer("s_std", torch.ones(state_dim))
        self.net = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, state_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @torch.no_grad()
    def update_stats(self, states: torch.Tensor, ema: float = 0.05) -> None:
        finite = torch.isfinite(states).all(dim=-1)
        sv = states[finite]
        if sv.shape[0] < 2:
            return
        b_mean = sv.mean(dim=0)
        b_std = sv.std(dim=0, unbiased=False).clamp(min=1e-2)
        if not hasattr(self, "_stats_initialized") or not self._stats_initialized:
            self.s_mean.copy_(b_mean)
            self.s_std.copy_(b_std)
            self._stats_initialized = True
        else:
            # Smooth EMA update prevents sudden input-scale drift for learned weights (P1-15)
            self.s_mean.mul_(1.0 - ema).add_(b_mean * ema)
            self.s_std.mul_(1.0 - ema).add_(b_std * ema)

    def step(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        s_norm = torch.clamp((state - self.s_mean) / self.s_std, -8.0, 8.0)
        delta = self.net(torch.cat([s_norm, action], dim=-1))
        # Smooth tanh soft-bounding preserves non-zero BPTT gradients on fast joint motions (P1-15)
        return state + 5.0 * torch.tanh(delta / 5.0)


class SuperMimicTrackingPolicy(nn.Module):
    """Whole-body tracking policy mapping ``(s_t, s_ref_{t+1} - s_t) -> action``."""

    def __init__(self, state_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, act_dim),
        )
        nn.init.uniform_(self.net[-1].weight, -0.02, 0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state: torch.Tensor, ref_next: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([state, ref_next - state], dim=-1)
        return 2.0 * torch.tanh(self.net(inp) * 0.5)


def _differentiable_tracking_loss(
    state: torch.Tensor,
    ref_target: torch.Tensor,
    action: torch.Tensor,
    nu: int,
) -> torch.Tensor:
    """Smooth differentiable whole-body tracking loss (SuperMimic BPTT objective)."""
    z_err = (state[:, 0] - ref_target[:, 0]).pow(2)
    grav_err = (state[:, 1:4] - ref_target[:, 1:4]).pow(2).sum(dim=-1)
    lin_err = (state[:, 4:7] - ref_target[:, 4:7]).pow(2).sum(dim=-1)
    ang_err = (state[:, 7:10] - ref_target[:, 7:10]).pow(2).sum(dim=-1)
    q_err = (state[:, 10 : 10 + nu] - ref_target[:, 10 : 10 + nu]).pow(2).mean(dim=-1)
    qd_err = (state[:, 10 + nu : 10 + 2 * nu] - ref_target[:, 10 + nu : 10 + 2 * nu]).pow(2).mean(dim=-1)
    act_reg = action.pow(2).mean(dim=-1)
    return 10.0 * z_err + 4.0 * grav_err + 1.0 * lin_err + 0.3 * ang_err + 6.0 * q_err + 0.15 * qd_err + 0.02 * act_reg


def train_supermimic(
    env: Any,
    motion_lib: GPUMotionLibrary,
    cfg: Optional[SuperMimicConfig] = None,
) -> Dict[str, Any]:
    """Jointly train DifferentiableWorldModel + BPTT Tracking Policy on HumaLabManagerEnv."""
    cfg = cfg or SuperMimicConfig()
    if cfg.wm_updates_per_iter < 1 or cfg.bptt_updates_per_iter < 1 or cfg.bptt_horizon < 1 or cfg.replay_capacity < 64:
        raise ValueError(f"Invalid SuperMimicConfig: {cfg}")
    dev = env.device
    nu = int(env.num_actions)

    env.reset()
    s_cur = extract_compact_dyn_state(env)
    state_dim = int(s_cur.shape[-1])

    wm = DifferentiableWorldModel(state_dim, nu, hidden=cfg.wm_hidden).to(dev)
    policy = SuperMimicTrackingPolicy(state_dim, nu, hidden=cfg.policy_hidden).to(dev)
    opt_wm = torch.optim.AdamW(wm.parameters(), lr=cfg.wm_lr, weight_decay=1e-4)
    opt_pol = torch.optim.AdamW(policy.parameters(), lr=cfg.policy_lr, weight_decay=1e-4)

    # GPU dynamics replay buffer: (s_t, a_t, s_{t+1}, a_{t+1}, s_{t+2}, has_next, motion_id, motion_time)
    cap = int(cfg.replay_capacity)
    min_start = min(256, max(32, cap // 2))
    buf_s = torch.zeros((cap, state_dim), device=dev)
    buf_a = torch.zeros((cap, nu), device=dev)
    buf_ns = torch.zeros((cap, state_dim), device=dev)
    buf_mid = torch.zeros((cap,), dtype=torch.long, device=dev)
    buf_t = torch.zeros((cap,), device=dev)
    ptr = 0
    size = 0

    def _push_ring(sv: torch.Tensor, av: torch.Tensor, nsv: torch.Tensor, mv: torch.Tensor, tv: torch.Tensor) -> None:
        nonlocal ptr, size
        n = int(sv.shape[0])
        if n == 0:
            return
        if n >= cap:
            buf_s.copy_(sv[-cap:])
            buf_a.copy_(av[-cap:])
            buf_ns.copy_(nsv[-cap:])
            buf_mid.copy_(mv[-cap:])
            buf_t.copy_(tv[-cap:])
            ptr = 0
            size = cap
            return
        end = ptr + n
        if end <= cap:
            buf_s[ptr:end] = sv
            buf_a[ptr:end] = av
            buf_ns[ptr:end] = nsv
            buf_mid[ptr:end] = mv
            buf_t[ptr:end] = tv
        else:
            first = cap - ptr
            rem = n - first
            buf_s[ptr:] = sv[:first]
            buf_a[ptr:] = av[:first]
            buf_ns[ptr:] = nsv[:first]
            buf_mid[ptr:] = mv[:first]
            buf_t[ptr:] = tv[:first]
            buf_s[:rem] = sv[first:]
            buf_a[:rem] = av[first:]
            buf_ns[:rem] = nsv[first:]
            buf_mid[:rem] = mv[first:]
            buf_t[:rem] = tv[first:]
        ptr = end % cap
        size = min(cap, size + n)

    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()
    real_sim_steps = 0
    imagined_steps = 0

    for it in range(1, cfg.num_iters + 1):
        # 1. Collect real MuJoCo Warp transitions with small exploration noise
        expl_std = max(0.05, 0.25 * (1.0 - it / (cfg.num_iters + 1)))
        real_q_err_sum = 0.0
        real_rew_sum = 0.0
        # Keep short contiguous rollout window for multi-step (2-step) WM consistency loss (P1-15)
        seq_s: List[torch.Tensor] = []
        seq_a: List[torch.Tensor] = []
        seq_ns: List[torch.Tensor] = []
        seq_cont: List[torch.Tensor] = []

        with torch.no_grad():
            for _ in range(cfg.real_rollout_steps):
                s_now = extract_compact_dyn_state(env)
                m_ids = env.motion_ids.clone()
                m_ts = env.motion_times.clone()
                ref_cur_pre = env.ref_state
                # Measure real_dof_rmse BEFORE auto-reset so frequent failures cannot beautify RMSE (P1-29)
                real_q_err_sum += float(torch.sqrt(torch.mean((env.joint_pos - ref_cur_pre["dof_pos"]) ** 2)).item())

                ref_next = extract_ref_target(motion_lib.query(m_ids, m_ts + env.dt))
                act = policy(s_now, ref_next) + torch.randn((env.num_envs, nu), device=dev) * expl_std
                act = torch.clamp(act, -3.0, 3.0)

                _, rew, term, trunc, ex = env.step(act)
                s_next = extract_compact_dyn_state(env)
                real_sim_steps += env.num_envs
                step_valid = ex.get("step_valid_mask", torch.ones(env.num_envs, dtype=torch.bool, device=dev)).bool()

                # Only store non-reset finite valid transitions so world model sees clean continuous dynamics
                cont_valid = (~(term | trunc)) & step_valid & torch.isfinite(s_now).all(-1) & torch.isfinite(s_next).all(-1)
                seq_s.append(s_now)
                seq_a.append(act)
                seq_ns.append(s_next)
                seq_cont.append(cont_valid)
                if cont_valid.any():
                    _push_ring(s_now[cont_valid], act[cont_valid], s_next[cont_valid], m_ids[cont_valid], m_ts[cont_valid])

                real_rew_sum += float(rew.mean().item())

        if size < min_start:
            continue

        # Build 2-step contiguous trajectories from current rollout for multi-step WM rollout consistency
        ms_s0_list, ms_a0_list, ms_a1_list, ms_s1_list, ms_s2_list = [], [], [], [], []
        for k in range(len(seq_s) - 1):
            pair_ok = seq_cont[k] & seq_cont[k + 1]
            if pair_ok.any():
                ms_s0_list.append(seq_s[k][pair_ok])
                ms_a0_list.append(seq_a[k][pair_ok])
                ms_a1_list.append(seq_a[k + 1][pair_ok])
                ms_s1_list.append(seq_ns[k][pair_ok])
                ms_s2_list.append(seq_ns[k + 1][pair_ok])
        has_ms = len(ms_s0_list) > 0
        if has_ms:
            ms_s0 = torch.cat(ms_s0_list, dim=0)
            ms_a0 = torch.cat(ms_a0_list, dim=0)
            ms_a1 = torch.cat(ms_a1_list, dim=0)
            ms_s1 = torch.cat(ms_s1_list, dim=0)
            ms_s2 = torch.cat(ms_s2_list, dim=0)

        # 2. Fit Differentiable World Model (1-step replay + 2-step rollout consistency loss, P1-15)
        wm.update_stats(buf_s[:size])
        wm_loss_acc = 0.0
        for _ in range(cfg.wm_updates_per_iter):
            bs = min(cfg.wm_batch_size, size)
            idx = torch.randint(0, size, (bs,), device=dev)
            pred_ns = wm.step(buf_s[idx], buf_a[idx])
            err = (pred_ns - buf_ns[idx]) / wm.s_std
            wm_loss = F.smooth_l1_loss(err, torch.zeros_like(err))
            if has_ms:
                m_bs = min(cfg.wm_batch_size // 2, int(ms_s0.shape[0]))
                mi = torch.randint(0, int(ms_s0.shape[0]), (m_bs,), device=dev)
                p1 = wm.step(ms_s0[mi], ms_a0[mi])
                p2 = wm.step(p1, ms_a1[mi])
                e1 = (p1 - ms_s1[mi]) / wm.s_std
                e2 = (p2 - ms_s2[mi]) / wm.s_std
                wm_loss = 0.5 * wm_loss + 0.25 * F.smooth_l1_loss(e1, torch.zeros_like(e1)) + 0.25 * F.smooth_l1_loss(e2, torch.zeros_like(e2))
            opt_wm.zero_grad(set_to_none=True)
            wm_loss.backward()
            nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
            opt_wm.step()
            wm_loss_acc += float(wm_loss.item())
        wm_loss_acc /= cfg.wm_updates_per_iter

        # 3. Analytic BPTT Policy Optimization through Frozen Differentiable World Model!
        for p in wm.parameters():
            p.requires_grad_(False)
        bptt_loss_acc = 0.0
        for _ in range(cfg.bptt_updates_per_iter):
            bs = min(cfg.bptt_batch_size, size)
            idx = torch.randint(0, size, (bs,), device=dev)
            s_hat = buf_s[idx].detach()
            m_id = buf_mid[idx]
            m_t = buf_t[idx]

            total_loss = torch.zeros(bs, device=dev)
            discount = 1.0
            for h in range(cfg.bptt_horizon):
                t_next = m_t + (h + 1) * env.dt
                ref_next = extract_ref_target(motion_lib.query(m_id, t_next))
                a_hat = policy(s_hat, ref_next)
                s_hat = wm.step(s_hat, a_hat)
                step_loss = _differentiable_tracking_loss(s_hat, ref_next, a_hat, nu)
                total_loss = total_loss + discount * step_loss
                discount *= cfg.gamma
                imagined_steps += bs

            loss_pol = total_loss.mean() / cfg.bptt_horizon
            opt_pol.zero_grad()
            loss_pol.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt_pol.step()
            bptt_loss_acc += float(loss_pol.item())
        for p in wm.parameters():
            p.requires_grad_(True)
        bptt_loss_acc /= cfg.bptt_updates_per_iter

        if it == 1 or it % max(1, cfg.num_iters // 6) == 0 or it == cfg.num_iters:
            history.append(
                {
                    "iter": float(it),
                    "real_dof_rmse": real_q_err_sum / cfg.real_rollout_steps,
                    "real_step_rew": real_rew_sum / cfg.real_rollout_steps,
                    "wm_loss": wm_loss_acc,
                    "bptt_loss": bptt_loss_acc,
                }
            )

    wall_s = time.perf_counter() - t0

    def _eval_policy_fn(
        _obs: torch.Tensor,
        eval_env: Optional[Any] = None,
        state: Optional[torch.Tensor] = None,
        ref_next: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate tracking policy on explicit (state, ref_next) or explicit eval_env (P1-30)."""
        with torch.no_grad():
            if state is not None and ref_next is not None:
                return policy(state, ref_next)
            target_env = eval_env if eval_env is not None else env
            s_now = extract_compact_dyn_state(target_env)
            r_next = extract_ref_target(motion_lib.query(target_env.motion_ids, target_env.motion_times + target_env.dt))
            return policy(s_now, r_next)

    return {
        "wall_s": wall_s,
        "real_sim_steps": real_sim_steps,
        "imagined_bptt_steps": imagined_steps,
        "effective_total_fps": (real_sim_steps + imagined_steps) / max(1e-6, wall_s),
        "history": history,
        "world_model": wm,
        "policy": policy,
        "policy_fn": _eval_policy_fn,
    }
