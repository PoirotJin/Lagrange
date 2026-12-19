#!/usr/bin/env python3
"""Shared Canonical GPU PPO + Exact Zero-Overflow CPU MuJoCo 4.1.0 Referee for 5-Engine E2E Comparison.

Used identically by all 5 Python virtual environments (Lagrange, mjlab, Newton, Genesis, Isaac Lab PhysX)
so there is ZERO optimizer / version / reward-scaling confounder across engines!
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

CANONICAL_G1_29_JOINTS: Tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

CANONICAL_GO1_12_JOINTS: Tuple[str, ...] = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)

G1_29_DEFAULT_Q: Dict[str, float] = {
    "left_hip_pitch_joint": -0.312, "left_knee_joint": 0.669, "left_ankle_pitch_joint": -0.363,
    "right_hip_pitch_joint": -0.312, "right_knee_joint": 0.669, "right_ankle_pitch_joint": -0.363,
    "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2, "left_elbow_joint": 0.6,
    "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.2, "right_elbow_joint": 0.6,
}

GO1_12_DEFAULT_Q: Dict[str, float] = {
    "FR_hip_joint": -0.1, "FR_thigh_joint": 0.8, "FR_calf_joint": -1.5,
    "FL_hip_joint": 0.1, "FL_thigh_joint": 0.8, "FL_calf_joint": -1.5,
    "RR_hip_joint": -0.1, "RR_thigh_joint": 1.0, "RR_calf_joint": -1.5,
    "RL_hip_joint": 0.1, "RL_thigh_joint": 1.0, "RL_calf_joint": -1.5,
}


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_cnt = float(x.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + delta.square() * (self.count * b_cnt / tot)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp_min(1e-6))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + self.eps), -10.0, 10.0)


class CanonicalActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: Sequence[int] = (256, 128, 64)) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        layers_a: List[nn.Module] = []
        layers_c: List[nn.Module] = []
        d_in = obs_dim
        for h in hidden:
            layers_a += [nn.Linear(d_in, h), nn.ELU()]
            layers_c += [nn.Linear(d_in, h), nn.ELU()]
            d_in = h
        layers_a.append(nn.Linear(d_in, act_dim))
        layers_c.append(nn.Linear(d_in, 1))
        self.actor = nn.Sequential(*layers_a)
        self.critic = nn.Sequential(*layers_c)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(0.8)))

    def act_and_value(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.obs_norm(obs)
        mu = self.actor(x)
        std = self.log_std.exp().clamp(0.05, 2.0).expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        logp = dist.log_prob(a).sum(dim=-1)
        val = self.critic(x).squeeze(-1)
        return a, logp, val, mu, std

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.obs_norm(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.obs_norm(obs)).squeeze(-1)


def train_canonical_ppo_wallclock(
    *,
    reset_fn: Callable[[], torch.Tensor],
    step_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    obs_dim: int,
    act_dim: int,
    num_envs: int,
    wall_budget_s: float = 180.0,
    horizon: int = 24,
    epochs: int = 5,
    minibatches: int = 4,
    lr: float = 1e-3,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.005,
    desired_kl: float = 0.01,
    device: str = "cuda:0",
    seed: int = 42,
) -> Dict[str, Any]:
    """Train CanonicalActorCritic for an EXACT wall-clock budget `wall_budget_s` (pure training loop).

    `step_fn(act)` returns `(obs, reward, terminated, truncated)` all on `device` (float/bool tensors).
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dev = torch.device(device)
    ac = CanonicalActorCritic(obs_dim, act_dim).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    cur_lr = lr

    obs = reset_fn()
    buf_obs = torch.zeros((horizon, num_envs, obs_dim), device=dev)
    buf_act = torch.zeros((horizon, num_envs, act_dim), device=dev)
    buf_logp = torch.zeros((horizon, num_envs), device=dev)
    buf_rew = torch.zeros((horizon, num_envs), device=dev)
    buf_val = torch.zeros((horizon, num_envs), device=dev)
    buf_term = torch.zeros((horizon, num_envs), device=dev)
    buf_done = torch.zeros((horizon, num_envs), device=dev)
    buf_mu = torch.zeros((horizon, num_envs, act_dim), device=dev)
    buf_std = torch.zeros((horizon, num_envs, act_dim), device=dev)

    history: List[Dict[str, Any]] = []
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    iters = 0
    total_steps = 0
    sim_s_acc = 0.0

    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= wall_budget_s and iters >= 5:
            break
        iters += 1
        t_sim0 = time.perf_counter()
        with torch.no_grad():
            for t in range(horizon):
                ac.obs_norm.update(obs)
                a, logp, val, mu, std = ac.act_and_value(obs)
                buf_obs[t] = obs
                buf_act[t] = a
                buf_logp[t] = logp
                buf_val[t] = val
                buf_mu[t] = mu
                buf_std[t] = std
                obs, rew, term, trunc = step_fn(a)
                # Guard against non-finite simulator outputs
                obs = torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
                rew = torch.nan_to_num(rew, nan=0.0, posinf=10.0, neginf=-10.0)
                buf_rew[t] = rew
                buf_term[t] = term.float()
                buf_done[t] = (term | trunc).float()
            last_val = ac.value(obs)
        torch.cuda.synchronize()
        sim_s_acc += time.perf_counter() - t_sim0
        total_steps += horizon * num_envs

        # GAE with proper timeout bootstrapping (bootstrap on trunc, zero only on true term)
        adv = torch.zeros_like(buf_rew)
        last_gae = torch.zeros(num_envs, device=dev)
        for t in reversed(range(horizon)):
            next_v = last_val if t == horizon - 1 else buf_val[t + 1]
            not_term = 1.0 - buf_term[t]
            not_done = 1.0 - buf_done[t]
            delta = buf_rew[t] + gamma * next_v * not_term - buf_val[t]
            last_gae = delta + gamma * lam * not_done * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        # Flatten and run PPO epochs
        N_tot = horizon * num_envs
        f_obs = buf_obs.view(N_tot, obs_dim)
        f_act = buf_act.view(N_tot, act_dim)
        f_logp = buf_logp.view(N_tot)
        f_adv = adv.view(N_tot)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = ret.view(N_tot)
        f_mu_old = buf_mu.view(N_tot, act_dim)
        f_std_old = buf_std.view(N_tot, act_dim)

        mb_sz = N_tot // minibatches
        kl_acc = 0.0
        kl_cnt = 0
        for _ in range(epochs):
            perm = torch.randperm(N_tot, device=dev)
            for mb in range(minibatches):
                idx = perm[mb * mb_sz : (mb + 1) * mb_sz]
                x = ac.obs_norm(f_obs[idx])
                mu = ac.actor(x)
                std = ac.log_std.exp().clamp(0.05, 2.0).expand_as(mu)
                dist = torch.distributions.Normal(mu, std)
                new_logp = dist.log_prob(f_act[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                val_pred = ac.critic(x).squeeze(-1)

                ratio = torch.exp((new_logp - f_logp[idx]).clamp(-5.0, 5.0))
                surr1 = ratio * f_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * f_adv[idx]
                loss_pi = -torch.min(surr1, surr2).mean()
                loss_v = (val_pred - f_ret[idx]).square().mean()
                loss = loss_pi + 0.5 * loss_v - ent_coef * ent

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

                with torch.no_grad():
                    kl = (
                        torch.log(std / f_std_old[idx].clamp_min(1e-5))
                        + (f_std_old[idx].square() + (f_mu_old[idx] - mu).square()) / (2.0 * std.square())
                        - 0.5
                    ).sum(dim=-1).mean()
                    kl_acc += float(kl.item())
                    kl_cnt += 1

        mean_kl = kl_acc / max(1, kl_cnt)
        if mean_kl > desired_kl * 2.0:
            cur_lr = max(1e-5, cur_lr / 1.5)
        elif mean_kl < desired_kl / 2.0:
            cur_lr = min(1e-2, cur_lr * 1.5)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        now = time.perf_counter() - t_start
        if iters == 1 or iters % 10 == 0 or now >= wall_budget_s:
            mean_r = float(buf_rew.mean().item())
            term_r = float(buf_term.mean().item())
            history.append({
                "iter": iters,
                "wall_s": round(now, 2),
                "total_steps": total_steps,
                "mean_step_rew": round(mean_r, 4),
                "term_rate": round(term_r, 5),
                "lr": round(cur_lr, 6),
            })

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_start
    return {
        "actor_critic_state": {k: v.detach().cpu() for k, v in ac.state_dict().items()},
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "iters": iters,
        "total_steps": total_steps,
        "wall_s": round(wall_s, 2),
        "sim_s": round(sim_s_acc, 2),
        "e2e_fps": round(total_steps / max(1e-6, wall_s), 1),
        "pure_sim_fps": round(total_steps / max(1e-6, sim_s_acc), 1),
        "history": history,
    }


def evaluate_in_cpu_mujoco_referee(
    *,
    ckpt_path: str,
    robot_kind: str,  # "g1" | "go1"
    xml_path: str,
    episodes_per_topo: int = 6,
) -> Dict[str, Any]:
    """Exact Zero-Overflow CPU MuJoCo 4.1.0 Referee evaluating ANY engine's trained policy zero-shot
    across 3 deterministic topologies: Flat, Rough Heightfield, and Box12 Clutter!
    """
    import mujoco
    from humalab.assets.robots import build_robot_spec, extract_robot_metadata, unitree_g1_29dof_cfg, unitree_go1_cfg
    from humalab.core.sim_env import _inject_tier1_and_tier2_props
    from humalab.terrain import HeightfieldTerrainCfg, build_multi_terrain_heightfield, inject_heightfield_into_spec

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ac = CanonicalActorCritic(int(ck["obs_dim"]), int(ck["act_dim"]))
    ac.load_state_dict(ck["actor_critic_state"])
    ac.eval()

    rcfg = unitree_g1_29dof_cfg(xml_path=xml_path, legs_only=False) if robot_kind == "g1" else unitree_go1_cfg(xml_path=xml_path)
    min_z = 0.42 if robot_kind == "g1" else 0.18
    canon_names = CANONICAL_G1_29_JOINTS if robot_kind == "g1" else CANONICAL_GO1_12_JOINTS

    topo_results: Dict[str, Any] = {}
    all_rets, all_vrmse, all_alive, all_prog = [], [], [], []
    for topo_name, tkind, n_box in [("flat", "flat", 0), ("rough", "rough", 0), ("clutter_box12", "flat", 12)]:
        spec = build_robot_spec(rcfg)
        tcfg = HeightfieldTerrainCfg(kind=tkind, rough_amplitude=0.035, seed=777)
        z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
        inject_heightfield_into_spec(spec, tcfg, z_map, hx, hy)
        if n_box > 0:
            _inject_tier1_and_tier2_props(spec, n_box, False)
        mjm = spec.compile()
        meta = extract_robot_metadata(mjm, rcfg)
        mjd = mujoco.MjData(mjm)
        # Map canonical joint order -> MuJoCo actuator order
        perm = np.array([meta.joint_names.index(n) for n in canon_names], dtype=np.int64)
        inv_perm = np.argsort(perm)
        box_qstarts = [
            int(mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")])
            for s in range(n_box)
        ]

        rets, vrmses, alives, progs = [], [], [], []
        for ep in range(episodes_per_topo):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[:] = meta.default_qpos
            mjd.qvel[:] = 0.0
            if tkind == "rough":
                mjd.qpos[meta.root_qpos_adr + 2] += 0.04
            for s_idx, qid in enumerate(box_qstarts):
                mjd.qpos[qid + 0] = 0.85 + 0.38 * (s_idx % 4)
                mjd.qpos[qid + 1] = -0.50 + 0.48 * (s_idx // 4)
                mjd.qpos[qid + 2] = 0.14
                mjd.qpos[qid + 3 : qid + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(mjm, mjd)
            cmd = np.array([0.60 + 0.05 * (ep % 3), 0.0, 0.0], dtype=np.float32)
            last_act = np.zeros(len(canon_names), dtype=np.float32)
            ret = 0.0
            v_sq = []
            alive = 0
            x0 = float(mjd.qpos[meta.root_qpos_adr + 0])
            for _ in range(250):
                q_wxyz = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
                rmat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(rmat, q_wxyz)
                R = rmat.reshape(3, 3)
                ang_b = mjd.qvel[meta.root_qvel_adr + 3 : meta.root_qvel_adr + 6].astype(np.float32)
                pgrav = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
                q_j = mjd.qpos[meta.joint_qpos_ids][perm].astype(np.float32)
                dq_j = mjd.qvel[meta.joint_qvel_ids][perm].astype(np.float32)
                q_def_c = meta.default_joint_pos[perm].astype(np.float32)
                obs_np = np.concatenate([ang_b * 0.25, pgrav, cmd, q_j - q_def_c, dq_j * 0.05, last_act])
                with torch.no_grad():
                    act_c = ac.act_deterministic(torch.from_numpy(obs_np).unsqueeze(0))[0].numpy()
                act_c = np.clip(act_c, -4.0, 4.0)
                act_m = act_c[inv_perm]
                q_tgt = meta.default_joint_pos + meta.action_scale * act_m
                for _ in range(4):
                    q_cur = mjd.qpos[meta.joint_qpos_ids]
                    dq_cur = mjd.qvel[meta.joint_qvel_ids]
                    tau = meta.kp * (q_tgt - q_cur) - meta.kd * dq_cur
                    mjd.ctrl[:] = np.clip(tau, -meta.effort_limit, meta.effort_limit)
                    mujoco.mj_step(mjm, mjd)
                last_act = act_c

                q_wxyz2 = mjd.qpos[meta.root_qpos_adr + 3 : meta.root_qpos_adr + 7]
                mujoco.mju_quat2Mat(rmat, q_wxyz2)
                R2 = rmat.reshape(3, 3)
                lin_b2 = (R2.T @ mjd.qvel[meta.root_qvel_adr : meta.root_qvel_adr + 3]).astype(np.float32)
                pgrav2 = (R2.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
                err2 = float(np.sum((lin_b2[:2] - cmd[:2]) ** 2))
                v_sq.append(err2)
                ret += 2.0 * math.exp(-err2 / 0.25) + 0.5
                alive += 1
                if mjd.qpos[meta.root_qpos_adr + 2] < min_z or pgrav2[2] > -0.45:
                    break
            rets.append(ret)
            vrmses.append(math.sqrt(sum(v_sq) / max(1, len(v_sq))))
            alives.append(alive / 250.0)
            progs.append(float(mjd.qpos[meta.root_qpos_adr + 0]) - x0)
        topo_results[topo_name] = {
            "return": round(float(np.mean(rets)), 2),
            "vel_rmse": round(float(np.mean(vrmses)), 4),
            "alive_pct": round(100.0 * float(np.mean(alives)), 1),
            "forward_m": round(float(np.mean(progs)), 3),
        }
        all_rets.extend(rets)
        all_vrmse.extend(vrmses)
        all_alive.extend(alives)
        all_prog.extend(progs)

    return {
        "overall_return": round(float(np.mean(all_rets)), 2),
        "overall_vel_rmse": round(float(np.mean(all_vrmse)), 4),
        "overall_alive_pct": round(100.0 * float(np.mean(all_alive)), 1),
        "overall_forward_m": round(float(np.mean(all_prog)), 3),
        "per_topology": topo_results,
    }
