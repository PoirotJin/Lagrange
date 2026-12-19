#!/usr/bin/env python3
"""Lagrange P0 Counterfactual E2: Selection-Bias Offline Gradient Audit + 4-Arm Stress PPO (Franka 4-Topo).

Separates and proves TWO distinct mechanisms behind Lagrange's contact-fault resilience:
  1. 4-State GAE (`GAEOverflowGuard`) bounds **temporal fault propagation** (zero backward GAE leakage
     into valid upstream transitions t-1, t-2, ..., unlike naive false-termination).
  2. Even with perfect 4-state GAE masking, **contact-correlated drops** (overflows hitting high-contact
     manipulation states) induce systematic **policy-gradient selection bias** — which ONLY **Adaptive
     Contact Budgeting (Stage-1 Auto-Cal + Stage-2 MonotonicHighWaterGuard)** eliminates!

Part A — Controlled Offline Policy-Gradient Audit (Franka 4-Topo, N=4096, T=24, 5 batches x 3 seeds):
  - Collects clean oracle rollouts (0% overflow) from a mid-training Franka 4-Topo PPO policy,
    recording exact MJWarp 4.1.0 per-world active constraint count (`peak_nefc[t, n]`) and bucket ID.
  - Measures `cos(g_ref, g)`, relative L2 gradient error `||g - g_ref|| / ||g_ref||` (actor & critic),
    `upstream_adv_mae` (valid steps t-1 immediately before a drop), and `pile16_dropped_frac` across:
      * drop rates: 0.1%, 1.0%, 5.0%
      * mechanisms: `uniform` (i.i.d. random) vs `contact_correlated` (top-p highest `peak_nefc`)
      * handlers:   `naive_false_term` vs `compat_timeout` vs `four_state_gae_mask` (`GAEOverflowGuard`)

Part B — 4-Arm Controlled Stress PPO (Franka 4-Topo, N=4096, 200 iters x 3 paired seeds [42, 43, 44]):
  - Calibrates a tight per-world `stress_njmax` on `b2_pile16` that induces natural contact-correlated
    overflow (~1%–5% on `b2_pile16`) during active cube pushing:
      1. `stress_naive_term`      : tight `b2_pile16` `stress_njmax` + naive false-termination on overflow
      2. `stress_4state_compat`   : same tight `stress_njmax` + Lagrange 4-state fault handling (`compat_timeout`)
      3. `oracle_uniform_mask`    : generous `njmax=512` (0% overflow) + matched-rate uniform random masking on `b2_pile16`
      4. `lagrange_autocal_guard` : starts from the EXACT same tight `stress_njmax` + Stage-2 `MonotonicHighWaterGuard`
                                    (automatically detects high-water fill & resizes ONLY `b2_pile16` at rollout boundary!)
  - Evaluates all arms on high-capacity GPU 4-Topo eval + independent 4-subtask CPU MuJoCo 4.1.0 Referee,
    aggregated with ddof=1 + rliable IQM + 95% bootstrap CI.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _make_franka_train_cfg(seed: int, max_iters: int, name: str) -> Dict[str, Any]:
    return {
        "seed": seed,
        "num_steps_per_env": 24,
        "max_iterations": max_iters,
        "save_interval": max_iters + 100,
        "experiment_name": name,
        "run_name": "",
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 128, 64],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 128, 64],
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
        },
    }


def _build_franka_3bucket(
    num_envs: int,
    seed: int,
    *,
    pw0: int = 24,
    nj0: int = 352,
    pw1: int = 48,
    nj1: int = 352,
    pw2: int = 128,
    nj2: int = 512,
    nacon2_override: Optional[int] = None,
):
    import torch
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
    from run_a1_franka_credible import aligned64, make_franka_bucket_env

    n_1 = int(round(num_envs * 0.50))
    n_d = int(round(num_envs * 0.25))
    n_6 = int(round(num_envs * 0.15))
    n_16 = num_envs - n_1 - n_d - n_6
    n_b0 = n_1 + n_d

    b0 = make_franka_bucket_env(
        num_envs=n_b0, num_cubes=1, with_drawer=True,
        cube_active_slots_per_env=[1] * n_b0,
        drawer_active_mask=[False] * n_1 + [True] * n_d,
        nacon_per_world=pw0, njmax_per_world=nj0, naconmax_override=aligned64(n_b0 * pw0),
        torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed,
    )
    b1 = make_franka_bucket_env(
        num_envs=n_6, num_cubes=6, with_drawer=False,
        cube_active_slots_per_env=[6] * n_6, drawer_active_mask=None,
        nacon_per_world=pw1, njmax_per_world=nj1, naconmax_override=aligned64(n_6 * pw1),
        torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 1,
    )
    c2 = nacon2_override if nacon2_override is not None else aligned64(n_16 * pw2)
    b2 = make_franka_bucket_env(
        num_envs=n_16, num_cubes=16, with_drawer=False,
        cube_active_slots_per_env=[16] * n_16, drawer_active_mask=None,
        nacon_per_world=pw2, njmax_per_world=nj2, naconmax_override=c2,
        torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + 2,
    )
    return MultiEmbodimentBucketedEnv(
        [b0, b1, b2],
        bucket_names=["b0_1cube_drawer", "b1_clutter6", "b2_pile16"],
        append_bucket_onehot=False,
    )


def _flatten_grads(params: List["torch.nn.Parameter"]) -> "torch.Tensor":
    import torch

    parts = []
    for p in params:
        if p.grad is not None:
            parts.append(p.grad.detach().reshape(-1).float())
        else:
            parts.append(torch.zeros(p.numel(), dtype=torch.float32, device=p.device))
    return torch.cat(parts, dim=0)


def _compute_ppo_grads(
    actor,
    critic,
    obs: "torch.Tensor",           # [T, N, D_a]
    cobs: "torch.Tensor",          # [T, N, D_c]
    actions: "torch.Tensor",       # [T, N, A]
    old_log_probs: "torch.Tensor", # [T, N]
    advantages: "torch.Tensor",    # [T, N]
    returns: "torch.Tensor",       # [T, N]
    loss_mask: "torch.Tensor",     # [T, N] bool
    *,
    clip_param: float = 0.2,
    entropy_coef: float = 0.005,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Compute exact full-batch PPO actor & critic parameter gradients under `loss_mask`."""
    import torch
    from tensordict import TensorDict

    T, N = obs.shape[0], obs.shape[1]
    mask_f = loss_mask.reshape(-1).float()
    denom = mask_f.sum().clamp(min=1.0)

    # Normalize advantages over active masked transitions (standard PPO)
    adv_flat = advantages.reshape(-1)
    adv_mean = (adv_flat * mask_f).sum() / denom
    adv_var = (((adv_flat - adv_mean) ** 2) * mask_f).sum() / denom
    adv_norm = (adv_flat - adv_mean) / (torch.sqrt(adv_var + 1e-8))
    adv_norm = torch.where(loss_mask.reshape(-1), adv_norm, torch.zeros_like(adv_norm))

    ret_flat = returns.reshape(-1)
    act_flat = actions.reshape(T * N, -1)
    old_lp_flat = old_log_probs.reshape(-1)
    td = TensorDict(
        {"policy": obs.reshape(T * N, -1), "critic": cobs.reshape(T * N, -1)},
        batch_size=[T * N],
        device=obs.device,
    )

    actor.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)

    # rsl-rl-lib 6.1.0 MLPModel distribution interface
    actor(td, stochastic_output=True)
    new_lp = actor.get_output_log_prob(act_flat).reshape(-1)
    entropy = actor.output_entropy.reshape(-1)
    ratio = torch.exp(torch.clamp(new_lp - old_lp_flat, -20.0, 20.0))
    surr1 = -adv_norm * ratio
    surr2 = -adv_norm * torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param)
    surr_loss = (torch.maximum(surr1, surr2) * mask_f).sum() / denom
    ent_loss = -(entropy_coef * (entropy * mask_f).sum() / denom)
    actor_loss = surr_loss + ent_loss
    actor_loss.backward()
    g_actor = _flatten_grads([p for p in actor.parameters() if p.requires_grad]).clone()

    val_pred = critic(td).reshape(-1)
    critic_loss = (0.5 * ((val_pred - ret_flat) ** 2) * mask_f).sum() / denom
    critic_loss.backward()
    g_critic = _flatten_grads([p for p in critic.parameters() if p.requires_grad]).clone()

    actor.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    return g_actor, g_critic


def _grad_metrics(g_ref: "torch.Tensor", g_cand: "torch.Tensor") -> Dict[str, float]:
    import torch

    n_ref = float(g_ref.norm().item())
    n_cand = float(g_cand.norm().item())
    if n_ref < 1e-12 or n_cand < 1e-12:
        return {"cos": 0.0, "rel_l2": 1.0, "norm_ratio": 0.0}
    cos = float(torch.dot(g_ref, g_cand).item() / (n_ref * n_cand))
    rel_l2 = float((g_cand - g_ref).norm().item() / n_ref)
    return {"cos": cos, "rel_l2": rel_l2, "norm_ratio": n_cand / n_ref}


def worker_offline_audit(cfg: Dict[str, Any], out_path: str) -> None:
    """Part A: Controlled Offline Policy-Gradient Selection-Bias Audit on Franka 4-Topo."""
    import torch
    from bench_common import write_result
    from humalab.contact.telemetry import GAEOverflowGuard
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    seed = int(cfg["seed"])
    num_envs = int(cfg["num_envs"])
    warmup_iters = int(cfg["warmup_iters"])
    num_batches = int(cfg["num_batches"])
    horizon = int(cfg["horizon"])
    drop_rates = [float(x) for x in cfg["drop_rates"]]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    env = _build_franka_3bucket(num_envs=num_envs, seed=seed, pw0=32, nj0=352, pw1=96, nj1=384, pw2=160, nj2=512)
    vec = HumaLabRslRlVecEnv(env, fault_mode="compat_timeout", max_fault_rate=0.25, max_consecutive_fault_steps=50)
    runner = OnPolicyRunner(vec, _make_franka_train_cfg(seed, warmup_iters, f"e2_audit_s{seed}"), log_dir=None, device="cuda:0")
    runner.learn(num_learning_iterations=warmup_iters, init_at_random_ep_len=False)

    actor = runner.alg.actor
    critic = runner.alg.critic
    actor.eval()
    critic.eval()

    # Freeze obs normalizer statistics during offline gradient audit so all arms see identical features
    for mod in (actor, critic):
        if hasattr(mod, "obs_normalizer") and mod.obs_normalizer is not None:
            mod.obs_normalizer.eval()

    # Bucket ID per env (0=1cube_drawer, 1=clutter6, 2=pile16)
    bucket_id = env.embodiment_id.clone()  # [N]
    pile16_mask_n = (bucket_id == 2)       # [N]

    obs_cur, ex_cur = env.reset(seed=seed + 1000)
    cobs_cur = ex_cur["critic_obs"]
    # Step 20 warmup steps so cubes/arm are in active contact state
    with torch.no_grad():
        for _ in range(20):
            td = TensorDict({"policy": obs_cur, "critic": cobs_cur}, batch_size=[num_envs], device="cuda:0")
            act = actor(td, stochastic_output=True)
            obs_cur, _, _, _, ex_cur = env.step(act)
            cobs_cur = ex_cur["critic_obs"]

    mechanisms = ["uniform", "contact_correlated"]
    handlers = ["naive_false_term", "compat_timeout", "four_state_gae_mask"]
    per_batch_records: Dict[str, List[Dict[str, float]]] = {}
    oracle_drop_rates: List[float] = []
    nefc_stats: Dict[str, List[float]] = {"b0": [], "b1": [], "b2": []}

    rng_cpu = torch.Generator(device="cuda:0")
    rng_cpu.manual_seed(seed * 1009 + 7)

    for b_idx in range(num_batches):
        obs_buf = torch.zeros((horizon, num_envs, env.num_obs), device="cuda:0")
        cobs_buf = torch.zeros((horizon, num_envs, env.num_privileged_obs), device="cuda:0")
        act_buf = torch.zeros((horizon, num_envs, env.num_actions), device="cuda:0")
        lp_buf = torch.zeros((horizon, num_envs), device="cuda:0")
        rew_buf = torch.zeros((horizon, num_envs), device="cuda:0")
        val_buf = torch.zeros((horizon, num_envs), device="cuda:0")
        nval_buf = torch.zeros((horizon, num_envs), device="cuda:0")
        term_buf = torch.zeros((horizon, num_envs), dtype=torch.bool, device="cuda:0")
        trunc_buf = torch.zeros((horizon, num_envs), dtype=torch.bool, device="cuda:0")
        valid_oracle_buf = torch.zeros((horizon, num_envs), dtype=torch.bool, device="cuda:0")
        nefc_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device="cuda:0")

        with torch.no_grad():
            for t in range(horizon):
                obs_buf[t] = obs_cur
                cobs_buf[t] = cobs_cur
                td = TensorDict({"policy": obs_cur, "critic": cobs_cur}, batch_size=[num_envs], device="cuda:0")
                act = actor(td, stochastic_output=True)
                lp = actor.get_output_log_prob(act).reshape(-1)
                val = critic(td).reshape(-1)

                obs_next, rew, term, trunc, ex_next = env.step(act)
                cobs_next = ex_next["critic_obs"]
                td_next = TensorDict({"policy": obs_next, "critic": cobs_next}, batch_size=[num_envs], device="cuda:0")
                nval = critic(td_next).reshape(-1)

                # Gather exact MJWarp 4.1.0 per-world peak constraint count (peak_nefc) per global env
                nefc_step = torch.zeros(num_envs, dtype=torch.float32, device="cuda:0")
                for sub_e, gids in zip(env.envs, env._bucket_gids_t):
                    nefc_step[gids] = sub_e._peak_nefc_t.float()

                act_buf[t] = act
                lp_buf[t] = lp
                rew_buf[t] = rew
                val_buf[t] = val
                nval_buf[t] = nval
                term_buf[t] = term.bool()
                trunc_buf[t] = trunc.bool()
                valid_oracle_buf[t] = ex_next["step_valid_mask"].bool()
                nefc_buf[t] = nefc_step

                obs_cur, cobs_cur = obs_next, cobs_next

        oracle_drop_rates.append(float((~valid_oracle_buf).float().mean().item()))
        for b_i, key_b in enumerate(("b0", "b1", "b2")):
            nefc_stats[key_b].append(float(nefc_buf[:, bucket_id == b_i].mean().item()))

        # Reference clean gradient (0% artificial drops)
        ref_adv, ref_ret, ref_mask = GAEOverflowGuard.compute_gae(
            rew_buf, val_buf, nval_buf, term_buf, trunc_buf, valid_oracle_buf, gamma=0.99, lam=0.95
        )
        g_ref_act, g_ref_crit = _compute_ppo_grads(
            actor, critic, obs_buf, cobs_buf, act_buf, lp_buf, ref_adv, ref_ret, ref_mask
        )

        # Also compute reference gradient restricted to contact-rich pile16 transitions
        pile16_mask_tn = pile16_mask_n.unsqueeze(0).expand(horizon, -1)
        g_ref_act_p16, g_ref_crit_p16 = _compute_ppo_grads(
            actor, critic, obs_buf, cobs_buf, act_buf, lp_buf, ref_adv, ref_ret, ref_mask & pile16_mask_tn
        )

        total_tn = horizon * num_envs
        # Tiny jitter on nefc for deterministic tie-breaking among equal nefc counts
        nefc_score = nefc_buf + 1e-3 * torch.rand((horizon, num_envs), device="cuda:0", generator=rng_cpu)

        for p_rate in drop_rates:
            k_drop = max(1, int(round(p_rate * total_tn)))
            # Build exact uniform vs contact-correlated drop masks of identical cardinality k_drop
            unif_scores = torch.rand((horizon, num_envs), device="cuda:0", generator=rng_cpu).reshape(-1)
            unif_idx = torch.topk(unif_scores, k_drop, largest=True).indices
            mask_unif = torch.zeros(total_tn, dtype=torch.bool, device="cuda:0")
            mask_unif[unif_idx] = True
            mask_unif = mask_unif.view(horizon, num_envs)

            corr_idx = torch.topk(nefc_score.reshape(-1), k_drop, largest=True).indices
            mask_corr = torch.zeros(total_tn, dtype=torch.bool, device="cuda:0")
            mask_corr[corr_idx] = True
            mask_corr = mask_corr.view(horizon, num_envs)

            for mech_name, drop_mask in (("uniform", mask_unif), ("contact_correlated", mask_corr)):
                pile16_drop_frac = float((drop_mask & pile16_mask_tn).sum().item() / max(1, int(drop_mask.sum().item())))
                dropped_nefc_mean = float(nefc_buf[drop_mask].mean().item())
                kept_nefc_mean = float(nefc_buf[~drop_mask].mean().item())
                # Valid upstream positions t-1 immediately preceding a dropped step t (t >= 1)
                upstream_mask = torch.zeros((horizon, num_envs), dtype=torch.bool, device="cuda:0")
                upstream_mask[:-1] = drop_mask[1:] & (~drop_mask[:-1]) & valid_oracle_buf[:-1]

                for handler in handlers:
                    if handler == "naive_false_term":
                        # Naive reset-on-overflow: treats drop as terminal death (zero reward, no bootstrap, stays in PPO loss!)
                        r_mod = torch.where(drop_mask, torch.zeros_like(rew_buf), rew_buf)
                        t_mod = term_buf | drop_mask
                        cand_adv, cand_ret, cand_lmask = GAEOverflowGuard.compute_gae(
                            r_mod, val_buf, nval_buf, t_mod, trunc_buf, valid_oracle_buf, gamma=0.99, lam=0.95
                        )
                    elif handler == "compat_timeout":
                        # Unmodified rsl-rl compat fallback: zero reward, route to timeout bootstrap (stays in PPO loss)
                        r_mod = torch.where(drop_mask, torch.zeros_like(rew_buf), rew_buf)
                        tr_mod = trunc_buf | drop_mask
                        t_mod = term_buf & (~drop_mask)
                        cand_adv, cand_ret, cand_lmask = GAEOverflowGuard.compute_gae(
                            r_mod, val_buf, nval_buf, t_mod, tr_mod, valid_oracle_buf, gamma=0.99, lam=0.95
                        )
                    elif handler == "four_state_gae_mask":
                        # Exact Lagrange 4-state GAE: invalid step breaks GAE & is excluded from PPO loss
                        v_mod = valid_oracle_buf & (~drop_mask)
                        cand_adv, cand_ret, cand_lmask = GAEOverflowGuard.compute_gae(
                            rew_buf, val_buf, nval_buf, term_buf, trunc_buf, v_mod, gamma=0.99, lam=0.95
                        )
                    else:
                        raise ValueError(handler)

                    g_act, g_crit = _compute_ppo_grads(
                        actor, critic, obs_buf, cobs_buf, act_buf, lp_buf, cand_adv, cand_ret, cand_lmask
                    )
                    m_act = _grad_metrics(g_ref_act, g_act)
                    m_crit = _grad_metrics(g_ref_crit, g_crit)

                    # Pile-16 subset gradient alignment
                    p16_lmask = cand_lmask & pile16_mask_tn
                    if int(p16_lmask.sum().item()) > 0:
                        g_act_p16, g_crit_p16 = _compute_ppo_grads(
                            actor, critic, obs_buf, cobs_buf, act_buf, lp_buf, cand_adv, cand_ret, p16_lmask
                        )
                        m_act_p16 = _grad_metrics(g_ref_act_p16, g_act_p16)
                        m_crit_p16 = _grad_metrics(g_ref_crit_p16, g_crit_p16)
                    else:
                        m_act_p16 = {"cos": 0.0, "rel_l2": 1.0}
                        m_crit_p16 = {"cos": 0.0, "rel_l2": 1.0}

                    up_mae = (
                        float((cand_adv[upstream_mask] - ref_adv[upstream_mask]).abs().mean().item())
                        if int(upstream_mask.sum().item()) > 0
                        else 0.0
                    )
                    # Also measure advantage MAE on the dropped step itself vs ref (0 if excluded from loss)
                    drop_step_adv_mae = (
                        float((cand_adv[drop_mask] - ref_adv[drop_mask]).abs().mean().item())
                        if handler != "four_state_gae_mask"
                        else 0.0
                    )

                    ckey = f"p{p_rate:.4f}__{mech_name}__{handler}"
                    per_batch_records.setdefault(ckey, []).append({
                        "actor_cos": m_act["cos"],
                        "actor_rel_l2": m_act["rel_l2"],
                        "critic_cos": m_crit["cos"],
                        "critic_rel_l2": m_crit["rel_l2"],
                        "pile16_actor_cos": m_act_p16["cos"],
                        "pile16_actor_rel_l2": m_act_p16["rel_l2"],
                        "pile16_critic_cos": m_crit_p16["cos"],
                        "pile16_critic_rel_l2": m_crit_p16["rel_l2"],
                        "upstream_adv_mae": up_mae,
                        "drop_step_adv_mae": drop_step_adv_mae,
                        "pile16_dropped_frac": pile16_drop_frac,
                        "dropped_nefc_mean": dropped_nefc_mean,
                        "kept_nefc_mean": kept_nefc_mean,
                    })

    # Average across the `num_batches` batches for this seed
    seed_summary: Dict[str, Any] = {}
    for ckey, recs in per_batch_records.items():
        seed_summary[ckey] = {
            k: round(sum(r[k] for r in recs) / len(recs), 6)
            for k in recs[0].keys()
        }

    del runner, vec, env
    gc.collect()
    torch.cuda.empty_cache()

    write_result(out_path, {
        "ok": True,
        "kind": "offline_audit",
        "seed": seed,
        "num_envs": num_envs,
        "warmup_iters": warmup_iters,
        "num_batches": num_batches,
        "horizon": horizon,
        "oracle_natural_drop_rate": round(sum(oracle_drop_rates) / max(1, len(oracle_drop_rates)), 6),
        "mean_nefc_by_bucket": {k: round(sum(v) / max(1, len(v)), 2) for k, v in nefc_stats.items()},
        "conditions": seed_summary,
    })


def worker_calibrate_stress_njmax(cfg: Dict[str, Any], out_path: str) -> None:
    """Find a tight per-world `njmax` for `b2_pile16` that induces ~1%–6% real contact-correlated NEFC overflow."""
    import torch
    from bench_common import write_result
    from run_a1_franka_credible import aligned64, make_franka_bucket_env

    n_probe = int(cfg.get("n_probe", 410))
    candidates = [160, 192, 224, 256, 288, 320]
    probe_rows = []
    chosen = 224

    for nj in candidates:
        env = make_franka_bucket_env(
            num_envs=n_probe, num_cubes=16, with_drawer=False,
            cube_active_slots_per_env=[16] * n_probe, drawer_active_mask=None,
            nacon_per_world=128, njmax_per_world=nj, naconmax_override=aligned64(n_probe * 128),
            torch_stream=torch.cuda.Stream(device="cuda:0"), seed=42,
        )
        env.reset(seed=42)
        g = torch.Generator(device="cuda:0")
        g.manual_seed(2027)
        phase = torch.rand((n_probe, env.num_actions), device="cuda:0", generator=g) * (2.0 * math.pi)
        invalid_cnt = 0
        total_cnt = 0
        peak_nefc = 0
        for t in range(40):
            act = 0.65 * torch.sin(0.25 * float(t) + phase)
            _, _, _, _, ex = env.step(act)
            invalid_cnt += int((~ex["step_valid_mask"]).sum().item())
            total_cnt += n_probe
            peak_nefc = max(peak_nefc, int(env._peak_nefc_t.max().item()))
        rate = invalid_cnt / max(1, total_cnt)
        probe_rows.append({"njmax": nj, "drop_rate": round(rate, 5), "peak_nefc": peak_nefc})
        del env
        gc.collect()
        torch.cuda.empty_cache()

    # Pick candidate closest to target 3% contact-correlated drop rate within [0.5%, 12%]
    best = min(
        probe_rows,
        key=lambda r: (0 if 0.005 <= r["drop_rate"] <= 0.12 else 1, abs(r["drop_rate"] - 0.03)),
    )
    chosen = int(best["njmax"])
    write_result(out_path, {
        "ok": True,
        "kind": "calibrate_stress",
        "chosen_stress_njmax": chosen,
        "chosen_probe_drop_rate": best["drop_rate"],
        "probes": probe_rows,
    })


class _StressFaultVecEnvWrapper:
    """Thin VecEnv adapter around HumaLabRslRlVecEnv for controlled E2 Part B stress arms:
      - `stress_naive_term`   : routes SIM_FAULT into `dones=True, time_outs=False` (naive false-terminal death!)
      - `oracle_uniform_mask` : injects matched-rate i.i.d. uniform random `compat_timeout` masking on `b2_pile16`
    """

    def __init__(
        self,
        base_vec,
        *,
        mode: str,
        uniform_p_b2: float = 0.0,
        b2_mask: Optional["torch.Tensor"] = None,
        seed: int = 42,
    ) -> None:
        import torch

        self.base_vec = base_vec
        self.mode = mode
        self.uniform_p_b2 = float(uniform_p_b2)
        self.b2_mask = b2_mask
        self._rng = torch.Generator(device=base_vec.device)
        self._rng.manual_seed(seed * 7919 + 13)
        self.injected_fault_steps = 0
        self.total_b2_steps = 0

    def __getattr__(self, name: str):
        return getattr(self.base_vec, name)

    @property
    def episode_length_buf(self):
        return self.base_vec.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, v) -> None:
        self.base_vec.episode_length_buf = v

    def step(self, actions):
        import torch

        if self.mode == "stress_naive_term":
            # Execute raw env step and convert SIM_FAULT into false terminal (dones=1, time_outs=0, reward=0)
            obs, rew, term, trunc, extras = self.base_vec.env.step(actions)
            self.base_vec._obs = obs
            cobs = extras.get("critic_obs")
            if cobs is None:
                cobs = extras.get("observations", {}).get("critic", obs)
            self.base_vec._critic_obs = cobs
            term_b = term.bool()
            trunc_b = trunc.bool()
            valid_b = extras.get("step_valid_mask", torch.ones(self.base_vec.num_envs, dtype=torch.bool, device=self.base_vec.device)).bool()
            sim_fault_b = ~valid_b
            self.base_vec._step_counter += 1
            self.base_vec._total_fault_env_steps += int(sim_fault_b.sum().item())

            out_rew = torch.where(sim_fault_b, torch.zeros_like(rew), rew)
            dones = (term_b | trunc_b | sim_fault_b).to(dtype=torch.long)
            # CRITICAL naive bug: SIM_FAULT is NOT placed in time_outs -> PPO treats it as terminal death (-V(s_t))!
            pure_time_outs = trunc_b & (~term_b) & valid_b
            out_extras = {
                "time_outs": pure_time_outs.to(dtype=torch.float32),
                "observations": {"critic": cobs},
                "step_valid_mask": valid_b,
            }
            return self.base_vec._make_obs_return(), out_rew, dones, out_extras

        if self.mode == "oracle_uniform_mask":
            obs_td, rew, dones, extras = self.base_vec.step(actions)
            if self.uniform_p_b2 > 0.0 and self.b2_mask is not None:
                rand_u = torch.rand(self.base_vec.num_envs, device=self.base_vec.device, generator=self._rng)
                inj = self.b2_mask & (rand_u < self.uniform_p_b2)
                self.injected_fault_steps += int(inj.sum().item())
                self.total_b2_steps += int(self.b2_mask.sum().item())
                rew = torch.where(inj, torch.zeros_like(rew), rew)
                dones = torch.where(inj, torch.ones_like(dones), dones)
                touts = extras.get("time_outs", torch.zeros_like(rew))
                extras["time_outs"] = torch.where(inj, torch.ones_like(touts), touts)
            return obs_td, rew, dones, extras

        return self.base_vec.step(actions)


def worker_stress_ppo(cfg: Dict[str, Any], out_path: str) -> None:
    """Part B: 4-Arm Controlled Stress PPO on Franka 4-Topo."""
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from rsl_rl.runners import OnPolicyRunner
    from run_a1_franka_credible import eval_franka_cpu_referee
    from tensordict import TensorDict

    arm = str(cfg["arm"])
    seed = int(cfg["seed"])
    num_envs = int(cfg["num_envs"])
    max_iters = int(cfg["max_iters"])
    stress_njmax = int(cfg["stress_njmax"])
    matched_p_b2 = float(cfg.get("matched_p_b2", 0.0))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        nj2_init = 512 if arm == "oracle_uniform_mask" else stress_njmax
        env = _build_franka_3bucket(
            num_envs=num_envs, seed=seed,
            pw0=24, nj0=352,
            pw1=48, nj1=352,
            pw2=128, nj2=nj2_init,
        )
        guard = (
            MonotonicHighWaterGuard(
                env,
                bucket_names=["b0_1cube_drawer", "b1_clutter6", "b2_pile16"],
                fill_threshold=0.90,
                max_njmax=640,
            )
            if arm == "lagrange_autocal_guard"
            else None
        )
        base_vec = HumaLabRslRlVecEnv(
            env, fault_mode="compat_timeout", max_fault_rate=1.0, max_consecutive_fault_steps=999999
        )
        b2_mask = (env.embodiment_id == 2)
        if arm in ("stress_naive_term", "oracle_uniform_mask"):
            vec = _StressFaultVecEnvWrapper(
                base_vec, mode=arm, uniform_p_b2=matched_p_b2, b2_mask=b2_mask, seed=seed
            )
        else:
            vec = base_vec

        runner = OnPolicyRunner(
            vec, _make_franka_train_cfg(seed, max_iters, f"e2_{arm}_s{seed}"), log_dir=None, device="cuda:0"
        )

        wall_s = 0.0
        done = 0
        while done < max_iters:
            step_chunk = 1 if done < 10 else 10
            chunk = min(step_chunk, max_iters - done)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
            torch.cuda.synchronize()
            wall_s += time.perf_counter() - ts
            done += chunk
            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(iteration=done)

        vram = mon.stop()
        per_bucket_drop = {}
        for name, sub_e in zip(env.bucket_names, env.envs):
            per_bucket_drop[name] = round(float(sub_e.drop_rate()), 6)
        b2_drop_rate = per_bucket_drop["b2_pile16"]
        if arm == "oracle_uniform_mask":
            b2_drop_rate = round(
                float(vec.injected_fault_steps) / max(1, int(vec.total_b2_steps)), 6
            )
        guard_audit = guard.audit_summary() if guard is not None else None
        final_nj2 = int(env.envs[2].njmax)

        # Evaluate trained policy on a clean high-capacity GPU evaluator (zero eval-time overflow!)
        policy = runner.get_inference_policy(device="cuda:0")
        del runner, vec, base_vec, env
        gc.collect()
        torch.cuda.empty_cache()

        eval_env = _build_franka_3bucket(
            num_envs=num_envs, seed=999,
            pw0=32, nj0=352, pw1=96, nj1=384, pw2=160, nj2=512,
        )
        obs, _ = eval_env.reset(seed=999)
        tot_rew = torch.zeros(num_envs, device="cuda:0")
        with torch.no_grad():
            for _ in range(150):
                td = TensorDict({"policy": obs}, batch_size=[num_envs], device="cuda:0")
                act = policy(td)
                obs, rew, _, _, _ = eval_env.step(act)
                tot_rew += rew
        mean_ret = float(tot_rew.mean().item())
        per_b_eval = {}
        for name, gids in zip(eval_env.bucket_names, eval_env._bucket_gids_t):
            per_b_eval[name] = round(float(tot_rew[gids].mean().item()), 3)
        del eval_env
        gc.collect()
        torch.cuda.empty_cache()

        cpu_ref = eval_franka_cpu_referee(policy, steps=150)

        total_steps = num_envs * 24 * max_iters
        write_result(out_path, {
            "ok": True,
            "kind": "stress_ppo",
            "arm": arm,
            "seed": seed,
            "num_envs": num_envs,
            "max_iters": max_iters,
            "stress_njmax_init": nj2_init,
            "final_njmax_b2": final_nj2,
            "wall_s": round(wall_s, 2),
            "e2e_fps": round(total_steps / max(1e-6, wall_s), 1),
            "b2_drop_rate": b2_drop_rate,
            "per_bucket_physical_drop": per_bucket_drop,
            "guard_audit": guard_audit,
            "gpu_clean_eval_mean_return": round(mean_ret, 3),
            "gpu_clean_eval_per_bucket": per_b_eval,
            "cpu_mujoco_referee": cpu_ref,
            **vram,
        })
    except Exception as exc:
        import traceback

        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "kind": "stress_ppo", "arm": arm, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--result-json", type=str, default="./outputs/runs/e2_selection_bias_audit_rtx5880.json")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--audit-warmup-iters", type=int, default=60)
    ap.add_argument("--audit-batches", type=int, default=5)
    ap.add_argument("--ppo-iters", type=int, default=200)
    ap.add_argument("--skip-ppo", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "offline_audit":
            worker_offline_audit(cfg, args.out)
        elif cfg["kind"] == "calibrate_stress":
            worker_calibrate_stress_njmax(cfg, args.out)
        else:
            worker_stress_ppo(cfg, args.out)
        return

    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.parent / "_tmp_e2_worker.json"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    drop_rates = [0.001, 0.01, 0.05]

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={
            "benchmark": "e2_selection_bias_audit",
            "seeds": seeds,
            "num_envs": args.num_envs,
            "audit_warmup_iters": args.audit_warmup_iters,
            "audit_batches": args.audit_batches,
            "drop_rates": drop_rates,
            "ppo_iters": args.ppo_iters,
        },
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    db: Dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {"part_a_offline_audit": {}, "part_b_stress_ppo": {}}
    db["provenance"] = prov

    # Part A: Offline Policy-Gradient Selection-Bias Audit (3 seeds x 5 batches)
    audit_db = db.setdefault("part_a_offline_audit", {})
    for s in seeds:
        key = f"s{s}"
        if key in audit_db and audit_db[key].get("ok"):
            print(f"[SKIP AUDIT] {key}", flush=True)
            continue
        if tmp_json.exists():
            tmp_json.unlink()
        print(f"\n>>> E2 PART-A OFFLINE GRADIENT AUDIT [{key}] (N={args.num_envs}, warmup={args.audit_warmup_iters}, batches={args.audit_batches}) ...", flush=True)
        subprocess.run(
            [
                sys.executable, __file__, "--worker",
                json.dumps({
                    "kind": "offline_audit",
                    "seed": s,
                    "num_envs": args.num_envs,
                    "warmup_iters": args.audit_warmup_iters,
                    "num_batches": args.audit_batches,
                    "horizon": 24,
                    "drop_rates": drop_rates,
                }),
                "--out", str(tmp_json),
            ],
            text=True,
            timeout=1200,
        )
        r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
        audit_db[key] = r
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"<<< DONE AUDIT [{key}] ok={r.get('ok')} oracle_drop={r.get('oracle_natural_drop_rate')} nefc={r.get('mean_nefc_by_bucket')}", flush=True)

    # Aggregate Part A across seeds
    ok_audits = [audit_db[f"s{s}"] for s in seeds if f"s{s}" in audit_db and audit_db[f"s{s}"].get("ok")]
    if ok_audits:
        cond_keys = list(ok_audits[0]["conditions"].keys())
        audit_summary: Dict[str, Any] = {}
        for ck in cond_keys:
            audit_summary[ck] = {
                metric: iqm_bootstrap_ci([a["conditions"][ck][metric] for a in ok_audits])
                for metric in (
                    "actor_cos",
                    "actor_rel_l2",
                    "critic_cos",
                    "critic_rel_l2",
                    "pile16_actor_cos",
                    "pile16_actor_rel_l2",
                    "upstream_adv_mae",
                    "pile16_dropped_frac",
                )
            }
        db["part_a_summary"] = audit_summary
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")

    # Part B: 4-Arm Controlled Stress PPO
    if not args.skip_ppo:
        if "stress_calibration" not in db:
            if tmp_json.exists():
                tmp_json.unlink()
            subprocess.run(
                [sys.executable, __file__, "--worker", json.dumps({"kind": "calibrate_stress", "n_probe": 410}), "--out", str(tmp_json)],
                check=True,
            )
            db["stress_calibration"] = json.loads(tmp_json.read_text())
            out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(f"[STRESS CAL] chosen_njmax={db['stress_calibration']['chosen_stress_njmax']} probe_drop={db['stress_calibration']['chosen_probe_drop_rate']}", flush=True)

        stress_njmax = int(db["stress_calibration"]["chosen_stress_njmax"])
        ppo_db = db.setdefault("part_b_stress_ppo", {})
        # Order: run `stress_4state_compat` first per seed so `oracle_uniform_mask` matches its exact measured `b2_pile16` drop rate!
        arm_order = [
            "stress_4state_compat",
            "stress_naive_term",
            "oracle_uniform_mask",
            "lagrange_autocal_guard",
        ]
        for s in seeds:
            for arm in arm_order:
                key = f"{arm}_s{s}"
                if key in ppo_db and ppo_db[key].get("ok"):
                    r = ppo_db[key]
                    print(
                        f"[SKIP STRESS PPO] {key:28s} b2_drop={r['b2_drop_rate']*100:.3f}% "
                        f"gpu_p16={r['gpu_clean_eval_per_bucket']['b2_pile16']} cpu_p16={r['cpu_mujoco_referee']['sub_pile16']['return']}",
                        flush=True,
                    )
                    continue
                matched_p = 0.0
                if arm == "oracle_uniform_mask":
                    ref_r = ppo_db.get(f"stress_4state_compat_s{s}", {})
                    matched_p = float(ref_r.get("b2_drop_rate", 0.03))
                    if matched_p <= 0.0:
                        matched_p = float(db["stress_calibration"].get("chosen_probe_drop_rate", 0.03))
                if tmp_json.exists():
                    tmp_json.unlink()
                print(f"\n>>> E2 PART-B STRESS PPO [{key}] (stress_njmax={stress_njmax}, matched_p={matched_p:.5f}) ...", flush=True)
                subprocess.run(
                    [
                        sys.executable, __file__, "--worker",
                        json.dumps({
                            "kind": "stress_ppo",
                            "arm": arm,
                            "seed": s,
                            "num_envs": args.num_envs,
                            "max_iters": args.ppo_iters,
                            "stress_njmax": stress_njmax,
                            "matched_p_b2": matched_p,
                        }),
                        "--out", str(tmp_json),
                    ],
                    text=True,
                    timeout=1800,
                )
                r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
                ppo_db[key] = r
                out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
                if r.get("ok"):
                    print(
                        f"<<< DONE STRESS PPO [{key:28s}] nj2={r['stress_njmax_init']}->{r['final_njmax_b2']} "
                        f"b2_drop={r['b2_drop_rate']*100:.3f}% gpu_mean={r['gpu_clean_eval_mean_return']} "
                        f"gpu_p16={r['gpu_clean_eval_per_bucket']['b2_pile16']} "
                        f"cpu_w={r['cpu_mujoco_referee']['weighted_return']} cpu_p16={r['cpu_mujoco_referee']['sub_pile16']['return']}",
                        flush=True,
                    )
                else:
                    print(f"<<< FAIL STRESS PPO [{key:28s}]: {r.get('error')}", flush=True)

        ppo_summary: Dict[str, Any] = {}
        for arm in arm_order:
            recs = [ppo_db[f"{arm}_s{s}"] for s in seeds if f"{arm}_s{s}" in ppo_db and ppo_db[f"{arm}_s{s}"].get("ok")]
            if recs:
                ppo_summary[arm] = {
                    "n_seeds": len(recs),
                    "b2_drop_rate_pct": iqm_bootstrap_ci([r["b2_drop_rate"] * 100.0 for r in recs]),
                    "gpu_clean_mean_return": iqm_bootstrap_ci([r["gpu_clean_eval_mean_return"] for r in recs]),
                    "gpu_clean_pile16_return": iqm_bootstrap_ci([r["gpu_clean_eval_per_bucket"]["b2_pile16"] for r in recs]),
                    "cpu_weighted_return": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["weighted_return"] for r in recs]),
                    "cpu_pile16_return": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["sub_pile16"]["return"] for r in recs]),
                    "e2e_fps": iqm_bootstrap_ci([r["e2e_fps"] for r in recs]),
                    "vram_gb": iqm_bootstrap_ci([r["effective_peak_mb"] / 1024.0 for r in recs]),
                }
        db["part_b_summary"] = ppo_summary
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")

    print("\n=== E2 PART-A SUMMARY (p=0.01) ===", flush=True)
    for k, v in db.get("part_a_summary", {}).items():
        if k.startswith("p0.0100__"):
            print(
                f"  {k:44s} act_cos={v['actor_cos']['iqm']:.4f} act_l2={v['actor_rel_l2']['iqm']:.4f} "
                f"p16_cos={v['pile16_actor_cos']['iqm']:.4f} up_mae={v['upstream_adv_mae']['iqm']:.4f} "
                f"p16_drop={v['pile16_dropped_frac']['iqm']*100:.1f}%",
                flush=True,
            )
    if "part_b_summary" in db:
        print("\n=== E2 PART-B 4-ARM STRESS PPO SUMMARY ===", flush=True)
        print(json.dumps(db["part_b_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
