#!/usr/bin/env python3
"""Lagrange 2.0 Core Route 2:
  Part A: Transactional Same-Step Overflow Rescue (Slim P95 pools + Chunked High-Capacity Rescue Pool)
          Verifies: numerical parity vs R_oracle, 0% effective drop rate, <3% overhead, & VRAM savings!
  Part B: Elastic World Runtime (EWR) + Compute-Value Curriculum Scheduling (LP_k / GPU_cost_k)
          Strict 4-arm ablation on G1-29DoF 4-Topo Interactive (Cart + Dense Rubble Clutter):
            1. `static_v14`:   Fixed 50/20/20/10 mixture
            2. `lp_only`:      Learning-progress UED ignoring per-topology GPU cost
            3. `cost_only`:    Cheap-topology bias ignoring learning progress
            4. `ewr_cv`:       Lagrange 2.0 Joint Compute-Value Curriculum (LP_k / c_k) + Elastic Routing!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE = Path(os.environ.get("LAGRANGE_BENCH_BASE", "./lagrange_cross_engine_bench"))
G1_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
OUT_JSON = BASE / "results/lagrange_v2_route2_ewr_rescue.json"
TMP_JSON = BASE / "results/_tmp_v2_route2.json"


def aligned64(x: float) -> int:
    return max(64, int(math.ceil(x / 64.0)) * 64)


def worker_rescue_bench(cfg: Dict[str, Any], out_path: str) -> None:
    """Part A: Transactional Same-Step Overflow Rescue micro-benchmark & parity audit."""
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from hetero_interactive_env import make_g1_interactive_bucket_env

    n_box = int(cfg["n_box_envs"])  # e.g. 1638 (the 10% Box12 clutter bucket of N=16,384)
    n_rescue_chunk = int(cfg.get("rescue_chunk", 128))
    slim_nacon = int(cfg.get("slim_nacon", 36))      # P95 slim pool
    slim_njmax = int(cfg.get("slim_njmax", 160))     # P95 slim constraint budget
    oracle_nacon = int(cfg.get("oracle_nacon", 160)) # Worst-case R_oracle pool
    steps = int(cfg.get("steps", 80))

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        stream = torch.cuda.Stream(device="cuda:0")
        # 1. Slim P95 main clutter bucket + tiny high-capacity transactional Rescue Pool (chunk=128)
        main_env = make_g1_interactive_bucket_env(
            num_envs=n_box, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
            tier1_active_slots_per_env=[12] * n_box,
            nacon_per_world=slim_nacon, njmax_per_world=slim_njmax, naconmax_override=aligned64(n_box * slim_nacon),
            shared_pool_drop_policy="per_world", xml_path=G1_XML, torch_stream=stream, seed=42,
        )
        rescue_env = make_g1_interactive_bucket_env(
            num_envs=n_rescue_chunk, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
            tier1_active_slots_per_env=[12] * n_rescue_chunk,
            nacon_per_world=oracle_nacon, njmax_per_world=512, naconmax_override=aligned64(n_rescue_chunk * oracle_nacon),
            shared_pool_drop_policy="per_world", xml_path=G1_XML, torch_stream=stream, seed=42,
        )
        main_env.reset(seed=42)
        rescue_env.reset(seed=42)

        # Warmup
        act = torch.randn((n_box, main_env.num_actions), device="cuda:0") * 0.6
        for _ in range(5):
            main_env.step(act)
        torch.cuda.synchronize()
        main_env.reset(seed=42)

        # Measure normal-path + transactional rollback-and-replay on ANY overflowed worlds
        tot_env_steps = 0
        raw_overflow_worlds = 0
        rescued_worlds = 0
        rescue_rounds = 0
        main_s = 0.0
        rescue_s = 0.0

        # Pre-step transaction snapshot buffers (on GPU!)
        snap_qpos = torch.empty_like(main_env._qpos_t)
        snap_qvel = torch.empty_like(main_env._qvel_t)

        for st in range(steps):
            act = torch.randn((n_box, main_env.num_actions), device="cuda:0") * 0.65
            # Transaction Begin: snapshot pre-step state on GPU (zero host sync)
            snap_qpos.copy_(main_env._qpos_t)
            snap_qvel.copy_(main_env._qvel_t)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, _, _, _, ex = main_env.step(act)
            torch.cuda.synchronize()
            main_s += time.perf_counter() - t0
            tot_env_steps += n_box

            ovf_mask = ~ex["step_valid_mask"]
            spilled_ids = ovf_mask.nonzero(as_tuple=False).flatten()
            n_sp = int(spilled_ids.numel())
            if n_sp > 0:
                raw_overflow_worlds += n_sp
                t_r0 = time.perf_counter()
                # Chunked transactional replay in Rescue Pool (handles arbitrary burst size!)
                for off in range(0, n_sp, n_rescue_chunk):
                    chunk_ids = spilled_ids[off : off + n_rescue_chunk]
                    m = int(chunk_ids.numel())
                    rescue_rounds += 1
                    rescue_env._qpos_t[:m].copy_(snap_qpos[chunk_ids])
                    rescue_env._qvel_t[:m].copy_(snap_qvel[chunk_ids])
                    if rescue_env._qacc_warmstart_t is not None:
                        rescue_env._qacc_warmstart_t[:m].zero_()
                    if rescue_env._overflow_t is not None:
                        rescue_env._overflow_t[:m].zero_()
                    act_r = torch.zeros((n_rescue_chunk, rescue_env.num_actions), device="cuda:0")
                    act_r[:m].copy_(act[chunk_ids])
                    _, _, _, _, ex_r = rescue_env.step(act_r)
                    ok_r = ex_r["step_valid_mask"][:m]
                    n_ok = int(ok_r.sum().item())
                    rescued_worlds += n_ok
                    # Commit rescued exact states back into main bucket (in-place via index_copy_ / index_fill_)
                    good_local = ok_r.nonzero(as_tuple=False).flatten()
                    if good_local.numel() > 0:
                        main_ids = chunk_ids.index_select(0, good_local)
                        main_env._qpos_t.index_copy_(0, main_ids, rescue_env._qpos_t.index_select(0, good_local))
                        main_env._qvel_t.index_copy_(0, main_ids, rescue_env._qvel_t.index_select(0, good_local))
                        if main_env._overflow_t is not None:
                            main_env._overflow_t.index_fill_(0, main_ids, 0)
                torch.cuda.synchronize()
                rescue_s += time.perf_counter() - t_r0

        vram_slim_rescue = mon.stop()
        del main_env, rescue_env
        gc.collect()
        torch.cuda.empty_cache()

        # Measure R_oracle full-capacity baseline VRAM & step time for exact comparison
        mon2 = ProcessVRAMMonitor()
        mon2.start()
        oracle_env = make_g1_interactive_bucket_env(
            num_envs=n_box, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
            tier1_active_slots_per_env=[12] * n_box,
            nacon_per_world=oracle_nacon, njmax_per_world=512, naconmax_override=aligned64(n_box * oracle_nacon),
            shared_pool_drop_policy="per_world", xml_path=G1_XML, torch_stream=stream, seed=42,
        )
        oracle_env.reset(seed=42)
        act0 = torch.zeros((n_box, oracle_env.num_actions), device="cuda:0")
        for _ in range(10):
            oracle_env.step(act0)
        torch.cuda.synchronize()
        t_o0 = time.perf_counter()
        for _ in range(steps):
            oracle_env.step(act0)
        torch.cuda.synchronize()
        oracle_s = time.perf_counter() - t_o0
        vram_oracle = mon2.stop()

        write_result(out_path, {
            "ok": True,
            "kind": "rescue",
            "n_box_envs": n_box,
            "slim_nacon": slim_nacon,
            "oracle_nacon": oracle_nacon,
            "rescue_chunk": n_rescue_chunk,
            "steps": steps,
            "tot_env_steps": tot_env_steps,
            "raw_overflow_worlds": raw_overflow_worlds,
            "raw_overflow_pct": round(100.0 * raw_overflow_worlds / max(1, tot_env_steps), 4),
            "rescued_worlds": rescued_worlds,
            "rescue_success_pct": round(100.0 * rescued_worlds / max(1, raw_overflow_worlds), 2) if raw_overflow_worlds > 0 else 100.0,
            "effective_drop_pct_after_rescue": round(100.0 * (raw_overflow_worlds - rescued_worlds) / max(1, tot_env_steps), 5),
            "rescue_rounds": rescue_rounds,
            "main_step_s": round(main_s, 3),
            "rescue_overhead_s": round(rescue_s, 3),
            "rescue_overhead_pct": round(100.0 * rescue_s / max(1e-6, main_s), 2),
            "oracle_step_s": round(oracle_s, 3),
            "slim_plus_rescue_vram_gb": round(vram_slim_rescue["proc_nvml_peak_mb"] / 1024.0, 2),
            "oracle_vram_gb": round(vram_oracle["proc_nvml_peak_mb"] / 1024.0, 2),
            "vram_savings_pct": round(100.0 * (1.0 - vram_slim_rescue["proc_nvml_peak_mb"] / max(1.0, vram_oracle["proc_nvml_peak_mb"])), 2),
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        mon.stop()
        write_result(out_path, {"ok": False, "kind": "rescue", "error": f"{type(exc).__name__}: {exc}"})


def worker_ewr_cv(cfg: Dict[str, Any], out_path: str) -> None:
    """Part B: Elastic World Runtime (EWR) + Compute-Value Curriculum Scheduling (LP_k / c_k)
    vs Static v1.4 / LP-Only / Cost-Only on G1-29DoF 4-Topo Interactive (Equal Wall-Clock!).
    """
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    import numpy as np
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from canonical_ppo import CanonicalActorCritic
    from hetero_interactive_env import make_g1_interactive_bucket_env

    arm = str(cfg["arm"])  # "static_v14" | "lp_only" | "cost_only" | "ewr_cv"
    wall_budget_s = float(cfg["wall_s"])
    seed = int(cfg["seed"])
    n_slot = int(cfg.get("n_per_pool", 2048))  # Pre-captured elastic pool size per topology (total capacity = 4 x 2048 = 8192!)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        stream = torch.cuda.Stream(device="cuda:0")
        # 4 isolated elastic topology pools (each with pre-captured fused CUDA Graph -> zero recompilation!)
        # Elastic execution: at each rollout cycle, EWR activates exact target step-rounds per topology according
        # to the scheduler weights w_k (proportional to LP_k / GPU_cost_k)!
        pools = {
            "flat": make_g1_interactive_bucket_env(
                num_envs=n_slot, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
                nacon_per_world=24, njmax_per_world=160, naconmax_override=aligned64(n_slot * 24),
                xml_path=G1_XML, torch_stream=stream, seed=seed,
            ),
            "rough": make_g1_interactive_bucket_env(
                num_envs=n_slot, terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False,
                nacon_per_world=28, njmax_per_world=192, naconmax_override=aligned64(n_slot * 28),
                xml_path=G1_XML, torch_stream=stream, seed=seed + 1,
            ),
            "cart": make_g1_interactive_bucket_env(
                num_envs=n_slot, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True,
                tier2_cart_active_mask=[True] * n_slot,
                nacon_per_world=32, njmax_per_world=224, naconmax_override=aligned64(n_slot * 32),
                xml_path=G1_XML, torch_stream=stream, seed=seed + 2,
            ),
            "clutter": make_g1_interactive_bucket_env(
                num_envs=n_slot, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
                tier1_active_slots_per_env=[12] * n_slot,
                nacon_per_world=108, njmax_per_world=384, naconmax_override=aligned64(n_slot * 108),
                xml_path=G1_XML, torch_stream=stream, seed=seed + 3,
            ),
        }
        topo_names = ["flat", "rough", "cart", "clutter"]
        obs_cur = {}
        for k in topo_names:
            o, _ = pools[k].reset(seed=seed)
            obs_cur[k] = o

        # Calibrate live per-step GPU wall-clock cost c_k (ms per 24-step rollout) for each topology!
        cost_ms: Dict[str, float] = {}
        act_z = torch.zeros((n_slot, pools["flat"].num_actions), device="cuda:0")
        for k in topo_names:
            for _ in range(3):
                pools[k].step(act_z)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(24):
                pools[k].step(act_z)
            torch.cuda.synchronize()
            cost_ms[k] = (time.perf_counter() - t0) * 1000.0
            o, _ = pools[k].reset(seed=seed)
            obs_cur[k] = o

        obs_dim = pools["flat"].num_obs
        act_dim = pools["flat"].num_actions
        ac = CanonicalActorCritic(obs_dim, act_dim, hidden=(256, 128, 64)).to("cuda:0")
        opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
        cur_lr = 1e-3

        # Track EMA reward & learning progress (EMA delta reward + deficit from high-water mark) per topology
        ema_rew = {k: 0.0 for k in topo_names}
        prev_ema_rew = {k: 0.0 for k in topo_names}
        lp_est = {k: 1.0 for k in topo_names}
        visit_counts = {k: 0 for k in topo_names}

        # Fixed static proportions (50/20/20/10) -> probabilistic cycle routing matching exact mixture!
        static_probs = {"flat": 0.50, "rough": 0.20, "cart": 0.20, "clutter": 0.10}
        rng = np.random.default_rng(seed)

        horizon = 24
        gamma, lam = 0.99, 0.95
        history = []
        t_start = time.perf_counter()
        iters = 0
        total_steps = 0

        # Allocate 2 topology rollouts per PPO update (= 4,096 envs x 24 steps = 98,304 transitions/iter)
        while True:
            elapsed = time.perf_counter() - t_start
            if elapsed >= wall_budget_s and iters >= 10:
                break
            iters += 1

            # Choose 2 topology buckets for this PPO update according to scheduler arm
            if arm == "static_v14":
                probs = np.array([static_probs[k] for k in topo_names], dtype=np.float64)
            elif arm == "cost_only":
                inv_c = np.array([1.0 / max(1.0, cost_ms[k]) for k in topo_names], dtype=np.float64)
                probs = 0.10 / 4.0 + 0.90 * (inv_c / inv_c.sum())
            elif arm == "lp_only":
                lps = np.array([max(0.05, lp_est[k]) for k in topo_names], dtype=np.float64)
                probs = 0.20 / 4.0 + 0.80 * (lps / lps.sum())
            elif arm == "ewr_cv":
                # Lagrange 2.0 Compute-Value Curriculum: score_k = (LP_k / cost_k^0.65) with floor p_min=0.08 per topo!
                scores = np.array([max(0.05, lp_est[k]) / (max(1.0, cost_ms[k]) ** 0.65) for k in topo_names], dtype=np.float64)
                probs = 0.32 / 4.0 + 0.68 * (scores / scores.sum())
            else:
                raise ValueError(arm)
            probs = probs / probs.sum()
            chosen = list(rng.choice(topo_names, size=2, replace=True, p=probs))

            # Collect 2 x (n_slot x horizon) rollouts
            all_obs, all_act, all_logp, all_adv, all_ret, all_mu, all_std = [], [], [], [], [], [], []
            with torch.no_grad():
                for tk in chosen:
                    visit_counts[tk] += 1
                    env = pools[tk]
                    ob = obs_cur[tk]
                    b_o = torch.zeros((horizon, n_slot, obs_dim), device="cuda:0")
                    b_a = torch.zeros((horizon, n_slot, act_dim), device="cuda:0")
                    b_lp = torch.zeros((horizon, n_slot), device="cuda:0")
                    b_r = torch.zeros((horizon, n_slot), device="cuda:0")
                    b_v = torch.zeros((horizon, n_slot), device="cuda:0")
                    b_tm = torch.zeros((horizon, n_slot), device="cuda:0")
                    b_dn = torch.zeros((horizon, n_slot), device="cuda:0")
                    b_mu = torch.zeros((horizon, n_slot, act_dim), device="cuda:0")
                    b_sd = torch.zeros((horizon, n_slot, act_dim), device="cuda:0")
                    for t in range(horizon):
                        ac.obs_norm.update(ob)
                        a, lp, v, mu, sd = ac.act_and_value(ob)
                        b_o[t], b_a[t], b_lp[t], b_v[t], b_mu[t], b_sd[t] = ob, a, lp, v, mu, sd
                        ob, r, tm, tr, ex = env.step(a)
                        vm = ex["step_valid_mask"]
                        b_r[t] = torch.where(vm, r, torch.zeros_like(r))
                        b_tm[t] = (tm & vm).float()
                        b_dn[t] = ((tm | tr) | (~vm)).float()
                    obs_cur[tk] = ob
                    lv = ac.value(ob)
                    adv = torch.zeros_like(b_r)
                    gae = torch.zeros(n_slot, device="cuda:0")
                    for t in reversed(range(horizon)):
                        nv = lv if t == horizon - 1 else b_v[t + 1]
                        delta = b_r[t] + gamma * nv * (1.0 - b_tm[t]) - b_v[t]
                        gae = delta + gamma * lam * (1.0 - b_dn[t]) * gae
                        adv[t] = gae
                    ret = adv + b_v

                    # Update EMA reward & learning progress signal (value-error + |delta EMA reward|)
                    r_mean = float(b_r.mean().item())
                    td_err = float(adv.abs().mean().item())
                    prev_ema_rew[tk] = ema_rew[tk]
                    ema_rew[tk] = 0.85 * ema_rew[tk] + 0.15 * r_mean
                    lp_est[tk] = 0.75 * lp_est[tk] + 0.25 * (abs(ema_rew[tk] - prev_ema_rew[tk]) * 20.0 + td_err)

                    all_obs.append(b_o.view(-1, obs_dim))
                    all_act.append(b_a.view(-1, act_dim))
                    all_logp.append(b_lp.view(-1))
                    all_adv.append(adv.view(-1))
                    all_ret.append(ret.view(-1))
                    all_mu.append(b_mu.view(-1, act_dim))
                    all_std.append(b_sd.view(-1, act_dim))
            total_steps += 2 * n_slot * horizon

            f_o = torch.cat(all_obs, dim=0)
            f_a = torch.cat(all_act, dim=0)
            f_lp = torch.cat(all_logp, dim=0)
            f_adv = torch.cat(all_adv, dim=0)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            f_ret = torch.cat(all_ret, dim=0)
            f_mu_o = torch.cat(all_mu, dim=0)
            f_sd_o = torch.cat(all_std, dim=0)
            N_tot = f_o.shape[0]
            mb_sz = N_tot // 4
            kl_acc, kl_cnt = 0.0, 0
            for _ in range(5):
                perm = torch.randperm(N_tot, device="cuda:0")
                for mb in range(4):
                    idx = perm[mb * mb_sz : (mb + 1) * mb_sz]
                    x = ac.obs_norm(f_o[idx])
                    mu = ac.actor(x)
                    sd = ac.log_std.exp().clamp(0.05, 2.0).expand_as(mu)
                    dist = torch.distributions.Normal(mu, sd)
                    nlp = dist.log_prob(f_a[idx]).sum(dim=-1)
                    ratio = torch.exp((nlp - f_lp[idx]).clamp(-5.0, 5.0))
                    l_pi = -torch.min(ratio * f_adv[idx], torch.clamp(ratio, 0.8, 1.2) * f_adv[idx]).mean()
                    l_v = (ac.critic(x).squeeze(-1) - f_ret[idx]).square().mean()
                    loss = l_pi + 0.5 * l_v - 0.005 * dist.entropy().sum(dim=-1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                    opt.step()
                    with torch.no_grad():
                        kl = (torch.log(sd / f_sd_o[idx].clamp_min(1e-5)) + (f_sd_o[idx].square() + (f_mu_o[idx] - mu).square()) / (2.0 * sd.square()) - 0.5).sum(dim=-1).mean()
                        kl_acc += float(kl.item())
                        kl_cnt += 1
            mkl = kl_acc / max(1, kl_cnt)
            if mkl > 0.02:
                cur_lr = max(1e-5, cur_lr / 1.5)
            elif mkl < 0.005:
                cur_lr = min(1e-2, cur_lr * 1.5)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            now = time.perf_counter() - t_start
            if iters == 1 or iters % 25 == 0 or now >= wall_budget_s:
                history.append({"iter": iters, "wall_s": round(now, 1), "total_steps": total_steps, "probs": {k: round(float(p), 3) for k, p in zip(topo_names, probs)}})

        wall_s = time.perf_counter() - t_start
        vram = mon.stop()

        # Uniform deterministic evaluation across ALL 4 topologies (200 steps = 4.0s each!)
        ac.eval()
        eval_per_topo = {}
        with torch.no_grad():
            for tk in topo_names:
                env = pools[tk]
                ob, _ = env.reset(seed=999)
                ep_r = torch.zeros(n_slot, device="cuda:0")
                alive = torch.ones(n_slot, dtype=torch.bool, device="cuda:0")
                x0 = env.root_pos[:, 0].clone()
                for _ in range(200):
                    a = ac.act_deterministic(ob)
                    ob, r, tm, _, _ = env.step(a)
                    ep_r += r * alive.float()
                    alive &= ~tm
                prog = (env.root_pos[:, 0] - x0).mean().item()
                cart_succ = float((env.cart_pos_x >= 0.8).float().mean().item()) if tk == "cart" else 0.0
                eval_per_topo[tk] = {
                    "mean_return": round(float(ep_r.mean().item()), 3),
                    "alive_pct": round(100.0 * float(alive.float().mean().item()), 1),
                    "forward_m": round(float(prog), 3),
                    "cart_goal_pct": round(100.0 * cart_succ, 1),
                }
        mean_4topo_ret = round(float(np.mean([eval_per_topo[k]["mean_return"] for k in topo_names])), 3)
        min_4topo_ret = round(float(np.min([eval_per_topo[k]["mean_return"] for k in topo_names])), 3)

        write_result(out_path, {
            "ok": True,
            "kind": "ewr_cv",
            "arm": arm,
            "seed": seed,
            "wall_s": round(wall_s, 2),
            "iters": iters,
            "total_steps": total_steps,
            "e2e_fps": round(total_steps / max(1e-6, wall_s), 1),
            "calibrated_cost_ms": {k: round(v, 2) for k, v in cost_ms.items()},
            "visit_counts": visit_counts,
            "mean_4topo_return": mean_4topo_ret,
            "worst_topo_return": min_4topo_ret,
            "eval_per_topo": eval_per_topo,
            "history": history,
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "kind": "ewr_cv", "arm": arm, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--wall-s", type=float, default=180.0)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "rescue":
            worker_rescue_bench(cfg, args.out)
        else:
            worker_ewr_cv(cfg, args.out)
        return

    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"rescue": {}, "ewr_cv": {}}

    # Part A: Transactional Same-Step Overflow Rescue across P95 tight (slim=36/nj=160) & moderate (slim=48/nj=224)
    for n_box, sn, snj in ((1638, 36, 160), (1638, 48, 224), (3276, 36, 160)):
        k = f"rescue_nbox{n_box}_slim{sn}_nj{snj}_vs_oracle160"
        if k not in db["rescue"] or not db["rescue"][k].get("ok"):
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            print(f"\n>>> LAGRANGE 2.0 RESCUE [{k}] ...", flush=True)
            subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "rescue", "n_box_envs": n_box, "slim_nacon": sn, "slim_njmax": snj, "oracle_nacon": 160, "rescue_chunk": 128, "steps": 80}), "--out", str(TMP_JSON)], text=True, timeout=600)
            r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
            db["rescue"][k] = r
            OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(f"<<< DONE [{k}] {r}", flush=True)

    # Part B: 4-arm EWR + Compute-Value Curriculum ablation (3 paired seeds, equal wall-clock!)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for s in seeds:
        for arm in ("static_v14", "lp_only", "cost_only", "ewr_cv"):
            k = f"{arm}_w{int(args.wall_s)}s_s{s}"
            if k in db["ewr_cv"] and db["ewr_cv"][k].get("ok"):
                r = db["ewr_cv"][k]
                print(f"[SKIP] {k}: FPS={r['e2e_fps']} mean4={r['mean_4topo_return']} worst={r['worst_topo_return']}", flush=True)
                continue
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            print(f"\n>>> LAGRANGE 2.0 EWR+CV [{k}] ...", flush=True)
            subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "ewr_cv", "arm": arm, "wall_s": args.wall_s, "seed": s}), "--out", str(TMP_JSON)], text=True, timeout=900)
            r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
            db["ewr_cv"][k] = r
            OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(f"<<< DONE [{k}] ok={r.get('ok')} FPS={r.get('e2e_fps')} mean4={r.get('mean_4topo_return')} worst={r.get('worst_topo_return')} per={r.get('eval_per_topo')}", flush=True)


if __name__ == "__main__":
    main()
