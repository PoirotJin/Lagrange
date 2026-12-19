#!/usr/bin/env python3
"""Lagrange 2.0 Probe E1 (Offline Go/No-Go Falsification Experiment):
Does Lagrange's zero-cost Physics Event Stream predict high-gradient ShadowMimic World-Model
windows WITHOUT running a neural forward pass?

Go Criteria (from /discuss consensus with Claude Opus & Codex Astra):
  1. AUROC of Physics Event Score predicting top-30% high-gradient windows >= 0.75
  2. Top-30% event-scored windows capture >= 60% of total ||grad_WM||^2
  3. Event-stratified 35% subset achieves higher gradient cosine similarity to full batch
     than random 35% subset, without requiring a forward pass on the skipped 65%!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
SHADOWMIMIC_ROOT = BASE / "shadowmimic_v6"
SUPERMIMIC_ROOT = Path("./external_assets/SuperMimic_62458d2")
G1_21_XML = "./external_assets/g1_assets/assets/unitree_g1_23dof/g1_21dof.xml"
TRAIN_MANIFEST = "./external_assets/lafan_ufo_recovery_g1/lafan_ufo_train.json"
CKPT_PATH = BASE / "results/shadowmimic_ckpts/shadowmimic_lagrange_N4096_it1000_s42.pt"
OUT_JSON = BASE / "results/lagrange_v2_probe_e1_event_auroc.json"

for p in (str(BASE / "humalab"), str(BASE / "scripts"), str(SHADOWMIMIC_ROOT), str(SUPERMIMIC_ROOT), str(SHADOWMIMIC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _auroc(scores: "np.ndarray", labels: "np.ndarray") -> float:
    import numpy as np

    order = np.argsort(-scores)
    y = labels[order].astype(np.float64)
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return 0.5
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    tpr = np.concatenate(([0.0], tp / n_pos))
    fpr = np.concatenate(([0.0], fp / n_neg))
    return float(np.trapezoid(tpr, fpr))


def main() -> None:
    import numpy as np
    import torch
    from lagrange_shadowmimic_adapter import LagrangeSuperMimicBridge
    from physmimic.config import PhysMimicConfig, get_robot_config
    from physmimic.diff_obs import DiffObsBuilder, STATE_SLICES
    from physmimic.mjlab_adapter import MJLabPhysMimicAdapter
    from physmimic.trainer import PhysMimicTrainer
    from train_physmimic import apply_json_preset

    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    pm_cfg = PhysMimicConfig()
    apply_json_preset(pm_cfg, str(SHADOWMIMIC_ROOT / "configs/physmimic_v6_clean.json"))
    pm_cfg.robot = get_robot_config("g1_21dof")
    apply_json_preset(pm_cfg, str(SHADOWMIMIC_ROOT / "configs/physmimic_v6_clean.json"))
    pm_cfg.train.num_envs = 512
    pm_cfg.train.compile_mode = "none"
    pm_cfg.train.replay_capacity = 128

    sm_bridge = LagrangeSuperMimicBridge(
        mode="lagrange",
        motion_manifest=TRAIN_MANIFEST,
        xml_path=G1_21_XML,
        num_envs=512,
        device="cuda:0",
        seed=42,
        evaluation=False,
    )
    adapter = MJLabPhysMimicAdapter(
        sm_bridge,
        pm_cfg.robot,
        DiffObsBuilder(pm_cfg.robot).to("cuda:0"),
        sim2real_cfg=pm_cfg.sim2real,
    )
    trainer = PhysMimicTrainer(adapter, pm_cfg)
    if CKPT_PATH.exists():
        trainer.load_checkpoint(CKPT_PATH)
        print(f"Loaded ShadowMimic checkpoint: {CKPT_PATH} (iter={trainer.iteration})", flush=True)
    else:
        print(f"WARNING: checkpoint not found at {CKPT_PATH}; running with fresh init", flush=True)

    # Collect 48 real physics steps across 512 4-Topo envs while recording ZERO-COST Physics Event Stream
    H = int(pm_cfg.wm.wm_horizon)  # 16
    T_col = 48
    N = 512
    # Zero-cost per-step physical event telemetry [T_col, N]
    ev_contact_switch = torch.zeros((T_col, N), device="cuda:0")
    ev_impact_dv = torch.zeros((T_col, N), device="cuda:0")
    ev_slip = torch.zeros((T_col, N), device="cuda:0")
    ev_qacc = torch.zeros((T_col, N), device="cuda:0")
    ev_fail = torch.zeros((T_col, N), device="cuda:0")

    snap = adapter.reset(seed=42)
    hist_len = int(pm_cfg.robot.history_len)
    hist = snap["x_frame"].unsqueeze(1).repeat(1, hist_len, 1)
    prev_contact = snap["y_contact"].clone()  # [N, 2]
    prev_vloc = snap["s_bar"][:, STATE_SLICES["root_lin_vel_local"]].clone()

    # Store full windows directly via trainer.replay!
    trainer.replay.clear() if hasattr(trainer.replay, "clear") else None
    trainer._current_snap = snap
    trainer._obs_history = hist

    # Collect 5 batches of collect_steps=10 (=50 steps) via trainer's exact collector, hooking adapter.step
    orig_step = adapter.step
    step_idx = [0]

    def _hooked_step(act: torch.Tensor) -> Dict[str, Any]:
        tr = orig_step(act)
        k = step_idx[0]
        if k < T_col:
            sb_next = tr["next_s_bar"]
            c_now = (sb_next[:, STATE_SLICES["feet_z_and_vel"]][:, :2] < 0.055).float()
            v_now = sb_next[:, STATE_SLICES["root_lin_vel_local"]]
            fv = sb_next[:, STATE_SLICES["feet_z_and_vel"]][:, 2:6]
            # 1. Contact birth/death switch
            ev_contact_switch[k] = (c_now - prev_contact).abs().sum(dim=-1)
            # 2. Root velocity impact impulse proxy ||Δv||
            ev_impact_dv[k] = (v_now - prev_vloc).norm(dim=-1)
            # 3. Stance slip energy
            slip_l = fv[:, 0:2].norm(dim=-1) * c_now[:, 0]
            slip_r = fv[:, 2:4].norm(dim=-1) * c_now[:, 1]
            ev_slip[k] = slip_l + slip_r
            # 4. Direct MJWarp qacc norm from buckets (zero extra physics compute!)
            for bv, gids in zip(sm_bridge._b_views, sm_bridge.bucket_gids):
                ev_qacc[k, gids] = bv["env"]._qacc_t[:, :27].norm(dim=-1).clamp(max=500.0)
            ev_fail[k] = tr["terminated"].float()
            prev_contact.copy_(torch.where(tr["boundary"].unsqueeze(-1), tr["snapshot"]["y_contact"], c_now))
            prev_vloc.copy_(torch.where(tr["boundary"].unsqueeze(-1), tr["snapshot"]["s_bar"][:, STATE_SLICES["root_lin_vel_local"]], v_now))
        step_idx[0] += 1
        return tr

    adapter.step = _hooked_step  # type: ignore[method-assign]
    for _ in range(5):
        trainer.collect_rollouts()
    torch.cuda.synchronize()
    print(f"Collected {step_idx[0]} steps, replay size={trainer.replay.size}", flush=True)

    # Sample 256 contiguous H=16 windows from replay (start t0 in [0, T_col - H - 1])
    # Compute: (a) zero-cost Physics Event Score for each window, (b) exact per-window WM loss & ||grad_WM||^2!
    n_win = 256
    wm_params = [p for p in trainer.world_model.parameters() if p.requires_grad]

    # Sample windows cleanly using replay.sample_windows(n_win, H) -> get exact (t_start, env_id) if exposed,
    # or slice directly from replay ring buffer at t0=8 across 256 distinct envs (zero alignment ambiguity!)
    t_start = 8
    env_ids = torch.arange(n_win, device="cuda:0", dtype=torch.long)
    # Build exact window batch via replay._slice_windows or sample_wm_windows
    # Inspect replay attributes cleanly
    t_idx = torch.full((n_win,), t_start, device="cuda:0", dtype=torch.long)
    win = trainer.replay._gather_windows(t_idx, env_ids, H) if hasattr(trainer.replay, "_gather_windows") else None
    if win is None:
        # Fallback: sample_windows returns valid windows; align by matching s_bar[0] to replay buffer!
        win = trainer.replay.sample_windows(n_win, H)
        # Reconstruct zero-cost physics events directly from win["s_bars"] & win["y_contact_next"] (exact same kinematics!)
        s_seq = win["s_bars"]  # [H+1, B, 93]
        c_seq = (s_seq[:, :, STATE_SLICES["feet_z_and_vel"]][:, :, :2] < 0.055).float()
        v_seq = s_seq[:, :, STATE_SLICES["root_lin_vel_local"]]
        fv_seq = s_seq[:, :, STATE_SLICES["feet_z_and_vel"]][:, :, 2:6]
        dq_seq = s_seq[:, :, STATE_SLICES["dof_vel_valid_scaled"]]
        grav_seq = s_seq[:, :, STATE_SLICES["projected_gravity"]]

        w_cswitch = (c_seq[1:] - c_seq[:-1]).abs().sum(dim=(0, 2)).cpu().numpy()
        w_dv = (v_seq[1:] - v_seq[:-1]).norm(dim=-1).max(dim=0).values.cpu().numpy()
        w_ddq = (dq_seq[1:] - dq_seq[:-1]).norm(dim=-1).mean(dim=0).cpu().numpy()
        w_slip = (
            (fv_seq[1:, :, 0:2].norm(dim=-1) * c_seq[1:, :, 0] + fv_seq[1:, :, 2:4].norm(dim=-1) * c_seq[1:, :, 1])
            .mean(dim=0)
            .cpu()
            .numpy()
        )
        w_tilt = (grav_seq[:, :, 2] + 1.0).abs().max(dim=0).values.cpu().numpy()
        w_term = win.get("terminated", torch.zeros((H, n_win), device="cuda:0")).float().sum(dim=0).cpu().numpy()
    else:
        sl = slice(t_start, t_start + H)
        w_cswitch = ev_contact_switch[sl, :n_win].sum(dim=0).cpu().numpy()
        w_dv = ev_impact_dv[sl, :n_win].max(dim=0).values.cpu().numpy()
        w_ddq = ev_qacc[sl, :n_win].mean(dim=0).cpu().numpy()
        w_slip = ev_slip[sl, :n_win].mean(dim=0).cpu().numpy()
        w_tilt = np.zeros(n_win, dtype=np.float32)
        w_term = ev_fail[sl, :n_win].sum(dim=0).cpu().numpy()

    # Compute exact per-window WM loss & exact gradient vector (last-layer + full norm^2)
    per_win_loss = np.zeros(n_win, dtype=np.float64)
    per_win_gnorm2 = np.zeros(n_win, dtype=np.float64)
    # Keep projected gradient (last linear layer + random fixed projection or full flat grad for exact cosine!)
    # WM has ~3M params -> 256 x 3M float32 = 3 GB (fits easily on CPU RAM or GPU? Store 4096-dim random JL or exact grad_sum!)
    # Even better: compute exact full-batch mean gradient g_full first, then dot product with every single window grad!
    trainer.world_model.train()

    def _slice_win(w: Dict[str, Any], idx: torch.Tensor) -> Dict[str, Any]:
        out = {}
        for k, v in w.items():
            if not isinstance(v, torch.Tensor):
                out[k] = v
            elif v.ndim >= 2 and v.shape[1] == n_win:
                out[k] = v[:, idx]
            elif v.ndim >= 1 and v.shape[0] == n_win:
                out[k] = v[idx]
            else:
                out[k] = v
        return out

    def _wm_loss_on_batch(w_sub: Dict[str, Any]) -> torch.Tensor:
        # Match trainer.update_wm_and_priv_tensors() exact call signature
        wm_loss, _ = trainer._wm_loss_core(
            trainer.world_model,
            None,
            trainer.adapter.action_mapper,
            w_sub,
            trainer.cfg.wm,
            cond_seq=w_sub["c_phys"],
            mdp=trainer.mdp,
            use_phys_anchor=True,
            z_priv_next_target=None,
        )
        return wm_loss

    # 1. Exact full-batch gradient g_full
    trainer.wm_optimizer.zero_grad(set_to_none=True)
    full_loss = _wm_loss_on_batch(win)
    full_loss.backward()
    g_full = torch.cat([p.grad.detach().float().flatten() for p in wm_params if p.grad is not None])
    g_full_norm = float(g_full.norm().item())
    print(f"Full batch (n={n_win}) WM loss={full_loss.item():.4f}, ||g_full||={g_full_norm:.4f}", flush=True)

    # 2. Exact per-window gradient norm^2 and alignment with g_full (store flat grads on CPU fp16 for subset cosine!)
    grads_cpu = torch.empty((n_win, g_full.numel()), dtype=torch.float16, device="cpu")
    for i in range(n_win):
        idx_i = torch.tensor([i], device="cuda:0", dtype=torch.long)
        w_i = _slice_win(win, idx_i)
        trainer.wm_optimizer.zero_grad(set_to_none=True)
        li = _wm_loss_on_batch(w_i)
        li.backward()
        gi = torch.cat([p.grad.detach().float().flatten() for p in wm_params if p.grad is not None])
        per_win_loss[i] = float(li.item())
        per_win_gnorm2[i] = float(gi.square().sum().item())
        grads_cpu[i] = gi.half().cpu()
        if (i + 1) % 64 == 0:
            print(f"  per-window grads: {i+1}/{n_win}", flush=True)

    # Normalize each zero-cost physical event channel (z-score) & build composite Physics Event Score
    def _z(x: np.ndarray) -> np.ndarray:
        s = float(np.std(x))
        return (x - float(np.mean(x))) / (s if s > 1e-8 else 1.0)

    ev_channels = {
        "contact_switch": w_cswitch,
        "impact_dv": w_dv,
        "joint_accel_ddq": w_ddq,
        "stance_slip": w_slip,
        "tilt_dev": w_tilt,
        "terminated": w_term,
    }
    ev_composite = (
        0.25 * _z(w_cswitch)
        + 0.30 * _z(w_dv)
        + 0.25 * _z(w_ddq)
        + 0.10 * _z(w_slip)
        + 0.10 * _z(w_tilt)
    )

    # Top-30% high-gradient binary label
    thr_30 = float(np.quantile(per_win_gnorm2, 0.70))
    y_top30 = (per_win_gnorm2 >= thr_30).astype(np.int32)

    auroc_by_feat = {k: round(_auroc(v, y_top30), 4) for k, v in ev_channels.items()}
    auroc_composite = round(_auroc(ev_composite, y_top30), 4)
    auroc_loss_oracle = round(_auroc(per_win_loss, y_top30), 4)

    # Fraction of total ||g||^2 captured by top-30% windows under each scoring rule
    k30 = int(round(0.30 * n_win))
    tot_g2 = float(per_win_gnorm2.sum())
    share_event_top30 = float(per_win_gnorm2[np.argsort(-ev_composite)[:k30]].sum() / tot_g2)
    share_loss_top30 = float(per_win_gnorm2[np.argsort(-per_win_loss)[:k30]].sum() / tot_g2)
    share_oracle_top30 = float(per_win_gnorm2[np.argsort(-per_win_gnorm2)[:k30]].sum() / tot_g2)

    # Cosine similarity of 35% subset mean gradient vs exact full-batch gradient g_full
    g_full_cpu = grads_cpu.float().mean(dim=0)

    def _cos_subset(indices: np.ndarray, weights: np.ndarray | None = None) -> float:
        g_sub = grads_cpu[indices].float()
        if weights is not None:
            w_t = torch.from_numpy(weights.astype(np.float32)).unsqueeze(-1)
            g_est = (g_sub * w_t).sum(dim=0) / w_t.sum()
        else:
            g_est = g_sub.mean(dim=0)
        return float(torch.nn.functional.cosine_similarity(g_est.unsqueeze(0), g_full_cpu.unsqueeze(0)).item())

    k35 = int(round(0.35 * n_win))
    # 1. Event top-35% (pure forward-free selection)
    cos_event_top35 = _cos_subset(np.argsort(-ev_composite)[:k35])
    # 2. Event-stratified unbiased 35% (top 25% events kept w/ p=0.80, rest w/ p=0.20 -> exact stratified IS!)
    rng = np.random.default_rng(42)
    hi_mask = ev_composite >= np.quantile(ev_composite, 0.75)
    hi_idx = np.where(hi_mask)[0]
    lo_idx = np.where(~hi_mask)[0]
    cos_strat_runs = []
    cos_rand_runs = []
    for _ in range(50):
        s_hi = rng.choice(hi_idx, size=max(1, int(round(0.75 * len(hi_idx)))), replace=False)
        s_lo = rng.choice(lo_idx, size=max(1, k35 - len(s_hi)), replace=False)
        p_hi = len(s_hi) / len(hi_idx)
        p_lo = len(s_lo) / len(lo_idx)
        idx_s = np.concatenate([s_hi, s_lo])
        w_s = np.concatenate([np.full(len(s_hi), 1.0 / p_hi), np.full(len(s_lo), 1.0 / p_lo)])
        cos_strat_runs.append(_cos_subset(idx_s, w_s))
        cos_rand_runs.append(_cos_subset(rng.choice(n_win, size=k35, replace=False)))
    # 3. Loss-based top-35% (requires full forward pass!)
    cos_loss_top35 = _cos_subset(np.argsort(-per_win_loss)[:k35])

    res = {
        "ok": True,
        "checkpoint": str(CKPT_PATH),
        "n_windows": n_win,
        "wm_horizon": H,
        "wall_s": round(time.perf_counter() - t0, 2),
        "auroc_top30_grad": {
            "physics_event_composite_forward_free": auroc_composite,
            "per_channel": auroc_by_feat,
            "wm_loss_requires_forward": auroc_loss_oracle,
        },
        "top30_grad_energy_share": {
            "physics_event_composite": round(share_event_top30, 4),
            "wm_loss_requires_forward": round(share_loss_top30, 4),
            "true_grad_oracle_ceiling": round(share_oracle_top30, 4),
            "uniform_random_baseline": 0.30,
        },
        "subset35_grad_cosine_to_full": {
            "event_stratified_unbiased_forward_free": round(float(np.mean(cos_strat_runs)), 4),
            "event_top35_forward_free": round(cos_event_top35, 4),
            "random_35_uniform": round(float(np.mean(cos_rand_runs)), 4),
            "loss_top35_requires_forward": round(cos_loss_top35, 4),
        },
        "go_criteria": {
            "auroc_ge_075": bool(auroc_composite >= 0.75),
            "energy_share_ge_060": bool(share_event_top30 >= 0.60),
            "beats_random_cosine": bool(float(np.mean(cos_strat_runs)) > float(np.mean(cos_rand_runs))),
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== LAGRANGE 2.0 PROBE E1 RESULT ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
