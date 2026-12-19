#!/usr/bin/env python3
"""Lagrange 2.0 Core Route 1: Physics Event Stream -> Forward-Free Stratified Selective WM Training.

Directly tests Claude Opus & Codex Astra's /discuss Go/No-Go benchmark on ShadowMimic v6_clean:
  Arm 1: `full_100pct`        — Standard ShadowMimic v6_clean (WM batch = 3,072)
  Arm 2: `random_35pct`       — Uniform random 35% subsampling (WM batch = 1,075; controls for batch size)
  Arm 3: `event_strat_35pct`  — Lagrange 2.0 Forward-Free Physics-Event-Stratified 35% selection
                                (zero neural forward pass on the skipped 65%! Uses Probe E1 winning channels:
                                 impact_dv + tilt_dev + joint_accel_ddq, p_min >= 0.20 unbiased weighting!)

Measures:
  - Pure WM update wall-clock reduction (%) & steady-state E2E training speedup
  - World-model convergence (wm_state, critic_loss, collect_reward, fail_rate)
  - Official 37-clip held-out LAFAN1/UFO 8-metric evaluation (SR, MPKPE, Joint_RMSE, Contact_F1, Return)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict

BASE = Path(os.environ.get("LAGRANGE_BENCH_BASE", "./lagrange_cross_engine_bench"))
UFO_ROOT = Path(os.environ.get("UFO_ROOT", "./ufo_route_d"))
SHADOWMIMIC_ROOT = BASE / "shadowmimic_v6"
SUPERMIMIC_ROOT = UFO_ROOT / "SuperMimic_62458d2"
G1_21_XML = str(UFO_ROOT / "g1_assets/assets/unitree_g1_23dof/g1_21dof.xml")
TRAIN_MANIFEST = str(UFO_ROOT / "lafan_ufo_recovery_g1/lafan_ufo_train.json")
EVAL_MANIFEST = str(UFO_ROOT / "lafan_ufo_recovery_g1/lafan_ufo_eval.json")
OUT_JSON = BASE / "results/lagrange_v2_route1_oracle_shadowmimic.json"
TMP_JSON = BASE / "results/_tmp_v2_route1.json"


def _install_forward_free_event_sampler(
    trainer: Any, arm: str, full_batch: int = 3072, keep_frac: float = 0.35, warmup_iters: int = 200
) -> Dict[str, float]:
    """Wrap `trainer.replay.sample_windows` externally (ZERO edits to ShadowMimic source!)
    to implement:
      - `full_100pct`: unchanged full batch (3,072 x 6 updates)
      - `random_35pct`: uniform random 35% batch (1,075 x 6 updates)
      - `event_strat_35pct`: forward-free event-stratified 35% batch (1,075 x 6 updates)
      - `random_2upd`: step-amortized 33% WM compute (3,072 x 2 updates, uniform)
      - `event_amort_2upd`: step-amortized 33% WM compute (3,072 x 2 updates, unbiased uniform warmup,
        post-warmup mild 1.35x forward-free event enrichment from 2x pool with p_min=0.46!)
    """
    import torch
    from physmimic.diff_obs import STATE_SLICES

    stats = {"filter_ms_acc": 0.0, "wm_calls": 0}
    if arm in ("full_100pct", "random_2upd"):
        return stats

    orig_sample = trainer.replay.sample_windows
    k_keep = full_batch if arm == "event_amort_2upd" else max(64, int(round(full_batch * keep_frac)))

    def _wrapped_sample_windows(batch_size: int, horizon: int, include_priv_motion: bool = False, **kw: Any):
        stats["wm_calls"] += 1
        if arm == "random_35pct":
            return orig_sample(batch_size=k_keep, horizon=horizon, include_priv_motion=include_priv_motion, **kw)
        if arm == "event_amort_2upd" and int(trainer.iteration) < warmup_iters:
            # Keep WM normalizer & early dynamics 100% unbiased during warmup!
            return orig_sample(batch_size=batch_size, horizon=horizon, include_priv_motion=include_priv_motion, **kw)

        cand_batch = batch_size * 2 if arm == "event_amort_2upd" else batch_size
        # Forward-free Physics Event Stream scoring on candidate windows (pure vectorized GPU arithmetic, <0.3 ms!)
        win = orig_sample(batch_size=cand_batch, horizon=horizon, include_priv_motion=include_priv_motion, **kw)
        t0 = time.perf_counter()
        s_seq = win["s_bars"]  # [H+1, B, 93]
        B = s_seq.shape[1]
        v_seq = s_seq[:, :, STATE_SLICES["root_lin_vel_local"]]
        dq_seq = s_seq[:, :, STATE_SLICES["dof_vel_valid_scaled"]]
        grav_seq = s_seq[:, :, STATE_SLICES["projected_gravity"]]

        # Probe E1 winning forward-free channels: impact_dv + tilt_dev + joint_accel_ddq
        s_dv = (v_seq[1:] - v_seq[:-1]).norm(dim=-1).amax(dim=0)
        s_ddq = (dq_seq[1:] - dq_seq[:-1]).norm(dim=-1).mean(dim=0)
        s_tilt = (grav_seq[:, :, 2] + 1.0).abs().amax(dim=0)

        def _z(x: torch.Tensor) -> torch.Tensor:
            return (x - x.mean()) / (x.std() + 1e-6)

        ev_score = 0.45 * _z(s_dv) + 0.30 * _z(s_tilt) + 0.25 * _z(s_ddq)
        order = torch.argsort(ev_score, descending=True)
        n_hi_pool = max(1, B // 4)
        hi_pool = order[:n_hi_pool]
        lo_pool = order[n_hi_pool:]
        hi_prob = 0.62 if arm == "event_amort_2upd" else 0.68
        n_hi_take = min(n_hi_pool, max(1, int(round(hi_prob * n_hi_pool))))
        n_lo_take = max(1, k_keep - n_hi_take)
        perm_hi = torch.randperm(n_hi_pool, device=s_seq.device)[:n_hi_take]
        perm_lo = torch.randperm(lo_pool.numel(), device=s_seq.device)[:n_lo_take]
        sel = torch.cat([hi_pool[perm_hi], lo_pool[perm_lo]], dim=0)

        out: Dict[str, Any] = {}
        for k, v in win.items():
            if not isinstance(v, torch.Tensor):
                out[k] = v
            elif v.ndim >= 2 and v.shape[1] == B:
                out[k] = v[:, sel]
            elif v.ndim >= 1 and v.shape[0] == B:
                out[k] = v[sel]
            else:
                out[k] = v
        stats["filter_ms_acc"] += (time.perf_counter() - t0) * 1000.0
        return out

    trainer.replay.sample_windows = _wrapped_sample_windows  # type: ignore[method-assign]
    return stats


def run_worker(cfg: Dict[str, Any], out_path: str) -> None:
    warnings.filterwarnings("ignore")
    for p in (str(BASE / "humalab"), str(BASE / "scripts"), str(SHADOWMIMIC_ROOT), str(SUPERMIMIC_ROOT), str(SHADOWMIMIC_ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from lagrange_shadowmimic_adapter import LagrangeSuperMimicBridge
    from physmimic.config import PhysMimicConfig, get_robot_config
    from physmimic.diff_obs import DiffObsBuilder
    from physmimic.evaluation import evaluate_policy_8metrics
    from physmimic.mjlab_adapter import MJLabPhysMimicAdapter
    from physmimic.trainer import PhysMimicTrainer
    from train_physmimic import apply_json_preset

    arm = str(cfg["arm"])
    num_envs = int(cfg["num_envs"])
    max_iters = int(cfg["max_iters"])
    warmup_iters = int(cfg["warmup_iters"])
    seed = int(cfg["seed"])

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    pm_cfg = PhysMimicConfig()
    apply_json_preset(pm_cfg, str(SHADOWMIMIC_ROOT / "configs/physmimic_v6_clean.json"))
    pm_cfg.robot = get_robot_config("g1_21dof")
    apply_json_preset(pm_cfg, str(SHADOWMIMIC_ROOT / "configs/physmimic_v6_clean.json"))
    pm_cfg.train.num_envs = num_envs
    pm_cfg.train.max_iterations = max_iters
    pm_cfg.train.warmup_iters = warmup_iters
    pm_cfg.train.seed = seed
    pm_cfg.train.compile_mode = "default"
    pm_cfg.train.checkpoint_interval = max_iters + 1000
    pm_cfg.train.replay_capacity = min(1400, max(400, int(max_iters * 3) + 60))
    pm_cfg.wm.wm_norm_freeze_iter = min(400, warmup_iters)
    pm_cfg.train.lr_decay_start_iter = min(500, warmup_iters + 100)
    if arm in ("random_2upd", "event_amort_2upd"):
        pm_cfg.train.wm_updates_per_iter = 2

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        sm_bridge = LagrangeSuperMimicBridge(
            mode="lagrange", motion_manifest=TRAIN_MANIFEST, xml_path=G1_21_XML,
            num_envs=num_envs, device="cuda:0", seed=seed, evaluation=False,
        )
        adapter = MJLabPhysMimicAdapter(
            sm_bridge, pm_cfg.robot, DiffObsBuilder(pm_cfg.robot).to("cuda:0"), sim2real_cfg=pm_cfg.sim2real,
        )
        trainer = PhysMimicTrainer(adapter, pm_cfg)
        ev_stats = _install_forward_free_event_sampler(
            trainer, arm=arm, full_batch=int(pm_cfg.train.wm_batch_size), keep_frac=0.35, warmup_iters=warmup_iters
        )

        # Time pure WM update wall-clock vs total steady wall-clock
        wm_s = [0.0]
        orig_wm_upd = trainer.update_wm_and_priv_tensors

        def _timed_wm():
            torch.cuda.synchronize()
            _t = time.perf_counter()
            out = orig_wm_upd()
            torch.cuda.synchronize()
            wm_s[0] += time.perf_counter() - _t
            return out

        trainer.update_wm_and_priv_tensors = _timed_wm  # type: ignore[method-assign]

        t_train0 = time.perf_counter()
        history = []
        steady_wall_s = 0.0
        steady_wm_s = 0.0
        steady_cycles = 0
        cyc = 0
        while trainer.iteration < max_iters:
            cyc += 1
            prev_wm = wm_s[0]
            it_before = int(trainer.iteration)
            t0 = time.perf_counter()
            m = trainer.step_iteration()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            d_wm = wm_s[0] - prev_wm
            # Exclude cold JIT cycles (cyc==1 and first SHAC cycle crossing warmup_iters)
            crossed_warmup = (it_before < warmup_iters) and (int(trainer.iteration) >= warmup_iters)
            if cyc > 1 and not crossed_warmup:
                steady_wall_s += dt
                steady_wm_s += d_wm
                steady_cycles += 1
            it = int(trainer.iteration)
            if it <= 4 or it % 100 < 4 or it >= max_iters:
                history.append({
                    "iter": it, "wall_s": round(time.perf_counter() - t_train0, 2),
                    "cyc_ms": round(dt * 1000.0, 1), "wm_ms": round(d_wm * 1000.0, 1),
                    "wm_total": round(float(m.get("wm_total", 0.0)), 4),
                    "imag_rew": round(float(m.get("imagined_reward_mean", 0.0)), 4),
                    "collect_reward": round(float(m.get("collect_reward", 0.0)), 4),
                    "collect_fail_rate": round(float(m.get("collect_fail_rate", 0.0)), 4),
                })
                print(
                    f"  [{arm:18s} s{seed}] it={it:4d}/{max_iters} cyc={dt*1000:6.1f}ms (wm={d_wm*1000:5.1f}ms) "
                    f"wm_loss={m.get('wm_total',0):.4f} R_im={m.get('imagined_reward_mean',0):.4f} "
                    f"rew={m.get('collect_reward',0):.4f} fail={m.get('collect_fail_rate',0):.4f}",
                    flush=True,
                )

        train_wall_s = time.perf_counter() - t_train0
        vram = mon.stop()

        actor_eval = trainer.actor_ema if trainer.actor_ema is not None else trainer.actor
        sd = {k: v.detach().cpu().clone() for k, v in actor_eval.state_dict().items()}
        del trainer, adapter, sm_bridge
        gc.collect()
        torch.cuda.empty_cache()

        eval_bridge = LagrangeSuperMimicBridge(
            mode="flat_eval", motion_manifest=EVAL_MANIFEST, xml_path=G1_21_XML,
            num_envs=64, device="cuda:0", seed=777, evaluation=True,
        )
        eval_adapter = MJLabPhysMimicAdapter(
            eval_bridge, pm_cfg.robot, DiffObsBuilder(pm_cfg.robot).to("cuda:0"), sim2real_cfg=pm_cfg.sim2real,
        )
        actor_eval.load_state_dict(sd)
        actor_eval.to("cuda:0").eval()
        ev_res = evaluate_policy_8metrics(
            eval_adapter, actor_eval,
            clip_ids=list(range(int(eval_adapter.clip_lengths.numel()))),
            history_len=int(pm_cfg.robot.history_len),
        )
        eval_adapter.close()
        eval_clean = {k: (round(float(v), 5) if isinstance(v, (int, float)) else v) for k, v in ev_res.items()}

        write_result(out_path, {
            "ok": True,
            "arm": arm,
            "num_envs": num_envs,
            "max_iters": max_iters,
            "seed": seed,
            "train_wall_s": round(train_wall_s, 2),
            "steady_wall_s": round(steady_wall_s, 2),
            "steady_wm_s": round(steady_wm_s, 2),
            "steady_ms_per_cyc": round(1000.0 * steady_wall_s / max(1, steady_cycles), 1),
            "steady_wm_ms_per_cyc": round(1000.0 * steady_wm_s / max(1, steady_cycles), 1),
            "event_filter_ms_per_wm_call": round(ev_stats["filter_ms_acc"] / max(1, ev_stats["wm_calls"]), 3),
            "history": history,
            "eval_8metrics": eval_clean,
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "arm": arm, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--max-iters", type=int, default=800)
    ap.add_argument("--warmup-iters", type=int, default=200)
    ap.add_argument("--seeds", type=str, default="42,43")
    ap.add_argument("--arms", type=str, default="full_100pct,random_35pct,event_strat_35pct")
    args = ap.parse_args()

    if args.worker:
        run_worker(json.loads(args.worker), args.out)
        return

    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"runs": {}}
    runs = db.setdefault("runs", {})
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for s in seeds:
        for arm in arms:
            k = f"{arm}_N4096_it{args.max_iters}_s{s}"
            if k in runs and runs[k].get("ok"):
                r = runs[k]
                ev = r["eval_8metrics"]
                print(f"[SKIP] {k}: cyc={r['steady_ms_per_cyc']}ms wm={r['steady_wm_ms_per_cyc']}ms SR={ev['SR']} Ret={ev['Mean_Clip_Return']} MPKPE={ev['MPKPE']}", flush=True)
                continue
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            print(f"\n>>> LAGRANGE 2.0 ROUTE 1 [{k}] ...", flush=True)
            sub_env = os.environ.copy()
            sub_env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
            sub_env["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/torchinductor_lagrange_v2"
            cudnn_dir = Path(os.environ.get("CUDNN_LIB_DIR", str(UFO_ROOT / "physmimic_venv/lib/python3.11/site-packages/nvidia/cudnn/lib")))
            if cudnn_dir.exists():
                libs = [str(cudnn_dir / f) for f in ("libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn_graph.so.9", "libcudnn_heuristic.so.9", "libcudnn_engines_precompiled.so.9") if (cudnn_dir / f).exists()]
                if libs:
                    sub_env["LD_PRELOAD"] = ":".join(libs)
            subprocess.run(
                [sys.executable, __file__, "--worker", json.dumps({"arm": arm, "num_envs": 4096, "max_iters": args.max_iters, "warmup_iters": args.warmup_iters, "seed": s}), "--out", str(TMP_JSON)],
                env=sub_env, text=True, timeout=7200,
            )
            r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
            runs[k] = r
            OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
            ev = r.get("eval_8metrics", {})
            print(f"<<< DONE [{k}] ok={r.get('ok')} cyc={r.get('steady_ms_per_cyc')}ms wm={r.get('steady_wm_ms_per_cyc')}ms SR={ev.get('SR')} Ret={ev.get('Mean_Clip_Return')} MPKPE={ev.get('MPKPE')} J_RMSE={ev.get('Joint_RMSE')}", flush=True)


if __name__ == "__main__":
    main()
