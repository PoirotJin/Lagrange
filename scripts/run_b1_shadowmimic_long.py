#!/usr/bin/env python3
"""Route B1 (`feat/lagrange-v2`): Long-Horizon ShadowMimic v6_clean Equal-Wall-Clock Verification.

Runs exclusive-GPU, clean-provenance long-horizon comparison of unmodified ShadowMimic
(`PhysMimic v6_clean` R-SHAC + SE(3) World Model) atop Lagrange's 4-Topo G1-21DoF runtime (N=4,096):
  - Arm 1 (`baseline_6upd`): Standard `wm_updates_per_iter = 6`, runs `max_iters = 3,000`, records wall-clock `T_base(seed)`.
  - Arm 2 (`random_2upd`):   Step-amortized `wm_updates_per_iter = 2` (100% uniform replay, zero selection bias!),
                             runs for **equal wall-clock `T_base(seed)`** (up to safety ceiling `hard_max_iters = 6,000`).

Captures BOTH comparisons in one clean run across 3 paired seeds [42, 43, 44]:
  1. Equal-Iteration snapshots at `[1000, 2000, 3000]` iters -> speed & convergence curve at matched iters.
  2. Equal-Wall-Clock final snapshot at `t = T_base(seed)` -> held-out 8-metric quality at identical GPU time!
  3. All snapshots evaluated on official 37-clip held-out LAFAN1/UFO 8-metric suite
     (SR, MPKPE, Joint_RMSE, Contact_F1, Mean_Clip_Return).
  4. Saves final EMA actor checkpoints to `./outputs/runs/checkpoints_b1_shadowmimic/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
SHADOWMIMIC_ROOT = REPO_ROOT / "shadowmimic_v6"
UFO_ROOT = REPO_ROOT / "ufo_root"
SUPERMIMIC_ROOT = UFO_ROOT / "SuperMimic_62458d2"
G1_21_XML = str(UFO_ROOT / "g1_assets/assets/unitree_g1_23dof/g1_21dof.xml")
TRAIN_MANIFEST = str(UFO_ROOT / "lafan_ufo_recovery_g1/lafan_ufo_train.json")
EVAL_MANIFEST = str(UFO_ROOT / "lafan_ufo_recovery_g1/lafan_ufo_eval.json")

for p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "scripts"),
    str(REPO_ROOT / "scripts" / "cross_engine"),
    str(SHADOWMIMIC_ROOT),
    str(SHADOWMIMIC_ROOT / "scripts"),
    str(SUPERMIMIC_ROOT),
):
    if p not in sys.path:
        sys.path.insert(0, p)


def run_worker(cfg: Dict[str, Any], out_path: str) -> None:
    warnings.filterwarnings("ignore")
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
    base_iters = int(cfg["base_iters"])
    hard_max_iters = int(cfg["hard_max_iters"])
    wall_budget_s: Optional[float] = float(cfg["wall_budget_s"]) if cfg.get("wall_budget_s") is not None else None
    warmup_iters = int(cfg["warmup_iters"])
    seed = int(cfg["seed"])
    snap_iters = sorted({int(x) for x in cfg["snap_iters"] if int(x) > 0})
    ckpt_dir = Path(cfg["ckpt_dir"]) if cfg.get("ckpt_dir") else None

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    pm_cfg = PhysMimicConfig()
    apply_json_preset(pm_cfg, str(SHADOWMIMIC_ROOT / "configs/physmimic_v6_clean.json"))
    pm_cfg.robot = get_robot_config("g1_21dof")
    apply_json_preset(pm_cfg, str(SHADOWMIMIC_ROOT / "configs/physmimic_v6_clean.json"))

    pm_cfg.train.num_envs = num_envs
    pm_cfg.train.warmup_iters = warmup_iters
    pm_cfg.train.seed = seed
    pm_cfg.train.compile_mode = str(cfg.get("compile_mode", "default"))
    pm_cfg.train.checkpoint_interval = hard_max_iters + 1000
    pm_cfg.train.replay_capacity = min(1400, max(200, int(base_iters * 3) + 60))
    pm_cfg.wm.wm_norm_freeze_iter = min(400, warmup_iters)
    pm_cfg.train.lr_decay_start_iter = min(500, warmup_iters + 100)

    if arm == "baseline_6upd":
        pm_cfg.train.wm_updates_per_iter = 6
        pm_cfg.train.max_iterations = base_iters
        stop_iter = base_iters
    elif arm == "random_2upd":
        pm_cfg.train.wm_updates_per_iter = 2
        # Anchor cosine LR schedule cleanly to expected equal-wall-clock horizon (~1.5x base_iters)
        expected_eq_iters = max(base_iters, int(round(base_iters * 1.5))) if wall_budget_s is not None else base_iters
        pm_cfg.train.max_iterations = min(hard_max_iters, expected_eq_iters)
        stop_iter = hard_max_iters if wall_budget_s is not None else base_iters
    else:
        raise ValueError(f"Unknown B1 arm: {arm!r}")

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        t_build0 = time.perf_counter()
        sm_bridge = LagrangeSuperMimicBridge(
            mode="lagrange",
            motion_manifest=TRAIN_MANIFEST,
            xml_path=G1_21_XML,
            num_envs=num_envs,
            device="cuda:0",
            seed=seed,
            evaluation=False,
        )
        adapter = MJLabPhysMimicAdapter(
            sm_bridge, pm_cfg.robot, DiffObsBuilder(pm_cfg.robot).to("cuda:0"), sim2real_cfg=pm_cfg.sim2real,
        )
        trainer = PhysMimicTrainer(adapter, pm_cfg)
        torch.cuda.synchronize()
        build_s = round(time.perf_counter() - t_build0, 2)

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
        history: List[Dict[str, Any]] = []
        snapshots: List[Dict[str, Any]] = []
        snapped_milestones = set()
        steady_wall_s = 0.0
        steady_wm_s = 0.0
        steady_cycles = 0
        cyc = 0
        stop_reason = "max_iters"

        while int(trainer.iteration) < stop_iter:
            cyc += 1
            prev_wm = wm_s[0]
            it_before = int(trainer.iteration)
            t0 = time.perf_counter()
            m = trainer.step_iteration()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            d_wm = wm_s[0] - prev_wm
            elapsed = time.perf_counter() - t_train0

            crossed_warmup = (it_before < warmup_iters) and (int(trainer.iteration) >= warmup_iters)
            if cyc > 1 and not crossed_warmup:
                steady_wall_s += dt
                steady_wm_s += d_wm
                steady_cycles += 1

            it = int(trainer.iteration)
            # Capture milestone snapshots (first cycle crossing each milestone)
            for ms in snap_iters:
                if ms not in snapped_milestones and it >= ms:
                    snapped_milestones.add(ms)
                    actor_src = trainer.actor_ema if trainer.actor_ema is not None else trainer.actor
                    sd = {k: v.detach().cpu().clone() for k, v in actor_src.state_dict().items()}
                    snapshots.append({"label": f"it{ms}", "iter": it, "wall_s": round(elapsed, 2), "sd": sd})

            if it <= 8 or it % 200 < 4 or it >= stop_iter:
                rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                history.append({
                    "iter": it,
                    "wall_s": round(elapsed, 2),
                    "cyc_ms": round(dt * 1000.0, 1),
                    "wm_ms": round(d_wm * 1000.0, 1),
                    "wm_total": round(float(m.get("wm_total", 0.0)), 4),
                    "imag_rew": round(float(m.get("imagined_reward_mean", 0.0)), 4),
                    "collect_reward": round(float(m.get("collect_reward", 0.0)), 4),
                    "collect_fail_rate": round(float(m.get("collect_fail_rate", 0.0)), 4),
                    "cpu_rss_mb": round(rss_mb, 1),
                })
                print(
                    f"  [{arm:14s} s{seed}] it={it:4d} wall={elapsed:6.1f}s cyc={dt*1000:5.1f}ms (wm={d_wm*1000:5.1f}ms) "
                    f"wm={m.get('wm_total', 0):.4f} R_im={m.get('imagined_reward_mean', 0):.4f} "
                    f"rew={m.get('collect_reward', 0):.4f} fail={m.get('collect_fail_rate', 0):.4f}",
                    flush=True,
                )

            if wall_budget_s is not None and elapsed >= wall_budget_s:
                stop_reason = "wall_budget_reached"
                break

        train_wall_s = time.perf_counter() - t_train0
        final_iter = int(trainer.iteration)
        vram = mon.stop()

        actor_eval = trainer.actor_ema if trainer.actor_ema is not None else trainer.actor
        final_sd = {k: v.detach().cpu().clone() for k, v in actor_eval.state_dict().items()}
        if not snapshots or snapshots[-1]["iter"] != final_iter:
            snapshots.append({"label": "final", "iter": final_iter, "wall_s": round(train_wall_s, 2), "sd": final_sd})
        else:
            snapshots[-1]["is_final"] = True

        saved_ckpt = None
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            cp = ckpt_dir / f"b1_{arm}_it{final_iter}_s{seed}.pt"
            torch.save(
                {"arm": arm, "seed": seed, "final_iter": final_iter, "train_wall_s": round(train_wall_s, 2), "actor_ema_state_dict": final_sd},
                cp,
            )
            saved_ckpt = str(cp)

        del trainer, adapter, sm_bridge
        gc.collect()
        torch.cuda.empty_cache()

        # Official 37-clip held-out LAFAN1/UFO 8-metric evaluation across every milestone + final
        eval_bridge = LagrangeSuperMimicBridge(
            mode="flat_eval", motion_manifest=EVAL_MANIFEST, xml_path=G1_21_XML,
            num_envs=64, device="cuda:0", seed=777, evaluation=True,
        )
        eval_adapter = MJLabPhysMimicAdapter(
            eval_bridge, pm_cfg.robot, DiffObsBuilder(pm_cfg.robot).to("cuda:0"), sim2real_cfg=pm_cfg.sim2real,
        )
        actor_eval.to("cuda:0").eval()
        eval_curve: List[Dict[str, Any]] = []
        eval_by_label: Dict[str, Any] = {}
        clip_ids = list(range(int(eval_adapter.clip_lengths.numel())))
        for sn in snapshots:
            actor_eval.load_state_dict(sn["sd"])
            ev_res = evaluate_policy_8metrics(
                eval_adapter, actor_eval, clip_ids=clip_ids, history_len=int(pm_cfg.robot.history_len),
            )
            ev_clean = {k: (round(float(v), 5) if isinstance(v, (int, float)) else v) for k, v in ev_res.items()}
            rec = {"label": sn["label"], "iter": sn["iter"], "wall_s": sn["wall_s"], "eval_8metrics": ev_clean}
            eval_curve.append(rec)
            eval_by_label[sn["label"]] = rec
            print(
                f"  [EVAL 37-CLIP {arm:14s} s{seed} {sn['label']:6s} it={sn['iter']:4d} t={sn['wall_s']:6.1f}s] "
                f"SR={ev_clean.get('SR')} Ret={ev_clean.get('Mean_Clip_Return')} MPKPE={ev_clean.get('MPKPE')} "
                f"J_RMSE={ev_clean.get('Joint_RMSE')} CF1={ev_clean.get('Contact_F1')}",
                flush=True,
            )
        eval_adapter.close()
        final_eval = eval_curve[-1]["eval_8metrics"]

        write_result(out_path, {
            "ok": True,
            "arm": arm,
            "seed": seed,
            "num_envs": num_envs,
            "base_iters": base_iters,
            "final_iter": final_iter,
            "wall_budget_s": wall_budget_s,
            "stop_reason": stop_reason,
            "build_s": build_s,
            "train_wall_s": round(train_wall_s, 2),
            "steady_wall_s": round(steady_wall_s, 2),
            "steady_wm_s": round(steady_wm_s, 2),
            "steady_ms_per_cyc": round(1000.0 * steady_wall_s / max(1, steady_cycles), 1),
            "steady_wm_ms_per_cyc": round(1000.0 * steady_wm_s / max(1, steady_cycles), 1),
            "saved_ckpt": saved_ckpt,
            "eval_8metrics_final": final_eval,
            "eval_curve": eval_curve,
            "history": history,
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
    ap.add_argument("--result-json", type=str, default="./outputs/runs/b1_shadowmimic_long_rtx5880.json")
    ap.add_argument("--ckpt-dir", type=str, default="./outputs/runs/checkpoints_b1_shadowmimic")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--base-iters", type=int, default=3000)
    ap.add_argument("--hard-max-iters", type=int, default=6000)
    ap.add_argument("--warmup-iters", type=int, default=400)
    ap.add_argument("--snap-iters", type=str, default="1000,2000,3000")
    ap.add_argument("--compile-mode", type=str, default="default")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        run_worker(json.loads(args.worker), args.out)
        return

    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.parent / "_tmp_b1_shadowmimic_worker.json"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    snap_iters = [int(x) for x in args.snap_iters.split(",") if x.strip()]

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={
            "benchmark": "b1_shadowmimic_long_eq_wallclock",
            "seeds": seeds,
            "num_envs": args.num_envs,
            "base_iters": args.base_iters,
            "hard_max_iters": args.hard_max_iters,
            "warmup_iters": args.warmup_iters,
            "snap_iters": snap_iters,
            "compile_mode": args.compile_mode,
        },
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    db: Dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {"runs": {}}
    db["provenance"] = prov
    runs = db.setdefault("runs", {})

    sub_env = os.environ.copy()
    sub_env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
    sub_env["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/torchinductor_lagrange_v2"

    for s in seeds:
        # Run `baseline_6upd` FIRST for each seed so `random_2upd` receives its exact paired equal-wall-clock budget T_base(seed)!
        for arm in ("baseline_6upd", "random_2upd"):
            k = f"{arm}_N{args.num_envs}_base{args.base_iters}_s{s}"
            if k in runs and runs[k].get("ok"):
                r = runs[k]
                ev = r["eval_8metrics_final"]
                print(
                    f"[SKIP] {k:34s} it={r['final_iter']} wall={r['train_wall_s']}s cyc={r['steady_ms_per_cyc']}ms "
                    f"SR={ev.get('SR')} Ret={ev.get('Mean_Clip_Return')} MPKPE={ev.get('MPKPE')}",
                    flush=True,
                )
                continue

            wall_budget = None
            if arm == "random_2upd":
                base_k = f"baseline_6upd_N{args.num_envs}_base{args.base_iters}_s{s}"
                if base_k in runs and runs[base_k].get("ok"):
                    wall_budget = float(runs[base_k]["train_wall_s"])

            if tmp_json.exists():
                tmp_json.unlink()
            print(f"\n>>> B1 SHADOWMIMIC LONG [{k}] (wall_budget={wall_budget}) ...", flush=True)
            subprocess.run(
                [
                    sys.executable, __file__, "--worker",
                    json.dumps({
                        "arm": arm,
                        "num_envs": args.num_envs,
                        "base_iters": args.base_iters,
                        "hard_max_iters": args.hard_max_iters,
                        "wall_budget_s": wall_budget,
                        "warmup_iters": args.warmup_iters,
                        "seed": s,
                        "snap_iters": snap_iters,
                        "compile_mode": args.compile_mode,
                        "ckpt_dir": args.ckpt_dir,
                    }),
                    "--out", str(tmp_json),
                ],
                env=sub_env,
                text=True,
                timeout=18000,
            )
            r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
            runs[k] = r
            out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
            if r.get("ok"):
                ev = r["eval_8metrics_final"]
                print(
                    f"<<< DONE [{k:34s}] it={r['final_iter']} wall={r['train_wall_s']}s cyc={r['steady_ms_per_cyc']}ms "
                    f"(wm={r['steady_wm_ms_per_cyc']}ms) SR={ev.get('SR')} Ret={ev.get('Mean_Clip_Return')} "
                    f"MPKPE={ev.get('MPKPE')} J_RMSE={ev.get('Joint_RMSE')}",
                    flush=True,
                )
            else:
                print(f"<<< FAIL [{k:34s}]: {r.get('error')}", flush=True)

    # Aggregate equal-wall-clock AND equal-iteration (it=base_iters) summaries
    summary: Dict[str, Any] = {}
    for arm in ("baseline_6upd", "random_2upd"):
        recs = [
            runs[f"{arm}_N{args.num_envs}_base{args.base_iters}_s{s}"]
            for s in seeds
            if f"{arm}_N{args.num_envs}_base{args.base_iters}_s{s}" in runs
            and runs[f"{arm}_N{args.num_envs}_base{args.base_iters}_s{s}"].get("ok")
        ]
        if recs:
            # Extract equal-iteration (at base_iters) record if present
            eq_it_label = f"it{args.base_iters}"
            eq_it_evals = []
            eq_it_walls = []
            for r in recs:
                m = next((c for c in r.get("eval_curve", []) if c["label"] == eq_it_label), None)
                if m is not None:
                    eq_it_evals.append(m["eval_8metrics"])
                    eq_it_walls.append(m["wall_s"])
            summary[arm] = {
                "n_seeds": len(recs),
                "final_iter": iqm_bootstrap_ci([r["final_iter"] for r in recs]),
                "train_wall_s": iqm_bootstrap_ci([r["train_wall_s"] for r in recs]),
                "steady_ms_per_cyc": iqm_bootstrap_ci([r["steady_ms_per_cyc"] for r in recs]),
                "steady_wm_ms_per_cyc": iqm_bootstrap_ci([r["steady_wm_ms_per_cyc"] for r in recs]),
                "vram_gb": iqm_bootstrap_ci([r["effective_peak_mb"] / 1024.0 for r in recs]),
                "final_eq_wall_SR": iqm_bootstrap_ci([r["eval_8metrics_final"]["SR"] for r in recs]),
                "final_eq_wall_Return": iqm_bootstrap_ci([r["eval_8metrics_final"]["Mean_Clip_Return"] for r in recs]),
                "final_eq_wall_MPKPE": iqm_bootstrap_ci([r["eval_8metrics_final"]["MPKPE"] for r in recs]),
                "final_eq_wall_Joint_RMSE": iqm_bootstrap_ci([r["eval_8metrics_final"]["Joint_RMSE"] for r in recs]),
                "final_eq_wall_Contact_F1": iqm_bootstrap_ci([r["eval_8metrics_final"]["Contact_F1"] for r in recs]),
            }
            if eq_it_evals:
                summary[arm]["eq_iter_wall_s"] = iqm_bootstrap_ci(eq_it_walls)
                summary[arm]["eq_iter_SR"] = iqm_bootstrap_ci([e["SR"] for e in eq_it_evals])
                summary[arm]["eq_iter_Return"] = iqm_bootstrap_ci([e["Mean_Clip_Return"] for e in eq_it_evals])
                summary[arm]["eq_iter_MPKPE"] = iqm_bootstrap_ci([e["MPKPE"] for e in eq_it_evals])
    if "baseline_6upd" in summary and "random_2upd" in summary:
        summary["comparison"] = {
            "steady_cyc_speedup": round(
                summary["baseline_6upd"]["steady_ms_per_cyc"]["iqm"] / max(1e-6, summary["random_2upd"]["steady_ms_per_cyc"]["iqm"]),
                3,
            ),
            "wm_speedup": round(
                summary["baseline_6upd"]["steady_wm_ms_per_cyc"]["iqm"] / max(1e-6, summary["random_2upd"]["steady_wm_ms_per_cyc"]["iqm"]),
                3,
            ),
            "extra_iters_in_eq_wallclock_ratio": round(
                summary["random_2upd"]["final_iter"]["iqm"] / max(1e-6, summary["baseline_6upd"]["final_iter"]["iqm"]),
                3,
            ),
        }
    db["summary"] = summary
    out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
    print("\n=== B1 LONG-HORIZON SHADOWMIMIC SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
