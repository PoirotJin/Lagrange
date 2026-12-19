#!/usr/bin/env python3
"""Train 100% unmodified ShadowMimic (PhysMimic v6_clean R-SHAC + SE(3) World Model)
directly atop Lagrange's heterogeneous multi-bucket GPU runtime vs. Unified Superset (K=1).

Isolated subprocess per arm + per-PID NVML VRAM + official 8-metric held-out LAFAN1/UFO eval.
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

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
SHADOWMIMIC_ROOT = BASE / "shadowmimic_v6"
SUPERMIMIC_ROOT = Path("./external_assets/SuperMimic_62458d2")
G1_21_XML = "./external_assets/g1_assets/assets/unitree_g1_23dof/g1_21dof.xml"
TRAIN_MANIFEST = "./external_assets/lafan_ufo_recovery_g1/lafan_ufo_train.json"
EVAL_MANIFEST = "./external_assets/lafan_ufo_recovery_g1/lafan_ufo_eval.json"
OUT_JSON = BASE / "results" / "shadowmimic_on_lagrange_rtx5880.json"
TMP_JSON = BASE / "results" / "_tmp_shadowmimic_lagrange.json"


def run_worker(cfg: Dict[str, Any], out_path: str) -> None:
    warnings.filterwarnings("ignore")
    for p in (str(BASE / "humalab"), str(BASE / "scripts"), str(SHADOWMIMIC_ROOT), str(SUPERMIMIC_ROOT)):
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

    # Reuse ShadowMimic's official preset loader
    sys.path.insert(0, str(SHADOWMIMIC_ROOT / "scripts"))
    from train_physmimic import apply_json_preset

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    max_iters = int(cfg["max_iters"])
    warmup_iters = int(cfg["warmup_iters"])
    seed = int(cfg["seed"])
    compile_mode = str(cfg.get("compile_mode", "off"))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    pm_cfg = PhysMimicConfig()
    apply_json_preset(pm_cfg, str(SHADOWMIMIC_ROOT / "configs/physmimic_v6_clean.json"))
    pm_cfg.robot = get_robot_config("g1_21dof")
    # Re-apply v6_clean fields onto robot config
    apply_json_preset(pm_cfg, str(SHADOWMIMIC_ROOT / "configs/physmimic_v6_clean.json"))
    pm_cfg.train.num_envs = num_envs
    pm_cfg.train.max_iterations = max_iters
    pm_cfg.train.warmup_iters = warmup_iters
    pm_cfg.train.seed = seed
    if compile_mode in ("off", "none"):
        pm_cfg.train.compile_mode = "none"
    else:
        pm_cfg.train.compile_mode = compile_mode
    pm_cfg.train.checkpoint_interval = max_iters + 1000
    pm_cfg.train.replay_capacity = min(int(pm_cfg.train.replay_capacity), max(400, int(max_iters * pm_cfg.train.collect_steps) + 50))
    pm_cfg.wm.wm_norm_freeze_iter = min(int(pm_cfg.wm.wm_norm_freeze_iter), warmup_iters)
    pm_cfg.train.lr_decay_start_iter = min(int(pm_cfg.train.lr_decay_start_iter), warmup_iters + 50)

    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        t_build0 = time.perf_counter()
        sm_bridge = LagrangeSuperMimicBridge(
            mode=mode,
            motion_manifest=TRAIN_MANIFEST,
            xml_path=G1_21_XML,
            num_envs=num_envs,
            device="cuda:0",
            seed=seed,
            evaluation=False,
        )
        adapter = MJLabPhysMimicAdapter(
            sm_bridge,
            pm_cfg.robot,
            DiffObsBuilder(pm_cfg.robot).to("cuda:0"),
            sim2real_cfg=pm_cfg.sim2real,
        )
        trainer = PhysMimicTrainer(adapter, pm_cfg)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_build0

        # Instrument pure physics step time vs total iteration wall-clock (zero edits to PhysMimicTrainer)
        sim_step_s = [0.0]
        _orig_sm_step = sm_bridge.step

        def _timed_sm_step(act_plant: torch.Tensor) -> Dict[str, Any]:
            torch.cuda.synchronize()
            _ts0 = time.perf_counter()
            _out = _orig_sm_step(act_plant)
            torch.cuda.synchronize()
            sim_step_s[0] += time.perf_counter() - _ts0
            return _out

        sm_bridge.step = _timed_sm_step  # type: ignore[method-assign]
        history = []

        t_train0 = time.perf_counter()
        log_every = max(int(pm_cfg.train.updates_per_collect), min(100, max(20, max_iters // 10)))
        last_logged_it = -1
        cyc_idx = 0
        saw_post_warmup = False
        compile_wall_s = 0.0
        steady_wall_s = 0.0
        steady_sim_s = 0.0
        steady_sim_steps = 0
        while trainer.iteration < max_iters:
            cyc_idx += 1
            is_compile_cyc = (compile_mode not in ("off", "none")) and (
                cyc_idx == 1 or ((not saw_post_warmup) and trainer.iteration >= warmup_iters)
            )
            if trainer.iteration >= warmup_iters:
                saw_post_warmup = True
            prev_sim_s = sim_step_s[0]
            prev_steps = int(trainer.sim_steps)
            t0 = time.perf_counter()
            metrics = trainer.step_iteration()
            torch.cuda.synchronize()
            dt_it = time.perf_counter() - t0
            d_sim_s = sim_step_s[0] - prev_sim_s
            d_steps = int(trainer.sim_steps) - prev_steps
            if is_compile_cyc:
                compile_wall_s += dt_it
            else:
                steady_wall_s += dt_it
                steady_sim_s += d_sim_s
                steady_sim_steps += d_steps
            it = int(trainer.iteration)
            if last_logged_it < 0 or (it - last_logged_it) >= log_every or it >= max_iters:
                last_logged_it = it
                rec = {
                    "iter": it,
                    "wall_s": round(time.perf_counter() - t_train0, 2),
                    "step_iter_ms": round(dt_it * 1000.0, 1),
                    "sim_steps": int(trainer.sim_steps),
                    "wm_total": round(float(metrics.get("wm_total", 0.0)), 5),
                    "wm_state": round(float(metrics.get("wm_state", 0.0)), 5),
                    "critic_loss": round(float(metrics.get("critic_loss", 0.0)), 5),
                    "sm_loss": round(float(metrics.get("sm_loss", 0.0)), 5),
                    "imag_rew": round(float(metrics.get("imagined_reward_mean", 0.0)), 4),
                    "collect_reward": round(float(metrics.get("collect_reward", 0.0)), 4),
                    "collect_fail_rate": round(float(metrics.get("collect_fail_rate", 0.0)), 4),
                }
                history.append(rec)
                print(
                    f"  [{mode:8s} s{seed}] it={it:4d}/{max_iters} wall={rec['wall_s']:6.1f}s "
                    f"({rec['step_iter_ms']:5.1f}ms/cyc) wm={rec['wm_total']:.4f} crit={rec['critic_loss']:.4f} "
                    f"R_im={rec['imag_rew']:.3f} rew={rec['collect_reward']:.4f} fail={rec['collect_fail_rate']:.3f}",
                    flush=True,
                )

        torch.cuda.synchronize()
        train_wall_s = time.perf_counter() - t_train0
        vram = mon.stop()

        total_sim_steps = int(trainer.sim_steps)
        e2e_fps = total_sim_steps / max(1e-6, train_wall_s)
        pure_sim_s = sim_step_s[0]
        pure_sim_fps = total_sim_steps / max(1e-6, pure_sim_s)
        update_wall_s = max(0.0, train_wall_s - pure_sim_s)
        sim_frac_pct = 100.0 * pure_sim_s / max(1e-6, train_wall_s)
        steady_e2e_fps = steady_sim_steps / max(1e-6, steady_wall_s) if steady_wall_s > 0 else e2e_fps
        steady_pure_sim_fps = steady_sim_steps / max(1e-6, steady_sim_s) if steady_sim_s > 0 else pure_sim_fps
        steady_sim_frac_pct = 100.0 * steady_sim_s / max(1e-6, steady_wall_s) if steady_wall_s > 0 else sim_frac_pct
        fault_steps = int(sm_bridge.total_fault_env_steps)
        ovf_steps = int(sm_bridge.total_overflow_steps)

        # Save actor state_dict to CPU RAM + checkpoint file, tear down training env cleanly, then run official 8-metric eval
        actor_eval_module = trainer.actor_ema if trainer.actor_ema is not None else trainer.actor
        actor_sd = {k: v.detach().cpu().clone() for k, v in actor_eval_module.state_dict().items()}
        ckpt_dir = BASE / "results" / "shadowmimic_ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"shadowmimic_{mode}_N{num_envs}_it{max_iters}_s{seed}.pt"
        trainer.save_checkpoint(ckpt_path)
        del trainer, adapter, sm_bridge
        gc.collect()
        torch.cuda.empty_cache()

        eval_bridge = LagrangeSuperMimicBridge(
            mode="flat_eval",
            motion_manifest=EVAL_MANIFEST,
            xml_path=G1_21_XML,
            num_envs=64,
            device="cuda:0",
            seed=777,
            evaluation=True,
        )
        eval_adapter = MJLabPhysMimicAdapter(
            eval_bridge,
            pm_cfg.robot,
            DiffObsBuilder(pm_cfg.robot).to("cuda:0"),
            sim2real_cfg=pm_cfg.sim2real,
        )
        actor_eval_module.load_state_dict(actor_sd)
        actor_eval_module.to("cuda:0").eval()
        n_eval_clips = int(eval_adapter.clip_lengths.numel())
        eval_res = evaluate_policy_8metrics(
            eval_adapter,
            actor_eval_module,
            clip_ids=list(range(n_eval_clips)),
            history_len=int(pm_cfg.robot.history_len),
        )
        eval_clean = {k: (round(float(v), 5) if isinstance(v, (int, float)) else v) for k, v in eval_res.items()}
        eval_adapter.close()

        write_result(out_path, {
            "ok": True,
            "mode": mode,
            "num_envs": num_envs,
            "max_iters": max_iters,
            "warmup_iters": warmup_iters,
            "seed": seed,
            "build_s": round(build_s, 2),
            "train_wall_s": round(train_wall_s, 2),
            "compile_wall_s": round(compile_wall_s, 2),
            "steady_wall_s": round(steady_wall_s, 2),
            "pure_sim_s": round(pure_sim_s, 2),
            "update_wall_s": round(update_wall_s, 2),
            "sim_frac_pct": round(sim_frac_pct, 2),
            "steady_sim_frac_pct": round(steady_sim_frac_pct, 2),
            "total_sim_steps": total_sim_steps,
            "e2e_fps": round(e2e_fps, 1),
            "steady_e2e_fps": round(steady_e2e_fps, 1),
            "pure_sim_fps": round(pure_sim_fps, 1),
            "steady_pure_sim_fps": round(steady_pure_sim_fps, 1),
            "overflow_steps": ovf_steps,
            "fault_env_steps": fault_steps,
            "history": history,
            "eval_8metrics": eval_clean,
            **vram,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "mode": mode, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--modes", type=str, default="lagrange,unified")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--max-iters", type=int, default=300)
    ap.add_argument("--warmup-iters", type=int, default=100)
    ap.add_argument("--seeds", type=str, default="42")
    ap.add_argument("--compile-mode", type=str, default="off")
    args = ap.parse_args()

    if args.worker:
        run_worker(json.loads(args.worker), args.out)
        return

    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"runs": {}}
    runs = db.setdefault("runs", {})

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for s in seeds:
        for m in modes:
            k = f"{m}_N{args.num_envs}_it{args.max_iters}_s{s}"
            if k in runs and runs[k].get("ok"):
                r = runs[k]
                ev = r.get("eval_8metrics", {})
                print(f"[SKIP] {k}: FPS={r['e2e_fps']} VRAM={r['proc_nvml_peak_mb']/1024:.2f}G SR={ev.get('SR')} Ret={ev.get('Mean_Clip_Return')}", flush=True)
                continue
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            print(f"\n>>> RUN [{k}] ...", flush=True)
            cmd = [
                sys.executable, __file__, "--worker",
                json.dumps({
                    "mode": m, "num_envs": args.num_envs, "max_iters": args.max_iters,
                    "warmup_iters": args.warmup_iters, "seed": s, "compile_mode": args.compile_mode,
                }),
                "--out", str(TMP_JSON),
            ]
            # Preload CUDA-12-compatible cuDNN 9.7 libs so PyTorch 2.7.1+cu126 isn't shadowed by cu13 cuDNN
            sub_env = os.environ.copy()
            sub_env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
            sub_env["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/torchinductor_shadowmimic"
            cudnn_dir = Path("./external_assets/physmimic_venv/lib/python3.11/site-packages/nvidia/cudnn/lib")
            if cudnn_dir.exists():
                preload_libs = [
                    str(cudnn_dir / lib)
                    for lib in (
                        "libcudnn.so.9",
                        "libcudnn_ops.so.9",
                        "libcudnn_cnn.so.9",
                        "libcudnn_graph.so.9",
                        "libcudnn_heuristic.so.9",
                        "libcudnn_engines_precompiled.so.9",
                    )
                    if (cudnn_dir / lib).exists()
                ]
                sub_env["LD_PRELOAD"] = ":".join(preload_libs + ([sub_env["LD_PRELOAD"]] if sub_env.get("LD_PRELOAD") else []))
            subprocess.run(cmd, env=sub_env, text=True, timeout=7200)
            r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
            runs[k] = r
            OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
            ev = r.get("eval_8metrics", {})
            print(
                f"<<< DONE [{k}] ok={r.get('ok')} FPS={r.get('e2e_fps')} simFPS={r.get('pure_sim_fps')} wall={r.get('train_wall_s')}s "
                f"VRAM={r.get('proc_nvml_peak_mb', 0)/1024:.2f}G SR={ev.get('SR')} Ret={ev.get('Mean_Clip_Return')} "
                f"F1={ev.get('Contact_F1')} MPKPE={ev.get('MPKPE')} J_RMSE={ev.get('Joint_RMSE')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
