#!/usr/bin/env python3
"""Lagrange P0 Counterfactual E1: Same-Version MJWarp 4.1.0 Strong Baseline Ablation (Franka 4-Topo).

Cleanly decomposes Lagrange's heterogeneous speed & VRAM gains on the exact same MJWarp 4.1.0 engine,
exact same 4-Topology Franka Manipulation task (50% 1-Cube / 25% Drawer+1Cube / 15% 6-Cube / 10% 16-Cube),
exact same dynamic sinusoidal actions (Part A), and unmodified rsl-rl-lib 6.1.0 PPO (Part B):

  Part A — Dynamic-Action Scaling Sweep (N = 1024, 2048, 4096, 8192, 16384, 32768):
    1. `unified_oracle`          (K=1 superset 16-cube+drawer, nacon=160/w, nj=512)
    2. `indep4_serial_oracle`    (K=4 separate MJWarp 4.1.0 envs, serial Python loop + cat, uniform nacon=160/w, nj=512)
    3. `indep4_serial_fixed`     (K=4 separate MJWarp 4.1.0 envs, serial Python loop + cat, hand-tuned 32/32/96/160)
    4. `indep4_multistream_fixed`(K=4 separate MJWarp 4.1.0 envs, 2-phase async multi-stream + batched sync, 32/32/96/160)
    5. `lagrange_fused_fixed`    (K*=3 coalesced 1-Cube+Drawer + 2-phase async multi-stream, hand-tuned 32/96/160)
    6. `lagrange_fused_autocal`  (K*=3 coalesced + 2-phase async multi-stream + Stage-1 P99.9 Auto-Cal + Stage-2 Guard)

  Part B — Paired E2E PPO Strong Baseline Comparison (N=4096, 200 iters x 3 paired seeds [42, 43, 44]):
    Compares `indep4_serial_fixed`, `indep4_multistream_fixed`, `lagrange_fused_fixed`, and `lagrange_fused_autocal`
    with zero-leakage 34-D actor / 38-D critic obs (append_bucket_onehot=False), identical rewards,
    GPU eval + independent 4-subtask CPU MuJoCo 4.1.0 Referee, ddof=1 + IQM + 95% bootstrap CI.

Separates:
  - Removing midair padding (`unified_oracle` -> `indep4_serial_oracle`)
  - Manual per-topology budget sizing (`indep4_serial_oracle` -> `indep4_serial_fixed`)
  - 2-phase async multi-stream scheduling & batched sync (`indep4_serial_fixed` -> `indep4_multistream_fixed`)
  - SceneCompiler topology coalescing K=4 -> K*=3 (`indep4_multistream_fixed` -> `lagrange_fused_fixed`)
  - Stage-1 Auto-Calibration + Stage-2 Guard (`lagrange_fused_fixed` -> `lagrange_fused_autocal`)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "scripts" / "cross_engine")):
    if p not in sys.path:
        sys.path.insert(0, p)


class NaiveSerialMultiEnv:
    """Strong naive multi-instance MJWarp 4.1.0 baseline: K independent HumaLabManagerEnv instances
    sharing ONE serial CUDA stream, stepped sequentially in a standard Python `for` loop with
    `torch.cat` output merging (zero multi-stream overlap, zero batched cross-bucket sync).

    Each individual instance still enjoys full MJWarp 4.1.0 CUDA-graph physics & GPU resets
    (so this is a genuinely strong steelman baseline, NOT a strawman).
    """

    def __init__(self, envs: Sequence[Any], bucket_names: Sequence[str]) -> None:
        import torch

        self.envs = list(envs)
        self.bucket_names = list(bucket_names)
        self.device = self.envs[0].device
        self.use_gpu = self.envs[0].use_gpu
        self.num_buckets = len(self.envs)
        self.num_envs = sum(int(e.num_envs) for e in self.envs)
        self.num_obs = int(self.envs[0].num_obs)
        self.num_privileged_obs = int(self.envs[0].num_privileged_obs)
        self.num_actions = int(self.envs[0].num_actions)
        self.max_episode_steps = max(int(e.max_episode_steps) for e in self.envs)
        self.dt = float(self.envs[0].dt)

        self.slices: List[slice] = []
        self._bucket_gids_t: List[torch.Tensor] = []
        off = 0
        for e in self.envs:
            n = int(e.num_envs)
            self.slices.append(slice(off, off + n))
            self._bucket_gids_t.append(torch.arange(off, off + n, dtype=torch.long, device=self.device))
            off += n

    def reset(self, seed: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
        import torch

        pol_list = []
        crit_list = []
        for idx, e in enumerate(self.envs):
            obs, ex = e.reset(seed=(None if seed is None else seed + idx))
            cobs = ex.get("critic_obs")
            if cobs is None:
                cobs = ex.get("observations", {}).get("critic", obs)
            pol_list.append(obs)
            crit_list.append(cobs)
        policy_obs = torch.cat(pol_list, dim=0)
        critic_obs = torch.cat(crit_list, dim=0)
        return policy_obs, {
            "critic_obs": critic_obs,
            "observations": {"policy": policy_obs, "critic": critic_obs},
        }

    def step(self, actions: Any) -> Tuple[Any, Any, Any, Any, Dict[str, Any]]:
        import torch

        obs_l, cobs_l, rew_l, term_l, trunc_l, val_l, ovf_l = [], [], [], [], [], [], []
        any_ovf = False
        for e, sl in zip(self.envs, self.slices):
            obs_b, rew_b, term_b, trunc_b, ex_b = e.step(actions[sl])
            cobs_b = ex_b.get("critic_obs")
            if cobs_b is None:
                cobs_b = ex_b.get("observations", {}).get("critic", obs_b)
            obs_l.append(obs_b)
            cobs_l.append(cobs_b)
            rew_l.append(rew_b)
            term_l.append(term_b)
            trunc_l.append(trunc_b)
            val_l.append(ex_b["step_valid_mask"])
            ovf_l.append(ex_b["overflow_bits"])
            any_ovf = any_ovf or bool(ex_b.get("shared_pool_overflow", False))

        policy_obs = torch.cat(obs_l, dim=0)
        critic_obs = torch.cat(cobs_l, dim=0)
        return (
            policy_obs,
            torch.cat(rew_l, dim=0),
            torch.cat(term_l, dim=0),
            torch.cat(trunc_l, dim=0),
            {
                "critic_obs": critic_obs,
                "observations": {"policy": policy_obs, "critic": critic_obs},
                "step_valid_mask": torch.cat(val_l, dim=0),
                "overflow_bits": torch.cat(ovf_l, dim=0),
                "shared_pool_overflow": any_ovf,
            },
        )

    @property
    def episode_length_buf(self):
        import torch

        return torch.cat([e.episode_length_buf.to(dtype=torch.long, device=self.device) for e in self.envs], dim=0)

    @episode_length_buf.setter
    def episode_length_buf(self, values) -> None:
        for e, sl in zip(self.envs, self.slices):
            e.episode_length_buf.copy_(values[sl].to(device=e.device, dtype=e.episode_length_buf.dtype))

    def drop_rate(self) -> float:
        return max(float(e.drop_rate()) for e in self.envs)

    def compile_summary(self) -> Dict[str, Any]:
        return {
            "num_envs": self.num_envs,
            "num_buckets": self.num_buckets,
            "scheduler": "serial_python_loop",
            "buckets": [
                {
                    "name": name,
                    "num_envs": int(e.num_envs),
                    "nbody": int(e.mjm.nbody),
                    "naconmax": int(e.naconmax),
                    "njmax": int(e.njmax),
                }
                for name, e in zip(self.bucket_names, self.envs)
            ],
        }


def build_e1_franka_system(
    mode: str,
    num_envs: int,
    seed: int = 42,
    cal_budgets: Optional[Dict[str, Any]] = None,
):
    """Build one of the 6 E1 factorial ablation arms on Franka 4-Topo (MJWarp 4.1.0)."""
    import torch
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
    from run_a1_franka_credible import aligned64, build_franka_4topo_system, make_franka_bucket_env

    # Delegate existing A1 modes directly so there is zero drift vs A1
    if mode == "unified_oracle":
        return build_franka_4topo_system("unified_oracle", num_envs, seed=seed, cal_budgets=cal_budgets)
    if mode == "lagrange_fused_fixed":
        return build_franka_4topo_system("lagrange_fixed", num_envs, seed=seed, cal_budgets=cal_budgets)
    if mode == "lagrange_fused_autocal":
        return build_franka_4topo_system("lagrange_autocal", num_envs, seed=seed, cal_budgets=cal_budgets)

    # 4-way uncoalesced topology split: 50% 1-Cube / 25% Drawer+1Cube / 15% 6-Cube / 10% 16-Cube
    n_1 = int(round(num_envs * 0.50))
    n_d = int(round(num_envs * 0.25))
    n_6 = int(round(num_envs * 0.15))
    n_16 = num_envs - n_1 - n_d - n_6

    if mode == "indep4_serial_oracle":
        # 4 independent MJWarp 4.1.0 instances, serial shared stream, default worst-case oracle pool (160/w, nj=512)
        s_shared = torch.cuda.Stream(device="cuda:0")
        specs = [
            ("inst0_1cube", n_1, 1, False, [1] * n_1, None, 160, 512),
            ("inst1_drawer", n_d, 1, True, [1] * n_d, [True] * n_d, 160, 512),
            ("inst2_clutter6", n_6, 6, False, [6] * n_6, None, 160, 512),
            ("inst3_pile16", n_16, 16, False, [16] * n_16, None, 160, 512),
        ]
        envs = [
            make_franka_bucket_env(
                num_envs=n, num_cubes=nc, with_drawer=wd,
                cube_active_slots_per_env=slots, drawer_active_mask=dmask,
                nacon_per_world=pw, njmax_per_world=nj, naconmax_override=aligned64(n * pw),
                torch_stream=s_shared, seed=seed + idx,
            )
            for idx, (_, n, nc, wd, slots, dmask, pw, nj) in enumerate(specs)
        ]
        return NaiveSerialMultiEnv(envs, [sp[0] for sp in specs])

    if mode == "indep4_serial_fixed":
        # 4 independent MJWarp 4.1.0 instances, serial shared stream, expert hand-tuned per-instance budgets
        s_shared = torch.cuda.Stream(device="cuda:0")
        specs = [
            ("inst0_1cube", n_1, 1, False, [1] * n_1, None, 32, 256),
            ("inst1_drawer", n_d, 1, True, [1] * n_d, [True] * n_d, 32, 256),
            ("inst2_clutter6", n_6, 6, False, [6] * n_6, None, 96, 384),
            ("inst3_pile16", n_16, 16, False, [16] * n_16, None, 160, 512),
        ]
        envs = [
            make_franka_bucket_env(
                num_envs=n, num_cubes=nc, with_drawer=wd,
                cube_active_slots_per_env=slots, drawer_active_mask=dmask,
                nacon_per_world=pw, njmax_per_world=nj, naconmax_override=aligned64(n * pw),
                torch_stream=s_shared, seed=seed + idx,
            )
            for idx, (_, n, nc, wd, slots, dmask, pw, nj) in enumerate(specs)
        ]
        return NaiveSerialMultiEnv(envs, [sp[0] for sp in specs])

    if mode == "indep4_multistream_fixed":
        # 4 independent MJWarp 4.1.0 instances, dedicated CUDA streams + 2-phase async + batched sync, hand-tuned budgets
        specs = [
            ("inst0_1cube", n_1, 1, False, [1] * n_1, None, 32, 256),
            ("inst1_drawer", n_d, 1, True, [1] * n_d, [True] * n_d, 32, 256),
            ("inst2_clutter6", n_6, 6, False, [6] * n_6, None, 96, 384),
            ("inst3_pile16", n_16, 16, False, [16] * n_16, None, 160, 512),
        ]
        envs = [
            make_franka_bucket_env(
                num_envs=n, num_cubes=nc, with_drawer=wd,
                cube_active_slots_per_env=slots, drawer_active_mask=dmask,
                nacon_per_world=pw, njmax_per_world=nj, naconmax_override=aligned64(n * pw),
                torch_stream=torch.cuda.Stream(device="cuda:0"), seed=seed + idx,
            )
            for idx, (_, n, nc, wd, slots, dmask, pw, nj) in enumerate(specs)
        ]
        return MultiEmbodimentBucketedEnv(envs, bucket_names=[sp[0] for sp in specs], append_bucket_onehot=False)

    raise ValueError(f"Unknown E1 mode: {mode!r}")


def worker_scale(cfg: Dict[str, Any], out_path: str) -> None:
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    cal_budgets = cfg.get("cal_budgets")
    mon = ProcessVRAMMonitor()
    mon.start()
    t0_build = time.perf_counter()
    env = None
    try:
        env = build_e1_franka_system(mode, num_envs, seed=42, cal_budgets=cal_budgets)
        guard = MonotonicHighWaterGuard(env, fill_threshold=0.90) if mode == "lagrange_fused_autocal" else None
        env.reset(seed=42)
        # Identical deterministic dynamic sinusoidal actions (NEVER zero actions!)
        g = torch.Generator(device="cuda:0")
        g.manual_seed(2027)
        phase = torch.rand((num_envs, env.num_actions), device="cuda:0", generator=g) * (2.0 * math.pi)
        for t in range(15):
            act = 0.55 * torch.sin(0.25 * float(t) + phase)
            env.step(act)
        if guard is not None:
            guard.check_and_grow_at_rollout_boundary(iteration=0)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0_build

        fps_runs = []
        ms_runs = []
        for r_i in range(3):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for t in range(40):
                act = 0.55 * torch.sin(0.25 * float(15 + r_i * 40 + t) + phase)
                env.step(act)
            torch.cuda.synchronize()
            dt = max(1e-9, time.perf_counter() - ts)
            fps_runs.append((num_envs * 40) / dt)
            ms_runs.append(1000.0 * dt / 40.0)
            if guard is not None:
                guard.check_and_grow_at_rollout_boundary(iteration=r_i + 1)
        vram = mon.stop()
        total_naconmax = sum(int(e.naconmax) for e in env.envs)
        write_result(out_path, {
            "ok": True,
            "kind": "scale",
            "mode": mode,
            "num_envs": num_envs,
            "num_buckets": len(env.envs),
            "total_naconmax": total_naconmax,
            "build_s": round(build_s, 2),
            "dynamic_median_fps": round(statistics.median(fps_runs), 1),
            "dynamic_min_fps": round(min(fps_runs), 1),
            "dynamic_max_fps": round(max(fps_runs), 1),
            "step_ms_median": round(statistics.median(ms_runs), 3),
            "drop_rate": round(env.drop_rate(), 6),
            "guard_audit": guard.audit_summary() if guard is not None else None,
            "summary": env.compile_summary(),
            **vram,
        })
    except Exception as exc:
        vram = mon.stop()
        msg = f"{type(exc).__name__}: {exc}"
        is_oom = any(k in msg.lower() for k in ("out of memory", "oom", "memory allocation", "cuda error 2"))
        write_result(out_path, {"ok": False, "oom": is_oom, "mode": mode, "num_envs": num_envs, "error": msg[:400], **vram})
    finally:
        del env
        gc.collect()
        torch.cuda.empty_cache()


def worker_train(cfg: Dict[str, Any], out_path: str) -> None:
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from rsl_rl.runners import OnPolicyRunner
    from run_a1_franka_credible import eval_franka_cpu_referee
    from tensordict import TensorDict

    mode = str(cfg["mode"])
    num_envs = int(cfg["num_envs"])
    max_iters = int(cfg["max_iters"])
    seed = int(cfg["seed"])
    cal_budgets = cfg.get("cal_budgets")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mon = ProcessVRAMMonitor()
    mon.start()
    try:
        env = build_e1_franka_system(mode, num_envs, seed=seed, cal_budgets=cal_budgets)
        guard = MonotonicHighWaterGuard(env, fill_threshold=0.90) if mode == "lagrange_fused_autocal" else None
        vec = HumaLabRslRlVecEnv(env, fault_mode="compat_timeout", max_fault_rate=0.25, max_consecutive_fault_steps=50)
        train_cfg = {
            "seed": seed,
            "num_steps_per_env": 24,
            "max_iterations": max_iters,
            "save_interval": max_iters + 100,
            "experiment_name": f"e1_franka_{mode}_s{seed}",
            "run_name": "",
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": [256, 128, 64],
                "activation": "elu",
                "obs_normalization": True,
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
            },
            "critic": {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True},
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
        runner = OnPolicyRunner(vec, train_cfg, log_dir=None, device="cuda:0")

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
        drop_rate = round(env.drop_rate(), 6)
        guard_audit = guard.audit_summary() if guard is not None else None
        total_naconmax = sum(int(e.naconmax) for e in env.envs)

        # GPU batched eval (150 steps = 3.0s)
        policy = runner.get_inference_policy(device="cuda:0")
        obs, _ = env.reset(seed=999)
        tot_rew = torch.zeros(num_envs, device="cuda:0")
        with torch.no_grad():
            for _ in range(150):
                td = TensorDict({"policy": obs}, batch_size=[num_envs], device="cuda:0")
                act = policy(td)
                obs, rew, _, _, _ = env.step(act)
                tot_rew += rew
        mean_ret = float(tot_rew.mean().item())
        per_b = {}
        for name, gids in zip(env.bucket_names, env._bucket_gids_t):
            per_b[name] = round(float(tot_rew[gids].mean().item()), 3)

        del vec, env
        gc.collect()
        torch.cuda.empty_cache()

        cpu_ref = eval_franka_cpu_referee(policy, steps=150)

        total_steps = num_envs * 24 * max_iters
        write_result(out_path, {
            "ok": True,
            "kind": "train",
            "mode": mode,
            "num_envs": num_envs,
            "max_iters": max_iters,
            "seed": seed,
            "total_naconmax": total_naconmax,
            "wall_s": round(wall_s, 2),
            "e2e_fps": round(total_steps / max(1e-6, wall_s), 1),
            "gpu_eval_mean_return": round(mean_ret, 3),
            "gpu_eval_per_bucket": per_b,
            "cpu_mujoco_referee": cpu_ref,
            "drop_rate": drop_rate,
            "guard_audit": guard_audit,
            **vram,
        })
    except Exception as exc:
        import traceback

        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "kind": "train", "mode": mode, "seed": seed, "error": f"{type(exc).__name__}: {exc}", **vram})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--result-json", type=str, default="./outputs/runs/e1_mjwarp_strong_baseline_rtx5880.json")
    ap.add_argument("--scale-ns", type=str, default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--ppo-seeds", type=str, default="42,43,44")
    ap.add_argument("--ppo-num-envs", type=int, default=4096)
    ap.add_argument("--ppo-iters", type=int, default=200)
    ap.add_argument("--skip-ppo", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.worker:
        cfg = json.loads(args.worker)
        if cfg["kind"] == "scale":
            worker_scale(cfg, args.out)
        elif cfg["kind"] == "calibrate":
            from bench_common import write_result
            from run_a1_franka_credible import run_stage1_calibration

            write_result(args.out, run_stage1_calibration(seed=42, probe_n=256))
        else:
            worker_train(cfg, args.out)
        return

    from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci

    out_json = Path(args.result_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.parent / "_tmp_e1_worker.json"

    scale_ns = [int(x) for x in args.scale_ns.split(",") if x.strip()]
    ppo_seeds = [int(x) for x in args.ppo_seeds.split(",") if x.strip()]
    scale_modes = [
        "unified_oracle",
        "indep4_serial_oracle",
        "indep4_serial_fixed",
        "indep4_multistream_fixed",
        "lagrange_fused_fixed",
        "lagrange_fused_autocal",
    ]
    ppo_modes = [
        "indep4_serial_fixed",
        "indep4_multistream_fixed",
        "lagrange_fused_fixed",
        "lagrange_fused_autocal",
    ]

    prov = collect_provenance(
        repo_root=str(REPO_ROOT),
        config={
            "benchmark": "e1_mjwarp_strong_baseline",
            "scale_ns": scale_ns,
            "scale_modes": scale_modes,
            "ppo_modes": ppo_modes,
            "ppo_seeds": ppo_seeds,
            "ppo_num_envs": args.ppo_num_envs,
            "ppo_iters": args.ppo_iters,
        },
        require_clean_git=(not args.allow_dirty),
    )
    print(f"[PROVENANCE] sha={prov['git_sha']} dirty={prov['git_dirty']} humalab={prov['humalab_file']}", flush=True)

    db: Dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {"scale": {}, "ppo": {}}
    db["provenance"] = prov

    # Stage 1 Auto-Calibration (reused across all lagrange_fused_autocal runs)
    if "stage1_calibration" not in db:
        if tmp_json.exists():
            tmp_json.unlink()
        subprocess.run([sys.executable, __file__, "--worker", json.dumps({"kind": "calibrate"}), "--out", str(tmp_json)], check=True)
        db["stage1_calibration"] = json.loads(tmp_json.read_text())
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"[STAGE 1 CAL] wall={db['stage1_calibration']['calibration_wall_s']}s", flush=True)
    cal_budgets = db["stage1_calibration"]["buckets"]

    # Part A: Dynamic-Action Scaling Sweep across all 6 factorial arms
    scale_db = db.setdefault("scale", {})
    for N in scale_ns:
        for mode in scale_modes:
            key = f"{mode}_N{N}"
            if key in scale_db and (scale_db[key].get("ok") or scale_db[key].get("oom")):
                r = scale_db[key]
                print(
                    f"[SKIP SCALE] {key:32s} ok={r.get('ok')} fps={r.get('dynamic_median_fps')} "
                    f"vram={r.get('effective_peak_mb', 0)/1024:.2f}G drop={r.get('drop_rate')}",
                    flush=True,
                )
                continue
            if tmp_json.exists():
                tmp_json.unlink()
            print(f">>> E1 SCALE [{key}] ...", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    json.dumps({"kind": "scale", "mode": mode, "num_envs": N, "cal_budgets": cal_budgets}),
                    "--out",
                    str(tmp_json),
                ],
                text=True,
                timeout=900,
            )
            r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
            scale_db[key] = r
            out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
            print(
                f"<<< DONE SCALE [{key:32s}] ok={r.get('ok')} fps={r.get('dynamic_median_fps')} "
                f"step_ms={r.get('step_ms_median')} vram={r.get('effective_peak_mb', 0)/1024:.2f}G drop={r.get('drop_rate')}",
                flush=True,
            )

    # Summarize scaling decomposition per N
    scale_decomp: Dict[str, Any] = {}
    for N in scale_ns:
        row: Dict[str, Any] = {}
        for m in scale_modes:
            r = scale_db.get(f"{m}_N{N}", {})
            if r.get("ok"):
                row[m] = {
                    "fps": r["dynamic_median_fps"],
                    "step_ms": r["step_ms_median"],
                    "vram_gb": round(r["effective_peak_mb"] / 1024.0, 2),
                    "drop_rate": r["drop_rate"],
                    "total_naconmax": r.get("total_naconmax"),
                }
        # Compute step-by-step factorial ratios
        ratios: Dict[str, Any] = {}
        pairs = [
            ("remove_midair_padding", "unified_oracle", "indep4_serial_oracle"),
            ("manual_budget_tuning", "indep4_serial_oracle", "indep4_serial_fixed"),
            ("multistream_async", "indep4_serial_fixed", "indep4_multistream_fixed"),
            ("coalescing_k4_to_k3", "indep4_multistream_fixed", "lagrange_fused_fixed"),
            ("autocal_guard", "lagrange_fused_fixed", "lagrange_fused_autocal"),
            ("lagrange_vs_indep4_serial_fixed", "indep4_serial_fixed", "lagrange_fused_autocal"),
            ("lagrange_vs_indep4_multistream_fixed", "indep4_multistream_fixed", "lagrange_fused_autocal"),
            ("lagrange_vs_unified_oracle", "unified_oracle", "lagrange_fused_autocal"),
        ]
        for label, base_m, tgt_m in pairs:
            if base_m in row and tgt_m in row:
                ratios[label] = {
                    "fps_ratio": round(row[tgt_m]["fps"] / max(1e-6, row[base_m]["fps"]), 3),
                    "vram_delta_pct": round(100.0 * (row[tgt_m]["vram_gb"] / max(1e-6, row[base_m]["vram_gb"]) - 1.0), 2),
                }
        scale_decomp[f"N{N}"] = {"arms": row, "factorial_ratios": ratios}
    db["scale_decomposition"] = scale_decomp
    out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")

    # Part B: Paired E2E PPO Strong Baseline Comparison
    if not args.skip_ppo:
        ppo_db = db.setdefault("ppo", {})
        for s in ppo_seeds:
            for mode in ppo_modes:
                key = f"{mode}_N{args.ppo_num_envs}_it{args.ppo_iters}_s{s}"
                if key in ppo_db and ppo_db[key].get("ok"):
                    r = ppo_db[key]
                    print(
                        f"[SKIP PPO] {key:42s} fps={r['e2e_fps']:.0f} vram={r['effective_peak_mb']/1024:.2f}G "
                        f"cpu_ret={r['cpu_mujoco_referee']['weighted_return']} drop={r['drop_rate']}",
                        flush=True,
                    )
                    continue
                if tmp_json.exists():
                    tmp_json.unlink()
                print(f"\n>>> E1 PPO [{key}] ...", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--worker",
                        json.dumps({
                            "kind": "train",
                            "mode": mode,
                            "num_envs": args.ppo_num_envs,
                            "max_iters": args.ppo_iters,
                            "seed": s,
                            "cal_budgets": cal_budgets,
                        }),
                        "--out",
                        str(tmp_json),
                    ],
                    text=True,
                    timeout=1800,
                )
                r = json.loads(tmp_json.read_text()) if tmp_json.exists() else {"ok": False, "error": "crash"}
                ppo_db[key] = r
                out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
                if r.get("ok"):
                    print(
                        f"<<< DONE PPO [{key:42s}] fps={r['e2e_fps']:.0f} ({r['wall_s']}s) "
                        f"vram={r['effective_peak_mb']/1024:.2f}G gpu_ret={r['gpu_eval_mean_return']} "
                        f"cpu_ret={r['cpu_mujoco_referee']['weighted_return']} drop={r['drop_rate']}",
                        flush=True,
                    )
                else:
                    print(f"<<< FAIL PPO [{key:42s}]: {r.get('error')}", flush=True)

        ppo_summary: Dict[str, Any] = {}
        for mode in ppo_modes:
            recs = [
                ppo_db[f"{mode}_N{args.ppo_num_envs}_it{args.ppo_iters}_s{s}"]
                for s in ppo_seeds
                if f"{mode}_N{args.ppo_num_envs}_it{args.ppo_iters}_s{s}" in ppo_db
                and ppo_db[f"{mode}_N{args.ppo_num_envs}_it{args.ppo_iters}_s{s}"].get("ok")
            ]
            if recs:
                ppo_summary[mode] = {
                    "n_seeds": len(recs),
                    "e2e_fps": iqm_bootstrap_ci([r["e2e_fps"] for r in recs]),
                    "wall_s": iqm_bootstrap_ci([r["wall_s"] for r in recs]),
                    "vram_gb": iqm_bootstrap_ci([r["effective_peak_mb"] / 1024.0 for r in recs]),
                    "drop_rate_pct": iqm_bootstrap_ci([r["drop_rate"] * 100.0 for r in recs]),
                    "gpu_eval_mean_return": iqm_bootstrap_ci([r["gpu_eval_mean_return"] for r in recs]),
                    "cpu_weighted_return": iqm_bootstrap_ci([r["cpu_mujoco_referee"]["weighted_return"] for r in recs]),
                }
        if "lagrange_fused_autocal" in ppo_summary and "indep4_serial_fixed" in ppo_summary:
            ppo_summary["comparisons"] = {
                "autocal_vs_indep4_serial_fixed_fps": round(
                    ppo_summary["lagrange_fused_autocal"]["e2e_fps"]["iqm"]
                    / max(1e-6, ppo_summary["indep4_serial_fixed"]["e2e_fps"]["iqm"]),
                    3,
                ),
                "autocal_vs_indep4_serial_fixed_vram_pct": round(
                    100.0
                    * (
                        ppo_summary["lagrange_fused_autocal"]["vram_gb"]["iqm"]
                        / max(1e-6, ppo_summary["indep4_serial_fixed"]["vram_gb"]["iqm"])
                        - 1.0
                    ),
                    2,
                ),
            }
            if "indep4_multistream_fixed" in ppo_summary:
                ppo_summary["comparisons"]["autocal_vs_indep4_multistream_fixed_fps"] = round(
                    ppo_summary["lagrange_fused_autocal"]["e2e_fps"]["iqm"]
                    / max(1e-6, ppo_summary["indep4_multistream_fixed"]["e2e_fps"]["iqm"]),
                    3,
                )
                ppo_summary["comparisons"]["autocal_vs_indep4_multistream_fixed_vram_pct"] = round(
                    100.0
                    * (
                        ppo_summary["lagrange_fused_autocal"]["vram_gb"]["iqm"]
                        / max(1e-6, ppo_summary["indep4_multistream_fixed"]["vram_gb"]["iqm"])
                        - 1.0
                    ),
                    2,
                )
        db["ppo_summary"] = ppo_summary
        out_json.write_text(json.dumps(db, indent=2), encoding="utf-8")

    print("\n=== E1 SCALE DECOMPOSITION (N=32768) ===", flush=True)
    if "N32768" in db.get("scale_decomposition", {}):
        print(json.dumps(db["scale_decomposition"]["N32768"], indent=2), flush=True)
    if "ppo_summary" in db:
        print("\n=== E1 PPO SUMMARY ===", flush=True)
        print(json.dumps(db["ppo_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
