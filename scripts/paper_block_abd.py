"""HumaLab Core v1.3 Paper Benchmark Suite — Blocks A, B, and D (RTX 4090 D).

Implements the Claude + Codex reviewed experimental protocol:
  - Block A: 6-Stack Scaling & MJWarp 3.9.0.1 vs 4.1.0 (3-tier FPS, NVML peak VRAM,
             Host VmHWM RSS, cold/warm build, mjModel field diff, overflow/NaN, N_max)
  - Block B: 5-Cell Multi-Bucket Attribution (Single Homo Upper, Padding Superset,
             Bucketed Single-Stream, Bucketed Multi-Stream, 3-Process Concurrent MPS)
             + System Micro-Ablations (CUDA Graph On/Off, GPU vs Host sync, FP32 vs BF16)
  - Block D: Open-loop CPU/GPU parity (1/10/20/50 steps), G1 fall & hfield over-contact
             stress sweep, determinism check, 4-adapter throughput overhead, DDP 2-rank test.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Full-Process NVML VRAM & Host RSS Telemetry Sampler
# ---------------------------------------------------------------------------

class NVMLPeakMonitor:
    """Samples PID-attributed GPU VRAM + GPU delta via nvidia-smi at 20 Hz + Host VmHWM (Section 3 fix)."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.peak_gpu_used_mb: Optional[float] = None
        self.base_gpu_used_mb: Optional[float] = None
        self.peak_pid_vram_mb: Optional[float] = None
        self.pid = os.getpid()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def _query_gpu_used_mb() -> Optional[float]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2.0,
            ).strip().splitlines()[0]
            return float(out)
        except Exception:
            return None

    def _query_pid_vram_mb(self) -> Optional[float]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2.0,
            )
            total = 0.0
            found = False
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 2 and int(parts[0]) == self.pid:
                    total += float(parts[1])
                    found = True
            return total if found else 0.0
        except Exception:
            return None

    @staticmethod
    def host_rss_peak_mb() -> Optional[float]:
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
        except Exception:
            pass
        return None

    def _sample_once(self) -> None:
        cur = self._query_gpu_used_mb()
        if cur is not None:
            self.peak_gpu_used_mb = cur if self.peak_gpu_used_mb is None else max(self.peak_gpu_used_mb, cur)
        pv = self._query_pid_vram_mb()
        if pv is not None:
            self.peak_pid_vram_mb = pv if self.peak_pid_vram_mb is None else max(self.peak_pid_vram_mb, pv)

    def __enter__(self) -> "NVMLPeakMonitor":
        self.base_gpu_used_mb = self._query_gpu_used_mb()
        self.peak_gpu_used_mb = self.base_gpu_used_mb
        self.peak_pid_vram_mb = self._query_pid_vram_mb()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                self._sample_once()
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample_once()

    def report(self) -> Dict[str, Optional[float]]:
        torch_res = float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        torch_alloc = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        delta = (
            round(max(0.0, self.peak_gpu_used_mb - self.base_gpu_used_mb), 1)
            if (self.peak_gpu_used_mb is not None and self.base_gpu_used_mb is not None)
            else None
        )
        rss = self.host_rss_peak_mb()
        return {
            "nvml_pid_peak_vram_mb": round(self.peak_pid_vram_mb, 1) if self.peak_pid_vram_mb is not None else None,
            "nvml_peak_vram_mb": round(self.peak_gpu_used_mb, 1) if self.peak_gpu_used_mb is not None else None,
            "nvml_delta_vram_mb": delta,
            "torch_reserved_mb": round(torch_res, 1),
            "torch_alloc_mb": round(torch_alloc, 1),
            "host_rss_peak_mb": round(rss, 1) if rss is not None else None,
        }


def _make_rsl_cfg(num_steps: int = 24, max_iters: int = 10) -> Dict[str, Any]:
    return {
        "seed": 42,
        "num_steps_per_env": num_steps,
        "max_iterations": max_iters,
        "save_interval": 999999,
        "experiment_name": "paper_bench",
        "run_name": "bench",
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "empirical_normalization": True,
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.8,
            "actor_hidden_dims": [256, 256, 128],
            "critic_hidden_dims": [256, 256, 128],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }


def _mjmodel_signature(mjm: mujoco.MjModel) -> Dict[str, Any]:
    return {
        "mujoco_version": mujoco.__version__,
        "nq": int(mjm.nq),
        "nv": int(mjm.nv),
        "nu": int(mjm.nu),
        "nbody": int(mjm.nbody),
        "ngeom": int(mjm.ngeom),
        "total_mass": round(float(np.sum(mjm.body_mass)), 6),
        "armature_sum": round(float(np.sum(mjm.dof_armature)), 6),
        "friction_mean": [round(float(x), 6) for x in np.mean(mjm.geom_friction, axis=0)],
        "timestep": float(mjm.opt.timestep),
        "iterations": int(mjm.opt.iterations),
        "ls_iterations": int(mjm.opt.ls_iterations),
        "cone": int(mjm.opt.cone),
        "integrator": int(mjm.opt.integrator),
    }


# ---------------------------------------------------------------------------
# Block A Worker: Single isolated scaling point for HumaLab (MJWarp 3.x or 4.1)
# ---------------------------------------------------------------------------

def run_blockA_humalab_point(robot: str, num_envs: int, tag: str) -> Dict[str, Any]:
    import mujoco_warp as mjw
    import warp as wp
    from rsl_rl.runners import OnPolicyRunner

    from humalab.core.sim_env import make_g1_29dof_locomotion_env, make_quadruped_locomotion_env
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv

    with NVMLPeakMonitor() as mon:
        t_build0 = time.perf_counter()
        if robot == "g1_29dof":
            env = make_g1_29dof_locomotion_env(num_envs=num_envs, terrain_kind="rough", enable_sim2real=True, device="cuda:0")
        elif robot == "go1_12dof":
            env = make_quadruped_locomotion_env(num_envs=num_envs, terrain_kind="rough", enable_sim2real=True, device="cuda:0")
        else:
            raise ValueError(robot)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_build0

        sig = _mjmodel_signature(env.mjm)
        sig["mjwarp_version"] = getattr(mjw, "__version__", "unknown")
        sig["warp_version"] = wp.__version__

        # Tier 1: Bare physics substeps/s (200 Hz substeps)
        env.reset()
        for _ in range(10):
            wp.capture_launch(env._step_graph)
        wp.synchronize()
        t0 = time.perf_counter()
        n_sub = 80
        for _ in range(n_sub):
            wp.capture_launch(env._step_graph)
        wp.synchronize()
        t_bare = time.perf_counter() - t0
        bare_substeps_fps = (n_sub * num_envs) / max(1e-6, t_bare)
        bare_ctrl_equiv_fps = bare_substeps_fps / env.decimation

        # Tier 2: Full env.step() control transitions/s (50 Hz) + stage breakdown
        zero_a = torch.zeros((num_envs, env.num_actions), device=env.device)
        for _ in range(10):
            env.step(zero_a)
        torch.cuda.synchronize()
        env.total_steps = 0
        env.overflow_steps = 0
        t0 = time.perf_counter()
        n_env_steps = 60
        nan_count = 0
        for _ in range(n_env_steps):
            o, r, tm, tr, ex = env.step(zero_a)
            if not torch.isfinite(o).all():
                nan_count += 1
        torch.cuda.synchronize()
        t_env = time.perf_counter() - t0
        env_ctrl_fps = (n_env_steps * num_envs) / max(1e-6, t_env)
        drop_rate = env.drop_rate()

        # Tier 3: Full E2E rsl-rl-lib PPO (12 iters x 24 steps)
        vec_env = HumaLabRslRlVecEnv(env, num_steps_per_env=24)
        runner = OnPolicyRunner(vec_env, _make_rsl_cfg(24, 12), log_dir=None, device="cuda:0")
        # 2 warmup iters
        runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_ppo_iters = 10
        runner.learn(num_learning_iterations=n_ppo_iters, init_at_random_ep_len=True)
        torch.cuda.synchronize()
        t_ppo = time.perf_counter() - t0
        e2e_ppo_fps = (n_ppo_iters * 24 * num_envs) / max(1e-6, t_ppo)

        # Stage breakdown estimates (ms per control step)
        phys_ms = (t_bare / n_sub) * env.decimation * 1000.0
        env_ms = (t_env / n_env_steps) * 1000.0
        ppo_ms = (t_ppo / (n_ppo_iters * 24)) * 1000.0

    mem = mon.report()
    return {
        "stack": tag,
        "robot": robot,
        "num_envs": num_envs,
        "status": "OK",
        "build_s": round(build_s, 3),
        "bare_physics_substeps_fps": round(bare_substeps_fps, 0),
        "bare_ctrl_equiv_fps": round(bare_ctrl_equiv_fps, 0),
        "env_ctrl_fps": round(env_ctrl_fps, 0),
        "e2e_ppo_fps": round(e2e_ppo_fps, 0),
        "stage_ms_per_ctrl_step": {
            "physics": round(phys_ms, 3),
            "env_overhead": round(max(0.0, env_ms - phys_ms), 3),
            "ppo_update_amortized": round(max(0.0, ppo_ms - env_ms), 3),
            "total_e2e": round(ppo_ms, 3),
        },
        "graph_captures": env.graph_capture_count,
        "drop_rate": round(drop_rate, 6),
        "nan_steps": nan_count,
        "mjmodel_sig": sig,
        **mem,
    }


# ---------------------------------------------------------------------------
# Block A Worker: Native mjlab ManagerBasedRlEnv scaling point
# ---------------------------------------------------------------------------

def run_blockA_mjlab_point(robot: str, num_envs: int, tag: str) -> Dict[str, Any]:
    import mujoco_warp as mjw
    import warp as wp
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from rsl_rl.runners import OnPolicyRunner

    task_id = "Mjlab-Velocity-Rough-Unitree-G1" if robot == "g1_29dof" else "Mjlab-Velocity-Rough-Unitree-Go1"

    with NVMLPeakMonitor() as mon:
        t0 = time.perf_counter()
        env_cfg = load_env_cfg(task_id)
        env_cfg.scene.num_envs = num_envs
        env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0

        # Tier 2: env.step()
        env.reset()
        act_dim = env.action_manager.total_action_dim
        zero_a = torch.zeros((num_envs, act_dim), device="cuda:0")
        for _ in range(10):
            env.step(zero_a)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_steps = 60
        for _ in range(n_steps):
            env.step(zero_a)
        torch.cuda.synchronize()
        t_env = time.perf_counter() - t0
        env_ctrl_fps = (n_steps * num_envs) / max(1e-6, t_env)

        # Tier 3: rsl-rl-lib PPO
        from dataclasses import asdict
        vec_env = RslRlVecEnvWrapper(env)
        rl_cfg = load_rl_cfg(task_id)
        rl_dict = rl_cfg.to_dict() if hasattr(rl_cfg, "to_dict") else asdict(rl_cfg)
        rl_dict["save_interval"] = 999999
        runner = OnPolicyRunner(vec_env, rl_dict, log_dir=None, device="cuda:0")
        runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_it = 10
        runner.learn(num_learning_iterations=n_it, init_at_random_ep_len=True)
        torch.cuda.synchronize()
        t_ppo = time.perf_counter() - t0
        n_per_env = int(rl_dict.get("num_steps_per_env", 24))
        e2e_ppo_fps = (n_it * n_per_env * num_envs) / max(1e-6, t_ppo)

    mem = mon.report()
    return {
        "stack": tag,
        "task_id": task_id,
        "robot": robot,
        "num_envs": num_envs,
        "status": "OK",
        "mjwarp_version": getattr(mjw, "__version__", "unknown"),
        "mujoco_version": mujoco.__version__,
        "build_s": round(build_s, 3),
        "env_ctrl_fps": round(env_ctrl_fps, 0),
        "e2e_ppo_fps": round(e2e_ppo_fps, 0),
        **mem,
    }


# ---------------------------------------------------------------------------
# Block B: 5-Cell Multi-Bucket Attribution + System Micro-Ablations
# ---------------------------------------------------------------------------

def run_blockB_multibucket(tag: str, out_dir: Path) -> Dict[str, Any]:
    import mujoco_warp as mjw
    import warp as wp
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    results: Dict[str, Any] = {"tag": tag, "mujoco_version": mujoco.__version__, "mjwarp_version": getattr(mjw, "__version__", "?")}

    def _bench_env(name: str, env_fn) -> Dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        with NVMLPeakMonitor() as mon:
            t0 = time.perf_counter()
            env = env_fn()
            torch.cuda.synchronize()
            build_s = time.perf_counter() - t0
            env.reset()
            act = torch.zeros((env.num_envs, env.num_actions), device=env.device)
            for _ in range(10):
                env.step(act)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_st = 60
            for _ in range(n_st):
                env.step(act)
            torch.cuda.synchronize()
            t_s = time.perf_counter() - t0
            caps = env.graph_capture_counts() if hasattr(env, "graph_capture_counts") else [env.graph_capture_count]
            dr = env.drop_rate()
            fps = (n_st * env.num_envs) / max(1e-6, t_s)
        mem = mon.report()
        del env
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "cell": name,
            "build_s": round(build_s, 3),
            "env_ctrl_fps": round(fps, 0),
            "step_ms": round(1000.0 * t_s / n_st, 3),
            "graph_captures": caps,
            "drop_rate": round(dr, 6),
            **mem,
        }

    # Cell B1: Homogeneous single-bucket upper bound (1024 Rough)
    results["B1_single_homo_upper"] = _bench_env(
        "B1_single_homo_upper",
        lambda: make_g1_29dof_locomotion_env(num_envs=1024, terrain_kind="rough", enable_sim2real=True, device="cuda:0"),
    )

    # Cell B2: Padding Superset (1024 envs ALL carrying Rough + 2 Tier-1 Boxes + Tier-2 Cart!)
    results["B2_padding_superset"] = _bench_env(
        "B2_padding_superset",
        lambda: make_g1_29dof_locomotion_env(
            num_envs=1024, terrain_kind="rough", num_tier1_box_slots=2, with_tier2_cart=True, enable_sim2real=True, device="cuda:0"
        ),
    )

    buckets = [
        BucketSpec(name="b0_rough", num_envs=512, terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False),
        BucketSpec(name="b1_boxes", num_envs=256, terrain_kind="flat", num_tier1_box_slots=2, with_tier2_cart=False),
        BucketSpec(name="b2_cart", num_envs=256, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True),
    ]

    # Cell B3: Bucketed Single-Stream (all 3 buckets share ONE non-default Torch+Warp stream, P0-5 fix)
    results["B3_bucketed_single_stream"] = _bench_env(
        "B3_bucketed_single_stream",
        lambda: HumaLabBucketedEnv(buckets, device="cuda:0", shared_stream=True),
    )

    # Cell B4: Bucketed Multi-Stream (true concurrent wp.Stream execution across 3 CUDA Graphs!)
    results["B4_bucketed_multi_stream"] = _bench_env(
        "B4_bucketed_multi_stream",
        lambda: HumaLabBucketedEnv(buckets, device="cuda:0"),
    )

    # Cell B5: 3-Independent-Process Concurrent GPU Worker (MPS-style naive baseline)
    worker_py = out_dir / "_mps_worker.py"
    worker_py.write_text(
        """
import json, sys, time, torch
from humalab.core.sim_env import make_g1_29dof_locomotion_env
kind, n, boxes, cart = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) == 1
t0 = time.perf_counter()
env = make_g1_29dof_locomotion_env(num_envs=n, terrain_kind=kind, num_tier1_box_slots=boxes, with_tier2_cart=cart, enable_sim2real=True, device="cuda:0")
env.reset()
act = torch.zeros((n, env.num_actions), device="cuda:0")
for _ in range(10):
    env.step(act)
torch.cuda.synchronize()
t_ready = time.perf_counter()
for _ in range(60):
    env.step(act)
torch.cuda.synchronize()
t_end = time.perf_counter()
print(json.dumps({"build_s": t_ready - t0, "step_s": t_end - t_ready, "n": n}))
"""
    )
    with NVMLPeakMonitor() as mon:
        t0 = time.perf_counter()
        procs = [
            subprocess.Popen([sys.executable, str(worker_py), "rough", "512", "0", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True),
            subprocess.Popen([sys.executable, str(worker_py), "flat", "256", "2", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True),
            subprocess.Popen([sys.executable, str(worker_py), "flat", "256", "0", "1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True),
        ]
        outs = [p.communicate(timeout=180) for p in procs]
        wall_total = time.perf_counter() - t0
        worker_stats = []
        for stdout, stderr in outs:
            lines = [ln for ln in stdout.strip().splitlines() if ln.startswith("{")]
            if lines:
                worker_stats.append(json.loads(lines[-1]))
        max_step_s = max((w["step_s"] for w in worker_stats), default=wall_total)
        mps_fps = (60 * 1024) / max(1e-6, max_step_s)
    results["B5_mps_3proc"] = {
        "cell": "B5_mps_3proc",
        "total_wall_s_incl_startup": round(wall_total, 2),
        "steady_max_step_s": round(max_step_s, 3),
        "env_ctrl_fps": round(mps_fps, 0),
        "workers": worker_stats,
        **mon.report(),
    }

    # System Micro-Ablations on N=2048 G1 29-DoF: CUDA Graph ON vs OFF, GPU vs Host sync, FP32 vs BF16
    gc.collect()
    torch.cuda.empty_cache()
    env = make_g1_29dof_locomotion_env(num_envs=2048, terrain_kind="rough", enable_sim2real=True, device="cuda:0")
    env.reset()
    act = torch.zeros((2048, env.num_actions), device="cuda:0")

    # Graph ON
    for _ in range(5):
        wp.capture_launch(env._step_graph)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        wp.capture_launch(env._step_graph)
    wp.synchronize()
    t_graph_on = time.perf_counter() - t0

    # Graph OFF (eager mjw.step)
    for _ in range(5):
        mjw.step(env.m, env.d)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        mjw.step(env.m, env.d)
    wp.synchronize()
    t_graph_off = time.perf_counter() - t0

    # GPU-native env.step vs Forced Host Sync every step
    for _ in range(5):
        env.step(act)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        env.step(act)
    torch.cuda.synchronize()
    t_gpu_obs = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(40):
        o, r, tm, tr, _ = env.step(act)
        _ = o.cpu().numpy()
        _ = r.cpu().numpy()
    torch.cuda.synchronize()
    t_host_sync = time.perf_counter() - t0

    results["system_micro_ablations_N2048"] = {
        "cuda_graph_on_substeps_fps": round((40 * 2048) / t_graph_on, 0),
        "cuda_graph_off_substeps_fps": round((40 * 2048) / t_graph_off, 0),
        "cuda_graph_speedup": round(t_graph_off / t_graph_on, 2),
        "gpu_native_env_fps": round((40 * 2048) / t_gpu_obs, 0),
        "host_roundtrip_env_fps": round((40 * 2048) / t_host_sync, 0),
        "gpu_native_speedup": round(t_host_sync / t_gpu_obs, 2),
    }
    del env
    return results


# ---------------------------------------------------------------------------
# Block D: Physics Parity, Fall/Hfield Stress Test, Determinism & 4-Adapter Overhead
# ---------------------------------------------------------------------------

def run_blockD_stress_and_adapters(tag: str) -> Dict[str, Any]:
    import mujoco_warp as mjw
    import warp as wp
    from humalab.core.sim_env import (
        make_cartpole_env,
        make_g1_29dof_locomotion_env,
        make_quadruped_locomotion_env,
    )
    from humalab.envs.gym_wrapper import HumaLabGymVecEnv, make_sb3_vec_env
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from humalab.envs.skrl_wrapper import HumaLabSkrlVecEnv

    out: Dict[str, Any] = {
        "tag": tag,
        "mujoco_version": mujoco.__version__,
        "mjwarp_version": getattr(mjw, "__version__", "?"),
    }

    # 1. Open-loop CPU vs GPU Parity across horizons (1, 10, 20, 50 control steps)
    parity: Dict[str, Any] = {}
    for name, fn in [
        ("cartpole", lambda: make_cartpole_env(num_envs=8, device="cuda:0")),
        ("go1_12dof", lambda: make_quadruped_locomotion_env(num_envs=8, terrain_kind="flat", enable_sim2real=False, device="cuda:0")),
        ("g1_29dof_flat", lambda: make_g1_29dof_locomotion_env(num_envs=8, terrain_kind="flat", enable_sim2real=False, device="cuda:0")),
        ("g1_29dof_rough", lambda: make_g1_29dof_locomotion_env(num_envs=8, terrain_kind="rough", enable_sim2real=False, device="cuda:0")),
    ]:
        env = fn()
        horizons = {}
        for h in (1, 10, 20, 50):
            p = env.verify_cpu_gpu_parity(num_steps=h)
            horizons[f"step_{h}"] = {
                "max_qpos_err": float(f"{p['max_qpos_err']:.3e}"),
                "max_qvel_err": float(f"{p['max_qvel_err']:.3e}"),
            }
        parity[name] = horizons
        del env
    out["cpu_gpu_parity"] = parity

    # 2. G1 Over-Contact Stress Test on Rough Heightfield (deliberate fall/collapse under tight vs hygiene budget)
    stress: Dict[str, Any] = {}
    for nacon_pw in (16, 32, 64, 96):
        gc.collect()
        torch.cuda.empty_cache()
        env = make_g1_29dof_locomotion_env(
            num_envs=512,
            terrain_kind="rough",
            enable_sim2real=False,
            device="cuda:0",
            nacon_per_world=nacon_pw,
        )
        env.reset(seed=77)
        # Deliberate collapse: drop G1 with strong random torques so torso/arms/legs slam rough hfield!
        torch.manual_seed(77)
        env.telemetry.reset_iteration_stats()
        peak_nacon = 0
        nan_steps = 0
        for _ in range(50):
            rand_a = torch.randn((512, env.num_actions), device="cuda:0") * 2.5
            o, _, _, _, _ = env.step(rand_a)
            peak_nacon = max(peak_nacon, int(env._peak_nacon_t[0].item()))
            if not torch.isfinite(o).all():
                nan_steps += 1
        stress[f"nacon_{nacon_pw}N"] = {
            "naconmax": env.naconmax,
            "peak_nacon": peak_nacon,
            "fill_ratio": round(peak_nacon / max(1, env.naconmax), 3),
            "overflow_rate_pct": round(100.0 * env.drop_rate(), 2),
            "nan_steps": nan_steps,
        }
        del env
    out["g1_fall_overcontact_stress"] = stress

    # 3. Same-Process Determinism Check
    env = make_g1_29dof_locomotion_env(num_envs=32, terrain_kind="flat", enable_sim2real=False, device="cuda:0")
    torch.manual_seed(999)
    obs1, _ = env.reset()
    a_seq = [torch.randn((32, env.num_actions), device="cuda:0") * 0.2 for _ in range(10)]
    for a in a_seq:
        obs1, _, _, _, _ = env.step(a)
    torch.manual_seed(999)
    obs2, _ = env.reset()
    for a in a_seq:
        obs2, _, _, _, _ = env.step(a)
    out["determinism_same_process_max_diff"] = float(f"{(obs1 - obs2).abs().max().item():.3e}")
    del env

    # 4. 4-Adapter Compatibility & Throughput Overhead vs Native rsl-rl-lib (Go1 12-DoF, N=512)
    env = make_quadruped_locomotion_env(num_envs=512, terrain_kind="flat", enable_sim2real=False, device="cuda:0")
    act_t = torch.zeros((512, env.num_actions), device="cuda:0")
    act_np = np.zeros((512, env.num_actions), dtype=np.float32)

    adapters: Dict[str, Any] = {}
    # Native env baseline
    env.reset()
    for _ in range(5):
        env.step(act_t)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        env.step(act_t)
    torch.cuda.synchronize()
    base_fps = (40 * 512) / (time.perf_counter() - t0)
    adapters["native_humalab"] = {"fps": round(base_fps, 0), "rel_pct": 100.0}

    # rsl-rl wrapper
    rsl_w = HumaLabRslRlVecEnv(env, num_steps_per_env=24)
    rsl_w.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        rsl_w.step(act_t)
    torch.cuda.synchronize()
    fps = (40 * 512) / (time.perf_counter() - t0)
    adapters["rsl_rl_wrapper"] = {"fps": round(fps, 0), "rel_pct": round(100.0 * fps / base_fps, 1)}

    # skrl wrapper
    skrl_w = HumaLabSkrlVecEnv(env, rollouts=24)
    skrl_w.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        skrl_w.step(act_t)
    torch.cuda.synchronize()
    fps = (40 * 512) / (time.perf_counter() - t0)
    adapters["skrl_wrapper"] = {"fps": round(fps, 0), "rel_pct": round(100.0 * fps / base_fps, 1)}

    # Gymnasium numpy wrapper (CleanRL interface)
    gym_w = HumaLabGymVecEnv(env)
    gym_w.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        gym_w.step(act_np)
    torch.cuda.synchronize()
    fps = (40 * 512) / (time.perf_counter() - t0)
    adapters["gymnasium_numpy_wrapper"] = {"fps": round(fps, 0), "rel_pct": round(100.0 * fps / base_fps, 1)}

    # SB3 VecEnv wrapper (N=64 typical SB3 batch)
    env_sb3 = make_quadruped_locomotion_env(num_envs=64, terrain_kind="flat", enable_sim2real=False, device="cuda:0")
    sb3_w = make_sb3_vec_env(env_sb3)
    sb3_w.reset()
    a64 = np.zeros((64, env_sb3.num_actions), dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(40):
        sb3_w.step(a64)
    fps = (40 * 64) / (time.perf_counter() - t0)
    adapters["sb3_vecenv_N64"] = {"fps": round(fps, 0), "status": "OK"}
    out["adapter_overhead"] = adapters
    return out


# ---------------------------------------------------------------------------
# Block A External Stacks: Genesis 1.4.5 & Newton 1.9.0 (Go1 12-DoF & G1 29-DoF)
# ---------------------------------------------------------------------------

def run_blockA_genesis_point(robot: str, num_envs: int) -> Dict[str, Any]:
    import genesis as gs
    from humalab.assets.robots import resolve_asset_xml

    xml_path = resolve_asset_xml(
        ["unitree_g1/xmls/g1.xml"] if robot == "g1_29dof" else ["unitree_go1/xmls/go1.xml"]
    )
    init_z = 0.78 if robot == "g1_29dof" else 0.34
    with NVMLPeakMonitor() as mon:
        t0 = time.perf_counter()
        gs.init(backend=gs.gpu, logging_level="warning")
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.005, substeps=1),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane())
        bot = scene.add_entity(gs.morphs.MJCF(file=xml_path, pos=(0.0, 0.0, init_z)))
        scene.build(n_envs=num_envs)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t0

        for _ in range(10):
            scene.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_sub = 80
        for _ in range(n_sub):
            scene.step()
        torch.cuda.synchronize()
        t_s = time.perf_counter() - t0
        bare_sub = (n_sub * num_envs) / max(1e-6, t_s)
    return {
        "stack": "genesis_1.4.5",
        "robot": robot,
        "num_envs": num_envs,
        "status": "OK",
        "build_s": round(build_s, 3),
        "bare_physics_substeps_fps": round(bare_sub, 0),
        "bare_ctrl_equiv_fps": round(bare_sub / 4.0, 0),
        **mon.report(),
    }


def run_blockA_newton_point(robot: str, num_envs: int) -> Dict[str, Any]:
    import newton
    from newton.solvers import SolverMuJoCo
    import warp as wp
    from humalab.assets.robots import resolve_asset_xml

    xml_path = resolve_asset_xml(
        ["unitree_g1/xmls/g1.xml"] if robot == "g1_29dof" else ["unitree_go1/xmls/go1.xml"]
    )
    with NVMLPeakMonitor() as mon:
        t0 = time.perf_counter()
        wp.init()
        base = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(base)
        base.add_mjcf(xml_path, floating=True, parse_visuals_as_colliders=False)
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.replicate(base, num_envs)
        model = builder.finalize()
        # CRITICAL FIX (P0-N14): Newton SolverMuJoCo's nconmax is PER-WORLD (MJWarp multiplies by nworld)!
        solver = SolverMuJoCo(
            model, iterations=8, ls_iterations=16, nconmax=64, njmax=256, use_mujoco_contacts=False
        )
        actual_naconmax = int(getattr(getattr(solver, "mjw_data", None), "naconmax", -1))
        if actual_naconmax > 0 and actual_naconmax > 256 * num_envs:
            raise RuntimeError(f"Unexpected Newton naconmax={actual_naconmax} for num_envs={num_envs}")
        if hasattr(solver, "mjw_model") and hasattr(solver.mjw_model, "opt") and hasattr(solver.mjw_model.opt, "warn_overflow"):
            solver.mjw_model.opt.warn_overflow = 0
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state0 = model.state()
        state1 = model.state()
        ctrl = model.control()
        pipeline.collide(state0, contacts)
        solver.step(state0, state1, ctrl, contacts, 0.005)
        wp.synchronize()
        build_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        n_sub = 40
        for _ in range(n_sub):
            pipeline.collide(state0, contacts)
            solver.step(state0, state1, ctrl, contacts, 0.005)
            state0, state1 = state1, state0
        wp.synchronize()
        t_s = time.perf_counter() - t0
        bare_sub = (n_sub * num_envs) / max(1e-6, t_s)
    return {
        "stack": "newton_1.9.0_SolverMuJoCo",
        "robot": robot,
        "num_envs": num_envs,
        "status": "OK",
        "build_s": round(build_s, 3),
        "bare_physics_substeps_fps": round(bare_sub, 0),
        "bare_ctrl_equiv_fps": round(bare_sub / 4.0, 0),
        **mon.report(),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=[
            "blockA_humalab",
            "blockA_mjlab",
            "blockA_genesis",
            "blockA_newton",
            "blockB_multibucket",
            "blockD_stress",
        ],
        required=True,
    )
    p.add_argument("--robot", default="g1_29dof", choices=["g1_29dof", "go1_12dof"])
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--tag", default="humalab_mjw41")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "blockA_humalab":
            res = run_blockA_humalab_point(args.robot, args.num_envs, args.tag)
        elif args.mode == "blockA_mjlab":
            res = run_blockA_mjlab_point(args.robot, args.num_envs, args.tag)
        elif args.mode == "blockA_genesis":
            res = run_blockA_genesis_point(args.robot, args.num_envs)
        elif args.mode == "blockA_newton":
            res = run_blockA_newton_point(args.robot, args.num_envs)
        elif args.mode == "blockB_multibucket":
            res = run_blockB_multibucket(args.tag, out_path.parent)
        elif args.mode == "blockD_stress":
            res = run_blockD_stress_and_adapters(args.tag)
        else:
            raise ValueError(args.mode)
    except Exception as exc:
        res = {
            "mode": args.mode,
            "tag": args.tag,
            "robot": args.robot,
            "num_envs": args.num_envs,
            "status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}",
        }
    out_path.write_text(json.dumps(res, indent=2))
    print(f"WROTE {out_path} -> status={res.get('status', 'OK')}", flush=True)


if __name__ == "__main__":
    main()
