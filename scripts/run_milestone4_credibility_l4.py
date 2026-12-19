#!/usr/bin/env python3
"""Milestone 4 External Credibility & Pillar-B Synchronous-Peak Suite on Colab L4.

Strict execution order (unanimous /discuss consensus):
  4C: env.step() 3-part Amdahl breakdown + Synchronous-Peak chi_sync in {0.65, 0.90, 1.15, 1.50} cliff
  4B: Unmodified skrl pure-GPU PPO (1 seed, 50 iters, 4-Topo N=4096) + Gymnasium VecEnv conformance
  4A: Isolated venv_mjlab external benchmark (G1-29DoF Flat/Rough at N=1024, 4096, 3 repeats median)
      with hard 5-min install cap & graceful fallback.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import inspect
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def aligned64(x: float) -> int:
    return max(64, int(np.ceil(float(x) / 64.0) * 64))


def query_nvml_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return 0.0


def save_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


# ==============================================================================
# PART 4C-0: env.step() 3-Part Breakdown (Physics vs Obs/Rew/Reset vs Adapter)
# ==============================================================================
def run_env_step_breakdown(N: int = 4096, steps: int = 80) -> Dict[str, Any]:
    from scripts.run_milestone3_l1_l4 import build_4topo_shuffled
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv

    out: Dict[str, Any] = {"N": N, "steps": steps, "arms": {}}
    for arch in ("unified_midair", "bucketed_k3_coalesced"):
        gc.collect()
        torch.cuda.empty_cache()
        env, K, c_tot, _ = build_4topo_shuffled(N, arch, rho=1.25, seed=42)
        vec = HumaLabRslRlVecEnv(
            env, num_steps_per_env=24, fault_mode="compat_timeout",
            max_fault_rate=0.5, max_consecutive_fault_steps=999999, profile_adapter=True,
        )
        obs = vec.get_observations()
        torch.manual_seed(42)
        # Active random-policy actions (matches realistic training contact/reset load)
        acts_zero = torch.zeros((N, 29), device="cuda:0")
        acts_rand = 0.8 * torch.randn((N, 29), device="cuda:0")

        # Measure both zero-action and active-action env.step() + internal sub-stage timing
        res_arm: Dict[str, Any] = {"K": K, "c_tot": c_tot}
        for label, act in (("zero_action", acts_zero), ("active_policy_scale", acts_rand)):
            for _ in range(15):
                env.step(act)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                env.step(act)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            res_arm[f"{label}_fps"] = round((steps * N) / dt, 1)
            res_arm[f"{label}_ms_per_step"] = round(1000.0 * dt / steps, 3)

        # Now time wrapped vec.step() to isolate adapter overhead
        for _ in range(10):
            vec.step(acts_rand)
        torch.cuda.synchronize()
        vec._adapter_overhead_s = 0.0
        vec._step_counter = 0
        t0 = time.perf_counter()
        for _ in range(steps):
            vec.step(acts_rand)
        torch.cuda.synchronize()
        dt_vec = time.perf_counter() - t0
        astats = vec.get_adapter_stats()
        res_arm["wrapped_active_fps"] = round((steps * N) / dt_vec, 1)
        res_arm["wrapped_ms_per_step"] = round(1000.0 * dt_vec / steps, 3)
        res_arm["adapter_ms_per_step"] = round(astats["adapter_overhead_ms_per_step"], 4)

        # Physics-only pure CUDA-Graph / mjwarp.step timing on underlying sub-envs (no obs/rew/reset)
        import mujoco_warp as mjw
        import warp as wp
        sub_envs = env.envs if hasattr(env, "envs") else [env]
        dec = int(getattr(sub_envs[0].cfg, "decimation", 4))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            for se in sub_envs:
                if getattr(se, "_control_step_graph", None) is not None:
                    wp.capture_launch(se._control_step_graph, stream=se.wp_stream)
                elif getattr(se, "_step_graph", None) is not None:
                    for _ in range(dec):
                        wp.capture_launch(se._step_graph, stream=se.wp_stream)
                else:
                    for _ in range(dec):
                        mjw.step(se.m, se.d)
        torch.cuda.synchronize()
        dt_phys = time.perf_counter() - t0
        phys_ms = 1000.0 * dt_phys / steps
        total_ms = res_arm["active_policy_scale_ms_per_step"]
        mgr_ms = max(0.0, total_ms - phys_ms)
        res_arm["physics_only_ms_per_step"] = round(phys_ms, 3)
        res_arm["physics_only_fps"] = round((steps * N) / max(1e-9, dt_phys), 1)
        res_arm["manager_obs_rew_reset_ms_per_step"] = round(mgr_ms, 3)
        res_arm["physics_share_pct"] = round(100.0 * phys_ms / max(1e-9, total_ms), 1)
        res_arm["manager_share_pct"] = round(100.0 * mgr_ms / max(1e-9, total_ms), 1)

        out["arms"][arch] = res_arm
        del vec, env
        gc.collect()
        torch.cuda.empty_cache()
    return out


# ==============================================================================
# PART 4C-1: Pillar-B Synchronous-Peak chi_sync Cliff Verification
# ==============================================================================
def run_part4c_chi_sync(N: int = 4096, steps: int = 120) -> Dict[str, Any]:
    """Sweep synchronous-peak spillover ratio chi_sync in {0.65, 0.90, 1.15, 1.50}.

    Workload: 80% flat (light, n_L=3277) + 20% box12 (heavy, n_H=819) under fixed
    deterministic high-contact action sequence (identical across all arms).
    First profiles true per-step demands D_L(t), D_H(t) at generous capacity, then
    sets (C_L, C_H) per chi_sync target so C_L > max_t D_L(t) (light bucket safe)
    while heavy demand exceeds C_H and tests whether shared pool overflows onto light!
    """
    from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
    from humalab.core.sim_env import make_g1_29dof_locomotion_env

    n_L = int(N * 0.80)
    n_H = N - n_L
    torch.manual_seed(2026)
    # Fixed action schedule inducing realistic fall + box-clutter contact bursts
    act_seq = (1.5 * torch.randn((steps, N, 29), device="cuda:0")).clamp(-4.0, 4.0)

    # 1. Profile true per-step demands D_L(t) and D_H(t) with generous capacity
    gc.collect()
    torch.cuda.empty_cache()
    c_L_hi = aligned64(n_L * 24)
    c_H_hi = aligned64(n_H * 128)
    env_L = make_g1_29dof_locomotion_env(
        num_envs=n_L, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=24, njmax_per_world=256,
        naconmax_override=c_L_hi, shared_pool_drop_policy="bucket",
        sync_log=False, device="cuda:0", seed=77,
    )
    env_H = make_g1_29dof_locomotion_env(
        num_envs=n_H, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=128, njmax_per_world=512,
        naconmax_override=c_H_hi, shared_pool_drop_policy="bucket",
        sync_log=False, device="cuda:0", seed=78,
    )
    env_L.reset()
    env_H.reset()
    dL_trace: List[int] = []
    dH_trace: List[int] = []
    for t in range(steps):
        env_L.step(act_seq[t, :n_L])
        env_H.step(act_seq[t, n_L:])
        dL_trace.append(int(env_L._peak_nacon_t.item()))
        dH_trace.append(int(env_H._peak_nacon_t.item()))
    del env_L, env_H
    gc.collect()
    torch.cuda.empty_cache()

    dL_arr = np.asarray(dL_trace, dtype=np.int64)
    dH_arr = np.asarray(dH_trace, dtype=np.int64)
    dTot_arr = dL_arr + dH_arr
    max_dL = int(dL_arr.max())
    max_dH = int(dH_arr.max())
    peak_sync = int(dTot_arr.max())
    t_peak = int(np.argmax(dTot_arr))
    # Keep C_L with modest headroom (+15% above max_dL) so light bucket has positive slack s_L(t) = C_L - D_L(t) > 0
    C_L = aligned64(max_dL * 1.15)
    slack_arr = np.maximum(1, C_L - dL_arr)

    def eval_chi(c_h: int) -> Tuple[float, float]:
        chi = float(np.max(np.maximum(0, dH_arr - c_h) / slack_arr))
        glob_excess = float(peak_sync / max(1, C_L + c_h))
        return chi, glob_excess

    def solve_c_h_for_chi(target_chi: float) -> Tuple[int, float, float]:
        # Binary search C_H in [64, max_dH] so actual chi_sync is closest to target_chi
        lo, hi = 64, max(128, max_dH)
        best_ch = lo
        best_err = 1e9
        for cand in range(64, hi + 64, 64):
            chi, _ = eval_chi(cand)
            err = abs(chi - target_chi)
            if err < best_err:
                best_err = err
                best_ch = cand
        chi, gex = eval_chi(best_ch)
        return best_ch, chi, gex

    results: List[Dict[str, Any]] = []
    # Sweep both moderate statistical-multiplexing regime (0.65..1.50) and severe overload cliff (3.0, 5.0)
    for target_chi in (0.65, 0.90, 1.15, 1.50, 3.00, 5.00):
        C_H, actual_chi, global_excess = solve_c_h_for_chi(target_chi)
        C_tot = C_L + C_H
        point: Dict[str, Any] = {
            "target_chi_sync": target_chi,
            "actual_chi_sync": round(actual_chi, 4),
            "global_peak_demand_ratio": round(global_excess, 4),
            "C_L": C_L,
            "C_H": C_H,
            "C_total": C_tot,
            "arms": {},
        }

        for arm in ("unified_midair", "lagrange_k2"):
            gc.collect()
            torch.cuda.empty_cache()
            if arm == "unified_midair":
                active_slots = [0] * n_L + [12] * n_H
                env = make_g1_29dof_locomotion_env(
                    num_envs=N, terrain_kind="flat", num_tier1_box_slots=12, with_tier2_cart=False,
                    enable_sim2real=False, nacon_per_world=max(1, C_tot // N), njmax_per_world=512,
                    naconmax_override=C_tot, shared_pool_drop_policy="bucket",
                    inactive_asset_policy="midair", tier1_active_slots_per_env=active_slots,
                    sync_log=False, device="cuda:0", seed=77,
                )
            else:
                bspecs = [
                    BucketSpec("light", n_L, "flat", 0, False, False, max(1, C_L // n_L), 256, C_L, "bucket", seed=77),
                    BucketSpec("heavy", n_H, "flat", 12, False, False, max(1, C_H // n_H), 512, C_H, "bucket", seed=78),
                ]
                env = HumaLabBucketedEnv(bspecs, device="cuda:0", shared_stream=True, sync_log=False)

            env.reset()
            light_inv = 0
            heavy_inv = 0
            total_valid = 0
            ovf_steps = 0
            cur_run = 0
            max_run = 0
            for t in range(steps):
                _, _, _, _, extras = env.step(act_seq[t])
                vm = extras["step_valid_mask"].to(torch.bool)
                inv_L = int((~vm[:n_L]).sum().item())
                inv_H = int((~vm[n_L:]).sum().item())
                light_inv += inv_L
                heavy_inv += inv_H
                total_valid += int(vm.sum().item())
                # Check contact pool overflow directly via exact substep peak nacon
                if hasattr(env, "envs"):
                    step_ovf = any(int(b._peak_nacon_t.item()) >= int(b.naconmax) for b in env.envs)
                else:
                    step_ovf = int(env._peak_nacon_t.item()) >= int(env.naconmax)
                if step_ovf:
                    ovf_steps += 1
                    cur_run += 1
                    max_run = max(max_run, cur_run)
                else:
                    cur_run = 0

            point["arms"][arm] = {
                "light_collateral_pct": round(100.0 * light_inv / (steps * n_L), 4),
                "heavy_invalid_pct": round(100.0 * heavy_inv / (steps * n_H), 4),
                "valid_goodput_pct": round(100.0 * total_valid / (steps * N), 4),
                "global_overflow_steps": ovf_steps,
                "max_consecutive_overflow_run": max_run,
            }
            del env
            gc.collect()
            torch.cuda.empty_cache()

        results.append(point)
        print(f"  [4C] chi={target_chi:.2f} (act={actual_chi:.3f}, gex={global_excess:.3f}): {point['arms']}", flush=True)

    return {
        "N": N,
        "n_L": n_L,
        "n_H": n_H,
        "steps": steps,
        "profile": {
            "max_dL": max_dL,
            "max_dH": max_dH,
            "peak_sync_sum": peak_sync,
            "t_peak": t_peak,
            "C_L": C_L,
        },
        "points": results,
    }


# ==============================================================================
# PART 4B: Unmodified skrl Pure-GPU PPO + Gymnasium VecEnv Conformance
# ==============================================================================
def run_part4b_skrl_and_gym(N: int = 4096, iters: int = 50, seed: int = 42) -> Dict[str, Any]:
    """Install/verify unmodified skrl + gymnasium, run 50-iter GPU PPO on 4-Topo N=4096."""
    # Ensure skrl installed (fast ~10s on Colab)
    try:
        import skrl
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "skrl"])
        import skrl

    import gymnasium as gym
    import torch.nn as nn
    import skrl.agents.torch.ppo as sppo
    from skrl.agents.torch.ppo import PPO
    from skrl.memories.torch import RandomMemory
    from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
    from skrl.resources.preprocessors.torch import RunningStandardScaler
    from skrl.trainers.torch import SequentialTrainer

    from scripts.run_milestone3_l1_l4 import PersistentStratifiedEvaluator, build_4topo_shuffled
    from humalab.envs.gym_wrapper import HumaLabGymVecEnv
    from humalab.envs.skrl_wrapper import HumaLabSkrlVecEnv

    skrl_ver = getattr(skrl, "__version__", importlib.metadata.version("skrl"))
    is_skrl2 = hasattr(sppo, "PPO_CFG")

    # 1. Verify zero reverse dependency from humalab.core -> skrl (skip macOS AppleDouble ._ files)
    core_files = [
        p for p in (list((REPO_ROOT / "humalab" / "core").glob("*.py")) + list((REPO_ROOT / "humalab" / "scene").glob("*.py")))
        if not p.name.startswith("._")
    ]
    core_imports_skrl = any("skrl" in p.read_text(encoding="utf-8", errors="ignore") for p in core_files)

    # 2. Audit skrl PPO time_limit_bootstrap source semantics (Codex audit request!)
    ppo_rec_src = inspect.getsource(PPO.record_transition)
    skrl_uses_next_states_for_bootstrap = (
        ("next_observations" in ppo_rec_src or "next_states" in ppo_rec_src) and "truncated" in ppo_rec_src
    )

    # 3. Build 4-Topo N=4096 Lagrange R3 K*=3 env & wrap with HumaLabSkrlVecEnv
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    np.random.seed(seed)

    env, K, c_tot, _ = build_4topo_shuffled(N, "bucketed_k3_coalesced", rho=1.25, seed=seed)
    skrl_env = HumaLabSkrlVecEnv(env, rollouts=24, fault_mode="compat_timeout", profile_adapter=True)

    # 4. Fault-injection unit check on skrl_env contract (synthetic check on wrapper logic)
    class _TinyFaultEnv:
        num_envs = 4; obs_dim = 6; critic_obs_dim = 6; action_dim = 2; device = torch.device("cuda:0")
        def reset(self):
            return torch.zeros((4, 6), device="cuda:0"), {}
        def step(self, a):
            return (
                torch.zeros((4, 6), device="cuda:0"),
                torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda:0"),
                torch.tensor([False, True, False, False], device="cuda:0"),
                torch.tensor([False, False, True, False], device="cuda:0"),
                {"step_valid_mask": torch.tensor([True, False, True, False], device="cuda:0")},
            )
    _ft_w = HumaLabSkrlVecEnv(_TinyFaultEnv(), fault_mode="compat_timeout")
    _o, _r, _tm, _tr, _inf = _ft_w.step(torch.zeros((4, 2), device="cuda:0"))
    fault_unit_ok = (
        float(_r[1, 0].item()) == 0.0 and float(_r[3, 0].item()) == 0.0
        and float(_r[0, 0].item()) == 1.0
        and (not bool(_tm[1, 0].item())) and bool(_tr[1, 0].item())
        and (not bool(_tm[3, 0].item())) and bool(_tr[3, 0].item())
    )

    # 5. Define standard unmodified skrl 2.x (or 1.x) Gaussian Policy + Deterministic Value
    model_sig = inspect.signature(Model.__init__).parameters
    needs_state_space = "state_space" in model_sig

    def _init_model(self_m, obs_sp, st_sp, act_sp, dev):
        if needs_state_space:
            Model.__init__(self_m, observation_space=obs_sp, state_space=st_sp, action_space=act_sp, device=dev)
        else:
            Model.__init__(self_m, obs_sp, act_sp, dev)

    class Policy(GaussianMixin, Model):
        def __init__(self, observation_space, state_space, action_space, device):
            _init_model(self, observation_space, state_space, action_space, device)
            GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-5.0, max_log_std=2.0)
            self.net = nn.Sequential(
                nn.Linear(self.num_observations, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, 64), nn.ELU(),
                nn.Linear(64, self.num_actions),
            )
            self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), -0.2))

        def compute(self, inputs, role):
            x = inputs["observations"] if "observations" in inputs else inputs["states"]
            mean = self.net(x)
            if is_skrl2:
                return mean, {"log_std": self.log_std_parameter}
            return mean, self.log_std_parameter, {}

    class Value(DeterministicMixin, Model):
        def __init__(self, observation_space, state_space, action_space, device):
            _init_model(self, observation_space, state_space, action_space, device)
            DeterministicMixin.__init__(self, clip_actions=False)
            self.net = nn.Sequential(
                nn.Linear(self.num_states if hasattr(self, "num_states") and self.num_states else self.num_observations, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, 64), nn.ELU(),
                nn.Linear(64, 1),
            )

        def compute(self, inputs, role):
            x = inputs.get("states")
            if x is None:
                x = inputs["observations"]
            return self.net(x), {}

    device = torch.device("cuda:0")
    rollouts = 24
    memory = RandomMemory(memory_size=rollouts, num_envs=N, device=device)
    models = {
        "policy": Policy(skrl_env.observation_space, skrl_env.state_space, skrl_env.action_space, device),
        "value": Value(skrl_env.observation_space, skrl_env.state_space, skrl_env.action_space, device),
    }
    if is_skrl2:
        cfg = {
            "rollouts": rollouts,
            "learning_epochs": 5,
            "mini_batches": 4,
            "discount_factor": 0.99,
            "gae_lambda": 0.95,
            "learning_rate": 1e-3,
            "grad_norm_clip": 1.0,
            "ratio_clip": 0.2,
            "value_clip": 0.2,
            "entropy_loss_scale": 0.005,
            "value_loss_scale": 1.0,
            "time_limit_bootstrap": True,
            "observation_preprocessor": RunningStandardScaler,
            "observation_preprocessor_kwargs": {"size": skrl_env.observation_space, "device": device},
            "state_preprocessor": RunningStandardScaler,
            "state_preprocessor_kwargs": {"size": skrl_env.state_space, "device": device},
            "value_preprocessor": RunningStandardScaler,
            "value_preprocessor_kwargs": {"size": 1, "device": device},
            "experiment": {"write_interval": 0, "checkpoint_interval": 0},
        }
        agent = PPO(
            models=models, memory=memory, cfg=cfg,
            observation_space=skrl_env.observation_space,
            state_space=skrl_env.state_space,
            action_space=skrl_env.action_space, device=device,
        )
    else:
        cfg = sppo.PPO_DEFAULT_CONFIG.copy()
        cfg["rollouts"] = rollouts
        cfg["learning_epochs"] = 5
        cfg["mini_batches"] = 4
        cfg["discount_factor"] = 0.99
        cfg["lambda"] = 0.95
        cfg["learning_rate"] = 1e-3
        cfg["grad_norm_clip"] = 1.0
        cfg["ratio_clip"] = 0.2
        cfg["value_clip"] = 0.2
        cfg["entropy_loss_scale"] = 0.005
        cfg["value_loss_scale"] = 1.0
        cfg["time_limit_bootstrap"] = True
        cfg["state_preprocessor"] = RunningStandardScaler
        cfg["state_preprocessor_kwargs"] = {"size": skrl_env.observation_space, "device": device}
        cfg["value_preprocessor"] = RunningStandardScaler
        cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}
        cfg["experiment"]["write_interval"] = 0
        cfg["experiment"]["checkpoint_interval"] = 0
        agent = PPO(
            models=models, memory=memory, cfg=cfg,
            observation_space=skrl_env.observation_space,
            action_space=skrl_env.action_space, device=device,
        )

    init_params = torch.cat([p.detach().clone().reshape(-1) for p in models["policy"].parameters()])

    # Wrap skrl_env.step to verify zero CPU roundtrip & time env.step cleanly
    orig_step = skrl_env.step
    gpu_roundtrip_ok = True
    step_wall_s = 0.0
    def _checked_step(actions):
        nonlocal gpu_roundtrip_ok, step_wall_s
        if not (isinstance(actions, torch.Tensor) and actions.is_cuda):
            gpu_roundtrip_ok = False
        t0 = time.perf_counter()
        out = orig_step(actions)
        step_wall_s += (time.perf_counter() - t0)
        if not (isinstance(out[0], torch.Tensor) and out[0].is_cuda):
            gpu_roundtrip_ok = False
        return out
    skrl_env.step = _checked_step  # type: ignore[method-assign]

    evaluator = PersistentStratifiedEvaluator(n_per_topo=64, eval_seed=999)

    @torch.no_grad()
    def _skrl_policy_fn(obs: torch.Tensor) -> torch.Tensor:
        prep = getattr(agent, "_observation_preprocessor", None) or getattr(agent, "_state_preprocessor", None)
        o = prep(obs, train=False) if prep is not None else obs
        out = models["policy"].compute({"observations": o, "states": o}, role="policy")
        return out[0]

    eval_init = evaluator.evaluate(_skrl_policy_fn, eval_steps=120)

    total_timesteps = iters * rollouts
    trainer = SequentialTrainer(
        cfg={"timesteps": total_timesteps, "headless": True, "disable_progressbar": True},
        env=skrl_env, agents=agent,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = query_nvml_mb()
    torch_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    final_params = torch.cat([p.detach().clone().reshape(-1) for p in models["policy"].parameters()])
    param_delta_norm = float(torch.norm(final_params - init_params).item())
    params_finite = bool(torch.isfinite(final_params).all().item())
    eval_final = evaluator.evaluate(_skrl_policy_fn, eval_steps=120)
    astats = skrl_env.get_adapter_stats()
    total_env_steps = total_timesteps * N

    # 6. Gymnasium VecEnv API conformance check (small N=32 env to avoid extra VRAM)
    del trainer, agent, memory, models, skrl_env, env, evaluator
    gc.collect()
    torch.cuda.empty_cache()

    from humalab.core.sim_env import make_g1_29dof_locomotion_env
    small_env = make_g1_29dof_locomotion_env(
        num_envs=32, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=32, njmax_per_world=256,
        sync_log=False, device="cuda:0", seed=101,
    )
    gym_env = HumaLabGymVecEnv(small_env)
    g_obs, g_info = gym_env.reset(seed=101)
    g_act = gym_env.action_space.sample()
    g_obs2, g_rew, g_term, g_trunc, g_info2 = gym_env.step(g_act)
    gym_conformance = {
        "gymnasium_version": getattr(gym, "__version__", "?"),
        "obs_shape_ok": list(g_obs.shape) == [32, gym_env.obs_dim] and list(g_obs2.shape) == [32, gym_env.obs_dim],
        "rew_shape_ok": list(g_rew.shape) == [32] and g_rew.dtype == np.float32,
        "term_trunc_bool_ok": g_term.dtype == np.bool_ and g_trunc.dtype == np.bool_,
        "obs_in_space": bool(gym_env.observation_space.contains(g_obs2)),
        "single_spaces_defined": (
            tuple(gym_env.single_observation_space.shape) == (gym_env.obs_dim,)
            and tuple(gym_env.single_action_space.shape) == (gym_env.act_dim,)
        ),
        "finite_outputs": bool(np.isfinite(g_obs2).all() and np.isfinite(g_rew).all()),
        "has_step_valid_mask": "step_valid_mask" in g_info2,
        "has_final_observation": "final_observation" in g_info2,
    }
    del gym_env, small_env
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "status": "OK",
        "skrl_version": skrl_ver,
        "num_envs": N,
        "K": K,
        "iters": iters,
        "rollouts": rollouts,
        "total_env_steps": total_env_steps,
        "wall_s": round(wall_s, 2),
        "env_step_s": round(step_wall_s, 2),
        "skrl_other_s": round(max(0.0, wall_s - step_wall_s), 2),
        "e2e_fps": round(total_env_steps / wall_s, 1),
        "sim_only_fps": round(total_env_steps / max(1e-6, step_wall_s), 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "torch_peak_mb": round(torch_peak_mb, 1),
        "adapter_stats": astats,
        "parameter_delta_norm": round(param_delta_norm, 4),
        "params_finite": params_finite,
        "gpu_zero_cpu_roundtrip": gpu_roundtrip_ok,
        "core_imports_skrl": core_imports_skrl,
        "fault_injection_unit_ok": fault_unit_ok,
        "skrl_bootstrap_uses_next_states": skrl_uses_next_states_for_bootstrap,
        "eval_init": eval_init,
        "eval_final": eval_final,
        "return_gain": round(eval_final["weighted_return"] - eval_init["weighted_return"], 3),
        "gym_conformance": gym_conformance,
    }
    print(f"  [4B] skrl {skrl_ver}: e2e={res['e2e_fps']} FPS, sim={res['sim_only_fps']} FPS, "
          f"ret={eval_init['weighted_return']:.3f} -> {eval_final['weighted_return']:.3f}, "
          f"param_delta={param_delta_norm:.3f}, gym_all_ok={all(v for k,v in gym_conformance.items() if k != 'gymnasium_version')}",
          flush=True)
    return res


# ==============================================================================
# PART 4A: External mjlab Benchmark (Isolated venv_mjlab, Hard 5-Min Install Cap)
# ==============================================================================
MJLAB_WORKER_CODE = r'''
import importlib.metadata, json, os, subprocess, sys, time
import numpy as np, torch, mujoco, mujoco_warp as mjw, warp as wp

def nvml_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return 0.0

framework = sys.argv[1]
terrain = sys.argv[2]
N = int(sys.argv[3])
steps = int(sys.argv[4])

if framework == "mjlab":
    import mjlab.tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    t_name = "Rough" if terrain == "rough" else "Flat"
    task_id = f"Mjlab-Velocity-{t_name}-Unitree-G1"
    t0 = time.perf_counter()
    cfg = load_env_cfg(task_id)
    cfg.scene.num_envs = N
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    env.reset()
    act_dim = int(env.action_manager.total_action_dim)
    obs_dim = {k: list(v) for k, v in env.observation_manager.group_obs_dim.items()}
    decimation = int(getattr(cfg, "decimation", -1))
    dt = float(getattr(getattr(cfg, "sim", None), "mujoco", None).timestep) if hasattr(getattr(cfg, "sim", None), "mujoco") else -1.0
    zero_a = torch.zeros((N, act_dim), device="cuda:0")
    for _ in range(15):
        env.step(zero_a)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(zero_a)
    torch.cuda.synchronize()
    dt_s = time.perf_counter() - t0
    vram_mb = nvml_mb()
    naconmax = int(getattr(env.sim.wp_data, "naconmax", -1)) if hasattr(env, "sim") and hasattr(env.sim, "wp_data") else -1
    env.close()
    res = {
        "framework": "mjlab",
        "version": importlib.metadata.version("mjlab"),
        "task_id": task_id,
        "terrain": terrain,
        "N": N,
        "mujoco": mujoco.__version__,
        "mjwarp": getattr(mjw, "__version__", "?"),
        "warp": wp.__version__,
        "decimation": decimation,
        "dt": dt,
        "act_dim": act_dim,
        "obs_dim": obs_dim,
        "naconmax": naconmax,
        "build_s": round(build_s, 3),
        "env_fps": round((steps * N) / dt_s, 1),
        "vram_mb": round(vram_mb, 1),
    }
else:
    sys.path.insert(0, sys.argv[5])
    from humalab.core.sim_env import make_g1_29dof_locomotion_env
    t0 = time.perf_counter()
    env = make_g1_29dof_locomotion_env(
        num_envs=N, terrain_kind=terrain, num_tier1_box_slots=0, with_tier2_cart=False,
        enable_sim2real=False, nacon_per_world=32, njmax_per_world=256,
        sync_log=False, device="cuda:0", seed=42,
    )
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    env.reset()
    zero_a = torch.zeros((N, 29), device="cuda:0")
    for _ in range(15):
        env.step(zero_a)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(zero_a)
    torch.cuda.synchronize()
    dt_s = time.perf_counter() - t0
    vram_mb = nvml_mb()
    res = {
        "framework": "lagrange_k1",
        "version": "1.4.0",
        "task_id": f"Lagrange-G1-29DoF-{terrain}",
        "terrain": terrain,
        "N": N,
        "mujoco": mujoco.__version__,
        "mjwarp": getattr(mjw, "__version__", "?"),
        "warp": wp.__version__,
        "decimation": int(getattr(env.cfg, "decimation", getattr(env.cfg, "substeps", 4))),
        "dt": float(getattr(env.cfg, "sim_dt", getattr(env.cfg, "dt", 0.005))),
        "act_dim": 29,
        "obs_dim": {"actor": [int(env.obs_dim)], "critic": [int(env.critic_obs_dim)]},
        "naconmax": int(env.naconmax),
        "build_s": round(build_s, 3),
        "env_fps": round((steps * N) / dt_s, 1),
        "vram_mb": round(vram_mb, 1),
    }
print("WORKER_JSON:" + json.dumps(res))
'''


def run_part4a_mjlab(repeats: int = 3, install_cap_s: float = 300.0, existing: Dict[str, Any] | None = None) -> Dict[str, Any]:
    worker_path = Path("/content/m4_h2h_worker.py")
    worker_path.write_text(MJLAB_WORKER_CODE)

    out: Dict[str, Any] = existing.copy() if isinstance(existing, dict) and existing.get("cells") else {
        "status": "INIT", "repeats": repeats, "mjlab_install_s": 0.0, "cells": []
    }
    venv_py = Path("/content/venv_mjlab/bin/python")
    t_inst0 = time.perf_counter()
    mjlab_ready = False
    try:
        if not venv_py.exists():
            subprocess.check_call("pip install -q uv", shell=True, timeout=60)
            subprocess.check_call("uv venv --python 3.12 /content/venv_mjlab", shell=True, timeout=90)
            rem = max(60.0, install_cap_s - (time.perf_counter() - t_inst0))
            subprocess.check_call(
                "uv pip install --python /content/venv_mjlab/bin/python --quiet mjlab",
                shell=True, timeout=rem,
            )
        subprocess.check_call(
            f'{venv_py} -c "import mjlab, mujoco_warp, torch; print(mjlab.__file__, torch.cuda.is_available())"',
            shell=True, timeout=45,
        )
        mjlab_ready = True
        out["status"] = "OK"
    except Exception as e:
        out["status"] = "MJLAB_INSTALL_ABORTED"
        out["install_error"] = str(e)
    if out.get("mjlab_install_s", 0.0) == 0.0:
        out["mjlab_install_s"] = round(time.perf_counter() - t_inst0, 2)

    def run_worker(py_bin: str, fw: str, terrain: str, N: int, steps: int = 60) -> Dict[str, Any]:
        env_vars = os.environ.copy()
        env_vars["WARP_CACHE_PATH"] = "/content/cache_mjlab" if fw == "mjlab" else "/content/cache_mjw4"
        Path(env_vars["WARP_CACHE_PATH"]).mkdir(exist_ok=True)
        cmd = [py_bin, str(worker_path), fw, terrain, str(N), str(steps), str(REPO_ROOT)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=240, env=env_vars)
        for line in p.stdout.splitlines():
            if line.startswith("WORKER_JSON:"):
                return json.loads(line[len("WORKER_JSON:"):])
        raise RuntimeError(f"Worker failed rc={p.returncode}: {p.stderr[-600:]}")

    existing_map = {(c["terrain"], c["N"]): c for c in out.get("cells", [])}
    new_cells: List[Dict[str, Any]] = []
    for terrain in ("flat", "rough"):
        for N in (1024, 4096):
            cell: Dict[str, Any] = existing_map.get((terrain, N), {"terrain": terrain, "N": N, "frameworks": {}})
            fws = [("lagrange_k1", sys.executable)]
            if mjlab_ready:
                fws.append(("mjlab", str(venv_py)))
            for fw, py_bin in fws:
                if cell["frameworks"].get(fw, {}).get("status") == "OK":
                    continue
                runs = []
                err = None
                for rep in range(repeats):
                    try:
                        runs.append(run_worker(py_bin, fw, terrain, N))
                    except Exception as e:
                        err = str(e)
                        break
                if runs:
                    fps_list = [r["env_fps"] for r in runs]
                    vram_list = [r["vram_mb"] for r in runs]
                    cell["frameworks"][fw] = {
                        "status": "OK",
                        "median_fps": round(float(np.median(fps_list)), 1),
                        "fps_runs": fps_list,
                        "median_vram_mb": round(float(np.median(vram_list)), 1),
                        "vram_runs": vram_list,
                        "meta": {k: runs[0][k] for k in ("version", "task_id", "mujoco", "mjwarp", "warp", "decimation", "dt", "act_dim", "obs_dim", "naconmax")},
                    }
                else:
                    cell["frameworks"][fw] = {"status": "ERROR", "error": err}
            new_cells.append(cell)
            print(f"  [4A] {terrain} N={N}: " + ", ".join(
                f"{k}={v.get('median_fps','ERR')} FPS ({v.get('median_vram_mb','?')} MB)"
                for k, v in cell["frameworks"].items()
            ), flush=True)

    out["cells"] = new_cells
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/milestone4_l4.json")
    ap.add_argument("--skrl-iters", type=int, default=50)
    ap.add_argument("--mjlab-repeats", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    t_suite0 = time.perf_counter()
    if args.resume and out_path.exists():
        report = json.load(open(out_path))
    else:
        report = {
            "meta": {
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__,
            },
            "part4c_breakdown": None,
            "part4c_chi_sync": None,
            "part4b_skrl_gym": None,
            "part4a_mjlab": None,
        }
    save_json(out_path, report)

    print("=== MILESTONE 4: 4C -> 4B -> 4A ===", flush=True)

    if not (isinstance(report.get("part4c_breakdown"), dict) and "arms" in report["part4c_breakdown"]):
        print("\n--- [4C-0] env.step() 3-Part Breakdown ---", flush=True)
        try:
            report["part4c_breakdown"] = run_env_step_breakdown(N=4096, steps=80)
        except Exception:
            report["part4c_breakdown"] = {"status": "ERROR", "error": traceback.format_exc()}
        save_json(out_path, report)

    if not (isinstance(report.get("part4c_chi_sync"), dict) and len(report["part4c_chi_sync"].get("points", [])) >= 6):
        print("\n--- [4C-1] Synchronous-Peak chi_sync Cliff ---", flush=True)
        try:
            report["part4c_chi_sync"] = run_part4c_chi_sync(N=4096, steps=120)
        except Exception:
            report["part4c_chi_sync"] = {"status": "ERROR", "error": traceback.format_exc()}
        save_json(out_path, report)

    if not (isinstance(report.get("part4b_skrl_gym"), dict) and report["part4b_skrl_gym"].get("status") == "OK"):
        print("\n--- [4B] Unmodified skrl PPO + Gymnasium VecEnv ---", flush=True)
        try:
            report["part4b_skrl_gym"] = run_part4b_skrl_and_gym(N=4096, iters=args.skrl_iters, seed=42)
        except Exception:
            report["part4b_skrl_gym"] = {"status": "ERROR", "error": traceback.format_exc()}
        save_json(out_path, report)

    print("\n--- [4A] External mjlab vs Lagrange K=1 (resume/fill missing) ---", flush=True)
    try:
        report["part4a_mjlab"] = run_part4a_mjlab(
            repeats=args.mjlab_repeats, install_cap_s=300.0, existing=report.get("part4a_mjlab")
        )
    except Exception:
        report["part4a_mjlab"] = {"status": "ERROR", "error": traceback.format_exc()}
    report["meta"]["total_wall_s"] = round(time.perf_counter() - t_suite0, 2)
    save_json(out_path, report)

    Path("/content/m4.done").write_text("DONE\n")
    print(f"\n=== MILESTONE 4 COMPLETE in {report['meta']['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
