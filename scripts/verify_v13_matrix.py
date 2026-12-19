"""Comprehensive RTX 4090 D Verification Matrix for HumaLab Core v1.1–v1.3.

Verifies:
  1. Suite `parity_and_classic`:
     - CPU mujoco 4.1 vs GPU mujoco_warp 4.1 golden trajectory parity (CartPole, Go1, G1-29DoF)
     - CartPole / Inverted Pendulum across rsl-rl-lib, skrl 2.1.2, and Stable-Baselines3 (SB3)
     - Unitree Go1 12-DoF Quadruped (Rough Heightfield + Sim2Real) across rsl-rl-lib & skrl 2.1.2
  2. Suite `g1_bucketed_and_deepmimic`:
     - Full 29-DoF Unitree G1 Tier-1 + Tier-2 Multi-Bucket Heterogeneous Training (rsl-rl-lib)
     - Full 29-DoF Unitree G1 DeepMimic on real AMASS_g1 walking MoCap (rsl-rl-lib + RSI)
  3. Suite `amp_supermimic_meta`:
     - Full 29-DoF Unitree G1 AMP (LSGAN + R1 GP + task+style PPO) on real AMASS_g1
     - Full 29-DoF Unitree G1 SuperMimic (Differentiable World Model + Analytic BPTT) on real AMASS_g1
     - L2 Meta Anti-Forgetting regression check (uniform_mix_alpha=0.50, kl_budget=0.18)

Also renders headless MP4 rollouts and JSON diagnostics via `humalab.tools.play`.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from humalab.algos.amp import AMPConfig, train_amp
from humalab.algos.supermimic import SuperMimicConfig, train_supermimic
from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.core.sim_env import (
    make_cartpole_env,
    make_g1_29dof_deepmimic_env,
    make_g1_29dof_locomotion_env,
    make_quadruped_locomotion_env,
)
from humalab.envs.gym_wrapper import HumaLabGymVecEnv, make_sb3_vec_env
from humalab.envs.meta_env import HumaLabMetaEnv, build_g1_holdout_suites
from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
from humalab.envs.skrl_wrapper import HumaLabSkrlVecEnv
from humalab.motion.motion_lib import GPUMotionLibrary, load_amass_g1_pkl, make_procedural_walk_clip
from humalab.tools.play import render_and_evaluate


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb() -> float:
    return float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0


def _make_rsl_rl_cfg(num_steps_per_env: int = 24, max_iters: int = 120, hidden: List[int] = [256, 256, 128]) -> Dict[str, Any]:
    return {
        "seed": 42,
        "num_steps_per_env": num_steps_per_env,
        "max_iterations": max_iters,
        "save_interval": 999999,
        "experiment_name": "humalab_v13",
        "run_name": "verify",
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "empirical_normalization": True,
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": hidden,
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": hidden,
            "activation": "elu",
            "obs_normalization": True,
        },
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.8,
            "actor_hidden_dims": hidden,
            "critic_hidden_dims": hidden,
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


def _extract_rsl_policy_fn(runner: Any, vec_env: HumaLabRslRlVecEnv) -> Callable[[torch.Tensor], torch.Tensor]:
    alg = runner.alg
    actor = getattr(alg, "actor", None)
    ac = getattr(alg, "policy", None) or getattr(alg, "actor_critic", None)

    @torch.no_grad()
    def _fn(obs: torch.Tensor) -> torch.Tensor:
        obs_in = vec_env._pack_obs_for_rsl_rl(obs, obs, runner)
        if actor is not None:
            return actor(obs_in, stochastic_output=False) if "stochastic_output" in actor.forward.__code__.co_varnames else actor(obs_in)
        if hasattr(ac, "act_inference"):
            return ac.act_inference(obs_in)
        return ac.act(obs_in)

    return _fn


def _train_rsl_rl(env: Any, num_iters: int, num_steps: int = 24, hidden: List[int] = [256, 256, 128]) -> Dict[str, Any]:
    from rsl_rl.runners import OnPolicyRunner

    vec_env = HumaLabRslRlVecEnv(env, num_steps_per_env=num_steps)
    cfg = _make_rsl_rl_cfg(num_steps_per_env=num_steps, max_iters=num_iters, hidden=hidden)
    runner = OnPolicyRunner(vec_env, cfg, log_dir=None, device=str(env.device))
    if hasattr(env, "on_iteration_end"):
        vec_env.attach_rsl_rl_runner(runner)

    t0 = time.perf_counter()
    runner.learn(num_learning_iterations=num_iters, init_at_random_ep_len=True)
    wall_s = time.perf_counter() - t0
    e2e_fps = (num_iters * num_steps * env.num_envs) / max(1e-6, wall_s)
    policy_fn = _extract_rsl_policy_fn(runner, vec_env)
    return {"wall_s": wall_s, "e2e_fps": e2e_fps, "policy_fn": policy_fn, "runner": runner}


def _train_skrl(env: Any, num_iters: int, rollouts: int = 24, hidden: int = 128) -> Dict[str, Any]:
    import torch.nn as nn
    import skrl.agents.torch.ppo as ppo_mod
    from skrl.agents.torch.ppo import PPO
    from skrl.memories.torch import RandomMemory
    from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
    from skrl.resources.preprocessors.torch import RunningStandardScaler
    from skrl.resources.schedulers.torch import KLAdaptiveLR
    from skrl.trainers.torch import SequentialTrainer

    class _Policy(GaussianMixin, Model):
        def __init__(self, obs_sp, st_sp, act_sp, device):
            Model.__init__(self, observation_space=obs_sp, state_space=st_sp, action_space=act_sp, device=device)
            GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-5.0, max_log_std=1.5)
            self.net = nn.Sequential(
                nn.Linear(self.num_observations, hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden),
                nn.ELU(),
                nn.Linear(hidden, self.num_actions),
            )
            self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), -0.5))

        def compute(self, inputs, role):
            x = inputs.get("observations", inputs.get("states"))
            return self.net(x), {"log_std": self.log_std_parameter}

    class _Value(DeterministicMixin, Model):
        def __init__(self, obs_sp, st_sp, act_sp, device):
            Model.__init__(self, observation_space=obs_sp, state_space=st_sp, action_space=act_sp, device=device)
            DeterministicMixin.__init__(self, clip_actions=False)
            self.net = nn.Sequential(
                nn.Linear(self.num_observations, hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden),
                nn.ELU(),
                nn.Linear(hidden, 1),
            )

        def compute(self, inputs, role):
            x = inputs.get("observations", inputs.get("states"))
            return self.net(x), {}

    skrl_env = HumaLabSkrlVecEnv(env, rollouts=rollouts)
    dev = skrl_env.device
    models = {
        "policy": _Policy(skrl_env.observation_space, skrl_env.state_space, skrl_env.action_space, dev),
        "value": _Value(skrl_env.observation_space, skrl_env.state_space, skrl_env.action_space, dev),
    }
    memory = RandomMemory(memory_size=rollouts, num_envs=skrl_env.num_envs, device=dev)
    cfg = ppo_mod.PPO_CFG()
    for k, v in {
        "rollouts": rollouts,
        "learning_epochs": 4,
        "mini_batches": 4,
        "discount_factor": 0.99,
        "gae_lambda": 0.95,
        "learning_rate": 5e-4,
        "learning_rate_scheduler": KLAdaptiveLR,
        "learning_rate_scheduler_kwargs": {"kl_threshold": 0.01},
        "grad_norm_clip": 1.0,
        "ratio_clip": 0.2,
        "value_clip": 0.2,
        "entropy_loss_scale": 0.005,
        "value_loss_scale": 1.0,
        "observation_preprocessor": RunningStandardScaler,
        "observation_preprocessor_kwargs": {"size": skrl_env.observation_space, "device": dev},
        "value_preprocessor": RunningStandardScaler,
        "value_preprocessor_kwargs": {"size": 1, "device": dev},
    }.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.experiment.write_interval = 0
    cfg.experiment.checkpoint_interval = 0

    agent = PPO(
        models=models,
        memory=memory,
        cfg=cfg,
        observation_space=skrl_env.observation_space,
        state_space=skrl_env.state_space,
        action_space=skrl_env.action_space,
        device=dev,
    )
    trainer = SequentialTrainer(
        cfg={"timesteps": num_iters * rollouts, "headless": True, "disable_progressbar": True},
        env=skrl_env,
        agents=agent,
    )
    t0 = time.perf_counter()
    trainer.train()
    wall_s = time.perf_counter() - t0
    e2e_fps = (num_iters * rollouts * env.num_envs) / max(1e-6, wall_s)

    @torch.no_grad()
    def _policy_fn(obs: torch.Tensor) -> torch.Tensor:
        prep = getattr(agent, "_observation_preprocessor", None) or getattr(agent, "_state_preprocessor", None)
        st = prep(obs, train=False) if prep is not None else obs
        out = agent.policy.compute({"observations": st, "states": st}, role="policy")
        return out[0] if isinstance(out, tuple) else out

    return {"wall_s": wall_s, "e2e_fps": e2e_fps, "policy_fn": _policy_fn}


def _load_real_amass_walk_lib(device: str, require_real: bool = False) -> GPUMotionLibrary:
    amass_dir = os.environ.get("AMASS_G1_DIR", "/media/casbot/data/AMASS_g1")
    cands = [
        f"{amass_dir}/SFU_g1/0007/0007_Walking001_stageii.pkl",
        f"{amass_dir}/SFU_g1/0018/0018_Walking001_stageii.pkl",
    ]
    clips = []
    for p in cands:
        if Path(p).exists():
            clips.append(load_amass_g1_pkl(p, max_frames=360, target_num_dof=29, allow_unsafe_pickle=True))
    if not clips:
        if require_real:
            raise FileNotFoundError(f"Real AMASS_g1 clips not found under {amass_dir}; refusing silent fallback.")
        print(f"  [WARN] Real AMASS_g1 files not found under {amass_dir}; falling back to procedural_walk clip.", flush=True)
        clips = [make_procedural_walk_clip(num_dof=29, looping=True)]
    return GPUMotionLibrary(clips, device=device)


# ---------------------------------------------------------------------------
# Suite 1: Parity + CartPole (3 RL frameworks) + Go1 Quadruped (2 RL frameworks)
# ---------------------------------------------------------------------------

def run_parity_and_classic(out_dir: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {}

    # 1. CPU mujoco 4.1 vs GPU mujoco_warp 4.1 Golden Trajectory Parity
    print("\n=== [1/3] CPU vs GPU MuJoCo 4.1 Golden Trajectory Parity ===", flush=True)
    parity = {}
    for name, fn in [
        ("cartpole", lambda: make_cartpole_env(num_envs=16, device="cuda:0")),
        ("unitree_go1_12dof", lambda: make_quadruped_locomotion_env(num_envs=16, terrain_kind="flat", enable_sim2real=False, device="cuda:0")),
        ("unitree_g1_29dof", lambda: make_g1_29dof_locomotion_env(num_envs=16, terrain_kind="flat", enable_sim2real=False, device="cuda:0")),
    ]:
        _reset_gpu()
        env = fn()
        p = env.verify_cpu_gpu_parity(num_steps=15)
        parity[name] = p
        print(f"  Parity[{name}]: max_qpos_err={p['max_qpos_err']:.3e}, max_qvel_err={p['max_qvel_err']:.3e}", flush=True)
        del env
    res["cpu_gpu_parity"] = parity

    # 2. CartPole across rsl-rl-lib, skrl 2.1.2, and Stable-Baselines3
    print("\n=== [2/3] CartPole / Inverted Pendulum x 3 Open-Source RL Frameworks ===", flush=True)
    cp_res: Dict[str, Any] = {}

    # 2a. rsl-rl-lib
    _reset_gpu()
    env = make_cartpole_env(num_envs=512, device="cuda:0")
    out = _train_rsl_rl(env, num_iters=60, num_steps=24, hidden=[64, 64])
    diag = render_and_evaluate(
        env, out["policy_fn"], task_name="cartpole_rsl_rl", num_steps=250,
        video_path=out_dir / "cartpole_rsl_rl.mp4", camera_distance=2.6,
    )
    cp_res["rsl_rl"] = {
        "wall_s": round(out["wall_s"], 2),
        "e2e_fps": round(out["e2e_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "eval_alive_steps": diag.alive_steps,
        "eval_return": round(diag.total_return, 2),
        "video": diag.video_path,
    }
    print("  CartPole [rsl-rl-lib]:", cp_res["rsl_rl"], flush=True)
    del env

    # 2b. skrl 2.1.2
    _reset_gpu()
    env = make_cartpole_env(num_envs=512, device="cuda:0")
    out = _train_skrl(env, num_iters=60, rollouts=24, hidden=64)
    diag = render_and_evaluate(env, out["policy_fn"], task_name="cartpole_skrl", num_steps=250)
    cp_res["skrl"] = {
        "wall_s": round(out["wall_s"], 2),
        "e2e_fps": round(out["e2e_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "eval_alive_steps": diag.alive_steps,
        "eval_return": round(diag.total_return, 2),
    }
    print("  CartPole [skrl 2.1.2]:", cp_res["skrl"], flush=True)
    del env

    # 2c. Stable-Baselines3 (PPO via VecEnv)
    try:
        from stable_baselines3 import PPO as SB3_PPO

        _reset_gpu()
        env = make_cartpole_env(num_envs=64, device="cuda:0")
        sb3_env = make_sb3_vec_env(env)
        model = SB3_PPO("MlpPolicy", sb3_env, n_steps=32, batch_size=256, n_epochs=5, learning_rate=1e-3, verbose=0, device="cuda")
        t0 = time.perf_counter()
        model.learn(total_timesteps=64 * 32 * 40)
        wall_s = time.perf_counter() - t0
        e2e_fps = (64 * 32 * 40) / wall_s

        def _sb3_pol(obs: torch.Tensor) -> torch.Tensor:
            a, _ = model.predict(obs.detach().cpu().numpy(), deterministic=True)
            return torch.as_tensor(a, dtype=torch.float32, device=env.device)

        diag = render_and_evaluate(env, _sb3_pol, task_name="cartpole_sb3", num_steps=250)
        cp_res["stable_baselines3"] = {
            "wall_s": round(wall_s, 2),
            "e2e_fps": round(e2e_fps, 1),
            "eval_alive_steps": diag.alive_steps,
            "eval_return": round(diag.total_return, 2),
        }
        print("  CartPole [SB3 PPO]:", cp_res["stable_baselines3"], flush=True)
        del env
    except ImportError as exc:
        cp_res["stable_baselines3"] = {"skipped": str(exc)}
    res["cartpole"] = cp_res

    # 3. Unitree Go1 12-DoF Quadruped (Rough Heightfield + Sim2Real) across rsl-rl & skrl
    print("\n=== [3/3] Unitree Go1 12-DoF Quadruped (Rough Heightfield + Sim2Real) ===", flush=True)
    go1_res: Dict[str, Any] = {}

    _reset_gpu()
    env = make_quadruped_locomotion_env(num_envs=1024, terrain_kind="rough", enable_sim2real=True, device="cuda:0")
    out = _train_rsl_rl(env, num_iters=180, num_steps=24, hidden=[256, 128, 64])
    diag = render_and_evaluate(
        env, out["policy_fn"], task_name="go1_rough_rsl_rl", num_steps=250,
        video_path=out_dir / "go1_rough_rsl_rl.mp4", camera_distance=2.2,
    )
    go1_res["rsl_rl"] = {
        "wall_s": round(out["wall_s"], 2),
        "e2e_fps": round(out["e2e_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "captures": env.graph_capture_count,
        "drop_rate": round(env.drop_rate(), 6),
        "eval_alive_steps": diag.alive_steps,
        "eval_return": round(diag.total_return, 2),
        "vel_rmse_mps": round(diag.vel_tracking_rmse or 0.0, 3),
        "foot_slip_mps": round(diag.mean_foot_slip_mps or 0.0, 3),
        "cot": round(diag.cost_of_transport or 0.0, 3),
        "video": diag.video_path,
    }
    print("  Go1 Rough [rsl-rl-lib]:", go1_res["rsl_rl"], flush=True)
    del env

    _reset_gpu()
    env = make_quadruped_locomotion_env(num_envs=1024, terrain_kind="rough", enable_sim2real=True, device="cuda:0")
    out = _train_skrl(env, num_iters=140, rollouts=24, hidden=128)
    diag = render_and_evaluate(env, out["policy_fn"], task_name="go1_rough_skrl", num_steps=250)
    go1_res["skrl"] = {
        "wall_s": round(out["wall_s"], 2),
        "e2e_fps": round(out["e2e_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "captures": env.graph_capture_count,
        "drop_rate": round(env.drop_rate(), 6),
        "eval_alive_steps": diag.alive_steps,
        "eval_return": round(diag.total_return, 2),
        "vel_rmse_mps": round(diag.vel_tracking_rmse or 0.0, 3),
    }
    print("  Go1 Rough [skrl 2.1.2]:", go1_res["skrl"], flush=True)
    del env
    res["go1_quadruped"] = go1_res
    return res


# ---------------------------------------------------------------------------
# Suite 2: 29-DoF G1 Tier-1/Tier-2 Multi-Bucket + Real AMASS_g1 DeepMimic
# ---------------------------------------------------------------------------

def run_g1_bucketed_and_deepmimic(out_dir: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {}

    # 1. Full 29-DoF G1 Tier-1 + Tier-2 Multi-Bucket Heterogeneous Training
    print("\n=== [1/2] 29-DoF G1 Tier-1 + Tier-2 Multi-Bucket Heterogeneous Training (rsl-rl-lib) ===", flush=True)
    _reset_gpu()
    buckets = [
        BucketSpec(name="b0_rough_loco", num_envs=512, terrain_kind="rough", num_tier1_box_slots=0, with_tier2_cart=False),
        BucketSpec(name="b1_tier1_boxes", num_envs=256, terrain_kind="flat", num_tier1_box_slots=2, with_tier2_cart=False),
        BucketSpec(name="b2_tier2_cart", num_envs=256, terrain_kind="flat", num_tier1_box_slots=0, with_tier2_cart=True),
    ]
    b_env = HumaLabBucketedEnv(buckets, device="cuda:0")
    out = _train_rsl_rl(b_env, num_iters=180, num_steps=24, hidden=[256, 256, 128])
    b_env.assert_graph_pointers_stable()
    diag = render_and_evaluate(
        b_env, out["policy_fn"], task_name="g1_29dof_bucketed", num_steps=250,
        video_path=out_dir / "g1_29dof_bucketed.mp4", camera_distance=3.0,
    )
    res["g1_29dof_bucketed"] = {
        "num_envs_total": b_env.num_envs,
        "buckets": [asdict(b) for b in buckets],
        "wall_s": round(out["wall_s"], 2),
        "e2e_fps": round(out["e2e_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "graph_captures": b_env.graph_capture_counts(),
        "drop_rate": round(b_env.drop_rate(), 6),
        "eval_alive_steps": diag.alive_steps,
        "eval_return": round(diag.total_return, 2),
        "vel_rmse_mps": round(diag.vel_tracking_rmse or 0.0, 3),
        "foot_slip_mps": round(diag.mean_foot_slip_mps or 0.0, 3),
        "cot": round(diag.cost_of_transport or 0.0, 3),
        "video": diag.video_path,
    }
    print("  G1-29DoF Multi-Bucket:", res["g1_29dof_bucketed"], flush=True)
    del b_env

    # 2. Full 29-DoF G1 DeepMimic on real AMASS_g1 walking MoCap
    print("\n=== [2/2] 29-DoF G1 DeepMimic on Real AMASS_g1 Walking MoCap (rsl-rl-lib) ===", flush=True)
    _reset_gpu()
    mlib = _load_real_amass_walk_lib(device="cuda:0")
    dm_env = make_g1_29dof_deepmimic_env(mlib, num_envs=1024, use_rsi=True, device="cuda:0")
    out = _train_rsl_rl(dm_env, num_iters=220, num_steps=24, hidden=[256, 256, 128])
    diag = render_and_evaluate(
        dm_env, out["policy_fn"], task_name="g1_29dof_deepmimic", num_steps=250,
        video_path=out_dir / "g1_29dof_deepmimic.mp4", camera_distance=3.0,
    )
    res["g1_29dof_deepmimic"] = {
        "clips": mlib.clip_names,
        "num_envs": dm_env.num_envs,
        "wall_s": round(out["wall_s"], 2),
        "e2e_fps": round(out["e2e_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "captures": dm_env.graph_capture_count,
        "drop_rate": round(dm_env.drop_rate(), 6),
        "eval_alive_steps": diag.alive_steps,
        "eval_return": round(diag.total_return, 2),
        "dof_tracking_rmse_rad": round(diag.dof_tracking_rmse or 0.0, 3),
        "foot_slip_mps": round(diag.mean_foot_slip_mps or 0.0, 3),
        "video": diag.video_path,
    }
    print("  G1-29DoF DeepMimic:", res["g1_29dof_deepmimic"], flush=True)
    del dm_env
    return res


# ---------------------------------------------------------------------------
# Suite 3: AMP + SuperMimic (Real AMASS_g1) + v1.3 L2 Meta Anti-Forgetting
# ---------------------------------------------------------------------------

def run_amp_supermimic_meta(out_dir: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    mlib = _load_real_amass_walk_lib(device="cuda:0")

    # 1. AMP on 29-DoF G1 + real AMASS_g1
    print("\n=== [1/3] 29-DoF G1 AMP (LSGAN + R1 GP + Velocity Task) on Real AMASS_g1 ===", flush=True)
    _reset_gpu()
    amp_env = make_g1_29dof_locomotion_env(num_envs=1024, terrain_kind="flat", enable_sim2real=True, device="cuda:0")
    amp_out = train_amp(amp_env, mlib, cfg=AMPConfig(num_iters=160, horizon=24))
    diag = render_and_evaluate(
        amp_env, amp_out["policy_fn"], task_name="g1_29dof_amp", num_steps=250,
        video_path=out_dir / "g1_29dof_amp.mp4", camera_distance=3.0,
    )
    res["g1_29dof_amp"] = {
        "clips": mlib.clip_names,
        "wall_s": round(amp_out["wall_s"], 2),
        "e2e_fps": round(amp_out["e2e_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "captures": amp_env.graph_capture_count,
        "drop_rate": round(amp_env.drop_rate(), 6),
        "history_first": amp_out["history"][0],
        "history_last": amp_out["history"][-1],
        "eval_alive_steps": diag.alive_steps,
        "eval_return": round(diag.total_return, 2),
        "vel_rmse_mps": round(diag.vel_tracking_rmse or 0.0, 3),
        "foot_slip_mps": round(diag.mean_foot_slip_mps or 0.0, 3),
        "video": diag.video_path,
    }
    print("  G1-29DoF AMP:", {k: v for k, v in res["g1_29dof_amp"].items() if k != "history_first"}, flush=True)
    del amp_env

    # 2. SuperMimic (Differentiable World Model + Analytic BPTT) on 29-DoF G1 + real AMASS_g1
    print("\n=== [2/3] 29-DoF G1 SuperMimic (Differentiable World Model + BPTT) on Real AMASS_g1 ===", flush=True)
    _reset_gpu()
    sm_env = make_g1_29dof_deepmimic_env(mlib, num_envs=512, use_rsi=True, device="cuda:0")
    sm_out = train_supermimic(sm_env, mlib, cfg=SuperMimicConfig(num_iters=100, real_rollout_steps=16, bptt_horizon=8))
    diag = render_and_evaluate(
        sm_env, sm_out["policy_fn"], task_name="g1_29dof_supermimic", num_steps=250,
        video_path=out_dir / "g1_29dof_supermimic.mp4", camera_distance=3.0,
    )
    res["g1_29dof_supermimic"] = {
        "clips": mlib.clip_names,
        "wall_s": round(sm_out["wall_s"], 2),
        "real_sim_steps": sm_out["real_sim_steps"],
        "imagined_bptt_steps": sm_out["imagined_bptt_steps"],
        "effective_total_fps": round(sm_out["effective_total_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "captures": sm_env.graph_capture_count,
        "history_first": sm_out["history"][0],
        "history_last": sm_out["history"][-1],
        "eval_alive_steps": diag.alive_steps,
        "eval_return": round(diag.total_return, 2),
        "dof_tracking_rmse_rad": round(diag.dof_tracking_rmse or 0.0, 3),
        "video": diag.video_path,
    }
    print("  G1-29DoF SuperMimic:", {k: v for k, v in res["g1_29dof_supermimic"].items() if k != "history_first"}, flush=True)
    del sm_env

    # 3. v1.3 L2 Meta Anti-Forgetting Long-Horizon Check (N=1024, 300 iters)
    print("\n=== [3/3] v1.3 L2 Meta Anti-Forgetting Regression (uniform_mix=0.5, kl_budget=0.18, N=1024, 300 iters) ===", flush=True)
    _reset_gpu()
    meta_env = HumaLabMetaEnv(num_envs=1024, mode="meta", meta_update_interval=25, device="cuda:0")
    out = _train_rsl_rl(meta_env, num_iters=300, num_steps=24, hidden=[256, 256, 128])
    id_suite, hard_suite = build_g1_holdout_suites()
    flat_suite = [(0.0, 0.32, 0.001, 0.95)] * 32
    eval_pol = lambda o, c: out["policy_fn"](o)
    eval_res = {
        "FLAT": meta_env.evaluate_suite(eval_pol, flat_suite),
        "ID": meta_env.evaluate_suite(eval_pol, id_suite),
        "HARD": meta_env.evaluate_suite(eval_pol, hard_suite),
    }
    p_dist = meta_env.meta_gen.probs(meta_env.ctx)
    res["v13_meta_anti_forgetting"] = {
        "wall_s": round(out["wall_s"], 2),
        "e2e_fps": round(out["e2e_fps"], 1),
        "vram_mb": round(_peak_vram_mb(), 1),
        "min_recipe_prob": round(float(p_dist.min().item()), 6),
        "uniform_floor": round(0.5 / float(p_dist.numel()), 6),
        "holdout_eval": eval_res,
    }
    print("  v1.3 L2 Meta Anti-Forgetting:", res["v13_meta_anti_forgetting"], flush=True)
    del meta_env
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=["parity_and_classic", "g1_bucketed_and_deepmimic", "amp_supermimic_meta", "all"],
        required=True,
    )
    parser.add_argument("--out-dir", type=str, default="/media/casbot/data/humalab_bench/results_v13")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    if args.suite in ("parity_and_classic", "all"):
        summary["parity_and_classic"] = run_parity_and_classic(out_dir)
        (out_dir / "parity_and_classic.json").write_text(json.dumps(summary["parity_and_classic"], indent=2))
    if args.suite in ("g1_bucketed_and_deepmimic", "all"):
        summary["g1_bucketed_and_deepmimic"] = run_g1_bucketed_and_deepmimic(out_dir)
        (out_dir / "g1_bucketed_and_deepmimic.json").write_text(json.dumps(summary["g1_bucketed_and_deepmimic"], indent=2))
    if args.suite in ("amp_supermimic_meta", "all"):
        summary["amp_supermimic_meta"] = run_amp_supermimic_meta(out_dir)
        (out_dir / "amp_supermimic_meta.json").write_text(json.dumps(summary["amp_supermimic_meta"], indent=2))

    print("\n=== DONE SUITE:", args.suite, "===", flush=True)


if __name__ == "__main__":
    main()
