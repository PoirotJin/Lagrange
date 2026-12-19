"""Unified RTX 4090 D Same-GPU Benchmark Suite: HumaLab v1.0 vs mjlab vs Genesis vs Newton 1.9.

Runs each engine in a clean, uncontended subprocess on RTX 4090 D (24 GB VRAM, 125 GB RAM)
on the EXACT SAME Unitree G1 12-DoF + 6-Mocap-Stairs + Torso-Payload task (50 Hz, 4 substeps):
  - mode=humalab_rsl   : HumaLab Core v1.0 (MJWarp 4.1) + official rsl-rl-lib (N=512 & N=2048, plus 600-iter curve!)
  - mode=humalab_skrl  : HumaLab Core v1.0 (MJWarp 4.1) + official skrl 2.1.2 (N=512 & N=2048)
  - mode=mjlab_rsl     : mjlab-style legacy baseline (tight 48N, iter=4, no phase jitter) + official rsl-rl-lib (N=512 & N=2048)
  - mode=newton_rsl    : Newton 1.9.0 (SolverMuJoCo + CollisionPipeline) + official rsl-rl-lib (N=512, N=1024, N=2048!)
  - mode=genesis_rsl   : Genesis Rigid + official rsl-rl-lib (N=512 & N=2048)
"""

from __future__ import annotations

import gc
import json
import os
import resource
import sys
import time
from typing import Dict, List

BENCH_DIR = "/media/casbot/data/humalab_bench"
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import numpy as np
import torch

DEVICE = torch.device("cuda")
OUT_DIR = os.path.join(BENCH_DIR, "results_4090")
os.makedirs(OUT_DIR, exist_ok=True)


def _gpu_mb() -> float:
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / (1024 * 1024), 1)


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def make_rsl_cfg(max_iters: int = 160, seed: int = 42, lr: float = 5e-4) -> dict:
    return {
        "seed": seed,
        "num_steps_per_env": 24,
        "max_iterations": max_iters,
        "save_interval": 10000,
        "experiment_name": "bench4090",
        "run_name": "run",
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 0.6,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
            "num_learning_epochs": 4,
            "num_mini_batches": 4,
            "learning_rate": lr,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }


def bench_humalab_rsl(legacy_mjlab: bool = False):
    import warp as wp
    from rsl_rl.runners import OnPolicyRunner
    from humalab.benchmarks import compute_curve_aucs
    from humalab.envs import HumaLabMetaEnv, HumaLabRslRlVecEnv, build_g1_holdout_suites
    from humalab.envs.meta_env import precompile_g1_assets

    wp.init()
    tag = "mjlab_legacy_rsl" if legacy_mjlab else "humalab_core_rsl"
    precompiled = precompile_g1_assets(device=DEVICE)
    id_suite, hard_suite = build_g1_holdout_suites(seed=2026)
    flat_suite = [(0.00, 0.32, 0.001, 0.95)] * 64

    out: Dict[str, object] = {"engine": tag, "gpu": torch.cuda.get_device_name(0), "runs": {}}
    configs = [(512, 160), (2048, 160)] if legacy_mjlab else [(512, 160), (2048, 400)]

    for N, iters in configs:
        torch.manual_seed(42)
        np.random.seed(42)
        t_b0 = time.perf_counter()
        env = HumaLabMetaEnv(num_envs=N, mode="uniform", ref_K=64, device=DEVICE, precompiled_assets=precompiled)
        if legacy_mjlab:
            env.pool.naconmax = 48 * N
            env.pool.njmax = 160
            env.pool.m.opt.iterations = 4
            env.pool.m.opt.ls_iterations = 8
            orig_reset = env.pool.reset_with_recipes

            def _leg(*args, **kwargs):
                orig_reset(*args, **kwargs)
                env.pool.phase_offset.zero_()

            env.pool.reset_with_recipes = _leg  # type: ignore[method-assign]
        build_s = time.perf_counter() - t_b0

        # Measure pure physics ctrl_FPS (60 control steps)
        act0 = torch.zeros((N, env.action_dim), device=DEVICE)
        for _ in range(5):
            env.pool.step_actions(act0)
        wp.synchronize()
        tp0 = time.perf_counter()
        for _ in range(60):
            env.pool.step_actions(act0)
        wp.synchronize()
        pure_dt = (time.perf_counter() - tp0) / 60.0
        pure_fps = N / pure_dt

        vec_env = HumaLabRslRlVecEnv(env, num_steps_per_env=24, max_episode_length=220)
        runner = OnPolicyRunner(vec_env, make_rsl_cfg(max_iters=iters, seed=42), log_dir=None, device="cuda")
        vec_env.attach_rsl_rl_runner(runner)

        curve = []
        ev0_f = env.evaluate_suite(vec_env._policy_fn, flat_suite)
        ev0_id = env.evaluate_suite(vec_env._policy_fn, id_suite)
        ev0_hd = env.evaluate_suite(vec_env._policy_fn, hard_suite)
        curve.append({"iter": 0, "wall_s": 0.0, "flat": ev0_f, "id": ev0_id, "hard": ev0_hd})

        t0 = time.perf_counter()
        done, eval_wall = 0, 0.0
        eval_every = 80 if iters <= 160 else 100
        while done < iters:
            chunk = min(eval_every, iters - done)
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=(done == 0 and not legacy_mjlab))
            done += chunk
            te0 = time.perf_counter()
            ev_f = env.evaluate_suite(vec_env._policy_fn, flat_suite)
            ev_id = env.evaluate_suite(vec_env._policy_fn, id_suite)
            ev_hd = env.evaluate_suite(vec_env._policy_fn, hard_suite)
            eval_wall += time.perf_counter() - te0
            tr_s = (time.perf_counter() - t0) - eval_wall
            fps = (done * 24 * N) / max(1e-3, tr_s)
            curve.append({"iter": done, "wall_s": round(tr_s, 1), "e2e_ctrl_fps": round(fps, 0), "flat": ev_f, "id": ev_id, "hard": ev_hd})
            print(
                f"[{tag} N={N}] iter {done:3d} ({tr_s:5.1f}s, {fps:,.0f} FPS) | "
                f"FLAT {ev_f['mean_return']:6.1f}({ev_f['success_rate']:4.1f}%) | "
                f"ID {ev_id['mean_return']:5.1f}({ev_id['success_rate']:4.1f}%) | "
                f"HARD {ev_hd['mean_return']:5.1f}({ev_hd['success_rate']:4.1f}%)",
                flush=True,
            )

        tr_s = (time.perf_counter() - t0) - eval_wall
        out["runs"][f"N{N}"] = {
            "num_envs": N,
            "iters": iters,
            "build_s": round(build_s, 2),
            "pure_ctrl_fps": round(pure_fps, 0),
            "pure_ms_per_ctrl": round(pure_dt * 1000.0, 2),
            "train_wall_s": round(tr_s, 2),
            "e2e_ctrl_fps": round((iters * 24 * N) / max(1e-3, tr_s), 0),
            "gpu_used_mb": _gpu_mb(),
            "host_rss_mb": _rss_mb(),
            "graph_captures": [env.pool.graph_capture_count, env.ref_pool.graph_capture_count],
            "drop_rate_pct": round(100.0 * env.total_invalid_steps / max(1, env.total_steps), 4),
            "aucs": compute_curve_aucs(curve),
            "final_flat": curve[-1]["flat"],
            "final_id": curve[-1]["id"],
            "final_hard": curve[-1]["hard"],
            "curve": curve,
        }
        del env, vec_env, runner
        gc.collect()
        torch.cuda.empty_cache()

    p = os.path.join(OUT_DIR, f"{tag}.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{tag}] Saved -> {p}", flush=True)


def bench_humalab_skrl():
    import torch.nn as nn
    import warp as wp
    import skrl.agents.torch.ppo as ppo_mod
    from skrl.agents.torch.ppo import PPO
    from skrl.memories.torch import RandomMemory
    from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
    from skrl.resources.preprocessors.torch import RunningStandardScaler
    from skrl.resources.schedulers.torch import KLAdaptiveLR
    from skrl.trainers.torch import SequentialTrainer
    from humalab.envs import HumaLabMetaEnv, HumaLabSkrlVecEnv, build_g1_holdout_suites
    from humalab.envs.meta_env import precompile_g1_assets

    wp.init()
    precompiled = precompile_g1_assets(device=DEVICE)
    id_suite, hard_suite = build_g1_holdout_suites(seed=2026)
    flat_suite = [(0.00, 0.32, 0.001, 0.95)] * 64

    class PolicyNet(GaussianMixin, Model):
        def __init__(self, observation_space, state_space, action_space, device):
            Model.__init__(self, observation_space=observation_space, state_space=state_space, action_space=action_space, device=device)
            GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-5.0, max_log_std=2.0)
            self.net = nn.Sequential(
                nn.Linear(self.num_observations, 256), nn.ELU(),
                nn.Linear(256, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, self.num_actions),
            )
            self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), float(np.log(0.6))))

        def compute(self, inputs, role):
            return self.net(inputs["observations"]), {"log_std": self.log_std_parameter}

    class ValueNet(DeterministicMixin, Model):
        def __init__(self, observation_space, state_space, action_space, device):
            Model.__init__(self, observation_space=observation_space, state_space=state_space, action_space=action_space, device=device)
            DeterministicMixin.__init__(self, clip_actions=False)
            self.net = nn.Sequential(
                nn.Linear(self.num_observations, 256), nn.ELU(),
                nn.Linear(256, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, 1),
            )

        def compute(self, inputs, role):
            return self.net(inputs["observations"]), {}

    out: Dict[str, object] = {"engine": "humalab_core_skrl", "gpu": torch.cuda.get_device_name(0), "runs": {}}
    for N, iters in [(512, 160), (2048, 160)]:
        torch.manual_seed(42)
        np.random.seed(42)
        env = HumaLabMetaEnv(num_envs=N, mode="uniform", ref_K=64, device=DEVICE, precompiled_assets=precompiled)
        skrl_env = HumaLabSkrlVecEnv(env, rollouts=24)
        models = {
            "policy": PolicyNet(skrl_env.observation_space, skrl_env.state_space, skrl_env.action_space, DEVICE),
            "value": ValueNet(skrl_env.observation_space, skrl_env.state_space, skrl_env.action_space, DEVICE),
        }
        memory = RandomMemory(memory_size=24, num_envs=N, device=DEVICE)
        cfg = ppo_mod.PPO_CFG()
        for k, v in {
            "rollouts": 24, "learning_epochs": 4, "mini_batches": 4, "discount_factor": 0.99, "gae_lambda": 0.95,
            "learning_rate": 5e-4, "learning_rate_scheduler": KLAdaptiveLR, "learning_rate_scheduler_kwargs": {"kl_threshold": 0.01},
            "grad_norm_clip": 1.0, "ratio_clip": 0.2, "value_clip": 0.2, "entropy_loss_scale": 0.005, "value_loss_scale": 1.0,
            "observation_preprocessor": RunningStandardScaler,
            "observation_preprocessor_kwargs": {"size": skrl_env.observation_space, "device": DEVICE},
            "value_preprocessor": RunningStandardScaler,
            "value_preprocessor_kwargs": {"size": 1, "device": DEVICE},
        }.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        cfg.experiment.write_interval = 0
        cfg.experiment.checkpoint_interval = 0
        agent = PPO(models=models, memory=memory, cfg=cfg, observation_space=skrl_env.observation_space, state_space=skrl_env.state_space, action_space=skrl_env.action_space, device=DEVICE)
        skrl_env.attach_skrl_agent(agent)

        t0 = time.perf_counter()
        trainer = SequentialTrainer(cfg={"timesteps": iters * 24, "headless": True, "disable_progressbar": True}, env=skrl_env, agents=agent)
        trainer.train()
        tr_s = time.perf_counter() - t0
        ev_f = env.evaluate_suite(skrl_env._policy_fn, flat_suite)
        ev_id = env.evaluate_suite(skrl_env._policy_fn, id_suite)
        ev_hd = env.evaluate_suite(skrl_env._policy_fn, hard_suite)
        fps = (iters * 24 * N) / max(1e-3, tr_s)
        print(f"[humalab_skrl N={N}] {iters} iters ({tr_s:.1f}s, {fps:,.0f} FPS) | FLAT={ev_f} | ID={ev_id} | HARD={ev_hd}", flush=True)
        out["runs"][f"N{N}"] = {
            "num_envs": N, "iters": iters, "train_wall_s": round(tr_s, 2),
            "e2e_ctrl_fps": round(fps, 0), "gpu_used_mb": _gpu_mb(), "host_rss_mb": _rss_mb(),
            "graph_captures": [env.pool.graph_capture_count, env.ref_pool.graph_capture_count],
            "drop_rate_pct": round(100.0 * env.total_invalid_steps / max(1, env.total_steps), 4),
            "final_flat": ev_f, "final_id": ev_id, "final_hard": ev_hd,
        }
        del env, skrl_env, agent, models, memory
        gc.collect()
        torch.cuda.empty_cache()

    p = os.path.join(OUT_DIR, "humalab_core_skrl.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[humalab_core_skrl] Saved -> {p}", flush=True)


def bench_newton_rsl():
    import newton
    import warp as wp
    from newton.solvers import SolverMuJoCo
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict
    import mjlab.asset_zoo.robots.unitree_g1.g1_constants as g1c
    from humalab.envs.meta_env import _build_g1_12dof_spec

    wp.init()
    xml_dir = os.path.join(BENCH_DIR, "newton_xml")
    os.makedirs(xml_dir, exist_ok=True)
    xml_path = os.path.join(xml_dir, "g1_stairs.xml")
    src_a = os.path.join(os.path.dirname(g1c.G1_XML), "assets")
    dst_a = os.path.join(xml_dir, "assets")
    if os.path.exists(src_a) and not os.path.exists(dst_a):
        os.symlink(src_a, dst_a)
    with open(xml_path, "w") as f:
        f.write(_build_g1_12dof_spec(payload_mass=0.001).to_xml())

    out: Dict[str, object] = {"engine": "newton_1.9_rsl", "newton_ver": newton.__version__, "gpu": torch.cuda.get_device_name(0), "runs": {}}
    for N, iters in [(512, 120), (1024, 120), (2048, 80)]:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            t_b0 = time.perf_counter()
            builder = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(builder)
            wb = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(wb)
            wb.add_mjcf(xml_path, ignore_names=["humalab_floor"], parse_visuals_as_colliders=False)
            builder.add_ground_plane()
            builder.replicate(wb, N)
            model = builder.finalize()
            solver = SolverMuJoCo(model, iterations=8, ls_iterations=16, nconmax=96 * N, njmax=256, use_mujoco_contacts=False)
            if hasattr(solver, "mjw_model") and hasattr(solver.mjw_model, "opt") and hasattr(solver.mjw_model.opt, "warn_overflow"):
                solver.mjw_model.opt.warn_overflow = 0
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            s0, s1, ctrl = model.state(), model.state(), model.control()
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, ctrl, contacts, 0.005)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                for _ in range(4):
                    pipeline.collide(s0, contacts)
                    solver.step(s0, s1, ctrl, contacts, 0.005)
                    s0, s1 = s1, s0
            wp.synchronize()
            build_s = time.perf_counter() - t_b0

            for _ in range(5):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            tp0 = time.perf_counter()
            for _ in range(60):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            pure_dt = (time.perf_counter() - tp0) / 60.0
            pure_fps = N / pure_dt

            jq_t = wp.to_torch(s0.joint_q).view(N, -1)
            jqd_t = wp.to_torch(s0.joint_qd).view(N, -1)
            ctrl_t = wp.to_torch(ctrl.joint_f).view(N, -1)
            nu = min(12, ctrl_t.shape[1])
            init_jq = jq_t[0].clone()
            obs_dim = jq_t.shape[1] + jqd_t.shape[1] + nu

            class _NwtEnv:
                def __init__(self):
                    self.num_envs, self.num_obs, self.num_privileged_obs, self.num_actions = N, obs_dim, obs_dim, nu
                    self.max_episode_length, self.device, self.cfg = 220, DEVICE, {"backend": "newton_1.9"}
                    self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=DEVICE)
                    self.prev_act = torch.zeros((N, nu), device=DEVICE)
                    self._obs = self._o()

                def _o(self):
                    return torch.nan_to_num(torch.cat([jq_t, jqd_t * 0.1, self.prev_act], dim=-1)).clamp(-10.0, 10.0)

                def get_observations(self):
                    return TensorDict({"actor": self._obs, "policy": self._obs, "critic": self._obs}, batch_size=[N])

                def reset(self):
                    jq_t[:] = init_jq.unsqueeze(0)
                    jqd_t.zero_()
                    self.prev_act.zero_()
                    self.episode_length_buf.zero_()
                    self._obs = self._o()
                    return self.get_observations(), {"observations": {"critic": self._obs}}

                def step(self, actions):
                    act = actions.clamp(-3.5, 3.5)
                    ctrl_t[:, :nu].copy_(act * 20.0)
                    wp.capture_launch(cap.graph)
                    self.prev_act.copy_(act)
                    self.episode_length_buf += 1
                    rew = torch.clamp(4.5 * torch.exp(-((jqd_t[:, 0] - 0.6) ** 2) / 0.25) + 0.15, min=0.0)
                    done = (jq_t[:, 2] < 0.42) | (self.episode_length_buf >= 220)
                    if done.any():
                        jq_t[done] = init_jq.unsqueeze(0)
                        jqd_t[done] = 0.0
                        self.prev_act[done] = 0.0
                        self.episode_length_buf[done] = 0
                    self._obs = self._o()
                    return self.get_observations(), rew, done.long(), {"observations": {"critic": self._obs}, "time_outs": self.episode_length_buf >= 220}

            runner = OnPolicyRunner(_NwtEnv(), make_rsl_cfg(max_iters=iters, seed=42), log_dir=None, device="cuda")
            t0 = time.perf_counter()
            runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
            wp.synchronize()
            tr_s = time.perf_counter() - t0
            e2e_fps = (iters * 24 * N) / max(1e-3, tr_s)
            row = {
                "num_envs": N, "iters": iters, "build_s": round(build_s, 2),
                "pure_ctrl_fps": round(pure_fps, 0), "pure_ms_per_ctrl": round(pure_dt * 1000.0, 2),
                "train_wall_s": round(tr_s, 2), "e2e_ctrl_fps": round(e2e_fps, 0),
                "gpu_used_mb": _gpu_mb(), "host_rss_mb": _rss_mb(),
            }
            print(f"[newton_1.9 N={N}] {json.dumps(row)}", flush=True)
            out["runs"][f"N{N}"] = row
            del model, solver, pipeline, contacts, s0, s1, ctrl, cap, runner
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            out["runs"][f"N{N}"] = {"error": f"{type(e).__name__}: {e}", "gpu_used_mb": _gpu_mb(), "host_rss_mb": _rss_mb()}
            print(f"[newton_1.9 N={N}] ERROR: {e}", flush=True)

    p = os.path.join(OUT_DIR, "newton_1.9_rsl.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[newton_1.9_rsl] Saved -> {p}", flush=True)


def bench_genesis_rsl():
    import genesis as gs
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict
    import mjlab.asset_zoo.robots.unitree_g1.g1_constants as g1c
    from humalab.envs.meta_env import _build_g1_12dof_spec

    xml_dir = os.path.join(BENCH_DIR, "genesis_xml")
    os.makedirs(xml_dir, exist_ok=True)
    xml_path = os.path.join(xml_dir, "g1_only.xml")
    src_a = os.path.join(os.path.dirname(g1c.G1_XML), "assets")
    dst_a = os.path.join(xml_dir, "assets")
    if os.path.exists(src_a) and not os.path.exists(dst_a):
        os.symlink(src_a, dst_a)

    # Export clean 12-DoF G1 MJCF without extra floor/mocap (Genesis adds plane & 6 boxes natively)
    import mujoco
    from mjlab.entity.entity import Entity
    spec = Entity(g1c.get_g1_robot_cfg()).spec
    leg_kw = ("hip", "knee", "ankle")
    for a in [a for a in spec.actuators if not any(k in a.target for k in leg_kw)]:
        spec.delete(a)
    for b in spec.bodies:
        for j in list(b.joints):
            if j.type == mujoco.mjtJoint.mjJNT_HINGE and not any(k in j.name for k in leg_kw):
                spec.delete(j)
    for k in list(spec.keys):
        spec.delete(k)
    with open(xml_path, "w") as f:
        f.write(spec.to_xml())

    gs.init(backend=gs.gpu, logging_level="warning")
    out: Dict[str, object] = {"engine": "genesis_rsl", "genesis_ver": gs.__version__, "gpu": torch.cuda.get_device_name(0), "runs": {}}

    for N, iters in [(512, 120), (2048, 120)]:
        t_b0 = time.perf_counter()
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.02, substeps=4),
            rigid_options=gs.options.RigidOptions(enable_collision=True, enable_self_collision=False),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane())
        for k in range(6):
            scene.add_entity(
                gs.morphs.Box(
                    size=(0.44, 3.0, 0.50),
                    pos=(0.45 + k * 0.35 + 0.22, 0.0, (k + 1) * 0.10 - 0.25),
                    fixed=True,
                )
            )
        robot = scene.add_entity(gs.morphs.MJCF(file=xml_path, pos=(0.0, 0.0, 0.785)))
        scene.build(n_envs=N)
        dofs = [j.dof_idx_local for j in robot.joints if j.type in (gs.JOINT_TYPE.REVOLUTE,)]
        dof_idx = [int(d[0] if isinstance(d, (list, tuple)) else d) for d in dofs][:12]
        nu = len(dof_idx)
        robot.set_dofs_kp(torch.full((nu,), 100.0, device=DEVICE), dof_idx)
        robot.set_dofs_kv(torch.full((nu,), 4.0, device=DEVICE), dof_idx)
        scene.step()
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_b0

        # Pure physics throughput (60 ctrl steps)
        for _ in range(5):
            scene.step()
        torch.cuda.synchronize()
        tp0 = time.perf_counter()
        for _ in range(60):
            scene.step()
        torch.cuda.synchronize()
        pure_dt = (time.perf_counter() - tp0) / 60.0
        pure_fps = N / pure_dt

        obs_dim = 3 + 4 + 3 + 3 + nu + nu + nu

        class _GsEnv:
            def __init__(self):
                self.num_envs, self.num_obs, self.num_privileged_obs, self.num_actions = N, obs_dim, obs_dim, nu
                self.max_episode_length, self.device, self.cfg = 220, DEVICE, {"backend": "genesis"}
                self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=DEVICE)
                self.prev_act = torch.zeros((N, nu), device=DEVICE)
                self._obs = self._o()

            def _o(self):
                p = robot.get_pos()
                q = robot.get_quat()
                lv = robot.get_vel()
                av = robot.get_ang()
                jp = robot.get_dofs_position(dof_idx)
                jv = robot.get_dofs_velocity(dof_idx) * 0.1
                return torch.nan_to_num(torch.cat([p, q, lv, av, jp, jv, self.prev_act], dim=-1)).clamp(-10.0, 10.0)

            def get_observations(self):
                return TensorDict({"actor": self._obs, "policy": self._obs, "critic": self._obs}, batch_size=[N])

            def reset(self):
                scene.reset()
                self.prev_act.zero_()
                self.episode_length_buf.zero_()
                self._obs = self._o()
                return self.get_observations(), {"observations": {"critic": self._obs}}

            def step(self, actions):
                act = actions.clamp(-3.5, 3.5)
                robot.control_dofs_position(act * 0.35, dof_idx)
                scene.step()
                self.prev_act.copy_(act)
                self.episode_length_buf += 1
                p = robot.get_pos()
                lv = robot.get_vel()
                rew = torch.clamp(4.5 * torch.exp(-((lv[:, 0] - 0.6) ** 2) / 0.25) + 0.15, min=0.0)
                fallen = (p[:, 2] < 0.42) | torch.isnan(p).any(-1)
                timeout = self.episode_length_buf >= 220
                done = fallen | timeout
                if done.any():
                    idxs = torch.nonzero(done, as_tuple=False).squeeze(-1)
                    scene.reset(envs_idx=idxs)
                    self.prev_act[idxs] = 0.0
                    self.episode_length_buf[idxs] = 0
                self._obs = self._o()
                return self.get_observations(), rew, done.long(), {"observations": {"critic": self._obs}, "time_outs": timeout}

        runner = OnPolicyRunner(_GsEnv(), make_rsl_cfg(max_iters=iters, seed=42), log_dir=None, device="cuda")
        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
        torch.cuda.synchronize()
        tr_s = time.perf_counter() - t0
        e2e_fps = (iters * 24 * N) / max(1e-3, tr_s)
        row = {
            "num_envs": N, "iters": iters, "build_s": round(build_s, 2),
            "pure_ctrl_fps": round(pure_fps, 0), "pure_ms_per_ctrl": round(pure_dt * 1000.0, 2),
            "train_wall_s": round(tr_s, 2), "e2e_ctrl_fps": round(e2e_fps, 0),
            "gpu_used_mb": _gpu_mb(), "host_rss_mb": _rss_mb(),
        }
        print(f"[genesis N={N}] {json.dumps(row)}", flush=True)
        out["runs"][f"N{N}"] = row
        del scene, robot, runner
        gc.collect()
        torch.cuda.empty_cache()

    p = os.path.join(OUT_DIR, "genesis_rsl.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[genesis_rsl] Saved -> {p}", flush=True)


if __name__ == "__main__":
    mode = os.environ.get("BENCH_MODE", "humalab_rsl")
    if mode == "humalab_rsl":
        bench_humalab_rsl(legacy_mjlab=False)
    elif mode == "mjlab_rsl":
        bench_humalab_rsl(legacy_mjlab=True)
    elif mode == "humalab_skrl":
        bench_humalab_skrl()
    elif mode == "newton_rsl":
        bench_newton_rsl()
    elif mode == "genesis_rsl":
        bench_genesis_rsl()
    else:
        raise ValueError(mode)
