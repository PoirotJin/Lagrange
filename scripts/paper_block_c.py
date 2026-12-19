"""HumaLab Core v1.3 Paper Benchmark Suite — Block C1 (Go1 3-Seed + Dual-Judge Sim2Sim)
& Block C3 (L2 Meta Anti-Forgetting Leave-One-Out vs Strong Terrain-Level Curriculum).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch


def _make_rsl_cfg(num_steps: int = 24, max_iters: int = 300, seed: int = 42, hidden: List[int] = [256, 256, 128]) -> Dict[str, Any]:
    return {
        "seed": seed,
        "num_steps_per_env": num_steps,
        "max_iterations": max_iters,
        "save_interval": 999999,
        "experiment_name": "paper_c",
        "run_name": f"s{seed}",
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


def _extract_rsl_policy(runner: Any, vec_env: Any) -> Tuple[Callable[[torch.Tensor], torch.Tensor], Dict[str, Any]]:
    alg = runner.alg
    actor = getattr(alg, "actor", None)
    ac = getattr(alg, "policy", None) or getattr(alg, "actor_critic", None)

    @torch.no_grad()
    def _fn(obs: torch.Tensor) -> torch.Tensor:
        if hasattr(vec_env, "_pack_obs_for_rsl_rl"):
            obs_in = vec_env._pack_obs_for_rsl_rl(obs, obs, runner)
        else:
            from tensordict import TensorDict
            obs_in = TensorDict({"actor": obs, "policy": obs, "critic": obs}, batch_size=[obs.shape[0]])
        if actor is not None:
            return actor(obs_in, stochastic_output=False) if "stochastic_output" in actor.forward.__code__.co_varnames else actor(obs_in)
        if hasattr(ac, "act_inference"):
            return ac.act_inference(obs_in)
        return ac.act(obs_in)

    # Export clean standalone CPU-loadable actor weights + exact obs normalizer eps (P0-N13)
    export: Dict[str, Any] = {}
    if actor is not None:
        obs_norm = getattr(actor, "obs_normalizer", None)
        export["actor_state_dict"] = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        export["obs_norm_eps"] = float(getattr(obs_norm, "eps", 1e-2))
        export["type"] = "mlp_model"
    elif ac is not None:
        export["ac_state_dict"] = {k: v.detach().cpu() for k, v in ac.state_dict().items()}
        export["obs_norm_eps"] = float(getattr(getattr(runner, "obs_normalizer", None), "eps", 1e-2))
        export["type"] = "actor_critic"
    return _fn, export


class StandaloneActorEval:
    """Loads exported rsl-rl-lib MLPModel weights cleanly with weights_only=True & exact eps (P0-N13)."""

    def __init__(self, ckpt_path: Path, device: str = "cpu") -> None:
        data = torch.load(ckpt_path, map_location=device, weights_only=True)
        self.device = torch.device(device)
        sd = data.get("actor_state_dict") or data.get("ac_state_dict")
        if sd is None:
            raise KeyError(f"Checkpoint {ckpt_path} missing actor_state_dict / ac_state_dict")
        self.eps = float(data.get("obs_norm_eps", 1e-2))
        self.mean = sd.get("obs_normalizer._mean", torch.zeros(1, device=self.device)).to(self.device).squeeze(0)
        self.std = sd.get("obs_normalizer._std", torch.ones(1, device=self.device)).to(self.device).squeeze(0)
        prefix = "mlp" if "mlp.0.weight" in sd else "actor"
        layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        idx = 0
        while f"{prefix}.{idx}.weight" in sd:
            layers.append((sd[f"{prefix}.{idx}.weight"].to(self.device), sd[f"{prefix}.{idx}.bias"].to(self.device)))
            idx += 2
        self.layers = layers

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.to(self.device, dtype=torch.float32)
        if self.mean.numel() == x.shape[-1]:
            x = (x - self.mean) / (self.std + self.eps)
        for i, (w, b) in enumerate(self.layers):
            x = torch.nn.functional.linear(x, w, b)
            if i < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


# ---------------------------------------------------------------------------
# Block C1: Go1 12-DoF Rough Terrain Equal-Wall-Clock Training (3 paired seeds)
# ---------------------------------------------------------------------------

def run_c1_go1_train(tag: str, seeds: List[int], wall_budget_s: float, out_dir: Path) -> Dict[str, Any]:
    from rsl_rl.runners import OnPolicyRunner
    from humalab.core.sim_env import make_quadruped_locomotion_env
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from humalab.tools.play import render_and_evaluate

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed_runs: Dict[str, Any] = {}

    for seed in seeds:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(seed)
        np.random.seed(seed)

        env = make_quadruped_locomotion_env(
            num_envs=1024, terrain_kind="rough", enable_sim2real=True, device="cuda:0"
        )
        # Isolated evaluation environment so mid-training eval NEVER mutates or resets training env! (P0-N12)
        eval_env = make_quadruped_locomotion_env(
            num_envs=16, terrain_kind="rough", enable_sim2real=False, device="cuda:0"
        )
        # Re-seed AFTER env construction so ManagerEnvCfg.seed=42 never clobbers multi-seed independence! (P0-8)
        torch.manual_seed(seed)
        np.random.seed(seed)
        vec_env = HumaLabRslRlVecEnv(env, num_steps_per_env=24)
        cfg = _make_rsl_cfg(num_steps=24, max_iters=600, seed=seed, hidden=[256, 128, 64])
        runner = OnPolicyRunner(vec_env, cfg, log_dir=None, device="cuda:0")

        # Train in 25-iter chunks; track PURE training wall-clock time excluding evaluation! (P0-N12)
        curve: List[Dict[str, float]] = []
        train_wall_s = 0.0
        iters_done = 0
        chunk = 25
        while True:
            if train_wall_s >= wall_budget_s and iters_done >= 50:
                break
            t_chunk = time.perf_counter()
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=(iters_done == 0))
            train_wall_s += time.perf_counter() - t_chunk
            iters_done += chunk
            pol_fn, _ = _extract_rsl_policy(runner, vec_env)
            diag = render_and_evaluate(eval_env, pol_fn, task_name=f"{tag}_s{seed}", num_steps=150)
            curve.append(
                {
                    "iter": float(iters_done),
                    "transitions": float(iters_done * 24 * 1024),
                    "wall_s": round(train_wall_s, 2),
                    "alive_steps": float(diag.alive_steps),
                    "vel_rmse": round(diag.vel_tracking_rmse or 0.0, 4),
                    "eval_return": round(diag.first_episode_return, 3),
                    "cot": round(diag.cost_of_transport or 0.0, 4),
                }
            )
            if train_wall_s >= wall_budget_s or iters_done >= 400:
                break

        pol_fn, export = _extract_rsl_policy(runner, vec_env)
        ckpt_path = ckpt_dir / f"{tag}_go1_seed{seed}.pt"
        torch.save(
            {
                **export,
                "tag": tag,
                "seed": seed,
                "obs_dim": env.num_obs,
                "act_dim": env.num_actions,
                "iters_done": iters_done,
                "wall_s": round(train_wall_s, 2),
            },
            ckpt_path,
        )
        seed_runs[f"seed_{seed}"] = {
            "seed": seed,
            "iters_done": iters_done,
            "total_transitions": iters_done * 24 * 1024,
            "wall_s": round(train_wall_s, 2),
            "e2e_fps": round((iters_done * 24 * 1024) / max(1e-6, train_wall_s), 1),
            "ckpt_path": str(ckpt_path),
            "final": curve[-1],
            "curve": curve,
        }
        print(f"[C1 {tag} seed={seed}] {iters_done} it ({seed_runs[f'seed_{seed}']['wall_s']}s) final={curve[-1]}", flush=True)
        del env, vec_env, runner

    return {"tag": tag, "wall_budget_s": wall_budget_s, "seeds": seed_runs}


# ---------------------------------------------------------------------------
# Block C1 Dual-Judge Cross-Simulator Blind Evaluation (CPU MuJoCo 4.1 + Genesis)
# ---------------------------------------------------------------------------

def _eval_go1_cpu_mujoco_judge(
    actor: StandaloneActorEval,
    ood: bool,
    seed: int = 2026,
    num_steps: int = 250,
) -> Dict[str, float]:
    """Judge 1: Independent 500 Hz (dt=0.002s) CPU MuJoCo 4.1 blind evaluation."""
    from humalab.assets.robots import build_robot_spec, extract_robot_metadata, unitree_go1_cfg
    from humalab.motion.motion_lib import quat_rotate_inverse
    from humalab.terrain.heightfield import (
        GPUTerrainHeightScanner,
        HeightfieldTerrainCfg,
        build_multi_terrain_heightfield,
        inject_heightfield_into_spec,
    )

    robot = unitree_go1_cfg()
    robot.sim_dt = 0.002  # 500 Hz high-precision golden integration!
    robot.control_dt = 0.02
    spec = build_robot_spec(robot)

    # Unseen terrain & friction for OOD vs Nominal
    terrain_cfg = HeightfieldTerrainCfg(
        kind="mixed" if ood else "rough",
        rough_amplitude=0.06 if ood else 0.02,
        slope_angle_rad=0.14 if ood else 0.0,
        seed=seed + (99 if ood else 1),
        scan_x=(-0.2, 0.0, 0.2, 0.4),
        scan_y=(-0.15, 0.0, 0.15),
    )
    z_map, hx, hy = build_multi_terrain_heightfield(terrain_cfg)
    fric = (0.45, 0.005, 0.0001) if ood else (0.90, 0.005, 0.0001)
    inject_heightfield_into_spec(spec, terrain_cfg, z_map, hx, hy, friction=fric)

    mjm = spec.compile()
    meta = extract_robot_metadata(mjm, robot)
    # Apply OOD/nominal friction to foot geoms too so foot priority=1 doesn't override ground mu=0.45! (P0-16)
    for fgid in meta.foot_geom_ids:
        mjm.geom_friction[fgid, 0] = fric[0]
    d = mujoco.MjData(mjm)
    d.qpos[:] = meta.default_qpos
    d.qpos[2] += 0.02
    mujoco.mj_forward(mjm, d)

    scanner = GPUTerrainHeightScanner(z_map, hx, hy, terrain_cfg.scan_x, terrain_cfg.scan_y, torch.device("cpu"))
    cmd = torch.tensor([[0.75, 0.0, 0.0]], dtype=torch.float32)
    def_j = torch.tensor(meta.default_joint_pos, dtype=torch.float32)
    last_a = torch.zeros((1, 12), dtype=torch.float32)
    # Match Genesis judge delay protocol identically: 0 steps nominal, 1 step OOD (P0-N13)
    prev_a_exec = torch.zeros(12, dtype=torch.float32)

    rng = np.random.RandomState(seed)
    alive = 0
    vel_errs = []
    mech_work = 0.0
    dist = 0.0
    prev_xy = d.qpos[0:2].copy()
    total_mass = float(np.sum(mjm.body_mass))
    decim = 10  # 500 Hz / 50 Hz

    for st in range(num_steps):
        rpos = torch.tensor(d.qpos[0:3], dtype=torch.float32).unsqueeze(0)
        rquat = torch.tensor(d.qpos[3:7], dtype=torch.float32).unsqueeze(0)
        rlin_w = torch.tensor(d.qvel[0:3], dtype=torch.float32).unsqueeze(0)
        rang_b = torch.tensor(d.qvel[3:6], dtype=torch.float32).unsqueeze(0)
        rlin_b = quat_rotate_inverse(rquat, rlin_w)
        g = torch.tensor([[0.0, 0.0, -1.0]])
        pg = quat_rotate_inverse(rquat, g)
        jp = torch.tensor(d.qpos[meta.joint_qpos_ids], dtype=torch.float32).unsqueeze(0)
        jv = torch.tensor(d.qvel[meta.joint_qvel_ids], dtype=torch.float32).unsqueeze(0)
        hscan = torch.clamp(scanner.scan(rpos, rquat, add_noise=False), -1.0, 1.0)

        obs = torch.cat([rang_b * 0.25, pg, cmd, jp - def_j.unsqueeze(0), jv * 0.05, last_a, hscan], dim=-1)
        act = torch.clamp(actor(obs), -4.0, 4.0)
        last_a = act.clone()
        act_1d = act.squeeze(0)
        a_exec = prev_a_exec.numpy() if ood else act_1d.numpy()
        prev_a_exec = act_1d.clone()

        # OOD periodic external push (every 75 steps = 1.5s)
        if ood and st > 0 and st % 75 == 0:
            d.qvel[0:2] += rng.uniform(-0.65, 0.65, size=2)
            d.qvel[5] += rng.uniform(-0.35, 0.35)

        for _ in range(decim):
            q_cur = d.qpos[meta.joint_qpos_ids]
            qd_cur = d.qvel[meta.joint_qvel_ids]
            q_des = meta.default_joint_pos + a_exec * meta.action_scale
            tau = meta.kp * (q_des - q_cur) - meta.kd * qd_cur
            # Back-EMF envelope in golden judge too
            vr = np.clip(np.abs(qd_cur) / (meta.velocity_limit + 1e-6), 0.0, 1.0)
            p_lim = np.where(qd_cur > 0, meta.effort_limit * (1.0 - vr), meta.effort_limit)
            n_lim = np.where(qd_cur < 0, -meta.effort_limit * (1.0 - vr), -meta.effort_limit)
            tau = np.clip(tau, n_lim, p_lim)
            d.ctrl[:] = tau
            mujoco.mj_step(mjm, d)
            mech_work += float(np.sum(np.abs(tau * qd_cur))) * 0.002

        # Check survival & metrics
        rquat2 = torch.tensor(d.qpos[3:7], dtype=torch.float32).unsqueeze(0)
        pg2 = quat_rotate_inverse(rquat2, g)[0]
        rlin_b2 = quat_rotate_inverse(rquat2, torch.tensor(d.qvel[0:3], dtype=torch.float32).unsqueeze(0))[0]
        gz = float(scanner.sample_world_xy(torch.tensor([d.qpos[0]], dtype=torch.float32), torch.tensor([d.qpos[1]], dtype=torch.float32)).item())
        if float(pg2[2].item()) > -0.4 or (float(d.qpos[2]) - gz) < 0.14 or not np.isfinite(d.qpos).all():
            break
        alive += 1
        vel_errs.append(float((rlin_b2[0].item() - 0.75) ** 2 + (rlin_b2[1].item()) ** 2))
        dist += float(np.linalg.norm(d.qpos[0:2] - prev_xy))
        prev_xy = d.qpos[0:2].copy()

    return {
        "alive_pct": round(100.0 * alive / num_steps, 1),
        "vel_rmse": round(float(np.sqrt(np.mean(vel_errs))) if vel_errs else 9.99, 3),
        "dist_m": round(dist, 2),
        "cot": round(mech_work / (total_mass * 9.81 * max(dist, 0.1)), 3),
    }


def run_c1_dual_judge_eval(out_dir: Path) -> Dict[str, Any]:
    """Evaluate all saved Go1 checkpoints on Judge 1 (CPU MuJoCo 4.1 500Hz) & Cross-Version GPU."""
    ckpt_dir = out_dir / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*_go1_seed*.pt"))
    results: Dict[str, Any] = {}
    for cp in ckpts:
        actor = StandaloneActorEval(cp, device="cpu")
        nom = _eval_go1_cpu_mujoco_judge(actor, ood=False, seed=2026)
        ood = _eval_go1_cpu_mujoco_judge(actor, ood=True, seed=2026)
        results[cp.stem] = {
            "cpu_mj41_500hz_nominal": nom,
            "cpu_mj41_500hz_ood": ood,
            "alive_drop_pct": round(nom["alive_pct"] - ood["alive_pct"], 1),
            "rmse_increase": round(ood["vel_rmse"] - nom["vel_rmse"], 3),
        }
        print(f"  [Judge CPU-MJ41] {cp.stem}: NOM={nom} | OOD={ood}", flush=True)
    return results


def run_c1_genesis_judge_eval(out_dir: Path) -> Dict[str, Any]:
    """Judge 2: Independent External Physics Engine (Genesis 1.4.5) blind evaluation of frozen Go1 policies."""
    import genesis as gs
    from humalab.assets.robots import build_robot_spec, extract_robot_metadata, resolve_asset_xml, unitree_go1_cfg
    from humalab.motion.motion_lib import quat_rotate_inverse

    xml_path = resolve_asset_xml(["unitree_go1/xmls/go1.xml"])
    robot = unitree_go1_cfg(xml_path=xml_path)
    meta = extract_robot_metadata(build_robot_spec(robot).compile(), robot)

    gs.init(backend=gs.gpu, logging_level="warning")
    ckpt_dir = out_dir / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*_go1_seed*.pt"))
    results: Dict[str, Any] = {}

    # Build one reusable Genesis scene with N=16 parallel eval envs
    N = 16
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.005, substeps=1),
        rigid_options=gs.options.RigidOptions(enable_self_collision=False),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    bot = scene.add_entity(gs.morphs.MJCF(file=xml_path, pos=(0.0, 0.0, 0.34)))
    scene.build(n_envs=N)

    # Match Genesis DOF indices to MuJoCo joint names
    dof_idx = [bot.get_joint(jn).dof_idx_local for jn in meta.joint_names]
    dev = torch.device("cuda:0")
    kp_t = torch.tensor(meta.kp, device=dev)
    kd_t = torch.tensor(meta.kd, device=dev)
    eff_t = torch.tensor(meta.effort_limit, device=dev)
    def_j = torch.tensor(meta.default_joint_pos, device=dev)
    scale_t = torch.tensor(meta.action_scale, device=dev)
    cmd = torch.tensor([[0.75, 0.0, 0.0]], device=dev).expand(N, -1)
    g_vec = torch.tensor([[0.0, 0.0, -1.0]], device=dev).expand(N, -1)

    for cp in ckpts:
        actor = StandaloneActorEval(cp, device="cuda:0")
        cp_res = {}
        for mode_name, ood in [("nominal", False), ("ood_delay_push", True)]:
            scene.reset()
            bot.set_dofs_position(def_j.unsqueeze(0).expand(N, -1), dof_idx)
            last_a = torch.zeros((N, 12), device=dev)
            prev_a = torch.zeros((N, 12), device=dev)
            alive_mask = torch.ones(N, dtype=torch.bool, device=dev)
            alive_steps = torch.zeros(N, device=dev)
            vel_sq_sum = torch.zeros(N, device=dev)
            num_steps = 200

            for st in range(num_steps):
                rpos = bot.get_pos()
                rquat = bot.get_quat()  # wxyz in Genesis
                rlin_w = bot.get_vel()
                rang_w = bot.get_ang()
                rlin_b = quat_rotate_inverse(rquat, rlin_w)
                rang_b = quat_rotate_inverse(rquat, rang_w)
                pg = quat_rotate_inverse(rquat, g_vec)
                jp = bot.get_dofs_position(dof_idx)
                jv = bot.get_dofs_velocity(dof_idx)
                # Flat plane height scan = root_z
                hscan = torch.clamp(rpos[:, 2:3].expand(-1, 12), -1.0, 1.0)
                obs = torch.cat([rang_b * 0.25, pg, cmd, jp - def_j.unsqueeze(0), jv * 0.05, last_a, hscan], dim=-1)
                act = torch.clamp(actor(obs), -4.0, 4.0)
                a_exec = prev_a if ood else act
                prev_a = act.clone()
                last_a = act.clone()

                if ood and st > 0 and st % 60 == 0:
                    # External lateral/forward impulse via velocity kick
                    cur_v = bot.get_dofs_velocity()
                    cur_v[:, 0:2] += (torch.rand((N, 2), device=dev) - 0.5) * 1.0
                    bot.set_dofs_velocity(cur_v)

                for _ in range(4):
                    jp_s = bot.get_dofs_position(dof_idx)
                    jv_s = bot.get_dofs_velocity(dof_idx)
                    q_des = def_j.unsqueeze(0) + a_exec * scale_t.unsqueeze(0)
                    tau = torch.clamp(kp_t * (q_des - jp_s) - kd_t * jv_s, -eff_t, eff_t)
                    bot.control_dofs_force(tau, dof_idx)
                    scene.step()

                rpos2 = bot.get_pos()
                pg2 = quat_rotate_inverse(bot.get_quat(), g_vec)
                rlin_b2 = quat_rotate_inverse(bot.get_quat(), bot.get_vel())
                still_ok = (pg2[:, 2] <= -0.4) & (rpos2[:, 2] >= 0.14)
                alive_mask = alive_mask & still_ok
                alive_steps += alive_mask.float()
                vel_sq_sum += torch.where(alive_mask, (rlin_b2[:, 0] - 0.75) ** 2 + rlin_b2[:, 1] ** 2, torch.zeros_like(vel_sq_sum))

            cp_res[mode_name] = {
                "alive_pct": round(100.0 * float(alive_steps.mean().item()) / num_steps, 1),
                "vel_rmse": round(float(torch.sqrt((vel_sq_sum / alive_steps.clamp(min=1.0)).mean()).item()), 3),
            }
        results[cp.stem] = cp_res
        print(f"  [Judge Genesis-1.4.5] {cp.stem}: {cp_res}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Block C3: L2 Meta Anti-Forgetting Leave-One-Out vs Strong Terrain-Level Curriculum
# ---------------------------------------------------------------------------

class TerrainLevelCurriculumWrapper:
    """Strong IsaacLab-style per-env Terrain-Level Curriculum baseline on HumaLabMetaEnv.

    Each env maintains an integer stair height level L in {0, 1, 2, 3}. On reset:
      - If forward progress > 0.60 -> level up (capped at 3)
      - If forward progress < 0.18 -> level down (floored at 0)
      - Keeps 10% random-level replay floor (standard IsaacLab terrain curriculum practice).
    """

    def __init__(self, env: Any) -> None:
        self.env = env
        self.levels = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        # Pre-index recipes grouped by stair height level (0..3)
        hs = env.cat_h_t.cpu().numpy()
        uniq_h = sorted(set(round(float(x), 3) for x in hs))
        self.level_recipes = [
            torch.tensor([i for i, h in enumerate(hs) if abs(float(h) - uh) < 1e-3], dtype=torch.long, device=env.device)
            for uh in uniq_h
        ]
        # Patch _sample_recipe_ids on env cleanly
        self._orig_sample = env._sample_recipe_ids
        self._last_x = torch.zeros(env.num_envs, device=env.device)

        # True per-world curriculum: sample each env i from its OWN level self.levels[i] (P0-N11)
        def _curriculum_sample(n: int) -> torch.Tensor:
            if n == env.num_envs:
                lv_vec = self.levels
            else:
                lv_vec = self.levels[:n]
            out = torch.zeros(n, dtype=torch.long, device=env.device)
            for lv, pool_ids in enumerate(self.level_recipes):
                m = lv_vec == lv
                if m.any():
                    out[m] = pool_ids[torch.randint(0, pool_ids.numel(), (int(m.sum().item()),), device=env.device)]
            return out

        env._sample_recipe_ids = _curriculum_sample
        orig_reset_with_recipes = env.pool.reset_with_recipes

        def _wrapped_step(actions: torch.Tensor):
            # Step physics & reward WITHOUT auto-resetting yet, update per-world levels from TRUE terminal x,
            # then let env._sample_recipe_ids draw conditioned on the updated per-world levels (P0-N11)!
            env.pool.step_actions(actions)
            env.pool.step_count += 1
            _, _, slip = env.pool.compute_obs()
            rew, term, trunc, valid = env.pool.compute_reward_and_done(actions, slip)
            term_x = env.pool.qpos[:, 0].clone()
            env.pool.commit_step_history(actions)
            nobs, ncobs, _ = env.pool.compute_obs()

            done = term | trunc
            if done.any():
                up = done & (term_x > 1.8)
                down = done & (term_x < 0.45)
                self.levels = torch.clamp(self.levels + up.long() - down.long(), 0, len(self.level_recipes) - 1)
                rand_m = done & (torch.rand(env.num_envs, device=env.device) < 0.10)
                if rand_m.any():
                    self.levels[rand_m] = torch.randint(
                        0, len(self.level_recipes), (int(rand_m.sum().item()),), device=env.device
                    )
                new_rids = env._sample_recipe_ids(env.num_envs)
                env.active_recipe_ids.copy_(torch.where(done, new_rids, env.active_recipe_ids))
                orig_reset_with_recipes(
                    done,
                    env.cat_h_t[new_rids],
                    env.cat_d_t[new_rids],
                    env.cat_p_t[new_rids],
                    env.cat_mu_t[new_rids],
                    add_noise=True,
                )
                reset_obs, reset_cobs, _ = env.pool.compute_obs()
                obs_out = torch.where(done.unsqueeze(-1), reset_obs, nobs)
                cobs_out = torch.where(done.unsqueeze(-1), reset_cobs, ncobs)
            else:
                obs_out, cobs_out = nobs, ncobs

            extras = {
                "final_obs": nobs.clone(),
                "final_critic_obs": ncobs.clone(),
                "final_obs_mask": done.clone(),
                "next_critic_obs": ncobs.clone(),
                "critic_obs": cobs_out,
                "step_valid_mask": valid,
                "recipe_ids": env.active_recipe_ids.clone(),
            }
            return obs_out, rew, term, trunc, extras

        env.step = _wrapped_step


def run_c3_meta_curriculum(seeds: List[int], num_iters: int = 300) -> Dict[str, Any]:
    from rsl_rl.runners import OnPolicyRunner
    from humalab.envs.meta_env import HumaLabMetaEnv, build_g1_holdout_suites, precompile_g1_assets
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv

    precompiled = precompile_g1_assets(device="cuda:0")
    id_suite, hard_suite = build_g1_holdout_suites(seed=2026)
    flat_suite = [(0.00, 0.32, 0.001, 0.95)] * 32

    # Single-variable clean ablations (NoAnchor changes ONLY uniform_mix_alpha, keeping kl_budget=0.18! Section 3)
    arms = [
        ("Uniform", dict(mode="uniform")),
        ("Terrain_Curriculum", dict(mode="uniform", use_terrain_curr=True)),
        ("Meta_v14_Full", dict(mode="meta", uniform_mix_alpha=0.50, kl_budget=0.18, use_bootstrap=False)),
        ("Meta_v14_NoAnchor", dict(mode="meta", uniform_mix_alpha=1.00, kl_budget=0.18, use_bootstrap=False)),
        ("Meta_v14_LooseKL", dict(mode="meta", uniform_mix_alpha=0.50, kl_budget=0.55, use_bootstrap=False)),
        ("Meta_v14_WithBootstrap", dict(mode="meta", uniform_mix_alpha=0.50, kl_budget=0.18, use_bootstrap=True)),
    ]

    results: Dict[str, Any] = {}
    for arm_name, arm_kw in arms:
        results[arm_name] = {}
        for seed in seeds:
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(seed)
            np.random.seed(seed)

            kw = dict(arm_kw)
            use_tc = kw.pop("use_terrain_curr", False)
            env = HumaLabMetaEnv(
                num_envs=1024,
                meta_update_interval=25,
                first_meta_iter=25,
                device="cuda:0",
                precompiled_assets=precompiled,
                **kw,
            )
            if use_tc:
                TerrainLevelCurriculumWrapper(env)

            vec_env = HumaLabRslRlVecEnv(env, num_steps_per_env=24)
            runner = OnPolicyRunner(vec_env, _make_rsl_cfg(24, num_iters, seed=seed), log_dir=None, device="cuda:0")
            if kw["mode"] == "meta":
                vec_env.attach_rsl_rl_runner(runner)

            curve = []
            t0 = time.perf_counter()
            eval_step = 50
            for done_it in range(0, num_iters, eval_step):
                runner.learn(num_learning_iterations=eval_step, init_at_random_ep_len=(done_it == 0))
                cur_it = done_it + eval_step
                pol_fn, _ = _extract_rsl_policy(runner, vec_env)
                epol = lambda o, c: pol_fn(o)
                ev_f = env.evaluate_suite(epol, flat_suite)
                ev_i = env.evaluate_suite(epol, id_suite)
                ev_h = env.evaluate_suite(epol, hard_suite)
                curve.append(
                    {
                        "iter": cur_it,
                        "wall_s": round(time.perf_counter() - t0, 2),
                        "flat": ev_f,
                        "id": ev_i,
                        "hard": ev_h,
                    }
                )
            wall_s = time.perf_counter() - t0
            flat_rets = [c["flat"]["mean_return"] for c in curve]
            id_rets = [c["id"]["mean_return"] for c in curve]
            hard_rets = [c["hard"]["mean_return"] for c in curve]
            # Forgetting (Backward Transfer drop): max peak before final minus final
            peak_flat = max(flat_rets)
            forgetting_flat = max(0.0, peak_flat - flat_rets[-1])
            min_mid_flat = min(flat_rets[1:]) if len(flat_rets) > 1 else flat_rets[0]

            results[arm_name][f"seed_{seed}"] = {
                "wall_s": round(wall_s, 2),
                "e2e_fps": round((num_iters * 24 * 1024) / wall_s, 1),
                "id_auc": round(float(np.mean(id_rets)), 2),
                "hard_auc": round(float(np.mean(hard_rets)), 2),
                "flat_peak": round(peak_flat, 1),
                "flat_min_after_50": round(min_mid_flat, 1),
                "flat_forgetting": round(forgetting_flat, 1),
                "final_flat": curve[-1]["flat"],
                "final_id": curve[-1]["id"],
                "final_hard": curve[-1]["hard"],
                "curve": curve,
            }
            print(
                f"[C3 {arm_name} s={seed}] {wall_s:.1f}s | ID_AUC={np.mean(id_rets):.1f} HARD_AUC={np.mean(hard_rets):.1f} "
                f"| FLAT_fin={curve[-1]['flat']['mean_return']:.1f}({curve[-1]['flat']['success_rate']:.0f}%) "
                f"forgetting={forgetting_flat:.1f}",
                flush=True,
            )
            del env, vec_env, runner
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["c1_train", "c1_judge_cpu", "c1_judge_genesis", "c3_meta_curriculum"], required=True)
    p.add_argument("--tag", default="humalab_mjw41")
    p.add_argument("--seeds", default="42,1024,2026")
    p.add_argument("--wall-budget-s", type=float, default=120.0)
    p.add_argument("--num-iters", type=int, default=300)
    p.add_argument("--out-dir", default="/media/casbot/data/humalab_bench/exp_paper/blockC")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.mode == "c1_train":
        res = run_c1_go1_train(args.tag, seeds, args.wall_budget_s, out_dir)
        (out_dir / f"c1_train_{args.tag}.json").write_text(json.dumps(res, indent=2))
    elif args.mode == "c1_judge_cpu":
        res = run_c1_dual_judge_eval(out_dir)
        (out_dir / "c1_judge_cpu_mj41.json").write_text(json.dumps(res, indent=2))
    elif args.mode == "c1_judge_genesis":
        res = run_c1_genesis_judge_eval(out_dir)
        (out_dir / "c1_judge_genesis.json").write_text(json.dumps(res, indent=2))
    elif args.mode == "c3_meta_curriculum":
        res = run_c3_meta_curriculum(seeds, num_iters=args.num_iters)
        (out_dir / "c3_meta_vs_curriculum.json").write_text(json.dumps(res, indent=2))
    print(f"DONE {args.mode} ({args.tag})", flush=True)


if __name__ == "__main__":
    main()
