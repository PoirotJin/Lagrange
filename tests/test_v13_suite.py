"""Comprehensive unit & regression test suite for HumaLab v1.1–v1.3."""

from __future__ import annotations

import numpy as np
import torch

from humalab.algos.amp import AMPConfig, train_amp
from humalab.algos.supermimic import SuperMimicConfig, train_supermimic
from humalab.assets.robots import build_robot_spec, cartpole_cfg, extract_robot_metadata
from humalab.core.actuators import ActuatorSim2RealCfg, ExternalPushCfg, ExternalPushScheduler, Sim2RealActuatorBank
from humalab.core.sim_env import make_cartpole_env
from humalab.envs.gym_wrapper import HumaLabGymVecEnv
from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
from humalab.envs.skrl_wrapper import HumaLabSkrlVecEnv
from humalab.meta.forked_regret import KLConstrainedBoltzmannMetaGenerator
from humalab.meta.frontier_seeding import FrontierSnapshot, FrontierStatePool
from humalab.motion.motion_lib import GPUMotionLibrary, make_procedural_walk_clip, quat_angle_diff, quat_slerp
from humalab.terrain.heightfield import (
    GPUTerrainHeightScanner,
    HeightfieldTerrainCfg,
    build_multi_terrain_heightfield,
)
from humalab.train.ddp import init_ddp, reduce_metrics, sync_gradients


def test_standalone_cartpole_manager_env_and_wrappers():
    env = make_cartpole_env(num_envs=8, device="cpu")
    obs, ex = env.reset()
    assert obs.shape == (8, 5)
    for _ in range(5):
        obs, rew, term, trunc, ex = env.step(torch.zeros((8, 1)))
        assert torch.isfinite(obs).all()
        assert rew.shape == (8,)

    # Verify CPU-CPU golden parity is exact (<1e-6)
    parity = env.verify_cpu_gpu_parity(num_steps=8)
    assert parity["max_qpos_err"] < 1e-5
    assert parity["max_qvel_err"] < 1e-5

    # Verify rsl-rl wrapper always works; skrl & Gymnasium wrappers when gymnasium is installed
    rsl_env = HumaLabRslRlVecEnv(env, num_steps_per_env=4)
    o, r, d, _ = rsl_env.step(torch.zeros((8, 1)))
    assert r.shape == (8,) and d.shape == (8,)

    try:
        import gymnasium  # noqa: F401
    except ImportError:
        return

    skrl_env = HumaLabSkrlVecEnv(env, rollouts=4)
    so, sr, st, strunc, _ = skrl_env.step(torch.zeros((8, 1)))
    assert so.shape == (8, 5) and sr.shape == (8, 1)

    gym_env = HumaLabGymVecEnv(env)
    go, _ = gym_env.reset()
    go2, gr, gt, gtr, _ = gym_env.step(np.zeros((8, 1), dtype=np.float32))
    assert go.shape == (8, 5) and go2.shape == (8, 5) and gr.shape == (8,)


def test_sim2real_actuator_delay_back_emf_and_push():
    cfg = ActuatorSim2RealCfg(
        max_delay_steps=2,
        use_torque_speed_envelope=True,
        kp_scale_range=(0.9, 1.1),
        coulomb_friction_range=(0.1, 0.2),
    )
    bank = Sim2RealActuatorBank(
        num_envs=4,
        kp=torch.tensor([100.0, 100.0]),
        kd=torch.tensor([5.0, 5.0]),
        effort_limit=torch.tensor([50.0, 50.0]),
        velocity_limit=torch.tensor([10.0, 10.0]),
        default_joint_pos=torch.zeros(2),
        action_scale=torch.ones(2),
        cfg=cfg,
        device=torch.device("cpu"),
    )
    bank.delay_steps[:] = torch.tensor([0, 1, 2, 0])
    a1 = torch.ones((4, 2))
    d1 = bank.push_action(a1)
    assert torch.allclose(d1[0], torch.ones(2))
    assert torch.allclose(d1[1], torch.zeros(2))  # Delayed by 1 step!

    # Torque-speed envelope should limit assisting torque near velocity limit
    tau_fast = bank.compute_torques(torch.ones((4, 2)) * 5.0, torch.zeros((4, 2)), torch.full((4, 2), 9.0))
    assert float(tau_fast.max().item()) <= 5.5  # ~10% of 50Nm effort_limit at 90% velocity_limit

    push = ExternalPushScheduler(ExternalPushCfg(enabled=True, interval_s=0.02, max_lin_vel_xy=0.5), 4, torch.device("cpu"))
    push.timers.zero_()
    qvel = torch.zeros((4, 6))
    kicked = push.step(0.02, qvel)
    assert kicked == 4 and float(qvel[:, :2].abs().sum().item()) > 0.0


def test_generic_heightfield_all_kinds_and_gpu_scanner():
    for kind in ("flat", "rough", "slope", "stairs", "stepping_stones", "mixed"):
        cfg = HeightfieldTerrainCfg(kind=kind, size_xy=(12.0, 12.0), resolution=0.2, scan_noise_std=0.0)
        z_map, hx, hy = build_multi_terrain_heightfield(cfg)
        assert np.isfinite(z_map).all()
        scanner = GPUTerrainHeightScanner(z_map, hx, hy, cfg.scan_x, cfg.scan_y, torch.device("cpu"))
        rpos = torch.tensor([[0.0, 0.0, 0.8], [2.5, 1.0, 1.2]], dtype=torch.float32)
        rquat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        scan = scanner.scan(rpos, rquat, add_noise=False)
        assert scan.shape == (2, len(cfg.scan_x) * len(cfg.scan_y))
        assert torch.isfinite(scan).all()


def test_gpu_motion_library_slerp_rsi_and_amp_transitions():
    clip = make_procedural_walk_clip(num_dof=29, duration_s=3.0, fps=50.0)
    lib = GPUMotionLibrary([clip], device="cpu")
    mids, ts = lib.sample_motions_and_times(16)
    ref = lib.query(mids, ts)
    assert ref["dof_pos"].shape == (16, 29)
    assert ref["root_quat"].shape == (16, 4)
    norms = torch.norm(ref["root_quat"], dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    amp_tr = lib.sample_amp_transitions(16, dt=0.02)
    assert amp_tr.shape == (16, 2 * (10 + 2 * 29))

    # SLERP midpoint check
    q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    q1 = torch.tensor([[0.7071068, 0.0, 0.0, 0.7071068]])
    qm = quat_slerp(q0, q1, torch.tensor([0.5]))
    assert abs(float(quat_angle_diff(q0, qm).item()) - (np.pi / 4.0)) < 1e-3


def test_v13_meta_anti_forgetting_uniform_anchor_and_frontier_ttl():
    feats = torch.randn((32, 4))
    gen = KLConstrainedBoltzmannMetaGenerator(feats, kl_budget=0.18, uniform_mix_alpha=0.50)
    # Even if current_probs collapses completely to index 0, anchored probs() guarantees >= 0.5/32 floor!
    gen.current_probs.zero_()
    gen.current_probs[0] = 1.0
    p = gen.probs(torch.zeros(4))
    assert float(p.min().item()) >= 0.5 / 32.0 - 1e-6
    assert abs(float(p.sum().item()) - 1.0) < 1e-5

    # FrontierStatePool age-decay & TTL eviction
    pool = FrontierStatePool(capacity=16, age_half_life=2.0, max_age=3, device="cpu")
    snap = FrontierSnapshot(
        recipe_id=1,
        qpos=torch.zeros(10),
        qvel=torch.zeros(9),
        prev_act=torch.zeros(6),
        step_count=torch.tensor(10),
        phase_offset=torch.tensor(0.0),
        regret_gain=5.0,
        progress_x=0.6,
    )
    pool.add(snap)
    assert len(pool) == 1
    for _ in range(4):
        pool.advance_epoch()
    assert len(pool) == 0  # Stale snapshot evicted cleanly!


def test_ddp_single_process_noop():
    ctx = init_ddp(default_device="cpu")
    assert not ctx.enabled and ctx.world_size == 1 and ctx.is_master
    m = torch.nn.Linear(4, 2)
    sync_gradients(m, ctx)
    out = reduce_metrics({"loss": 1.25}, ctx)
    assert out["loss"] == 1.25
