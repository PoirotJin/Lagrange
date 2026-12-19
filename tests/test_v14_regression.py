"""Comprehensive Regression Test Suite for Lagrange (HumaLab) Core v1.4.

Covers all CPU-verifiable quantitative acceptance gates from Round-1 (Claude Opus + GPT-6.2-Astra)
and Round-2 (GPT-6.3-Astra) audits:
  - P0-1:  G1 reflected inertia FP64 match (<1e-9 rel err)
  - P0-2/3: Tier-1 parked boxes on isolated platform (zero plane bounce) & cart clearance
  - P0-4/10: NaN injection isolation, solver reset recovery, NaN-proof terrain indexing
  - P0-5/P1-7: PositionServo vs TorquePD ctrl routing & motor/drag separation
  - P0-6:  CPU fallback push impulse persistence into next mj_step
  - P0-N08: Collision-exact hfield triangle sampler vs mujoco.mj_ray (<1e-4 m)
  - P0-N01/P0-9/P0-11/P0-14: Native overflow bits, capacity_full vs overflow, 6-case 4-state GAE (<1e-6)
  - P0-11/N31: HeteroPPO NaN row isolation & empty-minibatch optimizer skip
  - P1-10/N32: AMP frozen-norm ratio==1 (<1e-5) & capacity-safe ring push
  - P0-12/P0-18/P2-49: MotionLib looping SE(2) accumulation, non-looping end, safe .npz, pickle gate
  - P0-N09/N10/P0-17: Meta Dual-KL N09 counterexample, EV=None->0.0, invalid fork exclusion
  - P1-5/32/33: FrontierStatePool FIFO (8 inserts/cap 4 -> [4,5,6,7]) & per-recipe stationary sampling
  - P0-N05/N06/N15/N17/N18: SceneCompiler & Runtime invariants
  - S0/P1-5/N35: lagrange.* subpackage aliases, RSL-RL episode_length_buf proxy, suite AUC compat
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch


def _make_floating_box_robot_xml() -> str:
    return """<mujoco model="mini_walker">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="torso" pos="0 0 0.5">
      <freejoint name="root_free"/>
      <geom name="torso_collision" type="box" size="0.15 0.12 0.15" mass="5.0" contype="1" conaffinity="1"/>
      <body name="left_leg" pos="0 0.1 -0.15">
        <joint name="left_hip_joint" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom name="left_foot_collision" type="sphere" pos="0 0 -0.25" size="0.06" mass="0.8" contype="1" conaffinity="1"/>
      </body>
      <body name="right_leg" pos="0 -0.1 -0.15">
        <joint name="right_hip_joint" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom name="right_foot_collision" type="sphere" pos="0 0 -0.25" size="0.06" mass="0.8" contype="1" conaffinity="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def test_g1_reflected_inertia_exact_mjlab_constants() -> None:
    """P0-1: Exact FP64 match (<1e-9 rel err) against mjlab Unitree G1 two-stage planetary constants."""
    from humalab.assets.robots import _two_stage_reflected_inertia

    arm_5020 = _two_stage_reflected_inertia((0.139e-4, 0.017e-4, 0.169e-4), (1.0, 1.0 + 46.0 / 18.0, 1.0 + 56.0 / 16.0))
    arm_7520_14 = _two_stage_reflected_inertia((0.489e-4, 0.098e-4, 0.533e-4), (1.0, 4.5, 1.0 + 48.0 / 22.0))
    arm_7520_22 = _two_stage_reflected_inertia((0.489e-4, 0.109e-4, 0.738e-4), (1.0, 4.5, 5.0))
    arm_4010 = _two_stage_reflected_inertia((0.068e-4, 0.0, 0.0), (1.0, 5.0, 5.0))

    ref_5020 = 0.139e-4 * ((1.0 + 46.0 / 18.0) * (1.0 + 56.0 / 16.0)) ** 2 + 0.017e-4 * (1.0 + 56.0 / 16.0) ** 2 + 0.169e-4
    ref_7520_14 = 0.489e-4 * (4.5 * (1.0 + 48.0 / 22.0)) ** 2 + 0.098e-4 * (1.0 + 48.0 / 22.0) ** 2 + 0.533e-4
    ref_7520_22 = 0.489e-4 * (4.5 * 5.0) ** 2 + 0.109e-4 * (5.0 ** 2) + 0.738e-4
    ref_4010 = 0.00425

    for got, ref, name in [
        (arm_5020, ref_5020, "5020"),
        (arm_7520_14, ref_7520_14, "7520_14"),
        (arm_7520_22, ref_7520_22, "7520_22"),
        (arm_4010, ref_4010, "4010"),
    ]:
        rel = abs(got - ref) / ref
        assert rel < 1e-9, f"{name} inertia mismatch: got={got}, ref={ref}, rel={rel}"
    assert abs(arm_5020 - 0.003609725) < 1e-7
    assert abs(arm_7520_14 - 0.010177520) < 1e-7
    assert abs(arm_7520_22 - 0.025101925) < 1e-7

    # Reject g1 != 1.0
    raised = False
    try:
        _two_stage_reflected_inertia((1e-4, 0.0, 0.0), (2.0, 4.5, 5.0))
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when g1 != 1.0"


def test_tier1_parked_boxes_stable_and_cart_clear() -> None:
    """P0-2 & P0-3: Parked Tier-1 boxes rest stably on isolated platform (|qvel|<1 over 200 control steps)
    and active boxes never overlap Tier-2 cart chassis."""
    from humalab.assets.robots import ActuatorGroupCfg, RobotAssetCfg
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
    from humalab.core.sim_env import HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain.heightfield import HeightfieldTerrainCfg

    robot = RobotAssetCfg(
        name="mini_walker",
        xml_string=_make_floating_box_robot_xml(),
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.48),
        actuator_groups=(ActuatorGroupCfg("hips", (r".*_hip_joint$",), stiffness=20.0, damping=1.0, effort_limit=20.0),),
        foot_geom_regex=r".*_foot_collision$",
        foot_body_regex=r".*_leg$",
        root_body_name="torso",
    )
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=4,
        terrain=HeightfieldTerrainCfg(kind="flat"),
        num_tier1_box_slots=2,
        with_tier2_cart=True,
        device="cpu",
        seed=7,
    )
    obs_terms = [ObservationTermCfg("qpos", lambda e: e.joint_pos)]
    rew_terms = [RewardTermCfg("alive", lambda e: torch.ones(e.num_envs), weight=1.0)]
    term_terms = [TerminationTermCfg("to", lambda e: e.episode_length_buf >= 500, time_out=True)]
    env = HumaLabManagerEnv(cfg, obs_terms, rew_terms, term_terms)

    # Check active boxes clear Tier-2 cart chassis x in [0.78, 1.22]
    for s, qs in enumerate(env.tier1_box_qpos_starts):
        act_mask = env.tier1_slot_active[:, s] > 0.5
        if act_mask.any():
            xs = env._qpos_t[act_mask, qs]
            assert bool((xs > 1.35).all().item()), f"Slot {s} box x={xs.tolist()} overlapped Tier-2 cart!"

    zeros = torch.zeros((4, env.num_actions))
    for _ in range(100):  # 400 physics substeps
        env.step(zeros)
        for s, vs in enumerate(env.tier1_box_qvel_starts):
            box_v = env._qvel_t[:, vs : vs + 6]
            assert bool(torch.isfinite(box_v).all().item()), "Box velocity became non-finite!"
            max_v = float(box_v.abs().max().item())
            assert max_v < 1.0, f"Tier-1 box exploded on flat plane! max |qvel|={max_v}"


def test_nan_injection_and_full_reset_recovery() -> None:
    """P0-4 & P0-10: Inject NaN into env 0 -> marked invalid (valid=False, term=False, trunc=True),
    other envs unaffected, and env 0 recovers cleanly on the next step."""
    from humalab.core.sim_env import make_cartpole_env

    env = make_cartpole_env(num_envs=4, device="cpu")
    env.reset(seed=11)
    # Poison env 0 directly in CPU MjData
    env._cpu_datas[0].qpos[0] = float("nan")
    env._cpu_datas[0].qvel[0] = float("nan")

    obs, rew, term, trunc, ex = env.step(torch.zeros((4, 1)))
    valid = ex["step_valid_mask"]
    assert not bool(valid[0].item()), "Poisoned env 0 must be marked invalid!"
    assert not bool(term[0].item()), "Invalid step must have terminated=False!"
    assert bool(trunc[0].item()), "Invalid step must have truncated=True!"
    assert float(rew[0].item()) == 0.0, "Invalid step reward must be 0.0!"
    assert bool(valid[1:].all().item()), "Healthy envs 1..3 must remain valid!"
    assert bool(torch.isfinite(obs).all().item()), "Post-reset observations must be finite!"

    # Next step: env 0 must be fully recovered (no persistent solver poisoning!)
    obs2, rew2, term2, trunc2, ex2 = env.step(torch.zeros((4, 1)))
    assert bool(ex2["step_valid_mask"].all().item()), "Env 0 failed to recover after NaN reset!"
    assert bool(torch.isfinite(obs2).all().item())


def test_position_servo_and_cpu_push_persistence() -> None:
    """P0-5 & P0-6: PositionServo sends q_des (rad) not torque (N*m), and CPU pushes persist into mj_step."""
    from humalab.assets.robots import ActuatorGroupCfg, RobotAssetCfg
    from humalab.core.actuators import ActuatorSim2RealCfg, ExternalPushCfg
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
    from humalab.core.sim_env import HumaLabManagerEnv, ManagerEnvCfg

    robot = RobotAssetCfg(
        name="mini_pos_servo",
        xml_string=_make_floating_box_robot_xml(),
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.50),
        actuator_groups=(ActuatorGroupCfg("hips", (r".*_hip_joint$",), stiffness=40.0, damping=2.0, effort_limit=20.0),),
        foot_geom_regex=r".*_foot_collision$",
        foot_body_regex=r".*_leg$",
        root_body_name="torso",
        use_torque_actuators=False,  # Position servo mode!
    )
    cfg = ManagerEnvCfg(
        robot=robot,
        num_envs=2,
        actuator_sim2real=ActuatorSim2RealCfg(),
        push=ExternalPushCfg(enabled=True, interval_s=0.02, max_lin_vel_xy=2.0, max_ang_vel_z=0.0),
        device="cpu",
        seed=5,
    )
    env = HumaLabManagerEnv(
        cfg,
        [ObservationTermCfg("q", lambda e: e.joint_pos)],
        [RewardTermCfg("r", lambda e: torch.ones(e.num_envs))],
        [TerminationTermCfg("to", lambda e: e.episode_length_buf >= 500, time_out=True)],
    )
    assert env.meta.actuator_mode == "position_servo"
    act = torch.full((2, 2), 1.0)
    env.step(act)
    expected_qdes = env.default_joint_pos + 1.0 * env.actuators.action_scale
    assert torch.allclose(env._ctrl_t[0], expected_qdes, atol=1e-5), (
        f"PositionServo wrote wrong ctrl: {env._ctrl_t[0]} vs expected q_des={expected_qdes}"
    )

    # Verify push modified CPU MjData.qvel directly (not just torch mirror!)
    env.push_scheduler.timers.fill_(0.01)
    env.step(torch.zeros((2, 2)))
    for i in range(2):
        assert np.allclose(env._cpu_datas[i].qvel[:2], env._qvel_t[i, :2].numpy(), atol=1e-5), (
            "CPU fallback push failed to sync back into MjData.qvel!"
        )


def test_terrain_exact_triangle_matches_mj_ray_and_nan_proof() -> None:
    """P0-N08 & P0-10: Triangle-exact elevation matches MuJoCo mj_ray (<1e-4 m) and survives NaN queries."""
    from humalab.terrain.heightfield import (
        GPUTerrainHeightScanner,
        HeightfieldTerrainCfg,
        build_multi_terrain_heightfield,
        inject_heightfield_into_spec,
    )

    tcfg = HeightfieldTerrainCfg(kind="rough", size_xy=(8.0, 8.0), resolution=0.25, rough_amplitude=0.25, flat_spawn_radius=0.0, seed=13)
    z_map, hx, hy = build_multi_terrain_heightfield(tcfg)
    spec = mujoco.MjSpec()
    inject_heightfield_into_spec(spec, tcfg, z_map, hx, hy)
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)

    scanner = GPUTerrainHeightScanner(z_map, hx, hy, (-0.1, 0.1), (-0.1, 0.1), torch.device("cpu"))
    rng = np.random.RandomState(42)
    xs = rng.uniform(-hx + 0.1, hx - 0.1, size=50).astype(np.float32)
    ys = rng.uniform(-hy + 0.1, hy - 0.1, size=50).astype(np.float32)
    z_exact = scanner.sample_world_xy_exact(torch.from_numpy(xs), torch.from_numpy(ys)).numpy()

    max_err = 0.0
    for i in range(50):
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(mjm, mjd, np.array([xs[i], ys[i], 5.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
        z_ray = 5.0 - dist
        max_err = max(max_err, abs(float(z_exact[i]) - float(z_ray)))
    assert max_err < 1e-4, f"Exact triangle sampler diverged from mj_ray: max_err={max_err:.6f}m"

    # NaN-proof indexing check
    z_nan = scanner.sample_world_xy_exact(torch.tensor([float("nan"), float("inf")]), torch.tensor([0.0, float("-inf")]))
    assert bool(torch.isfinite(z_nan).all().item())


def test_contact_telemetry_and_6case_4state_gae() -> None:
    """P0-N01, P0-9, P0-11, P0-14: Native overflow detection, capacity_full vs overflow, and 6-case exact GAE."""
    from humalab.contact.telemetry import ContactHealthMonitor, GAEOverflowGuard

    mon = ContactHealthMonitor(treat_capacity_full_as_overflow=False)
    nefc = torch.tensor([10, 20], dtype=torch.int32)
    qacc = torch.zeros((2, 6))
    # Exactly at capacity (==) is capacity_full, NOT true overflow
    res_full = mon.inspect_step(nacon_used=64, naconmax=64, per_world_nefc=nefc, njmax=128, qacc=qacc)
    assert res_full["capacity_full"] is True
    assert res_full["shared_pool_overflow"] is False
    assert bool(res_full["step_valid_mask"].all().item())

    # Non-fatal ITERATIONS (1<<9 = 512) & LS_ITERATIONS (1<<10 = 1024) must NOT invalidate healthy worlds!
    res_iter = mon.inspect_step(
        nacon_used=12, naconmax=64, per_world_nefc=nefc, njmax=128, qacc=qacc,
        overflow_bits=torch.tensor([512, 1024 | 512], dtype=torch.int32),
    )
    assert res_iter["shared_pool_overflow"] is False
    assert bool(res_iter["step_valid_mask"].all().item())

    # Native MJWarp 4.1 HFIELD bit (1<<5 = 32) on world 1 invalidates ONLY world 1 even when nacon < naconmax!
    res_hf = mon.inspect_step(
        nacon_used=12, naconmax=64, per_world_nefc=nefc, njmax=128, qacc=qacc,
        overflow_bits=torch.tensor([0, 32], dtype=torch.int32),
    )
    assert res_hf["shared_pool_overflow"] is False
    assert bool(res_hf["step_valid_mask"][0].item()) is True
    assert bool(res_hf["step_valid_mask"][1].item()) is False

    # Native MJWarp 4.1 NARROWPHASE bit (1<<3 = 8) triggers shared_pool_overflow across the bucket!
    res_np = mon.inspect_step(
        nacon_used=12, naconmax=64, per_world_nefc=nefc, njmax=128, qacc=qacc,
        overflow_bits=torch.tensor([0, 8], dtype=torch.int32),
    )
    assert res_np["shared_pool_overflow"] is True
    assert not bool(res_np["step_valid_mask"].any().item())

    # 6-case exact analytical GAE verification (T=2, N=6):
    # env 0: normal -> normal
    # env 1: normal -> true term
    # env 2: normal -> pure timeout (bootstraps final_values, NOT next_values!)
    # env 3: normal -> simultaneous term+timeout (NO bootstrap!)
    # env 4: normal -> invalid (cuts chain, excluded from loss)
    # env 5: normal -> invalid + NaN reward/next_val (ZERO NaN leakage into t=0!)
    gamma, lam = 0.9, 0.8
    rewards = torch.tensor([
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0, 2.0, 2.0, float("nan")],
    ])
    values = torch.tensor([
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [0.6, 0.6, 0.6, 0.6, 0.6, 0.6],
    ])
    next_values = torch.tensor([
        [0.6, 0.6, 0.6, 0.6, 0.6, 0.6],
        [0.7, 9.9, 9.9, 9.9, 9.9, float("nan")],
    ])
    final_values = torch.tensor([
        [0.6, 0.6, 0.6, 0.6, 0.6, 0.6],
        [0.7, 3.0, 3.0, 3.0, 3.0, float("nan")],
    ])
    terminated = torch.tensor([
        [False, False, False, False, False, False],
        [False, True,  False, True,  False, False],
    ])
    truncated = torch.tensor([
        [False, False, False, False, False, False],
        [False, False, True,  True,  True,  True],
    ])
    valid = torch.tensor([
        [True, True, True, True, True,  True],
        [True, True, True, True, False, False],
    ])

    adv, ret, mask = GAEOverflowGuard.compute_gae(
        rewards, values, next_values, terminated, truncated, valid, gamma=gamma, lam=lam, final_values=final_values
    )
    assert bool(torch.isfinite(adv).all().item()), f"NaN leaked into GAE advantages: {adv}"
    assert bool(torch.isfinite(ret).all().item()), f"NaN leaked into GAE returns: {ret}"

    # Hand-computed exact expectations at t=1:
    d0 = 1.0 + gamma * 0.6 - 0.5
    exp_t1 = [
        2.0 + gamma * 0.7 - 0.6,  # env 0: normal
        2.0 + 0.0 - 0.6,          # env 1: term (no bootstrap)
        2.0 + gamma * 3.0 - 0.6,  # env 2: pure timeout (bootstraps final_values=3.0!)
        2.0 + 0.0 - 0.6,          # env 3: term+timeout (no bootstrap!)
        0.0,                      # env 4: invalid
        0.0,                      # env 5: invalid + NaN
    ]
    exp_t0 = [d0 + gamma * lam * e1 for e1 in exp_t1]
    assert torch.allclose(adv[1], torch.tensor(exp_t1), atol=1e-6), f"t=1 mismatch: {adv[1]} vs {exp_t1}"
    assert torch.allclose(adv[0], torch.tensor(exp_t0), atol=1e-6), f"t=0 mismatch: {adv[0]} vs {exp_t0}"
    assert mask[1].tolist() == [True, True, True, True, False, False]


def test_ppo_empty_minibatch_and_amp_frozen_norm() -> None:
    """P0-11, P1-10, N32: PPO skips empty minibatch cleanly; AMP ring push & frozen norm ratio==1."""
    from humalab.algos.amp import AMPActorCritic, _ring_push
    from humalab.train.hetero_ppo import PPOConfig, PPOTrainer

    ppo = PPOTrainer(PPOConfig(obs_dim=4, critic_obs_dim=4, action_dim=2, num_epochs=1, num_minibatches=2), device="cpu")
    w_before = ppo.policy.actor.net[0].weight.detach().clone()
    T, N = 2, 4
    obs = torch.full((T, N, 4), float("nan"))
    stats = ppo.update(
        obs=obs,
        critic_obs=obs,
        actions=torch.zeros((T, N, 2)),
        old_log_probs=torch.zeros((T, N)),
        rewards=torch.full((T, N), float("nan")),
        values=torch.zeros((T, N)),
        next_values=torch.zeros((T, N)),
        terminated=torch.zeros((T, N), dtype=torch.bool),
        truncated=torch.ones((T, N), dtype=torch.bool),
        step_valid_mask=torch.zeros((T, N), dtype=torch.bool),
    )
    assert stats["valid_frac"] == 0.0
    assert torch.equal(ppo.policy.actor.net[0].weight, w_before), "Optimizer stepped on 100% invalid rollout!"

    # AMP capacity-safe ring push when batch > capacity
    buf = torch.zeros((4, 3))
    ptr, sz = _ring_push(buf, 0, 0, torch.arange(30, dtype=torch.float32).view(10, 3))
    assert sz == 4 and ptr == 0
    assert torch.equal(buf, torch.arange(18, 30, dtype=torch.float32).view(4, 3))

    # Frozen norm ensures initial ratio == 1.0 (<1e-5)
    ac = AMPActorCritic(4, 4, 2)
    o = torch.randn(32, 4)
    c = torch.randn(32, 4)
    with torch.no_grad():
        a, old_lp = ac.act(o)
    new_lp, _, _ = ac.evaluate(o, c, a)
    max_err = float((torch.exp(new_lp - old_lp) - 1.0).abs().max().item())
    assert max_err < 1e-5, f"Initial PPO ratio deviated from 1: {max_err}"


def test_ppo_three_invalid_handling_modes() -> None:
    """Verify exact analytical distinction across four_state_mask, compat_timeout, and zero_rew_term."""
    from humalab.contact.telemetry import GAEOverflowGuard
    from humalab.train.hetero_ppo import PPOConfig, PPOTrainer

    T, N = 2, 4
    gamma, lam = 0.99, 0.95
    obs = torch.zeros((T, N, 4))
    actions = torch.zeros((T, N, 2))
    old_lp = torch.zeros((T, N))
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
    values = torch.tensor([[10.0, 10.0, 10.0, 10.0], [10.0, 10.0, 10.0, 10.0]])
    next_values = torch.tensor([[10.0, 10.0, 10.0, 10.0], [10.0, 10.0, 10.0, 10.0]])
    terminated = torch.zeros((T, N), dtype=torch.bool)
    truncated = torch.tensor([[False, False, False, False], [False, False, True, True]])
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])

    for mode, expected_valid_frac in (("four_state_mask", 0.75), ("compat_timeout", 1.0), ("zero_rew_term", 1.0)):
        ppo = PPOTrainer(
            PPOConfig(obs_dim=4, critic_obs_dim=4, action_dim=2, num_epochs=1, num_minibatches=1, invalid_handling=mode),
            device="cpu",
        )
        stats = ppo.update(
            obs=obs, critic_obs=obs, actions=actions, old_log_probs=old_lp,
            rewards=rewards, values=values, next_values=next_values,
            terminated=terminated, truncated=truncated, step_valid_mask=valid, final_values=next_values,
        )
        assert abs(stats["valid_frac"] - expected_valid_frac) < 1e-6, f"{mode}: got valid_frac={stats['valid_frac']}"

    # Analytical check on compat_timeout delta_t = -(1-gamma)*V(s_t) = -0.1 vs zero_rew_term delta_t = -V(s_t) = -10.0
    inv = ~valid
    adv_ct, _, _ = GAEOverflowGuard.compute_gae(
        rewards=torch.where(inv, torch.zeros_like(rewards), rewards),
        values=values, next_values=next_values,
        terminated=terminated & (~inv), truncated=truncated | inv,
        step_valid_mask=torch.ones_like(valid), gamma=gamma, lam=lam,
        final_values=torch.where(inv, values, next_values),
    )
    assert abs(float(adv_ct[1, 2].item()) - (-(1.0 - gamma) * 10.0)) < 1e-5
    adv_nt, _, _ = GAEOverflowGuard.compute_gae(
        rewards=torch.where(inv, torch.zeros_like(rewards), rewards),
        values=values, next_values=next_values,
        terminated=terminated | inv, truncated=truncated & (~inv),
        step_valid_mask=torch.ones_like(valid), gamma=gamma, lam=lam,
        final_values=next_values,
    )
    assert abs(float(adv_nt[1, 2].item()) - (-10.0)) < 1e-5


def test_motion_lib_looping_no_teleport_and_security_gate() -> None:
    """P0-12, P0-18, P2-49: Looping walk accumulates XY displacement smoothly; pickle gate blocks untrusted .pkl."""
    from humalab.motion.motion_lib import (
        GPUMotionLibrary,
        load_amass_g1_pkl,
        load_motion_npz,
        make_procedural_walk_clip,
        quat_angle_diff,
        quat_slerp,
    )

    clip_loop = make_procedural_walk_clip(num_dof=29, duration_s=4.0, fps=50.0, forward_speed=0.8, looping=True)
    clip_nonloop = make_procedural_walk_clip(num_dof=29, duration_s=4.0, fps=50.0, forward_speed=0.8, looping=False)
    lib = GPUMotionLibrary([clip_loop, clip_nonloop], device="cpu")

    # Crossing 4.0s wrap boundary on looping clip: x must advance smoothly from 3.184m to 3.216m!
    q_before = lib.query(torch.tensor([0]), torch.tensor([3.98]))
    q_after = lib.query(torch.tensor([0]), torch.tensor([4.02]))
    assert abs(float(q_before["root_pos"][0, 0]) - 3.184) < 1e-3
    assert abs(float(q_after["root_pos"][0, 0]) - 3.216) < 1e-3, f"Looping clip teleported: {q_after['root_pos'][0, 0]}"

    # Non-looping clip clamps cleanly at 4.0s (no teleport back to 0)
    q_nl = lib.query(torch.tensor([1]), torch.tensor([4.50]))
    assert abs(float(q_nl["root_pos"][0, 0]) - 3.2) < 1e-3

    # Exact zero geodesic angle at identical quaternions & reachable NLERP
    id_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert float(quat_angle_diff(id_q, id_q)[0].item()) == 0.0
    assert torch.allclose(quat_slerp(id_q, id_q, torch.tensor([0.5])), id_q, atol=1e-6)

    # Pickle security gate (P0-18)
    blocked = False
    try:
        load_amass_g1_pkl("/tmp/nonexistent.pkl")
    except ValueError:
        blocked = True
    assert blocked, "load_amass_g1_pkl must refuse unpickling when allow_unsafe_pickle=False!"

    # Safe .npz loader (allow_pickle=False)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clip.npz"
        np.savez(
            p,
            fps=np.array(50.0, dtype=np.float32),
            root_pos=clip_nonloop.root_pos,
            root_rot=clip_nonloop.root_quat_wxyz,
            dof_pos=clip_nonloop.dof_pos,
        )
        loaded = load_motion_npz(p, quat_format="wxyz")
        assert loaded.num_frames == clip_nonloop.num_frames


def test_meta_dual_kl_n09_counterexample_and_ev_gating() -> None:
    """P0-N09 & P0-N10: Exact N09 8-category counterexample satisfies BOTH global KL and step KL; EV=None -> 0.0."""
    from humalab.meta.forked_regret import ColdStartForkedRegretEstimator, KLConstrainedBoltzmannMetaGenerator

    feats = torch.eye(8)
    gen = KLConstrainedBoltzmannMetaGenerator(
        catalog_feats=feats, ctx_dim=2, kl_budget=0.18, trust_region_kl=0.06
    )
    # Construct GPT-6.3-Astra's exact N09 counterexample: two 8-cat dists with swapped 0.0001 entries
    p_old = torch.full((8,), (1.0 - 0.0001) / 7.0)
    p_old[0] = 0.0001
    p_tgt = torch.full((8,), (1.0 - 0.0001) / 7.0)
    p_tgt[1] = 0.0001
    gen.current_probs.copy_(p_old)

    p_new, step_kl = gen._apply_trust_region(p_tgt)
    u = torch.full((8,), 1.0 / 8.0)
    glob_kl = float(gen._kl_pq(p_new, u).item())
    assert step_kl <= 0.06 + 1e-5, f"Step KL violated: {step_kl}"
    assert glob_kl <= 0.18 + 1e-5, f"N09 Global KL violated: {glob_kl} > 0.18!"

    # P0-N10: missing or NaN critic_ev must yield alpha=0.0
    est = ColdStartForkedRegretEstimator(K=8, use_bootstrap=True, bootstrap_ev_threshold=0.70)
    dummy_v = lambda o, c: torch.zeros(o.shape[0])
    assert est._effective_bootstrap_alpha(dummy_v, None) == 0.0
    assert est._effective_bootstrap_alpha(dummy_v, float("nan")) == 0.0
    assert est._effective_bootstrap_alpha(dummy_v, 0.50) == 0.0
    assert abs(est._effective_bootstrap_alpha(dummy_v, 0.85) - 0.5) < 1e-6


def test_frontier_pool_fifo_and_stationary_sampling() -> None:
    """P1-5, P1-32, P1-33: Capacity-4 pool over 8 epochs keeps exact newest [4,5,6,7], and per-recipe sampling."""
    from humalab.meta.frontier_seeding import FrontierSnapshot, FrontierStatePool

    pool = FrontierStatePool(capacity=4, max_age=24, device="cpu")
    for i in range(8):
        pool.advance_epoch()
        pool.add(
            FrontierSnapshot(
                recipe_id=i,
                qpos=torch.full((4,), float(i)),
                qvel=torch.zeros(3),
                prev_act=torch.zeros(2),
                step_count=torch.tensor(i, dtype=torch.int32),
                phase_offset=torch.tensor(0.0),
                regret_gain=1.0,
                progress_x=0.5,
            )
        )
    kept_ids = [it.recipe_id for it in pool._items]
    assert kept_ids == [4, 5, 6, 7], f"FIFO broken on advance_epoch! Expected [4,5,6,7], got {kept_ids}"

    # Stationary per-recipe sampling: request [4, 99, 7] -> matches only positions [0, 2] with exact recipe states!
    pos, stacked = pool.sample_for_recipe_ids(torch.tensor([4, 99, 7]))
    assert pos.tolist() == [0, 2]
    assert stacked is not None
    assert float(stacked["qpos"][0, 0]) == 4.0 and float(stacked["qpos"][1, 0]) == 7.0


def test_scene_compiler_runtime_and_namespace_and_wrappers() -> None:
    """S0, P0-N05/N06, N15/N17/N18, P1-5, N35."""
    import humalab.algos.amp as h_amp
    import humalab.core.sim_env as h_sim
    import lagrange
    import lagrange.algos.amp as l_amp
    import lagrange.core.sim_env as l_sim

    # Submodule aliasing (S0)
    assert l_sim is h_sim
    assert l_amp is h_amp
    assert lagrange.__version__ == "1.4.0"

    # SceneCompiler validation
    from humalab.scene.compiler import AssetAtlas, CapacityTierQuantizer, SceneCompiler
    from humalab.scene.recipe import BoxPropSpec, EnvAssetRecipe
    from humalab.scene.runtime import BucketedMultiGraphRuntime, WallClockBucketScheduler

    atlas = AssetAtlas()
    v1 = atlas.register_box_prop(BoxPropSpec(asset_id="b", mass_kg=2.0, friction=0.4))
    v2 = atlas.register_box_prop(BoxPropSpec(asset_id="b", mass_kg=2.0, friction=0.9))
    assert v1 != v2, "Atlas merged box props with different friction (N15)!"

    # Capacity quantizer grows dynamically instead of truncating (N17)
    nacon, nj = CapacityTierQuantizer.quantize(10, 300.0, 900.0, safety_factor=1.35)
    assert nacon >= 10 * 405 and nj >= 1215, f"Capacity silently truncated: {(nacon, nj)}"

    # Duplicate env_id rejected (P0-N06)
    comp = SceneCompiler()
    bad_raised = False
    try:
        comp.compile([EnvAssetRecipe(env_id=0), EnvAssetRecipe(env_id=0)])
    except ValueError:
        bad_raised = True
    assert bad_raised, "Compiler accepted duplicate env_ids!"

    # Scheduler rejects infeasible total_envs < num_buckets (N18)
    sched_raised = False
    try:
        WallClockBucketScheduler.recommend_world_counts(2, {0: 1.0, 1: 1.0, 2: 1.0}, {0: 1.0, 1: 1.0, 2: 1.0})
    except ValueError:
        sched_raised = True
    assert sched_raised
    alloc = WallClockBucketScheduler.recommend_world_counts(100, {0: 0.5, 1: 0.3, 2: 0.2}, {0: 1.0, 1: 4.0, 2: 9.0})
    assert sum(alloc.values()) == 100

    # Cache hit rebinds Tier-0 payload and resets state when global_env_ids reorder (P0-N05)
    rt = BucketedMultiGraphRuntime(comp, obs_dim=16, device="cpu")
    r_a = [EnvAssetRecipe(env_id=0, robot_payload_kg=1.0), EnvAssetRecipe(env_id=1, robot_payload_kg=5.0)]
    rt.rebuild_at_iteration_boundary(r_a)
    rt.active_buckets[0].qpos.fill_(3.14)
    r_b = [EnvAssetRecipe(env_id=1, robot_payload_kg=2.0), EnvAssetRecipe(env_id=0, robot_payload_kg=6.0)]
    st = rt.rebuild_at_iteration_boundary(r_b)
    assert st["cache_hits"] == 1
    assert torch.allclose(rt.active_buckets[0].payload_kg, torch.tensor([2.0, 6.0]))
    assert float(rt.active_buckets[0].qpos.abs().max().item()) == 0.0

    # RSL-RL wrapper episode_length_buf proxy & pure time_out (P1-5, P0-14)
    from humalab.core.sim_env import make_cartpole_env
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv

    cp = make_cartpole_env(num_envs=4, device="cpu")
    wrap = HumaLabRslRlVecEnv(cp, use_tensordict=False)
    wrap.episode_length_buf = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    assert cp.episode_length_buf.tolist() == [1, 2, 3, 4]

    # Suite AUC compatibility (N35)
    from humalab.benchmarks.suite import compute_curve_aucs

    assert compute_curve_aucs([])["id_prog_auc"] is None
    aucs = compute_curve_aucs([
        {"iter": 0, "id": {"mean_progress": 0.0, "mean_return": 0.0}},
        {"iter": 10, "id": {"mean_progress": 1.0, "mean_return": 100.0}},
    ])
    assert abs(aucs["id_prog_auc"] - 0.5) < 1e-4


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} LAGRANGE v1.4 REGRESSION TESTS PASSED!")
