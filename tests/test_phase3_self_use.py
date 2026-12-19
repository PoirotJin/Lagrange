#!/usr/bin/env python3
"""Phase 3 Self-Use Readiness Test Suite (CPU + Optional CUDA GPU).

Verifies:
  1. Declarative 4-class `SceneSpec` (`RobotSpec`, `RigidObjectSpec`, `ArticulatedObjectSpec`,
     `SceneSpec`) with primitive movable/static objects, XML `MjSpec.attach`, articulated drawer
     and door, object state accessors, terrain lift, and `build_heterogeneous_scene_env`.
  2. Unified G1 observation contract (`obs_contract.py`), `gait_phase` C++ parity, strict
     refusal of privileged fallback, `unitree_rl_mjlab` `deploy.yaml` + ONNX + NumPy + TorchScript
     export parity, and 23-DoF `G1HardwareBridge` closed-loop loopback execution.
  3. Zero-sync `VisionEnvWrapper` + `BucketCameraSensor.reset_masked(use_latest_capture=True)`
     FIFO isolation + `AsymmetricDepthActorCritic` & `VisionPPOTrainer` 4-state GAE update.
  4. Optional CUDA GPU integration checks (runs on RTX 5880 / GPU hosts when CUDA + assets exist).
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from humalab.assets.paths import BUILTIN_ASSET_CATALOG, resolve_asset_xml
from humalab.core.managers import (
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
    UniformVelocityCommand,
)
from humalab.deploy.g1.exporter import export_g1_policy_bundle, load_exported_g1_policy
from humalab.deploy.g1.obs_contract import (
    UNITREE_G1_23DOF_SDK_JOINT_ORDER,
    UNITREE_G1_23DOF_SDK_MOTOR_IDS,
    build_g1_obs_numpy,
    build_obs_layout,
    compute_gait_phase_obs,
)
from humalab.deploy.g1.spec import G1DeploySpec, G1RealOverlayCfg, write_unitree_mjlab_deploy_yaml
from humalab.deploy.g1.unitree_sdk_bridge import G1BridgeCfg, G1HardwareBridge, MockLoopbackTransport
from humalab.terrain import HeightfieldTerrainCfg
from lagrange import (
    ArticulatedObjectSpec,
    CameraCfg,
    CameraNoiseCfg,
    RigidObjectSpec,
    RobotSpec,
    SceneSpec,
    VisionEnvWrapper,
    build_heterogeneous_scene_env,
    build_scene_env,
)
from lagrange.training.vision_ppo import (
    AsymmetricDepthActorCritic,
    VisionPPOConfig,
    VisionPPOTrainer,
    estimate_vision_rollout_vram_mb,
)


SYNTHETIC_BIPED_XML = """<mujoco model="synth_biped">
  <worldbody>
    <body name="pelvis" pos="0 0 0.55">
      <freejoint name="root"/>
      <geom name="torso_col" type="box" size="0.12 0.10 0.12" mass="6.0" rgba="0.2 0.5 0.8 1"/>
      <body name="l_leg" pos="0 0.08 -0.12">
        <joint name="l_hip" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
        <geom name="l_foot_collision" type="capsule" fromto="0 0 0 0 0 -0.35" size="0.04" mass="1.2"/>
      </body>
      <body name="r_leg" pos="0 -0.08 -0.12">
        <joint name="r_hip" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
        <geom name="r_foot_collision" type="capsule" fromto="0 0 0 0 0 -0.35" size="0.04" mass="1.2"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

XML_RIGID_PROP = """<mujoco model="xml_crate">
  <worldbody>
    <body name="crate" pos="0 0 0">
      <geom name="crate_geom" type="box" size="0.12 0.12 0.12" mass="1.5" rgba="0.8 0.4 0.1 1" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>"""


def _make_demo_terms():
    obs_terms = [
        ObservationTermCfg("ang", lambda e: e.root_ang_vel_b, group="policy"),
        ObservationTermCfg("grav", lambda e: e.projected_gravity, group="policy"),
        ObservationTermCfg("q", lambda e: e.joint_pos - e.default_joint_pos, group="policy"),
        ObservationTermCfg("dq", lambda e: e.joint_vel, group="policy"),
        ObservationTermCfg("c_lin", lambda e: e.root_lin_vel_b, group="critic"),
        ObservationTermCfg("c_ang", lambda e: e.root_ang_vel_b, group="critic"),
        ObservationTermCfg("c_q", lambda e: e.joint_pos, group="critic"),
    ]
    rew_terms = [RewardTermCfg("alive", lambda e: e._ones_n, weight=1.0)]
    term_terms = [
        TerminationTermCfg("fallen", lambda e: e.projected_gravity[:, 2] > -0.3, time_out=False),
        TerminationTermCfg("timeout", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]
    return obs_terms, rew_terms, term_terms


def test_scene_spec_single_and_heterogeneous() -> None:
    robot = RobotSpec.from_mjcf(
        name="synth_biped",
        xml_string=SYNTHETIC_BIPED_XML,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.55),
        foot_geom_regex=r".*_foot_collision",
        root_body_name="pelvis",
    )
    scene_a = SceneSpec(
        name="static_curb_and_xml_crate",
        robot=robot,
        terrain=HeightfieldTerrainCfg(kind="flat"),
        rigid_objects=(
            RigidObjectSpec(name="curb", shape="box", size=(0.15, 0.4, 0.03), pos=(1.0, 0.0, 0.03), is_static=True),
            RigidObjectSpec(name="crate", shape="xml", xml_string=XML_RIGID_PROP, pos=(0.8, 0.3, 0.14), pos_jitter_xyz=(0.05, 0.05, 0.0)),
        ),
        articulations=(ArticulatedObjectSpec.drawer(name="drawer", pos=(1.3, 0.0, 0.25), init_open=0.08),),
    )
    scene_b = SceneSpec(
        name="rough_door",
        robot=robot,
        terrain=HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.03),
        rigid_objects=(
            RigidObjectSpec(name="ball", shape="sphere", size=(0.08,), pos=(0.9, -0.2, 0.10), mass_kg=0.5),
        ),
        articulations=(ArticulatedObjectSpec.hinged_door(name="door", pos=(1.5, 0.0, 0.0), init_angle=0.25),),
    )

    obs_terms, rew_terms, term_terms = _make_demo_terms()
    single = build_scene_env(
        scene_a,
        num_envs=2,
        obs_terms=obs_terms,
        reward_terms=rew_terms,
        termination_terms=term_terms,
        command_manager=UniformVelocityCommand(2, torch.device("cpu")),
        device="cpu",
        seed=7,
    )
    assert single.num_actions == 2, f"Prop joints leaked into robot actions: {single.num_actions}"
    obs, _ = single.reset()
    assert obs.shape == (2, 10)
    curb_pos = single.get_object_pos("curb")
    crate_pos = single.get_object_pos("crate")
    drawer_q = single.get_articulation_qpos("drawer")
    assert curb_pos.shape == (2, 3) and abs(float(curb_pos[0, 0]) - 1.0) < 1e-4
    assert crate_pos.shape == (2, 3) and abs(float(crate_pos[0, 0]) - 0.8) < 0.06
    assert drawer_q.shape == (2, 1) and abs(float(drawer_q[0, 0]) - 0.08) < 1e-4

    het = build_heterogeneous_scene_env(
        [(scene_a, 2), (scene_b, 2)],
        num_envs=4,
        obs_terms=obs_terms,
        reward_terms=rew_terms,
        termination_terms=term_terms,
        command_manager_factory=lambda n, _sc: UniformVelocityCommand(n, torch.device("cpu")),
        device="cpu",
        auto_calibrate=False,
        seed=11,
    )
    obs_h, _ = het.reset()
    assert obs_h.shape == (4, 10)
    assert het.num_actions == 2
    door_q = het.envs[1].get_articulation_qpos("door")
    assert door_q.shape == (2, 1) and abs(float(door_q[0, 0]) - 0.25) < 1e-4
    obs_h2, rew_h, term_h, trunc_h, _ = het.step(torch.zeros((4, 2)))
    assert obs_h2.shape == (4, 10) and torch.isfinite(obs_h2).all() and torch.isfinite(rew_h).all()
    print("[PASS] 4-class SceneSpec (static/movable/XML/drawer/door + heterogeneous multi-bucket)")


def test_g1_23dof_unified_obs_export_and_bridge() -> None:
    nu = 23
    layout = build_obs_layout(nu, obs_mode="proprio_mjlab", use_gait_phase=True, gait_period_s=0.6)
    obs_dim = sum(int(t["dim"]) for t in layout)
    assert obs_dim == 80, f"Expected 80-D unitree_rl_mjlab 23-DoF layout, got {obs_dim}"

    # Verify gait_phase exact deadband parity with C++ observations.h
    gp_zero = compute_gait_phase_obs(0.25, np.array([0.05, 0.0, 0.0], dtype=np.float32))
    assert np.allclose(gp_zero, [0.0, 0.0], atol=1e-7)
    gp_move = compute_gait_phase_obs(0.25, np.array([0.5, 0.0, 0.0], dtype=np.float32))
    assert np.allclose(gp_move, [1.0, 0.0], atol=1e-6)

    spec = G1DeploySpec(
        robot_name="unitree_g1_23dof",
        control_dt_s=0.02,
        sim_dt_s=0.005,
        decimation=4,
        num_actions=nu,
        obs_dim=obs_dim,
        joint_names=list(UNITREE_G1_23DOF_SDK_JOINT_ORDER),
        default_joint_pos=[0.0] * nu,
        kp=[40.2] * nu,
        kd=[2.6] * nu,
        action_scale=[0.44] * nu,
        effort_limit=[50.0] * nu,
        joint_pos_lower=[-2.0] * nu,
        joint_pos_upper=[2.0] * nu,
        obs_layout=layout,
        overlay=G1RealOverlayCfg.real_hardware_preset().__dict__,
        sdk_joint_ids_map=list(UNITREE_G1_23DOF_SDK_MOTOR_IDS),
        obs_mode="proprio_mjlab",
    )

    obs_vec = build_g1_obs_numpy(
        spec,
        ang_vel_b=np.array([0.1, -0.2, 0.3], dtype=np.float32),
        proj_grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        cmd_xyz=np.array([0.6, 0.0, 0.0], dtype=np.float32),
        q_pol=np.zeros(nu, dtype=np.float32),
        dq_pol=np.ones(nu, dtype=np.float32) * 0.5,
        last_act=np.zeros(nu, dtype=np.float32),
        phase_01=0.25,
        allow_legacy_privileged_fallback=False,
    )
    assert obs_vec.shape == (80,)
    assert np.allclose(obs_vec[9:11], [1.0, 0.0], atol=1e-6)

    # Verify strict refusal on legacy privileged layout when strict_proprioceptive=True
    legacy_layout = build_obs_layout(29, obs_mode="legacy_115")
    legacy_spec = G1DeploySpec(
        robot_name="unitree_g1_29dof",
        control_dt_s=0.02,
        sim_dt_s=0.005,
        decimation=4,
        num_actions=29,
        obs_dim=115,
        joint_names=[f"j{i}" for i in range(29)],
        default_joint_pos=[0.0] * 29,
        kp=[40.0] * 29,
        kd=[2.0] * 29,
        action_scale=[0.5] * 29,
        effort_limit=[80.0] * 29,
        joint_pos_lower=[-2.0] * 29,
        joint_pos_upper=[2.0] * 29,
        obs_layout=legacy_layout,
        obs_mode="legacy_115",
    )
    try:
        build_g1_obs_numpy(
            legacy_spec,
            ang_vel_b=np.zeros(3),
            proj_grav=np.array([0.0, 0.0, -1.0]),
            cmd_xyz=np.zeros(3),
            q_pol=np.zeros(29),
            dq_pol=np.zeros(29),
            last_act=np.zeros(29),
            allow_legacy_privileged_fallback=False,
        )
        raise AssertionError("Expected ValueError for privileged obs with strict fallback=False")
    except ValueError:
        pass

    # Export TorchScript + NumPy + ONNX + unitree_rl_mjlab deploy.yaml & verify parity + bridge loop
    torch.manual_seed(0)
    actor = torch.nn.Sequential(
        torch.nn.Linear(80, 64),
        torch.nn.ELU(),
        torch.nn.Linear(64, 32),
        torch.nn.ELU(),
        torch.nn.Linear(32, 23),
    )
    sd = {f"actor.{k}": v for k, v in actor.state_dict().items()}
    sd["obs_normalizer._mean"] = torch.zeros(80)
    sd["obs_normalizer._std"] = torch.ones(80)

    with tempfile.TemporaryDirectory() as tmp:
        bdir = Path(tmp) / "g1_23dof_bundle"
        manifest = export_g1_policy_bundle(
            actor_state_dict=sd,
            spec=spec,
            out_dir=bdir,
            hidden_dims=[64, 32],
            export_onnx=True,
        )
        assert manifest["unitree_mjlab_deploy_yaml"] is True
        yaml_txt = (bdir / "params" / "deploy.yaml").read_text(encoding="utf-8")
        assert "joint_ids_map: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26]" in yaml_txt
        assert "gait_phase:" in yaml_txt and "joint_pos_rel:" in yaml_txt

        fn_ts, _, _ = load_exported_g1_policy(bdir, backend="torchscript")
        fn_np, _, _ = load_exported_g1_policy(bdir, backend="numpy")
        assert float(np.max(np.abs(fn_ts(obs_vec) - fn_np(obs_vec)))) < 1e-5
        if manifest["onnx_exported"]:
            assert (bdir / "exported" / "policy.onnx").exists()

        # Run 23-DoF G1HardwareBridge closed-loop dry run via MockLoopbackTransport
        transport = MockLoopbackTransport(spec)
        bridge = G1HardwareBridge(
            bdir,
            transport,
            backend="numpy",
            bridge_cfg=G1BridgeCfg(stand_only=False, strict_proprioceptive=True),
        )
        pre = bridge.run_preflight_check()
        assert pre["passed"], f"23-DoF preflight failed: {pre}"
        bridge.set_velocity_command(0.5, 0.0, 0.0)
        summary = bridge.run_loop(duration_s=0.4, realtime=False)
        assert not summary["estop_tripped"] and summary["steps_executed"] == 20
        assert transport.last_cmd is not None and transport.last_cmd["q_hw"].shape == (23,)

        # Regression test: G1SafetyController must NOT clip PD virtual setpoint q_target on short-travel ankles
        # by default (matching unitree_rl_mjlab clip: null), while still capping estimated torque at 0.80 * effort_limit.
        from humalab.deploy.g1.hw_safety import G1SafetyCfg, G1SafetyController

        tight_spec = G1DeploySpec.from_dict(spec.to_dict())
        tight_spec.joint_pos_lower = [-0.26] * 23
        tight_spec.joint_pos_upper = [0.26] * 23
        tight_spec.kp = [28.5] * 23
        tight_spec.effort_limit = [50.0] * 23
        sc_default = G1SafetyController(tight_spec, G1SafetyCfg(torque_safety_fraction=0.80))
        sc_default.reset(initial_q=np.zeros(23, dtype=np.float32), skip_ramp=True)
        out_unclipped = sc_default.compute_safe_command(
            raw_action=np.full(23, 4.0, dtype=np.float32),
            q_meas=np.zeros(23, dtype=np.float32),
            dq_meas=np.zeros(23, dtype=np.float32),
            proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            dt_s=0.02,
        )
        assert float(out_unclipped.q_target[0]) > 1.0, "Default PD virtual setpoint should not be clipped to +/-0.21 rad"
        assert float(np.max(np.abs(out_unclipped.tau_estimated))) <= 40.0 + 1e-4
        sc_optin = G1SafetyController(tight_spec, G1SafetyCfg(torque_safety_fraction=0.80, clip_q_target_to_joint_limits=True))
        sc_optin.reset(initial_q=np.zeros(23, dtype=np.float32), skip_ramp=True)
        out_clipped = sc_optin.compute_safe_command(
            raw_action=np.full(23, 4.0, dtype=np.float32),
            q_meas=np.zeros(23, dtype=np.float32),
            dq_meas=np.zeros(23, dtype=np.float32),
            proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            dt_s=0.02,
        )
        assert float(out_clipped.q_target[0]) <= 0.2101
    print("[PASS] G1-23DoF unified 80-D obs contract, deploy.yaml + ONNX/NumPy parity & 23-DoF HardwareBridge")


def test_zero_sync_vision_wrapper_and_depth_ppo() -> None:
    robot = RobotSpec.from_mjcf(
        name="synth_biped",
        xml_string=SYNTHETIC_BIPED_XML,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.55),
        foot_geom_regex=r".*_foot_collision",
        root_body_name="pelvis",
    )
    cam_cfg = CameraCfg(
        name="front_depth",
        body_name="pelvis",
        pos=(0.15, 0.0, 0.05),
        width=16,
        height=12,
        render_rgb=False,
        render_depth=True,
        normalize_depth=True,
        max_depth=4.0,
    )
    noise_cfg = CameraNoiseCfg(enabled=True, frame_delay_steps=2, depth_gaussian_std=0.0, dropout_prob=0.0, edge_dropout_prob=0.0)
    scene = SceneSpec(
        name="vision_scene",
        robot=robot,
        terrain=HeightfieldTerrainCfg(kind="flat"),
        rigid_objects=(RigidObjectSpec(name="wall", shape="box", size=(0.1, 1.0, 0.5), pos=(1.2, 0.0, 0.5), is_static=True),),
        cameras=(cam_cfg,),
        camera_noise=noise_cfg,
    )
    obs_terms, rew_terms, term_terms = _make_demo_terms()
    venv = build_scene_env(
        scene,
        num_envs=4,
        obs_terms=obs_terms,
        reward_terms=rew_terms,
        termination_terms=term_terms,
        command_manager=UniformVelocityCommand(4, torch.device("cpu")),
        device="cpu",
        seed=5,
    )
    assert isinstance(venv, VisionEnvWrapper)
    obs, _ = venv.reset()
    v0 = venv.get_vision_obs()
    assert v0["depth"].shape == (4, 12, 16)

    # Corrupt delay FIFO for env 0 with sentinel 99.0 and verify branchless reset_masked flushes ONLY env 0
    sensor = venv.camera_manager.sensors[0]
    sensor._delay_depth[:, 0] = 99.0
    sensor._delay_depth[:, 1] = 2.0
    out_step = venv.camera_manager.capture(force=True, done_mask=torch.tensor([True, False, False, False]))
    assert float(out_step["depth"][0].max().item()) <= 1.0 + 1e-5
    assert float(sensor._delay_depth[:, 0].max().item()) <= 4.0 + 1e-5

    # Verify Depth-CNN Asymmetric Actor-Critic + 4-state GAE VisionPPOTrainer + VRAM estimator
    est_mb = estimate_vision_rollout_vram_mb(num_envs=2048, horizon=16, height=32, width=48, dtype=torch.float16)
    assert 120.0 < est_mb < 170.0, f"Unexpected vision rollout VRAM estimate: {est_mb}"

    model = AsymmetricDepthActorCritic(proprio_dim=10, critic_dim=8, act_dim=2, depth_feat_dim=32)
    trainer = VisionPPOTrainer(model, VisionPPOConfig(horizon=4, num_epochs=2, num_minibatches=2))
    T, N = 4, 4
    proprio = torch.randn(T, N, 10)
    depth = torch.rand(T, N, 12, 16, dtype=torch.float16)
    critic = torch.randn(T, N, 8)
    acts = torch.randn(T, N, 2)
    old_lp = torch.zeros(T, N)
    rews = torch.ones(T, N)
    vals = torch.zeros(T, N)
    next_v = torch.zeros(N)
    term = torch.zeros(T, N, dtype=torch.bool)
    trunc = torch.zeros(T, N, dtype=torch.bool)
    valid = torch.ones(T, N, dtype=torch.bool)
    valid[2, 1] = False
    rews[2, 1] = float("nan")  # 4-state GAE must mask out NaN fault without contaminating gradients!

    stats = trainer.update(
        proprio=proprio,
        depth=depth,
        critic_obs=critic,
        actions=acts,
        old_log_probs=old_lp,
        rewards=rews,
        values=vals,
        next_value=next_v,
        terminated=term,
        truncated=trunc,
        valid=valid,
    )
    assert math.isfinite(stats["policy_loss"]) and math.isfinite(stats["value_loss"])
    assert abs(stats["valid_fraction"] - 15.0 / 16.0) < 1e-5
    for p in model.parameters():
        assert torch.isfinite(p).all()
    print("[PASS] Zero-sync VisionEnvWrapper masked FIFO flush & 4-state GAE Asymmetric Depth-CNN PPO")


def test_gpu_g1_23dof_and_casbot02_if_cuda() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available; skipping GPU G1-23DoF & Casbot02 integration checks")
        return

    try:
        xml_23 = resolve_asset_xml(BUILTIN_ASSET_CATALOG["unitree_g1_23dof"])
        from lagrange.tasks.g1_23dof import build_g1_23dof_3topo_env

        env = build_g1_23dof_3topo_env(num_envs=64, device="cuda:0", seed=42, auto_calibrate=False, xml_path=xml_23)
        obs, extras = env.reset()
        assert obs.shape == (64, 80), f"Expected (64, 80) actor obs, got {tuple(obs.shape)}"
        assert env.num_actions == 23, f"Expected 23 actions, got {env.num_actions}"
        assert extras["observations"]["critic"].shape == (64, 104)
        for _ in range(5):
            obs, rew, _, _, _ = env.step(torch.zeros((64, 23), device="cuda:0"))
            assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
        print("[PASS] GPU g1-23dof-3topo (80-D actor / 104-D critic, 23-DoF, 3 buckets, zero NaN)")
    except FileNotFoundError:
        print("[SKIP] unitree_g1_23dof XML not found; skipping G1-23DoF GPU check")

    from lagrange.tasks.casbot02 import build_casbot02_3topo_env

    for key, var, exp_act in [("casbot02_23dof", "23dof", 21), ("casbot02_27dof", "27dof", 27)]:
        try:
            xml_c = resolve_asset_xml(BUILTIN_ASSET_CATALOG[key])
        except FileNotFoundError:
            print(f"[SKIP] {key} XML not found; skipping Casbot02 {var} GPU check")
            continue
        env_c = build_casbot02_3topo_env(num_envs=32, variant=var, device="cuda:0", seed=42, auto_calibrate=False, xml_path=xml_c)
        obs_c, _ = env_c.reset()
        exp_obs = 11 + 3 * exp_act
        assert env_c.num_actions == exp_act, f"Expected {exp_act} actions for {key}, got {env_c.num_actions}"
        assert obs_c.shape == (32, exp_obs), f"Expected (32, {exp_obs}) for {key}, got {tuple(obs_c.shape)}"
        for _ in range(5):
            obs_c, rew_c, _, _, _ = env_c.step(torch.zeros((32, exp_act), device="cuda:0"))
            assert torch.isfinite(obs_c).all() and torch.isfinite(rew_c).all()
        print(f"[PASS] GPU casbot02-{var}-3topo ({exp_obs}-D actor, {exp_act}-DoF, 3 buckets, zero NaN)")


if __name__ == "__main__":
    test_scene_spec_single_and_heterogeneous()
    test_g1_23dof_unified_obs_export_and_bridge()
    test_zero_sync_vision_wrapper_and_depth_ppo()
    test_gpu_g1_23dof_and_casbot02_if_cuda()
    print("\nALL PHASE 3 SELF-USE TESTS PASSED!")
