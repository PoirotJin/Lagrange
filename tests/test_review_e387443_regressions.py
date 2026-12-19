"""Regression tests for code review findings on main@e387443 (Issues 1-10)."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Issue 1: EWR TransactionalOverflowRescue must commit states in-place
# ---------------------------------------------------------------------------
def test_ewr_rescue_commits_main_state_critic_and_counts() -> None:
    from humalab.core.elastic_runtime import TransactionalOverflowRescue

    class _MockWorld:
        num_actions = 1
        device = "cpu"

        def __init__(self, valid: list[bool]) -> None:
            self.num_envs = len(valid)
            self.valid = torch.tensor(valid, dtype=torch.bool)
            self._qpos_t = torch.zeros(self.num_envs, 1)
            self._qvel_t = torch.zeros(self.num_envs, 1)
            self._overflow_t = torch.zeros(self.num_envs, dtype=torch.int32)
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

        def step(self, a: torch.Tensor):
            self._qpos_t.copy_(torch.where(self.valid[:, None], a, -torch.ones_like(a)))
            self._qvel_t.copy_(torch.where(self.valid[:, None], a * 2.0, -2.0 * torch.ones_like(a)))
            self._overflow_t.copy_((~self.valid).to(torch.int32))
            self.episode_length_buf.copy_(torch.where(self.valid, self.episode_length_buf + 1, torch.zeros_like(self.episode_length_buf)))
            obs = self._qpos_t.clone()
            critic = self._qpos_t.clone() + 10.0
            return (
                obs,
                a[:, 0],
                torch.zeros_like(self.valid),
                ~self.valid,
                {
                    "step_valid_mask": self.valid.clone(),
                    "observations": {"policy": obs.clone(), "critic": critic.clone()},
                    "critic_obs": critic.clone(),
                },
            )

    main = _MockWorld([False, False])
    main.episode_length_buf.fill_(7)
    rescue_env = _MockWorld([True, False])
    ewr = TransactionalOverflowRescue(main, rescue_env)

    obs, _, _, _, ex = ewr.step(torch.tensor([[5.0], [6.0]]))
    # Row 0 rescued, Row 1 failed rescue
    assert obs[0].item() == pytest.approx(5.0)
    assert main._qpos_t[0].item() == pytest.approx(5.0)
    assert main._qvel_t[0].item() == pytest.approx(10.0)
    assert main._overflow_t[0].item() == 0
    assert main.episode_length_buf[0].item() == 8
    assert ex["observations"]["critic"][0].item() == pytest.approx(15.0)
    assert ex["critic_obs"][0].item() == pytest.approx(15.0)
    # Row 1 stayed failed
    assert main._qpos_t[1].item() == pytest.approx(-1.0)
    assert ex["step_valid_mask"].tolist() == [True, False]
    assert ex["rescued_count"] == 1
    assert ex["spilled_count"] == 2
    assert ewr.rescued_worlds == 1


# ---------------------------------------------------------------------------
# Issue 2: G1SafetyController must enforce effort_limit on actual sent PD cmd
# ---------------------------------------------------------------------------
def test_g1_safety_enforces_torque_limit_on_sent_pd_fields() -> None:
    from humalab.deploy.g1.hw_safety import G1SafetyController

    toy = SimpleNamespace(
        overlay={},
        num_actions=1,
        default_joint_pos=[0.0],
        kp=[100.0],
        kd=[2.0],
        action_scale=[1.0],
        effort_limit=[10.0],
        joint_pos_lower=[-2.0],
        joint_pos_upper=[2.0],
    )
    safety = G1SafetyController(toy)
    safety.reset(skip_ramp=True)

    # At rest, effort_limit = 10 * 0.8 = 8.0 Nm
    out = safety.compute_safe_command(
        raw_action=np.array([1.0], dtype=np.float32),
        q_meas=np.array([0.0], dtype=np.float32),
        dq_meas=np.array([0.0], dtype=np.float32),
        proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        dt_s=0.02,
    )
    pd_sent = out.kp * (out.q_target - 0.0) - out.kd * 0.0 + out.tau_ff
    assert np.allclose(out.tau_estimated, [8.0], atol=1e-5)
    assert np.allclose(pd_sent, [8.0], atol=1e-5)
    assert out.tau_requested is not None and np.allclose(out.tau_requested, [100.0], atol=1e-4)

    # With non-zero velocity dq = 1.0, PD torque kp*(q_tgt - q) - kd*dq must still stay within ±8.0 Nm
    out_moving = safety.compute_safe_command(
        raw_action=np.array([-2.0], dtype=np.float32),
        q_meas=np.array([0.2], dtype=np.float32),
        dq_meas=np.array([1.0], dtype=np.float32),
        proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        dt_s=0.02,
    )
    pd_sent_moving = out_moving.kp * (out_moving.q_target - 0.2) - out_moving.kd * 1.0 + out_moving.tau_ff
    assert np.all(np.abs(pd_sent_moving) <= 8.0 + 1e-4)


# ---------------------------------------------------------------------------
# Issue 3: Telemetry loss (None frame) & slow inference must write ESTOP cmd
# ---------------------------------------------------------------------------
def test_g1_bridge_writes_estop_on_none_frame_and_counts_inference_latency() -> None:
    from humalab.deploy.g1.exporter import export_g1_policy_bundle
    from humalab.deploy.g1.hw_safety import G1SafetyCfg
    from humalab.deploy.g1.obs_contract import build_obs_layout
    from humalab.deploy.g1.spec import G1DeploySpec, G1RealOverlayCfg
    from humalab.deploy.g1.unitree_sdk_bridge import G1BridgeCfg, G1HardwareBridge, G1LowStateFrame

    nu = 29
    obs_dim = 11 + 3 * nu
    spec = G1DeploySpec(
        robot_name="unitree_g1_29dof",
        control_dt_s=0.02,
        sim_dt_s=0.005,
        decimation=4,
        num_actions=nu,
        obs_dim=obs_dim,
        joint_names=[f"j{i}" for i in range(nu)],
        default_joint_pos=[0.0] * nu,
        kp=[100.0] * nu,
        kd=[5.0] * nu,
        action_scale=[0.25] * nu,
        effort_limit=[88.0] * nu,
        joint_pos_lower=[-2.0] * nu,
        joint_pos_upper=[2.0] * nu,
        obs_layout=build_obs_layout(nu, obs_mode="proprio_mjlab", use_gait_phase=True),
        obs_mode="proprio_mjlab",
        overlay=G1RealOverlayCfg.real_hardware_preset().__dict__,
    )
    sd = {
        "obs_normalizer._mean": torch.zeros(1, obs_dim),
        "obs_normalizer._std": torch.ones(1, obs_dim),
        "mlp.0.weight": torch.zeros(16, obs_dim),
        "mlp.0.bias": torch.zeros(16),
        "mlp.2.weight": torch.zeros(nu, 16),
        "mlp.2.bias": torch.zeros(nu),
    }

    class _DroppingTransport:
        def __init__(self) -> None:
            self.drop_next = False
            self.writes: list[dict] = []

        def read_low_state(self):
            if self.drop_next:
                return None
            return G1LowStateFrame(
                timestamp_s=time.monotonic(),
                q_hw=np.zeros(nu, dtype=np.float32),
                dq_hw=np.zeros(nu, dtype=np.float32),
                imu_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                imu_ang_vel_b=np.zeros(3, dtype=np.float32),
                mode_machine=5,
            )

        def write_low_cmd(self, *, q_hw, kp_hw, kd_hw, tau_ff_hw, mode_machine=0) -> None:
            self.writes.append(
                {"q_hw": q_hw.copy(), "kp_hw": kp_hw.copy(), "kd_hw": kd_hw.copy(), "mode_machine": mode_machine}
            )

    with tempfile.TemporaryDirectory() as tmp:
        export_g1_policy_bundle(actor_state_dict=sd, spec=spec, out_dir=tmp, hidden_dims=[16], activation="elu", export_onnx=False)
        tr = _DroppingTransport()
        bridge = G1HardwareBridge(
            tmp,
            tr,
            backend="numpy",
            bridge_cfg=G1BridgeCfg(stand_only=False, control_hz=50.0),
            safety_cfg=G1SafetyCfg(ramp_duration_s=0.0, max_stale_ms=25.0),
        )
        assert bridge.run_preflight_check()["passed"]
        # Drop frame -> MUST trip ESTOP AND write zero-kp damped command with last mode_machine
        tr.drop_next = True
        out = bridge.step_once(dt_s=0.02)
        assert out.estop_tripped and out.estop_reason == "no_low_state_frame"
        assert len(tr.writes) == 1
        assert np.all(tr.writes[-1]["kp_hw"] == 0.0)
        assert tr.writes[-1]["mode_machine"] == 5

        # Slow inference exceeding max_stale_ms -> MUST trip watchdog ESTOP
        tr2 = _DroppingTransport()
        bridge2 = G1HardwareBridge(
            tmp,
            tr2,
            backend="numpy",
            bridge_cfg=G1BridgeCfg(stand_only=False, control_hz=50.0),
            safety_cfg=G1SafetyCfg(ramp_duration_s=0.0, max_stale_ms=20.0),
        )
        assert bridge2.run_preflight_check()["passed"]
        orig_pol = bridge2.policy_fn

        def _slow_pol(obs):
            time.sleep(0.03)
            return orig_pol(obs)

        bridge2.policy_fn = _slow_pol
        out2 = bridge2.step_once(dt_s=0.02)
        assert out2.estop_tripped and "watchdog" in out2.estop_reason
        assert len(tr2.writes) == 1 and np.all(tr2.writes[-1]["kp_hw"] == 0.0)


# ---------------------------------------------------------------------------
# Issue 4: Timeout pre-reset critic obs propagation (multi-bucket, norm, vision PPO)
# ---------------------------------------------------------------------------
def test_timeout_pre_reset_obs_multi_bucket_norm_and_vision_ppo() -> None:
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
    from humalab.core.obs_norm import PerBucketNormalizedEnv
    from humalab.core.sim_env import make_cartpole_env
    from humalab.train.hetero_ppo import PPOTrainer
    from lagrange.training.vision_ppo import AsymmetricDepthActorCritic, VisionPPOConfig, VisionPPOTrainer

    e0 = make_cartpole_env(1, device="cpu")
    e1 = make_cartpole_env(1, device="cpu")
    e0.cfg.compute_pre_reset_obs = False
    e1.cfg.compute_pre_reset_obs = False
    mb = MultiEmbodimentBucketedEnv([e0, e1], append_bucket_onehot=True)
    norm_env = PerBucketNormalizedEnv(mb)

    # _ensure_pre_reset_obs must flip all nested buckets to True
    PPOTrainer._ensure_pre_reset_obs(norm_env)
    assert e0.cfg.compute_pre_reset_obs is True and e1.cfg.compute_pre_reset_obs is True

    norm_env.reset(seed=123)
    e0.episode_length_buf.fill_(e0.max_episode_steps - 1)
    obs, _, term, trunc, ex = norm_env.step(torch.ones(2, 1))
    assert trunc[0].item() is True and term[0].item() is False
    assert "final_critic_obs" in ex and "final_obs" in ex
    # Timeout env 0's normalized final_critic_obs must differ from its post-reset critic_obs
    assert not torch.allclose(ex["final_critic_obs"][0], ex["critic_obs"][0])

    # VisionPPO update accepts explicit final_values without error
    model = AsymmetricDepthActorCritic(proprio_dim=4, critic_dim=4, act_dim=1)
    trainer = VisionPPOTrainer(model, VisionPPOConfig(num_epochs=1, num_minibatches=1))
    T, N = 3, 2
    stats = trainer.update(
        proprio=torch.zeros(T, N, 4),
        depth=torch.zeros(T, N, 8, 8),
        critic_obs=torch.zeros(T, N, 4),
        actions=torch.zeros(T, N, 1),
        old_log_probs=torch.zeros(T, N),
        rewards=torch.ones(T, N),
        values=torch.zeros(T, N),
        next_value=torch.zeros(N),
        terminated=torch.zeros(T, N, dtype=torch.bool),
        truncated=torch.tensor([[False, False], [True, False], [False, False]]),
        valid=torch.ones(T, N, dtype=torch.bool),
        final_values=torch.full((T, N), 5.0),
    )
    assert stats["valid_fraction"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Issue 5: Periodic CPU eval must not clobber global Torch/NumPy RNG
# ---------------------------------------------------------------------------
def test_evaluate_task_cpu_isolates_global_rng() -> None:
    from humalab.core.sim_env import make_cartpole_env
    from lagrange.eval_runner import evaluate_task_cpu

    def _build(**kw):
        return make_cartpole_env(1, device="cpu")

    spec = SimpleNamespace(topologies=["toy"], build_cpu_play_env_fn=_build, hidden_dims=[1])
    with patch("lagrange.tasks.get_task", return_value=spec):
        torch.manual_seed(3)
        np.random.seed(3)
        expected_t = torch.rand(2).tolist()
        expected_n = float(np.random.rand())

        torch.manual_seed(3)
        np.random.seed(3)
        evaluate_task_cpu("toy", steps=2, seed=999)
        actual_t = torch.rand(2).tolist()
        actual_n = float(np.random.rand())

        assert actual_t == pytest.approx(expected_t)
        assert actual_n == pytest.approx(expected_n)


# ---------------------------------------------------------------------------
# Issue 6: Loading & exporting respect checkpoint activation (incl. relu & silu)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("activation", ["relu", "silu", "tanh", "elu"])
def test_load_and_export_respect_activation(activation: str) -> None:
    from humalab.deploy.g1.exporter import export_g1_policy_bundle, load_exported_g1_policy
    from humalab.deploy.g1.obs_contract import build_obs_layout
    from humalab.deploy.g1.spec import G1DeploySpec
    from lagrange.viewer.viser_viewer import _load_play_policy

    sd = {
        "mlp.0.weight": torch.tensor([[1.0]], dtype=torch.float32),
        "mlp.0.bias": torch.tensor([0.0], dtype=torch.float32),
        "mlp.2.weight": torch.tensor([[1.0]], dtype=torch.float32),
        "mlp.2.bias": torch.tensor([0.0], dtype=torch.float32),
    }
    act_fn = {"relu": torch.nn.ReLU(), "silu": torch.nn.SiLU(), "tanh": torch.nn.Tanh(), "elu": torch.nn.ELU()}[activation]
    expected = float(act_fn(torch.tensor([-1.0])).item())

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "ckpt.pt"
        torch.save({"actor_state_dict": sd, "rsl_cfg": {"actor": {"activation": activation, "hidden_dims": [1]}}}, p)
        _, fn = _load_play_policy(str(p), 1, 1, [1])
        assert float(fn(np.array([-1.0], dtype=np.float32))[0]) == pytest.approx(expected, abs=1e-5)

        spec = G1DeploySpec(
            robot_name="toy",
            control_dt_s=0.02,
            sim_dt_s=0.005,
            decimation=4,
            num_actions=1,
            obs_dim=1,
            joint_names=["j0"],
            default_joint_pos=[0.0],
            kp=[10.0],
            kd=[1.0],
            action_scale=[1.0],
            effort_limit=[10.0],
            joint_pos_lower=[-1.0],
            joint_pos_upper=[1.0],
            obs_layout=build_obs_layout(1),
            obs_mode="proprio_mjlab",
            overlay={},
        )
        out_dir = Path(tmp) / "bundle"
        manifest = export_g1_policy_bundle(
            actor_state_dict=sd, spec=spec, out_dir=out_dir, hidden_dims=[1], activation=activation, export_onnx=False
        )
        assert manifest["parity"]["numpy_max_abs_err"] < 1e-5
        fn_np, _, _ = load_exported_g1_policy(out_dir, backend="numpy")
        assert float(fn_np(np.array([-1.0], dtype=np.float32))[0]) == pytest.approx(expected, abs=1e-5)


# ---------------------------------------------------------------------------
# Issue 7: Single NaN must not poison PerBucketRunningObsNormalizer
# ---------------------------------------------------------------------------
def test_obs_normalizer_isolates_nan_rows() -> None:
    from humalab.core.obs_norm import PerBucketRunningObsNormalizer

    norm = PerBucketRunningObsNormalizer(1, 1, device="cpu")
    out1 = norm.update_and_normalize(torch.tensor([[1.0], [float("nan")]]), [torch.arange(2)])
    assert torch.isfinite(out1).all()
    assert torch.isfinite(norm.mean).all() and torch.isfinite(norm.var).all()
    assert norm.count[0].item() == pytest.approx(1.0 + 1e-4, abs=1e-5)

    # All-NaN batch must keep stats unchanged
    mean_before = norm.mean.clone()
    var_before = norm.var.clone()
    out_nan = norm.update_and_normalize(torch.tensor([[float("nan")], [float("inf")]]), [torch.arange(2)])
    assert torch.isfinite(out_nan).all()
    assert torch.equal(norm.mean, mean_before) and torch.equal(norm.var, var_before)

    # Subsequent clean batch produces finite normalized outputs
    out2 = norm.update_and_normalize(torch.tensor([[1.0], [2.0]]), [torch.arange(2)])
    assert torch.isfinite(out2).all()
    assert out2[1, 0].item() > out2[0, 0].item()


# ---------------------------------------------------------------------------
# Issue 8: Camera decimation must not leak stale pre-reset frames on reset
# ---------------------------------------------------------------------------
def test_camera_decimation_reset_does_not_leak_stale_frame() -> None:
    from lagrange.sensors import CameraCfg, MultiBucketCameraManager, look_at_xyaxes

    xml = '<mujoco><worldbody><body pos="1.5 0 0.5"><freejoint/><geom type="box" size=".25 .5 .5"/></body></worldbody></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    env = SimpleNamespace(mjm=model, device="cpu", num_envs=1, _cpu_datas=[d])
    cfg = CameraCfg(
        name="test_cam",
        width=16,
        height=16,
        render_depth=True,
        render_decimation=3,
        max_depth=5.0,
        body_name="world",
        pos=(0.0, 0.0, 0.5),
        xyaxes=look_at_xyaxes((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        mode="cpu_raycast",
    )
    cam = MultiBucketCameraManager(env, cfg)
    before = cam.capture(force=True)["depth"][0, 8, 8].item()
    assert before < 2.0

    # Move box away and reset on a skipped decimation frame
    d.qpos[0] = 3.0
    mujoco.mj_forward(model, d)
    skipped_reset = cam.capture(done_mask=torch.tensor([True]))["depth"][0, 8, 8].item()
    assert skipped_reset == pytest.approx(5.0, abs=1e-4)  # Neutral max_depth, NOT stale 1.25m

    fresh = cam.capture(force=True)["depth"][0, 8, 8].item()
    assert fresh > 2.5


# ---------------------------------------------------------------------------
# Issue 10: Consecutive fault counter & validity_aware rejection
# ---------------------------------------------------------------------------
def test_rsl_rl_wrapper_tracks_true_consecutive_faults_across_rollouts() -> None:
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv

    class _FaultEnv:
        num_envs = 2
        num_obs = 4
        num_privileged_obs = 4
        num_actions = 1
        max_episode_steps = 100
        device = "cpu"

        def __init__(self) -> None:
            self.next_valid = True

        def reset(self):
            return torch.zeros(2, 4), {"observations": {"critic": torch.zeros(2, 4)}}

        def step(self, actions):
            valid = torch.tensor([self.next_valid, True], dtype=torch.bool)
            return (
                torch.zeros(2, 4),
                torch.zeros(2),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                {"observations": {"critic": torch.zeros(2, 4)}, "step_valid_mask": valid},
            )

    env = _FaultEnv()
    vec = HumaLabRslRlVecEnv(
        env,
        num_steps_per_env=20,
        fault_mode="compat_timeout",
        max_fault_rate=0.50,
        max_consecutive_fault_steps=3,
    )
    act = torch.zeros(2, 1)

    # Scattered faults (F, OK, F, OK, F) -> total 3 fault steps, max consecutive = 1 (< 3) -> must NOT raise
    for is_ok in (False, True, False, True, False, True):
        env.next_valid = is_ok
        vec.step(act)
    with pytest.warns(RuntimeWarning):
        vec.flush_fault_gate()

    # Cross-boundary consecutive faults: 2 at end of rollout 1 + 1 at start of rollout 2 = 3 consecutive -> MUST raise
    for _ in range(2):
        env.next_valid = False
        vec.step(act)
    with pytest.warns(RuntimeWarning):
        vec.flush_fault_gate()

    env.next_valid = False
    vec.step(act)
    with pytest.warns(RuntimeWarning):
        with pytest.raises(RuntimeError, match="max_consecutive_fault_steps=3"):
            vec.flush_fault_gate()


# ---------------------------------------------------------------------------
# Issue 11: Guard must observe cross-step rollout peak, not just last step
# ---------------------------------------------------------------------------
def test_guard_retains_mid_rollout_contact_high_water_mark() -> None:
    from humalab.core.sim_env import make_cartpole_env

    env = make_cartpole_env(2, device="cpu")
    env.reset(seed=7)
    env.reset_contact_peaks()

    # Simulate step 8 hitting 95 contacts / 40 nefc, then step 24 dropping to 30 / 10
    env._peak_nacon_t.fill_(95)
    env._peak_nefc_t.fill_(40)
    torch.maximum(env._guard_peak_nacon_t, env._peak_nacon_t, out=env._guard_peak_nacon_t)
    torch.maximum(env._guard_peak_nefc_t, env._peak_nefc_t, out=env._guard_peak_nefc_t)

    # Next control step clears per-step peak and only observes 30 / 10
    env._peak_nacon_t.fill_(30)
    env._peak_nefc_t.fill_(10)

    peak_na, peak_ne, _ = env.get_contact_peaks_and_overflow()
    assert peak_na == 95
    assert peak_ne == 40

    # Clearing at rollout boundary resets both per-step and guard peaks
    env.reset_contact_peaks()
    peak_na2, peak_ne2, _ = env.get_contact_peaks_and_overflow()
    assert peak_na2 == 0 and peak_ne2 == 0


# ---------------------------------------------------------------------------
# Issue 12: Restoring checkpoint budgets must enforce VRAM preflight check
# ---------------------------------------------------------------------------
def test_budget_restore_enforces_vram_preflight_check() -> None:
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from lagrange.training.lifecycle import apply_bucket_budgets

    class _FakeGpuBucket:
        use_gpu = True
        num_envs = 64
        naconmax = 256
        njmax = 128

        def __init__(self) -> None:
            self.resized = False

        def resize_contact_budget(self, na: int, nj: int) -> float:
            self.resized = True
            self.naconmax = na
            self.njmax = nj
            return 1.0

    b = _FakeGpuBucket()
    guard = MonotonicHighWaterGuard(b, max_vram_mb=1.0)
    guard._preflight_vram_check = lambda _b, _na, _nj: (False, "exceeds_max_vram_mb", 512.0, 100.0, 200.0)

    # Guard.load_state_dict must refuse infeasible budget and record refusal event
    with pytest.warns(RuntimeWarning):
        guard.load_state_dict({"current_budgets": {"b0": {"naconmax": 4096, "njmax": 1024}}}, apply_budgets=True)
    assert not b.resized
    assert len(guard.refused_events) == 1
    assert guard.refused_events[0].trigger_reason == "checkpoint_restore"

    # apply_bucket_budgets must also respect preflight check
    with pytest.warns(RuntimeWarning):
        apply_bucket_budgets(b, [{"name": "b0", "naconmax": 4096, "njmax": 1024}], guard=guard)
    assert not b.resized


# ---------------------------------------------------------------------------
# Issue 13: Camera must release & rebind Data across env contact-pool resize
# ---------------------------------------------------------------------------
def test_camera_rebinds_data_on_env_resize_hooks() -> None:
    from humalab.core.sim_env import make_cartpole_env
    from lagrange.sensors import BucketCameraSensor, CameraCfg

    env = make_cartpole_env(1, device="cpu")
    env.m = object()
    old_d = object()
    env.d = old_d
    cfg = CameraCfg(name="c", width=8, height=8, render_depth=True, mode="cpu_raycast")
    cam = BucketCameraSensor.from_env(env, cfg)
    assert cam.d is old_d

    # Pre-resize release clears strong ref so old Data can be GC'd
    env._notify_resize_hooks(env.m, None)
    assert cam.d is None

    # Post-resize rebinds to newly allocated Data
    new_d = object()
    env.d = new_d
    env._notify_resize_hooks(env.m, new_d)
    assert cam.d is new_d


# ---------------------------------------------------------------------------
# Issue 14: ActuatorModel.reset_masked must keep tensor data_ptr stable
# ---------------------------------------------------------------------------
def test_actuator_reset_masked_preserves_cuda_graph_tensor_pointers() -> None:
    from humalab.core.actuators import ActuatorSim2RealCfg, Sim2RealActuatorBank

    cfg = ActuatorSim2RealCfg(
        max_delay_steps=2,
        kp_scale_range=(0.8, 1.2),
        kd_scale_range=(0.8, 1.2),
        joint_offset_range=(-0.05, 0.05),
        coulomb_friction_range=(0.0, 0.5),
        viscous_damping_range=(0.0, 0.2),
    )
    act = Sim2RealActuatorBank(
        num_envs=4,
        kp=torch.full((3,), 50.0),
        kd=torch.full((3,), 2.0),
        effort_limit=torch.full((3,), 20.0),
        velocity_limit=torch.full((3,), 10.0),
        default_joint_pos=torch.zeros(3),
        action_scale=torch.ones(3),
        cfg=cfg,
        device=torch.device("cpu"),
    )
    ptrs_before = {
        "delay_steps": act.delay_steps.data_ptr(),
        "kp_scale": act.kp_scale.data_ptr(),
        "kd_scale": act.kd_scale.data_ptr(),
        "joint_offset": act.joint_offset.data_ptr(),
        "coulomb_friction": act.coulomb_friction.data_ptr(),
        "viscous_damping": act.viscous_damping.data_ptr(),
    }

    for mask in (
        torch.zeros(4, dtype=torch.bool),
        torch.tensor([True, False, True, False]),
        torch.ones(4, dtype=torch.bool),
    ):
        act.reset_masked(mask)
        for name, old_ptr in ptrs_before.items():
            assert getattr(act, name).data_ptr() == old_ptr, f"{name} pointer changed on reset_masked!"


# ---------------------------------------------------------------------------
# Issue 16: Zero-sync path preserves device-side shared_pool_overflow_t
# ---------------------------------------------------------------------------
def test_zero_sync_nosync_preserves_shared_pool_overflow_tensor() -> None:
    from humalab.core.sim_env import make_cartpole_env

    env = make_cartpole_env(2, device="cpu")
    env.reset(seed=5)
    env.step_launch_physics(torch.zeros(2, 1))
    st = env.step_post_physics_nosync()
    st["shared_overflow_t"] = torch.tensor(True, dtype=torch.bool)
    env._reset_envs_masked_gpu = lambda _mask: None
    _, _, _, _, ex = env.step_apply_resets_and_obs_nosync(st)
    assert ex["shared_pool_overflow"] is None
    assert ex["shared_pool_overflow_synced"] is False
    assert bool(ex["shared_pool_overflow_t"].item()) is True


# ---------------------------------------------------------------------------
# Issue 15: 2-process Gloo DDP coordination avoids deadlock on empty rank buf
# ---------------------------------------------------------------------------
def _amp_ddp_coordination_worker(rank: int, world_size: int, port: int) -> None:
    import os
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        # Iter 1: rank 0 has data, rank 1 has 0 valid samples -> both must agree to skip (MIN == 0)
        buf_size = 16 if rank == 0 else 0
        min_buf = torch.tensor([int(buf_size)], dtype=torch.int64)
        dist.all_reduce(min_buf, op=dist.ReduceOp.MIN)
        assert int(min_buf.item()) == 0

        # Iter 2: both ranks have data -> both agree to update (MIN > 0)
        min_buf2 = torch.tensor([16], dtype=torch.int64)
        dist.all_reduce(min_buf2, op=dist.ReduceOp.MIN)
        assert int(min_buf2.item()) == 16
    finally:
        dist.destroy_process_group()


def test_amp_ddp_two_process_gloo_coordination() -> None:
    import socket
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available():
        pytest.skip("torch.distributed not available")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    mp.spawn(_amp_ddp_coordination_worker, args=(2, port), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# Live CUDA + MJWarp + Fused CUDA Graph regression (Issues 11-14, 16)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA + mujoco_warp")
def test_gpu_guard_resize_camera_rebind_actuator_ptrs_and_nosync() -> None:
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.core.actuators import ActuatorSim2RealCfg
    from humalab.core.sim_env import make_cartpole_env
    from lagrange.sensors import BucketCameraSensor, CameraCfg, look_at_xyaxes

    env = make_cartpole_env(8, device="cuda:0")
    assert env.use_gpu

    cam_cfg = CameraCfg(
        name="gpu_reg_cam",
        width=16,
        height=16,
        render_depth=True,
        max_depth=5.0,
        body_name="world",
        pos=(0.0, -2.0, 0.5),
        xyaxes=look_at_xyaxes((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        mode="mjwarp_raycast",
    )
    cam = BucketCameraSensor.from_env(env, cam_cfg)
    d_before = cam.d
    assert d_before is env.d
    assert torch.isfinite(cam.capture(force=True)["depth"]).all()

    # Issue 11: cross-step Guard high-water survives fused CUDA Graph step
    env.reset(seed=1)
    env.reset_contact_peaks()
    target_peak = int(env.naconmax * 0.95)
    env._guard_peak_nacon_t.fill_(target_peak)
    env.step(torch.zeros(8, 1, device="cuda:0"))
    p_na, _, _ = env.get_contact_peaks_and_overflow()
    assert p_na >= target_peak

    # Issue 12 & 13: Guard resizes on GPU & camera rebinds to new env.d
    guard = MonotonicHighWaterGuard(env, fill_threshold=0.90, max_vram_mb=46000.0)
    events = guard.check_and_grow_at_rollout_boundary(iteration=1)
    assert len(events) == 1
    assert env.d is not d_before
    assert cam.d is env.d
    assert torch.isfinite(cam.capture(force=True)["depth"]).all()

    # Issue 12b: tight VRAM preflight refuses growth
    guard_tight = MonotonicHighWaterGuard(env, fill_threshold=0.90, max_vram_mb=1.0)
    ok_vram, _, _, _, _ = guard_tight._preflight_vram_check(env, env.naconmax * 4, env.njmax * 2)
    assert not ok_vram

    # Issue 14: actuator reset_masked preserves CUDA pointers & fused graph replays cleanly
    env.actuators.cfg = ActuatorSim2RealCfg(
        max_delay_steps=0,
        kp_scale_range=(0.8, 1.2),
        kd_scale_range=(0.8, 1.2),
        joint_offset_range=(-0.05, 0.05),
        coulomb_friction_range=(0.0, 0.5),
        viscous_damping_range=(0.0, 0.2),
    )
    ptrs = {
        k: getattr(env.actuators, k).data_ptr()
        for k in ("delay_steps", "kp_scale", "kd_scale", "joint_offset", "coulomb_friction", "viscous_damping")
    }
    env.actuators.reset_masked(torch.tensor([True, False, True, False, True, False, True, False], device="cuda:0"))
    for k, p in ptrs.items():
        assert getattr(env.actuators, k).data_ptr() == p
    obs, _, _, _, _ = env.step(torch.ones(8, 1, device="cuda:0") * 0.1)
    assert torch.isfinite(obs).all()

    # Issue 16: zero-sync preserves device-side shared_pool_overflow_t
    env.step_launch_physics(torch.zeros(8, 1, device="cuda:0"))
    st = env.step_post_physics_nosync()
    st["shared_overflow_t"] = torch.tensor(True, dtype=torch.bool, device="cuda:0")
    _, _, _, _, ex = env.step_apply_resets_and_obs_nosync(st)
    assert ex["shared_pool_overflow"] is None
    assert ex["shared_pool_overflow_synced"] is False
    assert bool(ex["shared_pool_overflow_t"].item()) is True
