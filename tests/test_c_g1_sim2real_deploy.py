"""Route C Unit Tests: Unitree G1 Sim2Real Decoupled Deploy Spec, Exporter, Safety Shield & Sim2Sim."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from humalab.deploy.g1.exporter import export_g1_policy_bundle, load_exported_g1_policy
from humalab.deploy.g1.hw_safety import G1SafetyCfg, G1SafetyController, HardwareTelemetryCheck
from humalab.deploy.g1.obs_contract import build_obs_layout
from humalab.deploy.g1.spec import (
    G1DeploySpec,
    G1RealOverlayCfg,
    build_g1_deploy_spec,
    validate_real_overlay_diff,
)


def _dummy_spec(obs_dim: int = 98, nu: int = 29) -> G1DeploySpec:
    if obs_dim == 115 and nu == 29:
        layout = build_obs_layout(nu, obs_mode="legacy_115")
        mode = "legacy_115"
    else:
        use_gp = obs_dim == (11 + 3 * nu)
        layout = build_obs_layout(nu, obs_mode="proprio_mjlab", use_gait_phase=use_gp)
        mode = "proprio_mjlab"
    return G1DeploySpec(
        robot_name="unitree_g1_29dof",
        control_dt_s=0.02,
        sim_dt_s=0.005,
        decimation=4,
        num_actions=nu,
        obs_dim=obs_dim,
        joint_names=[f"joint_{i}" for i in range(nu)],
        default_joint_pos=[0.1 if i % 2 == 0 else -0.1 for i in range(nu)],
        kp=[100.0] * nu,
        kd=[5.0] * nu,
        action_scale=[0.25] * nu,
        effort_limit=[88.0] * nu,
        joint_pos_lower=[-2.0] * nu,
        joint_pos_upper=[2.0] * nu,
        obs_layout=layout,
        obs_mode=mode,
        overlay=G1RealOverlayCfg.real_hardware_preset().__dict__,
    )


def test_real_overlay_whitelist() -> None:
    paper = {"ppo_lr": 1e-3, "enable_deploy_dr": False, "action_delay_steps": 0}
    real_ok = {"ppo_lr": 1e-3, "enable_deploy_dr": True, "action_delay_steps": 1}
    assert validate_real_overlay_diff(paper, real_ok) == []

    real_bad = {"ppo_lr": 3e-4, "enable_deploy_dr": True, "action_delay_steps": 1}
    assert validate_real_overlay_diff(paper, real_bad) == ["ppo_lr"]
    print("[PASS] G1 real overlay whitelist contract")


def test_policy_exporter_torchscript_and_numpy_parity() -> None:
    spec = _dummy_spec(obs_dim=115, nu=29)
    torch.manual_seed(42)
    # Mimic rsl-rl-lib 6.1.0 MLPModel state_dict (obs_normalizer._mean/_std + mlp.0/2/4/6)
    sd = {
        "obs_normalizer._mean": torch.randn(1, 115) * 0.5,
        "obs_normalizer._std": torch.rand(1, 115) + 0.5,
        "mlp.0.weight": torch.randn(256, 115) * 0.1,
        "mlp.0.bias": torch.randn(256) * 0.05,
        "mlp.2.weight": torch.randn(256, 256) * 0.1,
        "mlp.2.bias": torch.randn(256) * 0.05,
        "mlp.4.weight": torch.randn(128, 256) * 0.1,
        "mlp.4.bias": torch.randn(128) * 0.05,
        "mlp.6.weight": torch.randn(29, 128) * 0.1,
        "mlp.6.bias": torch.randn(29) * 0.05,
    }
    with tempfile.TemporaryDirectory() as tmp:
        manifest = export_g1_policy_bundle(
            actor_state_dict=sd,
            spec=spec,
            out_dir=tmp,
            hidden_dims=[256, 256, 128],
            activation="elu",
            training_metadata={"git_sha": "deadbeef1234", "heterogeneous": True, "num_buckets": 3},
            export_onnx=False,
        )
        assert manifest["parity"]["torchscript_max_abs_err"] < 1e-6
        assert manifest["parity"]["numpy_max_abs_err"] < 1e-5
        assert manifest["spec_sha256"] == spec.spec_sha256()

        fn_ts, spec_loaded, _ = load_exported_g1_policy(tmp, backend="torchscript")
        fn_np, _, _ = load_exported_g1_policy(tmp, backend="numpy")
        assert spec_loaded.num_actions == 29
        obs = np.random.default_rng(7).normal(size=115).astype(np.float32)
        err = float(np.max(np.abs(fn_ts(obs) - fn_np(obs))))
        assert err < 1e-5, f"TorchScript vs NumPy mismatch: {err}"
    print(f"[PASS] G1 policy bundle export & TorchScript/NumPy parity (err={err:.2e})")


def test_safety_controller_ramp_clamps_and_estops() -> None:
    spec = _dummy_spec(obs_dim=115, nu=29)
    safety = G1SafetyController(spec, G1SafetyCfg(ramp_duration_s=1.0, torque_safety_fraction=0.75, max_tilt_rad=0.6))
    q0 = np.zeros(29, dtype=np.float32)
    dq0 = np.zeros(29, dtype=np.float32)
    upright = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    safety.reset(initial_q=q0, skip_ramp=False)

    # Halfway through ramp -> should interpolate smoothly halfway to default_q, ignoring huge action!
    out1 = safety.compute_safe_command(
        raw_action=np.full(29, 99.0, dtype=np.float32),
        q_meas=q0,
        dq_meas=dq0,
        proj_gravity=upright,
        dt_s=0.5,
    )
    assert out1.phase == "RAMP" and not out1.estop_tripped
    assert np.allclose(out1.q_target, 0.5 * np.asarray(spec.default_joint_pos, dtype=np.float32), atol=1e-5)

    # Finish ramp -> active mode clamps huge action inside safe joint limits & 0.75x torque cap
    safety.compute_safe_command(raw_action=q0, q_meas=q0, dq_meas=dq0, proj_gravity=upright, dt_s=0.5)
    out2 = safety.compute_safe_command(
        raw_action=np.full(29, 50.0, dtype=np.float32),
        q_meas=q0,
        dq_meas=dq0,
        proj_gravity=upright,
        dt_s=0.02,
    )
    assert out2.phase == "ACTIVE" and not out2.estop_tripped
    assert np.all(out2.q_target <= 2.0 - 0.05 + 1e-5)
    assert np.all(np.abs(out2.tau_estimated) <= 88.0 * 0.75 + 1e-4)

    # Tilt e-stop must latch permanently until reset!
    tilted = np.array([0.8, 0.0, -0.6], dtype=np.float32)
    out3 = safety.compute_safe_command(raw_action=q0, q_meas=q0, dq_meas=dq0, proj_gravity=tilted, dt_s=0.02)
    assert out3.estop_tripped and out3.phase == "ESTOP" and np.all(out3.kp == 0.0)

    # Stale watchdog must trip
    safety.reset(initial_q=q0, skip_ramp=True)
    out4 = safety.compute_safe_command(
        raw_action=q0, q_meas=q0, dq_meas=dq0, proj_gravity=upright, dt_s=0.02, telemetry_age_ms=80.0
    )
    assert out4.estop_tripped and "watchdog" in out4.estop_reason

    # NaN action must trip
    safety.reset(initial_q=q0, skip_ramp=True)
    bad_act = q0.copy()
    bad_act[3] = float("nan")
    out5 = safety.compute_safe_command(raw_action=bad_act, q_meas=q0, dq_meas=dq0, proj_gravity=upright, dt_s=0.02)
    assert out5.estop_tripped and "non_finite" in out5.estop_reason

    # Pre-bringup static check
    chk_ok = HardwareTelemetryCheck.run_static_check(spec, q_meas=q0, dq_meas=dq0, proj_gravity=upright, ang_vel_b=np.zeros(3))
    assert chk_ok["passed"]
    chk_bad = HardwareTelemetryCheck.run_static_check(spec, q_meas=q0, dq_meas=dq0, proj_gravity=np.array([0, 0, 1.0]), ang_vel_b=np.zeros(3))
    assert not chk_bad["passed"]
    print("[PASS] G1SafetyController ramp, clamps, tilt/watchdog/NaN e-stops & pre-bringup check")


def test_real_g1_xml_spec_if_available() -> None:
    asset_root = Path(os.environ.get("LAGRANGE_ASSET_ROOT", "./assets"))
    g1_xml = asset_root / "unitree_g1/g1_mocap_29dof.xml"
    if not g1_xml.exists():
        print(f"[SKIP] G1 XML not present on this host ({g1_xml}); skipping XML spec compile test")
        return
    spec = build_g1_deploy_spec(str(g1_xml), overlay=G1RealOverlayCfg.real_hardware_preset())
    assert spec.num_actions == 29
    assert len(spec.joint_names) == 29
    assert max(abs(x) for x in spec.default_joint_pos) >= 0.6
    print(f"[PASS] Single-source G1 XML deploy spec: nu={spec.num_actions}, spec_sha={spec.spec_sha256()}")


def test_unitree_sdk_bridge_stand_walk_sign_and_estop() -> None:
    from humalab.deploy.g1.unitree_sdk_bridge import (
        UNITREE_G1_29DOF_SDK_JOINT_ORDER,
        G1BridgeCfg,
        G1HardwareBridge,
        MockLoopbackTransport,
    )

    spec = _dummy_spec(obs_dim=98, nu=29)
    # Reverse joint order relative to SDK order + flip sign on joint 3 to test symmetric mapping!
    spec.joint_names = list(reversed(UNITREE_G1_29DOF_SDK_JOINT_ORDER))
    sign_map = [1] * 29
    sign_map[3] = -1
    spec.overlay["joint_sign_map"] = sign_map

    torch.manual_seed(99)
    sd = {
        "obs_normalizer._mean": torch.zeros(1, 98),
        "obs_normalizer._std": torch.ones(1, 98),
        "mlp.0.weight": torch.randn(64, 98) * 0.05,
        "mlp.0.bias": torch.zeros(64),
        "mlp.2.weight": torch.randn(29, 64) * 0.05,
        "mlp.2.bias": torch.zeros(29),
    }
    with tempfile.TemporaryDirectory() as tmp:
        export_g1_policy_bundle(
            actor_state_dict=sd, spec=spec, out_dir=tmp, hidden_dims=[64], activation="elu", export_onnx=False
        )
        # 1. Stand-only mode (1/15 standing bring-up)
        transport = MockLoopbackTransport(spec, initial_q_hw=np.zeros(29, dtype=np.float32))
        bridge = G1HardwareBridge(
            tmp,
            transport,
            backend="numpy",
            bridge_cfg=G1BridgeCfg(stand_only=True, control_hz=50.0),
            safety_cfg=G1SafetyCfg(ramp_duration_s=0.4),
        )
        chk = bridge.run_preflight_check()
        assert chk["passed"], f"Preflight failed unexpectedly: {chk}"
        res = bridge.run_loop(duration_s=1.0, realtime=False)
        assert not res["estop_tripped"] and res["phases_seen"] == ["RAMP", "ACTIVE"]
        # Verify sign-flipped policy joint 3 wrote negated value into its corresponding SDK slot (28 - 3 = 25)
        assert transport.last_cmd is not None
        sdk_slot_of_pol3 = 28 - 3
        expected_q_hw = -spec.default_joint_pos[3]
        assert abs(float(transport.last_cmd["q_hw"][sdk_slot_of_pol3]) - expected_q_hw) < 1e-4

        # 2. Active walk mode + slew-rate limiting + watchdog e-stop trip
        transport2 = MockLoopbackTransport(spec, initial_q_hw=np.zeros(29, dtype=np.float32))
        bridge2 = G1HardwareBridge(
            tmp,
            transport2,
            backend="numpy",
            bridge_cfg=G1BridgeCfg(stand_only=False, control_hz=50.0, cmd_slew_rate_mps2=0.5),
            safety_cfg=G1SafetyCfg(ramp_duration_s=0.2, max_stale_ms=40.0),
        )
        assert bridge2.run_preflight_check()["passed"]
        bridge2.set_velocity_command(vx=0.65)
        res_walk = bridge2.run_loop(duration_s=0.6, realtime=False)
        assert not res_walk["estop_tripped"] and res_walk["phases_seen"] == ["RAMP", "ACTIVE"]
        # After 0.6s at 0.5 m/s^2 slew rate, cmd_vx should smoothly ramp to ~0.30 (not jump to 0.65!)
        assert 0.25 <= float(bridge2.cur_cmd[0]) <= 0.35

        # Inject stale telemetry (>40ms) -> must trip latching watchdog ESTOP immediately
        transport2.forced_stale_s = 0.08
        out_estop = bridge2.step_once(dt_s=0.02)
        assert out_estop.estop_tripped and "watchdog" in out_estop.estop_reason
        assert np.all(transport2.last_cmd["kp_hw"] == 0.0)
    print("[PASS] UnitreeSDK2 G1HardwareBridge preflight, sign/order mapping, stand/walk loop & watchdog ESTOP")


if __name__ == "__main__":
    test_real_overlay_whitelist()
    test_policy_exporter_torchscript_and_numpy_parity()
    test_safety_controller_ramp_clamps_and_estops()
    test_real_g1_xml_spec_if_available()
    test_unitree_sdk_bridge_stand_walk_sign_and_estop()
    print("\nALL ROUTE C G1 SIM2REAL DEPLOY UNIT TESTS PASSED!")
