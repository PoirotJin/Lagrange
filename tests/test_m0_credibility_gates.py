"""M0 Credibility Gate Unit Tests:
  1. Robot default_joint_pos regex regression (catches NumPy 2.6 + MuJoCo 4.1 enum cast bugs!)
  2. Strict 4-state GAE / drop-mask non-contamination (exact analytical verification + fault isolation)
  3. Anti-reward-hacking locomotion gate (standing-still policy MUST fail!)
  4. Statistics ddof=1 & IQM bootstrap CI correctness.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from humalab.assets.robots import (
    build_robot_spec,
    extract_robot_metadata,
    franka_panda_cfg,
    unitree_g1_21dof_cfg,
    unitree_g1_29dof_cfg,
    unitree_go1_cfg,
)
from humalab.contact.telemetry import GAEOverflowGuard
from humalab.eval.metrics import collect_provenance, iqm_bootstrap_ci, locomotion_gate_metrics, sample_mean_std


def test_default_joint_pos_applied_for_all_robots() -> None:
    asset_root = Path(os.environ.get("LAGRANGE_ASSET_ROOT", "./assets"))
    ufo_root = Path(os.environ.get("UFO_ROOT", "./external_assets"))
    require_assets = os.environ.get("LAGRANGE_REQUIRE_ASSETS", "").strip() in ("1", "true", "TRUE")
    if not asset_root.exists() and not require_assets:
        try:
            import pytest

            pytest.skip(f"External robot asset root not present on this host: {asset_root}")
        except ImportError:
            print(f"[SKIP] External robot asset root not present on this host: {asset_root}")
            return

    candidates = [
        ("Go1", unitree_go1_cfg(xml_path=str(asset_root / "unitree_go1/xmls/go1.xml")), 0.9),
        ("G1-29", unitree_g1_29dof_cfg(xml_path=str(asset_root / "unitree_g1/g1_mocap_29dof.xml")), 0.6),
        ("Franka", franka_panda_cfg(xml_path=str(asset_root / "franka_emika_panda/panda_no_tendon.xml")), 1.0),
    ]
    g1_21_xml = ufo_root / "g1_assets/assets/unitree_g1_23dof/g1_21dof.xml"
    if g1_21_xml.exists():
        candidates.append(("G1-21", unitree_g1_21dof_cfg(xml_path=str(g1_21_xml)), 0.3))

    for label, cfg, min_abs_max in candidates:
        assert cfg.xml_path and Path(cfg.xml_path).exists(), f"Missing XML for {label}: {cfg.xml_path}"
        spec = build_robot_spec(cfg)
        mjm = spec.compile()
        meta = extract_robot_metadata(mjm, cfg)
        max_abs = float(np.max(np.abs(meta.default_joint_pos)))
        assert max_abs >= min_abs_max, (
            f"{label} default_joint_pos was NOT populated (max_abs={max_abs}, values={meta.default_joint_pos})"
        )
        print(f"[PASS] {label:8s} default_joint_pos populated (max_abs={max_abs:.3f})")


def test_4state_gae_drop_mask_non_contamination() -> None:
    """Verify exact analytical 4-state GAE prevents sign-flip & NaN/value contamination on SIM_FAULT."""
    # Env 0: step 0 valid (r=1, V0=2, V1=5), step 1 SIM_FAULT with garbage reward 999
    # Env 1: step 0 valid (r=1, V0=2, V1=5), step 1 SIM_FAULT with NaN reward & NaN next_value!
    gamma, lam = 0.99, 0.95
    rewards = torch.tensor([[1.0, 1.0], [999.0, float("nan")]])
    values = torch.tensor([[2.0, 2.0], [5.0, float("nan")]])
    next_values = torch.tensor([[5.0, 5.0], [0.0, float("nan")]])
    terminated = torch.tensor([[False, False], [False, False]])
    truncated = torch.tensor([[False, False], [False, False]])
    step_valid_mask = torch.tensor([[True, True], [False, False]])

    adv_4state, ret_4state, loss_mask = GAEOverflowGuard.compute_gae(
        rewards=rewards,
        values=values,
        next_values=next_values,
        terminated=terminated,
        truncated=truncated,
        step_valid_mask=step_valid_mask,
        gamma=gamma,
        lam=lam,
    )
    expected_a0 = 1.0 + gamma * 5.0 - 2.0  # +3.9500 (vs naive zero-reward termination -0.7525 sign flip!)
    for env_i in (0, 1):
        assert torch.isfinite(adv_4state[:, env_i]).all(), f"NaN leaked into env {env_i}: {adv_4state[:, env_i]}"
        assert abs(float(adv_4state[0, env_i].item()) - expected_a0) < 1e-5
        assert float(adv_4state[1, env_i].item()) == 0.0
        assert bool(loss_mask[0, env_i].item()) is True
        assert bool(loss_mask[1, env_i].item()) is False
    print(f"[PASS] 4-state GAE exact non-contamination (garbage & NaN): A0={adv_4state[0,0].item():.4f}, A1={adv_4state[1,0].item():.4f}")


def test_standing_still_policy_fails_locomotion_gate() -> None:
    stand = locomotion_gate_metrics(forward_m=-0.03, episode_s=5.0, cmd_vx=0.65, vel_rmse=0.65, alive_pct=100.0)
    assert not stand["passes_locomotion_gate"], f"Standing policy must FAIL gate: {stand}"
    assert stand["normalized_tracking_gain"] <= 0.01

    walk = locomotion_gate_metrics(forward_m=2.60, episode_s=5.0, cmd_vx=0.65, vel_rmse=0.14, alive_pct=100.0)
    assert walk["passes_locomotion_gate"], f"Walking policy should PASS gate: {walk}"
    assert walk["cmd_achievement_ratio"] >= 0.79
    assert walk["normalized_tracking_gain"] >= 0.75
    print(f"[PASS] Anti-standing gate: stand={stand['passes_locomotion_gate']} (gain={stand['normalized_tracking_gain']}), walk={walk['passes_locomotion_gate']} (ratio={walk['cmd_achievement_ratio']})")


def test_ddof1_and_iqm_ci() -> None:
    vals = [3.631, 3.663, 3.984]
    mean, sd = sample_mean_std(vals)
    assert abs(sd - float(np.std(vals, ddof=1))) < 1e-9
    assert sd > float(np.std(vals, ddof=0))
    res = iqm_bootstrap_ci(vals, n_boot=500, seed=42)
    assert res["ci_low"] <= res["iqm"] <= res["ci_high"]
    print(f"[PASS] Stats ddof=1 & IQM CI: {res}")


def test_provenance_and_import_isolation() -> None:
    prov = collect_provenance(repo_root=str(ROOT), config={"test": 1}, require_clean_git=False)
    assert prov["git_sha"], f"Expected non-empty git_sha in {ROOT}, got {prov}"
    assert Path(prov["humalab_file"]).resolve().is_relative_to(ROOT.resolve())
    # Must fail loudly if repo_root does not contain humalab.__file__
    try:
        collect_provenance(repo_root="/tmp", config={"test": 1}, require_clean_git=False)
        raise AssertionError("Expected import isolation RuntimeError for /tmp")
    except RuntimeError as exc:
        assert "Import isolation violation" in str(exc)
    print(f"[PASS] Provenance & import isolation: sha={prov['git_sha']} branch={prov['git_branch']} file={prov['humalab_file']}")


def test_per_bucket_obs_normalizer_isolation() -> None:
    from humalab.core.obs_norm import PerBucketRunningObsNormalizer

    norm = PerBucketRunningObsNormalizer(num_buckets=2, obs_dim=6, active_dims=[3, 4], device="cpu")
    # Bucket 0 has large values on dims 0..2, zeros on 3, one-hot [1,0] on 4..5
    # Bucket 1 has tiny values on dims 0..3, one-hot [0,1] on 4..5
    obs = torch.tensor([
        [100.0, 200.0, 300.0, 0.0, 1.0, 0.0],
        [102.0, 204.0, 306.0, 0.0, 1.0, 0.0],
        [0.01, -0.01, 0.02, 0.5, 0.0, 1.0],
        [0.03, 0.01, 0.04, 1.5, 0.0, 1.0],
    ], dtype=torch.float32)
    gids = [torch.tensor([0, 1]), torch.tensor([2, 3])]
    out = norm.update_and_normalize(obs, gids, update=True)
    # One-hot indicators (dims 4,5) and bucket 0's padded dim 3 MUST remain untouched!
    assert torch.allclose(out[:, 4:], obs[:, 4:])
    assert float(out[0, 3].item()) == 0.0 and float(out[1, 3].item()) == 0.0
    # Bucket 1's active dims must NOT be polluted by Bucket 0's 100..300 scale
    assert abs(float(norm.mean[1, 0].item()) - 0.02) < 1e-4
    # Numpy inference helper must match GPU/torch output identically
    np_out = norm.normalize_numpy(1, obs[2].numpy())
    assert np.allclose(np_out, out[2].numpy(), atol=1e-5)
    print("[PASS] PerBucketRunningObsNormalizer isolation & numpy parity")


if __name__ == "__main__":
    test_default_joint_pos_applied_for_all_robots()
    test_4state_gae_drop_mask_non_contamination()
    test_standing_still_policy_fails_locomotion_gate()
    test_ddof1_and_iqm_ci()
    test_provenance_and_import_isolation()
    test_per_bucket_obs_normalizer_isolation()
    print("\nALL M0 CREDIBILITY GATE UNIT TESTS PASSED!")
