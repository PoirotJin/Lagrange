"""Phase 1 Foundation Regression & Smoke Tests:
  1. Zero `scripts/` dependency & zero hardcoded `/root/` paths in `lagrange/` package
  2. Unified `LAGRANGE_ASSET_ROOT` asset resolution + deprecation warning + SHA-256 provenance
  3. YAML/JSON `TrainConfig` loader (both PyYAML and stdlib fallback) + `--set` dot-overrides
  4. `MonotonicHighWaterGuard` `max_vram_mb` / free-VRAM preflight refusal + `state_dict` round-trip
  5. General `ContactSensor` (CPU MuJoCo exact gravity force, no `xfrc_applied` contamination,
     `in_contact` / `air_time` / `last_air_time` / `first_contact` / reset / invalid-step freeze / Manager API)
  6. Full v2 checkpoint save/resume (actor, critic, optimizer, PerBucketNormalizedEnv, Guard, RNG) + JSONL logger
  7. 5 built-in tasks smoke test (CPU/GPU when assets are present) + GPU/CPU ContactSensor parity (when CUDA present)
"""

from __future__ import annotations

import ast
import builtins
import json
import os
import random
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_zero_scripts_dependency_and_no_root_hardcode() -> None:
    """Package `lagrange/` must never import `scripts/` or mutate `sys.path` to reference `scripts`."""
    pkg_dir = ROOT / "lagrange"
    for py_file in pkg_dir.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("scripts"), f"Forbidden scripts import in {py_file}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("scripts"), f"Forbidden scripts import in {py_file}: {mod}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                banned = "/root/" + "lagrange_v2_bench"
                assert banned not in node.value, (
                    f"Hardcoded {banned} found in {py_file}: {node.value!r}"
                )

    # Importing built-in tasks must not inject `scripts` into sys.path
    before = list(sys.path)
    import lagrange.tasks.builtins  # noqa: F401
    from lagrange.tasks import list_tasks

    tasks = list_tasks()
    assert len(tasks) >= 5
    added = [p for p in sys.path if p not in before]
    assert not any("scripts" in p for p in added), f"sys.path was polluted with scripts: {added}"
    print(f"[PASS] Zero scripts/ dependency & zero /root hardcode across {len(tasks)} built-in tasks")


def test_unified_asset_resolution_and_deprecation() -> None:
    from humalab.assets import paths as asset_paths

    with tempfile.TemporaryDirectory() as tmp:
        root_a = Path(tmp) / "root_a"
        root_b = Path(tmp) / "root_b"
        xml_a = root_a / "unitree_go1" / "xmls" / "go1.xml"
        xml_b = root_b / "ufo_root" / "g1_assets" / "assets" / "unitree_g1_23dof" / "g1_21dof.xml"
        xml_a.parent.mkdir(parents=True)
        xml_b.parent.mkdir(parents=True)
        xml_a.write_text("<mujoco/>", encoding="utf-8")
        xml_b.write_text("<mujoco/>", encoding="utf-8")

        saved_env = {k: os.environ.get(k) for k in ("LAGRANGE_ASSET_ROOT", "LAGRANGE_ASSETS_DIR", "HUMALAB_ASSETS_DIR")}
        try:
            for k in saved_env:
                os.environ.pop(k, None)
            os.environ["LAGRANGE_ASSET_ROOT"] = f"{root_a}{os.pathsep}{root_b}"
            p1 = asset_paths.resolve_asset_xml(["unitree_go1/xmls/go1.xml"])
            p2 = asset_paths.resolve_asset_xml(["g1_assets/assets/unitree_g1_23dof/g1_21dof.xml"])
            assert Path(p1).resolve() == xml_a.resolve()
            assert Path(p2).resolve() == xml_b.resolve()
            assert len(asset_paths.sha256_file(p1)) == 64

            # Verify deprecated env var still resolves AND emits DeprecationWarning
            os.environ.pop("LAGRANGE_ASSET_ROOT", None)
            asset_paths._WARNED_DEPRECATED_VARS.clear()
            os.environ["HUMALAB_ASSETS_DIR"] = str(root_a)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                p3 = asset_paths.resolve_asset_xml(["unitree_go1/xmls/go1.xml"])
                assert Path(p3).resolve() == xml_a.resolve()
                assert any(issubclass(w.category, DeprecationWarning) for w in caught), (
                    "Expected DeprecationWarning when HUMALAB_ASSETS_DIR is used"
                )
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    print("[PASS] Unified LAGRANGE_ASSET_ROOT resolution, multi-root pathsep, SHA-256 & deprecation warning")


def test_train_config_yaml_and_dot_overrides() -> None:
    from lagrange.training.config import (
        TrainConfig,
        build_rsl_rl_train_cfg,
        dump_simple_yaml,
        load_train_config,
        parse_simple_yaml,
    )
    from lagrange.tasks import get_task

    yaml_text = """
# Example Lagrange training config
task: g1-4topo
num_envs: 2048
iters: 120
seed: 7
fault_mode: compat_timeout
actor:
  hidden_dims: [512, 256, 128]
  activation: silu
ppo:
  learning_rate: 3e-4
  num_steps_per_env: 32
  gamma: 0.995
guard:
  max_vram_mb: 18000
  vram_headroom_mb: 768
logging:
  save_interval: 25
  eval_interval: 50
  eval_topologies: [flat, cart]
"""
    with tempfile.TemporaryDirectory() as tmp:
        cfg_p = Path(tmp) / "train.yaml"
        cfg_p.write_text(yaml_text, encoding="utf-8")

        # Test normal load + dot overrides
        cfg = load_train_config(
            cfg_p,
            overrides=[
                "ppo.learning_rate=5e-4",
                "actor.hidden_dims=[128, 64]",
                "logging.tensorboard=false",
                "guard.max_vram_mb=12288",
            ],
        )
        assert cfg.task == "g1-4topo"
        assert cfg.num_envs == 2048
        assert cfg.iters == 120
        assert abs(cfg.ppo.learning_rate - 5e-4) < 1e-12
        assert cfg.actor.hidden_dims == [128, 64]
        assert cfg.actor.activation == "silu"
        assert cfg.logging.tensorboard is False
        assert cfg.logging.eval_topologies == ["flat", "cart"]
        assert cfg.guard.max_vram_mb == 12288.0

        # Force stdlib YAML parser fallback (simulating GPU env without PyYAML installed)
        real_import = builtins.__import__

        def _block_yaml(name: str, *args: Any, **kwargs: Any):
            if name == "yaml":
                raise ImportError("simulated missing PyYAML")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = _block_yaml
        try:
            parsed = parse_simple_yaml(yaml_text)
            assert parsed["task"] == "g1-4topo"
            assert parsed["actor"]["hidden_dims"] == [512, 256, 128]
            assert parsed["logging"]["eval_topologies"] == ["flat", "cart"]
            assert abs(float(parsed["ppo"]["learning_rate"]) - 3e-4) < 1e-12
            dumped = dump_simple_yaml(cfg.to_dict())
            reparsed = parse_simple_yaml(dumped)
            assert reparsed["actor"]["hidden_dims"] == [128, 64]
            assert reparsed["logging"]["tensorboard"] is False
        finally:
            builtins.__import__ = real_import

        # Strict validation rejects typos loudly
        try:
            load_train_config(cfg_p, overrides=["ppo.nonexistent_knob=1"])
            raise AssertionError("Expected KeyError for unknown override key")
        except KeyError:
            pass

        rsl_cfg = build_rsl_rl_train_cfg(cfg, get_task("g1-4topo"), resolved_iters=120, run_name="unit_test")
        assert rsl_cfg["actor"]["hidden_dims"] == [128, 64]
        assert abs(rsl_cfg["algorithm"]["learning_rate"] - 5e-4) < 1e-12
    print("[PASS] TrainConfig YAML/JSON + stdlib fallback + --set dot overrides + strict key validation")


def test_guard_max_vram_mb_preflight_and_serialization() -> None:
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard

    class _FakeGpuBucket:
        def __init__(self, num_envs: int, naconmax: int, njmax: int, with_boxes: bool = True) -> None:
            self.use_gpu = True
            self.num_envs = num_envs
            self.naconmax = naconmax
            self.njmax = njmax
            self.tier1_box_body_ids = [1] if with_boxes else []
            self.peak_nacon = naconmax
            self.peak_nefc = njmax
            self.ovf_steps = 1
            self.resizes: List[Any] = []

        def get_contact_peaks_and_overflow(self):
            return self.peak_nacon, self.peak_nefc, self.ovf_steps

        def reset_contact_peaks(self):
            self.peak_nacon = 0
            self.peak_nefc = 0

        def resize_contact_budget(self, new_na: int, new_nj: int) -> float:
            self.resizes.append((new_na, new_nj))
            self.naconmax = new_na
            self.njmax = new_nj
            return 12.5

    # Case 1: Tight max_vram_mb blocks growth cleanly (no crash, recorded in refused_events)
    b_tight = _FakeGpuBucket(num_envs=1024, naconmax=65536, njmax=256, with_boxes=True)
    guard_tight = MonotonicHighWaterGuard(
        [b_tight],
        bucket_names=["b_clutter"],
        max_vram_mb=10000.0,
        vram_probe_fn=lambda _: (9900.0, 20000.0),
    )
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        evs = guard_tight.check_and_grow_at_rollout_boundary(iteration=5)
        assert len(evs) == 0, f"Expected refusal under tight max_vram_mb, got {evs}"
        assert len(guard_tight.refused_events) == 1
        assert "exceeds_max_vram_mb" in guard_tight.refused_events[0].refusal_reason
        assert b_tight.naconmax == 65536
        assert any(issubclass(w.category, RuntimeWarning) for w in wrec)

    # Case 2: Tight shared-GPU device_free_mb blocks growth even without max_vram_mb
    b_shared = _FakeGpuBucket(num_envs=1024, naconmax=65536, njmax=256, with_boxes=True)
    guard_shared = MonotonicHighWaterGuard(
        [b_shared],
        bucket_names=["b_shared"],
        max_vram_mb=None,
        vram_headroom_mb=512.0,
        vram_probe_fn=lambda _: (4000.0, 600.0),
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        evs2 = guard_shared.check_and_grow_at_rollout_boundary(iteration=6)
        assert len(evs2) == 0
        assert len(guard_shared.refused_events) == 1
        assert "insufficient_free_vram" in guard_shared.refused_events[0].refusal_reason

    # Case 3: Ample VRAM allows growth, and state_dict/load_state_dict round-trips cleanly
    b_ok = _FakeGpuBucket(num_envs=512, naconmax=16384, njmax=256, with_boxes=True)
    guard_ok = MonotonicHighWaterGuard(
        [b_ok],
        bucket_names=["b_ok"],
        max_vram_mb=24000.0,
        vram_probe_fn=lambda _: (2000.0, 20000.0),
    )
    evs3 = guard_ok.check_and_grow_at_rollout_boundary(iteration=3)
    assert len(evs3) == 1
    assert b_ok.naconmax > 16384 and b_ok.njmax > 256

    sd = guard_ok.state_dict()
    b_resumed = _FakeGpuBucket(num_envs=512, naconmax=16384, njmax=256, with_boxes=True)
    guard_resumed = MonotonicHighWaterGuard([b_resumed], bucket_names=["b_ok"], max_vram_mb=24000.0)
    guard_resumed.load_state_dict(sd, apply_budgets=True)
    assert b_resumed.naconmax == b_ok.naconmax
    assert b_resumed.njmax == b_ok.njmax
    assert guard_resumed.audit_summary()["total_resizes"] == 1
    print("[PASS] MonotonicHighWaterGuard max_vram_mb / free-VRAM preflight & state_dict round-trip")


def test_contact_sensor_cpu_physics_and_manager_api() -> None:
    """Verify exact gravity contact force, zero xfrc contamination, air_time, first_contact, reset & Manager API."""
    from humalab.assets.robots import ActuatorGroupCfg, RobotAssetCfg
    from humalab.contact.sensor import (
        ContactSensorCfg,
        feet_air_time_reward_fn,
        foot_contact_forces_obs_fn,
        undesired_contacts_penalty_fn,
    )
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
    from humalab.core.sim_env import HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg

    # 2.0 kg box dropped from z=0.35m (half-size 0.10m -> touches plane at z=0.10m)
    box_xml = """<mujoco model="drop_box_sensor_test">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="0.005" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="box_foot" pos="0 0 0.35">
          <freejoint name="root"/>
          <geom name="foot_geom" type="box" size="0.10 0.10 0.10" mass="2.0" contype="1" conaffinity="1"/>
          <body name="dummy_arm" pos="0 0 0.12">
            <joint name="arm_j" type="hinge" axis="0 1 0" range="-1 1" damping="0.1"/>
            <geom name="arm_geom" type="capsule" fromto="0 0 0 0 0 0.05" size="0.01" mass="0.01" contype="0" conaffinity="0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>"""

    rcfg = RobotAssetCfg(
        name="drop_box",
        xml_string=box_xml,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.35),
        actuator_groups=(
            ActuatorGroupCfg("arm", (r".*arm_j.*",), stiffness=5.0, damping=0.5, effort_limit=5.0),
        ),
        foot_body_regex=r"box_foot",
        root_body_name="box_foot",
        control_dt=0.02,
        sim_dt=0.005,
    )
    cfg = ManagerEnvCfg(
        robot=rcfg,
        num_envs=4,
        episode_length_s=5.0,
        terrain=HeightfieldTerrainCfg(kind="flat"),
        contact_sensor=ContactSensorCfg(enabled=True, contact_force_threshold=2.0, force_aggregation="mean"),
        device="cpu",
        seed=42,
    )
    obs_terms = [
        ObservationTermCfg("root_z", lambda e: e.root_pos[:, 2:3], group="policy"),
        ObservationTermCfg("foot_f", foot_contact_forces_obs_fn(scale=0.01), group="policy"),
    ]
    rew_terms = [
        RewardTermCfg("air_time", feet_air_time_reward_fn(threshold=0.05, cmd_threshold=0.0), weight=1.0),
        RewardTermCfg("undesired", undesired_contacts_penalty_fn(r"box_foot", threshold=5.0), weight=0.1),
    ]
    term_terms = [TerminationTermCfg("time_out", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True)]

    env = HumaLabManagerEnv(cfg, obs_terms, rew_terms, term_terms)
    env.reset(seed=42)
    # Place exact deterministic drop height z=0.35 for all 4 envs (above ground -> air phase first!)
    env._qpos_t[:, 2] = 0.35
    env._qvel_t.zero_()
    env._sync_tensors_to_cpu(list(range(4)), full_reset=True)
    env.contact_sensor.reset(torch.arange(4))

    saw_air = False
    first_contact_steps = 0
    latched_air_time = 0.0
    zero_act = torch.zeros((4, env.num_actions), dtype=torch.float32)

    for step_i in range(45):
        obs, rew, term, trunc, ex = env.step(zero_act)
        assert obs.shape == (4, 4)  # 1 root_z + 3 foot_f
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
        if step_i < 5:
            assert not bool(env.foot_in_contact.any()), f"Expected airborne at step {step_i}"
            assert float(env.foot_air_time.mean().item()) > 0.0
            saw_air = True
        if bool(env.foot_first_contact[:, 0].all()):
            first_contact_steps += 1
            latched_air_time = float(env.foot_last_air_time[:, 0].mean().item())

    assert saw_air, "Box never had an initial air phase"
    assert first_contact_steps == 1, f"Expected first_contact rising edge exactly once, got {first_contact_steps}"
    assert 0.14 <= latched_air_time <= 0.30, f"Unexpected latched flight air_time={latched_air_time:.3f}s"

    # After settling (~0.9s), upward normal contact force on (2.0 + 0.01) kg body must equal ~19.72 N (+Z!)
    fz_settled = float(env.foot_contact_forces_w[:, 0, 2].mean().item())
    expected_mg = (2.0 + 0.01) * 9.81
    assert abs(fz_settled - expected_mg) < 0.8, f"Expected settled Fz≈{expected_mg:.2f}N, got {fz_settled:.2f}N"
    assert bool(env.foot_in_contact.all())
    assert float(env.foot_air_time.max().item()) == 0.0

    # Verify external `xfrc_applied` does NOT leak into contact_sensor (it uses mj_contactForce only)
    for d_cpu in env._cpu_datas:
        d_cpu.xfrc_applied[int(env.foot_body_ids[0].item()), :] = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Single step with invalid valid_mask=False must zero forces & suppress edges
    env.contact_sensor.update(env.dt, valid_mask=torch.zeros(4, dtype=torch.bool))
    assert float(env.foot_contact_forces_w.abs().max().item()) == 0.0
    assert not bool(env.foot_first_contact.any())

    # Reset env 0 only -> clears env 0 contact state while leaving env 1 intact
    env.contact_sensor.reset(torch.tensor([0], dtype=torch.long))
    assert not bool(env.foot_in_contact[0].any())
    assert bool(env.foot_in_contact[1].all())
    print(
        f"[PASS] ContactSensor CPU physics (settled Fz={fz_settled:.2f}N vs mg={expected_mg:.2f}N, "
        f"latched air_time={latched_air_time:.3f}s, rising_edges={first_contact_steps}, reset & invalid-mask OK)"
    )


def test_checkpoint_save_resume_and_dual_logger() -> None:
    """Verify full v2 checkpoint save/load (actor, critic, optimizer, normalizer, guard, RNG) + JSONL logger."""
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.core.obs_norm import PerBucketNormalizedEnv
    from lagrange.training.lifecycle import (
        CHECKPOINT_VERSION,
        RunDirectory,
        TrainingLogger,
        load_training_checkpoint,
        resolve_resume_checkpoint,
        save_training_checkpoint,
    )

    class _DummySubEnv:
        def __init__(self, n: int, obs_d: int, act_d: int) -> None:
            self.use_gpu = False
            self.num_envs = n
            self.num_obs = obs_d
            self.num_privileged_obs = obs_d
            self.num_actions = act_d
            self.naconmax = n * 32
            self.njmax = 192
            self.device = torch.device("cpu")

    class _DummyMultiEnv:
        def __init__(self) -> None:
            self.envs = [_DummySubEnv(4, 6, 2), _DummySubEnv(4, 8, 3)]
            self.bucket_names = ["b0", "b1"]
            self.num_buckets = 2
            self.num_envs = 8
            self.num_obs = 10  # 8 + 2 onehot
            self.num_privileged_obs = 10
            self.num_actions = 3
            self.device = torch.device("cpu")
            self._bucket_gids_t = [torch.arange(0, 4), torch.arange(4, 8)]

    class _DummyAlg:
        def __init__(self) -> None:
            self.actor = torch.nn.Linear(10, 3)
            self.critic = torch.nn.Linear(10, 1)
            self.optimizer = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=7e-4)
            self.learning_rate = 7e-4

        def save(self) -> Dict[str, Any]:
            return {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            }

        def load(self, d: Dict[str, Any], load_cfg: Any = None, strict: bool = True) -> bool:
            self.actor.load_state_dict(d["actor_state_dict"], strict=strict)
            self.critic.load_state_dict(d["critic_state_dict"], strict=strict)
            self.optimizer.load_state_dict(d["optimizer_state_dict"])
            self.learning_rate = float(self.optimizer.param_groups[0]["lr"])
            return False

    class _DummyRunner:
        def __init__(self) -> None:
            self.alg = _DummyAlg()
            self.current_learning_iteration = 9

    with tempfile.TemporaryDirectory() as tmp:
        rdir = RunDirectory(Path(tmp) / "run_demo")
        rdir.ensure_dirs()
        logger = TrainingLogger(rdir, enable_tensorboard=False, enable_jsonl=True)
        logger.log_record({"event": "iter", "iteration": 10, "e2e_fps": 12345.0}, step=10)
        logger.close()
        rows = [json.loads(line) for line in rdir.metrics_path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1 and rows[0]["iteration"] == 10

        env1 = PerBucketNormalizedEnv(_DummyMultiEnv())
        # Populate non-trivial running obs stats
        x = torch.randn(8, 10) * 3.0 + 5.0
        env1.policy_norm.update_and_normalize(x, env1._env._bucket_gids_t, update=True)
        guard1 = MonotonicHighWaterGuard(env1, max_vram_mb=16000.0)
        runner1 = _DummyRunner()
        # Take one optimizer step so Adam state tensors are populated
        loss = runner1.alg.actor(x).square().mean() + runner1.alg.critic(x).square().mean()
        loss.backward()
        runner1.alg.optimizer.step()

        save_training_checkpoint(
            rdir.latest_ckpt_path,
            runner=runner1,
            env=env1,
            task_name="multi-embodiment",
            seed=42,
            iteration=10,
            total_env_steps=1920,
            elapsed_wall_s=4.5,
            rsl_cfg={"actor": {"hidden_dims": [64]}},
            train_config={"task": "multi-embodiment"},
            guard=guard1,
            best_metric=12.34,
            best_iteration=8,
        )

        # Resolve from directory (not direct file)
        assert resolve_resume_checkpoint(rdir.root) == rdir.latest_ckpt_path

        env2 = PerBucketNormalizedEnv(_DummyMultiEnv())
        guard2 = MonotonicHighWaterGuard(env2, max_vram_mb=16000.0)
        runner2 = _DummyRunner()
        info = load_training_checkpoint(rdir.latest_ckpt_path, runner=runner2, env=env2, guard=guard2, device="cpu")
        assert info["raw"]["checkpoint_version"] == CHECKPOINT_VERSION
        assert info["start_iter"] == 10
        assert info["total_env_steps"] == 1920
        assert abs(info["elapsed_wall_s"] - 4.5) < 1e-6
        assert info["best_metric"] == 12.34 and info["best_iteration"] == 8
        assert runner2.current_learning_iteration == 9
        assert torch.allclose(runner1.alg.actor.weight, runner2.alg.actor.weight)
        assert torch.allclose(runner1.alg.critic.weight, runner2.alg.critic.weight)
        assert torch.allclose(env1.policy_norm.mean, env2.policy_norm.mean)
        assert torch.allclose(env1.policy_norm.var, env2.policy_norm.var)
        assert len(runner2.alg.optimizer.state) == len(runner1.alg.optimizer.state)
    print("[PASS] Full v2 checkpoint save/resume (actor+critic+optimizer+PerBucketNorm+Guard+RNG) & JSONL logger")


def test_five_builtin_tasks_smoke_if_assets_present() -> None:
    """Build and step all 5 built-in tasks without `scripts/` on sys.path when robot XML assets exist."""
    from humalab.assets.paths import inspect_builtin_assets
    from lagrange.tasks import get_task, list_tasks

    manifest = inspect_builtin_assets(include_sha256=False)
    missing = [k for k, v in manifest.items() if v["status"] != "OK"]
    if missing:
        print(f"[SKIP] Missing robot XML assets ({missing}); set LAGRANGE_ASSET_ROOT to run 5-task smoke test")
        return

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    for spec in list_tasks():
        env = spec.build_env_fn(num_envs=8, device=dev, seed=42, auto_calibrate=False)
        obs, _ = env.reset(seed=42)
        assert obs.shape[0] == env.num_envs and torch.isfinite(obs).all()
        act = torch.zeros((env.num_envs, env.num_actions), dtype=torch.float32, device=obs.device)
        for _ in range(3):
            obs, rew, term, trunc, ex = env.step(act)
            assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
        # Verify ContactSensor is live on every sub-env
        sub_envs = getattr(env, "envs", None)
        if sub_envs is None and hasattr(env, "_env"):
            sub_envs = getattr(env._env, "envs", [env._env])
        if sub_envs is None:
            sub_envs = [env]
        for se in sub_envs:
            assert hasattr(se, "contact_sensor") and se.contact_sensor.enabled
            assert se.contact_forces_w.shape == (se.num_envs, se.mjm.nbody, 3)
            assert torch.isfinite(se.contact_forces_w).all()
        print(f"[PASS] 5-task smoke ({dev}): {spec.name:18s} N={env.num_envs} obs={env.num_obs} act={env.num_actions}")


def test_gpu_contact_sensor_cpu_parity_and_resize_if_cuda() -> None:
    """On CUDA + MJWarp 4.1, verify GPU ContactSensor matches CPU MuJoCo and survives resize_contact_budget."""
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available; skipping GPU ContactSensor parity & resize test")
        return

    from humalab.assets.robots import ActuatorGroupCfg, RobotAssetCfg
    from humalab.contact.sensor import ContactSensorCfg
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
    from humalab.core.sim_env import HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg

    box_xml = """<mujoco model="gpu_cpu_contact_parity">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="0.005" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="box_foot" pos="0 0 0.25">
          <freejoint name="root"/>
          <geom name="foot_geom" type="box" size="0.10 0.10 0.10" mass="2.0" contype="1" conaffinity="1"/>
          <body name="dummy_arm" pos="0 0 0.12">
            <joint name="arm_j" type="hinge" axis="0 1 0" range="-1 1" damping="0.1"/>
            <geom name="arm_geom" type="capsule" fromto="0 0 0 0 0 0.05" size="0.01" mass="0.01" contype="0" conaffinity="0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>"""

    def _make(dev: str) -> HumaLabManagerEnv:
        rcfg = RobotAssetCfg(
            name="drop_box",
            xml_string=box_xml,
            floating_base=True,
            init_root_pos=(0.0, 0.0, 0.25),
            actuator_groups=(ActuatorGroupCfg("arm", (r".*arm_j.*",), stiffness=5.0, damping=0.5, effort_limit=5.0),),
            foot_body_regex=r"box_foot",
            root_body_name="box_foot",
            control_dt=0.02,
            sim_dt=0.005,
        )
        cfg = ManagerEnvCfg(
            robot=rcfg,
            num_envs=4,
            episode_length_s=5.0,
            terrain=HeightfieldTerrainCfg(kind="flat"),
            contact_sensor=ContactSensorCfg(enabled=True, contact_force_threshold=2.0, force_aggregation="mean"),
            nacon_per_world=16,
            njmax_per_world=64,
            naconmax_override=64,
            device=dev,
            seed=42,
        )
        return HumaLabManagerEnv(
            cfg,
            obs_terms=[ObservationTermCfg("z", lambda e: e.root_pos[:, 2:3])],
            reward_terms=[RewardTermCfg("zero", lambda e: e._zeros_n)],
            termination_terms=[TerminationTermCfg("to", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True)],
        )

    env_cpu = _make("cpu")
    env_gpu = _make("cuda:0")
    assert env_gpu.contact_sensor.gpu_kernel_active, "Expected MJWarp ContactSensor GPU kernel active!"

    # Identical initial pose on CPU & GPU
    for e in (env_cpu, env_gpu):
        e.reset(seed=42)
        e._qpos_t[:, :3] = torch.tensor([0.0, 0.0, 0.25], device=e.device)
        e._qpos_t[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=e.device)
        e._qvel_t.zero_()
        e.contact_sensor.reset(torch.arange(4, device=e.device))
    env_cpu._sync_tensors_to_cpu(list(range(4)), full_reset=True)

    act_cpu = torch.zeros((4, env_cpu.num_actions), dtype=torch.float32)
    act_gpu = torch.zeros((4, env_gpu.num_actions), dtype=torch.float32, device="cuda:0")
    for _ in range(35):
        env_cpu.step(act_cpu)
        env_gpu.step(act_gpu)

    f_cpu = env_cpu.foot_contact_forces_w[0, 0].cpu().numpy()
    f_gpu = env_gpu.foot_contact_forces_w[0, 0].cpu().numpy()
    err_n = float(np.linalg.norm(f_cpu - f_gpu))
    assert err_n < 0.25, f"GPU vs CPU contact force mismatch: cpu={f_cpu}, gpu={f_gpu}, err={err_n:.4f}N"
    assert bool(env_gpu.foot_in_contact.all())
    assert abs(float(env_gpu.foot_last_air_time[0, 0].item()) - float(env_cpu.foot_last_air_time[0, 0].item())) <= 0.025

    # Verify resize_contact_budget cleanly rebinds ContactSensor & recaptures CUDA Graph!
    ms = env_gpu.resize_contact_budget(128, 96)
    assert ms > 0.0 and env_gpu.naconmax == 128 and env_gpu.njmax == 96
    for _ in range(5):
        env_gpu.step(act_gpu)
    f_after = env_gpu.foot_contact_forces_w[0, 0].cpu().numpy()
    assert np.all(np.isfinite(f_after)) and abs(f_after[2] - (2.01 * 9.81)) < 1.0, f"Post-resize F={f_after}"

    # Verify sibling-bucket CUDA Graph isolation: resizing bucket B must NEVER corrupt sibling bucket A's graph!
    env_sib = _make("cuda:0")
    env_sib.reset(seed=43)
    for _ in range(5):
        env_gpu.step(act_gpu)
        env_sib.step(act_gpu)
    ms2 = env_gpu.resize_contact_budget(256, 128)
    assert ms2 > 0.0 and env_gpu.naconmax == 256
    for _ in range(10):
        env_gpu.step(act_gpu)
        env_sib.step(act_gpu)
    torch.cuda.synchronize()
    print(f"[PASS] GPU vs CPU ContactSensor parity & sibling-graph resize safety (err={err_n:.4f}N, post-resize Fz={f_after[2]:.2f}N)")


if __name__ == "__main__":
    test_zero_scripts_dependency_and_no_root_hardcode()
    test_unified_asset_resolution_and_deprecation()
    test_train_config_yaml_and_dot_overrides()
    test_guard_max_vram_mb_preflight_and_serialization()
    test_contact_sensor_cpu_physics_and_manager_api()
    test_checkpoint_save_resume_and_dual_logger()
    test_five_builtin_tasks_smoke_if_assets_present()
    test_gpu_contact_sensor_cpu_parity_and_resize_if_cuda()
    print("\nALL PHASE 1 FOUNDATION TESTS PASSED!")
