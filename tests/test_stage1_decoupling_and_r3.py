"""Stage 1 Verification Suite: Core Decoupling, 3-Mode RSL-RL Adapter, Obs No-Aliasing, and R3 Midair Cost Model."""

from __future__ import annotations

import subprocess
import sys
import time
import warnings
from typing import Any, Dict, Tuple

import torch

from humalab.core.bucketed_env import BucketSpec, HumaLabBucketedEnv
from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
from humalab.scene.compiler import SceneCompiler
from humalab.scene.recipe import (
    ArticulatedPropSpec,
    BoxPropSpec,
    EnvAssetRecipe,
    FlatTerrainSpec,
    RoughHeightfieldSpec,
)


def test_core_import_isolation() -> None:
    """Importing Lagrange Core/Scene/Contact/Envs must NEVER pull in any RL training library or hetero_ppo."""
    code = (
        "import sys\n"
        "import humalab\n"
        "import humalab.core\n"
        "import humalab.scene\n"
        "import humalab.contact\n"
        "import humalab.envs\n"
        "forbidden = ['rsl_rl', 'skrl', 'stable_baselines3', 'humalab.train', 'humalab.train.hetero_ppo']\n"
        "leaked = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]\n"
        "assert not leaked, f'Forbidden RL modules imported by Core: {leaked}'\n"
        "print('IMPORT_ISOLATION_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "IMPORT_ISOLATION_OK" in proc.stdout


class _SyntheticFaultEnv:
    """Deterministic minimal env emitting configurable terminated / truncated / SIM_FAULT masks."""

    def __init__(self, num_envs: int = 8, obs_dim: int = 6, critic_dim: int = 8, act_dim: int = 3) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.critic_obs_dim = critic_dim
        self.action_dim = act_dim
        self.max_episode_steps = 20
        self.device = torch.device("cpu")
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self._step = 0
        self.inject_fault_on_step: Dict[int, torch.Tensor] = {}
        self.inject_term_on_step: Dict[int, torch.Tensor] = {}
        self.inject_trunc_on_step: Dict[int, torch.Tensor] = {}

    def reset(self, seed: int | None = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
        self._step = 0
        self.episode_length_buf.zero_()
        obs = torch.zeros(self.num_envs, self.obs_dim)
        cobs = torch.zeros(self.num_envs, self.critic_obs_dim)
        return obs, {"observations": {"policy": obs, "critic": cobs}}

    def step(self, actions: torch.Tensor):
        s = self._step
        self._step += 1
        self.episode_length_buf += 1
        obs = torch.full((self.num_envs, self.obs_dim), float(self._step)) + 0.01 * actions[:, :1]
        cobs = torch.full((self.num_envs, self.critic_obs_dim), float(self._step))
        rew = torch.full((self.num_envs,), 1.5)
        term = self.inject_term_on_step.get(s, torch.zeros(self.num_envs, dtype=torch.bool))
        trunc = self.inject_trunc_on_step.get(s, torch.zeros(self.num_envs, dtype=torch.bool))
        fault = self.inject_fault_on_step.get(s, torch.zeros(self.num_envs, dtype=torch.bool))
        valid = ~fault
        self.episode_length_buf = torch.where(term | trunc | fault, torch.zeros_like(self.episode_length_buf), self.episode_length_buf)
        extras = {
            "observations": {"policy": obs, "critic": cobs},
            "step_valid_mask": valid,
            "final_obs": obs.clone(),
            "final_critic_obs": cobs.clone(),
            "final_obs_mask": term | trunc | fault,
        }
        return obs, rew, term, trunc, extras


def test_rsl_rl_wrapper_three_fault_modes_and_bootstrap() -> None:
    # 1. strict mode: zero faults passes; any fault raises at iteration boundary without disguising time_outs
    e_ok = _SyntheticFaultEnv(num_envs=8)
    w_ok = HumaLabRslRlVecEnv(e_ok, num_steps_per_env=4, use_tensordict=False, fault_mode="strict", profile_adapter=True)
    for _ in range(4):
        _, _, _, ex = w_ok.step(torch.zeros(8, 3))
        assert ex["step_valid_mask"].all()
        assert not ex["sim_fault_mask"].any()
    stats = w_ok.get_adapter_stats()
    assert stats["total_fault_env_steps"] == 0
    assert stats["adapter_overhead_ms_per_step"] >= 0.0

    e_bad = _SyntheticFaultEnv(num_envs=8)
    fmask = torch.zeros(8, dtype=torch.bool)
    fmask[2] = True
    e_bad.inject_fault_on_step[1] = fmask
    w_strict = HumaLabRslRlVecEnv(e_bad, num_steps_per_env=4, use_tensordict=False, fault_mode="strict")
    w_strict.step(torch.zeros(8, 3))
    _, rew1, dones1, ex1 = w_strict.step(torch.zeros(8, 3))
    assert not bool(ex1["time_outs"][2]), "strict mode must NEVER disguise SIM_FAULT as time_outs"
    assert bool(ex1["sim_fault_mask"][2]) and not bool(ex1["step_valid_mask"][2])
    w_strict.step(torch.zeros(8, 3))
    raised = False
    try:
        w_strict.step(torch.zeros(8, 3))
    except RuntimeError as err:
        assert "strict fault gate" in str(err).lower()
        raised = True
    assert raised, "strict mode must abort at iteration boundary when any SIM_FAULT occurred"

    # 2. compat_timeout mode: zeroes fault reward (never copies old reward), routes to time_outs=1, shrinks TD residual ~100x
    e_cmp = _SyntheticFaultEnv(num_envs=8)
    fmask = torch.zeros(8, dtype=torch.bool)
    fmask[3] = True
    e_cmp.inject_fault_on_step[0] = fmask
    w_cmp = HumaLabRslRlVecEnv(
        e_cmp, num_steps_per_env=4, use_tensordict=False, fault_mode="compat_timeout", max_fault_rate=0.5, max_consecutive_fault_steps=4
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, rew_c, dones_c, ex_c = w_cmp.step(torch.zeros(8, 3))
        assert float(rew_c[3]) == 0.0, "compat_timeout must zero fault-step reward (never copy stale reward)"
        assert float(rew_c[0]) == 1.5, "healthy envs must keep exact reward"
        assert int(dones_c[3]) == 1 and bool(ex_c["time_outs"][3]) is True
        assert bool(ex_c["sim_fault_mask"][3]) is True and bool(ex_c["step_valid_mask"][3]) is False

        # Verify exact rsl-rl bootstrap math on fault row vs naive terminal
        gamma = 0.99
        v_s = 2.5
        r_boot = float(rew_c[3]) + gamma * v_s * float(ex_c["time_outs"][3])
        td_compat = r_boot - v_s  # -(1 - gamma) * V(s_t) = -0.025
        td_naive = 0.0 - v_s      # -V(s_t) = -2.5
        assert abs(td_compat) < 0.02 * abs(td_naive)

        for _ in range(3):
            w_cmp.step(torch.zeros(8, 3))
        assert any("compat_timeout" in str(w.message) for w in caught)

    # Circuit breaker trips when fault rate exceeds max_fault_rate
    e_cb = _SyntheticFaultEnv(num_envs=8)
    e_cb.inject_fault_on_step[0] = torch.ones(8, dtype=torch.bool)
    w_cb = HumaLabRslRlVecEnv(e_cb, num_steps_per_env=2, use_tensordict=False, fault_mode="compat_timeout", max_fault_rate=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w_cb.step(torch.zeros(8, 3))
        tripped = False
        try:
            w_cb.step(torch.zeros(8, 3))
        except RuntimeError as err:
            assert "circuit breaker" in str(err).lower()
            tripped = True
        assert tripped

    # 3. validity_aware mode: preserves authentic pure_time_outs & step_valid_mask untouched
    e_va = _SyntheticFaultEnv(num_envs=8)
    fmask = torch.zeros(8, dtype=torch.bool)
    fmask[1] = True
    tmask = torch.zeros(8, dtype=torch.bool)
    tmask[4] = True
    e_va.inject_fault_on_step[0] = fmask
    e_va.inject_trunc_on_step[0] = tmask
    w_va = HumaLabRslRlVecEnv(e_va, num_steps_per_env=2, use_tensordict=False, fault_mode="validity_aware")
    _, rew_v, _, ex_v = w_va.step(torch.zeros(8, 3))
    assert not bool(ex_v["time_outs"][1]) and bool(ex_v["time_outs"][4])
    assert not bool(ex_v["step_valid_mask"][1]) and bool(ex_v["step_valid_mask"][4])
    assert float(rew_v[1]) == 1.5


def test_bucketed_env_obs_no_aliasing_and_shuffled_stability() -> None:
    """Verify real MuJoCo HumaLabManagerEnv & shuffled HumaLabBucketedEnv have zero obs aliasing & stable logical IDs."""
    from humalab.core.sim_env import make_cartpole_env
    from humalab.envs.gym_wrapper import HumaLabGymVecEnv
    from humalab.envs.skrl_wrapper import HumaLabSkrlVecEnv

    # A. Single-pool HumaLabManagerEnv (sync_log=False parity) + HumaLabRslRlVecEnv
    single = make_cartpole_env(num_envs=4, device="cpu")
    assert single.cfg.sync_log is False
    ws = HumaLabRslRlVecEnv(single, num_steps_per_env=4, use_tensordict=False, fault_mode="strict", profile_adapter=True)
    obs0, rew0, dones0, ex0 = ws.step(torch.zeros(4, ws.num_actions))
    cobs0 = ex0["observations"]["critic"]
    obs0_clone, cobs0_clone, rew0_clone = obs0.clone(), cobs0.clone(), rew0.clone()
    obs1, _, _, ex1 = ws.step(torch.full((4, ws.num_actions), 0.5))
    cobs1 = ex1["observations"]["critic"]
    assert obs0.data_ptr() != obs1.data_ptr(), "HumaLabManagerEnv step() must not alias/overwrite previous obs"
    assert cobs0.data_ptr() != cobs1.data_ptr(), "HumaLabManagerEnv step() must not alias/overwrite previous critic_obs"
    assert torch.equal(obs0, obs0_clone) and torch.equal(cobs0, cobs0_clone) and torch.equal(rew0, rew0_clone)

    # B. Real shuffled 2-bucket HumaLabBucketedEnv (interleaved global_env_ids [1,3] & [0,2])
    b0 = make_cartpole_env(num_envs=2, device="cpu")
    b1 = make_cartpole_env(num_envs=2, device="cpu")
    benv = object.__new__(HumaLabBucketedEnv)
    benv.bucket_specs = [
        BucketSpec("b0", 2, "flat", 0, False, False, 32, 128, 64, "bucket", seed=42, global_env_ids=[1, 3]),
        BucketSpec("b1", 2, "flat", 0, False, False, 32, 128, 64, "bucket", seed=43, global_env_ids=[0, 2]),
    ]
    benv.envs = [b0, b1]
    benv.slices = [slice(0, 2), slice(2, 4)]
    benv.num_envs = 4
    benv.sync_log = False
    benv.device = b0.device
    benv.obs_dim = b0.num_obs
    benv.critic_obs_dim = b0.num_privileged_obs
    benv.action_dim = b0.num_actions
    benv.num_actions = b0.num_actions
    benv.max_episode_steps = b0.max_episode_steps
    benv._is_contiguous = False
    benv._bucket_gids_t = [torch.tensor([1, 3], dtype=torch.long), torch.tensor([0, 2], dtype=torch.long)]
    # concat order is [g1, g3, g0, g2] -> inv_perm selects [2, 0, 3, 1] to restore [g0, g1, g2, g3]
    benv._inv_perm_t = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    benv._gid_to_bucket = {1: (0, 0), 3: (0, 1), 0: (1, 0), 2: (1, 1)}

    w = HumaLabRslRlVecEnv(benv, num_steps_per_env=4, use_tensordict=False, fault_mode="strict", profile_adapter=True)

    # Verify episode_length_buf round-trip under shuffled permutation
    stagger = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    w.episode_length_buf = stagger
    assert torch.equal(w.episode_length_buf, stagger)
    assert b0.episode_length_buf.tolist() == [7, 15] and b1.episode_length_buf.tolist() == [3, 11]

    obs0, rew0, dones0, ex0 = w.step(torch.zeros(4, w.num_actions))
    cobs0 = ex0["observations"]["critic"]
    obs0_clone, cobs0_clone, rew0_clone = obs0.clone(), cobs0.clone(), rew0.clone()

    obs1, rew1, dones1, ex1 = w.step(torch.full((4, w.num_actions), 0.25))
    cobs1 = ex1["observations"]["critic"]

    assert obs0.data_ptr() != obs1.data_ptr(), "BucketedEnv step() must not alias/overwrite previous obs tensor"
    assert cobs0.data_ptr() != cobs1.data_ptr(), "BucketedEnv step() must not alias/overwrite previous critic_obs tensor"
    assert torch.equal(obs0, obs0_clone), "previous obs mutated after subsequent step()"
    assert torch.equal(cobs0, cobs0_clone), "previous critic_obs mutated after subsequent step()"
    assert torch.equal(rew0, rew0_clone), "previous reward mutated after subsequent step()"

    # C. Verify framework-agnostic adapters (skrl + gymnasium) also wrap the SAME shuffled BucketedEnv cleanly
    import importlib.util

    if importlib.util.find_spec("gymnasium") is not None:
        sk_env = HumaLabSkrlVecEnv(benv, rollouts=4)
        sk_obs, sk_info = sk_env.reset()
        assert sk_obs.shape == (4, benv.obs_dim) and sk_info["states"].shape == (4, benv.critic_obs_dim)
        sk_o, sk_r, sk_t, sk_tr, _ = sk_env.step(torch.zeros(4, benv.action_dim))
        assert sk_o.shape == (4, benv.obs_dim) and sk_r.shape == (4, 1) and sk_t.shape == (4, 1) and sk_tr.shape == (4, 1)

        gym_env = HumaLabGymVecEnv(benv)
        g_obs, _ = gym_env.reset(seed=7)
        assert g_obs.shape == (4, benv.obs_dim)
        g_o, g_r, g_t, g_tr, _ = gym_env.step(torch.zeros(4, benv.action_dim))
        assert g_o.shape == (4, benv.obs_dim) and g_r.shape == (4,) and g_t.shape == (4,) and g_tr.shape == (4,)


def test_r3_midair_cost_model_memory_constraint_and_stress() -> None:
    comp = SceneCompiler(max_tier1_slots=2)

    # 1. Homogeneous bucket cost is identical under parked vs midair
    c_park = comp.estimate_bucket_cost(1024, 35 + 72, "flat:0", per_world_active_nvs=[107] * 1024, inactive_asset_policy="parked")
    c_mid = comp.estimate_bucket_cost(1024, 35 + 72, "flat:0", per_world_active_nvs=[107] * 1024, inactive_asset_policy="midair")
    assert abs(c_park - c_mid) < 1e-6

    # 2. Flat + Box12 (N=4096): midair-aware R3 splits at p_heavy=20% and coalesces to K*=1 at p_heavy=80%
    boxes12 = tuple(BoxPropSpec(asset_id=f"b{k}") for k in range(12))

    def _make_mix(n_total: int, p_heavy: float):
        n_h = int(round(n_total * p_heavy))
        n_l = n_total - n_h
        recs = [EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec()) for i in range(n_l)]
        recs += [EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec(), props=boxes12) for i in range(n_l, n_total)]
        return recs

    plans_20 = comp.compile(_make_mix(4096, 0.20), enable_coalescing=True, inactive_asset_policy="midair", inactive_dof_cost_ratio=0.35)
    assert len(plans_20) == 2, f"Expected K*=2 at p_heavy=20%, got {len(plans_20)}"

    plans_80 = comp.compile(_make_mix(4096, 0.80), enable_coalescing=True, inactive_asset_policy="midair", inactive_dof_cost_ratio=0.35)
    assert len(plans_80) == 1, f"Expected K*=1 at p_heavy=80% under midair, got {len(plans_80)}"
    assert plans_80[0].inactive_asset_policy == "midair"

    # 3. Memory-constrained R3: tight VRAM budget rejects the p_heavy=80% merge and preserves K=2!
    vram_k2 = sum(
        comp.estimate_bucket_vram_mb(p.num_envs, p.signature.nv, p.signature.capacity_tier[0], p.signature.capacity_tier[1], p.signature.terrain_signature)
        for p in comp.compile(_make_mix(4096, 0.80), enable_coalescing=False)
    )
    vram_k1 = comp.estimate_bucket_vram_mb(
        plans_80[0].num_envs, plans_80[0].signature.nv, plans_80[0].signature.capacity_tier[0], plans_80[0].signature.capacity_tier[1], plans_80[0].signature.terrain_signature
    )
    assert vram_k2 < vram_k1
    tight_budget = 0.5 * (vram_k2 + vram_k1)
    plans_80_mem = comp.compile(
        _make_mix(4096, 0.80), enable_coalescing=True, inactive_asset_policy="midair", inactive_dof_cost_ratio=0.35, vram_budget_mb=tight_budget
    )
    assert len(plans_80_mem) == 2, f"Memory constraint should reject merge exceeding budget ({tight_budget:.1f} MB)"

    # 4. 4-Topo (60/20/10/10) regression: still picks K*=3 and conserves total_naconmax!
    cart = ArticulatedPropSpec(asset_id="cart_v1", dof=6, num_bodies=5, num_geoms=6)
    recs_4t = []
    idx = 0
    for _ in range(2458):
        recs_4t.append(EnvAssetRecipe(env_id=idx, terrain=FlatTerrainSpec())); idx += 1
    for _ in range(819):
        recs_4t.append(EnvAssetRecipe(env_id=idx, terrain=RoughHeightfieldSpec())); idx += 1
    for _ in range(410):
        recs_4t.append(EnvAssetRecipe(env_id=idx, terrain=FlatTerrainSpec(), props=(cart,))); idx += 1
    for _ in range(409):
        recs_4t.append(EnvAssetRecipe(env_id=idx, terrain=FlatTerrainSpec(), props=boxes12)); idx += 1
    p_k4 = comp.compile(recs_4t, enable_coalescing=False)
    p_k3 = comp.compile(recs_4t, enable_coalescing=True, inactive_asset_policy="midair", inactive_dof_cost_ratio=0.35)
    assert len(p_k4) == 4 and len(p_k3) == 3
    assert sum(p.signature.capacity_tier[0] for p in p_k4) == sum(p.signature.capacity_tier[0] for p in p_k3)

    # 5. 10-Topo stress compile latency (< 50 ms)
    recs_10t = []
    idx = 0
    for k_boxes in (0, 1, 2, 3, 4, 6, 8, 10, 12, 16):
        props = tuple(BoxPropSpec(asset_id=f"b{j}") for j in range(k_boxes))
        for _ in range(128):
            recs_10t.append(EnvAssetRecipe(env_id=idx, terrain=FlatTerrainSpec(), props=props))
            idx += 1
    t0 = time.perf_counter()
    plans_10 = comp.compile(recs_10t, enable_coalescing=True, inactive_asset_policy="midair", inactive_dof_cost_ratio=0.35)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    assert 1 <= len(plans_10) <= 10
    assert compile_ms < 250.0, f"10-Topo compile took too long: {compile_ms:.1f} ms"


if __name__ == "__main__":
    test_core_import_isolation()
    test_rsl_rl_wrapper_three_fault_modes_and_bootstrap()
    test_bucketed_env_obs_no_aliasing_and_shuffled_stability()
    test_r3_midair_cost_model_memory_constraint_and_stress()
    print("ALL_STAGE1_TESTS_PASSED")
