"""Unit tests for Week 1 Day 1-2 Contact-Buffer Isolation & Strict 4-State PPO plumbing."""

from __future__ import annotations

import torch


def test_telemetry_root_cause_separation_and_drop_policies() -> None:
    """Verify Codex's 4 synthetic cases: qacc spike vs NEFC vs NARROWPHASE (bucket vs per_world)."""
    from humalab.contact.telemetry import ContactHealthMonitor, OVERFLOW_BIT_NAMES

    N = 512
    zeros_nefc = torch.full((N,), 32, dtype=torch.int32)
    zeros_qacc = torch.zeros((N, 6), dtype=torch.float32)

    # Case 1: 1 world qacc spike -> 1 dropped, 0 native overflow events
    mon_q = ContactHealthMonitor(qacc_limit=5000.0, shared_pool_drop_policy="bucket")
    q_bad = zeros_qacc.clone()
    q_bad[7, 0] = 5001.0
    h = mon_q.inspect_step(100, 4096, zeros_nefc, 256, q_bad, overflow_bits=torch.zeros(N, dtype=torch.int32))
    rep = mon_q.summarize_iteration()
    assert rep.native_overflow_events == 0
    assert rep.qacc_spike_count == 1
    assert rep.dropped_env_steps == 1
    assert rep.shared_pool_overflow_steps == 0
    assert int((~h["step_valid_mask"]).sum().item()) == 1

    # Case 2: 1 world NEFC native bit -> 1 dropped, 1 native event (NEFC=1)
    mon_nefc = ContactHealthMonitor(shared_pool_drop_policy="bucket")
    ob_nefc = torch.zeros(N, dtype=torch.int32)
    ob_nefc[3] = OVERFLOW_BIT_NAMES["NEFC"]
    h2 = mon_nefc.inspect_step(100, 4096, zeros_nefc, 256, zeros_qacc, overflow_bits=ob_nefc)
    rep2 = mon_nefc.summarize_iteration()
    assert rep2.native_overflow_events == 1
    assert rep2.native_bit_world_counts["NEFC"] == 1
    assert rep2.dropped_env_steps == 1
    assert rep2.shared_pool_overflow_steps == 0
    assert not bool(h2["step_valid_mask"][3].item()) and int(h2["step_valid_mask"].sum().item()) == 511

    # Case 3: 1 world NARROWPHASE native bit under policy="bucket" -> 512 dropped, 1 native event
    mon_b = ContactHealthMonitor(shared_pool_drop_policy="bucket")
    ob_np = torch.zeros(N, dtype=torch.int32)
    ob_np[9] = OVERFLOW_BIT_NAMES["NARROWPHASE"]
    h3 = mon_b.inspect_step(100, 4096, zeros_nefc, 256, zeros_qacc, overflow_bits=ob_np)
    rep3 = mon_b.summarize_iteration()
    assert rep3.native_overflow_events == 1
    assert rep3.native_bit_world_counts["NARROWPHASE"] == 1
    assert rep3.shared_pool_overflow_steps == 1
    assert rep3.shared_pool_dropped_env_steps == 512
    assert rep3.dropped_env_steps == 512
    assert not bool(h3["step_valid_mask"].any().item())

    # Case 4: Same NARROWPHASE bit under policy="per_world" strong control -> ONLY 1 dropped!
    mon_pw = ContactHealthMonitor(shared_pool_drop_policy="per_world")
    h4 = mon_pw.inspect_step(100, 4096, zeros_nefc, 256, zeros_qacc, overflow_bits=ob_np)
    rep4 = mon_pw.summarize_iteration()
    assert rep4.native_overflow_events == 1
    assert rep4.shared_pool_overflow_steps == 1
    assert rep4.shared_pool_dropped_env_steps == 1
    assert rep4.dropped_env_steps == 1
    assert not bool(h4["step_valid_mask"][9].item()) and int(h4["step_valid_mask"].sum().item()) == 511


def test_ppo_four_state_vs_zero_rew_term_sign_flip_and_pre_gae_finite() -> None:
    """Verify Codex's exact numerical sign-flip (+3.9500 vs -0.7525) & pre-GAE finite chain cut."""
    from humalab.train.hetero_ppo import PPOConfig, PPOTrainer

    # Exact Codex counterexample: T=2, N=1, r0=1, v0=2, v_next0=5, step 1 invalid, gamma=0.99, lam=0.95
    rew = torch.tensor([[1.0], [0.0]])
    val = torch.tensor([[2.0], [5.0]])
    nval = torch.tensor([[5.0], [0.0]])
    term = torch.tensor([[False], [False]])
    trunc = torch.tensor([[False], [True]])
    valid = torch.tensor([[True], [False]])

    diag = PPOTrainer.compute_gae_discrepancy(rew, val, nval, term, trunc, valid, final_values=nval, gamma=0.99, lam=0.95)
    assert diag["prev_invalid_count"] == 1.0
    assert diag["prev_invalid_sign_flip_pct"] == 100.0
    # |3.95 - (-0.7525)| = 4.7025
    assert abs(diag["prev_invalid_l1_err"] - 4.7025) < 1e-4, f"Unexpected L1 err: {diag}"

    # Verify RunningObsNorm ignores invalid poisoned rows AND pre-GAE NaN obs cuts GAE chain cleanly
    cfg = PPOConfig(obs_dim=4, critic_obs_dim=4, action_dim=2, hidden_dims=(16,), use_obs_norm=True, invalid_handling="four_state_mask")
    tr = PPOTrainer(cfg, device="cpu")
    obs = torch.ones((2, 2, 4))
    obs[1, 0, 0] = float("nan")  # Pre-GAE non-finite obs on step 1 env 0!
    cobs = obs.clone()
    act = torch.zeros((2, 2, 2))
    lp = torch.zeros((2, 2))
    r2 = torch.ones((2, 2))
    v2 = torch.full((2, 2), 2.0)
    nv2 = torch.full((2, 2), 5.0)
    tm2 = torch.zeros((2, 2), dtype=torch.bool)
    tr2 = torch.zeros((2, 2), dtype=torch.bool)
    vl2 = torch.ones((2, 2), dtype=torch.bool)
    stats = tr.update(obs, cobs, act, lp, r2, v2, nv2, tm2, tr2, vl2, final_values=nv2)
    assert stats["valid_rows"] == 3.0
    assert bool(torch.isfinite(tr.policy.obs_norm.mean).all().item())
    assert bool(torch.isfinite(tr.policy.obs_norm.var).all().item())


def test_train_four_state_ppo_end_to_end_cpu_smoke() -> None:
    """Verify unified train_four_state_ppo runs both invalid_handling modes cleanly on CartPole."""
    from humalab.core.sim_env import make_cartpole_env
    from humalab.train.hetero_ppo import PPOConfig, train_four_state_ppo

    for mode in ("four_state_mask", "zero_rew_term"):
        env = make_cartpole_env(num_envs=8, device="cpu")
        cfg = PPOConfig(
            obs_dim=env.num_obs,
            critic_obs_dim=env.num_privileged_obs,
            action_dim=env.num_actions,
            hidden_dims=(32, 32),
            num_epochs=2,
            num_minibatches=2,
            use_obs_norm=True,
            invalid_handling=mode,  # type: ignore[arg-type]
        )
        res = train_four_state_ppo(env, num_iters=3, horizon=8, cfg=cfg, seed=42)
        assert res["attempted_env_steps"] == 3 * 8 * 8
        assert res["valid_env_steps"] == res["attempted_env_steps"]
        tb = res["telemetry"]
        assert tb["total_control_steps"] == 24
        assert tb["final_masked_env_steps"] == 0
        assert tb["naconmax"] == 64


def test_scene_compiler_to_bucketed_env_interleaved_e2e() -> None:
    """Verify SceneCompiler -> HumaLabBucketedEnv with interleaved global env_ids (zero mock!)."""
    from humalab.scene import (
        ArticulatedPropSpec,
        BoxPropSpec,
        EnvAssetRecipe,
        FlatTerrainSpec,
        RoughHeightfieldSpec,
        SceneCompiler,
        compile_recipes_to_env,
    )

    # Deliberately interleave env_ids across 3 distinct topologies:
    #   even ids (0, 2, 4): flat pure loco
    #   id 1: rough hfield pure loco
    #   id 3, 5: flat + 2 boxes + articulated cart
    recipes = [
        EnvAssetRecipe(env_id=0, terrain=FlatTerrainSpec()),
        EnvAssetRecipe(env_id=1, terrain=RoughHeightfieldSpec(seed=7)),
        EnvAssetRecipe(env_id=2, terrain=FlatTerrainSpec()),
        EnvAssetRecipe(
            env_id=3,
            terrain=FlatTerrainSpec(),
            props=(BoxPropSpec(asset_id="b1"), BoxPropSpec(asset_id="b2"), ArticulatedPropSpec(asset_id="cart")),
        ),
        EnvAssetRecipe(env_id=4, terrain=FlatTerrainSpec()),
        EnvAssetRecipe(
            env_id=5,
            terrain=FlatTerrainSpec(),
            props=(BoxPropSpec(asset_id="b1"), BoxPropSpec(asset_id="b2"), ArticulatedPropSpec(asset_id="cart")),
        ),
    ]
    comp = SceneCompiler(max_tier1_slots=2)
    plans = comp.compile(recipes)
    assert len(plans) == 3
    specs = comp.to_bucket_specs(plans, enable_sim2real=False)
    assert sum(s.num_envs for s in specs) == 6
    # Verify per-bucket capacity tiers are distinct (flat < heavy prop+cart)
    flat_spec = [s for s in specs if s.terrain_kind == "flat" and s.num_tier1_box_slots == 0][0]
    heavy_spec = [s for s in specs if s.with_tier2_cart][0]
    assert flat_spec.nacon_per_world == 64 and flat_spec.njmax_per_world == 256
    assert heavy_spec.nacon_per_world > flat_spec.nacon_per_world
    assert heavy_spec.njmax_per_world > flat_spec.njmax_per_world

    # Execute real CPU MuJoCo physics end-to-end through compile_recipes_to_env (if G1 XML available)
    try:
        env = compile_recipes_to_env(recipes, compiler=comp, device="cpu", enable_sim2real=False)
    except FileNotFoundError:
        return  # Skip MuJoCo G1 instantiation if G1 asset XML not installed locally
    assert env.num_envs == 6
    assert len(env.envs) == 3
    assert not env._is_contiguous  # Interleaved recipes must engage O(N) gather/scatter!
    # Verify global_env_id mapping & episode_length_buf roundtrip preserve exact row identities
    for gid in range(6):
        b_idx, local_idx = env.map_global_env_idx(gid)
        assert env._bucket_gids_list[b_idx][local_idx] == gid
    probe_ep = torch.tensor([10, 21, 32, 43, 54, 65], dtype=torch.int32)
    env.episode_length_buf = probe_ep
    assert torch.equal(env.episode_length_buf, probe_ep)

    obs, ex = env.reset(seed=42)
    assert obs.shape == (6, env.num_obs)
    act = torch.zeros((6, env.num_actions))
    obs2, rew, term, trunc, ex2 = env.step(act)
    assert obs2.shape == (6, env.num_obs)
    assert rew.shape == (6,)
    assert ex2["step_valid_mask"].shape == (6,)
    summary = env.compile_summary()
    assert summary["num_buckets"] == 3
    assert summary["dof_world_reduction_pct"] > 0.0


def test_r1_gpu_telemetry_bit_exact_parity() -> None:
    """Verify R1 zero-sync inspect_step_gpu() is 100% bit-exact with synchronous inspect_step()."""
    from humalab.contact.telemetry import ContactHealthMonitor, OVERFLOW_BIT_NAMES

    N = 64
    for policy in ("bucket", "per_world"):
        mon_sync = ContactHealthMonitor(qacc_limit=5000.0, shared_pool_drop_policy=policy)
        mon_gpu = ContactHealthMonitor(qacc_limit=5000.0, shared_pool_drop_policy=policy)

        base_nefc = torch.full((N,), 32, dtype=torch.int32)
        base_qacc = torch.zeros((N, 6), dtype=torch.float32)
        base_ob = torch.zeros(N, dtype=torch.int32)

        q_spike = base_qacc.clone()
        q_spike[5, 2] = 6000.0
        q_nan = base_qacc.clone()
        q_nan[11, 1] = float("nan")
        ob_nefc = base_ob.clone()
        ob_nefc[2] = OVERFLOW_BIT_NAMES["NEFC"]
        ob_np = base_ob.clone()
        ob_np[9] = OVERFLOW_BIT_NAMES["NARROWPHASE"]
        nefc_high = base_nefc.clone()
        nefc_high[4] = 256

        steps = [
            (100, 4096, base_nefc, 256, base_qacc, base_ob),
            (4096, 4096, base_nefc, 256, base_qacc, base_ob),
            (200, 4096, nefc_high, 256, base_qacc, ob_nefc),
            (300, 4096, base_nefc, 256, q_spike, base_ob),
            (300, 4096, base_nefc, 256, q_nan, base_ob),
            (500, 4096, base_nefc, 256, base_qacc, ob_np),
        ]
        for nacon, nmax, nefc, njmax, qacc, ob in steps:
            hs = mon_sync.inspect_step(nacon, nmax, nefc, njmax, qacc, overflow_bits=ob)
            hg = mon_gpu.inspect_step_gpu(
                torch.tensor([nacon], dtype=torch.int32), nmax, nefc, njmax, qacc, overflow_bits=ob
            )
            assert torch.equal(hs["step_valid_mask"], hg["step_valid_mask"]), f"mask mismatch policy={policy}"
            assert bool(hs["shared_pool_overflow"]) == bool(hg["shared_pool_overflow_t"].item())

        rs = mon_sync.summarize_iteration()
        rg = mon_gpu.summarize_iteration()
        assert rs.total_control_steps == rg.total_control_steps == len(steps)
        assert rs.total_env_steps == rg.total_env_steps == len(steps) * N
        assert abs(rs.shared_pool_peak_ratio - rg.shared_pool_peak_ratio) < 1e-6
        assert abs(rs.per_world_nj_peak_ratio - rg.per_world_nj_peak_ratio) < 1e-6
        assert rs.shared_pool_overflow_steps == rg.shared_pool_overflow_steps
        assert rs.shared_pool_dropped_env_steps == rg.shared_pool_dropped_env_steps
        assert rs.capacity_full_steps == rg.capacity_full_steps
        assert rs.per_world_nj_overflow_count == rg.per_world_nj_overflow_count
        assert rs.nonfinite_qacc_count == rg.nonfinite_qacc_count
        assert rs.qacc_spike_count == rg.qacc_spike_count
        assert rs.per_world_anomaly_count == rg.per_world_anomaly_count
        assert rs.dropped_env_steps == rg.dropped_env_steps
        assert rs.native_overflow_events == rg.native_overflow_events
        assert rs.native_bit_world_counts == rg.native_bit_world_counts


def test_r3_cost_aware_bucket_coalescing_4topo_and_80_20() -> None:
    """Verify R3 cost-aware bucket coalescing merges flat+cart on 4-Topo (K=4->3) while keeping 80/20 at K=2."""
    from humalab.scene import (
        ArticulatedPropSpec,
        BoxPropSpec,
        EnvAssetRecipe,
        FlatTerrainSpec,
        RoughHeightfieldSpec,
        SceneCompiler,
        compile_recipes_to_env,
    )

    # 1. 4-Topo (60% flat, 20% rough, 10% flat+cart, 10% flat+12box) at N=4096
    n = 4096
    n0 = int(round(0.60 * n))
    n1 = int(round(0.20 * n))
    n2 = int(round(0.10 * n))
    n3 = n - n0 - n1 - n2
    recipes_4topo = []
    eid = 0
    for _ in range(n0):
        recipes_4topo.append(EnvAssetRecipe(env_id=eid, terrain=FlatTerrainSpec()))
        eid += 1
    for _ in range(n1):
        recipes_4topo.append(EnvAssetRecipe(env_id=eid, terrain=RoughHeightfieldSpec(seed=42)))
        eid += 1
    for _ in range(n2):
        recipes_4topo.append(
            EnvAssetRecipe(env_id=eid, terrain=FlatTerrainSpec(), props=(ArticulatedPropSpec(asset_id="cart"),))
        )
        eid += 1
    for _ in range(n3):
        boxes = tuple(BoxPropSpec(asset_id=f"box_{i}") for i in range(12))
        recipes_4topo.append(EnvAssetRecipe(env_id=eid, terrain=FlatTerrainSpec(), props=boxes))
        eid += 1

    comp = SceneCompiler(max_tier1_slots=2)
    raw_plans = comp.compile(recipes_4topo, enable_coalescing=False)
    assert len(raw_plans) == 4

    coal_plans = comp.compile(recipes_4topo, enable_coalescing=True, launch_cost_world_eq=1200.0)
    assert len(coal_plans) == 3, f"Expected K*=3 on 4-Topo, got {len(coal_plans)}"
    # Verify exact env_id permutation preserved
    all_ids = sorted(g for p in coal_plans for g in p.global_env_ids)
    assert all_ids == list(range(n))
    # Verify the merged bucket is flat+cart (n0+n2 envs, nv=37) with exact tier2_cart_active_mask
    merged = [p for p in coal_plans if p.coalesced_from == 2]
    assert len(merged) == 1
    assert merged[0].num_envs == n0 + n2
    assert merged[0].signature.nv == 37
    assert merged[0].tier2_cart_active_mask is not None
    assert sum(1 for x in merged[0].tier2_cart_active_mask if x) == n2
    assert sum(1 for x in merged[0].tier2_cart_active_mask if not x) == n0
    # Verify rough & 12-box stayed isolated!
    assert any(p.signature.terrain_signature.startswith("rough") and p.num_envs == n1 for p in coal_plans)
    assert any(p.signature.rigid_prop_slots == 12 and p.num_envs == n3 for p in coal_plans)
    # P0-2: Verify exact weighted contact-pool conservation across coalescing (ZERO bloat!)
    raw_nacon_sum = sum(p.signature.capacity_tier[0] for p in raw_plans)
    coal_nacon_sum = sum(p.signature.capacity_tier[0] for p in coal_plans)
    assert coal_nacon_sum == raw_nacon_sum, f"Coalescing bloated naconmax: {coal_nacon_sum} != {raw_nacon_sum}"

    # Verify R3 actively selects K*=1 when single-pool is cheaper (e.g. small N=256 with 98/2 Flat + 2-Box)
    n_small = 256
    recipes_small = [EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec()) for i in range(n_small - 5)]
    for i in range(n_small - 5, n_small):
        recipes_small.append(
            EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec(), props=(BoxPropSpec(asset_id="b0"), BoxPropSpec(asset_id="b1")))
        )
    plans_small = comp.compile(recipes_small, enable_coalescing=True, launch_cost_world_eq=1200.0)
    assert len(plans_small) == 1, f"Expected R3 to select K*=1 for small 98/2 workload, got {len(plans_small)}"

    # 2. 80/20 (80% flat, 20% 8box+cart) must NOT coalesce (physics bloat >> launch savings)
    n_f = int(round(0.80 * n))
    recipes_8020 = [EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec()) for i in range(n_f)]
    for i in range(n_f, n):
        props = tuple(BoxPropSpec(asset_id=f"box_{j}") for j in range(8)) + (ArticulatedPropSpec(asset_id="cart"),)
        recipes_8020.append(EnvAssetRecipe(env_id=i, terrain=FlatTerrainSpec(), props=props))
    plans_8020 = comp.compile(recipes_8020, enable_coalescing=True, launch_cost_world_eq=1200.0)
    assert len(plans_8020) == 2, f"80/20 should stay K*=2, got {len(plans_8020)}"

    # 3. End-to-end CPU parking verification if G1 XML is locally installed
    small_recipes = [
        EnvAssetRecipe(env_id=0, terrain=FlatTerrainSpec()),
        EnvAssetRecipe(env_id=1, terrain=FlatTerrainSpec(), props=(ArticulatedPropSpec(asset_id="cart"),)),
        EnvAssetRecipe(env_id=2, terrain=FlatTerrainSpec()),
        EnvAssetRecipe(env_id=3, terrain=RoughHeightfieldSpec(seed=1)),
    ]
    try:
        env = compile_recipes_to_env(
            small_recipes, compiler=comp, device="cpu", enable_sim2real=False, enable_coalescing=True, launch_cost_world_eq=50.0
        )
    except FileNotFoundError:
        return
    assert len(env.envs) == 2
    cart_bucket = [e for e in env.envs if e.tier2_cart_qpos_id is not None][0]
    cq = cart_bucket._qpos_t[:, cart_bucket.tier2_cart_qpos_id]
    active_mask = cart_bucket._tier2_cart_active_t
    assert active_mask is not None
    assert torch.allclose(cq[active_mask], torch.zeros_like(cq[active_mask]))
    assert torch.allclose(cq[~active_mask], torch.full_like(cq[~active_mask], 50.0))


def test_p0_long_horizon_parked_zero_contact_and_ppo_checkpoint_resume() -> None:
    """P0-3: Verify midair free boxes & +50m slide cart produce ZERO contacts over 2x max episode (24s = 1200 steps),
    and verify train_four_state_ppo profiling + checkpoint save/resume."""
    import tempfile
    from pathlib import Path
    import mujoco
    from humalab.core.sim_env import _inject_tier1_and_tier2_props, make_cartpole_env
    from humalab.train.hetero_ppo import PPOConfig, train_four_state_ppo

    # 1. Exact 24.0-second (2x 12s episode = 1200 control steps @ 50Hz, 4800 substeps) MuJoCo physics invariant:
    #    - Free-joint Tier-1 boxes pinned at z=500m each control step NEVER fall below 499.9m and have 0 contacts.
    #    - Slide-X Tier-2 cart parked at qpos=+50m NEVER moves vertically and has 0 contacts.
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.005
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 1.0]
    floor.contype = 1
    floor.conaffinity = 1
    _, box_geoms, cart_jname = _inject_tier1_and_tier2_props(spec, num_box_slots=2, with_cart=True)
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    box_qstarts = [int(mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")]) for s in range(2)]
    box_vstarts = [int(mjm.jnt_dofadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")]) for s in range(2)]
    cart_qid = int(mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, cart_jname)])
    mjd.qpos[cart_qid] = 50.0
    for step_i in range(1200):  # 24.0 seconds simulated time!
        for s, (qs, vs) in enumerate(zip(box_qstarts, box_vstarts)):
            mjd.qpos[qs : qs + 7] = [60.0 + 1.5 * s, 60.0, 500.0, 1.0, 0.0, 0.0, 0.0]
            mjd.qvel[vs : vs + 6] = 0.0
        for _ in range(4):
            mujoco.mj_step(mjm, mjd)
        assert int(mjd.ncon) == 0, f"Parked midair boxes / +50m cart generated {mjd.ncon} contacts at step {step_i}!"
        for qs in box_qstarts:
            assert float(mjd.qpos[qs + 2]) > 499.9, f"Midair box fell to z={mjd.qpos[qs + 2]}"
        assert float(mjd.qpos[cart_qid]) > 49.9, f"Parked cart drifted to x={mjd.qpos[cart_qid]}"

    # 2. Verify train_four_state_ppo profile_breakdown & checkpoint save/resume
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = str(Path(td) / "ppo_ckpt.pt")
        env = make_cartpole_env(num_envs=8, device="cpu")
        cfg = PPOConfig(
            obs_dim=env.num_obs,
            critic_obs_dim=env.num_privileged_obs,
            action_dim=env.num_actions,
            hidden_dims=(32, 32),
            num_epochs=2,
            num_minibatches=2,
            use_obs_norm=True,
        )
        res1 = train_four_state_ppo(env, num_iters=2, horizon=8, cfg=cfg, seed=42, profile=True, checkpoint_path=ckpt_p, checkpoint_every=2)
        assert Path(ckpt_p).exists()
        assert "env_step_ms_per_step" in res1["profile_breakdown"]
        assert "ppo_update_ms_per_step" in res1["profile_breakdown"]
        res2 = train_four_state_ppo(env, num_iters=4, horizon=8, cfg=cfg, seed=42, profile=True, resume_from=ckpt_p)
        assert len(res2["history"]) == 4
        assert res2["attempted_env_steps"] == 4 * 8 * 8


if __name__ == "__main__":
    test_telemetry_root_cause_separation_and_drop_policies()
    test_ppo_four_state_vs_zero_rew_term_sign_flip_and_pre_gae_finite()
    test_train_four_state_ppo_end_to_end_cpu_smoke()
    test_scene_compiler_to_bucketed_env_interleaved_e2e()
    test_r1_gpu_telemetry_bit_exact_parity()
    test_r3_cost_aware_bucket_coalescing_4topo_and_80_20()
    test_p0_long_horizon_parked_zero_contact_and_ppo_checkpoint_resume()
    print("ALL_GO_NOGO_PLUMBING_TESTS_PASSED")
