"""End-to-end verification tests for HumaLab v0.1 MVP."""

from __future__ import annotations

import unittest

import torch

from humalab.benchmarks import BenchmarkConfig, compute_curve_aucs, format_comparison_markdown, get_isaaclab_aligned_command
from humalab.contact import (
    AsymmetricCriticContactBundle,
    ContactHealthMonitor,
    FootPrimitiveContactKernel,
    GAEOverflowGuard,
    Heightfield25DAtlas,
    HysteresisContactState,
    SmoothContactFeatures,
    WindowedImpulseBuffer,
)
from humalab.meta import (
    ColdStartForkedRegretEstimator,
    KLConstrainedBoltzmannMetaGenerator,
    RecipeCatalog,
)
from humalab.refiner import run_three_way_ablation
from humalab.scene import (
    ArticulatedPropSpec,
    BoxPropSpec,
    BucketedMultiGraphRuntime,
    EnvAssetRecipe,
    FlatTerrainSpec,
    NarrowStairsSpec,
    RoughHeightfieldSpec,
    SceneCompiler,
    WallClockBucketScheduler,
)


class TestSceneCompilerAndRuntime(unittest.TestCase):
    def _make_mixed_recipes(self, n_loco: int = 16, n_box: int = 16, n_cart: int = 8):
        recipes = []
        eid = 0
        for i in range(n_loco):
            recipes.append(
                EnvAssetRecipe(
                    env_id=eid,
                    terrain=NarrowStairsSpec(step_height=0.14 + 0.02 * (i % 3)),
                    props=(),
                    robot_payload_kg=float(i % 4),
                )
            )
            eid += 1
        for i in range(n_box):
            # Mix 1-box and 2-box envs -> both should land in the SAME Tier 1 slot bucket (max_tier1_slots=2)
            props = (BoxPropSpec(asset_id="box_small", mass_kg=2.5),) if i % 2 == 0 else (
                BoxPropSpec(asset_id="box_small", mass_kg=2.5),
                BoxPropSpec(asset_id="box_heavy", half_extents=(0.20, 0.16, 0.16), mass_kg=5.0),
            )
            recipes.append(
                EnvAssetRecipe(
                    env_id=eid,
                    terrain=RoughHeightfieldSpec(seed=i),
                    props=props,
                )
            )
            eid += 1
        for _ in range(n_cart):
            recipes.append(
                EnvAssetRecipe(
                    env_id=eid,
                    terrain=FlatTerrainSpec(),
                    props=(ArticulatedPropSpec(asset_id="push_cart", dof=2),),
                )
            )
            eid += 1
        return recipes

    def test_three_tier_bucketing_and_graph_cache_reuse(self):
        compiler = SceneCompiler(max_tier1_slots=2)
        runtime = BucketedMultiGraphRuntime(compiler=compiler, obs_dim=96)

        recipes_iter0 = self._make_mixed_recipes(16, 16, 8)
        stats0 = runtime.rebuild_at_iteration_boundary(recipes_iter0)
        # Expect exactly 3 buckets: pure locomotion (0 slots), rigid-box Tier 1 (2 slots), articulated cart Tier 2
        self.assertEqual(stats0["num_buckets"], 3)
        self.assertEqual(stats0["cache_misses"], 3)
        self.assertEqual(stats0["cache_hits"], 0)

        # Verify Tier 1 bucket holds both 1-box (slot1 disabled) and 2-box (both enabled) envs
        box_bucket = [b for b in runtime.active_buckets if b.num_slots == 2][0]
        self.assertEqual(box_bucket.num_envs, 16)
        self.assertEqual(int((box_bucket.slot_contype[:, 1] == 0).sum().item()), 8)
        self.assertEqual(int((box_bucket.slot_contype[:, 1] == 1).sum().item()), 8)

        # Reset-time Tier 1 slot rebinding must keep ALL buffer pointers identical (zero CUDA Graph recapture)
        new_vids = torch.zeros((4, 2), dtype=torch.long)
        new_vids[:, 0] = 2  # switch to heavy box
        box_bucket.rebind_slots_inplace(torch.tensor([0, 1, 2, 3]), new_vids)
        self.assertEqual(box_bucket.graph_capture_count, 1)
        self.assertTrue(torch.allclose(box_bucket.slot_body_mass[:4, 0], torch.full((4,), 5.0)))
        self.assertTrue(torch.all(box_bucket.slot_contype[:4, 1] == 0))

        # Next PPO iteration with updated recipes but same topology -> 100% Graph Cache HIT
        recipes_iter1 = self._make_mixed_recipes(16, 16, 8)
        stats1 = runtime.rebuild_at_iteration_boundary(recipes_iter1)
        self.assertEqual(stats1["cache_hits"], 3)
        self.assertEqual(stats1["cache_misses"], 0)

        # Unified rollout step across all 40 envs with identical single-embodiment action shape
        actions = torch.randn((40, 29))
        unified, bucket_results = runtime.step_all(actions)
        self.assertEqual(unified["obs"].shape, (40, 96))
        self.assertTrue(unified["step_valid_mask"].all())
        self.assertEqual(len(bucket_results), 3)

    def test_wall_clock_bucket_scheduler(self):
        alloc = WallClockBucketScheduler.recommend_world_counts(
            total_envs=4096,
            target_quotas={0: 0.5, 1: 0.35, 2: 0.15},
            measured_ms_per_world={0: 0.01, 1: 0.03, 2: 0.06},
        )
        self.assertEqual(sum(alloc.values()), 4096)
        self.assertGreater(alloc[0], alloc[1])
        self.assertGreater(alloc[1], alloc[2])


class TestContactKernelAndTelemetry(unittest.TestCase):
    def test_foot_sdf_kernel_exact_forward_and_cfd_backward(self):
        atlas = Heightfield25DAtlas(resolution=0.02, grid_hw=(64, 64), origin_xy=(-0.64, -0.64))
        flat_id = atlas.add_flat_tile(z0=0.0)
        stair_id = atlas.add_narrow_stairs_tile(start_x=0.10, step_height=0.16, step_depth=0.24, num_steps=3)

        kernel = FootPrimitiveContactKernel(atlas=atlas, foot_radius=0.015, cfd_d_cut=0.06)

        # Env 0 on flat tile hovering 3 cm above ground (d = 0.045 - 0.015 = 0.030m -> in CFD band)
        # Env 1 on stair tile penetrating 5 mm below step 1 (h = 0.16, z = 0.170 -> d = -0.005m)
        pts = torch.tensor(
            [
                [[0.0, 0.0, 0.045]],
                [[0.20, 0.0, 0.170]],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        vels = torch.tensor(
            [
                [[0.0, 0.0, -10.0]],  # Fast downward velocity -> should trigger speculative lookahead!
                [[0.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        tids = torch.tensor([flat_id, stair_id], dtype=torch.long)

        out = kernel.evaluate(pts, vels, tids, use_cfd_backward=True)

        # Forward invariance: hovering env 0 MUST have EXACTLY ZERO forward force!
        self.assertAlmostEqual(float(out.normal_forces[0, 0].item()), 0.0, places=6)
        self.assertFalse(bool(out.in_contact[0, 0].item()))
        # Speculative lookahead catches fast downward foot before tunneling
        self.assertTrue(bool(out.speculative_active[0, 0].item()))
        # Penetrating env 1 has positive hard contact force
        self.assertGreater(float(out.normal_forces[1, 0].item()), 15.0)

        # Backward CFD check: hovering env 0 receives NON-ZERO negative dF/dz (pushing foot downward increases force)
        loss = -out.normal_forces.sum()
        loss.backward()
        self.assertIsNotNone(pts.grad)
        self.assertGreater(float(pts.grad[0, 0, 2].item()), 0.0)  # +grad on z -> gradient descent lowers z!

    def test_contact_telemetry_and_strict_gae_guard(self):
        monitor = ContactHealthMonitor(qacc_limit=5000.0, drop_rate_alarm_threshold=1e-4)
        N = 4
        # Step 0: healthy
        h0 = monitor.inspect_step(
            nacon_used=20,
            naconmax=128,
            per_world_nefc=torch.tensor([20, 24, 18, 22]),
            njmax=128,
            qacc=torch.zeros((N, 10)),
            max_penetration=torch.full((N,), 0.002),
            foot_slip_speed=torch.full((N,), 0.05),
        )
        self.assertFalse(h0["shared_pool_overflow"])
        self.assertTrue(h0["step_valid_mask"].all())

        # Step 1: shared contact pool true overflow (nacon_used > naconmax, matching MJWarp 4.1)
        h1 = monitor.inspect_step(
            nacon_used=129,
            naconmax=128,
            per_world_nefc=torch.tensor([32, 32, 32, 32]),
            njmax=128,
            qacc=torch.zeros((N, 10)),
            max_penetration=torch.full((N,), 0.01),
            foot_slip_speed=torch.full((N,), 0.1),
        )
        self.assertTrue(h1["shared_pool_overflow"])
        self.assertFalse(h1["step_valid_mask"].any())
        report = monitor.summarize_iteration()
        self.assertTrue(report.needs_capacity_upgrade)
        self.assertTrue(report.drop_rate_alarm)

        # Verify GAEOverflowGuard:
        #   - Step 1 invalid (shared overflow) -> adv[1] == 0 AND does not leak into adv[0]!
        #   - Env 2 at Step 2 truncated -> bootstraps next_values; Env 3 terminated -> zero bootstrap!
        T = 3
        rewards = torch.ones((T, N))
        values = torch.full((T, N), 2.0)
        next_values = torch.full((T, N), 5.0)
        terminated = torch.zeros((T, N), dtype=torch.bool)
        truncated = torch.zeros((T, N), dtype=torch.bool)
        valid_mask = torch.ones((T, N), dtype=torch.bool)
        valid_mask[1, :] = False  # Shared pool overflow at t=1
        truncated[2, 2] = True
        terminated[2, 3] = True

        adv, _, loss_mask = GAEOverflowGuard.compute_gae(
            rewards, values, next_values, terminated, truncated, valid_mask, gamma=0.99, lam=0.95
        )
        self.assertTrue(torch.all(adv[1] == 0.0))
        self.assertFalse(loss_mask[1].any())
        # At t=0, because last_gae from t=1 was zeroed, adv[0] must equal single-step delta = 1 + 0.99*5 - 2 = 3.95
        self.assertTrue(torch.allclose(adv[0], torch.full((N,), 3.95), atol=1e-5))
        # At t=2, truncated env 2 bootstraps (3.95), terminated env 3 does NOT (1 - 2 = -1.0)
        self.assertAlmostEqual(float(adv[2, 2].item()), 3.95, places=4)
        self.assertAlmostEqual(float(adv[2, 3].item()), -1.0, places=4)

    def test_smooth_contact_features(self):
        hyst = HysteresisContactState(num_envs=2, num_feet=2, enter_force_n=25.0, exit_force_n=8.0)
        self.assertFalse(hyst.update(torch.tensor([[15.0, 0.0], [30.0, 5.0]]))[0, 0].item())
        self.assertTrue(hyst.state[1, 0].item())
        # Force drops to 12 N (above exit 8 N) -> stays True without chattering!
        self.assertTrue(hyst.update(torch.tensor([[15.0, 0.0], [12.0, 5.0]]))[1, 0].item())
        # Force drops to 5 N (below exit 8 N) -> transitions cleanly to False
        self.assertFalse(hyst.update(torch.tensor([[15.0, 0.0], [5.0, 5.0]]))[1, 0].item())

        imp = WindowedImpulseBuffer(num_envs=2, num_feet=2, window_steps=4, dt=0.005)
        for _ in range(4):
            val = imp.push_and_integrate(torch.full((2, 2), 100.0))
        self.assertAlmostEqual(float(val[0, 0].item()), 2.0, places=5)

        bundle = AsymmetricCriticContactBundle(
            raw_normal_forces=torch.zeros((2, 2)),
            penetration_depth=torch.zeros((2, 2)),
            foot_slip_speed=torch.zeros((2, 2)),
            signed_clearance=torch.zeros((2, 2)),
            friction_coeff=torch.full((2, 1), 0.8),
        )
        self.assertEqual(bundle.to_tensor().shape, (2, 9))
        self.assertGreater(float(SmoothContactFeatures.soft_contact_prob(torch.tensor(35.0)).item()), 0.8)


class TestThreeWayLocalRefinerAblation(unittest.TestCase):
    def test_narrow_stair_and_dual_arm_box_ablation(self):
        results = run_three_way_ablation(device="cpu")
        print("\n=== HumaLab Three-Way Local Refinement Ablation (Exact Target Hard Physics) ===")
        for name, res in results.items():
            print(
                f"[{name}] Nominal PPO: {res.nominal_cost:7.2f} | "
                f"Forked Zero-Order RS: {res.zo_metrics.refined_cost:7.2f} "
                f"(-{res.zo_metrics.cost_reduction:6.2f}, {res.zo_metrics.wall_ms:5.1f}ms, evals={res.zo_metrics.num_forward_evals}) | "
                f"Short-Horizon CFD: {res.cfd_metrics.refined_cost:7.2f} "
                f"(-{res.cfd_metrics.cost_reduction:6.2f}, {res.cfd_metrics.wall_ms:5.1f}ms, evals={res.cfd_metrics.num_forward_evals})"
            )
            # Both local refiners MUST strictly improve over nominal PPO under exact target hard physics
            self.assertTrue(res.zo_metrics.improved, f"ZO refiner failed to improve on {name}")
            self.assertTrue(res.cfd_metrics.improved, f"CFD refiner failed to improve on {name}")
            self.assertLess(res.zo_metrics.refined_cost, res.nominal_cost * 0.75)
            self.assertLess(res.cfd_metrics.refined_cost, res.nominal_cost * 0.75)


class _ToyForkPool:
    """Deterministic toy pool for CPU verification of ColdStartForkedRegretEstimator (serial & Batched-M)."""

    def __init__(self, nworld: int = 32, nu: int = 4) -> None:
        self.nworld = nworld
        self.nu = nu
        self.pos = torch.zeros(nworld)
        self.qpos = torch.zeros((nworld, 7))
        self.qvel = torch.zeros((nworld, 6))
        self.prev_act = torch.zeros((nworld, nu))
        self.phase_offset = torch.zeros(nworld)
        self.step_count = torch.zeros(nworld, dtype=torch.int32)
        self.target_h = torch.zeros(nworld)
        self.step_calls = 0

    def reset_uniform_recipe(self, recipe, cmd_vx: float = 0.6):
        self.target_h.fill_(float(recipe[0]))
        self.pos.zero_()
        self.qpos.zero_()
        self.qvel.zero_()
        self.prev_act.zero_()
        self.step_count.zero_()
        obs = self.pos.unsqueeze(-1).expand(self.nworld, 4).clone()
        return obs, obs.clone()

    def reset_batched_recipes(self, recipes, repeats_per_recipe: int, cmd_vx: float = 0.6):
        h_v = torch.tensor([float(r[0]) for r in recipes], dtype=torch.float32).repeat_interleave(repeats_per_recipe)
        assert h_v.numel() == self.nworld
        self.target_h.copy_(h_v)
        self.pos.zero_()
        self.qpos.zero_()
        self.qvel.zero_()
        self.prev_act.zero_()
        self.step_count.zero_()
        obs = self.pos.unsqueeze(-1).expand(self.nworld, 4).clone()
        return obs, obs.clone()

    def step_and_eval(self, actions: torch.Tensor):
        # Optimal action is a_0 == target_h * 5.0; impossible if target_h > 0.5
        self.step_calls += 1
        self.step_count += 1
        self.prev_act.copy_(actions)
        a0 = actions[:, 0]
        impossible = self.target_h > 0.5
        err = (a0 - self.target_h * 5.0) ** 2
        rew = torch.where(impossible, torch.full((self.nworld,), -1.0), torch.exp(-err * 4.0))
        term = torch.where(impossible, self.step_count >= 5, torch.zeros(self.nworld, dtype=torch.bool))
        self.pos = self.pos + 0.05 * rew
        self.qpos[:, 0] = self.pos
        obs = self.pos.unsqueeze(-1).expand(self.nworld, 4).clone()
        valid = torch.ones(self.nworld, dtype=torch.bool)
        return obs, obs.clone(), rew, term, valid

    def snapshot_world0(self):
        return {
            "pos": self.pos[0].clone(),
            "qpos": self.qpos[0].clone(),
            "qvel": self.qvel[0].clone(),
            "prev_act": self.prev_act[0].clone(),
            "step_count": self.step_count[0].clone(),
            "phase_offset": self.phase_offset[0].clone(),
        }

    def snapshot_worlds(self, world_ids):
        return [
            {
                "pos": self.pos[w].clone(),
                "qpos": self.qpos[w].clone(),
                "qvel": self.qvel[w].clone(),
                "prev_act": self.prev_act[w].clone(),
                "step_count": self.step_count[w].clone(),
                "phase_offset": self.phase_offset[w].clone(),
            }
            for w in world_ids
        ]

    def broadcast_snapshot(self, snap):
        self.pos[:] = snap["pos"]
        self.qpos[:] = snap["qpos"].unsqueeze(0)
        self.qvel[:] = snap["qvel"].unsqueeze(0)
        self.prev_act[:] = snap["prev_act"].unsqueeze(0)
        self.step_count[:] = snap["step_count"]
        self.phase_offset[:] = snap["phase_offset"]
        obs = self.pos.unsqueeze(-1).expand(self.nworld, 4).clone()
        return obs, obs.clone()

    def broadcast_batched_snapshots(self, snaps_per_recipe, repeats_per_recipe: int):
        self.pos.copy_(torch.stack([s["pos"] for s in snaps_per_recipe]).repeat_interleave(repeats_per_recipe))
        self.qpos.copy_(torch.stack([s["qpos"] for s in snaps_per_recipe], dim=0).repeat_interleave(repeats_per_recipe, dim=0))
        self.qvel.copy_(torch.stack([s["qvel"] for s in snaps_per_recipe], dim=0).repeat_interleave(repeats_per_recipe, dim=0))
        self.prev_act.copy_(torch.stack([s["prev_act"] for s in snaps_per_recipe], dim=0).repeat_interleave(repeats_per_recipe, dim=0))
        self.step_count.copy_(
            torch.stack([s["step_count"] for s in snaps_per_recipe]).repeat_interleave(repeats_per_recipe)
        )
        self.phase_offset.copy_(
            torch.stack([s["phase_offset"] for s in snaps_per_recipe]).repeat_interleave(repeats_per_recipe)
        )
        obs = self.pos.unsqueeze(-1).expand(self.nworld, 4).clone()
        return obs, obs.clone()


class TestColdStartMetaGenerator(unittest.TestCase):
    def test_kl_boltzmann_scale_invariance_and_frontier_shift(self):
        cat = RecipeCatalog.from_axes(
            [
                ("stair_h", [0.00, 0.05, 0.10, 0.15]),
                ("payload", [0.0, 2.0, 4.0, 6.0]),
            ]
        )
        self.assertEqual(cat.num_recipes, 16)

        torch.manual_seed(0)
        g1 = KLConstrainedBoltzmannMetaGenerator(cat.features, ctx_dim=4, kl_budget=0.50, trust_region_kl=0.25, max_step_alpha=1.0, max_buf=16)
        torch.manual_seed(0)
        g2 = KLConstrainedBoltzmannMetaGenerator(cat.features, ctx_dim=4, kl_budget=0.50, trust_region_kl=0.25, max_step_alpha=1.0, max_buf=16)

        ctx0 = torch.tensor([0.05, 0.1, 0.5, 0.0])
        ids = torch.arange(16)
        # Early stage: h=0.00 has highest regret, h=0.15 has lowest regret
        reg_early = (1.0 - cat.features[:, 0]) * 10.0
        for _ in range(3):
            st1 = g1.update(ids, reg_early, ctx0)
            st2 = g2.update(ids, reg_early * 500.0, ctx0)  # 500x larger reward scale!

        p1 = g1.probs(ctx0)
        p2 = g2.probs(ctx0)
        self.assertLessEqual(st1["kl"], 0.52)
        self.assertTrue(torch.allclose(p1, p2, atol=1e-3), "Meta-generator must be reward-scale invariant!")
        m1 = cat.marginal_probs(p1)["stair_h"]
        self.assertGreater(m1[0], m1[3] * 2.0, f"Expected early focus on h=0.00, got {m1}")

        # Later stage: frontier shifts to h=0.10..0.15 -> recency weighting must shift mass right!
        ctx1 = torch.tensor([0.70, 0.8, 0.95, 0.2])
        reg_late = cat.features[:, 0] * 10.0
        for _ in range(6):
            g1.update(ids, reg_late, ctx1)
        m_late = cat.marginal_probs(g1.probs(ctx1))["stair_h"]
        self.assertGreater(m_late[3], m_late[0] * 2.0, f"Expected late frontier shift to h=0.15, got {m_late}")

        # Strict step-to-step Trust Region test: even under a 180-deg adversarial regret flip,
        # KL(p_{k+1} || p_k) MUST stay <= trust_region_kl (prevents PPO RunningNorm shock!)
        g_tr = KLConstrainedBoltzmannMetaGenerator(cat.features, ctx_dim=4, kl_budget=0.55, trust_region_kl=0.04, max_step_alpha=0.35, max_buf=16)
        for _ in range(4):
            st_a = g_tr.update(ids, reg_early, ctx0)
            self.assertLessEqual(st_a["step_kl"], 0.041)
        p_before_flip = g_tr.probs(ctx0).clone()
        st_flip = g_tr.update(ids, reg_late, ctx0)
        self.assertLessEqual(st_flip["step_kl"], 0.041, f"Trust-region violated on flip: step_kl={st_flip['step_kl']}")
        # Single-step max marginal jump must stay bounded (no 0.13 -> 0.59 shock!)
        max_jump = float((g_tr.probs(ctx0) - p_before_flip).abs().max().item())
        self.assertLess(max_jump, 0.12)

        # Flat zero-variance regret must trigger SNR gate and stay uniform (no noise amplification!)
        g_flat = KLConstrainedBoltzmannMetaGenerator(cat.features, ctx_dim=4, kl_budget=0.50)
        st_flat = g_flat.update(ids, torch.full((16,), 3.14), ctx0)
        self.assertEqual(st_flat["snr_gated"], 1.0)
        self.assertEqual(st_flat["step_kl"], 0.0)
        self.assertLess(st_flat["kl"], 0.05, f"Flat regrets should stay near-uniform, got KL={st_flat['kl']}")

    def test_benchmark_suite_utilities(self):
        cfg = BenchmarkConfig(num_envs=4096, total_iters=1500)
        self.assertIn("Isaac-Velocity-Rough-G1-v0", get_isaaclab_aligned_command(cfg, rough=True))
        dummy = {
            "arm": "humalab_hetero",
            "build_time_s": 5.4,
            "pure_ctrl_fps": 84000.0,
            "e2e_ctrl_fps": 16500.0,
            "total_wall_s": 120.0,
            "refiner_frac_pct": 16.0,
            "curve": [
                {"iter": 0, "id": {"mean_progress": 0.18, "mean_return": 200.0}, "hard": {"mean_progress": 0.16, "mean_return": 190.0}},
                {"iter": 160, "id": {"mean_progress": 0.26, "mean_return": 280.0}, "hard": {"mean_progress": 0.24, "mean_return": 270.0}},
            ],
        }
        aucs = compute_curve_aucs(dummy["curve"])
        self.assertAlmostEqual(aucs["id_prog_auc"], 0.22, places=4)
        md = format_comparison_markdown([dummy])
        self.assertIn("humalab_hetero", md)

    def test_cold_start_forked_regret_estimator(self):
        torch.manual_seed(42)
        pool = _ToyForkPool(nworld=32, nu=4)
        est = ColdStartForkedRegretEstimator(K=32, cem_iters=2, horizon_nom=20, horizon_fork=12, anchor_lead=6)
        raw_cat = [(0.0,), (0.10,), (1.0,)]  # solved (a*=0), learnable (a*=0.5), impossible (>0.5)
        policy_zero = lambda obs, cobs: torch.zeros((obs.shape[0], 4))

        critic_calls = {"n": 0}

        def value_fn(obs, cobs):
            critic_calls["n"] += 1
            return obs[:, 0] * 2.0

        # 1. Default Pure G_H protocol MUST NOT call Critic value_fn at all!
        regs, _ = est.estimate_batch(pool, policy_zero, value_fn, torch.tensor([0, 1, 2]), raw_cat, device="cpu")
        self.assertEqual(critic_calls["n"], 0, "Default Pure G_H mode must not query Critic!")
        self.assertTrue(bool((regs >= 0.0).all().item()))
        self.assertGreater(float(regs[1].item()), float(regs[0].item()) + 1.0)
        self.assertGreater(float(regs[1].item()), float(regs[2].item()) + 1.0)
        serial_calls = pool.step_calls

        # 2. Batched-M single-graph pool (nworld = M * K = 96) cuts pool step launches ~3x with matching regret ranking
        torch.manual_seed(42)
        batched_pool = _ToyForkPool(nworld=3 * 32, nu=4)
        regs_b, nom_b = est.estimate_batch(
            batched_pool, policy_zero, value_fn, torch.tensor([0, 1, 2]), raw_cat, device="cpu"
        )
        self.assertEqual(critic_calls["n"], 0)
        self.assertLess(batched_pool.step_calls, serial_calls // 2)
        self.assertGreater(float(regs_b[1].item()), float(regs_b[0].item()) + 1.0)
        self.assertGreater(float(regs_b[1].item()), float(regs_b[2].item()) + 1.0)
        # Solved recipe (0) has highest nominal return; impossible recipe (2) has negative nominal return
        self.assertGreater(float(nom_b[0].item()), float(nom_b[1].item()))
        self.assertLess(float(nom_b[2].item()), 0.0)

        # 3. Optional EV-Gated Critic Bootstrap: blocked when EV <= 0.70, smoothly enabled when EV > 0.70
        est_boot = ColdStartForkedRegretEstimator(
            K=32, cem_iters=2, horizon_nom=20, horizon_fork=12, anchor_lead=6,
            use_bootstrap=True, bootstrap_ev_threshold=0.70,
        )
        self.assertAlmostEqual(est_boot._effective_bootstrap_alpha(value_fn, critic_ev=0.50), 0.0, places=5)
        self.assertAlmostEqual(est_boot._effective_bootstrap_alpha(value_fn, critic_ev=0.85), 0.5, places=5)
        self.assertAlmostEqual(est_boot._effective_bootstrap_alpha(value_fn, critic_ev=1.00), 1.0, places=5)
        est_boot.estimate_batch(
            batched_pool, policy_zero, value_fn, torch.tensor([0, 1, 2]), raw_cat, device="cpu", critic_ev=0.40
        )
        self.assertEqual(critic_calls["n"], 0, "EV below threshold must keep Critic gated off!")
        est_boot.estimate_batch(
            batched_pool, policy_zero, value_fn, torch.tensor([0, 1, 2]), raw_cat, device="cpu", critic_ev=0.90
        )
        self.assertGreater(critic_calls["n"], 0, "EV above threshold must activate optional Critic bootstrap!")

    def test_rsl_rl_vec_env_wrapper_zero_invasive_hook(self):
        from humalab.envs import HumaLabRslRlVecEnv

        class _StubMetaEnv:
            num_envs = 8
            obs_dim = 10
            critic_obs_dim = 14
            action_dim = 4
            device = torch.device("cpu")
            mode = "meta"

            def __init__(self):
                self.meta_calls = 0

            def reset(self):
                return torch.zeros((8, 10)), {"critic_obs": torch.zeros((8, 14))}

            def step(self, actions):
                return (
                    torch.zeros((8, 10)),
                    torch.ones(8),
                    torch.zeros(8, dtype=torch.bool),
                    torch.zeros(8, dtype=torch.bool),
                    {"critic_obs": torch.zeros((8, 14)), "step_valid_mask": torch.ones(8, dtype=torch.bool)},
                )

            def on_iteration_end(self, policy_fn, value_fn=None):
                self.meta_calls += 1
                _ = policy_fn(torch.zeros((2, 10)), torch.zeros((2, 14)))
                return {"iter": self.meta_calls}

        stub = _StubMetaEnv()
        vec = HumaLabRslRlVecEnv(stub, num_steps_per_env=4, max_episode_length=50)
        vec.attach_callbacks(
            policy_fn=lambda o, co: torch.zeros((o.shape[0], 4)),
            value_fn=lambda o, co: torch.zeros(o.shape[0]),
        )
        for _ in range(8):
            _, rew, dones, extras = vec.step(torch.zeros((8, 4)))
            self.assertEqual(rew.shape, (8,))
            self.assertEqual(dones.shape, (8,))
            self.assertIn("time_outs", extras)
        self.assertEqual(stub.meta_calls, 2)

    def test_frontier_state_harvester_and_skrl_wrapper(self):
        from humalab.meta import BatchedFrontierStateHarvester, FrontierStatePool

        torch.manual_seed(7)
        batched_pool = _ToyForkPool(nworld=3 * 32, nu=4)
        fpool = FrontierStatePool(capacity=16, device="cpu")
        harvester = BatchedFrontierStateHarvester(
            K=32, cem_iters=2, horizon_nom=16, horizon_fork=12, anchor_lead=6,
            harvest_offset=4, min_regret_gain=1.0, min_forward_dx=0.05,
        )
        raw_cat = [(0.0,), (0.10,), (1.0,)]  # 0=solved, 1=learnable frontier, 2=impossible
        policy_zero = lambda obs, cobs: torch.zeros((obs.shape[0], 4))
        stats = harvester.harvest_batch(
            batched_pool, policy_zero, torch.tensor([0, 1, 2]), raw_cat, fpool, device="cpu"
        )
        # Only learnable recipe (index 1) should be harvested; impossible (2) fails alive filter, solved (0) fails regret filter!
        self.assertGreaterEqual(stats["harvested_now"], 1)
        self.assertEqual(len(fpool), stats["harvested_now"])
        rids, states = fpool.sample_batch(4)
        self.assertTrue(bool((rids == 1).all().item()))
        self.assertEqual(states["qpos"].shape, (4, 7))


if __name__ == "__main__":
    unittest.main()
