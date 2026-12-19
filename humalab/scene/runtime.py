"""Bucketed Multi-Graph Runtime with zero-recapture reset slot rebinding and wall-clock scheduling."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .compiler import AssetAtlas, BucketCompilePlan, SceneCompiler, TopologySignature
from .recipe import EnvAssetRecipe


@dataclass
class BucketStepResult:
    """Output of a single simulation step for one homogeneous bucket."""

    bucket_id: int
    global_env_ids: torch.Tensor      # [N_b]
    obs: torch.Tensor                 # [N_b, obs_dim] (identical across all buckets)
    rewards: torch.Tensor             # [N_b]
    terminated: torch.Tensor          # [N_b] bool (true task failure, no bootstrap)
    truncated: torch.Tensor           # [N_b] bool (time-limit or per-world anomaly, DO bootstrap)
    shared_pool_overflow: bool        # True -> invalidate bucket step in GAE
    step_wall_ms: float
    nacon_used: int
    naconmax: int
    per_world_nefc: torch.Tensor      # [N_b]
    njmax: int


class BucketRuntime:
    """Holds one homogeneous Model/Data/CUDA Graph instance + pre-allocated Tier 1 slot buffers.

    In production GPU mode, `step()` replays a captured `wp.ScopedCapture` CUDA Graph over
    `mujoco_warp.Model` / `mujoco_warp.Data`. Here we mirror the exact buffer layout and
    in-place pointer-stability contract so unit tests verify zero-recapture rebinding on CPU/GPU.
    """

    def __init__(
        self,
        plan: BucketCompilePlan,
        atlas_tables: Dict[str, torch.Tensor],
        obs_dim: int = 96,
        device: torch.device | str = "cpu",
    ) -> None:
        self.plan = plan
        self.signature: TopologySignature = plan.signature
        self.device = torch.device(device)
        self.num_envs = plan.num_envs
        self.obs_dim = obs_dim
        self.num_slots = plan.signature.rigid_prop_slots
        self.naconmax, self.njmax = plan.signature.capacity_tier

        self.global_env_ids = torch.tensor(plan.global_env_ids, dtype=torch.long, device=self.device)
        self.atlas_tables = atlas_tables

        # Pre-allocated device buffers (pointers stay fixed across CUDA Graph lifetime)
        self.slot_variant_ids = torch.tensor(plan.slot_variant_ids, dtype=torch.long, device=self.device)
        self.slot_geom_dataid = torch.zeros((self.num_envs, self.num_slots), dtype=torch.int32, device=self.device)
        self.slot_geom_rbound = torch.zeros((self.num_envs, self.num_slots), dtype=torch.float32, device=self.device)
        self.slot_body_mass = torch.zeros((self.num_envs, self.num_slots), dtype=torch.float32, device=self.device)
        self.slot_body_inertia = torch.zeros((self.num_envs, self.num_slots, 3), dtype=torch.float32, device=self.device)
        self.slot_contype = torch.zeros((self.num_envs, self.num_slots), dtype=torch.int32, device=self.device)
        self.slot_conaffinity = torch.zeros((self.num_envs, self.num_slots), dtype=torch.int32, device=self.device)

        # Tier 0 batched parameters
        self.payload_kg = torch.tensor(plan.tier0_payload_kg, dtype=torch.float32, device=self.device)
        self.friction = torch.tensor(plan.tier0_friction, dtype=torch.float32, device=self.device)
        self.solref = torch.tensor(plan.tier0_solref, dtype=torch.float32, device=self.device)

        # Minimal state buffers
        self.qpos = torch.zeros((self.num_envs, self.signature.nq), dtype=torch.float32, device=self.device)
        self.qvel = torch.zeros((self.num_envs, self.signature.nv), dtype=torch.float32, device=self.device)

        # Track pointer identity to assert zero-recapture invariant during reset rebinding
        self.is_mock_backend = True
        self._captured_data_ptrs = self._snapshot_ptrs()
        self.graph_capture_count = 1  # Logical mock capture count (not a real GPU CUDA Graph; see is_mock_backend)

        if self.num_slots > 0:
            all_local = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            self.rebind_slots_inplace(all_local, self.slot_variant_ids.clone())

    def _snapshot_ptrs(self) -> Tuple[int, ...]:
        return (
            self.slot_geom_dataid.data_ptr(),
            self.slot_geom_rbound.data_ptr(),
            self.slot_body_mass.data_ptr(),
            self.slot_body_inertia.data_ptr(),
            self.slot_contype.data_ptr(),
            self.slot_conaffinity.data_ptr(),
            self.payload_kg.data_ptr(),
            self.friction.data_ptr(),
            self.solref.data_ptr(),
            self.qpos.data_ptr(),
            self.qvel.data_ptr(),
        )

    def rebind_tier0_and_reset_inplace(self, plan: BucketCompilePlan, reset_state: bool = True) -> None:
        """Atomically refresh Tier 0 batched params (and optionally reset qpos/qvel) without changing pointers (P0-N05)."""
        self.payload_kg.copy_(torch.tensor(plan.tier0_payload_kg, dtype=torch.float32, device=self.device))
        self.friction.copy_(torch.tensor(plan.tier0_friction, dtype=torch.float32, device=self.device))
        self.solref.copy_(torch.tensor(plan.tier0_solref, dtype=torch.float32, device=self.device))
        if reset_state:
            self.qpos.zero_()
            self.qvel.zero_()
        self.assert_graph_pointers_stable()

    def assert_graph_pointers_stable(self) -> None:
        if self._snapshot_ptrs() != self._captured_data_ptrs:
            raise RuntimeError("Device buffer pointer changed! CUDA Graph capture would be invalidated.")

    def rebind_slots_inplace(self, local_env_ids: torch.Tensor, new_variant_ids: torch.Tensor) -> None:
        """Atomically update Tier 1 prop slot bindings & derived fields WITHOUT breaking CUDA Graph.

        Args:
            local_env_ids: [K] indices within this bucket being reset.
            new_variant_ids: [K, num_slots] target VariantRecord IDs (0 = EMPTY slot).
        """
        if self.num_slots == 0 or local_env_ids.numel() == 0:
            return
        if new_variant_ids.shape != (local_env_ids.numel(), self.num_slots):
            raise ValueError(f"Expected variant shape {(local_env_ids.numel(), self.num_slots)}, got {new_variant_ids.shape}")

        # In-place updates preserve every GPU buffer address
        self.slot_variant_ids[local_env_ids] = new_variant_ids
        self.slot_geom_dataid[local_env_ids] = self.atlas_tables["geom_dataid"][new_variant_ids]
        self.slot_geom_rbound[local_env_ids] = self.atlas_tables["geom_rbound"][new_variant_ids]
        self.slot_body_mass[local_env_ids] = self.atlas_tables["body_mass"][new_variant_ids]
        self.slot_body_inertia[local_env_ids] = self.atlas_tables["body_inertia"][new_variant_ids]
        self.slot_contype[local_env_ids] = self.atlas_tables["contype"][new_variant_ids]
        self.slot_conaffinity[local_env_ids] = self.atlas_tables["conaffinity"][new_variant_ids]

        self.assert_graph_pointers_stable()

    def step(self, actions: torch.Tensor) -> BucketStepResult:
        """Advance bucket by one control step (placeholder physics stub when MJWarp is absent)."""
        t0 = time.perf_counter()
        self.assert_graph_pointers_stable()

        # Simple smooth dynamics proxy for local CPU smoke testing
        nu = self.signature.nu
        self.qvel[:, :nu] = 0.9 * self.qvel[:, :nu] + 0.1 * actions
        self.qpos[:, :nu] = self.qpos[:, :nu] + 0.02 * self.qvel[:, :nu]

        obs = torch.zeros((self.num_envs, self.obs_dim), dtype=torch.float32, device=self.device)
        k = min(self.obs_dim, nu)
        obs[:, :k] = self.qpos[:, :k]

        active_slots = (self.slot_contype > 0).sum(dim=1) if self.num_slots > 0 else torch.zeros(self.num_envs, dtype=torch.long)
        per_world_con = 8 + 6 * active_slots
        per_world_nefc = (32 + 24 * active_slots).to(torch.int32)
        nacon_used = int(per_world_con.sum().item())

        rewards = -0.05 * (actions ** 2).sum(dim=-1)
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        return BucketStepResult(
            bucket_id=self.plan.bucket_id,
            global_env_ids=self.global_env_ids,
            obs=obs,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            shared_pool_overflow=(nacon_used >= self.naconmax),
            step_wall_ms=wall_ms,
            nacon_used=nacon_used,
            naconmax=self.naconmax,
            per_world_nefc=per_world_nefc,
            njmax=self.njmax,
        )


class WallClockBucketScheduler:
    """Computes wall-clock balanced env allocations across heterogeneous buckets.

    Prevents cheap flat-ground buckets from starving slow loco-manipulation buckets
    or idling on stragglers.
    """

    @staticmethod
    def recommend_world_counts(
        total_envs: int,
        target_quotas: Dict[int, float],
        measured_ms_per_world: Dict[int, float],
        min_envs_per_bucket: int = 16,
    ) -> Dict[int, int]:
        """Allocate world counts so each bucket contributes near its target quota without wall-clock stall."""
        if not target_quotas:
            return {}
        buckets = list(target_quotas.keys())
        k = len(buckets)
        if total_envs < k:
            raise ValueError(f"total_envs={total_envs} cannot satisfy {k} active buckets (need >= {k}).")
        eff_min = min(int(min_envs_per_bucket), total_envs // k)

        # Normalize target quotas
        q_sum = sum(target_quotas.values())
        norm_q = {b: q / max(1e-12, q_sum) for b, q in target_quotas.items()}

        # Weight worlds inversely to per-world compute cost while respecting target sample quota
        raw_weights = {
            b: norm_q[b] / max(1e-6, measured_ms_per_world.get(b, 1.0)) ** 0.5
            for b in norm_q
        }
        w_sum = sum(raw_weights.values())

        # Constrained integer allocation guaranteeing sum(alloc.values()) == total_envs (N18)
        alloc: Dict[int, int] = {b: eff_min for b in buckets}
        surplus = total_envs - eff_min * k
        if surplus > 0:
            exact = {b: surplus * raw_weights[b] / max(1e-12, w_sum) for b in buckets}
            floors = {b: int(exact[b]) for b in buckets}
            for b in buckets:
                alloc[b] += floors[b]
            rem = surplus - sum(floors.values())
            for b in sorted(buckets, key=lambda x: exact[x] - floors[x], reverse=True)[:rem]:
                alloc[b] += 1
        return alloc


class BucketedMultiGraphRuntime:
    """Top-level multi-bucket runtime with TopologySignature Graph Cache and unified rollout view."""

    def __init__(
        self,
        compiler: SceneCompiler,
        obs_dim: int = 96,
        device: torch.device | str = "cpu",
    ) -> None:
        self.compiler = compiler
        self.obs_dim = obs_dim
        self.device = torch.device(device)
        self.graph_cache: Dict[TopologySignature, BucketRuntime] = {}
        self.active_buckets: List[BucketRuntime] = []
        self.total_envs = 0
        self._env_to_bucket: Dict[int, Tuple[int, int]] = {}  # global_env_id -> (bucket_idx, local_idx)

    def rebuild_at_iteration_boundary(
        self,
        recipes: Sequence[EnvAssetRecipe],
        probe_overrides: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, int]:
        """Re-specialize buckets at a PPO iteration boundary, reusing cached graphs whenever possible."""
        plans = self.compiler.compile(recipes, probe_overrides=probe_overrides)
        atlas_tables = self.compiler.atlas.to_device_tables(self.device)

        cache_hits = 0
        cache_misses = 0
        new_active: List[BucketRuntime] = []
        self._env_to_bucket.clear()

        for b_idx, plan in enumerate(plans):
            cached = self.graph_cache.get(plan.signature)
            if cached is not None and cached.num_envs == plan.num_envs:
                # Cache hit! Reuse existing buffers/graph, migrate or reset dynamic state, and rebind Tier 0 & Tier 1 (P0-N05)
                old_ids = cached.global_env_ids.tolist()
                new_ids = list(plan.global_env_ids)
                same_order = (old_ids == new_ids)
                cached.plan = plan
                cached.atlas_tables = atlas_tables
                cached.global_env_ids.copy_(torch.tensor(new_ids, dtype=torch.long, device=self.device))
                cached.rebind_tier0_and_reset_inplace(plan, reset_state=(not same_order))
                if cached.num_slots > 0:
                    local_all = torch.arange(cached.num_envs, dtype=torch.long, device=self.device)
                    new_vids = torch.tensor(plan.slot_variant_ids, dtype=torch.long, device=self.device)
                    cached.rebind_slots_inplace(local_all, new_vids)
                runtime = cached
                cache_hits += 1
            else:
                runtime = BucketRuntime(plan=plan, atlas_tables=atlas_tables, obs_dim=self.obs_dim, device=self.device)
                self.graph_cache[plan.signature] = runtime
                cache_misses += 1

            new_active.append(runtime)
            for local_idx, gid in enumerate(plan.global_env_ids):
                self._env_to_bucket[gid] = (b_idx, local_idx)

        self.active_buckets = new_active
        self.total_envs = len(recipes)
        return {"num_buckets": len(new_active), "cache_hits": cache_hits, "cache_misses": cache_misses}

    def step_all(self, global_actions: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], List[BucketStepResult]]:
        """Dispatch single-embodiment actions to all buckets and scatter back into unified rollout tensors."""
        obs_out = torch.empty((self.total_envs, self.obs_dim), dtype=torch.float32, device=self.device)
        rew_out = torch.empty((self.total_envs,), dtype=torch.float32, device=self.device)
        term_out = torch.empty((self.total_envs,), dtype=torch.bool, device=self.device)
        trunc_out = torch.empty((self.total_envs,), dtype=torch.bool, device=self.device)
        step_valid_mask = torch.ones((self.total_envs,), dtype=torch.bool, device=self.device)

        written_count = torch.zeros((self.total_envs,), dtype=torch.int32, device=self.device)

        results: List[BucketStepResult] = []
        for bucket in self.active_buckets:
            gids = bucket.global_env_ids
            b_res = bucket.step(global_actions[gids])
            results.append(b_res)

            obs_out[gids] = b_res.obs
            rew_out[gids] = b_res.rewards
            term_out[gids] = b_res.terminated
            trunc_out[gids] = b_res.truncated
            written_count.index_add_(0, gids, torch.ones_like(gids, dtype=torch.int32))
            if b_res.shared_pool_overflow:
                step_valid_mask[gids] = False

        if not bool((written_count == 1).all().item()):
            raise RuntimeError(
                f"Bucket scatter invariant violated: expected every env row written once, got counts={written_count.tolist()[:16]}"
            )

        unified = {
            "obs": obs_out,
            "rewards": rew_out,
            "terminated": term_out,
            "truncated": trunc_out,
            "step_valid_mask": step_valid_mask,
        }
        return unified, results
