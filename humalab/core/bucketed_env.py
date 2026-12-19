"""End-to-End Tier-1 / Tier-2 Bucketed Multi-Graph Heterogeneous Training Environment (Lagrange v1.4).

Executes multiple heterogeneous MuJoCo Warp topology buckets concurrently across dedicated
non-default Torch/Warp stream pairs using TRUE two-phase asynchronous submission:
  Phase 1: Launch physics CUDA Graphs for ALL buckets asynchronously (zero host sync in loop).
  Phase 2: Wait per-bucket completion events, finalize rewards/health/resets, and merge tensors
           (including amp_transition, step_valid_mask, final_obs, final_critic_obs, overflow_bits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .capabilities import MJWarpCapabilities, StepResult, resolve_backend_and_device
from .sim_env import HumaLabManagerEnv, make_g1_29dof_locomotion_env


@dataclass
class BucketSpec:
    """Declarative specification for one homogeneous topology bucket."""

    name: str
    num_envs: int
    terrain_kind: str = "flat"
    num_tier1_box_slots: int = 0
    with_tier2_cart: bool = False
    enable_sim2real: bool = True
    # Per-bucket contact/constraint capacity & drop policy (wired directly into MJWarp make_data!)
    nacon_per_world: int = 72
    njmax_per_world: int = 384
    naconmax_override: Optional[int] = None
    shared_pool_drop_policy: str = "bucket"
    seed: Optional[int] = None
    global_env_ids: Optional[List[int]] = None
    tier2_cart_active_mask: Optional[List[bool]] = None
    tier1_active_slots_per_env: Optional[List[int]] = None
    inactive_asset_policy: str = "parked"
    use_fused_control_graph: bool = True


class HumaLabBucketedEnv:
    """End-to-end Multi-Stream Bucketed Multi-Graph GPU RL Environment."""

    def __init__(
        self,
        buckets: Sequence[BucketSpec],
        device: str = "cuda:0",
        xml_path: Optional[str] = None,
        shared_stream: bool = False,
        sync_log: bool = False,
        env_factory: Optional[Callable[[int, BucketSpec, Optional[torch.cuda.Stream]], HumaLabManagerEnv]] = None,
    ) -> None:
        if len(buckets) == 0:
            raise ValueError("HumaLabBucketedEnv requires at least one BucketSpec.")
        self.bucket_specs = list(buckets)
        self.caps: MJWarpCapabilities = resolve_backend_and_device(device)
        self.use_gpu = self.caps.backend == "mjwarp"
        self.device = self.caps.device
        self.sync_log = bool(sync_log)

        self.envs: List[HumaLabManagerEnv] = []
        self.torch_streams: List[Optional[torch.cuda.Stream]] = []
        self.streams: List[Any] = []
        self.slices: List[slice] = []
        self.compile_plans: List[Any] = []

        shared_ts = torch.cuda.Stream(device=self.device) if (self.use_gpu and shared_stream) else None
        offset = 0
        raw_gids_list: List[List[int]] = []
        for b_idx, spec in enumerate(self.bucket_specs):
            ts = shared_ts if shared_stream else (torch.cuda.Stream(device=self.device) if self.use_gpu else None)
            if env_factory is not None:
                env = env_factory(b_idx, spec, ts)
            else:
                env = make_g1_29dof_locomotion_env(
                    num_envs=spec.num_envs,
                    terrain_kind=spec.terrain_kind,
                    num_tier1_box_slots=spec.num_tier1_box_slots,
                    with_tier2_cart=spec.with_tier2_cart,
                    device=str(self.device),
                    xml_path=xml_path,
                    enable_sim2real=spec.enable_sim2real,
                    torch_stream=ts,
                    nacon_per_world=spec.nacon_per_world,
                    njmax_per_world=spec.njmax_per_world,
                    naconmax_override=spec.naconmax_override,
                    shared_pool_drop_policy=spec.shared_pool_drop_policy,
                    tier2_cart_active_mask=spec.tier2_cart_active_mask,
                    tier1_active_slots_per_env=spec.tier1_active_slots_per_env,
                    inactive_asset_policy=spec.inactive_asset_policy,
                    use_fused_control_graph=spec.use_fused_control_graph,
                    seed=(spec.seed if spec.seed is not None else 42 + b_idx),
                )
            self.envs.append(env)
            self.torch_streams.append(env.torch_stream)
            self.streams.append(env.wp_stream)
            self.slices.append(slice(offset, offset + spec.num_envs))
            if spec.global_env_ids is not None:
                if len(spec.global_env_ids) != spec.num_envs:
                    raise ValueError(
                        f"Bucket '{spec.name}' global_env_ids len ({len(spec.global_env_ids)}) != num_envs ({spec.num_envs})"
                    )
                raw_gids_list.append([int(g) for g in spec.global_env_ids])
            else:
                raw_gids_list.append(list(range(offset, offset + spec.num_envs)))
            offset += spec.num_envs

        self.num_envs = offset
        flat_gids = [g for sub in raw_gids_list for g in sub]
        if len(set(flat_gids)) != self.num_envs or (
            self.num_envs > 0 and (min(flat_gids) != 0 or max(flat_gids) != self.num_envs - 1)
        ):
            raise ValueError(
                f"Bucket global_env_ids must form a unique permutation of [0, {self.num_envs})."
            )
        self._is_contiguous = flat_gids == list(range(self.num_envs))
        self._bucket_gids_list: List[List[int]] = raw_gids_list
        self._bucket_gids_t: List[torch.Tensor] = [
            torch.tensor(gids, dtype=torch.long, device=self.device) for gids in raw_gids_list
        ]
        # Maps global_env_id -> row index in concatenated bucket order for O(N) GPU gather
        inv_perm = [0] * self.num_envs
        for cat_pos, gid in enumerate(flat_gids):
            inv_perm[gid] = cat_pos
        self._inv_perm_t = torch.tensor(inv_perm, dtype=torch.long, device=self.device)
        self._gid_to_bucket: Dict[int, Tuple[int, int]] = {}
        for b_idx, gids in enumerate(raw_gids_list):
            for local_idx, gid in enumerate(gids):
                self._gid_to_bucket[gid] = (b_idx, local_idx)

        self.num_actions = self.envs[0].num_actions
        self.num_obs = self.envs[0].num_obs
        self.num_privileged_obs = self.envs[0].num_privileged_obs
        self.max_episode_steps = self.envs[0].max_episode_steps
        self.dt = self.envs[0].dt

        for e in self.envs[1:]:
            if e.num_obs != self.num_obs or e.num_actions != self.num_actions:
                raise ValueError(
                    f"All buckets must expose identical obs/action dims: got {(e.num_obs, e.num_actions)} "
                    f"vs {(self.num_obs, self.num_actions)}"
                )

    @classmethod
    def from_recipes(
        cls,
        recipes: Sequence[Any],
        compiler: Optional[Any] = None,
        device: str = "cuda:0",
        xml_path: Optional[str] = None,
        enable_sim2real: bool = True,
        shared_pool_drop_policy: str = "bucket",
        shared_stream: bool = False,
        probe_overrides: Optional[Dict[str, Tuple[float, float]]] = None,
        enable_coalescing: bool = False,
        launch_cost_world_eq: float = 1200.0,
        max_buckets: Optional[int] = None,
        inactive_asset_policy: str = "midair",
        inactive_dof_cost_ratio: Optional[float] = None,
        vram_budget_mb: Optional[float] = None,
        sync_log: bool = False,
        seed: int = 42,
    ) -> "HumaLabBucketedEnv":
        """Compile a list of per-env EnvAssetRecipes directly into a live GPU/CPU multi-bucket env."""
        from ..scene.compiler import SceneCompiler

        comp = compiler if compiler is not None else SceneCompiler()
        return comp.compile_env(
            recipes=recipes,
            device=device,
            xml_path=xml_path,
            enable_sim2real=enable_sim2real,
            shared_pool_drop_policy=shared_pool_drop_policy,
            shared_stream=shared_stream,
            probe_overrides=probe_overrides,
            enable_coalescing=enable_coalescing,
            launch_cost_world_eq=launch_cost_world_eq,
            max_buckets=max_buckets,
            inactive_asset_policy=inactive_asset_policy,
            inactive_dof_cost_ratio=inactive_dof_cost_ratio,
            vram_budget_mb=vram_budget_mb,
            sync_log=sync_log,
            seed=seed,
        )

    def _merge_bucket_tensors(self, parts: List[torch.Tensor]) -> torch.Tensor:
        cat = torch.cat(parts, dim=0)
        return cat if self._is_contiguous else cat.index_select(0, self._inv_perm_t)

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self._merge_bucket_tensors([e.episode_length_buf for e in self.envs])

    @episode_length_buf.setter
    def episode_length_buf(self, values: torch.Tensor) -> None:
        if values.shape != (self.num_envs,):
            raise ValueError(f"Expected episode_length_buf shape ({self.num_envs},), got {tuple(values.shape)}")
        if self._is_contiguous:
            for e, sl in zip(self.envs, self.slices):
                e.episode_length_buf.copy_(values[sl].to(device=e.device, dtype=e.episode_length_buf.dtype))
        else:
            for e, gids in zip(self.envs, self._bucket_gids_t):
                e.episode_length_buf.copy_(values.index_select(0, gids.to(values.device)).to(device=e.device, dtype=e.episode_length_buf.dtype))

    def map_global_env_idx(self, global_idx: int) -> Tuple[int, int]:
        """Map a global env index (supporting negative indices) to (bucket_idx, local_idx)."""
        idx = global_idx if global_idx >= 0 else self.num_envs + global_idx
        if idx < 0 or idx >= self.num_envs:
            raise IndexError(f"global_idx {global_idx} out of range for num_envs={self.num_envs}")
        return self._gid_to_bucket[idx]

    def reset(self, seed: Optional[int] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
        pol_list: List[torch.Tensor] = []
        crit_list: List[torch.Tensor] = []
        for idx, e in enumerate(self.envs):
            obs, ex = e.reset(seed=(None if seed is None else seed + idx))
            pol_list.append(obs)
            crit_list.append(ex["observations"].get("critic", obs))
        policy_obs = self._merge_bucket_tensors(pol_list)
        critic_obs = self._merge_bucket_tensors(crit_list)
        return policy_obs, {"observations": {"policy": policy_obs, "critic": critic_obs}}

    def step(
        self,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        # Phase 1: Launch ALL buckets asynchronously on their dedicated non-default CUDA streams (P1-1)
        if self._is_contiguous:
            for env, sl in zip(self.envs, self.slices):
                env.step_launch_physics(actions[sl])
        else:
            for env, gids in zip(self.envs, self._bucket_gids_t):
                env.step_launch_physics(actions.index_select(0, gids.to(actions.device)))

        # Phase 2a (R1 zero-sync): wait each bucket's GPU event & compute health/rewards/dones on GPU without sync
        post_states = [env.step_post_physics_nosync() for env in self.envs]
        shared_ovf_t = post_states[0]["shared_overflow_t"].bool()
        for st in post_states[1:]:
            shared_ovf_t = shared_ovf_t | st["shared_overflow_t"].bool()
        use_zero_sync = (not self.sync_log) and all(env._can_masked_reset for env in self.envs)
        if not use_zero_sync:
            # ONE single batched GPU->CPU transfer for all K buckets: [any_done_0..K-1, shared_overflow_0..K-1]
            k = len(self.envs)
            packed_flags = torch.stack(
                [st["any_done_t"] for st in post_states] + [st["shared_overflow_t"] for st in post_states]
            ).detach().cpu().tolist()
            has_done_flags = [bool(x) for x in packed_flags[:k]]
            shared_ovf_flags = [bool(x) for x in packed_flags[k:]]
        else:
            has_done_flags = [False] * len(self.envs)
            shared_ovf_flags = [False] * len(self.envs)

        # Phase 2b: apply resets and compute next obs, merging full StepResult contract
        pol_list: List[torch.Tensor] = []
        crit_list: List[torch.Tensor] = []
        rew_list: List[torch.Tensor] = []
        term_list: List[torch.Tensor] = []
        trunc_list: List[torch.Tensor] = []
        tout_list: List[torch.Tensor] = []
        valid_list: List[torch.Tensor] = []
        fin_obs_list: List[torch.Tensor] = []
        fin_cobs_list: List[torch.Tensor] = []
        fin_mask_list: List[torch.Tensor] = []
        ovf_bits_list: List[torch.Tensor] = []
        amp_list: List[torch.Tensor] = []
        any_overflow = False
        merged_log: Dict[str, float] = {}

        for spec, env, st, has_done, sh_ovf in zip(
            self.bucket_specs, self.envs, post_states, has_done_flags, shared_ovf_flags
        ):
            if use_zero_sync:
                obs, rew, term, trunc, ex = env.step_apply_resets_and_obs_nosync(state=st)
            else:
                obs, rew, term, trunc, ex = env.step_apply_resets_and_obs(
                    state=st,
                    has_done=has_done,
                    shared_overflow=sh_ovf,
                    sync_log=self.sync_log,
                )
            pol_list.append(obs)
            crit_list.append(ex["observations"].get("critic", obs))
            rew_list.append(rew)
            term_list.append(term)
            trunc_list.append(trunc)
            tout_list.append(ex["time_outs"])
            valid_list.append(ex["step_valid_mask"])
            fin_obs_list.append(ex["final_obs"])
            fin_cobs_list.append(ex["final_critic_obs"])
            fin_mask_list.append(ex["final_obs_mask"])
            ovf_bits_list.append(ex["overflow_bits"])
            if "amp_transition" in ex and ex["amp_transition"] is not None:
                amp_list.append(ex["amp_transition"])
            any_overflow = any_overflow or sh_ovf
            for log_k, log_v in ex.get("log", {}).items():
                merged_log[f"{spec.name}/{log_k}"] = log_v

        policy_obs = self._merge_bucket_tensors(pol_list)
        critic_obs = self._merge_bucket_tensors(crit_list)
        rewards = self._merge_bucket_tensors(rew_list)
        terminated = self._merge_bucket_tensors(term_list)
        truncated = self._merge_bucket_tensors(trunc_list)
        time_outs = self._merge_bucket_tensors(tout_list)
        step_valid_mask = self._merge_bucket_tensors(valid_list)
        if any(has_done_flags):
            final_obs = self._merge_bucket_tensors(fin_obs_list)
            final_critic_obs = self._merge_bucket_tensors(fin_cobs_list)
        else:
            # No env finished in any bucket: alias policy_obs/critic_obs so PPO skips redundant merge & V(final_obs)!
            final_obs = policy_obs
            final_critic_obs = critic_obs
        final_obs_mask = self._merge_bucket_tensors(fin_mask_list)
        overflow_bits = self._merge_bucket_tensors(ovf_bits_list)
        amp_transition = self._merge_bucket_tensors(amp_list) if len(amp_list) == len(self.envs) else None

        step_result = StepResult(
            obs=policy_obs,
            critic_obs=critic_obs,
            reward=rewards,
            terminated=terminated,
            truncated=truncated,
            valid=step_valid_mask,
            final_obs=final_obs,
            final_critic_obs=final_critic_obs,
            final_obs_mask=final_obs_mask,
            overflow_bits=overflow_bits,
            amp_transition=amp_transition,
        )

        extras: Dict[str, Any] = {
            "observations": {"policy": policy_obs, "critic": critic_obs},
            "time_outs": time_outs,
            "step_valid_mask": step_valid_mask,
            "final_obs": final_obs,
            "final_critic_obs": final_critic_obs,
            "final_obs_mask": final_obs_mask,
            "overflow_bits": overflow_bits,
            "shared_pool_overflow": (None if use_zero_sync else any_overflow),
            "shared_pool_overflow_synced": (not use_zero_sync),
            "shared_pool_overflow_t": shared_ovf_t,
            "step_result": step_result,
            "log": merged_log,
        }
        if amp_transition is not None:
            extras["amp_transition"] = amp_transition
        return policy_obs, rewards, terminated, truncated, extras

    def graph_capture_counts(self) -> List[int]:
        return [e.graph_capture_count for e in self.envs]

    def drop_rate(self) -> float:
        return max(e.drop_rate() for e in self.envs)

    def reset_telemetry(self) -> None:
        for e in self.envs:
            e.reset_telemetry()

    def get_telemetry_breakdown(self) -> Dict[str, Any]:
        """Return per-bucket AND globally aggregated telemetry (never conflates worst-bucket with global)."""
        per_bucket: Dict[str, Any] = {}
        tot_env_steps = 0
        tot_masked = 0
        tot_native_fatal = 0
        tot_shared_drop_rows = 0
        for spec, e in zip(self.bucket_specs, self.envs):
            tb = e.get_telemetry_breakdown()
            per_bucket[spec.name] = tb
            tot_env_steps += int(tb["total_env_steps"])
            tot_masked += int(tb["final_masked_env_steps"])
            tot_native_fatal += int(tb["native_fatal_world_steps"])
            tot_shared_drop_rows += int(tb["shared_pool_dropped_env_steps"])
        return {
            "total_envs": self.num_envs,
            "total_naconmax": sum(e.naconmax for e in self.envs),
            "total_env_steps": tot_env_steps,
            "global_masked_env_steps": tot_masked,
            "global_masked_rate": round(tot_masked / max(1, tot_env_steps), 6),
            "worst_bucket_drop_rate": round(self.drop_rate(), 6),
            "global_native_fatal_world_steps": tot_native_fatal,
            "global_shared_pool_dropped_env_steps": tot_shared_drop_rows,
            "buckets": per_bucket,
        }

    def compile_summary(self) -> Dict[str, Any]:
        """Summarize compiled topology buckets & DOF-world savings vs a unified superset model."""
        bucket_rows = []
        bucketed_nv_worlds = 0
        max_nv = 0
        for spec, env in zip(self.bucket_specs, self.envs):
            nv = int(env.nv)
            max_nv = max(max_nv, nv)
            bucketed_nv_worlds += nv * int(env.num_envs)
            bucket_rows.append({
                "name": spec.name,
                "num_envs": int(env.num_envs),
                "terrain_kind": spec.terrain_kind,
                "boxes": int(spec.num_tier1_box_slots),
                "cart": bool(spec.with_tier2_cart),
                "nv": nv,
                "nbody": int(env.mjm.nbody),
                "ngeom": int(env.mjm.ngeom),
                "naconmax": int(env.naconmax),
                "njmax": int(env.njmax),
                "fused_graph_enabled": bool(env._fused_graph_enabled),
            })
        superset_nv_worlds = max_nv * self.num_envs
        return {
            "num_envs": self.num_envs,
            "num_buckets": len(self.envs),
            "is_contiguous": self._is_contiguous,
            "bucketed_dof_worlds": bucketed_nv_worlds,
            "superset_dof_worlds_lb": superset_nv_worlds,
            "dof_world_reduction_pct": round(100.0 * (1.0 - bucketed_nv_worlds / max(1, superset_nv_worlds)), 2),
            "total_naconmax": sum(int(e.naconmax) for e in self.envs),
            "buckets": bucket_rows,
        }

    def assert_graph_pointers_stable(self) -> None:
        for e in self.envs:
            e.assert_graph_pointers_stable()


class MultiEmbodimentBucketedEnv:
    """First-class Cross-Morphology Multi-Bucket GPU RL Environment (Lagrange).

    Runs genuinely different robot embodiments (distinct kinematic trees & DoF counts, e.g.
    Unitree Go1 12-DoF + Unitree G1-21DoF + Unitree G1-29DoF + Franka 9-DoF) concurrently in
    isolated fused CUDA-Graph buckets while presenting ONE unified zero-copy padded/masked
    `(obs, critic_obs, action)` tensor contract to unmodified RL libraries (`rsl-rl`, `skrl`, etc.).
    """

    def __init__(
        self,
        envs: Sequence[HumaLabManagerEnv],
        bucket_names: Optional[Sequence[str]] = None,
        global_env_ids: Optional[Sequence[Sequence[int]]] = None,
        append_bucket_onehot: bool = True,
    ) -> None:
        if len(envs) == 0:
            raise ValueError("MultiEmbodimentBucketedEnv requires at least one HumaLabManagerEnv.")
        self.envs: List[HumaLabManagerEnv] = list(envs)
        self.bucket_names: List[str] = (
            list(bucket_names)
            if bucket_names is not None
            else [f"morph_{i}_{e.cfg.robot.name}" for i, e in enumerate(self.envs)]
        )
        self.append_bucket_onehot: bool = bool(append_bucket_onehot)
        self.device = self.envs[0].device
        self.use_gpu = self.envs[0].use_gpu
        self.num_buckets = len(self.envs)
        self.num_envs = sum(int(e.num_envs) for e in self.envs)
        self.max_actions = max(int(e.num_actions) for e in self.envs)
        self.max_obs = max(int(e.num_obs) for e in self.envs)
        self.max_priv_obs = max(int(e.num_privileged_obs) for e in self.envs)
        # Optionally append morphology one-hot identifier for cross-morphology generalists;
        # set append_bucket_onehot=False for same-robot multi-bucket comparisons to guarantee zero bucket-ID leakage.
        onehot_dim = self.num_buckets if self.append_bucket_onehot else 0
        self.num_actions = self.max_actions
        self.num_obs = self.max_obs + onehot_dim
        self.num_privileged_obs = self.max_priv_obs + onehot_dim
        self.max_episode_steps = max(int(e.max_episode_steps) for e in self.envs)
        self.dt = float(self.envs[0].dt)

        raw_gids: List[List[int]] = []
        off = 0
        for b_idx, e in enumerate(self.envs):
            if global_env_ids is not None:
                raw_gids.append([int(g) for g in global_env_ids[b_idx]])
            else:
                raw_gids.append(list(range(off, off + e.num_envs)))
            off += e.num_envs
        self._bucket_gids_t: List[torch.Tensor] = [
            torch.tensor(g, dtype=torch.long, device=self.device) for g in raw_gids
        ]
        # Pre-allocate unified GPU I/O & action-mask buffers
        self._obs_buf = torch.zeros((self.num_envs, self.num_obs), dtype=torch.float32, device=self.device)
        self._critic_buf = torch.zeros((self.num_envs, self.num_privileged_obs), dtype=torch.float32, device=self.device)
        self._final_obs_buf = torch.zeros((self.num_envs, self.num_obs), dtype=torch.float32, device=self.device)
        self._final_critic_buf = torch.zeros((self.num_envs, self.num_privileged_obs), dtype=torch.float32, device=self.device)
        self._rew_buf = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._term_buf = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._trunc_buf = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._valid_buf = torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
        self._ovf_buf = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)
        self.action_mask = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float32, device=self.device)
        self.embodiment_id = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)

        for b_idx, (e, gids) in enumerate(zip(self.envs, self._bucket_gids_t)):
            if self.append_bucket_onehot:
                self._obs_buf[gids, self.max_obs + b_idx] = 1.0
                self._critic_buf[gids, self.max_priv_obs + b_idx] = 1.0
                self._final_obs_buf[gids, self.max_obs + b_idx] = 1.0
                self._final_critic_buf[gids, self.max_priv_obs + b_idx] = 1.0
            self.action_mask[gids, : e.num_actions] = 1.0
            self.embodiment_id[gids] = b_idx

    def _pack_obs(self, b_idx: int, obs: torch.Tensor, critic_obs: torch.Tensor) -> None:
        gids = self._bucket_gids_t[b_idx]
        self._obs_buf[gids, : self.max_obs] = 0.0
        self._obs_buf[gids, : obs.shape[-1]] = obs
        self._critic_buf[gids, : self.max_priv_obs] = 0.0
        self._critic_buf[gids, : critic_obs.shape[-1]] = critic_obs

    def _pack_final_obs(self, b_idx: int, final_obs: torch.Tensor, final_critic_obs: torch.Tensor) -> None:
        gids = self._bucket_gids_t[b_idx]
        self._final_obs_buf[gids, : self.max_obs] = 0.0
        self._final_obs_buf[gids, : final_obs.shape[-1]] = final_obs
        self._final_critic_buf[gids, : self.max_priv_obs] = 0.0
        self._final_critic_buf[gids, : final_critic_obs.shape[-1]] = final_critic_obs

    def reset(self, seed: Optional[int] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
        for b_idx, e in enumerate(self.envs):
            obs, ex = e.reset(seed=(None if seed is None else seed + b_idx))
            cobs = ex.get("critic_obs")
            if cobs is None:
                cobs = ex.get("observations", {}).get("critic", obs)
            self._pack_obs(b_idx, obs, cobs)
        return self._obs_buf.clone(), {
            "critic_obs": self._critic_buf.clone(),
            "observations": {"policy": self._obs_buf.clone(), "critic": self._critic_buf.clone()},
            "action_mask": self.action_mask,
            "embodiment_id": self.embodiment_id,
        }

    def step(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        any_ovf = False
        per_bucket_rew: Dict[str, float] = {}
        # Phase 1: submit all morphology physics CUDA Graphs asynchronously
        for b_idx, (e, gids) in enumerate(zip(self.envs, self._bucket_gids_t)):
            act_b = actions[gids, : e.num_actions]
            e.step_launch_physics(act_b)
        # Phase 2a: batched single GPU->CPU sync for done/overflow flags across all K morphology buckets
        post_states = [e.step_post_physics_nosync() for e in self.envs]
        k = len(self.envs)
        packed_flags = torch.stack(
            [st["any_done_t"] for st in post_states] + [st["shared_overflow_t"] for st in post_states]
        ).detach().cpu().tolist()
        has_done_flags = [bool(x) for x in packed_flags[:k]]
        shared_ovf_flags = [bool(x) for x in packed_flags[k:]]
        # Phase 2b: finalize & gather into unified padded/masked global tensors
        any_final_distinct = False
        for b_idx, (e, gids, st, h_done, s_ovf) in enumerate(
            zip(self.envs, self._bucket_gids_t, post_states, has_done_flags, shared_ovf_flags)
        ):
            obs, rew, term, trunc, ex = e.step_apply_resets_and_obs(
                state=st, has_done=h_done, shared_overflow=s_ovf, sync_log=False
            )
            cobs = ex.get("critic_obs")
            if cobs is None:
                cobs = ex.get("observations", {}).get("critic", obs)
            self._pack_obs(b_idx, obs, cobs)
            fin_obs = ex.get("final_obs", obs)
            fin_cobs = ex.get("final_critic_obs", cobs)
            if (fin_obs is not obs) or (fin_cobs is not cobs):
                any_final_distinct = True
            self._pack_final_obs(b_idx, fin_obs, fin_cobs)
            self._rew_buf[gids] = rew
            self._term_buf[gids] = term
            self._trunc_buf[gids] = trunc
            self._valid_buf[gids] = ex["step_valid_mask"]
            self._ovf_buf[gids] = ex["overflow_bits"]
            any_ovf = any_ovf or bool(ex.get("shared_pool_overflow", False))
        obs_out = self._obs_buf.clone()
        critic_out = self._critic_buf.clone()
        final_obs_out = self._final_obs_buf.clone() if any_final_distinct else obs_out
        final_critic_out = self._final_critic_buf.clone() if any_final_distinct else critic_out
        return (
            obs_out,
            self._rew_buf.clone(),
            self._term_buf.clone(),
            self._trunc_buf.clone(),
            {
                "critic_obs": critic_out,
                "final_obs": final_obs_out,
                "final_critic_obs": final_critic_out,
                "observations": {"policy": obs_out, "critic": critic_out},
                "step_valid_mask": self._valid_buf.clone(),
                "overflow_bits": self._ovf_buf.clone(),
                "shared_pool_overflow": any_ovf,
                "action_mask": self.action_mask,
                "embodiment_id": self.embodiment_id,
                "log": per_bucket_rew,
            },
        )

    @property
    def episode_length_buf(self) -> torch.Tensor:
        out = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        for e, gids in zip(self.envs, self._bucket_gids_t):
            out[gids] = e.episode_length_buf.to(dtype=torch.long, device=self.device)
        return out

    @episode_length_buf.setter
    def episode_length_buf(self, values: torch.Tensor) -> None:
        for e, gids in zip(self.envs, self._bucket_gids_t):
            e.episode_length_buf.copy_(values.index_select(0, gids.to(values.device)).to(device=e.device, dtype=e.episode_length_buf.dtype))

    def drop_rate(self) -> float:
        return max(e.drop_rate() for e in self.envs)

    def compile_summary(self) -> Dict[str, Any]:
        return {
            "num_envs": self.num_envs,
            "num_embodiments": self.num_buckets,
            "unified_obs_dim": self.num_obs,
            "unified_act_dim": self.num_actions,
            "buckets": [
                {
                    "name": name,
                    "robot": e.cfg.robot.name,
                    "num_envs": int(e.num_envs),
                    "nu": int(e.num_actions),
                    "nv": int(e.nv),
                    "nbody": int(e.mjm.nbody),
                    "naconmax": int(e.naconmax),
                }
                for name, e in zip(self.bucket_names, self.envs)
            ],
        }
