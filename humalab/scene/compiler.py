"""Scene Compiler: Three-tier heterogeneous lowering, AssetAtlas, and Capacity Quantization."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .recipe import ArticulatedPropSpec, BoxPropSpec, EnvAssetRecipe, PropSpec, TerrainSpec


@dataclass(frozen=True)
class HumanoidModelMeta:
    """Fixed single-embodiment humanoid metadata shared across all buckets."""

    name: str = "humanoid_29dof"
    nq: int = 36  # 7 freejoint + 29 joints
    nv: int = 35  # 6 freejoint + 29 joints
    nu: int = 29
    nbody: int = 30
    ngeom: int = 44
    actuator_layout_hash: str = "humanoid_29dof_v1"


@dataclass(frozen=True)
class TopologySignature:
    """Cache key for Bucketed Multi-Graph Runtime (Model + Data + CUDA Graph)."""

    nq: int
    nv: int
    nu: int
    nbody: int
    ngeom: int
    rigid_prop_slots: int
    articulated_signature: str
    solver_cfg_hash: str
    capacity_tier: Tuple[int, int]  # Quantized (naconmax_tier, njmax_tier)
    terrain_signature: str = "flat"
    actuator_layout_hash: str = "humanoid_29dof_v1"


@dataclass
class VariantRecord:
    """Pre-compiled physics record for a single Tier 1 prop/terrain slot variant.

    Switching variants at episode reset writes these fields atomically into pre-allocated
    GPU buffers so CUDA Graph pointers & execution shapes remain 100% unchanged.
    """

    variant_id: int
    asset_id: str
    active: bool
    geom_dataid: int
    geom_size: Tuple[float, float, float]
    geom_rbound: float
    body_mass: float
    body_inertia: Tuple[float, float, float]
    contype: int
    conaffinity: int
    friction: Tuple[float, float, float] = (0.8, 0.005, 0.0001)
    park_pos: Tuple[float, float, float] = (50.0, 50.0, 0.25)


class AssetAtlas:
    """Global read-only atlas of pre-compiled Tier 1 prop/terrain variants."""

    EMPTY_VARIANT_ID = 0

    def __init__(self) -> None:
        self._records: List[VariantRecord] = []
        self._key_to_id: Dict[str, int] = {}
        # Register canonical EMPTY slot variant (disabled in broadphase + parked far away)
        empty = VariantRecord(
            variant_id=self.EMPTY_VARIANT_ID,
            asset_id="__EMPTY__",
            active=False,
            geom_dataid=-1,
            geom_size=(0.01, 0.01, 0.01),
            geom_rbound=0.0,
            body_mass=1e-3,
            body_inertia=(1e-5, 1e-5, 1e-5),
            contype=0,
            conaffinity=0,
        )
        self._records.append(empty)
        self._key_to_id["__EMPTY__"] = self.EMPTY_VARIANT_ID

    def register_box_prop(self, prop: BoxPropSpec) -> int:
        # Include full normalized dimensions, mass, and friction in key (N15)
        hx, hy, hz = (float(prop.half_extents[0]), float(prop.half_extents[1]), float(prop.half_extents[2]))
        if isinstance(prop.friction, (tuple, list)):
            fx, fy, fz = (float(prop.friction[0]), float(prop.friction[1]), float(prop.friction[2]))
        else:
            fx, fy, fz = (float(prop.friction), 0.005, 0.0001)
        m = float(prop.mass_kg)
        key = f"box:{prop.asset_id}:{hx:.6g},{hy:.6g},{hz:.6g}:{m:.6g}:{fx:.6g},{fy:.6g},{fz:.6g}"
        if key in self._key_to_id:
            return self._key_to_id[key]

        vid = len(self._records)
        rbound = math.sqrt(hx * hx + hy * hy + hz * hz)
        # Solid box principal inertia around CoM: (1/3) * m * (b^2 + c^2) for half-extents
        ix = (1.0 / 3.0) * m * (hy * hy + hz * hz)
        iy = (1.0 / 3.0) * m * (hx * hx + hz * hz)
        iz = (1.0 / 3.0) * m * (hx * hx + hy * hy)

        rec = VariantRecord(
            variant_id=vid,
            asset_id=prop.asset_id,
            active=True,
            geom_dataid=vid,  # Points into mesh/primitive atlas slot
            geom_size=(hx, hy, hz),
            geom_rbound=rbound,
            body_mass=m,
            body_inertia=(ix, iy, iz),
            contype=1,
            conaffinity=1,
            friction=(fx, fy, fz),
        )
        self._records.append(rec)
        self._key_to_id[key] = vid
        return vid

    def get(self, variant_id: int) -> VariantRecord:
        return self._records[variant_id]

    @property
    def num_variants(self) -> int:
        return len(self._records)

    def to_device_tables(self, device: torch.device | str = "cpu") -> Dict[str, torch.Tensor]:
        """Pack variant metadata into contiguous SoA tensors for O(1) GPU reset rebinding."""
        n = len(self._records)
        return {
            "active": torch.tensor([r.active for r in self._records], dtype=torch.bool, device=device),
            "geom_dataid": torch.tensor([r.geom_dataid for r in self._records], dtype=torch.int32, device=device),
            "geom_size": torch.tensor([r.geom_size for r in self._records], dtype=torch.float32, device=device),
            "geom_rbound": torch.tensor([r.geom_rbound for r in self._records], dtype=torch.float32, device=device),
            "body_mass": torch.tensor([r.body_mass for r in self._records], dtype=torch.float32, device=device),
            "body_inertia": torch.tensor([r.body_inertia for r in self._records], dtype=torch.float32, device=device),
            "contype": torch.tensor([r.contype for r in self._records], dtype=torch.int32, device=device),
            "conaffinity": torch.tensor([r.conaffinity for r in self._records], dtype=torch.int32, device=device),
            "friction": torch.tensor([r.friction for r in self._records], dtype=torch.float32, device=device),
            "park_pos": torch.tensor([r.park_pos for r in self._records], dtype=torch.float32, device=device),
        }


class CapacityTierQuantizer:
    """Quantizes contact/constraint capacities into discrete tiers to prevent Graph Cache thrashing."""

    # Discrete per-world contact and constraint upper-bound tiers
    PER_WORLD_CON_TIERS = (16, 32, 64, 128, 256)
    PER_WORLD_NJ_TIERS = (64, 128, 256, 512, 1024)

    @classmethod
    def quantize(
        cls,
        num_worlds: int,
        p999_contacts_per_world: float,
        p999_constraints_per_world: float,
        safety_factor: float = 1.35,
    ) -> Tuple[int, int]:
        """Return (naconmax_tier, njmax_tier) with headroom for synchronized fall spikes."""
        req_con_per_world = p999_contacts_per_world * safety_factor
        req_nj_per_world = p999_constraints_per_world * safety_factor

        con_tier = next((t for t in cls.PER_WORLD_CON_TIERS if t >= req_con_per_world), None)
        if con_tier is None:
            # Dynamically grow power-of-2 tier instead of silently truncating (N17)
            con_tier = 1 << math.ceil(math.log2(max(1.0, req_con_per_world)))
        nj_tier = next((t for t in cls.PER_WORLD_NJ_TIERS if t >= req_nj_per_world), None)
        if nj_tier is None:
            nj_tier = 1 << math.ceil(math.log2(max(1.0, req_nj_per_world)))
        # Shared contact pool across worlds in the bucket
        naconmax = con_tier * max(1, num_worlds)
        return (naconmax, nj_tier)


@dataclass
class BucketCompilePlan:
    """Compilation output for one homogeneous Tier 2 bucket."""

    bucket_id: int
    signature: TopologySignature
    global_env_ids: List[int]
    recipes: List[EnvAssetRecipe]
    slot_variant_ids: np.ndarray  # shape: [num_bucket_envs, rigid_prop_slots]
    tier0_payload_kg: np.ndarray  # shape: [num_bucket_envs]
    tier0_friction: np.ndarray    # shape: [num_bucket_envs, 3]
    tier0_solref: np.ndarray      # shape: [num_bucket_envs, 2]
    terrain_specs: List[TerrainSpec] = field(default_factory=list)
    tier2_cart_active_mask: Optional[List[bool]] = None
    tier1_active_slots_per_env: Optional[List[int]] = None
    inactive_asset_policy: str = "parked"
    coalesced_from: int = 1

    @property
    def num_envs(self) -> int:
        return len(self.global_env_ids)


class SceneCompiler:
    """Lowers per-env EnvAssetRecipes into Tier 0/1/2 BucketCompilePlans.

    Key rules:
      - Single humanoid embodiment: all buckets share identical robot obs/action layout.
      - Rigid props up to `max_tier1_slots` stay inside a shared Tier 1 bucket via Slot+Variant.
      - Articulated props or excess rigid props are isolated into dedicated Tier 2 buckets.
    """

    def __init__(
        self,
        humanoid: HumanoidModelMeta | None = None,
        max_tier1_slots: int = 2,
        solver_cfg_hash: str = "newton_elliptic_implicit_dt002",
    ) -> None:
        self.humanoid = humanoid or HumanoidModelMeta()
        self.max_tier1_slots = max_tier1_slots
        self.solver_cfg_hash = solver_cfg_hash
        self.atlas = AssetAtlas()

    def _classify_recipe(self, recipe: EnvAssetRecipe) -> Tuple[int, str, List[BoxPropSpec], List[ArticulatedPropSpec]]:
        rigid_props: List[BoxPropSpec] = []
        articulated_props: List[ArticulatedPropSpec] = []
        for p in recipe.props:
            if isinstance(p, BoxPropSpec):
                rigid_props.append(p)
            elif isinstance(p, ArticulatedPropSpec):
                articulated_props.append(p)
            else:
                raise TypeError(f"Unsupported prop type: {type(p)}")

        # Slot count is 0 for pure locomotion bucket, or capped tier for rigid-prop bucket
        if len(rigid_props) == 0 and len(articulated_props) == 0:
            slot_count = 0
        elif len(rigid_props) <= self.max_tier1_slots and len(articulated_props) == 0:
            slot_count = self.max_tier1_slots
        else:
            slot_count = len(rigid_props)

        if articulated_props:
            art_desc = "|".join(sorted(f"{a.asset_id}:{a.dof}:{a.num_bodies}:{a.num_geoms}" for a in articulated_props))
            art_sig = hashlib.sha1(art_desc.encode()).hexdigest()[:8]
        else:
            art_sig = "none"

        return slot_count, art_sig, rigid_props, articulated_props

    def _estimate_probe_capacity(
        self,
        num_worlds: int,
        slot_count: int,
        articulated_props: Sequence[ArticulatedPropSpec],
    ) -> Tuple[int, int]:
        """Calibrated cold-start capacity estimate (grounded in G1 29-DoF MJWarp 4.1 demand)."""
        # G1 29-DoF standing/walking peaks at ~28 contacts & ~88 constraints; 32/128 * 1.35 -> tier (64, 256)
        base_con = 32.0
        base_nj = 128.0
        prop_con = 8.0 * slot_count + sum(12.0 * a.num_bodies for a in articulated_props)
        prop_nj = 32.0 * slot_count + sum(40.0 * a.num_bodies for a in articulated_props)
        return CapacityTierQuantizer.quantize(
            num_worlds=num_worlds,
            p999_contacts_per_world=base_con + prop_con,
            p999_constraints_per_world=base_nj + prop_nj,
        )

    def _estimate_weighted_probe_capacity(
        self,
        items: Sequence[Tuple[EnvAssetRecipe, List[BoxPropSpec], List[ArticulatedPropSpec]]],
        probe_overrides: Dict[str, Tuple[float, float]] | None = None,
    ) -> Tuple[int, int]:
        """Compute per-recipe weighted contact capacity for R3-coalesced buckets.

        Conserves total_naconmax exactly across coalescing (inactive parked carts / boxes contribute
        zero extra contact demand), while taking max per-world njmax across recipes in the bucket.
        """
        total_naconmax = 0
        max_nj = 64
        for _, rigid_props, art_props in items:
            s_i = len(rigid_props)
            if art_props:
                art_desc = "|".join(sorted(f"{a.asset_id}:{a.dof}:{a.num_bodies}:{a.num_geoms}" for a in art_props))
                art_sig_i = hashlib.sha1(art_desc.encode()).hexdigest()[:8]
            else:
                art_sig_i = "none"
            pkey = f"slots={s_i}|art={art_sig_i}"
            if probe_overrides and pkey in probe_overrides:
                p999_con, p999_nj = probe_overrides[pkey]
                con_i, nj_i = CapacityTierQuantizer.quantize(1, p999_con, p999_nj)
            else:
                con_i, nj_i = self._estimate_probe_capacity(1, s_i, art_props)
            total_naconmax += int(con_i)
            if nj_i > max_nj:
                max_nj = int(nj_i)
        aligned_naconmax = max(64, ((total_naconmax + 63) // 64) * 64)
        return (aligned_naconmax, max_nj)

    # Default prior ratios eta_pi = alpha_{inactive,pi} / alpha_active for inactive padded DOFs.
    # Calibrated from independent single-bucket micro-benchmarks (override via inactive_dof_cost_ratio).
    DEFAULT_INACTIVE_DOF_COST_RATIO: Dict[str, float] = {
        "parked": 1.0,
        "midair": 0.35,
        "sleep": 0.30,
    }

    def estimate_bucket_cost(
        self,
        num_worlds: int,
        nv: int,
        terrain_sig: str,
        dof_exponent: float = 1.35,
        per_world_active_nvs: Optional[Sequence[int]] = None,
        inactive_asset_policy: str = "parked",
        inactive_dof_cost_ratio: Optional[float] = None,
    ) -> float:
        """Estimate physics work in flat-world-equivalent units for cost-aware bucket coalescing (R3).

        Decomposes each world's DOF load into active DOFs (nv_k) and inactive padded DOFs
        (nv - nv_k) weighted by policy-dependent ratio eta_pi in [0, 1]. For homogeneous buckets
        (nv_k == nv) or parked policy (eta=1.0), this reduces identically to the homogeneous model.
        """
        base_nv = float(max(1, self.humanoid.nv))
        terrain_mult = 1.0 if terrain_sig.startswith("flat") else 1.45
        eta = (
            float(inactive_dof_cost_ratio)
            if inactive_dof_cost_ratio is not None
            else float(self.DEFAULT_INACTIVE_DOF_COST_RATIO.get(inactive_asset_policy, 1.0))
        )
        eta = max(0.0, min(1.0, eta))

        if per_world_active_nvs is None or eta >= 0.9999:
            dof_ratio = float(max(1, nv)) / base_nv
            return float(num_worlds) * (dof_ratio ** dof_exponent) * terrain_mult

        total = 0.0
        for act_nv in per_world_active_nvs:
            act_f = float(max(1, act_nv))
            inact_f = float(max(0, nv - act_nv))
            eff_nv = act_f + eta * inact_f
            total += (eff_nv / base_nv) ** dof_exponent
        return total * terrain_mult

    def estimate_bucket_vram_mb(
        self,
        num_worlds: int,
        nv: int,
        naconmax: int,
        njmax: int,
        terrain_sig: str = "flat",
        has_convex_props: Optional[bool] = None,
    ) -> float:
        """Analytical VRAM estimator (MB) for memory-constrained R3 coalescing.

        Grounded in independent N=2048 single-bucket MJWarp 4.1 NVML micro-probes:
        - Pure primitive-collision buckets (no boxes/articulated props) avoid MJWarp's
          convex-collision (CCD/EPA) scratchpad and scale as ~0.08 MB/world (+0.19 MB/world
          for rough heightfields) plus modest contact/constraint buffers.
        - Buckets containing any convex/articulated prop allocate CCD/EPA scratchpads
          inside CUDA Graph capture scaling linearly with naconmax (~0.0165 MB/contact)
          plus per-world state (~0.12 MB/world).
        """
        is_rough = not terrain_sig.startswith("flat")
        if has_convex_props is None:
            has_convex_props = int(nv) > int(self.humanoid.nv)
        if has_convex_props:
            state_mb = float(num_worlds) * (0.12 + (0.04 if is_rough else 0.0))
            contact_mb = float(naconmax) * 0.0168
        else:
            state_mb = float(num_worlds) * (0.08 + (0.20 if is_rough else 0.0) + 0.0003 * float(njmax))
            contact_mb = float(naconmax) * 0.0005
        bucket_fixed_mb = 35.0
        return bucket_fixed_mb + state_mb + contact_mb

    def _item_active_nv(
        self,
        item: Tuple[EnvAssetRecipe, List[BoxPropSpec], List[ArticulatedPropSpec]],
    ) -> int:
        _, rigid_props, art_props = item
        return self.humanoid.nv + 6 * len(rigid_props) + sum(a.dof for a in art_props)

    def _estimate_group_vram_mb(
        self,
        group: Dict[str, Any],
        probe_overrides: Dict[str, Tuple[float, float]] | None = None,
    ) -> float:
        items = group["items"]
        if probe_overrides:
            # Recipe-conserving exact contact sum when per-recipe overrides are supplied
            total_con = 0.0
            max_nj = 64.0
            for _, rigid_props, art_props in items:
                s_i = len(rigid_props)
                if art_props:
                    art_desc = "|".join(sorted(f"{a.asset_id}:{a.dof}:{a.num_bodies}:{a.num_geoms}" for a in art_props))
                    art_sig_i = hashlib.sha1(art_desc.encode()).hexdigest()[:8]
                else:
                    art_sig_i = "none"
                pkey = f"slots={s_i}|art={art_sig_i}"
                if pkey in probe_overrides:
                    c_i, j_i = probe_overrides[pkey]
                    total_con += float(c_i)
                    max_nj = max(max_nj, float(j_i))
                else:
                    con_q, nj_q = self._estimate_probe_capacity(1, s_i, art_props)
                    total_con += float(con_q)
                    max_nj = max(max_nj, float(nj_q))
            naconmax = max(64, int(math.ceil(total_con / 64.0)) * 64)
            njmax = int(max_nj)
        elif int(group["coalesced_from"]) > 1:
            naconmax, njmax = self._estimate_weighted_probe_capacity(items, probe_overrides=probe_overrides)
        else:
            naconmax, njmax = self._estimate_probe_capacity(len(items), group["slot_count"], group["sample_art"])
        has_convex = int(group["slot_count"]) > 0 or str(group["art_sig"]) != "none"
        return self.estimate_bucket_vram_mb(
            len(items), group["nv"], naconmax, njmax, group["terrain_sig"], has_convex_props=has_convex
        )

    def _coalesce_groups(
        self,
        groups: List[Dict[str, Any]],
        launch_cost_world_eq: float = 1200.0,
        max_buckets: Optional[int] = None,
        inactive_asset_policy: str = "parked",
        inactive_dof_cost_ratio: Optional[float] = None,
        vram_budget_mb: Optional[float] = None,
        probe_overrides: Dict[str, Tuple[float, float]] | None = None,
    ) -> List[Dict[str, Any]]:
        """Greedy pairwise agglomerative bucket coalescing minimizing:
            min_P  sum_{b in P} T_phys(b; pi) + |P| * c_launch
            s.t.   M_hat(P) <= vram_budget_mb,  sum_b C_b = C_total.

        Hard physical-fidelity invariants:
          1. Never merge buckets with different terrain signatures (preserves exact terrain geometry).
          2. Never merge two distinct non-empty articulated-prop topologies (allows merging art + none
             by parking inactive carts via tier2_cart_active_mask).
        """
        cur = list(groups)
        for g in cur:
            if "active_nvs" not in g:
                g["active_nvs"] = [self._item_active_nv(it) for it in g["items"]]

        while len(cur) > 1:
            cur_vram_list = (
                [self._estimate_group_vram_mb(g, probe_overrides=probe_overrides) for g in cur]
                if vram_budget_mb is not None
                else None
            )
            cur_total_vram = sum(cur_vram_list) if cur_vram_list is not None else 0.0

            best_pair: Optional[Tuple[int, int]] = None
            best_delta = float("inf")
            best_merged: Optional[Dict[str, Any]] = None

            for i in range(len(cur)):
                for j in range(i + 1, len(cur)):
                    gi, gj = cur[i], cur[j]
                    if gi["terrain_sig"] != gj["terrain_sig"]:
                        continue
                    ai, aj = gi["art_sig"], gj["art_sig"]
                    if ai != "none" and aj != "none" and ai != aj:
                        continue

                    merged_slots = max(gi["slot_count"], gj["slot_count"])
                    merged_art_sig = ai if ai != "none" else aj
                    merged_sample_art = gi["sample_art"] if ai != "none" else gj["sample_art"]
                    merged_n = len(gi["items"]) + len(gj["items"])
                    merged_nv = self.humanoid.nv + 6 * merged_slots + sum(a.dof for a in merged_sample_art)
                    merged_active_nvs = gi["active_nvs"] + gj["active_nvs"]

                    cand_merged = {
                        "slot_count": merged_slots,
                        "art_sig": merged_art_sig,
                        "terrain_sig": gi["terrain_sig"],
                        "sample_art": merged_sample_art,
                        "nv": merged_nv,
                        "items": gi["items"] + gj["items"],
                        "active_nvs": merged_active_nvs,
                        "coalesced_from": gi["coalesced_from"] + gj["coalesced_from"],
                    }

                    if vram_budget_mb is not None and cur_vram_list is not None:
                        merged_vram = self._estimate_group_vram_mb(cand_merged, probe_overrides=probe_overrides)
                        new_total_vram = cur_total_vram - cur_vram_list[i] - cur_vram_list[j] + merged_vram
                        if new_total_vram > float(vram_budget_mb):
                            continue

                    cost_before = (
                        self.estimate_bucket_cost(
                            len(gi["items"]),
                            gi["nv"],
                            gi["terrain_sig"],
                            per_world_active_nvs=gi["active_nvs"],
                            inactive_asset_policy=inactive_asset_policy,
                            inactive_dof_cost_ratio=inactive_dof_cost_ratio,
                        )
                        + self.estimate_bucket_cost(
                            len(gj["items"]),
                            gj["nv"],
                            gj["terrain_sig"],
                            per_world_active_nvs=gj["active_nvs"],
                            inactive_asset_policy=inactive_asset_policy,
                            inactive_dof_cost_ratio=inactive_dof_cost_ratio,
                        )
                    )
                    cost_after = self.estimate_bucket_cost(
                        merged_n,
                        merged_nv,
                        gi["terrain_sig"],
                        per_world_active_nvs=merged_active_nvs,
                        inactive_asset_policy=inactive_asset_policy,
                        inactive_dof_cost_ratio=inactive_dof_cost_ratio,
                    )
                    delta = (cost_after - cost_before) - float(launch_cost_world_eq)

                    if delta < best_delta:
                        best_delta = delta
                        best_pair = (i, j)
                        best_merged = cand_merged

            must_merge = max_buckets is not None and len(cur) > int(max_buckets)
            if best_pair is None or best_merged is None:
                break
            if best_delta >= 0.0 and not must_merge:
                break

            i, j = best_pair
            cur = [g for idx, g in enumerate(cur) if idx not in (i, j)]
            cur.append(best_merged)

        # Keep deterministic ordering by (slot_count, art_sig, terrain_sig)
        cur.sort(key=lambda g: (g["slot_count"], g["art_sig"], g["terrain_sig"]))
        return cur

    def _make_merged_group(self, members: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Form one candidate bucket group from a non-empty list of compatible pure groups."""
        merged_slots = max(int(g["slot_count"]) for g in members)
        art_sigs = [str(g["art_sig"]) for g in members if str(g["art_sig"]) != "none"]
        merged_art_sig = art_sigs[0] if art_sigs else "none"
        sample_art = next((g["sample_art"] for g in members if str(g["art_sig"]) != "none"), [])
        merged_nv = self.humanoid.nv + 6 * merged_slots + sum(a.dof for a in sample_art)
        items: List[Any] = []
        active_nvs: List[int] = []
        for g in members:
            items.extend(g["items"])
            if "active_nvs" in g:
                active_nvs.extend(g["active_nvs"])
            else:
                active_nvs.extend(self._item_active_nv(it) for it in g["items"])
        return {
            "slot_count": merged_slots,
            "art_sig": merged_art_sig,
            "terrain_sig": str(members[0]["terrain_sig"]),
            "sample_art": sample_art,
            "nv": merged_nv,
            "items": items,
            "active_nvs": active_nvs,
            "coalesced_from": sum(int(g["coalesced_from"]) for g in members),
        }

    @staticmethod
    def _prune_pareto(
        entries: List[Tuple[float, float, List[Dict[str, Any]]]],
        vram_budget_mb: Optional[float],
    ) -> List[Tuple[float, float, List[Dict[str, Any]]]]:
        """Keep non-dominated (cost, vram, groups) entries within vram_budget_mb."""
        if vram_budget_mb is not None:
            entries = [e for e in entries if e[1] <= float(vram_budget_mb) + 1e-6]
        if not entries:
            return []
        entries.sort(key=lambda e: (e[0], e[1]))
        frontier: List[Tuple[float, float, List[Dict[str, Any]]]] = []
        best_vram = float("inf")
        for c, m, grps in entries:
            if m < best_vram - 1e-6:
                frontier.append((c, m, grps))
                best_vram = m
        return frontier

    def _coalesce_groups_exact_dp(
        self,
        groups: List[Dict[str, Any]],
        launch_cost_world_eq: float = 1200.0,
        max_buckets: Optional[int] = None,
        inactive_asset_policy: str = "midair",
        inactive_dof_cost_ratio: Optional[float] = None,
        vram_budget_mb: Optional[float] = None,
        probe_overrides: Dict[str, Tuple[float, float]] | None = None,
        return_top_k: int = 1,
    ) -> List[Tuple[float, float, List[Dict[str, Any]]]]:
        """Exact 1-D Pareto DP over DOF-sorted contiguous partitions within each terrain class.

        Guarantees global optimality over all contiguous partitions subject to terrain-fidelity,
        articulated-prop compatibility, and global VRAM budget M_budget (combining terrain-class
        Pareto frontiers via exact knapsack-style Pareto merge).
        """
        for g in groups:
            if "active_nvs" not in g:
                g["active_nvs"] = [self._item_active_nv(it) for it in g["items"]]

        # Split into independent terrain classes; within each terrain class, sort pure topologies by nv
        by_terrain: Dict[str, List[Dict[str, Any]]] = {}
        for g in groups:
            by_terrain.setdefault(str(g["terrain_sig"]), []).append(g)

        terrain_frontiers: List[List[Tuple[float, float, List[Dict[str, Any]]]]] = []
        for t_sig, t_groups in sorted(by_terrain.items()):
            # Sort by (nv, slot_count, art_sig) so contiguous intervals align with DOF monotonicity
            t_sorted = sorted(t_groups, key=lambda g: (int(g["nv"]), int(g["slot_count"]), str(g["art_sig"])))
            T = len(t_sorted)
            # dp[j] = Pareto frontier of (cost, vram, bucket_list) covering t_sorted[0..j-1]
            dp: List[List[Tuple[float, float, List[Dict[str, Any]]]]] = [[] for _ in range(T + 1)]
            dp[0] = [(0.0, 0.0, [])]

            # Precompute feasible contiguous segment costs & VRAMs
            for j in range(1, T + 1):
                cands: List[Tuple[float, float, List[Dict[str, Any]]]] = []
                for i in range(j):
                    seg = t_sorted[i:j]
                    # Check articulated-prop compatibility: at most one distinct non-empty art_sig in segment
                    non_empty_arts = {str(x["art_sig"]) for x in seg if str(x["art_sig"]) != "none"}
                    if len(non_empty_arts) > 1:
                        continue
                    b_grp = self._make_merged_group(seg)
                    seg_cost = (
                        self.estimate_bucket_cost(
                            len(b_grp["items"]),
                            b_grp["nv"],
                            b_grp["terrain_sig"],
                            per_world_active_nvs=b_grp["active_nvs"],
                            inactive_asset_policy=inactive_asset_policy,
                            inactive_dof_cost_ratio=inactive_dof_cost_ratio,
                        )
                        + float(launch_cost_world_eq)
                    )
                    seg_vram = self._estimate_group_vram_mb(b_grp, probe_overrides=probe_overrides)
                    for prev_c, prev_m, prev_grps in dp[i]:
                        if max_buckets is not None and (len(prev_grps) + 1) > int(max_buckets):
                            continue
                        cands.append((prev_c + seg_cost, prev_m + seg_vram, prev_grps + [b_grp]))
                # If returning top-k on single terrain class, keep full list at j == T before final sort
                if j == T and len(by_terrain) == 1 and return_top_k > 1:
                    if vram_budget_mb is not None:
                        cands = [e for e in cands if e[1] <= float(vram_budget_mb) + 1e-6]
                    cands.sort(key=lambda e: (e[0], e[1]))
                    dp[j] = cands
                else:
                    dp[j] = self._prune_pareto(cands, vram_budget_mb)
            terrain_frontiers.append(dp[T])

        # Knapsack-style exact Pareto merge across terrain classes
        combined: List[Tuple[float, float, List[Dict[str, Any]]]] = [(0.0, 0.0, [])]
        for idx_tf, tf in enumerate(terrain_frontiers):
            nxt: List[Tuple[float, float, List[Dict[str, Any]]]] = []
            for c0, m0, g0 in combined:
                for c1, m1, g1 in tf:
                    if max_buckets is not None and (len(g0) + len(g1)) > int(max_buckets):
                        continue
                    if vram_budget_mb is not None and (m0 + m1) > float(vram_budget_mb) + 1e-6:
                        continue
                    nxt.append((c0 + c1, m0 + m1, g0 + g1))
            if idx_tf == len(terrain_frontiers) - 1 and return_top_k > 1:
                nxt.sort(key=lambda e: (e[0], e[1]))
                combined = nxt
            else:
                combined = self._prune_pareto(nxt, vram_budget_mb)

        if not combined:
            # Fallback to unmerged pure groups if budget is infeasible
            tot_c = sum(
                self.estimate_bucket_cost(
                    len(g["items"]), g["nv"], g["terrain_sig"],
                    per_world_active_nvs=g["active_nvs"],
                    inactive_asset_policy=inactive_asset_policy,
                    inactive_dof_cost_ratio=inactive_dof_cost_ratio,
                ) + float(launch_cost_world_eq)
                for g in groups
            )
            tot_m = sum(self._estimate_group_vram_mb(g, probe_overrides=probe_overrides) for g in groups)
            return [(tot_c, tot_m, list(groups))]

        # Deduplicate partition signatures and return top-k sorted by cost
        seen_sigs = set()
        out: List[Tuple[float, float, List[Dict[str, Any]]]] = []
        for c, m, grps in sorted(combined, key=lambda e: (e[0], e[1])):
            grps_s = sorted(grps, key=lambda g: (int(g["slot_count"]), str(g["art_sig"]), str(g["terrain_sig"])))
            sig = tuple((len(g["items"]), int(g["slot_count"]), str(g["art_sig"]), str(g["terrain_sig"])) for g in grps_s)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                out.append((c, m, grps_s))
                if len(out) >= max(1, int(return_top_k)):
                    break
        return out

    def _group_recipes_initial(
        self,
        recipes: Sequence[EnvAssetRecipe],
    ) -> List[Dict[str, Any]]:
        """Validate env_ids and group recipes by exact initial topology."""
        n_total = len(recipes)
        env_ids = [int(r.env_id) for r in recipes]
        if len(set(env_ids)) != n_total or (n_total > 0 and (min(env_ids) != 0 or max(env_ids) != n_total - 1)):
            raise ValueError(
                f"recipes.env_id must be a unique permutation of [0, {n_total}), got sorted={sorted(env_ids)[:16]}"
            )

        grouped: Dict[Tuple[int, str, str], List[Tuple[EnvAssetRecipe, List[BoxPropSpec], List[ArticulatedPropSpec]]]] = {}
        for recipe in recipes:
            slot_count, art_sig, rigid_props, art_props = self._classify_recipe(recipe)
            terrain_sig = f"{recipe.terrain.kind}:{recipe.terrain.tile_id}"
            grouped.setdefault((slot_count, art_sig, terrain_sig), []).append((recipe, rigid_props, art_props))

        group_records: List[Dict[str, Any]] = []
        for (slot_count, art_sig, terrain_sig), items in sorted(grouped.items()):
            sample_art = items[0][2]
            extra_nv = 6 * slot_count + sum(a.dof for a in sample_art)
            group_records.append(
                {
                    "slot_count": slot_count,
                    "art_sig": art_sig,
                    "terrain_sig": terrain_sig,
                    "sample_art": sample_art,
                    "nv": self.humanoid.nv + extra_nv,
                    "items": items,
                    "coalesced_from": 1,
                }
            )
        return group_records

    def _build_plans_from_groups(
        self,
        group_records: Sequence[Dict[str, Any]],
        probe_overrides: Dict[str, Tuple[float, float]] | None = None,
        inactive_asset_policy: str = "midair",
    ) -> List[BucketCompilePlan]:
        """Lower grouped topology records into compiled BucketCompilePlans."""
        plans: List[BucketCompilePlan] = []
        for bucket_id, rec in enumerate(group_records):
            slot_count = int(rec["slot_count"])
            art_sig = str(rec["art_sig"])
            terrain_sig = str(rec["terrain_sig"])
            sample_art = rec["sample_art"]
            items = rec["items"]
            extra_nq = 7 * slot_count + sum(a.dof for a in sample_art)
            extra_nv = 6 * slot_count + sum(a.dof for a in sample_art)
            extra_nbody = slot_count + sum(a.num_bodies for a in sample_art)
            extra_ngeom = slot_count + sum(a.num_geoms for a in sample_art)

            if int(rec["coalesced_from"]) > 1:
                cap_tier = self._estimate_weighted_probe_capacity(items, probe_overrides=probe_overrides)
            else:
                probe_key = f"slots={slot_count}|art={art_sig}"
                if probe_overrides and probe_key in probe_overrides:
                    p999_con, p999_nj = probe_overrides[probe_key]
                    cap_tier = CapacityTierQuantizer.quantize(len(items), p999_con, p999_nj)
                else:
                    cap_tier = self._estimate_probe_capacity(len(items), slot_count, sample_art)

            sig = TopologySignature(
                nq=self.humanoid.nq + extra_nq,
                nv=self.humanoid.nv + extra_nv,
                nu=self.humanoid.nu,
                nbody=self.humanoid.nbody + extra_nbody,
                ngeom=self.humanoid.ngeom + extra_ngeom,
                rigid_prop_slots=slot_count,
                articulated_signature=art_sig,
                solver_cfg_hash=self.solver_cfg_hash,
                capacity_tier=cap_tier,
                terrain_signature=terrain_sig,
                actuator_layout_hash=self.humanoid.actuator_layout_hash,
            )

            n_envs = len(items)
            slot_vids = np.zeros((n_envs, slot_count), dtype=np.int32)
            payloads = np.zeros((n_envs,), dtype=np.float32)
            frictions = np.zeros((n_envs, 3), dtype=np.float32)
            solrefs = np.zeros((n_envs, 2), dtype=np.float32)
            global_ids: List[int] = []
            bucket_recipes: List[EnvAssetRecipe] = []
            terrains: List[TerrainSpec] = []
            cart_active_flags: List[bool] = []
            active_slot_counts: List[int] = []

            for local_idx, (recipe, rigid_props, art_props) in enumerate(items):
                global_ids.append(recipe.env_id)
                bucket_recipes.append(recipe)
                terrains.append(recipe.terrain)
                cart_active_flags.append(len(art_props) > 0)
                active_slot_counts.append(len(rigid_props))
                payloads[local_idx] = recipe.robot_payload_kg
                frictions[local_idx] = recipe.contact_profile.friction
                solrefs[local_idx] = recipe.contact_profile.solref
                for s_idx, prop in enumerate(rigid_props):
                    slot_vids[local_idx, s_idx] = self.atlas.register_box_prop(prop)

            has_art = art_sig != "none"
            cart_mask: Optional[List[bool]] = (
                cart_active_flags if (has_art and not all(cart_active_flags)) else None
            )
            slots_per_env: Optional[List[int]] = (
                active_slot_counts if (slot_count > 0 and len(set(active_slot_counts)) > 1) else None
            )

            plans.append(
                BucketCompilePlan(
                    bucket_id=bucket_id,
                    signature=sig,
                    global_env_ids=global_ids,
                    recipes=bucket_recipes,
                    slot_variant_ids=slot_vids,
                    tier0_payload_kg=payloads,
                    tier0_friction=frictions,
                    tier0_solref=solrefs,
                    terrain_specs=terrains,
                    tier2_cart_active_mask=cart_mask,
                    tier1_active_slots_per_env=slots_per_env,
                    inactive_asset_policy=inactive_asset_policy,
                    coalesced_from=int(rec["coalesced_from"]),
                )
            )
        return plans

    def compile_top_k(
        self,
        recipes: Sequence[EnvAssetRecipe],
        probe_overrides: Dict[str, Tuple[float, float]] | None = None,
        launch_cost_world_eq: float = 1200.0,
        max_buckets: Optional[int] = None,
        inactive_asset_policy: str = "midair",
        inactive_dof_cost_ratio: Optional[float] = None,
        vram_budget_mb: Optional[float] = None,
        top_k: int = 2,
        include_single_per_terrain: bool = True,
    ) -> List[Tuple[float, float, List[BucketCompilePlan]]]:
        """Return top-k exact-DP Pareto-optimal compile plans (optionally plus K_terrain safety candidate) for empirical tie-breaking."""
        group_records = self._group_recipes_initial(recipes)
        candidates = self._coalesce_groups_exact_dp(
            group_records,
            launch_cost_world_eq=launch_cost_world_eq,
            max_buckets=max_buckets,
            inactive_asset_policy=inactive_asset_policy,
            inactive_dof_cost_ratio=inactive_dof_cost_ratio,
            vram_budget_mb=vram_budget_mb,
            probe_overrides=probe_overrides,
            return_top_k=max(1, int(top_k)),
        )
        if include_single_per_terrain and len(group_records) > 1:
            # Build 1-bucket-per-terrain safety candidate (minimum possible bucket count preserving terrain fidelity)
            by_t: Dict[str, List[Dict[str, Any]]] = {}
            for g in group_records:
                by_t.setdefault(str(g["terrain_sig"]), []).append(g)
            merged_per_t = [self._make_merged_group(gl) for gl in by_t.values()]
            if max_buckets is None or len(merged_per_t) <= int(max_buckets):
                m_t = sum(self._estimate_group_vram_mb(g, probe_overrides=probe_overrides) for g in merged_per_t)
                if vram_budget_mb is None or m_t <= float(vram_budget_mb):
                    c_t = sum(
                        self.estimate_bucket_cost(
                            len(g["items"]),
                            g["nv"],
                            g["terrain_sig"],
                            per_world_active_nvs=g.get("active_nvs"),
                            inactive_asset_policy=inactive_asset_policy,
                            inactive_dof_cost_ratio=inactive_dof_cost_ratio,
                        ) + float(launch_cost_world_eq)
                        for g in merged_per_t
                    )
                    merged_per_t_s = sorted(merged_per_t, key=lambda g: (int(g["slot_count"]), str(g["art_sig"]), str(g["terrain_sig"])))
                    sig_t = tuple((len(g["items"]), int(g["slot_count"]), str(g["art_sig"]), str(g["terrain_sig"])) for g in merged_per_t_s)
                    existing_sigs = {
                        tuple((len(g["items"]), int(g["slot_count"]), str(g["art_sig"]), str(g["terrain_sig"])) for g in grps)
                        for _, _, grps in candidates
                    }
                    if sig_t not in existing_sigs:
                        candidates.append((c_t, m_t, merged_per_t_s))

        out: List[Tuple[float, float, List[BucketCompilePlan]]] = []
        for cost, mem, grps in candidates:
            out.append((
                float(cost),
                float(mem),
                self._build_plans_from_groups(
                    grps,
                    probe_overrides=probe_overrides,
                    inactive_asset_policy=inactive_asset_policy,
                ),
            ))
        return out

    def compile(
        self,
        recipes: Sequence[EnvAssetRecipe],
        probe_overrides: Dict[str, Tuple[float, float]] | None = None,
        enable_coalescing: bool = False,
        launch_cost_world_eq: float = 1200.0,
        max_buckets: Optional[int] = None,
        inactive_asset_policy: str = "midair",
        inactive_dof_cost_ratio: Optional[float] = None,
        vram_budget_mb: Optional[float] = None,
        solver: str = "exact_dp",
    ) -> List[BucketCompilePlan]:
        """Group recipes into homogeneous buckets (with optional cost/VRAM-aware coalescing) and compile tables."""
        group_records = self._group_recipes_initial(recipes)

        if enable_coalescing or (max_buckets is not None and len(group_records) > int(max_buckets)):
            if solver == "exact_dp":
                dp_res = self._coalesce_groups_exact_dp(
                    group_records,
                    launch_cost_world_eq=launch_cost_world_eq,
                    max_buckets=max_buckets,
                    inactive_asset_policy=inactive_asset_policy,
                    inactive_dof_cost_ratio=inactive_dof_cost_ratio,
                    vram_budget_mb=vram_budget_mb,
                    probe_overrides=probe_overrides,
                    return_top_k=1,
                )
                group_records = dp_res[0][2]
            else:
                group_records = self._coalesce_groups(
                    group_records,
                    launch_cost_world_eq=launch_cost_world_eq,
                    max_buckets=max_buckets,
                    inactive_asset_policy=inactive_asset_policy,
                    inactive_dof_cost_ratio=inactive_dof_cost_ratio,
                    vram_budget_mb=vram_budget_mb,
                    probe_overrides=probe_overrides,
                )

        return self._build_plans_from_groups(
            group_records,
            probe_overrides=probe_overrides,
            inactive_asset_policy=inactive_asset_policy,
        )

    @staticmethod
    def terrain_spec_to_kind(spec: TerrainSpec) -> str:
        """Map declarative TerrainSpec to HumaLabManagerEnv terrain_kind."""
        kind = getattr(spec, "kind", "flat")
        if kind == "rough_hfield":
            return "rough"
        if kind == "narrow_stairs":
            return "stairs"
        return "flat"

    def to_bucket_specs(
        self,
        plans: Sequence[BucketCompilePlan],
        enable_sim2real: bool = True,
        shared_pool_drop_policy: str = "bucket",
        seed: int = 42,
    ) -> List["BucketSpec"]:
        """Lower compiled BucketCompilePlans directly into executable GPU BucketSpecs."""
        from ..core.bucketed_env import BucketSpec

        specs: List[BucketSpec] = []
        for idx, plan in enumerate(plans):
            t_kind = self.terrain_spec_to_kind(plan.terrain_specs[0]) if plan.terrain_specs else "flat"
            has_art = plan.signature.articulated_signature != "none"
            n_envs = plan.num_envs
            naconmax, njmax = plan.signature.capacity_tier
            nacon_pw = max(1, (naconmax + n_envs - 1) // n_envs)
            b_name = f"b{plan.bucket_id}_{t_kind}_s{plan.signature.rigid_prop_slots}_{'art' if has_art else 'noart'}"
            specs.append(
                BucketSpec(
                    name=b_name,
                    num_envs=n_envs,
                    terrain_kind=t_kind,
                    num_tier1_box_slots=int(plan.signature.rigid_prop_slots),
                    with_tier2_cart=bool(has_art),
                    enable_sim2real=enable_sim2real,
                    nacon_per_world=int(nacon_pw),
                    njmax_per_world=int(njmax),
                    naconmax_override=int(naconmax),
                    shared_pool_drop_policy=shared_pool_drop_policy,
                    seed=seed + idx,
                    global_env_ids=list(plan.global_env_ids),
                    tier2_cart_active_mask=plan.tier2_cart_active_mask,
                    tier1_active_slots_per_env=plan.tier1_active_slots_per_env,
                    inactive_asset_policy=plan.inactive_asset_policy,
                )
            )
        return specs

    def compile_env(
        self,
        recipes: Sequence[EnvAssetRecipe],
        device: str = "cuda:0",
        xml_path: str | None = None,
        enable_sim2real: bool = True,
        shared_pool_drop_policy: str = "bucket",
        shared_stream: bool = False,
        probe_overrides: Dict[str, Tuple[float, float]] | None = None,
        enable_coalescing: bool = False,
        launch_cost_world_eq: float = 1200.0,
        max_buckets: Optional[int] = None,
        inactive_asset_policy: str = "midair",
        inactive_dof_cost_ratio: Optional[float] = None,
        vram_budget_mb: Optional[float] = None,
        solver: str = "exact_dp",
        sync_log: bool = False,
        seed: int = 42,
    ) -> "HumaLabBucketedEnv":
        """End-to-end compilation: declarative EnvAssetRecipes -> executable GPU HumaLabBucketedEnv."""
        from ..core.bucketed_env import HumaLabBucketedEnv

        plans = self.compile(
            recipes,
            probe_overrides=probe_overrides,
            enable_coalescing=enable_coalescing,
            launch_cost_world_eq=launch_cost_world_eq,
            max_buckets=max_buckets,
            inactive_asset_policy=inactive_asset_policy,
            inactive_dof_cost_ratio=inactive_dof_cost_ratio,
            vram_budget_mb=vram_budget_mb,
            solver=solver,
        )
        specs = self.to_bucket_specs(
            plans,
            enable_sim2real=enable_sim2real,
            shared_pool_drop_policy=shared_pool_drop_policy,
            seed=seed,
        )
        env = HumaLabBucketedEnv(
            buckets=specs,
            device=device,
            xml_path=xml_path,
            shared_stream=shared_stream,
            sync_log=sync_log,
        )
        env.compile_plans = list(plans)
        return env
