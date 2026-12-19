"""Declarative per-environment asset recipes for single-embodiment humanoid RL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Union


@dataclass(frozen=True)
class ContactProfile:
    """Physical contact stiffness/damping & friction profile (Tier 0 per-world batched)."""

    name: str = "hard_rubber"
    solref: tuple[float, float] = (0.015, 1.0)
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    friction: tuple[float, float, float] = (0.85, 0.005, 0.0001)
    margin: float = 0.002


@dataclass(frozen=True)
class FlatTerrainSpec:
    kind: Literal["flat"] = "flat"
    tile_id: str = "flat_default"
    size_xy: tuple[float, float] = (8.0, 8.0)


@dataclass(frozen=True)
class NarrowStairsSpec:
    kind: Literal["narrow_stairs"] = "narrow_stairs"
    tile_id: str = "stairs_default"
    step_height: float = 0.16
    step_depth: float = 0.24  # Narrow tread to stress foot placement
    num_steps: int = 8
    width: float = 2.0


@dataclass(frozen=True)
class RoughHeightfieldSpec:
    kind: Literal["rough_hfield"] = "rough_hfield"
    tile_id: str = "rough_default"
    amplitude: float = 0.06
    resolution: float = 0.04
    seed: int = 0


TerrainSpec = Union[FlatTerrainSpec, NarrowStairsSpec, RoughHeightfieldSpec]


@dataclass(frozen=True)
class BoxPropSpec:
    """Rigid graspable/carryable box prop (fits in Tier 1 fixed prop slots)."""

    kind: Literal["box"] = "box"
    asset_id: str = "carry_box_std"
    half_extents: tuple[float, float, float] = (0.16, 0.14, 0.14)
    mass_kg: float = 3.0
    friction: float = 0.75


@dataclass(frozen=True)
class ArticulatedPropSpec:
    """Articulated prop (door/cart/drawer) that changes DoF -> triggers Tier 2 bucket."""

    kind: Literal["articulated"] = "articulated"
    asset_id: str = "push_cart"
    dof: int = 2
    num_bodies: int = 3
    num_geoms: int = 6
    mass_kg: float = 12.0


PropSpec = Union[BoxPropSpec, ArticulatedPropSpec]


@dataclass(frozen=True)
class EnvAssetRecipe:
    """Per-environment declarative scene configuration.

    MVP Scope: Single humanoid embodiment (fixed robot DoF/obs/action space) +
    per-env dynamic terrain & optional rigid/articulated props.
    """

    env_id: int
    terrain: TerrainSpec = field(default_factory=FlatTerrainSpec)
    props: tuple[PropSpec, ...] = ()
    robot_payload_kg: float = 0.0  # Automatically downgraded to Tier 0 torso mass/inertia
    contact_profile: ContactProfile = field(default_factory=ContactProfile)
    curriculum_difficulty: float = 0.0
