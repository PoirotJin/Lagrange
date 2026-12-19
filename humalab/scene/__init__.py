from .compiler import (
    AssetAtlas,
    BucketCompilePlan,
    CapacityTierQuantizer,
    SceneCompiler,
    TopologySignature,
    VariantRecord,
)
from .recipe import (
    ArticulatedPropSpec,
    BoxPropSpec,
    ContactProfile,
    EnvAssetRecipe,
    FlatTerrainSpec,
    NarrowStairsSpec,
    PropSpec,
    RoughHeightfieldSpec,
    TerrainSpec,
)
from .runtime import (
    BucketRuntime,
    BucketStepResult,
    BucketedMultiGraphRuntime,
    WallClockBucketScheduler,
)
from .spec import (
    ArticulatedObjectSpec,
    RigidObjectSpec,
    RobotSpec,
    SceneObjectHandle,
    SceneSpec,
    build_heterogeneous_scene_env,
    build_scene_env,
    inject_scene_objects_into_mjspec,
    resolve_scene_object_handles,
)


def compile_recipes_to_env(recipes, **kwargs):
    """Compile declarative EnvAssetRecipes directly into an executable GPU/CPU HumaLabBucketedEnv."""
    from ..core.bucketed_env import HumaLabBucketedEnv

    return HumaLabBucketedEnv.from_recipes(recipes, **kwargs)


__all__ = [
    "ArticulatedObjectSpec",
    "ArticulatedPropSpec",
    "AssetAtlas",
    "BoxPropSpec",
    "BucketCompilePlan",
    "BucketRuntime",
    "BucketStepResult",
    "BucketedMultiGraphRuntime",
    "CapacityTierQuantizer",
    "ContactProfile",
    "EnvAssetRecipe",
    "FlatTerrainSpec",
    "NarrowStairsSpec",
    "PropSpec",
    "RigidObjectSpec",
    "RobotSpec",
    "RoughHeightfieldSpec",
    "SceneCompiler",
    "SceneObjectHandle",
    "SceneSpec",
    "TerrainSpec",
    "TopologySignature",
    "VariantRecord",
    "WallClockBucketScheduler",
    "build_heterogeneous_scene_env",
    "build_scene_env",
    "compile_recipes_to_env",
    "inject_scene_objects_into_mjspec",
    "resolve_scene_object_handles",
]
