"""Lagrange Core v1.4 (拉格朗日) — Generalized-Coordinate Heterogeneous Multi-Graph GPU RL Framework.

Provides the primary ``import lagrange`` namespace, including full transparent subpackage
forwarding (e.g., ``import lagrange.core.sim_env``, ``from lagrange.algos.amp import train_amp``)
while maintaining 100% backward compatibility with ``import humalab``.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from types import ModuleType
from typing import Optional, Sequence

from humalab import *  # noqa: F401, F403
from humalab import __all__ as _humalab_all, __version__
from humalab import (
    HumaLabBucketedEnv as LagrangeBucketedEnv,
    HumaLabGymVecEnv as LagrangeGymVecEnv,
    HumaLabManagerEnv as LagrangeManagerEnv,
    HumaLabRslRlVecEnv as LagrangeRslRlVecEnv,
    HumaLabSkrlVecEnv as LagrangeSkrlVecEnv,
)
from humalab.contact.sensor import (
    ContactSensor,
    ContactSensorCfg,
    ContactSensorView,
    feet_air_time_reward_fn,
    foot_contact_forces_obs_fn,
    undesired_contacts_penalty_fn,
)
from humalab.scene.spec import (
    ArticulatedObjectSpec,
    RigidObjectSpec,
    RobotSpec,
    SceneObjectHandle,
    SceneSpec,
    build_heterogeneous_scene_env,
    build_scene_env,
)
from lagrange.assets import (
    CANONICAL_ASSET_ENV_VAR,
    inspect_builtin_assets,
    resolve_asset_xml,
)
from lagrange.sensors import (
    BucketCameraSensor,
    CameraCfg,
    CameraNoiseCfg,
    MultiBucketCameraManager,
    VisionEnvWrapper,
)

__all__ = list(_humalab_all) + [
    "CANONICAL_ASSET_ENV_VAR",
    "LagrangeManagerEnv",
    "LagrangeBucketedEnv",
    "LagrangeRslRlVecEnv",
    "LagrangeSkrlVecEnv",
    "LagrangeGymVecEnv",
    "RobotSpec",
    "RigidObjectSpec",
    "ArticulatedObjectSpec",
    "SceneSpec",
    "SceneObjectHandle",
    "build_scene_env",
    "build_heterogeneous_scene_env",
    "ContactSensor",
    "ContactSensorCfg",
    "ContactSensorView",
    "feet_air_time_reward_fn",
    "foot_contact_forces_obs_fn",
    "undesired_contacts_penalty_fn",
    "CameraCfg",
    "CameraNoiseCfg",
    "BucketCameraSensor",
    "MultiBucketCameraManager",
    "VisionEnvWrapper",
    "inspect_builtin_assets",
    "resolve_asset_xml",
]


class _LagrangeAliasLoader(importlib.abc.Loader):
    """Loads ``lagrange.<subpath>`` by forwarding to ``humalab.<subpath>``."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        target = importlib.import_module(self._target_name)
        sys.modules[spec.name] = target
        return target

    def exec_module(self, module: ModuleType) -> None:
        return None


class _LagrangeAliasFinder(importlib.abc.MetaPathFinder):
    """Transparently resolves ``lagrange.*`` submodule imports to ``humalab.*``."""

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Optional[ModuleType] = None,
    ) -> Optional[importlib.machinery.ModuleSpec]:
        if not fullname.startswith("lagrange."):
            return None
        target_name = "humalab." + fullname[len("lagrange.") :]
        try:
            target_spec = importlib.util.find_spec(target_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            return None
        if target_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_LagrangeAliasLoader(target_name),
            is_package=target_spec.submodule_search_locations is not None,
        )


if not any(isinstance(f, _LagrangeAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _LagrangeAliasFinder())
