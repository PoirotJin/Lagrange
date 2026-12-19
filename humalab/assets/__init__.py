"""Standalone robot asset definitions and MJCF builders (zero external framework dependency)."""

from .paths import (
    BUILTIN_ASSET_CATALOG,
    CANONICAL_ASSET_ENV_VAR,
    DEPRECATED_ASSET_ENV_VARS,
    get_asset_search_roots,
    inspect_builtin_assets,
    resolve_asset_xml,
    sha256_file,
)
from .robots import (
    ActuatorGroupCfg,
    RobotAssetCfg,
    build_robot_spec,
    cartpole_cfg,
    unitree_g1_29dof_cfg,
    unitree_go1_cfg,
)

__all__ = [
    "ActuatorGroupCfg",
    "BUILTIN_ASSET_CATALOG",
    "CANONICAL_ASSET_ENV_VAR",
    "DEPRECATED_ASSET_ENV_VARS",
    "RobotAssetCfg",
    "build_robot_spec",
    "cartpole_cfg",
    "get_asset_search_roots",
    "inspect_builtin_assets",
    "resolve_asset_xml",
    "sha256_file",
    "unitree_g1_29dof_cfg",
    "unitree_go1_cfg",
]
