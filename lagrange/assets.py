"""Unified asset resolution utilities re-exported under the `lagrange` namespace."""

from __future__ import annotations

from humalab.assets.paths import (
    BUILTIN_ASSET_CATALOG,
    CANONICAL_ASSET_ENV_VAR,
    DEPRECATED_ASSET_ENV_VARS,
    get_asset_search_roots,
    inspect_builtin_assets,
    resolve_asset_xml,
    sha256_file,
)

__all__ = [
    "BUILTIN_ASSET_CATALOG",
    "CANONICAL_ASSET_ENV_VAR",
    "DEPRECATED_ASSET_ENV_VARS",
    "get_asset_search_roots",
    "inspect_builtin_assets",
    "resolve_asset_xml",
    "sha256_file",
]
