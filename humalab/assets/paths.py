"""Unified Asset Resolution & Provenance Manifest for Lagrange / HumaLab.

Canonical environment variable:
    LAGRANGE_ASSET_ROOT   (single path or os.pathsep-separated search roots)

Deprecated aliases (still accepted with a one-time DeprecationWarning):
    LAGRANGE_ASSETS_DIR
    HUMALAB_ASSETS_DIR

Search order (strictly machine-agnostic; NO hardcoded developer `/root/...` paths):
  1. Explicit `explicit_path` argument (if provided)
  2. Directories listed in `$LAGRANGE_ASSET_ROOT` (checking both `<root>/<rel>`,
     `<root>/assets/<rel>`, and `<root>/ufo_root/<rel>`)
  3. Deprecated `$LAGRANGE_ASSETS_DIR` / `$HUMALAB_ASSETS_DIR` (warns once)
  4. Package-local `<repo>/assets`, `<repo>/ufo_root`, and `humalab/assets/xmls`
  5. Optional read-only `site-packages/mjlab/asset_zoo/robots` XML lookup (no Python import)
"""

from __future__ import annotations

import hashlib
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

CANONICAL_ASSET_ENV_VAR = "LAGRANGE_ASSET_ROOT"
DEPRECATED_ASSET_ENV_VARS: Tuple[str, ...] = ("LAGRANGE_ASSETS_DIR", "HUMALAB_ASSETS_DIR")

_WARNED_DEPRECATED_VARS: Set[str] = set()
_PKG_ASSETS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _split_env_paths(raw: str) -> List[Path]:
    parts: List[Path] = []
    for item in raw.split(os.pathsep):
        s = item.strip()
        if s:
            parts.append(Path(s).expanduser())
    return parts


def get_asset_search_roots(*, warn_deprecated: bool = True) -> List[Path]:
    """Return ordered, deduplicated asset search roots with zero hardcoded machine paths."""
    roots: List[Path] = []

    def _add(p: Path) -> None:
        if p not in roots:
            roots.append(p)

    def _add_with_subdirs(base: Path) -> None:
        _add(base)
        _add(base / "assets")
        _add(base / "ufo_root")

    canonical = os.environ.get(CANONICAL_ASSET_ENV_VAR, "").strip()
    if canonical:
        for base in _split_env_paths(canonical):
            _add_with_subdirs(base)

    for legacy_var in DEPRECATED_ASSET_ENV_VARS:
        val = os.environ.get(legacy_var, "").strip()
        if not val:
            continue
        if warn_deprecated and legacy_var not in _WARNED_DEPRECATED_VARS:
            _WARNED_DEPRECATED_VARS.add(legacy_var)
            warnings.warn(
                f"Environment variable '{legacy_var}' is deprecated; "
                f"please set '{CANONICAL_ASSET_ENV_VAR}' instead.",
                DeprecationWarning,
                stacklevel=3,
            )
        for base in _split_env_paths(val):
            _add_with_subdirs(base)

    # Package / repo local asset folders (works both editable and inside a workspace)
    _add(_PKG_ASSETS_DIR / "xmls")
    _add(_REPO_ROOT / "assets")
    _add(_REPO_ROOT / "ufo_root")

    # Optional read-only XML discovery in installed site-packages (zero Python import!)
    for sp in sys.path:
        if sp and ("site-packages" in sp or "dist-packages" in sp):
            _add(Path(sp) / "mjlab" / "asset_zoo" / "robots")

    return roots


def resolve_asset_xml(
    rel_candidates: Sequence[str],
    explicit_path: Optional[str] = None,
) -> str:
    """Locate a robot/scene MJCF XML from explicit path or unified search roots."""
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.exists():
            return str(p.resolve())
        raise FileNotFoundError(f"Explicit robot XML not found: {explicit_path}")

    roots = get_asset_search_roots(warn_deprecated=True)
    for root in roots:
        if not root.exists():
            continue
        for rel in rel_candidates:
            cand = root / rel
            if cand.exists():
                return str(cand.resolve())

    searched = [str(r) for r in roots if r.exists()] or [str(r) for r in roots[:4]]
    raise FileNotFoundError(
        f"Could not locate asset XML from candidates {list(rel_candidates)}. "
        f"Searched: {searched}. "
        f"Set {CANONICAL_ASSET_ENV_VAR}=/path/to/your/assets (or pass xml_path explicitly)."
    )


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of an asset file for experiment provenance."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


BUILTIN_ASSET_CATALOG: Dict[str, List[str]] = {
    "unitree_g1_29dof": ["unitree_g1/g1_mocap_29dof.xml", "unitree_g1/xmls/g1.xml"],
    "unitree_g1_23dof": [
        "unitree_g1/xmls/g1_23dof.xml",
        "unitree_g1/g1_23dof.xml",
        "unitree_g1_23dof/g1_23dof.xml",
        "robots/unitree_g1/xmls/g1_23dof.xml",
    ],
    "casbot02_23dof": [
        "casbot_02/xml/CASBOT02_ENCOS_5dof_skeleton_20250904.xml",
        "casbot_02/casbot02_23dof.xml",
        "casbot_02/xml/casbot02_23dof.xml",
    ],
    "casbot02_27dof": [
        "casbot_02_27dof/casbot02_27dof.xml",
        "casbot_02/xml/casbot02_27dof.xml",
        "casbot02_27dof/casbot02_27dof.xml",
    ],
    "unitree_go1": ["unitree_go1/xmls/go1.xml"],
    "franka_panda": ["franka_emika_panda/panda_no_tendon.xml"],
    "unitree_g1_21dof": [
        "g1_assets/assets/unitree_g1_23dof/g1_21dof.xml",
        "ufo_root/g1_assets/assets/unitree_g1_23dof/g1_21dof.xml",
    ],
}


def inspect_builtin_assets(*, include_sha256: bool = True) -> Dict[str, Dict[str, Any]]:
    """Inspect availability and optional content hashes of all built-in robot XML assets."""
    out: Dict[str, Dict[str, Any]] = {}
    for label, candidates in BUILTIN_ASSET_CATALOG.items():
        try:
            resolved = resolve_asset_xml(candidates)
            entry: Dict[str, Any] = {"status": "OK", "path": resolved}
            if include_sha256:
                entry["sha256"] = sha256_file(resolved)
            out[label] = entry
        except FileNotFoundError:
            out[label] = {"status": "MISSING", "path": "", "candidates": list(candidates)}
    return out
