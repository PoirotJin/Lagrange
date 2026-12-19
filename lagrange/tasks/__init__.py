"""Flat, readable Python-dataclass Task Registry for Lagrange (zero Hydra / nested config bloat)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class TaskSpec:
    """Single-layer task specification (100% plain Python dataclass, zero inheritance chains)."""

    name: str
    description: str
    robot: str
    heterogeneous: bool
    num_buckets: int
    topologies: List[str]
    default_num_envs: int = 4096
    default_iters: int = 200
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256, 128])
    actor_obs_key: str = "policy"
    critic_obs_key: str = "critic"
    obs_normalization: bool = True
    build_env_fn: Optional[Callable[..., Any]] = None
    build_cpu_play_env_fn: Optional[Callable[..., Any]] = None


TASKS: Dict[str, TaskSpec] = {}


def register_task(spec: TaskSpec) -> TaskSpec:
    TASKS[spec.name] = spec
    return spec


def get_task(name: str) -> TaskSpec:
    import lagrange.tasks.builtins  # noqa: F401 — ensure built-ins are registered

    if name not in TASKS:
        avail = ", ".join(sorted(TASKS.keys()))
        raise KeyError(f"Unknown Lagrange task '{name}'. Available tasks: {avail}")
    return TASKS[name]


def list_tasks() -> List[TaskSpec]:
    import lagrange.tasks.builtins  # noqa: F401

    return [TASKS[k] for k in sorted(TASKS.keys())]
