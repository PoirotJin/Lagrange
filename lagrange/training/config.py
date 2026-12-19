"""Flat Python-dataclass training configuration with YAML/JSON loading and `--set` CLI overrides.

Supports `PyYAML` when installed AND includes a lightweight stdlib YAML subset parser/serializer
fallback so `.yaml` / `.yml` / `.json` experiment configs work out-of-the-box with zero extra deps.
"""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, get_args, get_origin


@dataclass
class ModelCfg:
    hidden_dims: Optional[List[int]] = None
    activation: str = "elu"
    obs_normalization: Optional[bool] = None
    init_noise_std: float = 0.8


@dataclass
class PPOAlgoCfg:
    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-3
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    clip_param: float = 0.2
    entropy_coef: float = 0.005
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    max_grad_norm: float = 1.0


@dataclass
class GuardCfg:
    enabled: bool = True
    fill_threshold: float = 0.90
    growth_factor: float = 1.50
    max_nacon_per_world: int = 256
    max_njmax: int = 640
    max_resizes_per_bucket: int = 4
    check_interval: int = 10
    warmup_every_iter_until: int = 5
    max_vram_mb: Optional[float] = None
    vram_headroom_mb: float = 512.0


@dataclass
class LoggingCfg:
    tensorboard: bool = True
    jsonl: bool = True
    save_interval: int = 50
    keep_last_k: int = 0  # 0 = keep all periodic checkpoints
    eval_interval: int = 0  # 0 = disabled unless requested
    eval_steps: int = 250
    eval_cmd_vx: float = 0.65
    eval_topologies: Optional[List[str]] = None
    eval_seed: int = 999


@dataclass
class TrainConfig:
    task: str = "g1-4topo"
    num_envs: Optional[int] = None
    iters: Optional[int] = None
    seed: int = 42
    device: str = "cuda:0"
    fault_mode: str = "compat_timeout"
    max_fault_rate: float = 0.25
    max_consecutive_fault_steps: int = 50
    auto_calibrate: bool = True
    strict_git: bool = False
    out_dir: str = "runs/lagrange_cli"
    run_name: Optional[str] = None
    resume: Optional[str] = None
    actor: ModelCfg = field(default_factory=ModelCfg)
    critic: ModelCfg = field(default_factory=ModelCfg)
    ppo: PPOAlgoCfg = field(default_factory=PPOAlgoCfg)
    guard: GuardCfg = field(default_factory=GuardCfg)
    logging: LoggingCfg = field(default_factory=LoggingCfg)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Lightweight YAML/JSON parser & serializer (PyYAML if present, stdlib fallback)
# ---------------------------------------------------------------------------
def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s or s.lower() in ("null", "none", "~"):
        return None
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.startswith("[") and s.endswith("]"):
        try:
            return json.loads(s)
        except Exception:
            try:
                return ast.literal_eval(s)
            except Exception:
                inner = s[1:-1].strip()
                if not inner:
                    return []
                return [_parse_scalar(part) for part in inner.split(",")]
    if s.startswith("{") and s.endswith("}"):
        try:
            return json.loads(s)
        except Exception:
            try:
                return ast.literal_eval(s)
            except Exception:
                return s
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        return s


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Parse YAML or JSON text into a Python dictionary (uses PyYAML when installed)."""
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("{"):
        data = json.loads(stripped)
        if not isinstance(data, dict):
            raise ValueError("Top-level config must be a mapping/dict.")
        return data

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError("Top-level YAML config must be a mapping/dict.")
        return data
    except ImportError:
        pass

    # Clean indentation-based stdlib YAML subset parser (nested dicts, inline lists, block lists, scalars)
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(-1, root)]
    lines = text.splitlines()
    for lineno, raw_line in enumerate(lines, start=1):
        clean = _strip_inline_comment(raw_line)
        if not clean.strip():
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        content = clean.lstrip(" ")

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()

        parent = stack[-1][1]
        if content.startswith("- "):
            val = _parse_scalar(content[2:])
            if not isinstance(parent, list):
                raise ValueError(f"Unexpected YAML list item at line {lineno}: {raw_line!r}")
            parent.append(val)
            continue

        if ":" not in content:
            raise ValueError(f"Invalid YAML syntax at line {lineno}: {raw_line!r}")
        key, rest = content.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if not isinstance(parent, dict):
            raise ValueError(f"Expected mapping at line {lineno}: {raw_line!r}")

        if rest == "":
            # Peek next non-empty line to decide whether nested mapping or block list
            next_is_list = False
            for nxt in lines[lineno:]:
                nc = _strip_inline_comment(nxt)
                if not nc.strip():
                    continue
                n_indent = len(nc) - len(nc.lstrip(" "))
                if n_indent > indent and nc.lstrip(" ").startswith("- "):
                    next_is_list = True
                break
            container: Any = [] if next_is_list else {}
            parent[key] = container
            stack.append((indent, container))
        else:
            parent[key] = _parse_scalar(rest)
    return root


def _format_yaml_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, list):
        return "[" + ", ".join(_format_yaml_scalar(v) for v in val) + "]"
    s = str(val)
    if s == "" or any(ch in s for ch in (":", "#", "{", "}", "[", "]", "\n")) or s.lower() in ("true", "false", "null", "none"):
        return json.dumps(s)
    return s


def dump_simple_yaml(data: Dict[str, Any]) -> str:
    """Serialize a nested config dict into clean YAML (uses PyYAML when installed)."""
    try:
        import yaml  # type: ignore

        return yaml.safe_dump(data, sort_keys=False, default_flow_style=False, allow_unicode=True)
    except ImportError:
        pass

    lines: List[str] = []

    def _emit(obj: Dict[str, Any], level: int) -> None:
        pad = "  " * level
        for k, v in obj.items():
            if isinstance(v, dict):
                lines.append(f"{pad}{k}:")
                _emit(v, level + 1)
            else:
                lines.append(f"{pad}{k}: {_format_yaml_scalar(v)}")

    _emit(data, 0)
    return "\n".join(lines) + "\n"


def load_config_dict(path: str | Path) -> Dict[str, Any]:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f"Top-level JSON config in {p} must be an object.")
        return data
    return parse_simple_yaml(text)


# ---------------------------------------------------------------------------
# Strict dataclass merging & `--set a.b=c` override application
# ---------------------------------------------------------------------------
def _coerce_value(val: Any, target_type: Any, cur_val: Any) -> Any:
    if val is None:
        return None
    origin = get_origin(target_type)
    if origin is Union:
        args = [a for a in get_args(target_type) if a is not type(None)]
        if len(args) == 1:
            return _coerce_value(val, args[0], cur_val)
    if origin is list:
        elem_args = get_args(target_type)
        elem_t = elem_args[0] if elem_args else Any
        if isinstance(val, str):
            parsed = _parse_scalar(val)
            if isinstance(parsed, list):
                val = parsed
            else:
                val = [x.strip() for x in val.split(",") if x.strip()]
        if not isinstance(val, (list, tuple)):
            raise ValueError(f"Expected list value, got {val!r}")
        if elem_t is Any:
            return list(val)
        return [_coerce_value(x, elem_t, None) for x in val]
    if target_type is bool or isinstance(cur_val, bool):
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes", "on"):
                return True
            if low in ("false", "0", "no", "off"):
                return False
        return bool(val)
    if target_type is int:
        return int(val)
    if target_type is float:
        return float(val)
    if target_type is str:
        return str(val)
    return val


def _apply_mapping_to_dataclass(obj: Any, data: Dict[str, Any], prefix: str = "") -> None:
    valid_fields = {f.name: f for f in fields(obj)}
    # Resolve string annotations cleanly using module globals
    from typing import get_type_hints

    hints = get_type_hints(type(obj))
    for k, v in data.items():
        if k not in valid_fields:
            full_k = f"{prefix}{k}"
            raise KeyError(f"Unknown config field '{full_k}'. Valid fields: {sorted(valid_fields.keys())}")
        cur = getattr(obj, k)
        if is_dataclass(cur):
            if not isinstance(v, dict):
                raise ValueError(f"Config section '{prefix}{k}' must be a mapping, got {type(v).__name__}")
            _apply_mapping_to_dataclass(cur, v, prefix=f"{prefix}{k}.")
        else:
            coerced = _coerce_value(v, hints.get(k, Any), cur)
            setattr(obj, k, coerced)


def apply_dot_overrides(cfg: TrainConfig, overrides: Sequence[str]) -> TrainConfig:
    """Apply repeatable CLI overrides like `ppo.learning_rate=3e-4` or `actor.hidden_dims=[512,256,128]`."""
    from typing import get_type_hints

    for raw in overrides:
        if "=" not in raw:
            raise ValueError(f"Invalid --set override '{raw}'; expected 'key=value' or 'section.key=value'.")
        path_str, val_str = raw.split("=", 1)
        keys = [p.strip() for p in path_str.strip().split(".") if p.strip()]
        if not keys:
            raise ValueError(f"Empty key in --set override: '{raw}'")
        target: Any = cfg
        for part in keys[:-1]:
            if not is_dataclass(target) or not hasattr(target, part):
                raise KeyError(f"Unknown config section '{part}' in override '{raw}'")
            target = getattr(target, part)
            if not is_dataclass(target):
                raise KeyError(f"Config field '{part}' in override '{raw}' is not a nested section")
        leaf = keys[-1]
        valid = {f.name for f in fields(target)}
        if leaf not in valid:
            raise KeyError(f"Unknown config key '{path_str}'. Valid keys: {sorted(valid)}")
        hints = get_type_hints(type(target))
        parsed = _parse_scalar(val_str)
        coerced = _coerce_value(parsed, hints.get(leaf, Any), getattr(target, leaf))
        setattr(target, leaf, coerced)
    return cfg


def load_train_config(
    config_path: Optional[str | Path] = None,
    *,
    overrides: Sequence[str] = (),
) -> TrainConfig:
    """Construct a `TrainConfig` from defaults -> optional YAML/JSON file -> optional `--set` overrides."""
    cfg = TrainConfig()
    if config_path is not None:
        raw_dict = load_config_dict(config_path)
        _apply_mapping_to_dataclass(cfg, raw_dict)
    if overrides:
        apply_dot_overrides(cfg, overrides)
    if cfg.fault_mode not in ("strict", "compat_timeout", "validity_aware"):
        raise ValueError(
            f"Unsupported fault_mode={cfg.fault_mode!r}; expected 'strict', 'compat_timeout', or 'validity_aware'."
        )
    return cfg


def build_rsl_rl_train_cfg(cfg: TrainConfig, spec: Any, resolved_iters: int, run_name: str) -> Dict[str, Any]:
    """Convert `TrainConfig` + `TaskSpec` into the exact dict expected by `rsl-rl-lib` `OnPolicyRunner`."""
    actor_hdims = list(cfg.actor.hidden_dims) if cfg.actor.hidden_dims is not None else list(spec.hidden_dims)
    critic_hdims = list(cfg.critic.hidden_dims) if cfg.critic.hidden_dims is not None else list(actor_hdims)
    actor_norm = bool(spec.obs_normalization) if cfg.actor.obs_normalization is None else bool(cfg.actor.obs_normalization)
    critic_norm = bool(spec.obs_normalization) if cfg.critic.obs_normalization is None else bool(cfg.critic.obs_normalization)

    return {
        "seed": int(cfg.seed),
        "num_steps_per_env": int(cfg.ppo.num_steps_per_env),
        "max_iterations": int(resolved_iters),
        # Checkpointing is owned cleanly by Lagrange's lifecycle manager (actor+critic+optimizer+normalizer+guard)
        "save_interval": max(int(resolved_iters) + 100, 999999),
        "experiment_name": str(spec.name),
        "run_name": str(run_name),
        "obs_groups": {"actor": [spec.actor_obs_key], "critic": [spec.critic_obs_key]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": actor_hdims,
            "activation": str(cfg.actor.activation),
            "obs_normalization": actor_norm,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": float(cfg.actor.init_noise_std),
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": critic_hdims,
            "activation": str(cfg.critic.activation),
            "obs_normalization": critic_norm,
        },
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": int(cfg.ppo.num_learning_epochs),
            "num_mini_batches": int(cfg.ppo.num_mini_batches),
            "learning_rate": float(cfg.ppo.learning_rate),
            "schedule": str(cfg.ppo.schedule),
            "gamma": float(cfg.ppo.gamma),
            "lam": float(cfg.ppo.lam),
            "desired_kl": float(cfg.ppo.desired_kl),
            "clip_param": float(cfg.ppo.clip_param),
            "entropy_coef": float(cfg.ppo.entropy_coef),
            "value_loss_coef": float(cfg.ppo.value_loss_coef),
            "use_clipped_value_loss": bool(cfg.ppo.use_clipped_value_loss),
            "max_grad_norm": float(cfg.ppo.max_grad_norm),
        },
    }
