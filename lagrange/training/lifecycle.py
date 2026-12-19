"""Full Training Lifecycle for Lagrange: TensorBoard/JSONL logging, full checkpoint/resume, and periodic CPU eval.

Run directory layout:
  <out_dir>/<run_name>/
    config.yaml                 # Resolved TrainConfig snapshot
    manifest.json               # Git SHA, dirty flag, package versions, resolved asset paths & SHA-256 hashes
    metrics.jsonl               # Per-iteration & periodic-eval structured records (ready for wall-clock plots)
    tensorboard/                # Native TensorBoard events (SummaryWriter when tensorboard is installed)
    checkpoints/
      iter_000050.pt            # Periodic full checkpoints (atomic writes)
      latest.pt                 # Latest full checkpoint (used by `--resume <run_dir>`)
      best.pt                   # Best checkpoint by periodic eval return (or train reward)
    evaluations/
      eval_iter_000050.json     # Independent CPU MuJoCo 4.1 eval snapshots
    run_summary.json            # Final run summary
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from humalab.assets.paths import inspect_builtin_assets
from lagrange.training.config import TrainConfig, build_rsl_rl_train_cfg, dump_simple_yaml

CHECKPOINT_VERSION = 2


# ---------------------------------------------------------------------------
# Run directory layout & Dual Logger (JSONL + TensorBoard)
# ---------------------------------------------------------------------------
class RunDirectory:
    """Manages structured artifacts for a single training run."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.checkpoints_dir = self.root / "checkpoints"
        self.evaluations_dir = self.root / "evaluations"
        self.tensorboard_dir = self.root / "tensorboard"
        self.config_path = self.root / "config.yaml"
        self.manifest_path = self.root / "manifest.json"
        self.metrics_path = self.root / "metrics.jsonl"
        self.summary_path = self.root / "run_summary.json"
        self.latest_ckpt_path = self.checkpoints_dir / "latest.pt"
        self.best_ckpt_path = self.checkpoints_dir / "best.pt"

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.evaluations_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)

    def periodic_ckpt_path(self, iteration: int) -> Path:
        return self.checkpoints_dir / f"iter_{int(iteration):06d}.pt"

    def eval_snapshot_path(self, iteration: int) -> Path:
        return self.evaluations_dir / f"eval_iter_{int(iteration):06d}.json"


class TrainingLogger:
    """Writes structured per-iteration / eval metrics to both `metrics.jsonl` and TensorBoard."""

    def __init__(
        self,
        run_dir: RunDirectory,
        *,
        enable_tensorboard: bool = True,
        enable_jsonl: bool = True,
    ) -> None:
        self.run_dir = run_dir
        self.enable_jsonl = bool(enable_jsonl)
        self.enable_tensorboard = bool(enable_tensorboard)
        self.tb_writer: Any = None
        self.tensorboard_active: bool = False

        if self.enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter  # type: ignore

                self.tb_writer = SummaryWriter(log_dir=str(run_dir.tensorboard_dir))
                self.tensorboard_active = True
            except Exception:
                self.tb_writer = None
                self.tensorboard_active = False

    def log_record(
        self,
        record: Dict[str, Any],
        *,
        step: int,
        tb_scalars: Optional[Dict[str, float]] = None,
    ) -> None:
        if self.enable_jsonl:
            with self.run_dir.metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
        if self.tb_writer is not None and tb_scalars:
            for tag, val in tb_scalars.items():
                if val is not None and np.isfinite(float(val)):
                    self.tb_writer.add_scalar(tag, float(val), global_step=int(step))
            self.tb_writer.flush()

    def close(self) -> None:
        if self.tb_writer is not None:
            try:
                self.tb_writer.flush()
                self.tb_writer.close()
            except Exception:
                pass
            self.tb_writer = None


# ---------------------------------------------------------------------------
# RNG, Bucket Budget & Environment Normalizer Serialization Helpers
# ---------------------------------------------------------------------------
def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not isinstance(state, dict):
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        t_cpu = state["torch_cpu"]
        if isinstance(t_cpu, torch.Tensor):
            torch.set_rng_state(t_cpu.cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = state["torch_cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            try:
                torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in cuda_states])
            except Exception:
                pass


def _unwrap_bucket_container(env: Any) -> Any:
    base = env
    while not hasattr(base, "envs") and not hasattr(base, "mjm"):
        inner = getattr(base, "_env", None) or getattr(base, "env", None)
        if inner is None:
            break
        base = inner
    return base


def extract_bucket_budgets(env: Any) -> List[Dict[str, Any]]:
    base = _unwrap_bucket_container(env)
    sub_envs = list(base.envs) if hasattr(base, "envs") else [base]
    sub_names = list(getattr(base, "bucket_names", [f"b{i}" for i in range(len(sub_envs))]))
    return [
        {
            "name": str(nm),
            "num_envs": int(getattr(be, "num_envs", 0)),
            "naconmax": int(getattr(be, "naconmax", 0)),
            "njmax": int(getattr(be, "njmax", 0)),
        }
        for nm, be in zip(sub_names, sub_envs)
    ]


def apply_bucket_budgets(
    env: Any,
    budgets: Optional[List[Dict[str, Any]]],
    *,
    guard: Optional[Any] = None,
) -> None:
    if not budgets:
        return
    base = _unwrap_bucket_container(env)
    sub_envs = list(base.envs) if hasattr(base, "envs") else [base]
    sub_names = list(getattr(base, "bucket_names", [f"b{i}" for i in range(len(sub_envs))]))
    by_name = {str(b["name"]): b for b in budgets if isinstance(b, dict) and "name" in b}
    checker = guard if (guard is not None and hasattr(guard, "_preflight_vram_check")) else MonotonicHighWaterGuard(env)
    for idx, (nm, be) in enumerate(zip(sub_names, sub_envs)):
        rec = by_name.get(str(nm)) or (budgets[idx] if idx < len(budgets) else None)
        if rec is None or not getattr(be, "use_gpu", False):
            continue
        t_na = int(rec.get("naconmax", getattr(be, "naconmax", 0)))
        t_nj = int(rec.get("njmax", getattr(be, "njmax", 0)))
        if (t_na > int(be.naconmax) or t_nj > int(be.njmax)) and hasattr(be, "resize_contact_budget"):
            ok_vram, ref_reason, _, _, _ = checker._preflight_vram_check(be, t_na, t_nj)
            if not ok_vram:
                import warnings as _warnings

                _warnings.warn(
                    f"[apply_bucket_budgets] Refused unsafe budget restore on bucket '{nm}': "
                    f"{ref_reason} (requested naconmax {be.naconmax}->{t_na}, njmax {be.njmax}->{t_nj}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            be.resize_contact_budget(t_na, t_nj)


def _extract_env_normalizer_state(env: Any) -> Optional[Dict[str, Any]]:
    cur = env
    while cur is not None:
        if hasattr(cur, "policy_norm") and hasattr(cur, "state_dict"):
            return cur.state_dict()
        cur = getattr(cur, "_env", None) or getattr(cur, "env", None)
    return None


def _restore_env_normalizer_state(env: Any, state: Optional[Dict[str, Any]]) -> None:
    if not isinstance(state, dict):
        return
    cur = env
    while cur is not None:
        if hasattr(cur, "policy_norm") and hasattr(cur, "load_state_dict"):
            cur.load_state_dict(state)
            return
        cur = getattr(cur, "_env", None) or getattr(cur, "env", None)


def _move_state_dict_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _move_state_dict_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_state_dict_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_state_dict_to_cpu(v) for v in obj)
    return obj


def _extract_runner_alg_state(runner: Any) -> Dict[str, Any]:
    """Extract full actor + critic + optimizer (+ normalizers) state across rsl-rl v2..v6."""
    alg = getattr(runner, "alg", None)
    if alg is None:
        return {}
    if hasattr(alg, "save") and callable(alg.save):
        raw = alg.save()
        if isinstance(raw, dict):
            return _move_state_dict_to_cpu(raw)

    out: Dict[str, Any] = {}
    if hasattr(alg, "actor") and alg.actor is not None:
        out["actor_state_dict"] = _move_state_dict_to_cpu(alg.actor.state_dict())
    if hasattr(alg, "critic") and alg.critic is not None:
        out["critic_state_dict"] = _move_state_dict_to_cpu(alg.critic.state_dict())
    if hasattr(alg, "policy") and alg.policy is not None and "actor_state_dict" not in out:
        out["model_state_dict"] = _move_state_dict_to_cpu(alg.policy.state_dict())
    if hasattr(alg, "optimizer") and alg.optimizer is not None:
        out["optimizer_state_dict"] = _move_state_dict_to_cpu(alg.optimizer.state_dict())
    return out


def _load_runner_alg_state(runner: Any, ckpt: Dict[str, Any], device: str) -> None:
    """Restore full actor + critic + optimizer state into an `OnPolicyRunner`."""
    alg = getattr(runner, "alg", None)
    if alg is None:
        return
    if hasattr(alg, "load") and callable(alg.load) and "actor_state_dict" in ckpt and "critic_state_dict" in ckpt:
        load_cfg = {
            "actor": True,
            "critic": True,
            "optimizer": "optimizer_state_dict" in ckpt,
            "iteration": False,
        }
        alg.load(ckpt, load_cfg=load_cfg, strict=True)
        return

    if "actor_state_dict" in ckpt and hasattr(alg, "actor") and alg.actor is not None:
        alg.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    if "critic_state_dict" in ckpt and hasattr(alg, "critic") and alg.critic is not None:
        alg.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
    if "model_state_dict" in ckpt and hasattr(alg, "policy") and alg.policy is not None:
        alg.policy.load_state_dict(ckpt["model_state_dict"], strict=True)
    if "optimizer_state_dict" in ckpt and hasattr(alg, "optimizer") and alg.optimizer is not None:
        alg.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        # Ensure optimizer tensor states reside on target device
        for st in alg.optimizer.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device)
        if hasattr(alg, "learning_rate") and alg.optimizer.param_groups:
            alg.learning_rate = float(alg.optimizer.param_groups[0]["lr"])


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))


def save_training_checkpoint(
    path: Path,
    *,
    runner: Any,
    env: Any,
    task_name: str,
    seed: int,
    iteration: int,
    total_env_steps: int,
    elapsed_wall_s: float,
    rsl_cfg: Dict[str, Any],
    train_config: Dict[str, Any],
    guard: Optional[Any] = None,
    provenance: Optional[Dict[str, Any]] = None,
    asset_manifest: Optional[Dict[str, Any]] = None,
    best_metric: Optional[float] = None,
    best_iteration: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a complete v2 Lagrange training checkpoint (backward-compatible with `lagrange eval/export/play`)."""
    alg_state = _extract_runner_alg_state(runner)
    payload: Dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "task": str(task_name),
        "seed": int(seed),
        "iteration": int(iteration),
        "iter": int(iteration),
        "num_envs": int(env.num_envs),
        "total_env_steps": int(total_env_steps),
        "elapsed_wall_s": float(elapsed_wall_s),
        "obs_dim": int(env.num_obs),
        "critic_obs_dim": int(getattr(env, "num_privileged_obs", env.num_obs)),
        "act_dim": int(env.num_actions),
        "rsl_cfg": rsl_cfg,
        "train_config": train_config,
        "bucket_budgets": extract_bucket_budgets(env),
        "env_normalizer_state": _extract_env_normalizer_state(env),
        "guard_state": guard.state_dict() if (guard is not None and hasattr(guard, "state_dict")) else None,
        "rng_state": capture_rng_state(),
        "best_metric": best_metric,
        "best_iteration": best_iteration,
        "provenance": provenance,
        "asset_manifest": asset_manifest,
    }
    # Merge full algorithm tensors (`actor_state_dict`, `critic_state_dict`, `optimizer_state_dict`, ...)
    payload.update(alg_state)
    if extra:
        payload["extra"] = extra

    _atomic_torch_save(payload, path)
    return path


def resolve_resume_checkpoint(path_or_dir: str | Path) -> Path:
    """Resolve either an explicit `.pt` checkpoint file or a run directory (`checkpoints/latest.pt`)."""
    p = Path(path_or_dir).expanduser()
    if p.is_file():
        return p
    if p.is_dir():
        for cand in (
            p / "checkpoints" / "latest.pt",
            p / "latest.pt",
            p / "actor_final.pt",
        ):
            if cand.exists():
                return cand
        pts = sorted((p / "checkpoints").glob("iter_*.pt")) if (p / "checkpoints").exists() else []
        if pts:
            return pts[-1]
    raise FileNotFoundError(f"Could not find a checkpoint to resume from: {path_or_dir}")


def load_training_checkpoint(
    ckpt_path: str | Path,
    *,
    runner: Any,
    env: Any,
    guard: Optional[Any] = None,
    device: str = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Restore full learner, optimizer, normalizer, bucket budgets, guard, and RNG state."""
    resolved = resolve_resume_checkpoint(ckpt_path)
    ckpt = torch.load(str(resolved), map_location="cpu", weights_only=False)

    # 1. Grow bucket contact budgets first (with VRAM preflight check) so GPU Data matches saved high-water marks
    apply_bucket_budgets(env, ckpt.get("bucket_budgets"), guard=guard)
    if guard is not None and isinstance(ckpt.get("guard_state"), dict) and hasattr(guard, "load_state_dict"):
        guard.load_state_dict(ckpt["guard_state"], apply_budgets=True)

    # 2. Restore per-bucket observation normalizers (when present)
    _restore_env_normalizer_state(env, ckpt.get("env_normalizer_state"))

    # 3. Restore full learner + optimizer weights
    _load_runner_alg_state(runner, ckpt, device=device)
    completed_iter = int(ckpt.get("iteration", ckpt.get("iter", 0)))
    if hasattr(runner, "current_learning_iteration"):
        runner.current_learning_iteration = completed_iter - 1 if completed_iter > 0 else None

    # 4. Restore RNG state
    if restore_rng:
        restore_rng_state(ckpt.get("rng_state"))

    return {
        "checkpoint_path": str(resolved),
        "start_iter": completed_iter,
        "total_env_steps": int(ckpt.get("total_env_steps", 0)),
        "elapsed_wall_s": float(ckpt.get("elapsed_wall_s", 0.0)),
        "best_metric": ckpt.get("best_metric"),
        "best_iteration": ckpt.get("best_iteration"),
        "raw": ckpt,
    }


def _prune_periodic_checkpoints(checkpoints_dir: Path, keep_last_k: int) -> None:
    if keep_last_k <= 0:
        return
    periodic = sorted(checkpoints_dir.glob("iter_*.pt"))
    if len(periodic) > keep_last_k:
        for old in periodic[: len(periodic) - keep_last_k]:
            try:
                old.unlink()
            except OSError:
                pass


def _extract_runner_mean_metrics(runner: Any) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    mean_rew: Optional[float] = None
    mean_len: Optional[float] = None
    lr: Optional[float] = None
    logger = getattr(runner, "logger", None)
    if logger is not None:
        rb = getattr(logger, "rewbuffer", None)
        if rb is not None and len(rb) > 0:
            mean_rew = float(np.mean(list(rb)))
        lb = getattr(logger, "lenbuffer", None)
        if lb is not None and len(lb) > 0:
            mean_len = float(np.mean(list(lb)))
    alg = getattr(runner, "alg", None)
    if alg is not None:
        if hasattr(alg, "learning_rate"):
            lr = float(alg.learning_rate)
        elif hasattr(alg, "optimizer") and alg.optimizer.param_groups:
            lr = float(alg.optimizer.param_groups[0]["lr"])
    return mean_rew, mean_len, lr


def _query_gpu_vram_mb(device: str) -> Tuple[float, float]:
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return 0.0, 0.0
    return (
        round(float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0), 2),
        round(float(torch.cuda.memory_reserved(device)) / (1024.0 * 1024.0), 2),
    )


# ---------------------------------------------------------------------------
# End-to-End Training Session Orchestrator (used by `lagrange train`)
# ---------------------------------------------------------------------------
def run_training_session(cfg: TrainConfig) -> Dict[str, Any]:
    """Run (or resume) a full Lagrange RL training session with complete lifecycle artifacts."""
    from humalab.contact.adaptive_budget import MonotonicHighWaterGuard
    from humalab.envs.rsl_rl_wrapper import HumaLabRslRlVecEnv
    from humalab.eval.metrics import collect_provenance
    from lagrange.eval_runner import evaluate_task_cpu
    from lagrange.tasks import get_task
    from rsl_rl.runners import OnPolicyRunner

    spec = get_task(cfg.task)
    num_envs = int(cfg.num_envs or spec.default_num_envs)
    target_iters = int(cfg.iters or spec.default_iters)
    seed = int(cfg.seed)

    # Determine run directory (reuse parent run dir when resuming from `<run_dir>/checkpoints/*.pt` if run_name unset)
    if cfg.run_name:
        run_root = Path(cfg.out_dir) / cfg.run_name
    elif cfg.resume:
        rp = resolve_resume_checkpoint(cfg.resume)
        run_root = rp.parent.parent if rp.parent.name == "checkpoints" else (Path(cfg.out_dir) / f"{spec.name}_s{seed}_resumed")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_root = Path(cfg.out_dir) / f"{stamp}_{spec.name}_s{seed}"

    run_dir = RunDirectory(run_root)
    run_dir.ensure_dirs()

    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    repo_root = Path(__file__).resolve().parents[2]
    asset_manifest = inspect_builtin_assets(include_sha256=True)
    prov = collect_provenance(
        repo_root=str(repo_root),
        config={
            "task": spec.name,
            "num_envs": num_envs,
            "iters": target_iters,
            "seed": seed,
            "fault_mode": cfg.fault_mode,
            "auto_calibrate": cfg.auto_calibrate,
            "resume": cfg.resume,
        },
        require_clean_git=bool(cfg.strict_git),
    )

    # Persist resolved config snapshot and provenance manifest immediately
    resolved_cfg_dict = cfg.to_dict()
    resolved_cfg_dict["num_envs"] = num_envs
    resolved_cfg_dict["iters"] = target_iters
    resolved_cfg_dict["run_name"] = run_root.name
    run_dir.config_path.write_text(dump_simple_yaml(resolved_cfg_dict), encoding="utf-8")
    manifest = {
        "run_dir": str(run_root.resolve()),
        "task": spec.name,
        "num_envs": num_envs,
        "target_iters": target_iters,
        "seed": seed,
        "provenance": prov,
        "assets": asset_manifest,
    }
    run_dir.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[Lagrange Train] task={spec.name} N={num_envs} iters={target_iters} seed={seed} "
        f"fault={cfg.fault_mode} run_dir={run_root} sha={prov.get('git_sha')} dirty={prov.get('git_dirty')}",
        flush=True,
    )

    env = spec.build_env_fn(
        num_envs=num_envs,
        device=cfg.device,
        seed=seed,
        auto_calibrate=bool(cfg.auto_calibrate),
    )

    guard: Optional[MonotonicHighWaterGuard] = None
    if cfg.guard.enabled and cfg.auto_calibrate:
        guard = MonotonicHighWaterGuard(
            env,
            fill_threshold=cfg.guard.fill_threshold,
            growth_factor=cfg.guard.growth_factor,
            max_nacon_per_world=cfg.guard.max_nacon_per_world,
            max_njmax=cfg.guard.max_njmax,
            max_resizes_per_bucket=cfg.guard.max_resizes_per_bucket,
            max_vram_mb=cfg.guard.max_vram_mb,
            vram_headroom_mb=cfg.guard.vram_headroom_mb,
        )

    if cfg.fault_mode == "validity_aware":
        raise ValueError(
            "fault_mode='validity_aware' is not supported by unmodified rsl-rl OnPolicyRunner "
            "(it ignores step_valid_mask, so faulted transitions would still enter the PPO loss). "
            "Use fault_mode='strict' or 'compat_timeout' with OnPolicyRunner, or use a validity-aware "
            "trainer such as humalab.train.hetero_ppo.PPOTrainer / GAEOverflowGuard."
        )

    vec = HumaLabRslRlVecEnv(
        env,
        num_steps_per_env=int(cfg.ppo.num_steps_per_env),
        fault_mode=cfg.fault_mode,  # type: ignore[arg-type]
        max_fault_rate=float(cfg.max_fault_rate),
        max_consecutive_fault_steps=int(cfg.max_consecutive_fault_steps),
    )
    train_cfg = build_rsl_rl_train_cfg(cfg, spec, resolved_iters=target_iters, run_name=run_root.name)
    runner = OnPolicyRunner(vec, train_cfg, log_dir=None, device=cfg.device)

    start_iter = 0
    prior_steps = 0
    prior_wall_s = 0.0
    best_metric: Optional[float] = None
    best_iteration: Optional[int] = None

    if cfg.resume:
        res_info = load_training_checkpoint(
            cfg.resume,
            runner=runner,
            env=env,
            guard=guard,
            device=cfg.device,
            restore_rng=True,
        )
        start_iter = int(res_info["start_iter"])
        prior_steps = int(res_info["total_env_steps"])
        prior_wall_s = float(res_info["elapsed_wall_s"])
        best_metric = res_info["best_metric"]
        best_iteration = res_info["best_iteration"]
        print(
            f"[Lagrange Resume] Restored {res_info['checkpoint_path']} at iter={start_iter} "
            f"(steps={prior_steps:,}, prior_wall_s={prior_wall_s:.1f}s)",
            flush=True,
        )

    logger = TrainingLogger(
        run_dir,
        enable_tensorboard=cfg.logging.tensorboard,
        enable_jsonl=cfg.logging.jsonl,
    )

    state = {
        "session_t0": time.perf_counter(),
        "last_iter_t": time.perf_counter(),
        "eval_overhead_s": 0.0,
        "best_metric": best_metric,
        "best_iteration": best_iteration,
        "completed_iter": start_iter,
        "total_env_steps": prior_steps,
    }
    steps_per_iter = int(num_envs) * int(cfg.ppo.num_steps_per_env)

    def _on_iteration(r: Any, it: int, loss_dict: Dict[str, Any], stats_dict: Dict[str, Any]) -> None:
        nonlocal state
        now = time.perf_counter()
        completed = int(it) + 1
        state["completed_iter"] = completed
        iter_wall_s = max(1e-6, now - state["last_iter_t"])
        train_wall_s = prior_wall_s + (now - state["session_t0"] - state["eval_overhead_s"])
        total_steps = prior_steps + (completed - start_iter) * steps_per_iter
        state["total_env_steps"] = total_steps

        # 1. Stage-2 MonotonicHighWaterGuard check at exact rollout boundary
        new_resizes = []
        if guard is not None:
            should_check = (
                completed <= cfg.guard.warmup_every_iter_until
                or (cfg.guard.check_interval > 0 and completed % cfg.guard.check_interval == 0)
                or completed >= target_iters
            )
            if should_check:
                new_resizes = guard.check_and_grow_at_rollout_boundary(iteration=completed)

        mean_rew, mean_len, lr = _extract_runner_mean_metrics(r)
        vram_alloc_mb, vram_res_mb = _query_gpu_vram_mb(cfg.device)
        drop_rate = float(env.drop_rate()) if hasattr(env, "drop_rate") else 0.0
        iter_fps = steps_per_iter / iter_wall_s
        e2e_fps = total_steps / max(1e-6, train_wall_s)

        losses_clean = {str(k): round(float(v), 6) for k, v in (loss_dict or {}).items() if isinstance(v, (int, float))}
        stats_clean = {str(k): round(float(v), 6) for k, v in (stats_dict or {}).items() if isinstance(v, (int, float))}

        record: Dict[str, Any] = {
            "event": "iter",
            "iteration": completed,
            "total_env_steps": total_steps,
            "train_wall_s": round(train_wall_s, 3),
            "iter_wall_s": round(iter_wall_s, 4),
            "iter_fps": round(iter_fps, 1),
            "e2e_fps": round(e2e_fps, 1),
            "mean_reward": round(mean_rew, 4) if mean_rew is not None else None,
            "mean_episode_length": round(mean_len, 2) if mean_len is not None else None,
            "learning_rate": lr,
            "drop_rate": round(drop_rate, 6),
            "vram_allocated_mb": vram_alloc_mb,
            "vram_reserved_mb": vram_res_mb,
            "guard_resizes_this_iter": len(new_resizes),
            "guard_total_resizes": len(guard.events) if guard is not None else 0,
            "guard_total_refused": len(guard.refused_events) if guard is not None else 0,
            "losses": losses_clean,
            "stats": stats_clean,
        }
        tb_scalars: Dict[str, float] = {
            "perf/iter_fps": iter_fps,
            "perf/e2e_fps": e2e_fps,
            "perf/train_wall_s": train_wall_s,
            "perf/vram_allocated_mb": vram_alloc_mb,
            "perf/vram_reserved_mb": vram_res_mb,
            "sim/drop_rate": drop_rate,
        }
        if mean_rew is not None:
            tb_scalars["train/mean_reward"] = mean_rew
        if mean_len is not None:
            tb_scalars["train/mean_episode_length"] = mean_len
        if lr is not None:
            tb_scalars["train/learning_rate"] = lr
        for lk, lv in losses_clean.items():
            tb_scalars[f"loss/{lk}"] = lv

        # 2. Periodic / final full checkpointing
        is_final = completed >= target_iters
        do_save = is_final or (cfg.logging.save_interval > 0 and completed % cfg.logging.save_interval == 0)
        do_eval = (cfg.logging.eval_interval > 0) and (
            is_final or (completed % cfg.logging.eval_interval == 0)
        )

        saved_ckpt: Optional[Path] = None
        new_best_from_train = False
        if do_save or do_eval:
            # Update best_metric BEFORE saving when periodic CPU eval is disabled so latest.pt & best.pt stay in sync
            if not do_eval and cfg.logging.eval_interval <= 0 and mean_rew is not None:
                if state["best_metric"] is None or mean_rew > float(state["best_metric"]):
                    state["best_metric"] = float(mean_rew)
                    state["best_iteration"] = completed
                    new_best_from_train = True

            saved_ckpt = save_training_checkpoint(
                run_dir.latest_ckpt_path,
                runner=r,
                env=env,
                task_name=spec.name,
                seed=seed,
                iteration=completed,
                total_env_steps=total_steps,
                elapsed_wall_s=train_wall_s,
                rsl_cfg=train_cfg,
                train_config=resolved_cfg_dict,
                guard=guard,
                provenance=prov,
                asset_manifest=asset_manifest,
                best_metric=state["best_metric"],
                best_iteration=state["best_iteration"],
            )
            if do_save:
                per_path = run_dir.periodic_ckpt_path(completed)
                shutil.copy2(str(saved_ckpt), str(per_path))
                _prune_periodic_checkpoints(run_dir.checkpoints_dir, cfg.logging.keep_last_k)

            if new_best_from_train:
                tmp_best = run_dir.best_ckpt_path.with_suffix(".pt.tmp")
                shutil.copy2(str(saved_ckpt), str(tmp_best))
                os.replace(str(tmp_best), str(run_dir.best_ckpt_path))

        # 3. Optional periodic CPU MuJoCo evaluation snapshot (wall-clock overhead tracked separately!)
        if do_eval and saved_ckpt is not None:
            t_ev0 = time.perf_counter()
            rng_before_eval = capture_rng_state()
            try:
                eval_rep = evaluate_task_cpu(
                    spec.name,
                    ckpt=str(saved_ckpt),
                    topologies=cfg.logging.eval_topologies,
                    steps=int(cfg.logging.eval_steps),
                    cmd_vx=float(cfg.logging.eval_cmd_vx),
                    seed=int(cfg.logging.eval_seed),
                )
            finally:
                restore_rng_state(rng_before_eval)
            eval_wall_s = time.perf_counter() - t_ev0
            state["eval_overhead_s"] += eval_wall_s

            topo_rets = [float(v["return"]) for v in eval_rep["topologies"].values()]
            mean_eval_ret = float(np.mean(topo_rets)) if topo_rets else 0.0
            eval_rep["iteration"] = completed
            eval_rep["total_env_steps"] = total_steps
            eval_rep["train_wall_s"] = round(train_wall_s, 3)
            eval_rep["eval_wall_s"] = round(eval_wall_s, 3)
            eval_rep["mean_return"] = round(mean_eval_ret, 4)
            run_dir.eval_snapshot_path(completed).write_text(json.dumps(eval_rep, indent=2), encoding="utf-8")

            record["eval"] = {
                "mean_return": round(mean_eval_ret, 4),
                "eval_wall_s": round(eval_wall_s, 3),
                "topologies": eval_rep["topologies"],
            }
            tb_scalars["eval/mean_return"] = mean_eval_ret
            for topo_k, topo_v in eval_rep["topologies"].items():
                tb_scalars[f"eval/{topo_k}/return"] = float(topo_v["return"])
                tb_scalars[f"eval/{topo_k}/alive_pct"] = float(topo_v["alive_pct"])
                if "cmd_achievement_ratio" in topo_v:
                    tb_scalars[f"eval/{topo_k}/cmd_ratio"] = float(topo_v["cmd_achievement_ratio"])

            if state["best_metric"] is None or mean_eval_ret > float(state["best_metric"]):
                state["best_metric"] = mean_eval_ret
                state["best_iteration"] = completed
                # Re-save latest.pt with updated best_metric/best_iteration so resume never regresses best.pt
                saved_ckpt = save_training_checkpoint(
                    run_dir.latest_ckpt_path,
                    runner=r,
                    env=env,
                    task_name=spec.name,
                    seed=seed,
                    iteration=completed,
                    total_env_steps=total_steps,
                    elapsed_wall_s=train_wall_s,
                    rsl_cfg=train_cfg,
                    train_config=resolved_cfg_dict,
                    guard=guard,
                    provenance=prov,
                    asset_manifest=asset_manifest,
                    best_metric=state["best_metric"],
                    best_iteration=state["best_iteration"],
                )
                tmp_best = run_dir.best_ckpt_path.with_suffix(".pt.tmp")
                shutil.copy2(str(saved_ckpt), str(tmp_best))
                os.replace(str(tmp_best), str(run_dir.best_ckpt_path))

        logger.log_record(record, step=completed, tb_scalars=tb_scalars)
        state["last_iter_t"] = time.perf_counter()

    if hasattr(runner, "iteration_callbacks"):
        runner.iteration_callbacks.append(_on_iteration)

    remaining = max(0, target_iters - start_iter)
    try:
        if remaining > 0:
            if hasattr(runner, "iteration_callbacks"):
                runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=(start_iter == 0))
            else:
                # Fallback for legacy rsl-rl versions without `iteration_callbacks`
                for step_i in range(start_iter, target_iters):
                    runner.learn(num_learning_iterations=1, init_at_random_ep_len=(step_i == 0))
                    _on_iteration(runner, step_i, {}, {})
    finally:
        logger.close()

    if str(cfg.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    final_train_wall_s = prior_wall_s + (time.perf_counter() - state["session_t0"] - state["eval_overhead_s"])
    total_steps = int(state["total_env_steps"]) or (target_iters * steps_per_iter)
    e2e_fps = total_steps / max(1e-6, final_train_wall_s)

    # Always ensure latest.pt and backward-compatible actor_final.pt exist at root
    if not run_dir.latest_ckpt_path.exists():
        save_training_checkpoint(
            run_dir.latest_ckpt_path,
            runner=runner,
            env=env,
            task_name=spec.name,
            seed=seed,
            iteration=state["completed_iter"],
            total_env_steps=total_steps,
            elapsed_wall_s=final_train_wall_s,
            rsl_cfg=train_cfg,
            train_config=resolved_cfg_dict,
            guard=guard,
            provenance=prov,
            asset_manifest=asset_manifest,
            best_metric=state["best_metric"],
            best_iteration=state["best_iteration"],
        )
    compat_final = run_dir.root / "actor_final.pt"
    shutil.copy2(str(run_dir.latest_ckpt_path), str(compat_final))

    summary: Dict[str, Any] = {
        "task": spec.name,
        "run_dir": str(run_dir.root),
        "num_envs": num_envs,
        "start_iter": start_iter,
        "completed_iters": int(state["completed_iter"]),
        "target_iters": target_iters,
        "total_env_steps": total_steps,
        "seed": seed,
        "fault_mode": cfg.fault_mode,
        "wall_s": round(final_train_wall_s, 2),
        "eval_overhead_s": round(state["eval_overhead_s"], 2),
        "e2e_fps": round(e2e_fps, 1),
        "drop_rate": round(float(env.drop_rate()), 6) if hasattr(env, "drop_rate") else 0.0,
        "tensorboard_active": logger.tensorboard_active,
        "best_metric": state["best_metric"],
        "best_iteration": state["best_iteration"],
        "latest_checkpoint": str(run_dir.latest_ckpt_path),
        "best_checkpoint": str(run_dir.best_ckpt_path) if run_dir.best_ckpt_path.exists() else None,
        "checkpoint": str(compat_final),
        "metrics_jsonl": str(run_dir.metrics_path),
        "bucket_budgets": extract_bucket_budgets(env),
        "guard_audit": guard.audit_summary() if guard is not None else None,
        "provenance": prov,
    }
    run_dir.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] {spec.name} | iters={state['completed_iter']}/{target_iters} | "
        f"{e2e_fps:,.0f} FPS ({final_train_wall_s:.1f}s) | drop={summary['drop_rate']} | "
        f"tb={'ON' if logger.tensorboard_active else 'OFF'} | latest={run_dir.latest_ckpt_path}",
        flush=True,
    )
    return summary
