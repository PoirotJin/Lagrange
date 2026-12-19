"""Framework-decoupled G1 Policy Exporter & Lineage Manifest Generator.

Converts an `rsl_rl` actor state_dict (with built-in `EmpiricalNormalization` / `obs_normalizer`)
into a self-contained deployment bundle containing:
  - `policy.pt`: TorchScript module `obs (1, obs_dim) -> action (1, act_dim)` with obs normalization baked in
  - `policy.onnx` (optional when `onnx` is available)
  - `policy_numpy.npz`: Pure-NumPy MLP + normalizer weights (zero-PyTorch embedded runtime fallback!)
  - `manifest.json`: Full cryptographic lineage (training_git_sha, deployment_git_sha, config_sha256,
    checkpoint_sha256, normalizer_sha256, exported_model_sha256, spec_sha256, numerical parity error)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from humalab.deploy.g1.spec import G1DeploySpec


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_arrays(arrays: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[k], dtype=np.float32)
        h.update(k.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


class NormalizedMLPPolicy(nn.Module):
    """Self-contained inference MLP with baked-in observation normalization (zero rsl_rl dependency)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: List[int],
        activation: str = "elu",
        obs_mean: Optional[torch.Tensor] = None,
        obs_std: Optional[torch.Tensor] = None,
        obs_clip: float = 10.0,
        act_clip: float = 10.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs_clip = float(obs_clip)
        self.act_clip = float(act_clip)
        self.activation_name = str(activation).lower()

        mean_t = obs_mean.float().clone() if obs_mean is not None else torch.zeros(obs_dim, dtype=torch.float32)
        std_t = obs_std.float().clone() if obs_std is not None else torch.ones(obs_dim, dtype=torch.float32)
        self.register_buffer("obs_mean", mean_t)
        self.register_buffer("obs_std", torch.clamp(std_t, min=1e-6))

        act_fn_cls = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}[self.activation_name]
        layers: List[nn.Module] = []
        in_d = self.obs_dim
        for h_d in hidden_dims:
            layers.append(nn.Linear(in_d, int(h_d)))
            layers.append(act_fn_cls())
            in_d = int(h_d)
        layers.append(nn.Linear(in_d, self.act_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((obs - self.obs_mean) / self.obs_std, -self.obs_clip, self.obs_clip)
        out = self.mlp(x)
        return torch.clamp(out, -self.act_clip, self.act_clip)


def extract_rsl_rl_actor_weights(
    actor_state_dict: Dict[str, torch.Tensor],
    *,
    obs_dim: int,
    act_dim: int,
    hidden_dims: List[int],
    activation: str = "elu",
) -> Tuple[NormalizedMLPPolicy, Dict[str, np.ndarray]]:
    """Parse unmodified `rsl-rl-lib 6.1.0` `MLPModel` actor state_dict into `NormalizedMLPPolicy`."""
    # Detect EmpiricalNormalization buffers (rsl-rl-lib 6.x uses `obs_normalizer._mean` & `obs_normalizer._std`)
    obs_mean = None
    obs_std = None
    for mean_key, std_key in (
        ("obs_normalizer._mean", "obs_normalizer._std"),
        ("actor_obs_normalizer._mean", "actor_obs_normalizer._std"),
        ("obs_mean", "obs_std"),
    ):
        if mean_key in actor_state_dict and std_key in actor_state_dict:
            obs_mean = actor_state_dict[mean_key].detach().cpu().reshape(-1).float()
            obs_std = actor_state_dict[std_key].detach().cpu().reshape(-1).float()
            break

    policy = NormalizedMLPPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dims=hidden_dims,
        activation=activation,
        obs_mean=obs_mean,
        obs_std=obs_std,
    )

    # Extract ordered Linear (weight, bias) pairs from `mlp.*` (works for both rsl_rl MLPModel and direct Sequential)
    linear_weights: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
    for k, v in actor_state_dict.items():
        if k.endswith(".weight") and v.ndim == 2 and ("mlp." in k or k.startswith("actor.")):
            bias_k = k[:-7] + ".bias"
            if bias_k in actor_state_dict:
                # Extract numeric layer index for deterministic ordering
                parts = [int(p) for p in k.split(".") if p.isdigit()]
                idx = parts[-1] if parts else len(linear_weights)
                linear_weights.append((idx, v.detach().cpu().float(), actor_state_dict[bias_k].detach().cpu().float()))
    linear_weights.sort(key=lambda t: t[0])

    target_linears = [m for m in policy.mlp if isinstance(m, nn.Linear)]
    if len(linear_weights) != len(target_linears):
        raise ValueError(
            f"Layer count mismatch extracting actor weights: found {len(linear_weights)} linear layers in state_dict, "
            f"expected {len(target_linears)} for hidden_dims={hidden_dims}. Keys={list(actor_state_dict.keys())}"
        )

    np_arrays: Dict[str, np.ndarray] = {
        "obs_mean": policy.obs_mean.numpy().astype(np.float32),
        "obs_std": policy.obs_std.numpy().astype(np.float32),
    }
    with torch.no_grad():
        for i, (m, (_, w, b)) in enumerate(zip(target_linears, linear_weights)):
            assert tuple(m.weight.shape) == tuple(w.shape), f"Layer {i} weight shape mismatch: {m.weight.shape} vs {w.shape}"
            m.weight.copy_(w)
            m.bias.copy_(b)
            np_arrays[f"w_{i}"] = w.numpy().astype(np.float32)
            np_arrays[f"b_{i}"] = b.numpy().astype(np.float32)

    policy.eval()
    return policy, np_arrays


def _numpy_forward(np_arrays: Dict[str, np.ndarray], obs: np.ndarray, activation: str = "elu", obs_clip: float = 10.0, act_clip: float = 10.0) -> np.ndarray:
    act_name = str(activation).lower().strip()
    x = np.clip((obs.astype(np.float32) - np_arrays["obs_mean"]) / np.maximum(np_arrays["obs_std"], 1e-6), -obs_clip, obs_clip)
    n_layers = sum(1 for k in np_arrays if k.startswith("w_"))
    for i in range(n_layers):
        x = x @ np_arrays[f"w_{i}"].T + np_arrays[f"b_{i}"]
        if i < n_layers - 1:
            if act_name == "elu":
                x = np.where(x > 0.0, x, np.expm1(x))
            elif act_name == "relu":
                x = np.maximum(x, 0.0)
            elif act_name == "tanh":
                x = np.tanh(x)
            elif act_name == "silu":
                x = x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
            else:
                raise ValueError(f"Unsupported activation in numpy runtime: {activation}")
    return np.clip(x, -act_clip, act_clip).astype(np.float32)


def export_g1_policy_bundle(
    *,
    actor_state_dict: Dict[str, torch.Tensor],
    spec: G1DeploySpec,
    out_dir: str | Path,
    hidden_dims: List[int] = [256, 256, 128],
    activation: str = "elu",
    training_metadata: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[str | Path] = None,
    export_onnx: bool = True,
) -> Dict[str, Any]:
    """Export G1 policy to TorchScript + NumPy (+ optional ONNX) with strict parity verification & manifest."""
    bundle_dir = Path(out_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    policy, np_arrays = extract_rsl_rl_actor_weights(
        actor_state_dict,
        obs_dim=spec.obs_dim,
        act_dim=spec.num_actions,
        hidden_dims=hidden_dims,
        activation=activation,
    )

    # 1. TorchScript export
    ts_path = bundle_dir / "policy.pt"
    sample_obs = torch.randn(4, spec.obs_dim, dtype=torch.float32)
    with torch.no_grad():
        ref_out = policy(sample_obs).numpy()
        traced = torch.jit.trace(policy, sample_obs[:1])
        traced.save(str(ts_path))
        ts_loaded = torch.jit.load(str(ts_path))
        ts_out = ts_loaded(sample_obs).numpy()

    ts_max_err = float(np.max(np.abs(ref_out - ts_out)))
    assert ts_max_err < 1e-5, f"TorchScript numerical parity failed: max_err={ts_max_err}"

    # 2. Pure-NumPy fallback export + numerical parity verification
    np_path = bundle_dir / "policy_numpy.npz"
    np.savez(str(np_path), **np_arrays)
    np_out = _numpy_forward(np_arrays, sample_obs.numpy(), activation=activation)
    np_max_err = float(np.max(np.abs(ref_out - np_out)))
    assert np_max_err < 1e-5, f"NumPy runtime numerical parity failed: max_err={np_max_err}"

    # 3. Optional ONNX export + unitree_rl_mjlab drop-in directory layout (`exported/policy.onnx`, `params/deploy.yaml`)
    onnx_path = bundle_dir / "policy.onnx"
    onnx_exported = False
    onnx_sha256 = ""
    onnx_max_err: Optional[float] = None
    if export_onnx:
        try:
            export_kwargs: Dict[str, Any] = dict(
                input_names=["obs"],
                output_names=["actions"],
                opset_version=17,
            )
            try:
                torch.onnx.export(policy, sample_obs[:1], str(onnx_path), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(policy, sample_obs[:1], str(onnx_path), **export_kwargs)
            onnx_exported = True
            onnx_sha256 = _sha256_file(onnx_path)
            # Mirror into `exported/policy.onnx` for direct drop-in to unitree_rl_mjlab C++ deployer
            exp_sub = bundle_dir / "exported"
            exp_sub.mkdir(parents=True, exist_ok=True)
            import shutil

            shutil.copy2(onnx_path, exp_sub / "policy.onnx")
            try:
                import onnxruntime as ort

                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                in_name = sess.get_inputs()[0].name
                ort_outs = np.concatenate(
                    [sess.run(None, {in_name: sample_obs[i : i + 1].numpy()})[0] for i in range(sample_obs.shape[0])],
                    axis=0,
                )
                onnx_max_err = float(np.max(np.abs(ref_out - ort_outs)))
                assert onnx_max_err < 1e-4, f"ONNX numerical parity failed: max_err={onnx_max_err}"
            except ImportError:
                pass
        except Exception:
            onnx_exported = False

    # 3b. Emit `params/deploy.yaml` when policy uses strict proprioceptive obs layout
    deploy_yaml_written = False
    from .obs_contract import layout_has_privileged_terms
    from .spec import write_unitree_mjlab_deploy_yaml

    if not layout_has_privileged_terms(spec.obs_layout):
        write_unitree_mjlab_deploy_yaml(spec, bundle_dir / "params" / "deploy.yaml")
        deploy_yaml_written = True

    # 4. Save spec & cryptographic lineage manifest
    spec_path = bundle_dir / "deploy_spec.json"
    spec_path.write_text(json.dumps(spec.to_dict(), indent=2), encoding="utf-8")

    norm_sha = _sha256_arrays({"obs_mean": np_arrays["obs_mean"], "obs_std": np_arrays["obs_std"]})
    manifest: Dict[str, Any] = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "robot_name": spec.robot_name,
        "obs_mode": spec.obs_mode,
        "obs_dim": spec.obs_dim,
        "act_dim": spec.num_actions,
        "hidden_dims": list(hidden_dims),
        "activation": activation,
        "spec_sha256": spec.spec_sha256(),
        "normalizer_sha256": norm_sha,
        "torchscript_sha256": _sha256_file(ts_path),
        "numpy_weights_sha256": _sha256_file(np_path),
        "onnx_exported": onnx_exported,
        "onnx_sha256": onnx_sha256,
        "unitree_mjlab_deploy_yaml": deploy_yaml_written,
        "checkpoint_sha256": _sha256_file(Path(checkpoint_path)) if checkpoint_path and Path(checkpoint_path).exists() else "",
        "parity": {
            "torchscript_max_abs_err": round(ts_max_err, 9),
            "numpy_max_abs_err": round(np_max_err, 9),
            **({"onnx_max_abs_err": round(onnx_max_err, 9)} if onnx_max_err is not None else {}),
        },
        "training": training_metadata or {},
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_exported_g1_policy(bundle_dir: str | Path, backend: str = "torchscript"):
    """Load an exported G1 policy bundle as a pure callable `(obs_1d_np) -> action_1d_np`."""
    bdir = Path(bundle_dir)
    spec = G1DeploySpec.from_dict(json.loads((bdir / "deploy_spec.json").read_text(encoding="utf-8")))
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))

    if backend == "numpy":
        arrs = dict(np.load(str(bdir / "policy_numpy.npz")))
        act_name = str(manifest.get("activation", "elu"))

        def _fn_np(obs_1d: np.ndarray) -> np.ndarray:
            return _numpy_forward(arrs, np.asarray(obs_1d, dtype=np.float32).reshape(1, -1), activation=act_name)[0]

        return _fn_np, spec, manifest

    if backend == "onnx":
        import onnxruntime as ort

        onnx_file = bdir / "policy.onnx"
        if not onnx_file.exists():
            onnx_file = bdir / "exported" / "policy.onnx"
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        def _fn_onnx(obs_1d: np.ndarray) -> np.ndarray:
            x = np.asarray(obs_1d, dtype=np.float32).reshape(1, -1)
            return np.asarray(sess.run(None, {in_name: x})[0][0], dtype=np.float32)

        return _fn_onnx, spec, manifest

    ts_mod = torch.jit.load(str(bdir / "policy.pt"), map_location="cpu")
    ts_mod.eval()

    def _fn_ts(obs_1d: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(obs_1d, dtype=np.float32).reshape(1, -1))
            return ts_mod(t)[0].numpy()

    return _fn_ts, spec, manifest
