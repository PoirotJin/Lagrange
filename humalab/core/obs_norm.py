"""Framework-decoupled Per-Bucket Running Observation Normalizer for Heterogeneous / Multi-Embodiment RL.

Prevents padded zero channels and heterogeneous joint scales across distinct morphologies
(e.g., Go1 12-DoF + G1 21-DoF + G1 29-DoF) from corrupting a single shared running normalizer,
while leaving unmodified third-party RL libraries (`rsl_rl`, `skrl`, `gymnasium`) untouched.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


class PerBucketRunningObsNormalizer:
    """Maintains independent running mean/var per bucket over active observation dimensions."""

    def __init__(
        self,
        num_buckets: int,
        obs_dim: int,
        active_dims: Optional[Sequence[int]] = None,
        *,
        device: torch.device | str = "cuda:0",
        clip: float = 10.0,
        eps: float = 1e-4,
    ) -> None:
        self.num_buckets = int(num_buckets)
        self.obs_dim = int(obs_dim)
        self.active_dims: List[int] = (
            [int(d) for d in active_dims] if active_dims is not None else [self.obs_dim] * self.num_buckets
        )
        assert len(self.active_dims) == self.num_buckets
        self.device = torch.device(device)
        self.clip = float(clip)
        self.eps = float(eps)

        self.mean = torch.zeros((self.num_buckets, self.obs_dim), dtype=torch.float32, device=self.device)
        self.var = torch.ones((self.num_buckets, self.obs_dim), dtype=torch.float32, device=self.device)
        self.count = torch.full((self.num_buckets,), 1e-4, dtype=torch.float64, device=self.device)

        # Precompute binary mask of dimensions normalized per bucket (leaves one-hot & padding untouched)
        mask = torch.zeros((self.num_buckets, self.obs_dim), dtype=torch.bool, device=self.device)
        for b, d in enumerate(self.active_dims):
            mask[b, : min(d, self.obs_dim)] = True
        self._norm_mask = mask

    @torch.no_grad()
    def update_and_normalize(
        self,
        obs: torch.Tensor,
        bucket_gids: Sequence[torch.Tensor],
        *,
        update: bool = True,
    ) -> torch.Tensor:
        """Update per-bucket running stats and return normalized observation tensor."""
        out = obs.clone()
        for b, gids in enumerate(bucket_gids):
            if gids.numel() == 0:
                continue
            d = self.active_dims[b]
            x = obs[gids, :d]
            if update:
                # Branchless finite-row Welford update on device (zero CUDA sync, NaN/Inf isolated per row)
                finite_mask = torch.isfinite(x).all(dim=1)
                batch_count = finite_mask.to(dtype=torch.float64).sum()
                safe_bc = torch.clamp(batch_count, min=1.0)
                x_safe = torch.where(finite_mask.unsqueeze(-1), x, torch.zeros_like(x))
                batch_mean = (x_safe.to(torch.float64).sum(dim=0) / safe_bc).to(x.dtype)
                diff_b = torch.where(finite_mask.unsqueeze(-1), x - batch_mean, torch.zeros_like(x))
                batch_var = (diff_b.to(torch.float64).square().sum(dim=0) / safe_bc).to(x.dtype)

                old_count = self.count[b]
                tot_count = old_count + batch_count
                safe_tot = torch.clamp(tot_count, min=1.0)
                delta = batch_mean - self.mean[b, :d]
                new_mean = self.mean[b, :d] + delta * (batch_count / safe_tot).to(x.dtype)
                m_a = self.var[b, :d].to(torch.float64) * old_count
                m_b = batch_var.to(torch.float64) * batch_count
                m2 = m_a + m_b + delta.to(torch.float64).square() * (old_count * batch_count / safe_tot)
                new_var = torch.clamp((m2 / safe_tot).to(x.dtype), min=1e-6)

                has_valid = batch_count > 0.0
                self.mean[b, :d] = torch.where(has_valid, new_mean, self.mean[b, :d])
                self.var[b, :d] = torch.where(has_valid, new_var, self.var[b, :d])
                self.count[b] = torch.where(has_valid, tot_count, old_count)
            std = torch.sqrt(self.var[b, :d] + self.eps)
            normed = torch.clamp((x - self.mean[b, :d]) / std, -self.clip, self.clip)
            normed = torch.where(torch.isfinite(normed), normed, torch.zeros_like(normed))
            out[gids, :d] = normed
        return out

    def normalize_numpy(self, bucket_idx: int, obs_np: np.ndarray) -> np.ndarray:
        """Exact CPU/export-safe normalization for a single bucket's observation vector."""
        out = np.asarray(obs_np, dtype=np.float32).copy()
        d = self.active_dims[int(bucket_idx)]
        mean_np = self.mean[int(bucket_idx), :d].detach().cpu().numpy()
        std_np = np.sqrt(self.var[int(bucket_idx), :d].detach().cpu().numpy() + self.eps)
        out[..., :d] = np.clip((out[..., :d] - mean_np) / std_np, -self.clip, self.clip)
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_buckets": self.num_buckets,
            "obs_dim": self.obs_dim,
            "active_dims": list(self.active_dims),
            "clip": self.clip,
            "eps": self.eps,
            "mean": self.mean.detach().cpu(),
            "var": self.var.detach().cpu(),
            "count": self.count.detach().cpu(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if "mean" in state:
            self.mean.copy_(torch.as_tensor(state["mean"], dtype=torch.float32, device=self.device))
        if "var" in state:
            self.var.copy_(torch.as_tensor(state["var"], dtype=torch.float32, device=self.device))
        if "count" in state:
            self.count.copy_(torch.as_tensor(state["count"], dtype=torch.float64, device=self.device))
        if "clip" in state:
            self.clip = float(state["clip"])
        if "eps" in state:
            self.eps = float(state["eps"])


class PerBucketNormalizedEnv:
    """Thin transparent wrapper around `MultiEmbodimentBucketedEnv` applying per-bucket running obs norm.

    Exposes the exact same attribute & step/reset contract expected by `HumaLabRslRlVecEnv`,
    so third-party trainers (`rsl-rl-lib`, `skrl`) need zero forks and simply set `obs_normalization=False`.
    """

    def __init__(self, base_env: Any, *, clip: float = 10.0) -> None:
        self._env = base_env
        self.training_norm: bool = True
        policy_active = [int(e.num_obs) for e in base_env.envs]
        critic_active = [int(e.num_privileged_obs) for e in base_env.envs]
        self.policy_norm = PerBucketRunningObsNormalizer(
            num_buckets=base_env.num_buckets,
            obs_dim=base_env.num_obs,
            active_dims=policy_active,
            device=base_env.device,
            clip=clip,
        )
        self.critic_norm = PerBucketRunningObsNormalizer(
            num_buckets=base_env.num_buckets,
            obs_dim=base_env.num_privileged_obs,
            active_dims=critic_active,
            device=base_env.device,
            clip=clip,
        )
        self._last_obs: Optional[torch.Tensor] = None
        self._last_priv_obs: Optional[torch.Tensor] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def _apply(self, obs: torch.Tensor, priv: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        gids = self._env._bucket_gids_t
        n_obs = self.policy_norm.update_and_normalize(obs, gids, update=self.training_norm)
        n_priv = (
            self.critic_norm.update_and_normalize(priv, gids, update=self.training_norm)
            if priv is not None
            else None
        )
        self._last_obs = n_obs
        self._last_priv_obs = n_priv
        return n_obs, n_priv

    def _extract_priv(self, extras: Dict[str, Any]) -> Optional[torch.Tensor]:
        priv = extras.get("critic_obs")
        if priv is None and isinstance(extras.get("observations"), dict):
            priv = extras["observations"].get("critic")
        if priv is None and hasattr(self._env, "get_privileged_observations"):
            priv = self._env.get_privileged_observations()
        return priv

    def reset(self, seed: Optional[int] = None):
        obs, extras = self._env.reset(seed=seed)
        priv = self._extract_priv(extras)
        n_obs, n_priv = self._apply(obs, priv)
        extras = dict(extras)
        if n_priv is not None:
            extras["critic_obs"] = n_priv
        if "observations" in extras and isinstance(extras["observations"], dict):
            obs_d = dict(extras["observations"])
            obs_d["policy"] = n_obs
            if n_priv is not None:
                obs_d["critic"] = n_priv
            extras["observations"] = obs_d
        return n_obs, extras

    def step(self, actions: torch.Tensor):
        obs, rew, term, trunc, extras = self._env.step(actions)
        priv = self._extract_priv(extras)
        n_obs, n_priv = self._apply(obs, priv)
        extras = dict(extras)
        gids = self._env._bucket_gids_t
        if isinstance(extras.get("final_obs"), torch.Tensor):
            fin_o = extras["final_obs"]
            extras["final_obs"] = (
                n_obs if fin_o is obs else self.policy_norm.update_and_normalize(fin_o, gids, update=False)
            )
        if isinstance(extras.get("final_critic_obs"), torch.Tensor):
            fin_c = extras["final_critic_obs"]
            extras["final_critic_obs"] = (
                n_priv
                if (fin_c is priv and n_priv is not None)
                else self.critic_norm.update_and_normalize(fin_c, gids, update=False)
            )
        if n_priv is not None:
            extras["critic_obs"] = n_priv
        if "observations" in extras and isinstance(extras["observations"], dict):
            obs_d = dict(extras["observations"])
            obs_d["policy"] = n_obs
            if n_priv is not None:
                obs_d["critic"] = n_priv
            extras["observations"] = obs_d
        return n_obs, rew, term, trunc, extras

    def get_observations(self) -> torch.Tensor:
        if self._last_obs is None:
            self.reset()
        return self._last_obs

    def get_privileged_observations(self) -> Optional[torch.Tensor]:
        if self._last_priv_obs is None:
            self.reset()
        return self._last_priv_obs

    def state_dict(self) -> Dict[str, Any]:
        return {
            "policy_norm": self.policy_norm.state_dict(),
            "critic_norm": self.critic_norm.state_dict(),
            "training_norm": self.training_norm,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if "policy_norm" in state:
            self.policy_norm.load_state_dict(state["policy_norm"])
        if "critic_norm" in state:
            self.critic_norm.load_state_dict(state["critic_norm"])
        if "training_norm" in state:
            self.training_norm = bool(state["training_norm"])
