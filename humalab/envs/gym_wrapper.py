"""Standard Gymnasium VectorEnv & Stable-Baselines3 VecEnv adapters for Lagrange Core v1.4.

v1.4 Fixes:
  - Unified action space bounds (default [-4.0, 4.0], configurable) across Gym, SB3, and core env.
  - SB3 ``terminal_observation`` uses TRUE pre-reset ``extras["final_obs"]`` for ALL ``dones[i]``
    (both terminated AND truncated), and ``TimeLimit.truncated`` is set strictly for pure valid
    timeouts ``trunc & ~term & valid`` (P0-14).
  - Properly honors ``indices`` in ``get_attr``, ``set_attr``, ``env_method``, ``env_is_wrapped``.
  - Forwards ``seed`` to ``env.reset(seed=seed)``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import torch


class HumaLabGymVecEnv:
    """Gymnasium-API vectorized wrapper returning NumPy arrays (drop-in for CleanRL / Gym loops)."""

    def __init__(self, env: Any, action_bound: float = 4.0) -> None:
        import gymnasium as gym

        self.env = env
        self.num_envs = int(env.num_envs)
        self.obs_dim = int(env.obs_dim if hasattr(env, "obs_dim") else env.num_obs)
        self.act_dim = int(env.action_dim if hasattr(env, "action_dim") else env.num_actions)
        b = float(action_bound)
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            low=-b, high=b, shape=(self.act_dim,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.num_envs, self.obs_dim), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-b, high=b, shape=(self.num_envs, self.act_dim), dtype=np.float32
        )

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        try:
            obs, extras = self.env.reset(seed=seed)
        except TypeError:
            obs, extras = self.env.reset()
        return obs.detach().cpu().numpy().astype(np.float32), {"raw_extras": extras}

    def step(
        self, actions: np.ndarray | torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        if not isinstance(actions, torch.Tensor):
            act_t = torch.as_tensor(actions, dtype=torch.float32, device=self.env.device)
        else:
            act_t = actions.to(device=self.env.device, dtype=torch.float32)
        obs, rew, term, trunc, extras = self.env.step(act_t)
        info: Dict[str, Any] = {"raw_extras": extras}
        if "final_obs" in extras:
            info["final_observation"] = extras["final_obs"].detach().cpu().numpy().astype(np.float32)
            info["_final_observation"] = extras.get("final_obs_mask", term | trunc).detach().cpu().numpy().astype(bool)
        if "step_valid_mask" in extras:
            info["step_valid_mask"] = extras["step_valid_mask"].detach().cpu().numpy().astype(bool)
        return (
            obs.detach().cpu().numpy().astype(np.float32),
            rew.detach().cpu().numpy().astype(np.float32),
            term.detach().cpu().numpy().astype(bool),
            trunc.detach().cpu().numpy().astype(bool),
            info,
        )

    def close(self) -> None:
        return None


def make_sb3_vec_env(env: Any, action_bound: float = 4.0) -> Any:
    """Create a Stable-Baselines3 ``VecEnv`` wrapping any Lagrange GPU environment."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    class _HumaLabSB3VecEnv(VecEnv):
        def __init__(self, inner_env: Any, act_b: float) -> None:
            self.inner = inner_env
            obs_dim = int(inner_env.obs_dim if hasattr(inner_env, "obs_dim") else inner_env.num_obs)
            act_dim = int(inner_env.action_dim if hasattr(inner_env, "action_dim") else inner_env.num_actions)
            obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            act_space = gym.spaces.Box(low=-act_b, high=act_b, shape=(act_dim,), dtype=np.float32)
            super().__init__(int(inner_env.num_envs), obs_space, act_space)
            self._pending_actions: Optional[np.ndarray] = None
            self._ep_returns = np.zeros(self.num_envs, dtype=np.float32)
            self._ep_lengths = np.zeros(self.num_envs, dtype=np.int32)

        def reset(self) -> np.ndarray:
            obs, _ = self.inner.reset()
            self._ep_returns.fill(0.0)
            self._ep_lengths.fill(0)
            return obs.detach().cpu().numpy().astype(np.float32)

        def step_async(self, actions: np.ndarray) -> None:
            self._pending_actions = actions

        def step_wait(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
            assert self._pending_actions is not None
            act_t = torch.as_tensor(self._pending_actions, dtype=torch.float32, device=self.inner.device)
            obs, rew, term, trunc, extras = self.inner.step(act_t)
            obs_np = obs.detach().cpu().numpy().astype(np.float32)
            rew_np = rew.detach().cpu().numpy().astype(np.float32)
            term_np = term.detach().cpu().numpy().astype(bool)
            trunc_np = trunc.detach().cpu().numpy().astype(bool)
            valid_t = extras.get("step_valid_mask")
            valid_np = (
                valid_t.detach().cpu().numpy().astype(bool)
                if valid_t is not None
                else np.ones(self.num_envs, dtype=bool)
            )
            final_obs_t = extras.get("final_obs")
            final_obs_np = (
                final_obs_t.detach().cpu().numpy().astype(np.float32)
                if final_obs_t is not None
                else None
            )
            dones = term_np | trunc_np

            self._ep_returns += rew_np
            self._ep_lengths += 1
            infos: List[Dict[str, Any]] = []
            for i in range(self.num_envs):
                info: Dict[str, Any] = {}
                if dones[i]:
                    # SB3 VecEnv contract: supply TRUE pre-reset terminal_observation on ALL dones (P0-14)
                    if final_obs_np is not None:
                        info["terminal_observation"] = final_obs_np[i]
                    if trunc_np[i] and (not term_np[i]) and valid_np[i]:
                        info["TimeLimit.truncated"] = True
                    info["episode"] = {"r": float(self._ep_returns[i]), "l": int(self._ep_lengths[i])}
                    self._ep_returns[i] = 0.0
                    self._ep_lengths[i] = 0
                if not valid_np[i]:
                    info["step_valid"] = False
                infos.append(info)
            return obs_np, rew_np, dones, infos

        def close(self) -> None:
            return None

        def get_attr(self, attr_name: str, indices: Any = None) -> List[Any]:
            target_indices = self._get_indices(indices)
            val = getattr(self.inner, attr_name, None)
            return [val for _ in target_indices]

        def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
            target_indices = self._get_indices(indices)
            if len(target_indices) != self.num_envs:
                raise NotImplementedError(
                    f"Per-world set_attr('{attr_name}', indices={indices}) is not supported on vectorized GPU env."
                )
            setattr(self.inner, attr_name, value)

        def env_method(self, method_name: str, *method_args: Any, indices: Any = None, **method_kwargs: Any) -> List[Any]:
            target_indices = self._get_indices(indices)
            fn = getattr(self.inner, method_name)
            res = fn(*method_args, **method_kwargs)
            return [res for _ in target_indices]

        def env_is_wrapped(self, wrapper_class: Type[Any], indices: Any = None) -> List[bool]:
            target_indices = self._get_indices(indices)
            return [False for _ in target_indices]

    return _HumaLabSB3VecEnv(env, float(action_bound))
