"""Drop-in skrl VecEnv wrapper for zero-invasive HumaLabMetaEnv integration.

Allows ANY unmodified skrl PPO / SAC / TD3 agent & SequentialTrainer (one of IsaacLab's
official first-class RL libraries) to train directly on HumaLabMetaEnv with automatic
Batched-M Frontier State-Reset Seeding and zero CUDA Graph recaptures.

Usage with official skrl:
    env = HumaLabMetaEnv(num_envs=512, mode="frontier_seed")
    skrl_env = HumaLabSkrlVecEnv(env, rollouts=24)
    agent = PPO(models=..., memory=..., observation_space=skrl_env.observation_space,
                action_space=skrl_env.action_space, device=skrl_env.device, cfg=cfg)
    skrl_env.attach_skrl_agent(agent)
    trainer = SequentialTrainer(cfg=..., env=skrl_env, agents=agent)
    trainer.train()
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch


def _extract_critic(obs: torch.Tensor, extras: Dict[str, Any]) -> torch.Tensor:
    if "critic_obs" in extras:
        return extras["critic_obs"]
    od = extras.get("observations")
    if isinstance(od, dict) and "critic" in od:
        return od["critic"]
    return obs


class HumaLabSkrlVecEnv:
    """Gymnasium / skrl-compatible vectorized wrapper around ANY HumaLab env.

    Supports Lagrange's 3-mode decoupled fault contract (zero host sync on hot path):
      - ``compat_timeout`` (default): maps invalid steps to ``rew=0, term=False, trunc=True``
        so unmodified skrl PPO (with ``time_limit_bootstrap=True``) bootstraps instead of
        injecting fake terminal death.
      - ``validity_aware``: exposes ``step_valid_mask`` untouched in ``info``.
      - ``strict``: raises ``RuntimeError`` on any invalid step (for debugging / verification).
    """

    def __init__(
        self,
        env: Any,
        rollouts: int = 24,
        fault_mode: str = "compat_timeout",
        profile_adapter: bool = False,
    ) -> None:
        import gymnasium as gym

        if fault_mode not in ("compat_timeout", "validity_aware", "strict"):
            raise ValueError(f"Unsupported fault_mode={fault_mode!r}")

        self.env = env
        self.num_envs: int = int(env.num_envs)
        self.num_agents: int = 1
        self.device = env.device
        self.rollouts: int = int(rollouts)
        self.fault_mode: str = str(fault_mode)
        self.profile_adapter: bool = bool(profile_adapter)

        obs_dim = int(env.obs_dim if hasattr(env, "obs_dim") else env.num_obs)
        critic_dim = int(
            env.critic_obs_dim if hasattr(env, "critic_obs_dim") else getattr(env, "num_privileged_obs", obs_dim)
        )
        act_dim = int(env.action_dim if hasattr(env, "action_dim") else env.num_actions)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.state_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(critic_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-4.0, high=4.0, shape=(act_dim,), dtype=np.float32
        )

        self._obs: Optional[torch.Tensor] = None
        self._critic_obs: Optional[torch.Tensor] = None
        self._step_counter = 0
        self._policy_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None
        self.last_meta_info: Dict[str, Any] = {}
        self._adapter_time_s: float = 0.0
        self._env_time_s: float = 0.0
        self._profiled_steps: int = 0
        self._total_invalid_gpu = torch.zeros((), dtype=torch.int64, device=self.device)

    def attach_policy_fn(self, policy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        self._policy_fn = policy_fn

    def attach_skrl_agent(self, agent: Any) -> None:
        """Auto-bind an official skrl 1.x or 2.x PPO agent (handles running observation preprocessor transparently)."""

        @torch.no_grad()
        def _det_policy(obs: torch.Tensor, cobs: torch.Tensor) -> torch.Tensor:
            obs_prep = getattr(agent, "_observation_preprocessor", None) or getattr(agent, "_state_preprocessor", None)
            state_prep = getattr(agent, "_state_preprocessor", None)
            o_in = obs_prep(obs, train=False) if obs_prep is not None else obs
            s_in = state_prep(cobs, train=False) if (state_prep is not None and state_prep is not obs_prep) else cobs
            out = agent.policy.compute({"observations": o_in, "states": s_in}, role="policy")
            return out[0] if isinstance(out, tuple) else out

        self.attach_policy_fn(_det_policy)

    def reset(self) -> Tuple[torch.Tensor, Dict[str, Any]]:
        obs, extras = self.env.reset()
        self._obs = obs
        self._critic_obs = _extract_critic(obs, extras)
        return obs, {"states": self._critic_obs}

    def state(self) -> torch.Tensor:
        if self._critic_obs is None:
            self.reset()
        assert self._critic_obs is not None
        return self._critic_obs

    def get_adapter_stats(self) -> Dict[str, float]:
        n = max(1, self._profiled_steps)
        return {
            "profiled_steps": float(self._profiled_steps),
            "adapter_overhead_ms_per_step": 1000.0 * self._adapter_time_s / n,
            "env_ms_per_step": 1000.0 * self._env_time_s / n,
            "adapter_overhead_pct": 100.0 * self._adapter_time_s / max(1e-9, self._env_time_s + self._adapter_time_s),
            "total_invalid_env_steps": float(self._total_invalid_gpu.item()),
        }

    def step(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        t0 = time.perf_counter() if self.profile_adapter else 0.0
        obs, rew, term, trunc, extras = self.env.step(actions)
        t1 = time.perf_counter() if self.profile_adapter else 0.0

        self._obs = obs
        self._critic_obs = _extract_critic(obs, extras)

        valid_mask = extras.get("step_valid_mask")
        if valid_mask is not None:
            inv_mask = ~valid_mask.to(torch.bool)
            self._total_invalid_gpu += inv_mask.to(torch.int64).sum()
            if self.fault_mode == "strict":
                if bool(inv_mask.any().item()):
                    raise RuntimeError(
                        f"[Lagrange skrl strict] Invalid step detected: {int(inv_mask.sum().item())} envs"
                    )
            elif self.fault_mode == "compat_timeout":
                # Zero-sync GPU masking: invalid step -> r=0, term=False, trunc=True
                rew = torch.where(inv_mask, torch.zeros_like(rew), rew)
                term = term & (~inv_mask)
                trunc = trunc | inv_mask

        info: Dict[str, Any] = {
            "states": self._critic_obs,
            "step_valid_mask": valid_mask,
        }
        for k in ("final_obs", "final_critic_obs", "final_obs_mask"):
            if k in extras:
                info[k] = extras[k]

        self._step_counter += 1
        if (
            self._step_counter % self.rollouts == 0
            and self._policy_fn is not None
            and hasattr(self.env, "on_iteration_end")
        ):
            self.last_meta_info = self.env.on_iteration_end(policy_fn=self._policy_fn)
            info["humalab_meta"] = self.last_meta_info

        # skrl expects [N, 1] tensors for reward, terminated, truncated
        out = (
            obs,
            rew.unsqueeze(-1),
            term.unsqueeze(-1),
            trunc.unsqueeze(-1),
            info,
        )
        if self.profile_adapter:
            t2 = time.perf_counter()
            self._env_time_s += (t1 - t0)
            self._adapter_time_s += (t2 - t1)
            self._profiled_steps += 1
        return out

    def render(self, *args: Any, **kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None
