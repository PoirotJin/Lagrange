"""Drop-in rsl_rl VecEnv adapter for zero-invasive Lagrange integration (Core v1.4).

v1.4 Fixes:
  - ``episode_length_buf`` proxies directly to inner ``env.episode_length_buf`` (getter + setter) so
    rsl_rl's ``init_at_random_ep_len`` truly staggers episode clocks!
  - Explicit protocol mode (``use_tensordict``) determined from rsl_rl version or caller override,
    never blindly triggered by whether ``tensordict`` happens to be installed (fixes rsl_rl v2).
  - ``time_outs`` strictly equals ``(trunc & ~term & valid)`` (never bootstraps simultaneous fall or
    invalid physics step). Note: native rsl_rl PPO applies ``reward += gamma * V(s_t) * time_outs``
    and ignores ``step_valid_mask``; ``final_obs`` / ``final_critic_obs`` / ``step_valid_mask`` are
    always forwarded in ``extras`` for exact custom collectors.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Optional, Tuple
import time
import warnings

import torch


def _extract_critic_obs(obs: torch.Tensor, extras: Dict[str, Any]) -> torch.Tensor:
    if "critic_obs" in extras:
        return extras["critic_obs"]
    obs_dict = extras.get("observations")
    if isinstance(obs_dict, dict) and "critic" in obs_dict:
        return obs_dict["critic"]
    return obs


def _detect_rsl_rl_uses_tensordict() -> bool:
    """Detect whether installed rsl_rl expects TensorDict observations (v3/v4+) vs raw Tensor (v2)."""
    try:
        from tensordict import TensorDict  # noqa: F401
    except ImportError:
        return False
    try:
        import importlib.metadata as _meta

        ver_str = _meta.version("rsl-rl-lib")
        major = int(ver_str.split(".")[0])
        return major >= 3
    except Exception:
        try:
            import rsl_rl.runners.on_policy_runner as _opr

            return hasattr(_opr.OnPolicyRunner, "obs_groups") or "obs_groups" in str(
                getattr(_opr.OnPolicyRunner.__init__, "__code__", None)
            )
        except Exception:
            return False


class HumaLabRslRlVecEnv:
    """Standard rsl_rl VecEnv wrapper around ANY Lagrange env (ManagerEnv, BucketedEnv, MetaEnv)."""

    def __init__(
        self,
        env: Any,
        num_steps_per_env: int = 24,
        max_episode_length: Optional[int] = None,
        use_tensordict: Optional[bool] = None,
        fault_mode: Literal["compat_timeout", "strict", "validity_aware"] = "compat_timeout",
        max_fault_rate: float = 0.05,
        max_consecutive_fault_steps: int = 8,
        profile_adapter: bool = False,
    ) -> None:
        if fault_mode not in ("compat_timeout", "strict", "validity_aware"):
            raise ValueError(f"Unsupported fault_mode={fault_mode!r}; expected 'compat_timeout', 'strict', or 'validity_aware'")
        self.env = env
        self.num_envs: int = int(env.num_envs)
        self.num_obs: int = int(getattr(env, "obs_dim", None) if hasattr(env, "obs_dim") else env.num_obs)
        self.num_privileged_obs: int = int(
            env.critic_obs_dim
            if hasattr(env, "critic_obs_dim")
            else getattr(env, "num_privileged_obs", self.num_obs)
        )
        self.num_actions: int = int(env.action_dim if hasattr(env, "action_dim") else env.num_actions)
        self.max_episode_length: int = int(
            max_episode_length if max_episode_length is not None else getattr(env, "max_episode_steps", 220)
        )
        self.num_steps_per_env: int = int(num_steps_per_env)
        self.device = env.device
        self.use_tensordict: bool = (
            bool(use_tensordict) if use_tensordict is not None else _detect_rsl_rl_uses_tensordict()
        )
        self.fault_mode: Literal["compat_timeout", "strict", "validity_aware"] = fault_mode
        self.max_fault_rate: float = float(max_fault_rate)
        self.max_consecutive_fault_steps: int = int(max_consecutive_fault_steps)
        self.profile_adapter: bool = bool(profile_adapter)
        self.cfg: Dict[str, Any] = {
            "num_envs": self.num_envs,
            "mode": getattr(env, "mode", "uniform"),
            "max_episode_length": self.max_episode_length,
            "fault_mode": self.fault_mode,
        }

        self._fallback_ep_len = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._gpu_iter_faults_t = torch.zeros((), dtype=torch.long, device=self.device)
        self._gpu_iter_fault_steps_t = torch.zeros((), dtype=torch.long, device=self.device)
        self._gpu_cur_consec_fault_steps_t = torch.zeros((), dtype=torch.long, device=self.device)
        self._gpu_max_consec_fault_steps_t = torch.zeros((), dtype=torch.long, device=self.device)
        self._total_fault_env_steps: int = 0
        self._consecutive_fault_iters: int = 0
        self._adapter_overhead_s: float = 0.0
        self._obs, extras = self.env.reset()
        self._critic_obs = _extract_critic_obs(self._obs, extras)
        self._step_counter = 0
        self._policy_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None
        self._value_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None
        self._critic_ev_fn: Optional[Callable[[], Optional[float]]] = None
        self.last_meta_info: Dict[str, Any] = {}

    @property
    def episode_length_buf(self) -> torch.Tensor:
        if hasattr(self.env, "episode_length_buf"):
            return self.env.episode_length_buf
        if hasattr(self.env, "step_count"):
            return self.env.step_count
        return self._fallback_ep_len

    @episode_length_buf.setter
    def episode_length_buf(self, values: torch.Tensor) -> None:
        if hasattr(self.env, "episode_length_buf"):
            try:
                self.env.episode_length_buf = values
                return
            except AttributeError:
                self.env.episode_length_buf.copy_(values)
                return
        if hasattr(self.env, "step_count"):
            self.env.step_count.copy_(values)
            return
        self._fallback_ep_len = values

    def attach_callbacks(
        self,
        policy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        value_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        critic_ev_fn: Optional[Callable[[], Optional[float]]] = None,
    ) -> None:
        """Attach deterministic policy, critic, and optional critic EV callbacks."""
        self._policy_fn = policy_fn
        self._value_fn = value_fn
        self._critic_ev_fn = critic_ev_fn

    def attach_rsl_rl_runner(self, runner: Any) -> None:
        """Auto-bind an official rsl_rl OnPolicyRunner (supports v2/v3 combined policy & v4+ split actor/critic)."""
        alg = runner.alg
        actor = getattr(alg, "actor", None)
        critic = getattr(alg, "critic", None)
        ac = getattr(alg, "policy", None) or getattr(alg, "actor_critic", None)
        if actor is None and ac is None:
            raise AttributeError("Could not find `actor`, `policy`, or `actor_critic` on rsl_rl runner.alg")

        # Match runner's exact obs protocol & v2 empirical normalizers when present (P1-38)
        obs_norm = getattr(runner, "obs_normalizer", None)
        cobs_norm = getattr(runner, "privileged_obs_normalizer", None) or getattr(runner, "critic_obs_normalizer", None)

        def _det_policy(obs: torch.Tensor, cobs: torch.Tensor) -> torch.Tensor:
            o = obs_norm(obs) if (obs_norm is not None and callable(obs_norm)) else obs
            c = cobs_norm(cobs) if (cobs_norm is not None and callable(cobs_norm)) else cobs
            obs_in = self._pack_obs_for_rsl_rl(o, c, runner)
            if actor is not None:
                return actor(obs_in, stochastic_output=False) if "stochastic_output" in actor.forward.__code__.co_varnames else actor(obs_in)
            if hasattr(ac, "act_inference"):
                return ac.act_inference(obs_in)
            return ac.act(obs_in)

        def _critic_val(obs: torch.Tensor, cobs: torch.Tensor) -> torch.Tensor:
            o = obs_norm(obs) if (obs_norm is not None and callable(obs_norm)) else obs
            c = cobs_norm(cobs) if (cobs_norm is not None and callable(cobs_norm)) else cobs
            obs_in = self._pack_obs_for_rsl_rl(o, c, runner, for_critic=True)
            if critic is not None:
                v = critic(obs_in)
                return v.squeeze(-1) if v.ndim > 1 else v
            if hasattr(ac, "evaluate"):
                v = ac.evaluate(obs_in)
                return v.squeeze(-1) if v.ndim > 1 else v
            return torch.zeros(obs.shape[0], device=obs.device)

        self._cached_critic_ev: Optional[float] = None

        def _compute_ev_from_storage() -> Optional[float]:
            storage = getattr(alg, "storage", None)
            if storage is None or not (hasattr(storage, "returns") and hasattr(storage, "values")):
                return None
            ret = storage.returns.detach().reshape(-1)
            val = storage.values.detach().reshape(-1)
            if ret.numel() < 16 or not (torch.isfinite(ret).all() and torch.isfinite(val).all()):
                return None
            var_y = float(ret.var(unbiased=False).item())
            if var_y < 1e-8:
                return None
            var_err = float((ret - val).var(unbiased=False).item())
            return max(-1.0, min(1.0, 1.0 - var_err / var_y))

        # Hook compute_returns so EV is captured right AFTER fresh returns are computed (P0-4 sign-off fix)
        if hasattr(alg, "compute_returns") and not getattr(alg, "_lagrange_ev_hooked", False):
            orig_compute_returns = alg.compute_returns

            def _wrapped_compute_returns(*args: Any, **kwargs: Any):
                out = orig_compute_returns(*args, **kwargs)
                self._cached_critic_ev = _compute_ev_from_storage()
                return out

            alg.compute_returns = _wrapped_compute_returns
            alg._lagrange_ev_hooked = True

        def _critic_ev() -> Optional[float]:
            return self._cached_critic_ev

        self.attach_callbacks(_det_policy, _critic_val, _critic_ev)

    def _pack_obs_for_rsl_rl(
        self,
        obs: torch.Tensor,
        cobs: torch.Tensor,
        runner: Any,
        for_critic: bool = False,
    ) -> Any:
        try:
            from tensordict import TensorDict

            if (
                hasattr(runner, "obs_groups")
                or hasattr(runner.alg, "actor")
                or hasattr(getattr(runner.alg, "policy", None), "obs_groups")
            ):
                return TensorDict({"actor": obs, "policy": obs, "critic": cobs}, batch_size=[obs.shape[0]])
        except ImportError:
            pass
        return cobs if for_critic else obs

    def _make_obs_return(self) -> Any:
        if self.use_tensordict:
            from tensordict import TensorDict

            return TensorDict(
                {"actor": self._obs, "policy": self._obs, "critic": self._critic_obs},
                batch_size=[self.num_envs],
            )
        return self._obs

    def get_observations(self) -> Any:
        """rsl_rl v2 returns (obs, {'observations': {'critic': cobs}}); v3/v4+ returns TensorDict."""
        obs_ret = self._make_obs_return()
        if not self.use_tensordict:
            return self._obs, {"observations": {"critic": self._critic_obs}}
        return obs_ret

    def get_privileged_observations(self) -> torch.Tensor:
        return self._critic_obs

    def reset(self) -> Tuple[Any, Dict[str, Any]]:
        self._obs, extras = self.env.reset()
        self._critic_obs = _extract_critic_obs(self._obs, extras)
        self._fallback_ep_len.zero_()
        self._gpu_cur_consec_fault_steps_t.zero_()
        self._gpu_max_consec_fault_steps_t.zero_()
        return self._make_obs_return(), {"observations": {"critic": self._critic_obs}}

    def flush_fault_gate(self) -> int:
        """Synchronize accumulated GPU fault counter once (called at iteration boundary, zero per-step sync)."""
        iter_faults = int(self._gpu_iter_faults_t.item())
        iter_fault_steps = int(self._gpu_iter_fault_steps_t.item())
        max_consec_fault_steps = int(self._gpu_max_consec_fault_steps_t.item())
        self._gpu_iter_faults_t.zero_()
        self._gpu_iter_fault_steps_t.zero_()
        self._gpu_max_consec_fault_steps_t.zero_()
        self._total_fault_env_steps += iter_faults

        if iter_faults > 0:
            self._consecutive_fault_iters += 1
            denom = max(1, self.num_envs * self.num_steps_per_env)
            iter_rate = float(iter_faults) / float(denom)
            if self.fault_mode == "strict":
                raise RuntimeError(
                    f"[Lagrange strict fault gate] Detected {iter_faults} SIM_FAULT env-steps "
                    f"({iter_rate * 100:.4f}% over last rollout window) across {iter_fault_steps} control steps. "
                    f"Aborting benchmark run to preserve zero-fault physical equivalence."
                )
            if self.fault_mode == "compat_timeout":
                warnings.warn(
                    f"[Lagrange compat_timeout] {iter_faults} SIM_FAULT env-steps ({iter_rate * 100:.3f}%) "
                    f"downgraded to zero-reward timeout bootstrap (non-zero fault; calibrate contact budget).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                if iter_rate > self.max_fault_rate or max_consec_fault_steps >= self.max_consecutive_fault_steps:
                    raise RuntimeError(
                        f"[Lagrange compat_timeout circuit breaker] Fault threshold exceeded: "
                        f"iter_rate={iter_rate:.4f} (max={self.max_fault_rate:.4f}), "
                        f"max_consecutive_fault_steps={max_consec_fault_steps} (max={self.max_consecutive_fault_steps}), "
                        f"fault_control_steps={iter_fault_steps}."
                    )
        else:
            self._consecutive_fault_iters = 0
        return iter_faults

    def get_adapter_stats(self) -> Dict[str, Any]:
        """Return adapter-side fault accounting & wrapper overhead metrics."""
        # Include any unflushed GPU faults in reporting without altering mode gates
        pending = int(self._gpu_iter_faults_t.item())
        total_faults = self._total_fault_env_steps + pending
        total_env_steps = max(1, self._step_counter * self.num_envs)
        return {
            "fault_mode": self.fault_mode,
            "control_steps": self._step_counter,
            "total_env_steps": self._step_counter * self.num_envs,
            "total_fault_env_steps": total_faults,
            "fault_rate": float(total_faults) / float(total_env_steps),
            "adapter_overhead_s": self._adapter_overhead_s,
            "adapter_overhead_ms_per_step": (
                1000.0 * self._adapter_overhead_s / max(1, self._step_counter)
            ),
        }

    def step(self, actions: torch.Tensor) -> Tuple[Any, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        t0 = time.perf_counter() if self.profile_adapter else 0.0
        t_env_s = 0.0
        if self.profile_adapter:
            t_env0 = time.perf_counter()
            obs, rew, term, trunc, extras = self.env.step(actions)
            t_env_s = time.perf_counter() - t_env0
        else:
            obs, rew, term, trunc, extras = self.env.step(actions)
        self._obs = obs
        self._critic_obs = _extract_critic_obs(obs, extras)
        term_b = term.bool()
        trunc_b = trunc.bool()
        valid_b = extras.get("step_valid_mask", torch.ones(self.num_envs, dtype=torch.bool, device=self.device)).bool()
        sim_fault_b = ~valid_b

        # Zero-sync GPU fault accumulation (flushed strictly once per iteration boundary)
        step_faults_t = sim_fault_b.sum(dtype=torch.long)
        has_fault_t = step_faults_t > 0
        self._gpu_iter_faults_t.add_(step_faults_t)
        self._gpu_iter_fault_steps_t.add_(has_fault_t.to(dtype=torch.long))
        self._gpu_cur_consec_fault_steps_t = torch.where(
            has_fault_t,
            self._gpu_cur_consec_fault_steps_t + 1,
            torch.zeros_like(self._gpu_cur_consec_fault_steps_t),
        )
        self._gpu_max_consec_fault_steps_t = torch.maximum(
            self._gpu_max_consec_fault_steps_t,
            self._gpu_cur_consec_fault_steps_t,
        )

        if not (hasattr(self.env, "episode_length_buf") or hasattr(self.env, "step_count")):
            self._fallback_ep_len += 1
            self._fallback_ep_len = torch.where(term_b | trunc_b | sim_fault_b, torch.zeros_like(self._fallback_ep_len), self._fallback_ep_len)

        # Pure time-out mask (strictly excludes simultaneous fall AND invalid physics steps)
        pure_time_outs = trunc_b & (~term_b) & valid_b

        if self.fault_mode == "compat_timeout":
            # Capability-dependent degradation for unmodified third-party learners (e.g., rsl_rl):
            # zero out fault-step reward (never copy stale reward) and route SIM_FAULT into time_outs
            # so native rsl_rl bootstrap shrinks fault TD residual by ~100x (from -V(s_t) to -(1-gamma)V(s_t)).
            out_rew = torch.where(sim_fault_b, torch.zeros_like(rew), rew)
            out_dones = (term_b | trunc_b | sim_fault_b).to(dtype=torch.long)
            out_time_outs = pure_time_outs | sim_fault_b
        else:
            # strict & validity_aware: preserve authentic unmasked transition semantics without disguising faults
            out_rew = rew
            out_dones = (term_b | trunc_b).to(dtype=torch.long)
            out_time_outs = pure_time_outs

        step_extras: Dict[str, Any] = {
            "observations": {"critic": self._critic_obs},
            "time_outs": out_time_outs,
            "step_valid_mask": valid_b,
            "sim_fault_mask": sim_fault_b,
            "fault_mode": self.fault_mode,
        }
        if "final_obs" in extras:
            if self.use_tensordict:
                from tensordict import TensorDict

                fin_o = extras["final_obs"]
                fin_c = extras.get("final_critic_obs", fin_o)
                step_extras["final_obs"] = TensorDict(
                    {"actor": fin_o, "policy": fin_o, "critic": fin_c},
                    batch_size=[self.num_envs],
                )
            else:
                step_extras["final_obs"] = extras["final_obs"]
        for k in ("final_critic_obs", "final_obs_mask", "next_critic_obs"):
            if k in extras:
                step_extras[k] = extras[k]
        if "log" in extras and extras["log"]:
            step_extras["log"] = extras["log"]

        self._step_counter += 1
        if self._step_counter % self.num_steps_per_env == 0:
            self.flush_fault_gate()
            # Automatically trigger zero-invasive meta-update at every RL iteration boundary (when env supports it)
            if self._policy_fn is not None and hasattr(self.env, "on_iteration_end"):
                ev = self._critic_ev_fn() if self._critic_ev_fn is not None else None
                import inspect

                hook = self.env.on_iteration_end
                sig_params = inspect.signature(hook).parameters
                if "critic_ev" in sig_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                ):
                    self.last_meta_info = hook(
                        policy_fn=self._policy_fn,
                        value_fn=self._value_fn,
                        critic_ev=ev,
                    )
                else:
                    self.last_meta_info = hook(
                        policy_fn=self._policy_fn,
                        value_fn=self._value_fn,
                    )
                step_extras["humalab_meta"] = self.last_meta_info

        ret_obs = self._make_obs_return()
        if self.profile_adapter:
            self._adapter_overhead_s += max(0.0, (time.perf_counter() - t0) - t_env_s)
        return ret_obs, out_rew, out_dones, step_extras
