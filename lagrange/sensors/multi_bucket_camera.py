"""Multi-Bucket Async Camera Manager & Zero-Fork Vision Environment Wrapper.

Attaches one isolated `BucketCameraSensor` per topology bucket in ANY Lagrange
multi-bucket environment (`HumaLabBucketedEnv`, `InteractiveBucketedEnv`,
`MultiEmbodimentBucketedEnv`) OR single-bucket `HumaLabManagerEnv`:
  - Phase 1: Launches `refit_bvh + render` (or `mjw.rays`) asynchronously across all K
    buckets on each bucket's dedicated CUDA stream — small/flat buckets never pay the
    BVH cost of clutter/pile buckets.
  - Phase 2: Gathers unified `(N, ...)` PyTorch tensors honoring Lagrange's global
    shuffled `env_ids` permutation (`_inv_perm_t`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .camera import BucketCameraSensor, CameraCfg, CameraNoiseCfg


def _extract_bucket_envs(env: Any) -> Tuple[List[Any], Optional[torch.Tensor], List[Optional[torch.Tensor]]]:
    """Introspect a single-bucket or multi-bucket Lagrange env without coupling to internals."""
    # Unwrap common wrappers (e.g., PerBucketNormalizedEnv)
    base = env
    while hasattr(base, "env") and not hasattr(base, "envs") and not hasattr(base, "mjm"):
        base = base.env

    if hasattr(base, "envs") and isinstance(base.envs, list) and len(base.envs) > 0:
        inv_perm = getattr(base, "_inv_perm_t", None)
        is_contig = bool(getattr(base, "_is_contiguous", inv_perm is None))
        bucket_gids = getattr(base, "_bucket_gids_t", [None] * len(base.envs))
        return base.envs, (None if is_contig else inv_perm), list(bucket_gids)

    if hasattr(base, "mjm"):
        return [base], None, [None]

    raise TypeError(
        f"Cannot attach MultiBucketCameraManager to {type(env).__name__}: "
        "expected an env with `.envs` (multi-bucket) or `.mjm` (single-bucket)."
    )


class MultiBucketCameraManager:
    """Two-phase async multi-stream camera manager across heterogeneous Lagrange buckets."""

    def __init__(
        self,
        env: Any,
        camera_cfg: Union[CameraCfg, Sequence[CameraCfg]],
        noise_cfg: Optional[CameraNoiseCfg] = None,
    ) -> None:
        self.env = env
        self.bucket_envs, self._inv_perm_t, raw_gids = _extract_bucket_envs(env)
        self.num_buckets = len(self.bucket_envs)
        self.num_envs = int(sum(int(e.num_envs) for e in self.bucket_envs))
        self.device = torch.device(str(getattr(self.bucket_envs[0], "device", "cpu")))
        self._bucket_gids_t: List[Optional[torch.Tensor]] = [
            g.to(device=self.device, dtype=torch.long) if g is not None else None for g in raw_gids
        ]
        if self._inv_perm_t is not None:
            self._inv_perm_t = self._inv_perm_t.to(device=self.device, dtype=torch.long)

        if isinstance(camera_cfg, CameraCfg):
            cfgs = [camera_cfg] * self.num_buckets
        else:
            cfgs = list(camera_cfg)
            if len(cfgs) != self.num_buckets:
                raise ValueError(
                    f"Expected {self.num_buckets} CameraCfg entries (one per bucket), got {len(cfgs)}."
                )

        self.camera_cfgs = cfgs
        self.noise_cfg = noise_cfg if noise_cfg is not None else CameraNoiseCfg(enabled=False)
        self.sensors: List[BucketCameraSensor] = [
            BucketCameraSensor.from_env(b_env, cfg=cfg, noise_cfg=self.noise_cfg)
            for b_env, cfg in zip(self.bucket_envs, self.camera_cfgs)
        ]
        self._last_output: Dict[str, torch.Tensor] = {}

    @property
    def modes(self) -> List[str]:
        return [s.mode for s in self.sensors]

    def _merge_bucket_outputs(self, per_bucket: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        if self.num_buckets == 1:
            self._last_output = per_bucket[0]
            return self._last_output

        merged: Dict[str, torch.Tensor] = {}
        common_keys = set(per_bucket[0].keys())
        for d in per_bucket[1:]:
            common_keys &= set(d.keys())

        for key in sorted(common_keys):
            cat = torch.cat([d[key] for d in per_bucket], dim=0)
            if self._inv_perm_t is not None:
                cat = cat.index_select(0, self._inv_perm_t)
            merged[key] = cat

        self._last_output = merged
        return merged

    def capture(
        self,
        force: bool = False,
        done_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run 2-phase async rendering across all buckets, flush reset FIFOs branchlessly, and gather `(N, ...)`."""
        # Phase 1: Async launch across all K bucket streams (zero host sync in loop)
        rendered_flags = [s.capture_async(force=force) for s in self.sensors]
        if not any(rendered_flags) and self._last_output:
            if done_mask is None:
                return self._last_output
            self.reset_masked(done_mask, use_latest_capture=False)
            return self._merge_bucket_outputs([s._last_output for s in self.sensors])

        # Phase 2: Wait bucket streams, apply noise/delay, flush reset FIFOs per-bucket according to rendered_flags
        per_bucket = [s.finalize(rendered=flag) for s, flag in zip(self.sensors, rendered_flags)]

        if done_mask is not None:
            mask = done_mask.to(device=self.device, dtype=torch.bool)
            if self.num_buckets == 1:
                self.sensors[0].reset_masked(mask, use_latest_capture=bool(rendered_flags[0]))
            else:
                offset = 0
                for s, gids, flag in zip(self.sensors, self._bucket_gids_t, rendered_flags):
                    if gids is not None:
                        local_mask = mask.index_select(0, gids)
                    else:
                        local_mask = mask[offset : offset + s.num_envs]
                    offset += s.num_envs
                    s.reset_masked(local_mask, use_latest_capture=bool(flag))
            per_bucket = [s._last_output for s in self.sensors]

        return self._merge_bucket_outputs(per_bucket)

    def reset_masked(
        self,
        global_done_mask: torch.Tensor,
        *,
        use_latest_capture: bool = False,
    ) -> None:
        """100% branchless GPU masked FIFO flush across all buckets (ZERO host sync!)."""
        mask = global_done_mask.to(device=self.device, dtype=torch.bool)
        if self.num_buckets == 1:
            self.sensors[0].reset_masked(mask, use_latest_capture=use_latest_capture)
            return
        offset = 0
        for s, gids in zip(self.sensors, self._bucket_gids_t):
            if gids is not None:
                local_mask = mask.index_select(0, gids)
            else:
                local_mask = mask[offset : offset + s.num_envs]
            offset += s.num_envs
            s.reset_masked(local_mask, use_latest_capture=use_latest_capture)

    def reset(self, global_env_ids: Optional[torch.Tensor] = None) -> None:
        """Flush camera delay ring buffers for reset global environment IDs."""
        if global_env_ids is None:
            for s in self.sensors:
                s.reset(None)
            return
        if global_env_ids.numel() == 0:
            return

        if self.num_buckets == 1:
            self.sensors[0].reset(global_env_ids)
            return

        # Map global env IDs back to per-bucket local indices
        reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        reset_mask[global_env_ids.to(device=self.device, dtype=torch.long)] = True
        offset = 0
        for s, gids in zip(self.sensors, self._bucket_gids_t):
            if gids is not None:
                local_mask = reset_mask[gids.to(self.device)]
            else:
                local_mask = reset_mask[offset : offset + s.num_envs]
            offset += s.num_envs
            local_ids = torch.nonzero(local_mask, as_tuple=False).squeeze(-1)
            if local_ids.numel() > 0:
                s.reset(local_ids)

    def render_preview_uint8(self, bucket_idx: int = 0, local_env_idx: int = 0, modality: str = "auto") -> np.ndarray:
        """Render a single (H, W, 3) uint8 preview image from a chosen bucket & env."""
        if not self._last_output:
            self.capture(force=True)
        return self.sensors[bucket_idx].render_preview_uint8(env_idx=local_env_idx, modality=modality)


class VisionEnvWrapper:
    """Zero-fork vision wrapper around ANY Lagrange single-bucket or multi-bucket env.

    Preserves the underlying env's exact API (`num_envs`, `num_obs`, `num_actions`,
    `step(actions) -> StepResult`) while automatically updating GPU batch cameras and
    attaching `res.info["vision"] = {"depth": ..., "rgb": ..., "seg": ...}` plus
    clean episode-reset flushing of FIFO camera latency buffers.
    """

    def __init__(
        self,
        env: Any,
        camera_cfg: Union[CameraCfg, Sequence[CameraCfg]],
        noise_cfg: Optional[CameraNoiseCfg] = None,
    ) -> None:
        self.env = env
        self.camera_manager = MultiBucketCameraManager(env, camera_cfg=camera_cfg, noise_cfg=noise_cfg)
        self.last_vision: Dict[str, torch.Tensor] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self) -> Any:
        out = self.env.reset()
        self.camera_manager.reset(None)
        self.last_vision = self.camera_manager.capture(force=True)
        return out

    def step(self, actions: torch.Tensor) -> Any:
        res = self.env.step(actions)
        # Support both `StepResult` dataclass and standard 5-tuple `(obs, rew, term, trunc, info)`
        done_mask = None
        info_dict = None
        if isinstance(res, tuple) and len(res) == 5:
            _, _, term, trunc, info_dict = res
            if isinstance(term, torch.Tensor) and isinstance(trunc, torch.Tensor):
                done_mask = term.bool() | trunc.bool()
                if isinstance(info_dict, dict) and isinstance(info_dict.get("sim_fault"), torch.Tensor):
                    done_mask = done_mask | info_dict["sim_fault"].bool()
        else:
            if hasattr(res, "terminated") and hasattr(res, "truncated"):
                done_mask = res.terminated.bool() | res.truncated.bool()
                if hasattr(res, "sim_fault") and res.sim_fault is not None:
                    done_mask = done_mask | res.sim_fault.bool()
            if hasattr(res, "info") and isinstance(res.info, dict):
                info_dict = res.info

        # 100% branchless GPU capture + masked FIFO flush (ZERO .any() / torch.nonzero() host sync!)
        self.last_vision = self.camera_manager.capture(force=False, done_mask=done_mask)
        if isinstance(info_dict, dict):
            info_dict["vision"] = self.last_vision
        return res

    def get_vision_obs(self) -> Dict[str, torch.Tensor]:
        if not self.last_vision:
            self.last_vision = self.camera_manager.capture(force=True)
        return self.last_vision
