"""General GPU & CPU Contact Sensor for Lagrange Manager API (MJWarp 4.1 + MuJoCo 4.1).

Exposes exact solver contact forces (NEVER contaminated by external `xfrc_applied` pushes!)
and temporal contact telemetry directly to `ObservationManager`, `RewardManager`, and
`TerminationManager` with zero per-step GPU->CPU host synchronization:

  - `net_force_w`       : [N, B, 3] world-frame net contact force per body (mean/last over substeps)
  - `mean_force_w`      : [N, B, 3] impulse-equivalent mean contact force over decimation substeps
  - `last_force_w`      : [N, B, 3] contact force on the final substep
  - `peak_force_norm`   : [N, B]    max contact force magnitude across decimation substeps
  - `force_norm`        : [N, B]    force magnitude used for thresholding
  - `in_contact`        : [N, B]    bool contact state (with optional hysteresis)
  - `air_time`          : [N, B]    seconds continuously out of contact
  - `last_air_time`     : [N, B]    duration of the most recent flight phase (latched on touchdown)
  - `contact_time`      : [N, B]    seconds continuously in contact
  - `last_contact_time` : [N, B]    duration of the most recent stance phase (latched on liftoff)
  - `first_contact`     : [N, B]    bool rising edge (touchdown on this control step)
  - `first_air`         : [N, B]    bool falling edge (liftoff on this control step)

GPU execution runs inside the bucket's fused CUDA Graph using MJWarp 4.1's native
`contact_force_fn`; CPU execution uses exact `mujoco.mj_contactForce`, achieving matching
world-frame force conventions (`+f_w` on body2, `-f_w` on body1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, List, Literal, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np
import torch

try:
    import warp as wp  # type: ignore
    from mujoco_warp._src.support import contact_force_fn  # type: ignore
    from mujoco_warp._src.types import vec5  # type: ignore

    import inspect as _inspect
    _cf_params = list(_inspect.signature(contact_force_fn.func).parameters.keys())
    _CONTACT_FORCE_HAS_ADHESION: bool = "contact_adhesion" in _cf_params or any("adhesion" in p for p in _cf_params)

    if _CONTACT_FORCE_HAS_ADHESION:
        @wp.kernel
        def _accumulate_body_contact_forces_kernel(
            opt_cone: int,
            geom_bodyid: wp.array[int],
            contact_geom: wp.array[wp.vec2i],
            contact_frame: wp.array[wp.mat33],
            contact_friction: wp.array[vec5],
            contact_dim: wp.array[int],
            contact_efc_address: wp.array2d[int],
            contact_worldid: wp.array[int],
            contact_adhesion: wp.array[float],
            efc_force: wp.array2d[float],
            nacon: wp.array[int],
            out_body_forces: wp.array2d[wp.vec3],
        ):
            tid = wp.tid()
            max_c = wp.min(nacon[0], contact_worldid.shape[0])
            if tid >= max_c:
                return
            wid = contact_worldid[tid]
            if wid < 0 or wid >= out_body_forces.shape[0]:
                return
            f6 = contact_force_fn(
                opt_cone,
                contact_frame,
                contact_friction,
                contact_dim,
                contact_efc_address,
                contact_adhesion,
                efc_force,
                nacon,
                wid,
                tid,
                True,
            )
            f_lin = wp.spatial_top(f6)
            g = contact_geom[tid]
            g1 = g[0]
            g2 = g[1]
            ngeom = geom_bodyid.shape[0]
            b1 = geom_bodyid[g1] if (g1 >= 0 and g1 < ngeom) else -1
            b2 = geom_bodyid[g2] if (g2 >= 0 and g2 < ngeom) else -1
            if b1 == b2:
                return
            nbody = out_body_forces.shape[1]
            if b2 >= 0 and b2 < nbody:
                wp.atomic_add(out_body_forces, wid, b2, f_lin)
            if b1 >= 0 and b1 < nbody:
                wp.atomic_add(out_body_forces, wid, b1, -f_lin)
    else:
        @wp.kernel
        def _accumulate_body_contact_forces_kernel(
            opt_cone: int,
            geom_bodyid: wp.array[int],
            contact_geom: wp.array[wp.vec2i],
            contact_frame: wp.array[wp.mat33],
            contact_friction: wp.array[vec5],
            contact_dim: wp.array[int],
            contact_efc_address: wp.array2d[int],
            contact_worldid: wp.array[int],
            efc_force: wp.array2d[float],
            njmax: int,
            nacon: wp.array[int],
            out_body_forces: wp.array2d[wp.vec3],
        ):
            tid = wp.tid()
            max_c = wp.min(nacon[0], contact_worldid.shape[0])
            if tid >= max_c:
                return
            wid = contact_worldid[tid]
            if wid < 0 or wid >= out_body_forces.shape[0]:
                return
            f6 = contact_force_fn(
                opt_cone,
                contact_frame,
                contact_friction,
                contact_dim,
                contact_efc_address,
                efc_force,
                njmax,
                nacon,
                wid,
                tid,
                True,
            )
            f_lin = wp.spatial_top(f6)
            g = contact_geom[tid]
            g1 = g[0]
            g2 = g[1]
            ngeom = geom_bodyid.shape[0]
            b1 = geom_bodyid[g1] if (g1 >= 0 and g1 < ngeom) else -1
            b2 = geom_bodyid[g2] if (g2 >= 0 and g2 < ngeom) else -1
            if b1 == b2:
                return
            nbody = out_body_forces.shape[1]
            if b2 >= 0 and b2 < nbody:
                wp.atomic_add(out_body_forces, wid, b2, f_lin)
            if b1 >= 0 and b1 < nbody:
                wp.atomic_add(out_body_forces, wid, b1, -f_lin)

    _MJWARP_CONTACT_KERNEL: Optional[Any] = _accumulate_body_contact_forces_kernel
except Exception:
    wp = None  # type: ignore
    _CONTACT_FORCE_HAS_ADHESION = False
    _MJWARP_CONTACT_KERNEL = None


def _get_mjwarp_contact_kernel() -> Optional[Any]:
    """Return the CUDA-Graph-safe Warp body contact-force accumulator kernel (None on CPU-only hosts)."""
    return _MJWARP_CONTACT_KERNEL


@dataclass
class ContactSensorCfg:
    """Configuration for `ContactSensor` attached to `HumaLabManagerEnv`."""

    enabled: bool = True
    contact_force_threshold: float = 1.0  # Newtons to enter contact
    exit_force_threshold: Optional[float] = None  # Hysteresis exit threshold (defaults to contact_force_threshold)
    force_aggregation: Literal["mean", "last", "max"] = "mean"
    history_length: int = 1


class ContactSensorView:
    """Zero-copy body-sliced view over a `ContactSensor` (e.g., feet or torso)."""

    def __init__(self, sensor: "ContactSensor", body_ids: torch.Tensor) -> None:
        self._sensor = sensor
        self.body_ids = body_ids

    @property
    def net_force_w(self) -> torch.Tensor:
        return self._sensor.net_force_w[:, self.body_ids, :]

    @property
    def mean_force_w(self) -> torch.Tensor:
        return self._sensor.mean_force_w[:, self.body_ids, :]

    @property
    def last_force_w(self) -> torch.Tensor:
        return self._sensor.last_force_w[:, self.body_ids, :]

    @property
    def peak_force_norm(self) -> torch.Tensor:
        return self._sensor.peak_force_norm[:, self.body_ids]

    @property
    def force_norm(self) -> torch.Tensor:
        return self._sensor.force_norm[:, self.body_ids]

    @property
    def in_contact(self) -> torch.Tensor:
        return self._sensor.in_contact[:, self.body_ids]

    @property
    def air_time(self) -> torch.Tensor:
        return self._sensor.air_time[:, self.body_ids]

    @property
    def last_air_time(self) -> torch.Tensor:
        return self._sensor.last_air_time[:, self.body_ids]

    @property
    def contact_time(self) -> torch.Tensor:
        return self._sensor.contact_time[:, self.body_ids]

    @property
    def last_contact_time(self) -> torch.Tensor:
        return self._sensor.last_contact_time[:, self.body_ids]

    @property
    def first_contact(self) -> torch.Tensor:
        return self._sensor.first_contact[:, self.body_ids]

    @property
    def first_air(self) -> torch.Tensor:
        return self._sensor.first_air[:, self.body_ids]


class ContactSensor:
    """Vectorized GPU/CPU per-body contact force & air-time sensor."""

    def __init__(
        self,
        mjm: mujoco.MjModel,
        num_envs: int,
        decimation: int,
        device: torch.device,
        *,
        cfg: Optional[ContactSensorCfg] = None,
        use_gpu: bool = False,
        wp_device: Any = None,
        mjw_model: Any = None,
        mjw_data: Any = None,
        naconmax: int = 0,
    ) -> None:
        self.cfg = cfg or ContactSensorCfg()
        self.enabled = bool(self.cfg.enabled)
        self.mjm = mjm
        self.num_envs = int(num_envs)
        self.num_bodies = int(mjm.nbody)
        self.decimation = max(1, int(decimation))
        self.device = device
        self.use_gpu = bool(use_gpu)
        self.wp_device = wp_device
        self.enter_threshold = float(self.cfg.contact_force_threshold)
        self.exit_threshold = (
            float(self.cfg.exit_force_threshold)
            if self.cfg.exit_force_threshold is not None
            else self.enter_threshold
        )
        self.history_length = max(1, int(self.cfg.history_length))

        self.body_names: List[str] = [
            mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
            for b in range(self.num_bodies)
        ]
        self._body_id_cache: dict[str, torch.Tensor] = {}

        # Substep accumulation buffers (touched inside CUDA Graph on GPU)
        self._accum_force_t = torch.zeros((self.num_envs, self.num_bodies, 3), dtype=torch.float32, device=device)
        self._last_substep_force_t = torch.zeros((self.num_envs, self.num_bodies, 3), dtype=torch.float32, device=device)
        self._peak_substep_norm_t = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.float32, device=device)
        self._substep_force_wp: Any = None
        self._substep_force_t = torch.zeros((self.num_envs, self.num_bodies, 3), dtype=torch.float32, device=device)
        self._geom_bodyid_wp: Any = None
        self._kernel: Any = None
        self._mjw_model: Any = None
        self._mjw_data: Any = None
        self._naconmax: int = int(naconmax)
        self.gpu_kernel_active: bool = False

        # Public post-control-step sensor outputs
        self.net_force_w = torch.zeros((self.num_envs, self.num_bodies, 3), dtype=torch.float32, device=device)
        self.mean_force_w = torch.zeros((self.num_envs, self.num_bodies, 3), dtype=torch.float32, device=device)
        self.last_force_w = torch.zeros((self.num_envs, self.num_bodies, 3), dtype=torch.float32, device=device)
        self.peak_force_norm = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.float32, device=device)
        self.force_norm = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.float32, device=device)
        self.in_contact = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.bool, device=device)
        self.air_time = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.float32, device=device)
        self.last_air_time = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.float32, device=device)
        self.contact_time = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.float32, device=device)
        self.last_contact_time = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.float32, device=device)
        self.first_contact = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.bool, device=device)
        self.first_air = torch.zeros((self.num_envs, self.num_bodies), dtype=torch.bool, device=device)
        self.force_history = torch.zeros(
            (self.num_envs, self.history_length, self.num_bodies, 3), dtype=torch.float32, device=device
        )

        if self.enabled and self.use_gpu and mjw_model is not None and mjw_data is not None:
            self._init_gpu_buffers(mjw_model, mjw_data, naconmax)

    def _init_gpu_buffers(self, mjw_model: Any, mjw_data: Any, naconmax: int) -> None:
        kernel = _get_mjwarp_contact_kernel()
        if kernel is None or not hasattr(mjw_data, "contact") or not hasattr(mjw_data, "efc"):
            self.gpu_kernel_active = False
            return
        import warp as wp  # type: ignore

        with wp.ScopedDevice(self.wp_device):
            if self._geom_bodyid_wp is None:
                gb = np.asarray(self.mjm.geom_bodyid, dtype=np.int32)
                self._geom_bodyid_wp = wp.array(gb, dtype=wp.int32, device=self.wp_device)
            if self._substep_force_wp is None:
                self._substep_force_wp = wp.zeros((self.num_envs, self.num_bodies), dtype=wp.vec3, device=self.wp_device)
                self._substep_force_t = wp.to_torch(self._substep_force_wp)
        self._kernel = kernel
        self._mjw_model = mjw_model
        self._mjw_data = mjw_data
        self._naconmax = int(naconmax)
        self.gpu_kernel_active = True

    def rebind_mjwarp(self, mjw_model: Any, mjw_data: Any, naconmax: int) -> None:
        """Rebind Warp data pointers & launch dim after `resize_contact_budget`."""
        if not self.enabled or not self.use_gpu:
            return
        self._init_gpu_buffers(mjw_model, mjw_data, naconmax)

    def begin_control_step_gpu(self) -> None:
        """Zero substep accumulators at the start of a control step (CUDA-Graph safe)."""
        if not self.enabled or not self.gpu_kernel_active:
            return
        self._accum_force_t.zero_()
        self._last_substep_force_t.zero_()
        self._peak_substep_norm_t.zero_()

    def accumulate_substep_gpu(self, wp_stream: Any) -> None:
        """Accumulate exact solver contact forces on GPU after one `mjw.step` (CUDA-Graph safe)."""
        if not self.enabled or not self.gpu_kernel_active:
            return
        import warp as wp  # type: ignore

        self._substep_force_t.zero_()
        m = self._mjw_model
        d = self._mjw_data
        if _CONTACT_FORCE_HAS_ADHESION:
            k_inputs = [
                int(m.opt.cone),
                self._geom_bodyid_wp,
                d.contact.geom,
                d.contact.frame,
                d.contact.friction,
                d.contact.dim,
                d.contact.efc_address,
                d.contact.worldid,
                d.contact.adhesion,
                d.efc.force,
                d.nacon,
            ]
        else:
            k_inputs = [
                int(m.opt.cone),
                self._geom_bodyid_wp,
                d.contact.geom,
                d.contact.frame,
                d.contact.friction,
                d.contact.dim,
                d.contact.efc_address,
                d.contact.worldid,
                d.efc.force,
                int(getattr(d, "njmax", d.efc.force.shape[1])),
                d.nacon,
            ]
        wp.launch(
            self._kernel,
            dim=self._naconmax,
            inputs=k_inputs,
            outputs=[self._substep_force_wp],
            stream=wp_stream,
        )
        self._accum_force_t.add_(self._substep_force_t)
        self._last_substep_force_t.copy_(self._substep_force_t)
        sub_norm = torch.linalg.vector_norm(self._substep_force_t, dim=-1)
        torch.maximum(self._peak_substep_norm_t, sub_norm, out=self._peak_substep_norm_t)

    def begin_control_step_cpu(self) -> None:
        if not self.enabled:
            return
        self._accum_force_t.zero_()
        self._last_substep_force_t.zero_()
        self._peak_substep_norm_t.zero_()

    def accumulate_substep_cpu(self, cpu_datas: Sequence[mujoco.MjData]) -> None:
        """Accumulate exact world-frame `mj_contactForce` across CPU MjData instances."""
        if not self.enabled:
            return
        sub_np = np.zeros((self.num_envs, self.num_bodies, 3), dtype=np.float32)
        f6 = np.zeros(6, dtype=np.float64)
        geom_bodyid = self.mjm.geom_bodyid
        for w, d_cpu in enumerate(cpu_datas):
            ncon = int(d_cpu.ncon)
            for c in range(ncon):
                con = d_cpu.contact[c]
                g1 = int(con.geom1)
                g2 = int(con.geom2)
                b1 = int(geom_bodyid[g1]) if g1 >= 0 else -1
                b2 = int(geom_bodyid[g2]) if g2 >= 0 else -1
                if b1 == b2:
                    continue
                mujoco.mj_contactForce(self.mjm, d_cpu, c, f6)
                frame = con.frame.reshape(3, 3)
                # MuJoCo contact frame rows are [normal, tan1, tan2] -> f_world = f_c @ frame
                f_w = (f6[:3] @ frame).astype(np.float32)
                if 0 <= b2 < self.num_bodies:
                    sub_np[w, b2] += f_w
                if 0 <= b1 < self.num_bodies:
                    sub_np[w, b1] -= f_w
        sub_t = torch.from_numpy(sub_np).to(device=self.device)
        self._accum_force_t.add_(sub_t)
        self._last_substep_force_t.copy_(sub_t)
        sub_norm = torch.linalg.vector_norm(sub_t, dim=-1)
        torch.maximum(self._peak_substep_norm_t, sub_norm, out=self._peak_substep_norm_t)

    @torch.no_grad()
    def update(self, dt: float, valid_mask: Optional[torch.Tensor] = None) -> None:
        """Finalize control-step forces, contact states, air/contact times, and edge triggers."""
        if not self.enabled:
            return
        mean_f = self._accum_force_t / float(self.decimation)
        last_f = self._last_substep_force_t
        peak_n = self._peak_substep_norm_t

        if valid_mask is not None:
            v3 = valid_mask.unsqueeze(-1).unsqueeze(-1)
            v2 = valid_mask.unsqueeze(-1)
            mean_f = torch.where(v3, mean_f, torch.zeros_like(mean_f))
            last_f = torch.where(v3, last_f, torch.zeros_like(last_f))
            peak_n = torch.where(v2, peak_n, torch.zeros_like(peak_n))

        self.mean_force_w.copy_(mean_f)
        self.last_force_w.copy_(last_f)
        self.peak_force_norm.copy_(peak_n)

        if self.cfg.force_aggregation == "last":
            self.net_force_w.copy_(last_f)
            fnorm = torch.linalg.vector_norm(last_f, dim=-1)
        elif self.cfg.force_aggregation == "max":
            self.net_force_w.copy_(mean_f)
            fnorm = peak_n
        else:
            self.net_force_w.copy_(mean_f)
            fnorm = torch.linalg.vector_norm(mean_f, dim=-1)
        self.force_norm.copy_(fnorm)

        if self.history_length > 1:
            self.force_history = torch.roll(self.force_history, shifts=1, dims=1)
        self.force_history[:, 0].copy_(self.net_force_w)

        prev_c = self.in_contact
        enter = fnorm >= self.enter_threshold
        stay = prev_c & (fnorm > self.exit_threshold)
        new_c = enter | stay

        first_c = new_c & (~prev_c)
        first_a = (~new_c) & prev_c

        new_last_air = torch.where(first_c, self.air_time, self.last_air_time)
        new_last_con = torch.where(first_a, self.contact_time, self.last_contact_time)
        new_air = torch.where(new_c, torch.zeros_like(self.air_time), self.air_time + float(dt))
        new_con = torch.where(new_c, self.contact_time + float(dt), torch.zeros_like(self.contact_time))

        if valid_mask is not None:
            v2 = valid_mask.unsqueeze(-1)
            self.first_contact.copy_(first_c & v2)
            self.first_air.copy_(first_a & v2)
            self.last_air_time.copy_(torch.where(v2, new_last_air, self.last_air_time))
            self.last_contact_time.copy_(torch.where(v2, new_last_con, self.last_contact_time))
            self.air_time.copy_(torch.where(v2, new_air, self.air_time))
            self.contact_time.copy_(torch.where(v2, new_con, self.contact_time))
            self.in_contact.copy_(torch.where(v2, new_c, prev_c))
        else:
            self.first_contact.copy_(first_c)
            self.first_air.copy_(first_a)
            self.last_air_time.copy_(new_last_air)
            self.last_contact_time.copy_(new_last_con)
            self.air_time.copy_(new_air)
            self.contact_time.copy_(new_con)
            self.in_contact.copy_(new_c)

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor) -> None:
        if not self.enabled or env_ids.numel() == 0:
            return
        self._accum_force_t[env_ids] = 0.0
        self._last_substep_force_t[env_ids] = 0.0
        self._peak_substep_norm_t[env_ids] = 0.0
        self.net_force_w[env_ids] = 0.0
        self.mean_force_w[env_ids] = 0.0
        self.last_force_w[env_ids] = 0.0
        self.peak_force_norm[env_ids] = 0.0
        self.force_norm[env_ids] = 0.0
        self.in_contact[env_ids] = False
        self.air_time[env_ids] = 0.0
        self.last_air_time[env_ids] = 0.0
        self.contact_time[env_ids] = 0.0
        self.last_contact_time[env_ids] = 0.0
        self.first_contact[env_ids] = False
        self.first_air[env_ids] = False
        self.force_history[env_ids] = 0.0

    @torch.no_grad()
    def reset_masked(self, done_mask: torch.Tensor) -> None:
        """Branchless GPU masked reset (zero host sync)."""
        if not self.enabled:
            return
        m2 = done_mask.unsqueeze(-1)
        m3 = m2.unsqueeze(-1)
        m4 = m3.unsqueeze(-1)
        self._accum_force_t.masked_fill_(m3, 0.0)
        self._last_substep_force_t.masked_fill_(m3, 0.0)
        self._peak_substep_norm_t.masked_fill_(m2, 0.0)
        self.net_force_w.masked_fill_(m3, 0.0)
        self.mean_force_w.masked_fill_(m3, 0.0)
        self.last_force_w.masked_fill_(m3, 0.0)
        self.peak_force_norm.masked_fill_(m2, 0.0)
        self.force_norm.masked_fill_(m2, 0.0)
        self.in_contact.masked_fill_(m2, False)
        self.air_time.masked_fill_(m2, 0.0)
        self.last_air_time.masked_fill_(m2, 0.0)
        self.contact_time.masked_fill_(m2, 0.0)
        self.last_contact_time.masked_fill_(m2, 0.0)
        self.first_contact.masked_fill_(m2, False)
        self.first_air.masked_fill_(m2, False)
        self.force_history.masked_fill_(m4, 0.0)

    def body_ids(self, pattern_or_names: Union[str, Sequence[str]]) -> torch.Tensor:
        """Resolve regex pattern or explicit body name list to a cached GPU tensor of body IDs."""
        if isinstance(pattern_or_names, str):
            key = f"re:{pattern_or_names}"
            if key not in self._body_id_cache:
                rx = re.compile(pattern_or_names)
                ids = [i for i, nm in enumerate(self.body_names) if i > 0 and rx.search(nm)]
                self._body_id_cache[key] = torch.tensor(ids, dtype=torch.long, device=self.device)
            return self._body_id_cache[key]
        key = "list:" + "|".join(pattern_or_names)
        if key not in self._body_id_cache:
            ids = [self.body_names.index(nm) for nm in pattern_or_names if nm in self.body_names]
            self._body_id_cache[key] = torch.tensor(ids, dtype=torch.long, device=self.device)
        return self._body_id_cache[key]

    def view(self, body_selector: Union[torch.Tensor, str, Sequence[str]]) -> ContactSensorView:
        """Return a zero-copy `ContactSensorView` restricted to matching bodies."""
        if isinstance(body_selector, torch.Tensor):
            bids = body_selector.to(device=self.device, dtype=torch.long)
        else:
            bids = self.body_ids(body_selector)
        return ContactSensorView(self, bids)


# ---------------------------------------------------------------------------
# Ready-to-use Manager API term factories (Reward / Observation)
# ---------------------------------------------------------------------------
def feet_air_time_reward_fn(
    threshold: float = 0.25,
    cmd_threshold: float = 0.10,
) -> Callable[[Any], torch.Tensor]:
    """Standard legged-locomotion feet air-time reward using `env.foot_last_air_time` & `foot_first_contact`."""

    def _fn(env: Any) -> torch.Tensor:
        if env.foot_body_ids.numel() == 0:
            return env._zeros_n
        rew = ((env.foot_last_air_time - float(threshold)) * env.foot_first_contact.float()).sum(dim=-1)
        if getattr(env, "command_manager", None) is not None and env.commands.shape[-1] >= 2:
            moving = (torch.linalg.vector_norm(env.commands[:, :2], dim=-1) > float(cmd_threshold)).float()
            rew = rew * moving
        return rew

    return _fn


def undesired_contacts_penalty_fn(
    body_regex: str,
    threshold: float = 1.0,
) -> Callable[[Any], torch.Tensor]:
    """Count (negative) bodies matching `body_regex` whose peak contact force exceeds `threshold` (N)."""

    def _fn(env: Any) -> torch.Tensor:
        bids = env.contact_sensor.body_ids(body_regex)
        if bids.numel() == 0:
            return env._zeros_n
        exceeded = (env.contact_sensor.peak_force_norm[:, bids] > float(threshold)).float()
        return -exceeded.sum(dim=-1)

    return _fn


def foot_contact_forces_obs_fn(scale: float = 0.01) -> Callable[[Any], torch.Tensor]:
    """Flattened world-frame foot contact forces `[N, num_feet * 3]` for asymmetric critic/policy obs."""

    def _fn(env: Any) -> torch.Tensor:
        if env.foot_body_ids.numel() == 0:
            return torch.zeros((env.num_envs, 1), dtype=torch.float32, device=env.device)
        return (env.foot_contact_forces_w.reshape(env.num_envs, -1)) * float(scale)

    return _fn
