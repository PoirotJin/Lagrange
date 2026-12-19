"""GPU Motion Library for DeepMimic, AMP, and SuperMimic on 29-DoF Humanoids (Lagrange Core v1.4).

v1.4 Fixes:
  - Safe ``load_motion_npz`` (allow_pickle=False) + explicit ``allow_unsafe_pickle=False`` gate on ``.pkl`` (P0-18)
  - Explicit ``quat_format`` (rejects ambiguous auto-detection on ±180° yaw clips, P0-12)
  - Looping vs non-looping clip semantics: looping clips accumulate per-cycle SE(2) root XY displacement
    (zero wrap-around teleport!), non-looping clips clamp cleanly at end frame (P0-12)
  - Exact small-angle SLERP (NLERP checked on raw dot BEFORE acos) & exact 0-at-identity geodesic angle
  - Full schema validation (positive finite fps, matching frame counts, finite data, unit quat norms, DOF bijectivity)
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Batched Quaternion Helpers (wxyz convention matching MuJoCo)
# ---------------------------------------------------------------------------

def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.clamp(torch.norm(q, dim=-1, keepdim=True), min=1e-8)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., 0:1], -q[..., 1:4]], dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[..., 0:1]
    u = q[..., 1:4]
    a = v * (2.0 * qw * qw - 1.0)
    b = torch.cross(u, v, dim=-1) * qw * 2.0
    c = u * (torch.sum(u * v, dim=-1, keepdim=True) * 2.0)
    return a - b + c


def quat_slerp(q0: torch.Tensor, q1: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Batched SLERP between unit wxyz quaternions q0, q1 with alpha in [0, 1].

    Checks small-angle threshold on RAW ``|dot|`` BEFORE ``acos`` so NLERP is always reachable (P0-12).
    """
    raw_dot = torch.sum(q0 * q1, dim=-1, keepdim=True)
    q1_adj = torch.where(raw_dot < 0.0, -q1, q1)
    abs_dot = torch.abs(raw_dot)
    small = abs_dot > (1.0 - 1e-6)
    safe_dot = torch.clamp(abs_dot, 0.0, 1.0 - 1e-6)
    theta = torch.acos(safe_dot)
    sin_theta = torch.sin(theta)
    a = alpha.unsqueeze(-1) if alpha.ndim == q0.ndim - 1 else alpha
    w0 = torch.where(small, 1.0 - a, torch.sin((1.0 - a) * theta) / torch.clamp(sin_theta, min=1e-8))
    w1 = torch.where(small, a, torch.sin(a * theta) / torch.clamp(sin_theta, min=1e-8))
    return quat_normalize(w0 * q0 + w1 * q1_adj)


def quat_angle_diff(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Exact geodesic rotation error angle (rad) in [0, pi] (exact 0.0 at identical quats, smooth grad, P2-49).

    For unit quaternions with geodesic angle theta:
      ||q1 - q2|| = 2*sin(theta/4), ||q1 + q2|| = 2*cos(theta/4) => theta = 4 * atan2(||q1 - q2||, ||q1 + q2||).
    """
    q1_u = quat_normalize(q1)
    q2_u = quat_normalize(q2)
    dot = torch.sum(q1_u * q2_u, dim=-1, keepdim=True)
    q2_adj = torch.where(dot < 0.0, -q2_u, q2_u)
    diff_norm = torch.norm(q1_u - q2_adj, dim=-1)
    sum_norm = torch.norm(q1_u + q2_adj, dim=-1)
    return 4.0 * torch.atan2(diff_norm, torch.clamp(sum_norm, min=1e-8))


def _quat_to_angvel_body_np(quats_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Compute central-difference body-frame angular velocity (matching np.gradient timing & MuJoCo qvel[3:6])."""
    T = quats_wxyz.shape[0]
    if T < 2:
        return np.zeros((T, 3), dtype=np.float32)
    q = torch.tensor(quats_wxyz, dtype=torch.float32)

    def _rel_omega(qa: torch.Tensor, qb: torch.Tensor, step_dt: float) -> torch.Tensor:
        dq = quat_mul(quat_conj(qa), qb)
        dq = torch.where(dq[..., 0:1] < 0.0, -dq, dq)
        vec = dq[..., 1:4]
        vec_norm = torch.norm(vec, dim=-1, keepdim=True)
        angle = 2.0 * torch.atan2(vec_norm, dq[..., 0:1])
        axis = vec / torch.clamp(vec_norm, min=1e-8)
        return (angle / step_dt) * axis

    omega = torch.zeros((T, 3), dtype=torch.float32)
    omega[0] = _rel_omega(q[0], q[1], dt)
    omega[-1] = _rel_omega(q[-2], q[-1], dt)
    if T > 2:
        omega[1:-1] = _rel_omega(q[:-2], q[2:], 2.0 * dt)
    return omega.numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Motion Clip & Loaders
# ---------------------------------------------------------------------------

@dataclass
class MotionClip:
    """Single retargeted humanoid reference motion clip (MuJoCo wxyz convention)."""

    name: str
    fps: float
    root_pos: np.ndarray         # [T, 3]
    root_quat_wxyz: np.ndarray   # [T, 4]
    root_lin_vel: np.ndarray     # [T, 3] world frame
    root_ang_vel: np.ndarray     # [T, 3] body frame (MuJoCo freejoint qvel[3:6])
    dof_pos: np.ndarray          # [T, num_dof]
    dof_vel: np.ndarray          # [T, num_dof]
    looping: bool = False        # True -> cyclic clip (accumulates root XY per cycle); False -> clamps at end
    joint_names: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.fps) and self.fps > 0.0):
            raise ValueError(f"MotionClip '{self.name}' requires positive finite fps, got {self.fps}")
        T = int(self.root_pos.shape[0])
        if T < 1:
            raise ValueError(f"MotionClip '{self.name}' is empty (0 frames).")
        for fname, arr, exp_tail in (
            ("root_pos", self.root_pos, 3),
            ("root_quat_wxyz", self.root_quat_wxyz, 4),
            ("root_lin_vel", self.root_lin_vel, 3),
            ("root_ang_vel", self.root_ang_vel, 3),
            ("dof_pos", self.dof_pos, None),
            ("dof_vel", self.dof_vel, None),
        ):
            if arr.ndim != 2 or arr.shape[0] != T:
                raise ValueError(f"MotionClip '{self.name}' field '{fname}' shape {arr.shape} mismatches T={T}")
            if exp_tail is not None and arr.shape[1] != exp_tail:
                raise ValueError(f"MotionClip '{self.name}' field '{fname}' expected last dim {exp_tail}, got {arr.shape[1]}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"MotionClip '{self.name}' field '{fname}' contains non-finite values.")
        if self.dof_pos.shape[1] != self.dof_vel.shape[1]:
            raise ValueError(f"MotionClip '{self.name}' dof_pos/dof_vel dim mismatch.")
        q_norms = np.linalg.norm(self.root_quat_wxyz, axis=-1)
        if np.any(q_norms < 1e-4):
            raise ValueError(f"MotionClip '{self.name}' contains zero-norm root quaternion(s).")

    @property
    def num_frames(self) -> int:
        return int(self.root_pos.shape[0])

    @property
    def duration_s(self) -> float:
        return float(max(0, self.num_frames - 1) / self.fps)


def _build_clip_from_arrays(
    name: str,
    fps: float,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    dof_pos: np.ndarray,
    quat_format: str = "xyzw",
    max_frames: Optional[int] = None,
    zero_xy_origin: bool = True,
    target_num_dof: Optional[int] = None,
    looping: bool = False,
    clip_joint_names: Optional[Sequence[str]] = None,
    target_joint_names: Optional[Sequence[str]] = None,
) -> MotionClip:
    if not (math.isfinite(fps) and fps > 0.0):
        raise ValueError(f"Invalid fps={fps} in clip '{name}'")
    dt = 1.0 / fps
    root_pos = np.asarray(root_pos, dtype=np.float32).copy()
    root_rot = np.asarray(root_rot, dtype=np.float32).copy()
    dof_pos = np.asarray(dof_pos, dtype=np.float32).copy()

    if not (root_pos.shape[0] == root_rot.shape[0] == dof_pos.shape[0]) or root_pos.shape[0] == 0:
        raise ValueError(
            f"Clip '{name}' frame length mismatch or empty: "
            f"root_pos={root_pos.shape}, root_rot={root_rot.shape}, dof_pos={dof_pos.shape}"
        )

    if max_frames is not None and root_pos.shape[0] > max_frames:
        root_pos = root_pos[:max_frames]
        root_rot = root_rot[:max_frames]
        dof_pos = dof_pos[:max_frames]

    # Bijective joint-name reordering when names are available (N30)
    out_jnames: Optional[Tuple[str, ...]] = tuple(clip_joint_names) if clip_joint_names is not None else None
    if target_joint_names is not None:
        if clip_joint_names is None:
            raise ValueError(f"Clip '{name}' has no joint_names metadata to map to target_joint_names.")
        name_to_idx = {jn: idx for idx, jn in enumerate(clip_joint_names)}
        missing = [jn for jn in target_joint_names if jn not in name_to_idx]
        if missing:
            raise ValueError(f"Clip '{name}' missing target joints: {missing}")
        perm = [name_to_idx[jn] for jn in target_joint_names]
        dof_pos = dof_pos[:, perm]
        out_jnames = tuple(target_joint_names)
    elif target_num_dof is not None and dof_pos.shape[1] != target_num_dof:
        if dof_pos.shape[1] < target_num_dof:
            raise ValueError(
                f"Clip '{name}' has only {dof_pos.shape[1]} DoFs, fewer than target_num_dof={target_num_dof}."
            )
        dof_pos = dof_pos[:, :target_num_dof]

    fmt = quat_format.lower()
    if fmt == "xyzw":
        is_xyzw = True
    elif fmt == "wxyz":
        is_xyzw = False
    else:
        raise ValueError(
            f"Explicit quat_format ('xyzw' or 'wxyz') is required to avoid ±180° yaw ambiguity (P0-12); got '{quat_format}'."
        )

    root_quat = np.concatenate([root_rot[:, 3:4], root_rot[:, 0:3]], axis=-1) if is_xyzw else root_rot
    q_norms = np.linalg.norm(root_quat, axis=-1, keepdims=True)
    if np.any(q_norms < 1e-4) or not np.all(np.isfinite(root_quat)):
        raise ValueError(f"Clip '{name}' contains zero-norm or non-finite quaternions.")
    root_quat = root_quat / q_norms
    for t in range(1, root_quat.shape[0]):
        if np.dot(root_quat[t - 1], root_quat[t]) < 0.0:
            root_quat[t] = -root_quat[t]

    if zero_xy_origin:
        root_pos[:, 0] -= root_pos[0, 0]
        root_pos[:, 1] -= root_pos[0, 1]

    if root_pos.shape[0] >= 2:
        root_lin_vel = np.gradient(root_pos, dt, axis=0).astype(np.float32)
        dof_vel = np.gradient(dof_pos, dt, axis=0).astype(np.float32)
    else:
        root_lin_vel = np.zeros_like(root_pos)
        dof_vel = np.zeros_like(dof_pos)
    root_ang_vel = _quat_to_angvel_body_np(root_quat, dt)

    return MotionClip(
        name=name,
        fps=fps,
        root_pos=root_pos,
        root_quat_wxyz=root_quat.astype(np.float32),
        root_lin_vel=root_lin_vel,
        root_ang_vel=root_ang_vel,
        dof_pos=dof_pos,
        dof_vel=dof_vel,
        looping=looping,
        joint_names=out_jnames,
    )


def load_motion_npz(
    npz_path: str | Path,
    quat_format: str = "xyzw",
    max_frames: Optional[int] = None,
    zero_xy_origin: bool = True,
    target_num_dof: Optional[int] = None,
    looping: bool = False,
    target_joint_names: Optional[Sequence[str]] = None,
) -> MotionClip:
    """Safe pickle-free loader for ``.npz`` motion clips (allow_pickle=False, P0-18)."""
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as data:
        fps = float(data["fps"].item()) if "fps" in data else 30.0
        jnames = [str(x) for x in data["joint_names"].tolist()] if "joint_names" in data else None
        return _build_clip_from_arrays(
            name=p.stem,
            fps=fps,
            root_pos=data["root_pos"],
            root_rot=data["root_rot"],
            dof_pos=data["dof_pos"],
            quat_format=quat_format,
            max_frames=max_frames,
            zero_xy_origin=zero_xy_origin,
            target_num_dof=target_num_dof,
            looping=looping,
            clip_joint_names=jnames,
            target_joint_names=target_joint_names,
        )


def load_amass_g1_pkl(
    pkl_path: str | Path,
    max_frames: Optional[int] = None,
    quat_format: str = "xyzw",
    zero_xy_origin: bool = True,
    target_num_dof: Optional[int] = None,
    looping: bool = False,
    target_joint_names: Optional[Sequence[str]] = None,
    allow_unsafe_pickle: bool = False,
) -> MotionClip:
    """Load a retargeted AMASS_g1 ``.pkl`` clip into a MotionClip.

    Requires explicit ``allow_unsafe_pickle=True`` for trusted local pickle files (P0-18);
    prefer ``load_motion_npz`` for untrusted external motion datasets.
    """
    if not allow_unsafe_pickle:
        raise ValueError(
            "Refusing to unpickle untrusted .pkl file by default (P0-18). "
            "Convert to .npz and use load_motion_npz(), or pass allow_unsafe_pickle=True for trusted local files."
        )
    p = Path(pkl_path)
    with open(p, "rb") as f:
        data = pickle.load(f)

    fps = float(data.get("fps", 30.0))
    jnames = data.get("joint_names", None)
    return _build_clip_from_arrays(
        name=p.stem,
        fps=fps,
        root_pos=data["root_pos"],
        root_rot=data["root_rot"],
        dof_pos=data["dof_pos"],
        quat_format=quat_format,
        max_frames=max_frames,
        zero_xy_origin=zero_xy_origin,
        target_num_dof=target_num_dof,
        looping=looping,
        clip_joint_names=jnames,
        target_joint_names=target_joint_names,
    )


def make_procedural_walk_clip(
    num_dof: int = 29,
    duration_s: float = 4.0,
    fps: float = 50.0,
    forward_speed: float = 0.8,
    root_height: float = 0.76,
    looping: bool = True,
) -> MotionClip:
    """Generate a smooth cyclic bipedal walking MotionClip for offline testing & CI."""
    T = int(round(duration_s * fps)) + 1
    ts = np.linspace(0.0, duration_s, T, dtype=np.float32)
    dt = 1.0 / fps
    phase = 2.0 * math.pi * 1.25 * ts  # 1.25 Hz gait cycle (integer 5 cycles in 4.0s)

    root_pos = np.zeros((T, 3), dtype=np.float32)
    root_pos[:, 0] = forward_speed * ts
    root_pos[:, 2] = root_height + 0.025 * np.sin(2.0 * phase)

    root_quat = np.zeros((T, 4), dtype=np.float32)
    root_quat[:, 0] = 1.0  # Identity upright

    dof_pos = np.zeros((T, num_dof), dtype=np.float32)
    if num_dof >= 12:
        dof_pos[:, 0] = -0.312 + 0.30 * np.sin(phase)
        dof_pos[:, 3] = 0.669 + 0.30 * np.maximum(0.0, -np.sin(phase))
        dof_pos[:, 4] = -0.363 - 0.15 * np.sin(phase)
        dof_pos[:, 6] = -0.312 - 0.30 * np.sin(phase)
        dof_pos[:, 9] = 0.669 + 0.30 * np.maximum(0.0, np.sin(phase))
        dof_pos[:, 10] = -0.363 + 0.15 * np.sin(phase)
    if num_dof >= 29:
        dof_pos[:, 15] = 0.2 - 0.25 * np.sin(phase)
        dof_pos[:, 16] = 0.2
        dof_pos[:, 18] = 0.6
        dof_pos[:, 22] = 0.2 + 0.25 * np.sin(phase)
        dof_pos[:, 23] = -0.2
        dof_pos[:, 25] = 0.6

    root_lin_vel = np.gradient(root_pos, dt, axis=0).astype(np.float32)
    dof_vel = np.gradient(dof_pos, dt, axis=0).astype(np.float32)
    root_ang_vel = np.zeros((T, 3), dtype=np.float32)

    return MotionClip(
        name="procedural_walk",
        fps=fps,
        root_pos=root_pos,
        root_quat_wxyz=root_quat,
        root_lin_vel=root_lin_vel,
        root_ang_vel=root_ang_vel,
        dof_pos=dof_pos,
        dof_vel=dof_vel,
        looping=looping,
    )


# ---------------------------------------------------------------------------
# Vectorized GPU Motion Library
# ---------------------------------------------------------------------------

class GPUMotionLibrary:
    """Packs multiple MotionClips into contiguous GPU tensors for O(1) RSI & DeepMimic/AMP queries."""

    def __init__(self, clips: Sequence[MotionClip], device: torch.device | str = "cpu") -> None:
        if len(clips) == 0:
            raise ValueError("GPUMotionLibrary requires at least one MotionClip.")
        self.device = torch.device(device)
        self.num_clips = len(clips)
        self.clip_names = [c.name for c in clips]
        self.num_dof = int(clips[0].dof_pos.shape[1])

        starts: List[int] = []
        lengths: List[int] = []
        fps_list: List[float] = []
        durations: List[float] = []
        looping_flags: List[bool] = []
        delta_xy_list: List[np.ndarray] = []
        offset = 0
        for c in clips:
            if int(c.dof_pos.shape[1]) != self.num_dof:
                raise ValueError(
                    f"Clip '{c.name}' has {c.dof_pos.shape[1]} DoFs, expected {self.num_dof} matching clip[0]."
                )
            starts.append(offset)
            lengths.append(c.num_frames)
            fps_list.append(c.fps)
            durations.append(c.duration_s)
            looping_flags.append(bool(c.looping))
            delta_xy_list.append((c.root_pos[-1, :2] - c.root_pos[0, :2]).astype(np.float32))
            offset += c.num_frames

        self.clip_starts = torch.tensor(starts, dtype=torch.long, device=self.device)
        self.clip_lengths = torch.tensor(lengths, dtype=torch.long, device=self.device)
        self.clip_fps = torch.tensor(fps_list, dtype=torch.float32, device=self.device)
        self.clip_durations = torch.tensor(durations, dtype=torch.float32, device=self.device)
        self.clip_looping = torch.tensor(looping_flags, dtype=torch.bool, device=self.device)
        self.clip_root_delta_xy = torch.tensor(np.stack(delta_xy_list, axis=0), dtype=torch.float32, device=self.device)

        self.root_pos = torch.tensor(np.concatenate([c.root_pos for c in clips], axis=0), device=self.device)
        self.root_quat = torch.tensor(np.concatenate([c.root_quat_wxyz for c in clips], axis=0), device=self.device)
        self.root_lin_vel = torch.tensor(np.concatenate([c.root_lin_vel for c in clips], axis=0), device=self.device)
        self.root_ang_vel = torch.tensor(np.concatenate([c.root_ang_vel for c in clips], axis=0), device=self.device)
        self.dof_pos = torch.tensor(np.concatenate([c.dof_pos for c in clips], axis=0), device=self.device)
        self.dof_vel = torch.tensor(np.concatenate([c.dof_vel for c in clips], axis=0), device=self.device)

        # Sampling weights proportional to clip duration
        w = self.clip_durations.clamp(min=0.1)
        self.clip_probs = w / w.sum()

    def sample_motions_and_times(
        self,
        batch_size: int,
        truncate_margin_s: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample (motion_ids, times) uniformly for Reference State Initialization (RSI)."""
        motion_ids = torch.multinomial(self.clip_probs, batch_size, replacement=True)
        max_t = torch.clamp(self.clip_durations[motion_ids] - truncate_margin_s, min=0.0)
        times = torch.rand(batch_size, device=self.device) * max_t
        return motion_ids, times

    def query(
        self,
        motion_ids: torch.Tensor,
        times: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Interpolate reference motion states at arbitrary continuous times on GPU.

        Looping clips accumulate per-cycle root XY displacement (zero wrap teleport);
        non-looping clips clamp cleanly at the clip duration (P0-12).
        """
        mids = motion_ids.to(self.device)
        ts = times.to(self.device)
        durations = self.clip_durations[mids].clamp(min=1e-5)
        is_loop = self.clip_looping[mids]

        num_cycles = torch.where(is_loop, torch.floor(ts / durations), torch.zeros_like(ts))
        t_loop = ts - num_cycles * durations
        t_clamp = torch.clamp(ts, torch.zeros_like(durations), durations)
        t_eff = torch.where(is_loop, t_loop, t_clamp)

        fps = self.clip_fps[mids]
        f_float = t_eff * fps
        f0 = torch.floor(f_float).long()
        max_f = self.clip_lengths[mids] - 1
        zero_f = torch.zeros_like(max_f)
        f0 = torch.clamp(f0, min=zero_f, max=max_f)
        f1 = torch.clamp(f0 + 1, min=zero_f, max=max_f)
        alpha = (f_float - f0.float()).clamp(0.0, 1.0)

        base = self.clip_starts[mids]
        i0 = base + f0
        i1 = base + f1
        a = alpha.unsqueeze(-1)

        r_pos = (1.0 - a) * self.root_pos[i0] + a * self.root_pos[i1]
        if is_loop.any():
            r_pos = r_pos.clone()
            r_pos[:, 0:2] = r_pos[:, 0:2] + num_cycles.unsqueeze(-1) * self.clip_root_delta_xy[mids]

        r_quat = quat_slerp(self.root_quat[i0], self.root_quat[i1], alpha)
        r_lin = (1.0 - a) * self.root_lin_vel[i0] + a * self.root_lin_vel[i1]
        r_ang = (1.0 - a) * self.root_ang_vel[i0] + a * self.root_ang_vel[i1]
        d_pos = (1.0 - a) * self.dof_pos[i0] + a * self.dof_pos[i1]
        d_vel = (1.0 - a) * self.dof_vel[i0] + a * self.dof_vel[i1]

        return {
            "root_pos": r_pos,
            "root_quat": r_quat,
            "root_lin_vel": r_lin,
            "root_ang_vel": r_ang,
            "dof_pos": d_pos,
            "dof_vel": d_vel,
            "phase": (t_eff / durations).unsqueeze(-1),
        }

    def sample_amp_transitions(self, batch_size: int, dt: float) -> torch.Tensor:
        """Sample expert AMP state-transition pairs ``[batch, 2 * amp_dim]`` strictly from clips longer than dt."""
        eligible = self.clip_durations > (dt + 1e-4)
        if not bool(eligible.any().item()):
            raise ValueError(f"No clips in GPUMotionLibrary have duration > dt={dt} for AMP transitions (P2-49).")
        weights = torch.where(eligible, self.clip_durations, torch.zeros_like(self.clip_durations))
        probs = weights / weights.sum()
        mids = torch.multinomial(probs, batch_size, replacement=True)
        max_t = torch.clamp(self.clip_durations[mids] - dt - 1e-4, min=0.0)
        ts = torch.rand(batch_size, device=self.device) * max_t

        s0 = self.query(mids, ts)
        s1 = self.query(mids, ts + dt)
        o0 = extract_amp_obs(
            s0["root_pos"], s0["root_quat"], s0["root_lin_vel"], s0["root_ang_vel"], s0["dof_pos"], s0["dof_vel"]
        )
        o1 = extract_amp_obs(
            s1["root_pos"], s1["root_quat"], s1["root_lin_vel"], s1["root_ang_vel"], s1["dof_pos"], s1["dof_vel"]
        )
        return torch.cat([o0, o1], dim=-1)


def extract_amp_obs(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    root_lin_vel_world: torch.Tensor,
    root_ang_vel_body: torch.Tensor,
    dof_pos: torch.Tensor,
    dof_vel: torch.Tensor,
) -> torch.Tensor:
    """Compact heading-invariant AMP style feature vector:
    ``[root_z (1), projected_gravity (3), base_lin_vel_local (3), base_ang_vel_local (3), dof_pos (D), dof_vel (D)]``.
    """
    grav = torch.zeros_like(root_pos)
    grav[..., 2] = -1.0
    proj_grav = quat_rotate_inverse(root_quat, grav)
    lin_local = quat_rotate_inverse(root_quat, root_lin_vel_world)
    return torch.cat(
        [
            root_pos[..., 2:3],
            proj_grav,
            lin_local,
            root_ang_vel_body,
            dof_pos,
            dof_vel * 0.1,
        ],
        dim=-1,
    )
