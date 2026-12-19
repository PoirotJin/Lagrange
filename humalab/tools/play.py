"""Headless Policy Playback, Offline MP4 Renderer & Quantitative Humanoid Diagnostics (Lagrange v1.4).

v1.4 Fixes:
  - Correctly maps global ``env_idx`` across ``HumaLabBucketedEnv`` via ``map_global_env_idx`` (P1-41).
  - Computes per-episode survival (episode 0 length up to first termination/truncation) without mixing
    cross-reset teleports or post-reset states into distance, CoT, or tracking RMSE (P1-40).
  - Excludes Tier-1/Tier-2 prop body masses from robot mechanical Cost of Transport (CoT).
  - Queries exact terrain height at each foot's XY coordinates for grounded foot-slip detection.
  - Guarantees ``renderer.close()`` in ``finally`` and records actual encoded ``video_fps`` (P2-54).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import mujoco
import numpy as np
import torch


@dataclass
class RolloutDiagnostics:
    task_name: str
    num_steps: int
    fps: int
    video_fps: int
    mean_step_reward: float
    total_return: float
    first_episode_return: float
    alive_steps: int
    completed_episodes: int
    vel_tracking_rmse: Optional[float]
    dof_tracking_rmse: Optional[float]
    mean_foot_slip_mps: Optional[float]
    cost_of_transport: Optional[float]
    contact_drop_rate: float
    video_path: Optional[str]


def _setup_tracking_camera(
    mjm: mujoco.MjModel,
    target_pos: np.ndarray,
    distance: float = 3.0,
    elevation: float = -18.0,
    azimuth: float = 135.0,
) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = target_pos
    cam.distance = distance
    cam.elevation = elevation
    cam.azimuth = azimuth
    return cam


def _robot_only_mass(mjm: mujoco.MjModel) -> float:
    """Sum body masses excluding worldbody (0) and injected Tier-1/Tier-2 props (P1-40)."""
    total = 0.0
    for bid in range(1, mjm.nbody):
        bname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith(("tier1_", "tier2_", "cart_", "stair_")):
            continue
        total += float(mjm.body_mass[bid])
    return total


@torch.no_grad()
def render_and_evaluate(
    env: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    task_name: str = "humalab_eval",
    num_steps: int = 250,
    env_idx: int = 0,
    video_path: Optional[str | Path] = None,
    width: int = 640,
    height: int = 480,
    camera_distance: float = 3.0,
    render_stride: int = 1,
) -> RolloutDiagnostics:
    """Roll out ``policy_fn`` on ``env``, optionally record an MP4, and return strict per-episode diagnostics."""
    # Map global env_idx cleanly to (bucket, local_idx) for HumaLabBucketedEnv (P1-41)
    if hasattr(env, "map_global_env_idx"):
        b_idx, local_idx = env.map_global_env_idx(env_idx)
        phys_env = env.envs[b_idx]
        global_idx = env_idx if env_idx >= 0 else env.num_envs + env_idx
    elif hasattr(env, "envs"):
        phys_env = env.envs[0]
        local_idx = env_idx
        global_idx = env_idx
    else:
        phys_env = env
        local_idx = env_idx if env_idx >= 0 else env.num_envs + env_idx
        global_idx = local_idx

    mjm: mujoco.MjModel = phys_env.mjm
    d_vis = mujoco.MjData(mjm)
    rqa = int(getattr(phys_env, "root_qpos_adr", 0))

    obs, _ = env.reset()

    frames: List[np.ndarray] = []
    renderer: Optional[mujoco.Renderer] = None
    if video_path is not None:
        if "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"
        try:
            renderer = mujoco.Renderer(mjm, height=height, width=width)
        except Exception:
            os.environ["MUJOCO_GL"] = "osmesa"
            renderer = mujoco.Renderer(mjm, height=height, width=width)

    total_ret = 0.0
    first_ep_ret = 0.0
    first_ep_done = False
    alive_steps = 0
    completed_episodes = 0
    vel_sq_errs: List[float] = []
    dof_sq_errs: List[float] = []
    foot_slips: List[float] = []
    mech_work = 0.0
    total_dist = 0.0
    prev_xy: Optional[np.ndarray] = None
    robot_mass = _robot_only_mass(mjm)
    dt = float(getattr(phys_env, "dt", 0.02))
    stride = max(1, int(render_stride))
    sim_fps = max(1, int(round(1.0 / dt)))
    video_fps = max(1, int(round(sim_fps / stride)))

    try:
        for step in range(num_steps):
            act = policy_fn(obs)
            obs, rew, term, trunc, _ = env.step(act)
            step_r = float(rew[global_idx].item())
            step_term = bool(term[global_idx].item())
            step_trunc = bool(trunc[global_idx].item())
            step_done = step_term or step_trunc

            total_ret += step_r
            if not first_ep_done:
                first_ep_ret += step_r
                if not step_term:
                    alive_steps += 1
                if step_done:
                    first_ep_done = True
            if step_done:
                completed_episodes += 1
                # Explicitly break distance/kinematics continuity across episode reset (P1-40)
                prev_xy = None

            qpos_np = phys_env._qpos_t[local_idx].detach().cpu().numpy()
            qvel_np = phys_env._qvel_t[local_idx].detach().cpu().numpy()
            d_vis.qpos[:] = qpos_np
            d_vis.qvel[:] = qvel_np
            mujoco.mj_forward(mjm, d_vis)

            if phys_env.cfg.robot.floating_base and (not step_done):
                v_xy = phys_env.root_lin_vel_b[local_idx, :2].detach().cpu().numpy()
                cmd_xy = phys_env.commands[local_idx, :2].detach().cpu().numpy()
                vel_sq_errs.append(float(np.sum((v_xy - cmd_xy) ** 2)))

                if phys_env.ref_state is not None:
                    ref_q = phys_env.ref_state["dof_pos"][local_idx].detach().cpu().numpy()
                    cur_q = phys_env.joint_pos[local_idx].detach().cpu().numpy()
                    dof_sq_errs.append(float(np.mean((cur_q - ref_q) ** 2)))

                # Grounded foot slip evaluated at each foot's OWN XY terrain height (P1-40)
                if len(phys_env.meta.foot_geom_ids) > 0:
                    for gid in phys_env.meta.foot_geom_ids:
                        fx, fy, fz = float(d_vis.geom_xpos[gid, 0]), float(d_vis.geom_xpos[gid, 1]), float(d_vis.geom_xpos[gid, 2])
                        gz = float(
                            phys_env.height_scanner.sample_world_xy_exact(
                                torch.tensor([fx], device=phys_env.device),
                                torch.tensor([fy], device=phys_env.device),
                            )[0].item()
                        )
                        if fz - gz < 0.05:
                            cvel = np.zeros(6, dtype=np.float64)
                            mujoco.mj_objectVelocity(mjm, d_vis, mujoco.mjtObj.mjOBJ_GEOM, gid, cvel, 0)
                            foot_slips.append(float(np.linalg.norm(cvel[3:5])))

                tau = phys_env.actuators.last_motor_torque[local_idx].detach().cpu().numpy()
                qd = phys_env.joint_vel[local_idx].detach().cpu().numpy()
                mech_work += float(np.sum(np.abs(tau * qd))) * dt
                cur_xy = qpos_np[rqa : rqa + 2].copy()
                if prev_xy is not None:
                    total_dist += float(np.linalg.norm(cur_xy - prev_xy))
                prev_xy = cur_xy

            if renderer is not None and (step % stride == 0):
                lookat = (
                    qpos_np[rqa : rqa + 3].copy()
                    if phys_env.cfg.robot.floating_base
                    else np.array([qpos_np[0], 0.0, 0.7])
                )
                cam = _setup_tracking_camera(mjm, lookat, distance=camera_distance)
                renderer.update_scene(d_vis, camera=cam)
                frames.append(renderer.render().copy())
    finally:
        if renderer is not None:
            renderer.close()

    saved_video: Optional[str] = None
    if video_path is not None and len(frames) > 0:
        import imageio.v2 as imageio

        vp = Path(video_path)
        vp.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(vp), frames, fps=video_fps, macro_block_size=1)
        saved_video = str(vp)

    cot: Optional[float] = None
    if total_dist > 0.1 and robot_mass > 0.0:
        cot = float(mech_work / (robot_mass * 9.81 * total_dist))

    diag = RolloutDiagnostics(
        task_name=task_name,
        num_steps=num_steps,
        fps=sim_fps,
        video_fps=video_fps,
        mean_step_reward=float(total_ret / max(1, num_steps)),
        total_return=float(total_ret),
        first_episode_return=float(first_ep_ret),
        alive_steps=int(alive_steps),
        completed_episodes=int(completed_episodes),
        vel_tracking_rmse=float(np.sqrt(np.mean(vel_sq_errs))) if vel_sq_errs else None,
        dof_tracking_rmse=float(np.sqrt(np.mean(dof_sq_errs))) if dof_sq_errs else None,
        mean_foot_slip_mps=float(np.mean(foot_slips)) if foot_slips else None,
        cost_of_transport=cot,
        contact_drop_rate=float(env.drop_rate()) if hasattr(env, "drop_rate") else 0.0,
        video_path=saved_video,
    )

    if video_path is not None:
        report_path = Path(video_path).with_suffix(".diagnostics.json")
        report_path.write_text(json.dumps(asdict(diag), indent=2))

    return diag
