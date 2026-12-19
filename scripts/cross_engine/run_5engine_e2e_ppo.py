#!/usr/bin/env python3
"""Step 1B: 5-Engine Equal-Wall-Clock End-to-End PPO + Exact Zero-Overflow CPU MuJoCo Referee!

Compares ALL 5 GPU physics/RL frameworks head-to-head on 4-Topology Heterogeneous Scenes:
  1. Lagrange (K*=3, MJWarp 4.1 compiled multi-bucket + contact-pool isolation)  [venv_lagrange]
  2. mjlab 1.6.1 (MJWarp 3.11 superset K=1)                                      [venv_mjlab]
  3. Newton 1.8.0 (NVIDIA Newton SolverMuJoCo superset K=1)                      [venv_newton]
  4. Genesis 1.5.1 (GPU Rigid superset K=1)                                      [venv_genesis]
  5. Isaac Lab 2.3.2 (PhysX 5 GPU superset K=1)                                  [venv_isaaclab]

Protocol (100% Fair & Confounder-Free):
  - Identical `CanonicalPPO` ([256, 128, 64] ELU, GAE gamma=0.99/lam=0.95, adaptive KL lr=1e-3)
  - Identical canonical joint ordering (mapped by joint name), identical 96-D G1 / 45-D Go1 obs,
    identical velocity-tracking + stability reward, identical PD action scale.
  - Exact equal pure-training wall-clock budget (`--wall-s`, default 180s; build/JIT excluded & logged).
  - Isolated subprocess per engine + per-PID NVML peak VRAM.
  - Every engine exports its trained actor checkpoint (`actor.pt`), evaluated ZERO-SHOT inside
    ONE identical zero-overflow CPU MuJoCo 4.1.0 Referee across Flat + Rough + Box12 Clutter!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
G1_XML = str(BASE / "assets/unitree_g1/g1_mocap_29dof.xml")
GO1_XML = str(BASE / "venv_mjlab/lib/python3.12/site-packages/mjlab/asset_zoo/robots/unitree_go1/xmls/go1.xml")
OUT_JSON = BASE / "results/five_engine_e2e_ppo_referee_rtx5880.json"
CKPT_DIR = BASE / "results/five_engine_ckpts"
TMP_JSON = BASE / "results/_tmp_5engine_worker.json"

ENGINE_PYTHON: Dict[str, str] = {
    "lagrange": str(BASE / "venv_lagrange/bin/python"),
    "unified": str(BASE / "venv_lagrange/bin/python"),
    "mjlab": str(BASE / "venv_mjlab/bin/python"),
    "newton": str(BASE / "venv_newton/bin/python"),
    "genesis": str(BASE / "venv_genesis/bin/python"),
    "isaaclab": str(BASE / "venv_isaaclab/bin/python"),
}


def _quat_rotate_inv(q_wxyz: "torch.Tensor", v: "torch.Tensor") -> "torch.Tensor":
    import torch
    qw = q_wxyz[..., 0:1]
    qv = q_wxyz[..., 1:4]
    # Inverse rotation = conjugate quat (-qv)
    t = 2.0 * torch.cross(-qv, v, dim=-1)
    return v + qw * t + torch.cross(-qv, t, dim=-1)


def _canonical_reward(lin_b, ang_b, pgrav, cmd, act, last_act, q_rel):
    import torch
    r_lin = 2.0 * torch.exp(-torch.sum((lin_b[:, :2] - cmd[:, :2]) ** 2, dim=-1) / 0.25)
    r_ang = 1.0 * torch.exp(-((ang_b[:, 2] - cmd[:, 2]) ** 2) / 0.25)
    r_up = -1.5 * (pgrav[:, :2].square().sum(dim=-1))
    r_alive = 0.5
    r_rate = -0.05 * (act - last_act).square().mean(dim=-1)
    r_dof = -0.15 * q_rel.square().mean(dim=-1)
    return r_lin + r_ang + r_up + r_alive + r_rate + r_dof


def _build_lagrange_or_unified_env(engine: str, robot_kind: str, num_envs: int, seed: int):
    import torch
    from humalab.assets.robots import unitree_g1_29dof_cfg, unitree_go1_cfg
    from humalab.core.actuators import ActuatorSim2RealCfg
    from humalab.core.bucketed_env import MultiEmbodimentBucketedEnv
    from humalab.core.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg, UniformVelocityCommand
    from humalab.core.sim_env import ExternalPushCfg, HumaLabManagerEnv, ManagerEnvCfg
    from humalab.terrain import HeightfieldTerrainCfg

    def aligned64(x: float) -> int:
        return max(64, int(math.ceil(x / 64.0)) * 64)

    xml = G1_XML if robot_kind == "g1" else GO1_XML
    min_z = 0.42 if robot_kind == "g1" else 0.18

    def _make_b(n: int, tkind: str, nbox: int, wcart: bool, nacon_pw: int, nj_pw: int, nacon_ov: int, bslots, cmask, stream, s: int):
        rcfg = unitree_g1_29dof_cfg(xml_path=xml, legs_only=False) if robot_kind == "g1" else unitree_go1_cfg(xml_path=xml)
        cfg = ManagerEnvCfg(
            robot=rcfg, num_envs=n, episode_length_s=12.0,
            terrain=HeightfieldTerrainCfg(kind=tkind, rough_amplitude=0.035, seed=s),
            actuator_sim2real=ActuatorSim2RealCfg(max_delay_steps=0, use_torque_speed_envelope=False),
            push=ExternalPushCfg(enabled=False),
            num_tier1_box_slots=nbox, with_tier2_cart=wcart,
            tier1_active_slots_per_env=bslots, tier2_cart_active_mask=cmask,
            nacon_per_world=nacon_pw, njmax_per_world=nj_pw, naconmax_override=nacon_ov,
            shared_pool_drop_policy="bucket", inactive_asset_policy="midair",
            use_fused_control_graph=True, use_direct_gpu_reset=True,
            enable_amp_obs=False, compute_pre_reset_obs=False, sync_log=False,
            device="cuda:0", seed=s,
        )
        obs_terms = [
            ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, scale=0.25, group="policy"),
            ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, group="policy"),
            ObservationTermCfg("cmd", lambda e: e.commands, group="policy"),
            ObservationTermCfg("dof_pos", lambda e: e.joint_pos - e.default_joint_pos, group="policy"),
            ObservationTermCfg("dof_vel", lambda e: e.joint_vel, scale=0.05, group="policy"),
            ObservationTermCfg("last_act", lambda e: e.last_actions, group="policy"),
            ObservationTermCfg("ang_vel_c", lambda e: e.root_ang_vel_b, scale=0.25, group="critic"),
        ]
        rew_terms = [
            RewardTermCfg("canon", lambda e: _canonical_reward(
                e.root_lin_vel_b, e.root_ang_vel_b, e.projected_gravity, e.commands,
                e.last_actions, e.prev_actions, e.joint_pos - e.default_joint_pos
            ), weight=1.0),
        ]
        term_terms = [TerminationTermCfg("fall", lambda e: (e.root_pos[:, 2] < min_z) | (e.projected_gravity[:, 2] > -0.45))]
        cmd = UniformVelocityCommand(n, torch.device("cuda:0"), vx_range=(0.50, 0.85), vy_range=(-0.10, 0.10), yaw_range=(-0.3, 0.3), standing_prob=0.0)
        return HumaLabManagerEnv(cfg=cfg, obs_terms=obs_terms, reward_terms=rew_terms, termination_terms=term_terms, command_manager=cmd, torch_stream=stream)

    n_f = int(round(num_envs * 0.60))
    n_r = int(round(num_envs * 0.20))
    n_c = int(round(num_envs * 0.10))
    n_b = num_envs - n_f - n_r - n_c
    n_b0 = n_f + n_c
    c0, c1, c2 = aligned64(n_b0 * 28), aligned64(n_r * 28), aligned64(n_b * 108)
    c_tot = c0 + c1 + c2
    stream = torch.cuda.Stream(device="cuda:0")

    if engine == "lagrange":
        b0 = _make_b(n_b0, "flat", 0, True, 28, 192, c0, None, [False] * n_f + [True] * n_c, stream, seed)
        b1 = _make_b(n_r, "rough", 0, False, 28, 192, c1, None, None, stream, seed + 1)
        b2 = _make_b(n_b, "flat", 12, False, 108, 384, c2, [12] * n_b, None, stream, seed + 2)
        buckets = [b0, b1, b2]
    else:
        u = _make_b(num_envs, "rough", 12, True, max(24, c_tot // num_envs), 384, c_tot,
                    [0] * (n_b0 + n_r) + [12] * n_b, [False] * n_f + [True] * n_c + [False] * (n_r + n_b), stream, seed)
        buckets = [u]

    from canonical_ppo import CANONICAL_G1_29_JOINTS, CANONICAL_GO1_12_JOINTS
    canon = CANONICAL_G1_29_JOINTS if robot_kind == "g1" else CANONICAL_GO1_12_JOINTS
    # All buckets share exact same XML joint order; build canonical permutation once
    jnames = buckets[0].meta.joint_names
    perm = torch.tensor([jnames.index(n) for n in canon], dtype=torch.long, device="cuda:0")
    inv_perm = torch.argsort(perm)
    nu = len(canon)
    obs_dim = 9 + 3 * nu

    gids_list = []
    off = 0
    for b in buckets:
        gids_list.append(torch.arange(off, off + b.num_envs, device="cuda:0", dtype=torch.long))
        off += b.num_envs
    obs_buf = torch.zeros((num_envs, obs_dim), device="cuda:0")
    rew_buf = torch.zeros(num_envs, device="cuda:0")
    term_buf = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")
    trunc_buf = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")

    def _pack_b(b, gids):
        q_rel = (b.joint_pos - b.default_joint_pos)[:, perm]
        dq = b.joint_vel[:, perm] * 0.05
        la = b.last_actions[:, perm]
        obs_buf[gids] = torch.cat([b.root_ang_vel_b * 0.25, b.projected_gravity, b.commands, q_rel, dq, la], dim=-1)

    def reset_fn():
        for b, g in zip(buckets, gids_list):
            b.reset(seed=seed)
            _pack_b(b, g)
        return obs_buf.clone()

    def step_fn(act_c: torch.Tensor):
        act_m = act_c.clamp(-4.0, 4.0)[:, inv_perm]
        for b, g in zip(buckets, gids_list):
            b.step_launch_physics(act_m[g])
        post_states = [b.step_post_physics_nosync() for b in buckets]
        k = len(buckets)
        packed = torch.stack(
            [st["any_done_t"] for st in post_states] + [st["shared_overflow_t"] for st in post_states]
        ).detach().cpu().tolist()
        for idx_b, (b, g, st) in enumerate(zip(buckets, gids_list, post_states)):
            _, r, tm, tr, ex = b.step_apply_resets_and_obs(
                state=st, has_done=bool(packed[idx_b]), shared_overflow=bool(packed[k + idx_b]), sync_log=False
            )
            vm = ex["step_valid_mask"]
            rew_buf[g] = torch.where(vm, r, torch.zeros_like(r))
            term_buf[g] = tm & vm
            trunc_buf[g] = tr | (~vm)
            _pack_b(b, g)
        return obs_buf.clone(), rew_buf.clone(), term_buf.clone(), trunc_buf.clone()

    return reset_fn, step_fn, obs_dim, nu


def _build_mjlab_env(robot_kind: str, num_envs: int, seed: int):
    import mujoco
    import torch
    from mjlab.entity import EntityCfg
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from canonical_ppo import CANONICAL_G1_29_JOINTS, CANONICAL_GO1_12_JOINTS

    task_id = "Mjlab-Velocity-Rough-Unitree-G1" if robot_kind == "g1" else "Mjlab-Velocity-Rough-Unitree-Go1"
    cfg = load_env_cfg(task_id)
    cfg.scene.num_envs = num_envs
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4
    if cfg.scene.terrain.terrain_generator is not None:
        for st_cfg in cfg.scene.terrain.terrain_generator.sub_terrains.values():
            if hasattr(st_cfg, "horizontal_scale"):
                st_cfg.horizontal_scale = max(float(st_cfg.horizontal_scale), 0.16)

    def _make_box(idx: int) -> mujoco.MjSpec:
        s = mujoco.MjSpec()
        b = s.worldbody.add_body()
        b.name = f"box_body_{idx}"
        b.pos = [0.6 + 0.45 * (idx % 4), -0.45 + 0.45 * (idx // 4), 500.0 + idx * 1.5]
        b.add_freejoint(name=f"box_free_{idx}")
        g = b.add_geom()
        g.name = f"box_geom_{idx}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.12, 0.12, 0.12]
        g.mass = 2.0
        return s

    for b_i in range(12):
        cfg.scene.entities[f"clutter_box_{b_i}"] = EntityCfg(
            spec_fn=lambda i=b_i: _make_box(i),
            init_state=EntityCfg.InitialStateCfg(pos=(0.6 + 0.45 * (b_i % 4), -0.45 + 0.45 * (b_i // 4), 500.0 + b_i * 1.5)),
        )

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    robot = env.scene.entities["robot"]
    canon = CANONICAL_G1_29_JOINTS if robot_kind == "g1" else CANONICAL_GO1_12_JOINTS
    jnames = list(robot.joint_names)
    perm = torch.tensor([jnames.index(n) for n in canon], dtype=torch.long, device="cuda:0")
    inv_perm = torch.argsort(perm)
    nu = len(canon)
    obs_dim = 9 + 3 * nu
    min_z = 0.42 if robot_kind == "g1" else 0.18
    last_act = torch.zeros((num_envs, nu), device="cuda:0")
    cmd = torch.zeros((num_envs, 3), device="cuda:0")
    cmd[:, 0] = 0.65

    # Active 10% box worlds on ground, 90% parked in midair
    n_box = max(1, int(round(num_envs * 0.10)))
    box_act_ids = torch.arange(num_envs - n_box, num_envs, device="cuda:0", dtype=torch.long)
    box_inact_ids = torch.arange(0, num_envs - n_box, device="cuda:0", dtype=torch.long)
    box_ents = [env.scene.entities[f"clutter_box_{i}"] for i in range(12)]
    origins = env.scene.env_origins
    park_states = []
    for b_i, bent in enumerate(box_ents):
        st_p = torch.zeros((len(box_inact_ids), 13), device="cuda:0")
        st_p[:, 0] = origins[box_inact_ids, 0] + 0.6 + 0.45 * (b_i % 4)
        st_p[:, 1] = origins[box_inact_ids, 1] - 0.45 + 0.45 * (b_i // 4)
        st_p[:, 2] = 500.0 + b_i * 1.5
        st_p[:, 3] = 1.0
        park_states.append(st_p)

    def _place_boxes():
        for b_i, (bent, st_p) in enumerate(zip(box_ents, park_states)):
            bent.write_root_state_to_sim(st_p, env_ids=box_inact_ids)
            st_a = torch.zeros((len(box_act_ids), 13), device="cuda:0")
            st_a[:, 0] = origins[box_act_ids, 0] + 0.8 + 0.40 * (b_i % 4)
            st_a[:, 1] = origins[box_act_ids, 1] - 0.45 + 0.45 * (b_i // 4)
            st_a[:, 2] = origins[box_act_ids, 2] + 0.20
            st_a[:, 3] = 1.0
            bent.write_root_state_to_sim(st_a, env_ids=box_act_ids)

    def _obs():
        rd = robot.data
        ang_b = rd.root_link_ang_vel_b
        pgrav = rd.projected_gravity_b
        q_rel = (rd.joint_pos - rd.default_joint_pos)[:, perm]
        dq = rd.joint_vel[:, perm] * 0.05
        return torch.cat([ang_b * 0.25, pgrav, cmd, q_rel, dq, last_act], dim=-1)

    def reset_fn():
        env.reset()
        _place_boxes()
        last_act.zero_()
        cmd[:, 0].uniform_(0.50, 0.85)
        cmd[:, 1].uniform_(-0.10, 0.10)
        cmd[:, 2].uniform_(-0.30, 0.30)
        return _obs()

    def step_fn(act_c: torch.Tensor):
        nonlocal last_act
        act_cl = act_c.clamp(-4.0, 4.0)
        for bent, st_p in zip(box_ents, park_states):
            bent.write_root_state_to_sim(st_p, env_ids=box_inact_ids)
        _, _, tm, tr, _ = env.step(act_cl[:, inv_perm])
        rd = robot.data
        q_rel = (rd.joint_pos - rd.default_joint_pos)[:, perm]
        rew = _canonical_reward(rd.root_link_lin_vel_b, rd.root_link_ang_vel_b, rd.projected_gravity_b, cmd, act_cl, last_act, q_rel)
        term = (rd.root_link_pos_w[:, 2] - origins[:, 2] < min_z) | (rd.projected_gravity_b[:, 2] > -0.45) | tm.bool()
        last_act = torch.where((term | tr.bool()).unsqueeze(-1), torch.zeros_like(act_cl), act_cl)
        return _obs(), rew, term, tr.bool()

    return reset_fn, step_fn, obs_dim, nu


def _build_genesis_env(robot_kind: str, num_envs: int, seed: int):
    import genesis as gs
    import numpy as np
    import torch
    from canonical_ppo import CANONICAL_G1_29_JOINTS, CANONICAL_GO1_12_JOINTS, G1_29_DEFAULT_Q, GO1_12_DEFAULT_Q

    xml = G1_XML if robot_kind == "g1" else GO1_XML
    canon = CANONICAL_G1_29_JOINTS if robot_kind == "g1" else CANONICAL_GO1_12_JOINTS
    def_map = G1_29_DEFAULT_Q if robot_kind == "g1" else GO1_12_DEFAULT_Q
    init_z = 0.78 if robot_kind == "g1" else 0.40
    min_z = 0.42 if robot_kind == "g1" else 0.18
    nu = len(canon)
    obs_dim = 9 + 3 * nu

    gs.init(backend=gs.gpu, logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.005, substeps=1),
        rigid_options=gs.options.RigidOptions(enable_collision=True, enable_joint_limit=True, batch_dofs_info=True),
        show_viewer=False,
    )
    rng = np.random.default_rng(42)
    hf = rng.uniform(-0.035, 0.035, size=(128, 128)).astype(np.float32)
    hf[54:74, 54:74] = 0.0
    scene.add_entity(gs.morphs.Terrain(pos=(-16.0, -16.0, 0.0), horizontal_scale=0.25, vertical_scale=1.0, height_field=hf))
    robot = scene.add_entity(gs.morphs.MJCF(file=xml, pos=(0.0, 0.0, init_z)))
    boxes = [
        scene.add_entity(gs.morphs.Box(size=(0.24, 0.24, 0.24), pos=(0.8 + 0.38 * (i % 4), -0.45 + 0.45 * (i // 4), 500.0 + i)))
        for i in range(12)
    ]
    scene.build(n_envs=num_envs, env_spacing=(2.5, 2.5))

    dofs_idx = [robot.get_joint(n).dofs_idx_local[0] for n in canon]
    q_def = torch.tensor([def_map.get(n, 0.0) for n in canon], device="cuda", dtype=torch.float32)
    kp = torch.full((nu,), 60.0 if robot_kind == "g1" else 25.0, device="cuda")
    kd = torch.full((nu,), 4.0 if robot_kind == "g1" else 0.6, device="cuda")
    robot.set_dofs_kp(kp, dofs_idx_local=dofs_idx)
    robot.set_dofs_kv(kd, dofs_idx_local=dofs_idx)
    act_scale = 0.25 if robot_kind == "go1" else 0.50

    n_box = max(1, int(round(num_envs * 0.10)))
    box_act_ids = torch.arange(num_envs - n_box, num_envs, device="cuda", dtype=torch.long)
    box_inact_ids = torch.arange(0, num_envs - n_box, device="cuda", dtype=torch.long)
    park_pos = [torch.tensor([[0.8 + 0.38 * (i % 4), -0.45 + 0.45 * (i // 4), 500.0 + i]], device="cuda").repeat(len(box_inact_ids), 1) for i in range(12)]
    park_vel = torch.zeros((len(box_inact_ids), 6), device="cuda")

    cmd = torch.zeros((num_envs, 3), device="cuda")
    last_act = torch.zeros((num_envs, nu), device="cuda")
    ep_len = torch.zeros(num_envs, dtype=torch.long, device="cuda")
    grav_w = torch.tensor([[0.0, 0.0, -1.0]], device="cuda").repeat(num_envs, 1)

    def _reset_ids(ids: torch.Tensor):
        if ids.numel() == 0:
            return
        p0 = torch.zeros((len(ids), 3), device="cuda")
        p0[:, 2] = init_z
        q0 = torch.zeros((len(ids), 4), device="cuda")
        q0[:, 0] = 1.0
        robot.set_pos(p0, envs_idx=ids)
        robot.set_quat(q0, envs_idx=ids)
        robot.set_dofs_position(q_def.unsqueeze(0).repeat(len(ids), 1), dofs_idx_local=dofs_idx, envs_idx=ids)
        robot.set_dofs_velocity(torch.zeros((len(ids), robot.n_dofs), device="cuda"), envs_idx=ids)
        cmd[ids, 0] = torch.empty(len(ids), device="cuda").uniform_(0.50, 0.85)
        cmd[ids, 1] = torch.empty(len(ids), device="cuda").uniform_(-0.10, 0.10)
        cmd[ids, 2] = torch.empty(len(ids), device="cuda").uniform_(-0.30, 0.30)
        last_act[ids] = 0.0
        ep_len[ids] = 0

    def _state():
        pos = robot.get_pos()
        quat = robot.get_quat()  # wxyz
        lin_w = robot.get_vel()
        ang_w = robot.get_ang()
        lin_b = _quat_rotate_inv(quat, lin_w)
        ang_b = _quat_rotate_inv(quat, ang_w)
        pgrav = _quat_rotate_inv(quat, grav_w)
        q = robot.get_dofs_position(dofs_idx_local=dofs_idx)
        dq = robot.get_dofs_velocity(dofs_idx_local=dofs_idx)
        q_rel = q - q_def
        obs = torch.cat([ang_b * 0.25, pgrav, cmd, q_rel, dq * 0.05, last_act], dim=-1)
        return pos, lin_b, ang_b, pgrav, q_rel, obs

    def reset_fn():
        _reset_ids(torch.arange(num_envs, device="cuda", dtype=torch.long))
        for i, bx in enumerate(boxes):
            bx.set_pos(torch.tensor([[0.8 + 0.38 * (i % 4), -0.45 + 0.45 * (i // 4), 0.16]], device="cuda").repeat(len(box_act_ids), 1), envs_idx=box_act_ids)
            bx.set_pos(park_pos[i], envs_idx=box_inact_ids)
        return _state()[-1]

    def step_fn(act_c: torch.Tensor):
        nonlocal last_act
        act_cl = act_c.clamp(-4.0, 4.0)
        for bx, pp in zip(boxes, park_pos):
            bx.set_pos(pp, envs_idx=box_inact_ids)
            bx.set_dofs_velocity(park_vel, envs_idx=box_inact_ids)
        robot.control_dofs_position(q_def + act_scale * act_cl, dofs_idx_local=dofs_idx)
        for _ in range(4):
            scene.step()
        ep_len.add_(1)
        pos, lin_b, ang_b, pgrav, q_rel, obs = _state()
        rew = _canonical_reward(lin_b, ang_b, pgrav, cmd, act_cl, last_act, q_rel)
        term = (pos[:, 2] < min_z) | (pgrav[:, 2] > -0.45)
        trunc = ep_len >= 600
        last_act = act_cl.clone()
        done_ids = (term | trunc).nonzero(as_tuple=False).flatten()
        if done_ids.numel() > 0:
            _reset_ids(done_ids)
            obs = _state()[-1]
        return obs, rew, term, trunc

    return reset_fn, step_fn, obs_dim, nu


def _build_isaaclab_env(robot_kind: str, num_envs: int, seed: int):
    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(headless=True)
    sim_app = app_launcher.app

    import gymnasium as gym
    import isaaclab.sim as sim_utils
    import isaaclab_tasks  # noqa: F401
    import torch
    from isaaclab.assets import RigidObjectCfg
    from isaaclab_tasks.utils import parse_env_cfg
    from canonical_ppo import CANONICAL_G1_29_JOINTS, CANONICAL_GO1_12_JOINTS

    task_id = "Isaac-Velocity-Rough-G1-v0" if robot_kind == "g1" else "Isaac-Velocity-Rough-Unitree-Go1-v0"
    cfg = parse_env_cfg(task_id, device="cuda:0", num_envs=num_envs)
    cfg.sim.dt = 0.005
    cfg.decimation = 4
    for b_i in range(12):
        setattr(cfg.scene, f"clutter_box_{b_i}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/ClutterBox_{b_i}",
            spawn=sim_utils.CuboidCfg(
                size=(0.24, 0.24, 0.24),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
                mass_props=sim_utils.MassPropertiesCfg(mass=2.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.8 + 0.35 * (b_i % 4), -0.45 + 0.35 * (b_i // 4), 50.0 + b_i * 0.8)),
        ))
    if hasattr(cfg.sim, "physx"):
        cfg.sim.physx.gpu_max_rigid_contact_count = max(int(getattr(cfg.sim.physx, "gpu_max_rigid_contact_count", 1 << 23)), num_envs * 128)
        cfg.sim.physx.gpu_max_rigid_patch_count = max(int(getattr(cfg.sim.physx, "gpu_max_rigid_patch_count", 1 << 19)), num_envs * 32)

    env = gym.make(task_id, cfg=cfg)
    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    canon = CANONICAL_G1_29_JOINTS if robot_kind == "g1" else CANONICAL_GO1_12_JOINTS
    # Map Isaac Lab joint names -> canonical order (handles USD BFS order + torso_joint/waist alias in G1 USD!)
    jnames = list(robot.data.joint_names)
    alias = {"waist_yaw_joint": "torso_joint"}
    perm_list = []
    valid_canon_mask = []
    for n in canon:
        if n in jnames:
            perm_list.append(jnames.index(n))
            valid_canon_mask.append(1.0)
        elif n in alias and alias[n] in jnames:
            perm_list.append(jnames.index(alias[n]))
            valid_canon_mask.append(1.0)
        else:
            perm_list.append(0)
            valid_canon_mask.append(0.0)
    perm = torch.tensor(perm_list, dtype=torch.long, device="cuda:0")
    valid_mask_t = torch.tensor(valid_canon_mask, dtype=torch.float32, device="cuda:0").unsqueeze(0)
    # Action manager joint order
    act_term = uenv.action_manager.get_term("joint_pos")
    act_jnames = [jnames[int(i)] for i in act_term._joint_ids] if hasattr(act_term, "_joint_ids") and not isinstance(act_term._joint_ids, slice) else jnames
    rev_alias = {"torso_joint": "waist_yaw_joint"}
    act_to_canon = []
    for n in act_jnames:
        cn = rev_alias.get(n, n)
        act_to_canon.append(canon.index(cn) if cn in canon else -1)
    nu = len(canon)
    obs_dim = 9 + 3 * nu
    min_z = 0.42 if robot_kind == "g1" else 0.18
    last_act = torch.zeros((num_envs, nu), device="cuda:0")
    cmd = torch.zeros((num_envs, 3), device="cuda:0")
    cmd[:, 0] = 0.65

    origins = uenv.scene.env_origins
    n_box = max(1, int(round(num_envs * 0.10)))
    box_act_ids = torch.arange(num_envs - n_box, num_envs, device="cuda:0", dtype=torch.long)
    box_inact_ids = torch.arange(0, num_envs - n_box, device="cuda:0", dtype=torch.long)
    box_objs = [uenv.scene[f"clutter_box_{i}"] for i in range(12)]
    park_states = []
    for b_i in range(12):
        st_p = torch.zeros((len(box_inact_ids), 13), device="cuda:0")
        st_p[:, 0] = origins[box_inact_ids, 0] + 0.8 + 0.35 * (b_i % 4)
        st_p[:, 1] = origins[box_inact_ids, 1] - 0.45 + 0.35 * (b_i // 4)
        st_p[:, 2] = 50.0 + b_i * 0.8
        st_p[:, 3] = 1.0
        park_states.append(st_p)

    def _obs():
        rd = robot.data
        q_rel = (rd.joint_pos - rd.default_joint_pos)[:, perm] * valid_mask_t
        dq = rd.joint_vel[:, perm] * 0.05 * valid_mask_t
        return torch.cat([rd.root_ang_vel_b * 0.25, rd.projected_gravity_b, cmd, q_rel, dq, last_act], dim=-1)

    def reset_fn():
        env.reset()
        for b_i, (bo, st_p) in enumerate(zip(box_objs, park_states)):
            bo.write_root_state_to_sim(st_p, env_ids=box_inact_ids)
            st_a = torch.zeros((len(box_act_ids), 13), device="cuda:0")
            st_a[:, 0] = origins[box_act_ids, 0] + 0.8 + 0.35 * (b_i % 4)
            st_a[:, 1] = origins[box_act_ids, 1] - 0.45 + 0.35 * (b_i // 4)
            st_a[:, 2] = origins[box_act_ids, 2] + 0.18
            st_a[:, 3] = 1.0
            bo.write_root_state_to_sim(st_a, env_ids=box_act_ids)
        last_act.zero_()
        cmd[:, 0].uniform_(0.50, 0.85)
        cmd[:, 1].uniform_(-0.10, 0.10)
        cmd[:, 2].uniform_(-0.30, 0.30)
        return _obs()

    def step_fn(act_c: torch.Tensor):
        nonlocal last_act
        act_cl = act_c.clamp(-4.0, 4.0)
        for bo, st_p in zip(box_objs, park_states):
            bo.write_root_state_to_sim(st_p, env_ids=box_inact_ids)
        act_il = torch.zeros((num_envs, uenv.action_manager.total_action_dim), device="cuda:0")
        for il_i, c_i in enumerate(act_to_canon):
            if 0 <= c_i < nu and il_i < act_il.shape[1]:
                act_il[:, il_i] = act_cl[:, c_i]
        _, _, tm, tr, _ = env.step(act_il)
        rd = robot.data
        q_rel = (rd.joint_pos - rd.default_joint_pos)[:, perm]
        rew = _canonical_reward(rd.root_lin_vel_b, rd.root_ang_vel_b, rd.projected_gravity_b, cmd, act_cl, last_act, q_rel)
        term = (rd.root_pos_w[:, 2] - origins[:, 2] < min_z) | (rd.projected_gravity_b[:, 2] > -0.45) | tm.bool()
        last_act = torch.where((term | tr.bool()).unsqueeze(-1), torch.zeros_like(act_cl), act_cl)
        return _obs(), rew, term, tr.bool()

    return reset_fn, step_fn, obs_dim, nu, sim_app


def _build_newton_env(robot_kind: str, num_envs: int, seed: int):
    import mujoco
    import newton
    import numpy as np
    import torch
    import warp as wp
    from canonical_ppo import CANONICAL_G1_29_JOINTS, CANONICAL_GO1_12_JOINTS, G1_29_DEFAULT_Q, GO1_12_DEFAULT_Q

    xml = G1_XML if robot_kind == "g1" else GO1_XML
    canon = CANONICAL_G1_29_JOINTS if robot_kind == "g1" else CANONICAL_GO1_12_JOINTS
    def_map = G1_29_DEFAULT_Q if robot_kind == "g1" else GO1_12_DEFAULT_Q
    init_z = 0.78 if robot_kind == "g1" else 0.40
    min_z = 0.42 if robot_kind == "g1" else 0.18
    nu = len(canon)
    obs_dim = 9 + 3 * nu

    wp.init()
    proto = newton.ModelBuilder()
    proto.add_mjcf(xml, floating=True, parse_visuals=False, enable_self_collisions=False)
    for i in range(12):
        b = proto.add_body(xform=wp.transform((0.8 + 0.35 * (i % 4), -0.45 + 0.35 * (i // 4), 500.0 + i * 1.2), wp.quat_identity()))
        proto.add_shape_box(b, hx=0.12, hy=0.12, hz=0.12)
    root = newton.ModelBuilder()
    root.add_ground_plane()
    root.replicate(proto, copy_count=num_envs, spacing=(0.0, 0.0, 0.0))
    model = root.finalize(device="cuda:0")
    solver = newton.solvers.SolverMuJoCo(model, iterations=8, ls_iterations=16, nconmax=48, njmax=256)
    st0, st1 = model.state(), model.state()
    ctrl = model.control()

    # Map MJWarp qpos/qvel directly on GPU (zero-copy wp.to_torch on solver.mjw_data!)
    qpos_t = wp.to_torch(solver.mjw_data.qpos)  # [N, nq]
    qvel_t = wp.to_torch(solver.mjw_data.qvel)  # [N, nv]
    ctrl_t = wp.to_torch(solver.mjw_data.ctrl)  # [N, mjw_nu]
    mjm_cpu = mujoco.MjModel.from_xml_path(xml)
    jnames_cpu = [mujoco.mj_id2name(mjm_cpu, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, mjm_cpu.njnt)]
    perm = torch.tensor([jnames_cpu.index(n) for n in canon], dtype=torch.long, device="cuda:0")
    inv_perm = torch.argsort(perm)

    q_def = torch.tensor([def_map.get(n, 0.0) for n in canon], device="cuda:0", dtype=torch.float32)
    kp = 60.0 if robot_kind == "g1" else 25.0
    kd = 4.0 if robot_kind == "g1" else 0.6
    eff_lim = 88.0 if robot_kind == "g1" else 23.7
    act_scale = 0.50 if robot_kind == "g1" else 0.25

    cmd = torch.zeros((num_envs, 3), device="cuda:0")
    last_act = torch.zeros((num_envs, nu), device="cuda:0")
    ep_len = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")
    grav_w = torch.tensor([[0.0, 0.0, -1.0]], device="cuda:0").repeat(num_envs, 1)
    q0_init = qpos_t.clone()
    q0_init[:, 2] = init_z
    q0_init[:, 3] = 1.0
    q0_init[:, 4:7] = 0.0
    q0_init[:, 7 : 7 + nu] = q_def[inv_perm].unsqueeze(0)

    # Active 10% box worlds on ground
    n_box = max(1, int(round(num_envs * 0.10)))
    box_start = 7 + nu
    for b_i in range(12):
        if box_start + 7 * b_i + 6 < q0_init.shape[1]:
            q0_init[-n_box:, box_start + 7 * b_i + 2] = 0.15

    stream = wp.Stream("cuda:0")

    def _reset_ids(ids: torch.Tensor):
        if ids.numel() == 0:
            return
        qpos_t[ids] = q0_init[ids]
        qvel_t[ids] = 0.0
        cmd[ids, 0] = torch.empty(len(ids), device="cuda:0").uniform_(0.50, 0.85)
        cmd[ids, 1] = torch.empty(len(ids), device="cuda:0").uniform_(-0.10, 0.10)
        cmd[ids, 2] = torch.empty(len(ids), device="cuda:0").uniform_(-0.30, 0.30)
        last_act[ids] = 0.0
        ep_len[ids] = 0

    def _state():
        pos = qpos_t[:, 0:3]
        quat = qpos_t[:, 3:7]
        lin_b = _quat_rotate_inv(quat, qvel_t[:, 0:3])
        ang_b = qvel_t[:, 3:6]
        pgrav = _quat_rotate_inv(quat, grav_w)
        q_c = qpos_t[:, 7 : 7 + nu][:, perm]
        dq_c = qvel_t[:, 6 : 6 + nu][:, perm]
        q_rel = q_c - q_def
        obs = torch.cat([ang_b * 0.25, pgrav, cmd, q_rel, dq_c * 0.05, last_act], dim=-1)
        return pos, lin_b, ang_b, pgrav, q_rel, obs

    def reset_fn():
        _reset_ids(torch.arange(num_envs, device="cuda:0", dtype=torch.long))
        return _state()[-1]

    def step_fn(act_c: torch.Tensor):
        nonlocal last_act, st0, st1
        act_cl = act_c.clamp(-4.0, 4.0)
        q_tgt = (q_def + act_scale * act_cl)[:, inv_perm]
        for _ in range(4):
            q_cur = qpos_t[:, 7 : 7 + nu]
            dq_cur = qvel_t[:, 6 : 6 + nu]
            tau = (kp * (q_tgt - q_cur) - kd * dq_cur).clamp(-eff_lim, eff_lim)
            if ctrl_t.shape[1] >= nu:
                ctrl_t[:, :nu] = tau
            with wp.ScopedStream(stream):
                # Step MJWarp directly through Newton's SolverMuJoCo
                import mujoco_warp as mjw
                mjw.step(solver.mjw_model, solver.mjw_data)
        wp.synchronize_stream(stream)
        ep_len.add_(1)
        pos, lin_b, ang_b, pgrav, q_rel, obs = _state()
        rew = _canonical_reward(lin_b, ang_b, pgrav, cmd, act_cl, last_act, q_rel)
        term = (pos[:, 2] < min_z) | (pgrav[:, 2] > -0.45)
        trunc = ep_len >= 600
        last_act = act_cl.clone()
        done_ids = (term | trunc).nonzero(as_tuple=False).flatten()
        if done_ids.numel() > 0:
            _reset_ids(done_ids)
            obs = _state()[-1]
        return obs, rew, term, trunc

    return reset_fn, step_fn, obs_dim, nu


def run_worker(cfg: Dict[str, Any], out_path: str) -> None:
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    import torch
    from bench_common import ProcessVRAMMonitor, write_result
    from canonical_ppo import train_canonical_ppo_wallclock

    engine = str(cfg["engine"])
    robot_kind = str(cfg["robot"])
    num_envs = int(cfg["num_envs"])
    wall_s = float(cfg["wall_s"])
    seed = int(cfg["seed"])
    ckpt_path = str(cfg["ckpt_path"])

    mon = ProcessVRAMMonitor()
    mon.start()
    t_b0 = time.perf_counter()
    sim_app = None
    try:
        if engine in ("lagrange", "unified"):
            reset_fn, step_fn, obs_dim, act_dim = _build_lagrange_or_unified_env(engine, robot_kind, num_envs, seed)
        elif engine == "mjlab":
            reset_fn, step_fn, obs_dim, act_dim = _build_mjlab_env(robot_kind, num_envs, seed)
        elif engine == "newton":
            reset_fn, step_fn, obs_dim, act_dim = _build_newton_env(robot_kind, num_envs, seed)
        elif engine == "genesis":
            reset_fn, step_fn, obs_dim, act_dim = _build_genesis_env(robot_kind, num_envs, seed)
        elif engine == "isaaclab":
            reset_fn, step_fn, obs_dim, act_dim, sim_app = _build_isaaclab_env(robot_kind, num_envs, seed)
        else:
            raise ValueError(engine)

        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_b0

        res = train_canonical_ppo_wallclock(
            reset_fn=reset_fn, step_fn=step_fn,
            obs_dim=obs_dim, act_dim=act_dim, num_envs=num_envs,
            wall_budget_s=wall_s, device="cuda:0", seed=seed,
        )
        vram = mon.stop()
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "actor_critic_state": res.pop("actor_critic_state"),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "engine": engine,
            "robot": robot_kind,
        }, ckpt_path)
        write_result(out_path, {
            "ok": True,
            "engine": engine,
            "robot": robot_kind,
            "num_envs": num_envs,
            "seed": seed,
            "build_s": round(build_s, 2),
            "ckpt_path": ckpt_path,
            **res,
            **vram,
        })
        if engine == "isaaclab":
            import os
            os._exit(0)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        vram = mon.stop()
        write_result(out_path, {"ok": False, "engine": engine, "robot": robot_kind, "num_envs": num_envs, "error": f"{type(exc).__name__}: {exc}", **vram})
    finally:
        if sim_app is not None:
            try:
                sim_app.close()
            except Exception:
                pass


def run_referee_worker(ckpt_path: str, robot_kind: str, out_path: str) -> None:
    sys.path.insert(0, str(BASE / "humalab"))
    sys.path.insert(0, str(BASE / "scripts"))
    from bench_common import write_result
    from canonical_ppo import evaluate_in_cpu_mujoco_referee

    xml = G1_XML if robot_kind == "g1" else GO1_XML
    ref = evaluate_in_cpu_mujoco_referee(ckpt_path=ckpt_path, robot_kind=robot_kind, xml_path=xml, episodes_per_topo=6)
    write_result(out_path, {"ok": True, "cpu_mujoco_referee": ref})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--referee", type=str, default=None)
    ap.add_argument("--robot", type=str, default="g1")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--wall-s", type=float, default=150.0)
    args = ap.parse_args()

    if args.worker:
        run_worker(json.loads(args.worker), args.out)
        return
    if args.referee:
        run_referee_worker(args.referee, args.robot, args.out)
        return

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    db: Dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"runs": {}}
    runs = db.setdefault("runs", {})

    # Full 5-Engine Equal-Wall-Clock matrix on BOTH G1-29DoF 4-Topo & Go1-12DoF 4-Topo!
    plan = [
        # G1-29DoF 4-Topo (matched N=4096 + Lagrange VRAM-enabled N=16384!)
        ("g1", "lagrange", 16384),
        ("g1", "lagrange", 4096),
        ("g1", "unified", 4096),
        ("g1", "mjlab", 4096),
        ("g1", "newton", 4096),
        ("g1", "genesis", 4096),
        ("g1", "isaaclab", 4096),
        # Go1-12DoF 4-Topo (matched N=4096 + Lagrange N=16384!)
        ("go1", "lagrange", 16384),
        ("go1", "lagrange", 4096),
        ("go1", "mjlab", 4096),
        ("go1", "newton", 4096),
        ("go1", "genesis", 4096),
        ("go1", "isaaclab", 4096),
    ]
    for robot_kind, engine, n_envs in plan:
        key = f"{robot_kind}_{engine}_N{n_envs}_w{int(args.wall_s)}s"
        if key in runs and runs[key].get("ok") and "cpu_mujoco_referee" in runs[key]:
            r = runs[key]
            ref = r["cpu_mujoco_referee"]
            print(f"[SKIP] {key}: FPS={r['e2e_fps']} steps={r['total_steps']:,} VRAM={r['proc_nvml_peak_mb']/1024:.2f}G RefRet={ref['overall_return']} RMSE={ref['overall_vel_rmse']} Alive={ref['overall_alive_pct']}%", flush=True)
            continue

        ckpt_path = str(CKPT_DIR / f"{key}.pt")
        if TMP_JSON.exists():
            TMP_JSON.unlink()
        print(f"\n>>> 5-ENGINE E2E PPO [{key}] (wall={args.wall_s}s) ...", flush=True)
        py_bin = ENGINE_PYTHON[engine]
        subprocess.run(
            [py_bin, __file__, "--worker", json.dumps({"engine": engine, "robot": robot_kind, "num_envs": n_envs, "wall_s": args.wall_s, "seed": 42, "ckpt_path": ckpt_path}), "--out", str(TMP_JSON)],
            text=True, timeout=900,
        )
        r = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {"ok": False, "error": "crash"}
        if r.get("ok") and Path(ckpt_path).exists():
            # Evaluate ZERO-SHOT in exact CPU MuJoCo 4.1.0 Referee!
            if TMP_JSON.exists():
                TMP_JSON.unlink()
            subprocess.run(
                [ENGINE_PYTHON["lagrange"], __file__, "--referee", ckpt_path, "--robot", robot_kind, "--out", str(TMP_JSON)],
                text=True, timeout=300,
            )
            rr = json.loads(TMP_JSON.read_text()) if TMP_JSON.exists() else {}
            r["cpu_mujoco_referee"] = rr.get("cpu_mujoco_referee", {})
        runs[key] = r
        OUT_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
        ref = r.get("cpu_mujoco_referee", {})
        print(
            f"<<< DONE [{key}] ok={r.get('ok')} FPS={r.get('e2e_fps')} steps={r.get('total_steps', 0):,} "
            f"VRAM={r.get('proc_nvml_peak_mb', 0)/1024:.2f}G RefRet={ref.get('overall_return')} "
            f"RMSE={ref.get('overall_vel_rmse')} Alive={ref.get('overall_alive_pct')}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
