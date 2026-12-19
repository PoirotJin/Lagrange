#!/usr/bin/env python3
"""Minimal <75-line template: build a custom heterogeneous task with Lagrange SceneSpec.

Zero edits to `humalab/core/sim_env.py` or `humalab/assets/robots.py`:
  - Custom MJCF robot via `RobotSpec.from_mjcf(...)` (or `RobotSpec.g1_23dof()`, etc.)
  - Declarative `RigidObjectSpec` (static low obstacles + movable boxes/spheres)
  - Declarative `ArticulatedObjectSpec` (sliding drawer, hinged door, or custom XML)
  - Multi-bucket `build_heterogeneous_scene_env(...)` with automatic object state accessors
"""

from __future__ import annotations

import torch

from humalab.core.managers import (
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
    UniformVelocityCommand,
)
from humalab.terrain import HeightfieldTerrainCfg
from lagrange import (
    ArticulatedObjectSpec,
    RigidObjectSpec,
    RobotSpec,
    SceneSpec,
    build_heterogeneous_scene_env,
)

# Any custom MJCF XML (or use `RobotSpec.g1_23dof()` / `RobotSpec.go1()` / `RobotSpec.franka()`)
SIMPLE_ROBOT_XML = """<mujoco model="demo_walker">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint name="root"/>
      <geom name="torso" type="box" size="0.14 0.12 0.10" mass="5.0" rgba="0.2 0.5 0.8 1"/>
      <body name="leg_l" pos="0 0.10 -0.10">
        <joint name="hip_l" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
        <geom name="foot_l_collision" type="capsule" fromto="0 0 0 0 0 -0.35" size="0.04" mass="1.0"/>
      </body>
      <body name="leg_r" pos="0 -0.10 -0.10">
        <joint name="hip_r" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
        <geom name="foot_r_collision" type="capsule" fromto="0 0 0 0 0 -0.35" size="0.04" mass="1.0"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def main() -> None:
    robot = RobotSpec.from_mjcf(
        name="demo_walker",
        xml_string=SIMPLE_ROBOT_XML,
        floating_base=True,
        init_root_pos=(0.0, 0.0, 0.50),
        foot_geom_regex=r"foot_.*_collision",
        root_body_name="base",
    )

    scene_flat = SceneSpec(
        name="flat_curb",
        robot=robot,
        terrain=HeightfieldTerrainCfg(kind="flat"),
        rigid_objects=(
            RigidObjectSpec(name="curb", shape="box", size=(0.15, 0.5, 0.03), pos=(1.0, 0.0, 0.03), is_static=True),
        ),
    )
    scene_door = SceneSpec(
        name="rough_door_box",
        robot=robot,
        terrain=HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.03),
        rigid_objects=(
            RigidObjectSpec(name="debris", shape="box", size=(0.10, 0.10, 0.10), pos=(0.8, 0.2, 0.12), pos_jitter_xyz=(0.1, 0.1, 0.0)),
        ),
        articulations=(
            ArticulatedObjectSpec.hinged_door(name="door", pos=(1.4, 0.0, 0.0), init_angle=0.1),
        ),
    )

    obs_terms = [
        ObservationTermCfg("ang_vel", lambda e: e.root_ang_vel_b, group="policy"),
        ObservationTermCfg("proj_grav", lambda e: e.projected_gravity, group="policy"),
        ObservationTermCfg("q_rel", lambda e: e.joint_pos - e.default_joint_pos, group="policy"),
        ObservationTermCfg("dq", lambda e: e.joint_vel, group="policy"),
    ]
    rew_terms = [
        RewardTermCfg("fwd", lambda e: e.root_lin_vel_b[:, 0], weight=1.0),
    ]
    term_terms = [
        TerminationTermCfg("fallen", lambda e: e.projected_gravity[:, 2] > -0.3, time_out=False),
        TerminationTermCfg("timeout", lambda e: e.episode_length_buf >= e.max_episode_steps, time_out=True),
    ]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = build_heterogeneous_scene_env(
        [(scene_flat, 0.5), (scene_door, 0.5)],
        num_envs=8,
        obs_terms=obs_terms,
        reward_terms=rew_terms,
        termination_terms=term_terms,
        command_manager_factory=lambda n, _sc: UniformVelocityCommand(n, torch.device(device)),
        device=device,
        auto_calibrate=False,
    )
    obs, _ = env.reset()
    acts = torch.zeros((env.num_envs, env.num_actions), device=env.device)
    obs, rew, term, trunc, extras = env.step(acts)
    print(f"Stepped {env.num_envs} heterogeneous envs on {env.device}: obs={tuple(obs.shape)}, rew_mean={rew.mean().item():.3f}")
    print(f"Bucket 1 door qpos={env.envs[1].get_articulation_qpos('door').shape}, debris pos={env.envs[1].get_object_pos('debris').shape}")


if __name__ == "__main__":
    main()
