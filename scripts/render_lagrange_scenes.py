#!/usr/bin/env python3
"""Render real Lagrange MuJoCo 3D scenes (Unitree G1-29DoF across Flat, Rough, Cart, Box12)
directly from humalab's actual scene/terrain/prop builders with balanced MuJoCo studio lighting.
"""

from __future__ import annotations


import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

REPO_ROOT = Path(".")
sys.path.insert(0, str(REPO_ROOT))
OUT_DIR = Path("./outputs/artifacts/1f2ead7a-b371-49d3-a03a-50c5326db808/paper_figures/real_renders")
OUT_DIR.mkdir(parents=True, exist_ok=True)

G1_XML = Path(os.environ.get("LAGRANGE_ASSET_ROOT", "./assets") + "/unitree_g1/g1_mocap_29dof.xml")


def build_real_lagrange_spec(
    terrain_kind: str,
    num_box_slots: int,
    with_cart: bool,
) -> mujoco.MjModel:
    from humalab.core.sim_env import _inject_tier1_and_tier2_props
    from humalab.terrain.heightfield import (
        HeightfieldTerrainCfg,
        build_multi_terrain_heightfield,
        inject_heightfield_into_spec,
    )

    spec = mujoco.MjSpec.from_file(str(G1_XML))

    # Balanced MuJoCo studio lighting (zero overexposure!)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 1280
    spec.visual.rgba.haze = [0.97, 0.98, 0.99, 1.0]
    spec.visual.headlight.ambient = [0.16, 0.16, 0.17]
    spec.visual.headlight.diffuse = [0.24, 0.24, 0.25]
    spec.visual.headlight.specular = [0.06, 0.06, 0.06]
    spec.visual.quality.shadowsize = 4096

    # Clean light studio skybox
    tex_sky = spec.add_texture()
    tex_sky.name = "studio_sky"
    tex_sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    tex_sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    tex_sky.rgb1 = [0.97, 0.98, 0.995]
    tex_sky.rgb2 = [0.91, 0.94, 0.97]
    tex_sky.width = 512
    tex_sky.height = 512

    # Crisp MuJoCo checkerboard grid floor texture (clearly visible!)
    tex_grd = spec.add_texture()
    tex_grd.name = "studio_grid_tex"
    tex_grd.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex_grd.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex_grd.rgb1 = [0.85, 0.88, 0.92]
    tex_grd.rgb2 = [0.74, 0.78, 0.84]
    tex_grd.mark = mujoco.mjtMark.mjMARK_EDGE
    tex_grd.markrgb = [0.64, 0.69, 0.76]
    tex_grd.width = 512
    tex_grd.height = 512

    mat_grd = spec.add_material()
    mat_grd.name = "studio_grid_mat"
    mat_grd.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "studio_grid_tex"
    mat_grd.texrepeat = [16, 16]
    mat_grd.reflectance = 0.04
    mat_grd.shininess = 0.15

    # Remove any default lights from G1 XML so we have exact lighting control
    for existing_l in list(spec.lights):
        existing_l.active = False

    # Raking directional key light so both G1 contours & rough heightfield ridges pop crisply
    lt = spec.worldbody.add_light()
    lt.name = "studio_key_light"
    lt.pos = [3.0, -3.5, 4.2]
    lt.dir = [-0.55, 0.55, -0.62]
    lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    lt.castshadow = True
    lt.diffuse = [0.68, 0.68, 0.68]
    lt.specular = [0.16, 0.16, 0.16]
    lt.ambient = [0.14, 0.14, 0.15]

    # Remove any existing ground plane in G1 XML to prevent z-fighting with Lagrange terrain
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)

    # Inject EXACT Lagrange terrain (flat checkerboard plane OR real Lagrange rough heightfield)
    if terrain_kind == "flat":
        grd = spec.worldbody.add_geom()
        grd.name = "flat_studio_ground"
        grd.type = mujoco.mjtGeom.mjGEOM_PLANE
        grd.size = [10.0, 10.0, 0.05]
        grd.material = "studio_grid_mat"
    else:
        tcfg = HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.075, seed=42)
        z_map, half_x, half_y = build_multi_terrain_heightfield(tcfg)
        inject_heightfield_into_spec(spec, tcfg, z_map, half_x, half_y)

    # Inject EXACT Lagrange Tier-1 box slots & Tier-2 articulated cart
    _inject_tier1_and_tier2_props(spec, num_box_slots=num_box_slots, with_cart=with_cart)

    for j in spec.joints:
        if j.name and j.name.startswith("tier2_cart"):
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE

    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_HFIELD:
            g.material = "studio_grid_mat"
            g.rgba = [0.76, 0.79, 0.85, 1.0]

    return spec.compile()


def set_natural_walking_pose(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    terrain_kind: str,
    num_boxes: int,
    with_cart: bool,
) -> tuple[float, float, float]:
    mujoco.mj_resetData(m, d)
    # On rough terrain, place G1 directly onto the bumpy rough region (outside the flat spawn center!)
    rx, ry = (2.8, 2.2) if terrain_kind == "rough" else (0.0, 0.0)
    rz = 0.795 if terrain_kind == "flat" else 0.84
    d.qpos[0:3] = [rx, ry, rz]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

    def set_j(name: str, val: float) -> None:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            d.qpos[m.jnt_qposadr[jid]] = val

    # Natural athletic G1 walking stride
    set_j("left_hip_pitch_joint", -0.24)
    set_j("left_knee_joint", 0.38)
    set_j("left_ankle_pitch_joint", -0.14)
    set_j("right_hip_pitch_joint", 0.18)
    set_j("right_knee_joint", 0.28)
    set_j("right_ankle_pitch_joint", -0.20)
    set_j("left_shoulder_roll_joint", 0.16)
    set_j("right_shoulder_roll_joint", -0.16)

    if with_cart:
        set_j("left_shoulder_pitch_joint", -0.58)
        set_j("left_elbow_joint", 0.42)
        set_j("right_shoulder_pitch_joint", -0.58)
        set_j("right_elbow_joint", 0.42)
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "tier2_cart_slide_x")
        if cid >= 0:
            d.qpos[m.jnt_qposadr[cid]] = -0.28
    else:
        set_j("left_shoulder_pitch_joint", 0.22)
        set_j("left_elbow_joint", 0.75)
        set_j("right_shoulder_pitch_joint", -0.22)
        set_j("right_elbow_joint", 0.85)

    # All 12 real Lagrange Tier-1 boxes scattered naturally around G1 inside camera frame
    if num_boxes > 0:
        offsets = [
            (0.60, -0.46), (0.64, 0.06), (0.56, 0.52),
            (1.02, -0.56), (1.00, -0.08), (1.04, 0.42),
            (-0.56, -0.50), (-0.54, 0.48), (0.08, -0.68),
            (0.10, 0.66), (1.38, -0.28), (1.36, 0.24),
        ]
        yaws = [0.22, -0.35, 0.48, 0.12, -0.58, 0.31, 0.44, -0.24, 0.16, -0.42, 0.56, -0.15]
        for s in range(min(num_boxes, len(offsets))):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")
            if jid >= 0:
                adr = m.jnt_qposadr[jid]
                ox, oy = offsets[s]
                th = yaws[s] / 2.0
                d.qpos[adr : adr + 3] = [rx + ox, ry + oy, 0.16]
                d.qpos[adr + 3 : adr + 7] = [np.cos(th), 0.0, 0.0, np.sin(th)]

    mujoco.mj_forward(m, d)
    return (rx, ry, rz)


def render_scene(
    name: str,
    terrain_kind: str,
    num_boxes: int,
    with_cart: bool,
    cam_dist: float,
    cam_az: float,
    cam_el: float,
    look_offset=(0.0, 0.0, 0.55),
) -> Path:
    m = build_real_lagrange_spec(terrain_kind, num_boxes, with_cart)
    d = mujoco.MjData(m)
    rx, ry, _ = set_natural_walking_pose(m, d, terrain_kind, num_boxes, with_cart)

    renderer = mujoco.Renderer(m, height=840, width=960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [rx + look_offset[0], ry + look_offset[1], look_offset[2]]
    cam.distance = cam_dist
    cam.azimuth = cam_az
    cam.elevation = cam_el

    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False

    renderer.update_scene(d, camera=cam, scene_option=opt)
    rgb = renderer.render()
    renderer.close()

    out_p = OUT_DIR / f"lagrange_real_{name}.png"
    Image.fromarray(rgb).save(out_p)
    print(f"Rendered real Lagrange scene -> {out_p} ({rgb.shape})")
    return out_p


def main() -> None:
    render_scene("flat",  "flat",  0,  False, cam_dist=2.35, cam_az=132, cam_el=-22, look_offset=(0.04, 0.0, 0.62))
    render_scene("rough", "rough", 0,  False, cam_dist=2.45, cam_az=132, cam_el=-26, look_offset=(0.04, 0.0, 0.60))
    render_scene("cart",  "flat",  0,  True,  cam_dist=2.70, cam_az=124, cam_el=-22, look_offset=(0.35, 0.0, 0.58))
    render_scene("box12", "flat",  12, False, cam_dist=3.35, cam_az=130, cam_el=-30, look_offset=(0.32, 0.0, 0.42))


if __name__ == "__main__":
    main()
