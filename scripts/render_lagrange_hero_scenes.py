#!/usr/bin/env python3
"""Render real Lagrange MuJoCo 3D hero scenes for the visual-first Fig. 1 teaser:
  1) hero_unified_midair.png : G1 on forced rough heightfield with 12 translucent
     red-tinted midair-padded boxes + translucent midair-padded cart hovering above.
  2) hero_b0_flat_cart.png   : Two Unitree G1s on a spotless true flat floor (one
     free-walking, one pushing the articulated green cart) — zero midair junk.
  3) hero_b1_rough.png       : Unitree G1 traversing genuine sculpted rough terrain.
  4) hero_b2_box12.png       : Unitree G1 on true flat floor surrounded by 12 active
     orange clutter boxes (zero rough terrain, zero midair junk).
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
OUT_DIR = Path("./outputs/artifacts/1f2ead7a-b371-49d3-a03a-50c5326db808/paper_figures/hero_renders")
OUT_DIR.mkdir(parents=True, exist_ok=True)

G1_XML = Path(os.environ.get("LAGRANGE_ASSET_ROOT", "./assets") + "/unitree_g1/g1_mocap_29dof.xml")


def _configure_studio_visuals(spec: mujoco.MjSpec, width: int = 1280, height: int = 1280) -> None:
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.rgba.haze = [0.98, 0.985, 0.995, 1.0]
    spec.visual.headlight.ambient = [0.18, 0.18, 0.19]
    spec.visual.headlight.diffuse = [0.24, 0.24, 0.25]
    spec.visual.headlight.specular = [0.06, 0.06, 0.06]
    spec.visual.quality.shadowsize = 4096

    # Bright, airy white-to-cool-mist studio skybox
    tex_sky = spec.add_texture()
    tex_sky.name = "studio_sky"
    tex_sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    tex_sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    tex_sky.rgb1 = [0.99, 0.993, 1.0]
    tex_sky.rgb2 = [0.93, 0.955, 0.985]
    tex_sky.width = 512
    tex_sky.height = 512

    # Crisp soft-gray studio checkerboard grid
    tex_grd = spec.add_texture()
    tex_grd.name = "studio_grid_tex"
    tex_grd.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex_grd.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex_grd.rgb1 = [0.89, 0.91, 0.94]
    tex_grd.rgb2 = [0.79, 0.82, 0.87]
    tex_grd.mark = mujoco.mjtMark.mjMARK_EDGE
    tex_grd.markrgb = [0.68, 0.72, 0.79]
    tex_grd.width = 512
    tex_grd.height = 512

    mat_grd = spec.add_material()
    mat_grd.name = "studio_grid_mat"
    mat_grd.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "studio_grid_tex"
    mat_grd.texrepeat = [18, 18]
    mat_grd.reflectance = 0.04
    mat_grd.shininess = 0.15

    # Disable XML default lights for clean key lighting
    for existing_l in list(spec.lights):
        existing_l.active = False

    lt = spec.worldbody.add_light()
    lt.name = "studio_key_light"
    lt.pos = [3.2, -3.6, 4.6]
    lt.dir = [-0.52, 0.54, -0.66]
    lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    lt.castshadow = True
    lt.diffuse = [0.68, 0.68, 0.68]
    lt.specular = [0.16, 0.16, 0.16]
    lt.ambient = [0.15, 0.15, 0.16]

    # Remove built-in plane from G1 XML to avoid z-fighting
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)


def _pose_g1(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    prefix: str,
    root_xyz: tuple[float, float, float],
    yaw_rad: float = 0.0,
    pushing_cart: bool = False,
    stride_sign: float = 1.0,
) -> None:
    def set_j(jname: str, val: float) -> None:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jname}")
        if jid >= 0:
            d.qpos[m.jnt_qposadr[jid]] = val

    # Root free joint
    root_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}floating_base_joint")
    if root_jid < 0:
        # fallback: first free joint matching prefix
        for jid in range(m.njnt):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if nm.startswith(prefix) and m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                root_jid = jid
                break
    if root_jid >= 0:
        adr = m.jnt_qposadr[root_jid]
        d.qpos[adr : adr + 3] = list(root_xyz)
        d.qpos[adr + 3 : adr + 7] = [np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)]

    set_j("left_hip_pitch_joint", -0.24 * stride_sign)
    set_j("left_knee_joint", 0.38 if stride_sign > 0 else 0.26)
    set_j("left_ankle_pitch_joint", -0.14)
    set_j("right_hip_pitch_joint", 0.18 * stride_sign)
    set_j("right_knee_joint", 0.28 if stride_sign > 0 else 0.40)
    set_j("right_ankle_pitch_joint", -0.20)
    set_j("left_shoulder_roll_joint", 0.16)
    set_j("right_shoulder_roll_joint", -0.16)

    if pushing_cart:
        set_j("left_shoulder_pitch_joint", -0.58)
        set_j("left_elbow_joint", 0.42)
        set_j("right_shoulder_pitch_joint", -0.58)
        set_j("right_elbow_joint", 0.42)
    else:
        set_j("left_shoulder_pitch_joint", 0.22 * stride_sign)
        set_j("left_elbow_joint", 0.75)
        set_j("right_shoulder_pitch_joint", -0.22 * stride_sign)
        set_j("right_elbow_joint", 0.85)


def render_hero_unified_midair() -> Path:
    """Real MuJoCo 3D render of Unified_Midair (K=1):
    G1 on FORCED rough heightfield while 12 translucent red-tinted ghost boxes +
    a translucent ghost cart hover in midair above G1 (showing the exact hidden
    midair-padding tax physically!)."""
    from humalab.core.sim_env import _inject_tier1_and_tier2_props
    from humalab.terrain.heightfield import (
        HeightfieldTerrainCfg,
        build_multi_terrain_heightfield,
        inject_heightfield_into_spec,
    )

    spec = mujoco.MjSpec.from_file(str(G1_XML))
    _configure_studio_visuals(spec, width=1800, height=900)

    # Forced rough heightfield (exact Lagrange rough terrain!)
    tcfg = HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.085, seed=42)
    z_map, half_x, half_y = build_multi_terrain_heightfield(tcfg)
    inject_heightfield_into_spec(spec, tcfg, z_map, half_x, half_y)

    # Inject the full superset: 12 rigid boxes + articulated cart
    _inject_tier1_and_tier2_props(spec, num_box_slots=12, with_cart=True)

    for j in spec.joints:
        if j.name and j.name.startswith("tier2_cart"):
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE

    # Style heightfield with subtle warm-reddish-gray tint to emphasize forced rough terrain
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_HFIELD:
            g.material = "studio_grid_mat"
            g.rgba = [0.80, 0.78, 0.82, 1.0]
        # Make midair-padded boxes & cart translucent crimson-coral ghosts!
        elif g.name and ("tier1_box" in g.name):
            g.rgba = [0.88, 0.26, 0.24, 0.42]
        elif g.name and ("tier2_cart" in g.name):
            g.rgba = [0.82, 0.22, 0.22, 0.34]

    # Also catch any unnamed geoms under tier1_box / tier2_cart bodies
    for b in spec.bodies:
        if b.name and b.name.startswith("tier1_box"):
            for g in b.geoms:
                g.rgba = [0.88, 0.28, 0.24, 0.45]
        elif b.name and b.name.startswith("tier2_cart"):
            for g in b.geoms:
                g.rgba = [0.80, 0.22, 0.24, 0.35]

    # Attach a second G1 so the wide 2.24:1 frame is filled by big, heroic parallel G1s
    # both paying the midair-padding + forced-rough-terrain tax (zero wasted horizontal margin!)
    g1_second = mujoco.MjSpec.from_file(str(G1_XML))
    for g in list(g1_second.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g1_second.delete(g)
    for l in list(g1_second.lights):
        l.active = False
    attach_frame = spec.worldbody.add_frame()
    attach_frame.name = "g1_uni2_frame"
    attach_frame.pos = [0.0, 0.0, 0.0]
    spec.attach(g1_second, prefix="u2_", frame=attach_frame)

    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    # Place TWO large G1s side-by-side on the bumpy rough heightfield
    rx, ry, rz = 2.8, 2.2, 0.84
    _pose_g1(m, d, "",    (rx + 0.08, ry + 0.52, rz), yaw_rad=0.12, pushing_cart=False, stride_sign=1.0)
    _pose_g1(m, d, "u2_", (rx - 0.16, ry - 0.56, rz), yaw_rad=0.22, pushing_cart=False, stride_sign=-1.0)

    # Park all 12 ghost boxes in a crisp floating canopy cleanly ABOVE the two G1 heads (no head overlap!)
    cloud = []
    for r_i, ox in enumerate((-0.78, -0.26, 0.26, 0.78)):
        for c_i, oy in enumerate((-0.72, 0.0, 0.72)):
            oz = 1.68 + 0.12 * ((r_i + c_i) % 2)
            cloud.append((ox - 0.35, oy, oz))
    yaws = [0.20, -0.25, 0.35, -0.15, 0.28, -0.32, 0.18, -0.22, 0.30, -0.18, 0.24, -0.28]
    for s, (ox, oy, oz) in enumerate(cloud):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")
        if jid >= 0:
            adr = m.jnt_qposadr[jid]
            th = yaws[s] / 2.0
            d.qpos[adr : adr + 3] = [rx + ox, ry + oy, oz]
            q = np.array([np.cos(th), 0.10 * np.sin(s), -0.10 * np.cos(s), np.sin(th)])
            q /= np.linalg.norm(q)
            d.qpos[adr + 3 : adr + 7] = q

    # Park ghost cart floating close behind the left G1
    for b_id in range(m.nbody):
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
        if bname == "tier2_cart_base" or bname.startswith("tier2_cart"):
            m.body_pos[b_id] = [rx - 0.98, ry - 0.98, 1.24]
            break

    mujoco.mj_forward(m, d)

    # Tight heroic framing at exact 5.68/2.54 = 2.2362 ratio -> 1789 x 800 (0.0% distortion!)
    renderer = mujoco.Renderer(m, height=800, width=1789)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [rx - 0.12, ry - 0.06, 0.96]
    cam.distance = 2.74
    cam.azimuth = 122
    cam.elevation = -14

    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False

    renderer.update_scene(d, camera=cam, scene_option=opt)
    rgb = renderer.render()
    renderer.close()

    out_p = OUT_DIR / "hero_unified_midair.png"
    Image.fromarray(rgb).save(out_p)
    print(f"Rendered -> {out_p} ({rgb.shape})")
    return out_p


def render_hero_b0_flat_cart() -> Path:
    """Real MuJoCo 3D render of Bucket 0 (Flat + Cart):
    Two Unitree G1s sharing one spotless flat checkerboard floor (left: free-walking,
    right: pushing the real Lagrange green articulated cart) — zero midair junk!"""
    from humalab.core.sim_env import _inject_tier1_and_tier2_props

    spec = mujoco.MjSpec.from_file(str(G1_XML))
    _configure_studio_visuals(spec, width=1800, height=900)

    # True spotless flat floor
    grd = spec.worldbody.add_geom()
    grd.name = "flat_studio_ground"
    grd.type = mujoco.mjtGeom.mjGEOM_PLANE
    grd.size = [12.0, 12.0, 0.05]
    grd.material = "studio_grid_mat"

    # Inject real Lagrange Tier-2 cart for the right-hand G1
    _inject_tier1_and_tier2_props(spec, num_box_slots=0, with_cart=True)
    for j in spec.joints:
        if j.name and j.name.startswith("tier2_cart"):
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE

    # Attach a second real Unitree G1 on the same flat floor (for the Flat world in Bucket 0!)
    g1_second = mujoco.MjSpec.from_file(str(G1_XML))
    for g in list(g1_second.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g1_second.delete(g)
    for l in list(g1_second.lights):
        l.active = False
    attach_frame = spec.worldbody.add_frame()
    attach_frame.name = "g1_flat_frame"
    attach_frame.pos = [0.0, 0.0, 0.0]
    spec.attach(g1_second, prefix="flat_", frame=attach_frame)

    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    # Right G1 pushing the articulated green cart at (0, 0)
    _pose_g1(m, d, "", (0.0, 0.0, 0.795), yaw_rad=0.0, pushing_cart=True, stride_sign=1.0)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "tier2_cart_slide_x")
    if cid >= 0:
        d.qpos[m.jnt_qposadr[cid]] = -0.26

    # Left G1 free-walking tightly beside the cart-pushing G1 so both robots fill the frame!
    _pose_g1(m, d, "flat_", (-0.16, -0.84, 0.795), yaw_rad=0.18, pushing_cart=False, stride_sign=-1.0)

    mujoco.mj_forward(m, d)

    # Exact target slot ratio: 3.16 / 2.12 = 1.4906 -> 1192 x 800 (tight heroic framing, minimal sky!)
    renderer = mujoco.Renderer(m, height=800, width=1192)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.22, -0.34, 0.68]
    cam.distance = 2.24
    cam.azimuth = 118
    cam.elevation = -22

    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False

    renderer.update_scene(d, camera=cam, scene_option=opt)
    rgb = renderer.render()
    renderer.close()

    out_p = OUT_DIR / "hero_b0_flat_cart.png"
    Image.fromarray(rgb).save(out_p)
    print(f"Rendered -> {out_p} ({rgb.shape})")
    return out_p


def render_hero_b1_rough() -> Path:
    """Real MuJoCo 3D render of Bucket 1 (Rough): crisp sculpted heightfield, zero midair props."""
    from humalab.terrain.heightfield import (
        HeightfieldTerrainCfg,
        build_multi_terrain_heightfield,
        inject_heightfield_into_spec,
    )

    spec = mujoco.MjSpec.from_file(str(G1_XML))
    _configure_studio_visuals(spec, width=1800, height=900)

    tcfg = HeightfieldTerrainCfg(kind="rough", rough_amplitude=0.085, seed=42)
    z_map, half_x, half_y = build_multi_terrain_heightfield(tcfg)
    inject_heightfield_into_spec(spec, tcfg, z_map, half_x, half_y)

    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_HFIELD:
            g.material = "studio_grid_mat"
            g.rgba = [0.78, 0.77, 0.88, 1.0]

    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    rx, ry, rz = 2.8, 2.2, 0.84
    _pose_g1(m, d, "", (rx, ry, rz), yaw_rad=0.10, pushing_cart=False, stride_sign=1.0)
    mujoco.mj_forward(m, d)

    # Exact target slot ratio: 2.54 / 2.12 = 1.1981 -> 958 x 800 (big heroic G1 filling ~84% height!)
    renderer = mujoco.Renderer(m, height=800, width=958)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [rx + 0.04, ry, 0.75]
    cam.distance = 1.82
    cam.azimuth = 130
    cam.elevation = -21

    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False

    renderer.update_scene(d, camera=cam, scene_option=opt)
    rgb = renderer.render()
    renderer.close()

    out_p = OUT_DIR / "hero_b1_rough.png"
    Image.fromarray(rgb).save(out_p)
    print(f"Rendered -> {out_p} ({rgb.shape})")
    return out_p


def render_hero_b2_box12() -> Path:
    """Real MuJoCo 3D render of Bucket 2 (Box12): true flat floor + 12 active clutter boxes."""
    from humalab.core.sim_env import _inject_tier1_and_tier2_props

    spec = mujoco.MjSpec.from_file(str(G1_XML))
    _configure_studio_visuals(spec, width=1800, height=900)

    grd = spec.worldbody.add_geom()
    grd.name = "flat_studio_ground"
    grd.type = mujoco.mjtGeom.mjGEOM_PLANE
    grd.size = [12.0, 12.0, 0.05]
    grd.material = "studio_grid_mat"

    _inject_tier1_and_tier2_props(spec, num_box_slots=12, with_cart=False)

    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    _pose_g1(m, d, "", (0.0, 0.0, 0.795), yaw_rad=0.05, pushing_cart=False, stride_sign=1.0)

    offsets = [
        (0.48, -0.38), (0.50, 0.04), (0.46, 0.40),
        (0.82, -0.44), (0.80, -0.05), (0.84, 0.34),
        (-0.46, -0.40), (-0.44, 0.38), (0.06, -0.52),
        (0.08, 0.52), (1.08, -0.20), (1.06, 0.20),
    ]
    yaws = [0.22, -0.35, 0.48, 0.12, -0.58, 0.31, 0.44, -0.24, 0.16, -0.42, 0.56, -0.15]
    for s, (ox, oy) in enumerate(offsets):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"tier1_box_free_{s}")
        if jid >= 0:
            adr = m.jnt_qposadr[jid]
            th = yaws[s] / 2.0
            d.qpos[adr : adr + 3] = [ox, oy, 0.16]
            d.qpos[adr + 3 : adr + 7] = [np.cos(th), 0.0, 0.0, np.sin(th)]

    mujoco.mj_forward(m, d)

    # Exact target slot ratio: 2.60 / 2.12 = 1.2264 -> 981 x 800 (tight heroic close-up!)
    renderer = mujoco.Renderer(m, height=800, width=981)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.20, 0.0, 0.56]
    cam.distance = 2.34
    cam.azimuth = 128
    cam.elevation = -25

    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False

    renderer.update_scene(d, camera=cam, scene_option=opt)
    rgb = renderer.render()
    renderer.close()

    out_p = OUT_DIR / "hero_b2_box12.png"
    Image.fromarray(rgb).save(out_p)
    print(f"Rendered -> {out_p} ({rgb.shape})")
    return out_p


def main() -> None:
    render_hero_unified_midair()
    render_hero_b0_flat_cart()
    render_hero_b1_rough()
    render_hero_b2_box12()


if __name__ == "__main__":
    main()
