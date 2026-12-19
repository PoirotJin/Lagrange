"""Lightweight Interactive Browser 3D Viewer for Lagrange (powered by `viser` + `mujoco`).

Works locally on Mac OR over SSH port-forwarding from GPU servers:
  ssh -L 8080:localhost:8080 <gpu-host>
  lagrange play g1-4topo --topology cart --ckpt /path/to/ckpt_or_bundle --port 8080

Pure-NumPy primitive mesh builder (box, sphere, capsule, cylinder, heightfield, MuJoCo mesh) —
zero `trimesh` / OpenGL / X11 display dependency required!
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np


def _rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q.astype(np.float32)


def _box_mesh(hx: float, hy: float, hz: float) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz],  [hx, -hy, hz],  [hx, hy, hz],  [-hx, hy, hz],
    ], dtype=np.float32)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=np.uint32)
    return v, f


def _sphere_mesh(r: float, rings: int = 10, sectors: int = 14) -> Tuple[np.ndarray, np.ndarray]:
    verts = []
    for i in range(rings + 1):
        phi = math.pi * i / rings
        for j in range(sectors):
            theta = 2.0 * math.pi * j / sectors
            verts.append([r * math.sin(phi) * math.cos(theta), r * math.sin(phi) * math.sin(theta), r * math.cos(phi)])
    faces = []
    for i in range(rings):
        for j in range(sectors):
            jn = (j + 1) % sectors
            a, b = i * sectors + j, i * sectors + jn
            c, d = (i + 1) * sectors + j, (i + 1) * sectors + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.uint32)


def _cylinder_mesh(r: float, half_h: float, segs: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, -half_h], [0.0, 0.0, half_h]]
    for j in range(segs):
        th = 2.0 * math.pi * j / segs
        verts.append([r * math.cos(th), r * math.sin(th), -half_h])
        verts.append([r * math.cos(th), r * math.sin(th), half_h])
    faces = []
    for j in range(segs):
        jn = (j + 1) % segs
        b0, t0 = 2 + 2 * j, 3 + 2 * j
        b1, t1 = 2 + 2 * jn, 3 + 2 * jn
        faces.extend([[0, b1, b0], [1, t0, t1], [b0, b1, t1], [b0, t1, t0]])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.uint32)


def _capsule_mesh(r: float, half_h: float, segs: int = 12, hemi: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    z_rings: List[Tuple[float, float]] = []
    for i in range(hemi + 1):
        phi = -0.5 * math.pi + 0.5 * math.pi * (i / hemi)
        z_rings.append((r * math.cos(phi), -half_h + r * math.sin(phi)))
    for i in range(hemi + 1):
        phi = 0.5 * math.pi * (i / hemi)
        z_rings.append((r * math.cos(phi), half_h + r * math.sin(phi)))
    verts = []
    for rad, z in z_rings:
        for j in range(segs):
            th = 2.0 * math.pi * j / segs
            verts.append([rad * math.cos(th), rad * math.sin(th), z])
    faces = []
    nr = len(z_rings)
    for i in range(nr - 1):
        for j in range(segs):
            jn = (j + 1) % segs
            a, b = i * segs + j, i * segs + jn
            c, d = (i + 1) * segs + j, (i + 1) * segs + jn
            faces.append([a, b, d])
            faces.append([a, d, c])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.uint32)


def _hfield_mesh(mjm: mujoco.MjModel, hid: int, max_grid: int = 80) -> Tuple[np.ndarray, np.ndarray]:
    nrow = int(mjm.hfield_nrow[hid])
    ncol = int(mjm.hfield_ncol[hid])
    adr = int(mjm.hfield_adr[hid])
    sx, sy, sz, _ = [float(x) for x in mjm.hfield_size[hid]]
    hdata = mjm.hfield_data[adr : adr + nrow * ncol].reshape(nrow, ncol)
    step_r = max(1, nrow // max_grid)
    step_c = max(1, ncol // max_grid)
    sub = hdata[::step_r, ::step_c]
    sr, sc = sub.shape
    xs = np.linspace(-sx, sx, sc, dtype=np.float32)
    ys = np.linspace(-sy, sy, sr, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = (sub * sz).astype(np.float32)
    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    faces = []
    for r in range(sr - 1):
        for c in range(sc - 1):
            a = r * sc + c
            b = a + 1
            d = a + sc
            e = d + 1
            faces.append([a, b, e])
            faces.append([a, e, d])
    return verts, np.asarray(faces, dtype=np.uint32)


def extract_mujoco_visual_geoms(mjm: mujoco.MjModel) -> List[Dict[str, Any]]:
    """Extract all renderable MuJoCo geoms as `(geom_id, name, vertices, faces, color_rgb)`."""
    out: List[Dict[str, Any]] = []
    for gid in range(int(mjm.ngeom)):
        gtype = int(mjm.geom_type[gid])
        rgba = mjm.geom_rgba[gid]
        if float(rgba[3]) <= 0.02:
            continue
        size = mjm.geom_size[gid]
        verts: Optional[np.ndarray] = None
        faces: Optional[np.ndarray] = None

        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(mjm.geom_dataid[gid])
            if mid >= 0:
                vadr, vnum = int(mjm.mesh_vertadr[mid]), int(mjm.mesh_vertnum[mid])
                fadr, fnum = int(mjm.mesh_faceadr[mid]), int(mjm.mesh_facenum[mid])
                verts = mjm.mesh_vert[vadr : vadr + vnum].astype(np.float32)
                faces = mjm.mesh_face[fadr : fadr + fnum].astype(np.uint32)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            verts, faces = _box_mesh(float(size[0]), float(size[1]), float(size[2]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            verts, faces = _sphere_mesh(float(size[0]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            verts, faces = _cylinder_mesh(float(size[0]), float(size[1]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            verts, faces = _capsule_mesh(float(size[0]), float(size[1]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_HFIELD):
            hid = int(mjm.geom_dataid[gid])
            if hid >= 0:
                verts, faces = _hfield_mesh(mjm, hid)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            # Render clean finite floor tile
            verts, faces = _box_mesh(12.0, 12.0, 0.005)
            verts[:, 2] -= 0.005

        if verts is not None and faces is not None and len(verts) > 0 and len(faces) > 0:
            name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
            rgb = (int(np.clip(rgba[0], 0, 1) * 255), int(np.clip(rgba[1], 0, 1) * 255), int(np.clip(rgba[2], 0, 1) * 255))
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE) or gtype == int(mujoco.mjtGeom.mjGEOM_HFIELD):
                rgb = (185, 195, 210)
            out.append({"geom_id": gid, "name": name, "verts": verts, "faces": faces, "color": rgb})
    return out


def _load_play_policy(ckpt_or_bundle: Optional[str], obs_dim: int, act_dim: int, hidden_dims: List[int]) -> Tuple[str, Callable[[np.ndarray], np.ndarray]]:
    """Load an exported G1 bundle dir, an rsl_rl `.pt` checkpoint, or fallback smooth sine/zero controller."""
    if not ckpt_or_bundle:
        return "zero-hold", lambda obs: np.zeros(act_dim, dtype=np.float32)

    p = Path(ckpt_or_bundle)
    if p.is_dir() and (p / "deploy_spec.json").exists():
        from humalab.deploy.g1.exporter import load_exported_g1_policy

        fn, _, manifest = load_exported_g1_policy(p, backend="torchscript")
        return f"exported_bundle({manifest.get('spec_sha256', '')[:8]})", fn

    if p.is_file():
        import torch
        from humalab.deploy.g1.exporter import extract_rsl_rl_actor_weights

        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict") or ckpt
        actor_cfg = ckpt.get("rsl_cfg", {}).get("actor", {}) if isinstance(ckpt, dict) else {}
        hdims = actor_cfg.get("hidden_dims", hidden_dims)
        activation = str(
            actor_cfg.get("activation", ckpt.get("activation", "elu") if isinstance(ckpt, dict) else "elu")
        )
        mod, _ = extract_rsl_rl_actor_weights(
            sd, obs_dim=obs_dim, act_dim=act_dim, hidden_dims=list(hdims), activation=activation
        )

        def _run_ckpt(obs_1d: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                t = torch.from_numpy(np.asarray(obs_1d, dtype=np.float32).reshape(1, -1))
                return mod(t)[0].numpy()

        return f"checkpoint({p.name})", _run_ckpt

    raise FileNotFoundError(f"Policy checkpoint or bundle not found: {ckpt_or_bundle}")


def extract_velocity_and_contact_segments(
    mjm: mujoco.MjModel,
    mjd: mujoco.MjData,
    *,
    root_pos: Optional[np.ndarray] = None,
    root_vel_w: Optional[np.ndarray] = None,
    cmd_vel_w: Optional[np.ndarray] = None,
    force_scale: float = 0.0015,
    max_contacts: int = 48,
) -> Dict[str, np.ndarray]:
    """Compute 3D line-segment endpoints `(K, 2, 3)` for Viser velocity, command & contact-force arrows."""
    out: Dict[str, np.ndarray] = {}
    if root_pos is not None:
        p0 = np.asarray(root_pos, dtype=np.float32).reshape(3) + np.array([0.0, 0.0, 0.35], dtype=np.float32)
        if root_vel_w is not None:
            v = np.asarray(root_vel_w, dtype=np.float32).reshape(3)
            out["vel_arrow"] = np.stack([p0, p0 + 0.65 * v], axis=0)[None, :, :]
        if cmd_vel_w is not None:
            c = np.asarray(cmd_vel_w, dtype=np.float32).reshape(3)
            out["cmd_arrow"] = np.stack([p0, p0 + 0.65 * c], axis=0)[None, :, :]

    ncon = min(int(mjd.ncon), int(max_contacts))
    segs: List[np.ndarray] = []
    cf = np.zeros(6, dtype=np.float64)
    for i in range(ncon):
        mujoco.mj_contactForce(mjm, mjd, i, cf)
        fn = float(cf[0])
        if abs(fn) < 1e-3:
            continue
        con = mjd.contact[i]
        pos = np.asarray(con.pos, dtype=np.float32).reshape(3)
        normal = np.asarray(con.frame[:3], dtype=np.float32).reshape(3)
        length = float(np.clip(abs(fn) * force_scale, 0.04, 0.75))
        segs.append(np.stack([pos, pos + normal * length], axis=0))
    out["contact_arrows"] = np.asarray(segs, dtype=np.float32) if segs else np.zeros((0, 2, 3), dtype=np.float32)
    return out


def load_menagerie_xml_model(xml_path: str | Path) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """Load any MuJoCo Menagerie or standalone MJCF XML directly into (MjModel, MjData)."""
    p = Path(xml_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"MuJoCo XML not found: {p}")
    mjm = mujoco.MjModel.from_xml_path(str(p))
    mjd = mujoco.MjData(mjm)
    if mjm.nkey > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    else:
        mujoco.mj_resetData(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)
    return mjm, mjd


def launch_viser_play_xml(
    xml_path: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
    show_arrows: bool = True,
) -> None:
    """Direct Menagerie / MJCF XML browser preview in Viser (zero task wrapper needed)."""
    try:
        import viser
    except ImportError as exc:
        raise RuntimeError("Interactive browser viewer requires `viser`. Install with `pip install viser`.") from exc

    mjm, mjd = load_menagerie_xml_model(xml_path)
    server = viser.ViserServer(host=host, port=port)
    print(f"\n[Lagrange Viser XML Preview] Serving '{xml_path}' (nbody={mjm.nbody}, njnt={mjm.njnt}, nu={mjm.nu})", flush=True)
    print(f"  -> Open http://localhost:{port}\n", flush=True)

    server.scene.add_grid("/grid", width=16.0, height=16.0, position=(0.0, 0.0, 0.001))
    geom_handles: Dict[int, Any] = {}
    for g in extract_mujoco_visual_geoms(mjm):
        geom_handles[g["geom_id"]] = server.scene.add_mesh_simple(
            f"/mujoco/g_{g['geom_id']}_{g['name']}",
            vertices=g["verts"],
            faces=g["faces"],
            color=g["color"],
            flat_shading=False,
        )

    state = {"paused": False, "reset_req": False, "show_arrows": show_arrows}
    with server.gui.add_folder("Menagerie XML Preview"):
        chk_pause = server.gui.add_checkbox("Paused", initial_value=False)
        chk_arrows = server.gui.add_checkbox("Contact Force Arrows", initial_value=show_arrows)
        btn_reset = server.gui.add_button("Reset Keyframe/Default")
        hud = server.gui.add_markdown(f"Loaded `{Path(xml_path).name}`")

    @chk_pause.on_update
    def _(_) -> None:
        state["paused"] = bool(chk_pause.value)

    @chk_arrows.on_update
    def _(_) -> None:
        state["show_arrows"] = bool(chk_arrows.value)

    @btn_reset.on_click
    def _(_) -> None:
        state["reset_req"] = True

    dt = float(mjm.opt.timestep)
    substeps = max(1, int(round(0.02 / max(dt, 1e-4))))
    step_idx = 0
    try:
        while True:
            if state["reset_req"]:
                state["reset_req"] = False
                if mjm.nkey > 0:
                    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
                else:
                    mujoco.mj_resetData(mjm, mjd)
                mujoco.mj_forward(mjm, mjd)
                step_idx = 0
            if not state["paused"]:
                for _ in range(substeps):
                    mujoco.mj_step(mjm, mjd)
                step_idx += 1
            for gid, h in geom_handles.items():
                h.position = mjd.geom_xpos[gid].astype(np.float32)
                h.wxyz = _rotmat_to_wxyz(mjd.geom_xmat[gid].reshape(3, 3))
            if state["show_arrows"]:
                segs = extract_velocity_and_contact_segments(mjm, mjd)
                c_arr = segs["contact_arrows"]
                if len(c_arr) > 0:
                    server.scene.add_line_segments("/overlays/contacts", points=c_arr, colors=(255, 110, 40), line_width=3.0)
            if step_idx % 5 == 0:
                hud.content = f"**XML:** `{Path(xml_path).name}`  \n**Step:** `{step_idx}` | `ncon={int(mjd.ncon)}` | `nefc={int(mjd.nefc)}`"
            time.sleep(0.015)
    except KeyboardInterrupt:
        print("\n[Lagrange Viser XML Preview] Stopped cleanly.")


def launch_viser_play(
    task_name: str,
    *,
    topology: Optional[str] = None,
    ckpt: Optional[str] = None,
    host: str = "0.0.0.0",
    port: int = 8080,
    seed: int = 42,
    follow_camera: bool = True,
    show_arrows: bool = True,
    camera_preset: Optional[str] = None,
) -> None:
    """Launch live interactive browser 3D viewer for any registered Lagrange task."""
    try:
        import viser
    except ImportError as exc:
        raise RuntimeError(
            "Interactive browser viewer requires `viser`. Install it with:\n"
            "  pip install viser\n"
            "Then re-run `lagrange play ...`."
        ) from exc

    import torch
    from lagrange.tasks import get_task

    spec = get_task(task_name)
    cur_topo = topology or spec.topologies[0]
    env = spec.build_cpu_play_env_fn(topology=cur_topo, seed=seed)
    obs_t, _ = env.reset(seed=seed)

    pol_label, pol_fn = _load_play_policy(ckpt, obs_dim=int(env.num_obs), act_dim=int(env.num_actions), hidden_dims=spec.hidden_dims)

    server = viser.ViserServer(host=host, port=port)
    print(f"\n[Lagrange Viser Viewer] Serving task='{task_name}' (topo='{cur_topo}', policy='{pol_label}')", flush=True)
    print(f"  -> Open http://localhost:{port}  (on remote GPU: ssh -L {port}:localhost:{port} <host>)\n", flush=True)

    geom_handles: Dict[int, Any] = {}

    def _rebuild_scene(target_env) -> None:
        server.scene.reset()
        geom_handles.clear()
        server.scene.add_grid("/grid", width=16.0, height=16.0, position=(0.0, 0.0, 0.001))
        for g in extract_mujoco_visual_geoms(target_env.mjm):
            h = server.scene.add_mesh_simple(
                f"/mujoco/g_{g['geom_id']}_{g['name']}",
                vertices=g["verts"],
                faces=g["faces"],
                color=g["color"],
                flat_shading=False,
            )
            geom_handles[g["geom_id"]] = h

    def _sync_poses(target_env) -> None:
        mjd = target_env._cpu_datas[0]
        for gid, h in geom_handles.items():
            h.position = mjd.geom_xpos[gid].astype(np.float32)
            h.wxyz = _rotmat_to_wxyz(mjd.geom_xmat[gid].reshape(3, 3))

    _rebuild_scene(env)
    _sync_poses(env)

    # Optional onboard camera preview sensor (zero-OpenGL raycast preview in Viser sidebar)
    cam_sensor: Any = None
    cam_img_handle: Any = None
    if camera_preset:
        from lagrange.sensors import BucketCameraSensor, resolve_camera_preset

        cam_cfg = resolve_camera_preset(camera_preset, render_decimation=1)
        cam_sensor = BucketCameraSensor.from_env(env, cam_cfg)
        cam_sensor.capture(force=True)
        with server.gui.add_folder(f"Robot Camera ({camera_preset})"):
            cam_img_handle = server.gui.add_image(
                cam_sensor.render_preview_uint8(0),
                label=f"{cam_cfg.width}x{cam_cfg.height} ({cam_sensor.mode})",
            )

    # Interactive GUI controls
    state = {
        "paused": False,
        "step_once": False,
        "reset_req": False,
        "push_req": False,
        "new_topo": None,
        "follow_camera": bool(follow_camera),
        "show_arrows": bool(show_arrows),
    }
    with server.gui.add_folder("Lagrange Interactive Controls"):
        dd_topo = server.gui.add_dropdown("Topology / Bucket", options=tuple(spec.topologies), initial_value=cur_topo)
        sl_vx = server.gui.add_slider("Cmd vx (m/s)", min=-0.5, max=1.5, step=0.05, initial_value=0.65)
        sl_vy = server.gui.add_slider("Cmd vy (m/s)", min=-0.5, max=0.5, step=0.05, initial_value=0.0)
        sl_wz = server.gui.add_slider("Cmd yaw (rad/s)", min=-1.0, max=1.0, step=0.05, initial_value=0.0)
        chk_pause = server.gui.add_checkbox("Paused", initial_value=False)
        chk_follow = server.gui.add_checkbox("Camera Follow", initial_value=bool(follow_camera))
        chk_arrows = server.gui.add_checkbox("Velocity & Contact Arrows", initial_value=bool(show_arrows))
        btn_step = server.gui.add_button("Step Once")
        btn_reset = server.gui.add_button("Reset Env")
        btn_push = server.gui.add_button("Apply Lateral Push (+0.5 m/s)")
        hud = server.gui.add_markdown("Initializing telemetry...")

    @dd_topo.on_update
    def _(_) -> None:
        state["new_topo"] = dd_topo.value

    @chk_pause.on_update
    def _(_) -> None:
        state["paused"] = bool(chk_pause.value)

    @chk_follow.on_update
    def _(_) -> None:
        state["follow_camera"] = bool(chk_follow.value)

    @chk_arrows.on_update
    def _(_) -> None:
        state["show_arrows"] = bool(chk_arrows.value)

    @btn_step.on_click
    def _(_) -> None:
        state["step_once"] = True

    @btn_reset.on_click
    def _(_) -> None:
        state["reset_req"] = True

    @btn_push.on_click
    def _(_) -> None:
        state["push_req"] = True

    prev_root_xy: Optional[np.ndarray] = None
    step_idx = 0
    t_prev = time.perf_counter()
    try:
        while True:
            if state["new_topo"] is not None:
                cur_topo = state["new_topo"]
                state["new_topo"] = None
                env = spec.build_cpu_play_env_fn(topology=cur_topo, seed=seed)
                obs_t, _ = env.reset(seed=seed)
                _rebuild_scene(env)
                _sync_poses(env)
                if camera_preset:
                    from lagrange.sensors import BucketCameraSensor, resolve_camera_preset

                    cam_sensor = BucketCameraSensor.from_env(env, resolve_camera_preset(camera_preset, render_decimation=1))
                    cam_sensor.capture(force=True)
                    if cam_img_handle is not None:
                        cam_img_handle.image = cam_sensor.render_preview_uint8(0)
                prev_root_xy = None
                step_idx = 0

            if state["reset_req"]:
                state["reset_req"] = False
                obs_t, _ = env.reset(seed=seed)
                _sync_poses(env)
                prev_root_xy = None
                step_idx = 0

            if state["push_req"]:
                state["push_req"] = False
                if env.cfg.robot.floating_base:
                    env._cpu_datas[0].qvel[env.root_qvel_adr + 1] += 0.5

            if (not state["paused"]) or state["step_once"]:
                state["step_once"] = False
                if getattr(env, "command_manager", None) is not None:
                    env.command_manager.commands[:, 0] = float(sl_vx.value)
                    env.command_manager.commands[:, 1] = float(sl_vy.value)
                    env.command_manager.commands[:, 2] = float(sl_wz.value)
                    env._cur_add_noise = False
                    obs_t = env.obs_manager.compute_all(env, add_noise=False)["policy"]
                act_np = pol_fn(obs_t[0].detach().cpu().numpy())
                act_t = torch.from_numpy(act_np).unsqueeze(0).float()
                obs_t, rew_t, term_t, trunc_t, _ = env.step(act_t)
                _sync_poses(env)
                step_idx += 1

                mjd = env._cpu_datas[0]
                if env.cfg.robot.floating_base:
                    rpos = env.root_pos[0].detach().cpu().numpy().astype(np.float32)
                    rvel_w = mjd.qvel[env.root_qvel_adr : env.root_qvel_adr + 3].astype(np.float32)
                    # Smooth camera follow: shift client camera & look_at by robot xy delta
                    if state["follow_camera"]:
                        cur_xy = rpos[:2].copy()
                        if prev_root_xy is not None:
                            dxy = cur_xy - prev_root_xy
                            if float(np.linalg.norm(dxy)) < 1.5:
                                for cl in server.get_clients().values():
                                    cl.camera.position = (
                                        float(cl.camera.position[0] + dxy[0]),
                                        float(cl.camera.position[1] + dxy[1]),
                                        float(cl.camera.position[2]),
                                    )
                                    cl.camera.look_at = (
                                        float(cl.camera.look_at[0] + dxy[0]),
                                        float(cl.camera.look_at[1] + dxy[1]),
                                        float(cl.camera.look_at[2]),
                                    )
                        prev_root_xy = cur_xy
                else:
                    rpos = None
                    rvel_w = None

                if state["show_arrows"] and step_idx % 2 == 0:
                    cmd_w = None
                    if env.cfg.robot.floating_base and getattr(env, "command_manager", None) is not None:
                        q_wxyz = mjd.qpos[env.root_qpos_adr + 3 : env.root_qpos_adr + 7]
                        rmat = np.zeros(9, dtype=np.float64)
                        mujoco.mju_quat2Mat(rmat, q_wxyz)
                        cmd_b = np.array([float(sl_vx.value), float(sl_vy.value), 0.0], dtype=np.float64)
                        cmd_w = (rmat.reshape(3, 3) @ cmd_b).astype(np.float32)
                    segs = extract_velocity_and_contact_segments(
                        env.mjm, mjd, root_pos=rpos, root_vel_w=rvel_w, cmd_vel_w=cmd_w
                    )
                    if "vel_arrow" in segs:
                        server.scene.add_line_segments("/overlays/vel_arrow", points=segs["vel_arrow"], colors=(40, 210, 255), line_width=4.0)
                    if "cmd_arrow" in segs:
                        server.scene.add_line_segments("/overlays/cmd_arrow", points=segs["cmd_arrow"], colors=(60, 230, 90), line_width=4.0)
                    if len(segs["contact_arrows"]) > 0:
                        server.scene.add_line_segments("/overlays/contacts", points=segs["contact_arrows"], colors=(255, 110, 40), line_width=3.0)

                if step_idx % 5 == 0:
                    if cam_sensor is not None and cam_img_handle is not None:
                        cam_sensor.capture(force=True)
                        cam_img_handle.image = cam_sensor.render_preview_uint8(0)
                    now = time.perf_counter()
                    hz = 5.0 / max(1e-6, now - t_prev)
                    t_prev = now
                    vx_now = float(env.root_lin_vel_b[0, 0].item()) if env.cfg.robot.floating_base else 0.0
                    rz_now = float(env.root_pos[0, 2].item()) if env.cfg.robot.floating_base else 0.0
                    hud.content = (
                        f"**Task:** `{task_name}` (`{cur_topo}`)  \n"
                        f"**Policy:** `{pol_label}`  \n"
                        f"**Step:** `{step_idx}` (`{hz:.1f} Hz`)  \n"
                        f"**Contacts / Constraints:** `ncon={int(mjd.ncon)}` / `nefc={int(mjd.nefc)}`  \n"
                        f"**Root vx / z:** `{vx_now:.2f} m/s` (cmd `{sl_vx.value:.2f}`) | `z={rz_now:.2f} m`  \n"
                        f"**Step Reward:** `{float(rew_t[0].item()):.3f}`"
                    )
            time.sleep(max(0.002, float(env.dt) * 0.5))
    except KeyboardInterrupt:
        print("\n[Lagrange Viser Viewer] Stopped cleanly.")
