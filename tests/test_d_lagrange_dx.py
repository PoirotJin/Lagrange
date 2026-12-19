"""Route D Unit & Integration Tests: lagrange CLI, doctor, flat task registry, and Viser geometry extraction."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lagrange.cli import build_parser, main
from lagrange.doctor import collect_doctor_report, format_doctor_report
from lagrange.tasks import get_task, list_tasks
from lagrange.viewer.viser_viewer import extract_mujoco_visual_geoms


def test_task_registry_and_cli_list() -> None:
    tasks = list_tasks()
    names = {t.name for t in tasks}
    expected = {"g1-flat", "g1-4topo", "go1-rough", "franka-clutter", "multi-embodiment"}
    assert expected.issubset(names), f"Missing built-in tasks: {expected - names}"
    assert get_task("g1-4topo").num_buckets == 3
    assert get_task("franka-clutter").heterogeneous is True
    assert main(["list"]) == 0
    print(f"[PASS] Task registry & `lagrange list` ({len(tasks)} tasks)")


def test_doctor_report() -> None:
    rep = collect_doctor_report(task_name=None, probe_gpu=False)
    assert rep["import_isolated"] is True, f"Import isolation failed: {rep['humalab_file']}"
    if (ROOT / ".git").exists():
        assert rep["git"]["sha"], "Expected non-empty git sha"
    txt = format_doctor_report(rep)
    assert "Lagrange Runtime Doctor" in txt
    assert main(["doctor"]) == 0
    print(f"[PASS] `lagrange doctor` (sha={rep['git']['sha']}, branch={rep['git']['branch']})")


def test_cli_parser_subcommands() -> None:
    p = build_parser()
    for argv in (
        ["doctor", "--json"],
        ["list"],
        ["train", "g1-4topo", "--num-envs", "4096", "--iters", "10"],
        ["eval", "g1-4topo", "--ckpt", "a.pt", "--steps", "100", "--json"],
        ["export", "--ckpt", "a.pt", "--out-dir", "b", "--real-preset"],
        ["sim2sim", "--bundle", "b", "--delay", "1"],
        ["play", "g1-4topo", "--topology", "cart", "--port", "8080", "--no-follow"],
        ["play", "--xml", "/tmp/robot.xml", "--port", "8081", "--no-arrows"],
    ):
        ns = p.parse_args(argv)
        assert ns.command == argv[0]
    print("[PASS] CLI parser covers all 7 subcommands cleanly (including eval & play --xml)")


def test_viser_geom_extraction_cpu_if_assets_present() -> None:
    from humalab.assets.paths import inspect_builtin_assets

    manifest = inspect_builtin_assets(include_sha256=False)
    if manifest["unitree_g1_29dof"]["status"] != "OK" or manifest["franka_panda"]["status"] != "OK":
        print("[SKIP] Assets not present on this host; skipping CPU play geom extraction")
        return
    for tname, topo in (("g1-4topo", "cart"), ("g1-4topo", "rough"), ("franka-clutter", "pile16")):
        spec = get_task(tname)
        env = spec.build_cpu_play_env_fn(topology=topo, seed=42)
        geoms = extract_mujoco_visual_geoms(env.mjm)
        assert len(geoms) >= 10, f"Expected >=10 visual geoms for {tname}/{topo}, got {len(geoms)}"
        print(f"[PASS] Viser geom extraction: {tname}/{topo} -> {len(geoms)} meshes/primitives")


def test_viser_arrows_and_menagerie_xml_loader() -> None:
    import tempfile
    import mujoco
    import numpy as np
    from lagrange.eval_runner import format_eval_table
    from lagrange.viewer.viser_viewer import extract_velocity_and_contact_segments, load_menagerie_xml_model

    xml_str = """
    <mujoco model="box_drop_test">
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1" rgba="0.8 0.8 0.8 1"/>
        <body name="box" pos="0 0 0.10">
          <freejoint/>
          <geom name="box_g" type="box" size="0.1 0.1 0.1" mass="2.0" rgba="0.2 0.6 0.9 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    with tempfile.TemporaryDirectory() as tmp:
        xp = Path(tmp) / "box_drop.xml"
        xp.write_text(xml_str, encoding="utf-8")
        mjm, mjd = load_menagerie_xml_model(xp)
        for _ in range(10):
            mujoco.mj_step(mjm, mjd)
        segs = extract_velocity_and_contact_segments(
            mjm,
            mjd,
            root_pos=np.array([0.0, 0.0, 0.1], dtype=np.float32),
            root_vel_w=np.array([0.5, 0.0, 0.0], dtype=np.float32),
            cmd_vel_w=np.array([0.65, 0.0, 0.0], dtype=np.float32),
        )
        assert segs["vel_arrow"].shape == (1, 2, 3)
        assert segs["cmd_arrow"].shape == (1, 2, 3)
        assert segs["contact_arrows"].ndim == 3 and segs["contact_arrows"].shape[0] >= 1
    tbl = format_eval_table({
        "task": "g1-4topo", "policy": "test", "steps": 100, "cmd_vx": 0.65,
        "topologies": {"flat": {"return": 10.0, "alive_pct": 100.0, "forward_m": 1.2, "cmd_achievement_ratio": 0.92, "vel_rmse_mps": 0.1, "passes_locomotion_gate": True}},
    })
    assert "PASS" in tbl and "g1-4topo" in tbl
    print(f"[PASS] Viser velocity/contact arrows (n_contacts={segs['contact_arrows'].shape[0]}), Menagerie XML loader & eval formatter")


if __name__ == "__main__":
    test_task_registry_and_cli_list()
    test_doctor_report()
    test_cli_parser_subcommands()
    test_viser_arrows_and_menagerie_xml_loader()
    test_viser_geom_extraction_cpu_if_assets_present()
    print("\nALL ROUTE D LAGRANGE DX TESTS PASSED!")
