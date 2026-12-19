"""Lagrange CLI (`lagrange doctor | list | train | eval | export | sim2sim | play`).

Zero-boilerplate command-line UX layered cleanly on top of `humalab/` core.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional


def _cmd_doctor(args: argparse.Namespace) -> int:
    from lagrange.doctor import collect_doctor_report, format_doctor_report

    rep = collect_doctor_report(task_name=args.task, probe_gpu=args.probe, num_envs=args.num_envs)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_doctor_report(rep))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    from lagrange.tasks import list_tasks

    tasks = list_tasks()
    print(f"{'Task':18s} {'Robot':16s} {'Buckets':>7s} {'Default N':>9s}  Description")
    print("-" * 96)
    for t in tasks:
        print(f"{t.name:18s} {t.robot:16s} {t.num_buckets:7d} {t.default_num_envs:9d}  {t.description}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from lagrange.training import load_train_config, run_training_session

    cfg = load_train_config(args.config, overrides=args.set or ())
    if args.task:
        cfg.task = args.task
    if args.num_envs is not None:
        cfg.num_envs = int(args.num_envs)
    if args.iters is not None:
        cfg.iters = int(args.iters)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.device is not None:
        cfg.device = str(args.device)
    if args.fault_mode is not None:
        cfg.fault_mode = str(args.fault_mode)
    if args.no_autocal:
        cfg.auto_calibrate = False
    if args.strict_git:
        cfg.strict_git = True
    if args.out_dir is not None:
        cfg.out_dir = str(args.out_dir)
    if args.run_name is not None:
        cfg.run_name = str(args.run_name)
    if args.resume is not None:
        cfg.resume = str(args.resume)
    if args.save_interval is not None:
        cfg.logging.save_interval = int(args.save_interval)
    if args.eval_interval is not None:
        cfg.logging.eval_interval = int(args.eval_interval)
    if args.eval_steps is not None:
        cfg.logging.eval_steps = int(args.eval_steps)
    if args.max_vram_mb is not None:
        cfg.guard.max_vram_mb = float(args.max_vram_mb)
    if args.no_tensorboard:
        cfg.logging.tensorboard = False

    run_training_session(cfg)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    import torch
    from humalab.assets.paths import BUILTIN_ASSET_CATALOG
    from humalab.deploy.g1.exporter import export_g1_policy_bundle
    from humalab.deploy.g1.spec import G1RealOverlayCfg, build_g1_deploy_spec
    from lagrange.tasks.builtins import resolve_robot_xml

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict") or ckpt
    obs_dim = ckpt.get("obs_dim")
    obs_dim_int = int(obs_dim) if obs_dim is not None else None
    actor_cfg = ckpt.get("rsl_cfg", {}).get("actor", {}) if isinstance(ckpt, dict) else {}
    hdims = list(actor_cfg.get("hidden_dims", [256, 256, 128]))
    activation = str(actor_cfg.get("activation", ckpt.get("activation", "elu") if isinstance(ckpt, dict) else "elu"))

    robot_variant = str(args.robot)
    if robot_variant == "auto":
        task_name = str(ckpt.get("task", "")).lower()
        act_dim = ckpt.get("act_dim") or ckpt.get("num_actions")
        if "casbot02-27dof" in task_name or "casbot02_27dof" in task_name or (act_dim is not None and int(act_dim) == 27):
            robot_variant = "casbot02_27dof"
        elif "casbot02-23dof" in task_name or "casbot02_23dof" in task_name or (act_dim is not None and int(act_dim) == 21):
            robot_variant = "casbot02_23dof"
        elif "23dof" in task_name or (act_dim is not None and int(act_dim) == 23) or obs_dim_int in (78, 80):
            robot_variant = "g1_23dof"
        else:
            robot_variant = "g1_29dof"

    if args.xml:
        xml = args.xml
    elif robot_variant == "casbot02_27dof":
        xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_27dof"])
    elif robot_variant == "casbot02_23dof":
        xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_23dof"])
    elif robot_variant == "g1_23dof":
        xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_23dof"])
    else:
        xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_29dof"])

    overlay = G1RealOverlayCfg.real_hardware_preset() if args.real_preset else G1RealOverlayCfg()
    spec = build_g1_deploy_spec(
        xml,
        obs_dim=obs_dim_int,
        robot_variant=robot_variant,
        obs_mode=args.obs_mode,
        use_gait_phase=(not args.no_gait_phase),
        overlay=overlay,
    )

    manifest = export_g1_policy_bundle(
        actor_state_dict=sd,
        spec=spec,
        out_dir=args.out_dir,
        hidden_dims=hdims,
        activation=activation,
        training_metadata=ckpt.get("provenance", {"source_ckpt": str(ckpt_path)}),
        checkpoint_path=ckpt_path,
        export_onnx=(not args.no_onnx),
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_sim2sim(args: argparse.Namespace) -> int:
    from humalab.assets.paths import BUILTIN_ASSET_CATALOG
    from humalab.deploy.g1.sim2sim_verify import verify_g1_bundle_sim2sim
    from lagrange.tasks.builtins import resolve_robot_xml

    xml = args.xml
    if xml is None:
        spec_file = Path(args.bundle) / "deploy_spec.json"
        if spec_file.exists():
            spec_d = json.loads(spec_file.read_text(encoding="utf-8"))
            rname = str(spec_d.get("robot_name", "")).lower()
            if "casbot02_27dof" in rname:
                xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_27dof"])
            elif "casbot02_23dof" in rname or "casbot" in rname:
                xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["casbot02_23dof"])
            elif int(spec_d.get("num_actions", 29)) == 23 or "23dof" in rname:
                xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_23dof"])
        if xml is None:
            xml = resolve_robot_xml(BUILTIN_ASSET_CATALOG["unitree_g1_29dof"])

    res = verify_g1_bundle_sim2sim(
        bundle_dir=args.bundle,
        xml_path=xml,
        backend=args.backend,
        cmd_vx=args.cmd_vx,
        horizon_steps=args.steps,
        action_delay_steps=args.delay,
        motor_strength_scale=args.motor_scale,
        terrain_kind=args.terrain,
        strict_proprioceptive=args.strict_proprio,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("passes_locomotion_gate") and not res.get("estop_tripped") else 2


def _cmd_eval(args: argparse.Namespace) -> int:
    from lagrange.eval_runner import evaluate_task_cpu, format_eval_table

    topos = [t.strip() for t in args.topologies.split(",") if t.strip()] if args.topologies else None
    rep = evaluate_task_cpu(
        args.task,
        ckpt=args.ckpt,
        topologies=topos,
        steps=args.steps,
        cmd_vx=args.cmd_vx,
        seed=args.seed,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_eval_table(rep))
    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    from lagrange.viewer.viser_viewer import launch_viser_play, launch_viser_play_xml

    if args.xml:
        launch_viser_play_xml(
            args.xml,
            host=args.host,
            port=args.port,
            show_arrows=(not args.no_arrows),
        )
        return 0
    if not args.task:
        raise SystemExit("`lagrange play` requires either a task name or `--xml <path/to/model.xml>`.")
    launch_viser_play(
        args.task,
        topology=args.topology,
        ckpt=args.ckpt,
        host=args.host,
        port=args.port,
        seed=args.seed,
        follow_camera=(not args.no_follow),
        show_arrows=(not args.no_arrows),
        camera_preset=args.camera,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lagrange",
        description="Lagrange — Heterogeneous & Reliable GPU Simulation Runtime for Robot Learning",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect GPU, MJWarp, Git worktree, assets & optional live bucket probe")
    p_doc.add_argument("--task", type=str, default=None, help="Optional task name to probe live on GPU")
    p_doc.add_argument("--probe", action="store_true", help="Run live GPU bucket allocation probe")
    p_doc.add_argument("--num-envs", type=int, default=4096)
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_ls = sub.add_parser("list", help="List built-in Lagrange tasks")
    p_ls.set_defaults(func=_cmd_list)

    p_tr = sub.add_parser("train", help="Train a task with TensorBoard/JSONL logging, full checkpoints, --resume, and YAML/CLI config")
    p_tr.add_argument("task", type=str, nargs="?", default=None, help="Built-in task name (optional if set in --config)")
    p_tr.add_argument("--config", type=str, default=None, help="Path to YAML or JSON training config file")
    p_tr.add_argument("--set", action="append", default=[], help="Override config field via dot-path (e.g. --set ppo.learning_rate=3e-4)")
    p_tr.add_argument("--resume", type=str, default=None, help="Checkpoint .pt file or run directory to resume from")
    p_tr.add_argument("--num-envs", type=int, default=None)
    p_tr.add_argument("--iters", type=int, default=None)
    p_tr.add_argument("--seed", type=int, default=None)
    p_tr.add_argument("--device", type=str, default=None)
    p_tr.add_argument("--fault-mode", type=str, default=None, choices=["strict", "compat_timeout", "validity_aware"])
    p_tr.add_argument("--no-autocal", action="store_true")
    p_tr.add_argument("--strict-git", action="store_true")
    p_tr.add_argument("--out-dir", type=str, default=None)
    p_tr.add_argument("--run-name", type=str, default=None)
    p_tr.add_argument("--save-interval", type=int, default=None, help="Periodic full checkpoint interval (iterations)")
    p_tr.add_argument("--eval-interval", type=int, default=None, help="Periodic CPU MuJoCo evaluation interval (0=disabled)")
    p_tr.add_argument("--eval-steps", type=int, default=None, help="Control steps per periodic CPU eval episode")
    p_tr.add_argument("--max-vram-mb", type=float, default=None, help="Hard VRAM cap (MB) enforced by Stage-2 MonotonicHighWaterGuard")
    p_tr.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard logging (JSONL remains enabled)")
    p_tr.set_defaults(func=_cmd_train)

    p_ex = sub.add_parser("export", help="Export a trained G1 (23/29-DoF) checkpoint to TorchScript + NumPy + ONNX + unitree_rl_mjlab deploy.yaml")
    p_ex.add_argument("--ckpt", type=str, required=True)
    p_ex.add_argument("--out-dir", type=str, required=True)
    p_ex.add_argument("--xml", type=str, default=None)
    p_ex.add_argument("--robot", type=str, default="auto", choices=["auto", "g1_23dof", "g1_29dof", "casbot02_23dof", "casbot02_27dof"])
    p_ex.add_argument("--obs-mode", type=str, default=None, choices=["proprio_mjlab", "proprio_scaled", "legacy_115"])
    p_ex.add_argument("--no-gait-phase", action="store_true", help="Exclude 2-D gait_phase from proprioceptive layout")
    p_ex.add_argument("--real-preset", action="store_true", help="Attach real-hardware DR/safety overlay preset")
    p_ex.add_argument("--no-onnx", action="store_true")
    p_ex.set_defaults(func=_cmd_export)

    p_s2s = sub.add_parser("sim2sim", help="Verify an exported G1 (23/29-DoF) policy bundle in pure-CPU MuJoCo with hardware safety shield")
    p_s2s.add_argument("--bundle", type=str, required=True)
    p_s2s.add_argument("--xml", type=str, default=None)
    p_s2s.add_argument("--backend", type=str, default="torchscript", choices=["torchscript", "numpy", "onnx"])
    p_s2s.add_argument("--terrain", type=str, default="flat", choices=["flat", "rough"])
    p_s2s.add_argument("--cmd-vx", type=float, default=0.65)
    p_s2s.add_argument("--steps", type=int, default=250)
    p_s2s.add_argument("--delay", type=int, default=1)
    p_s2s.add_argument("--motor-scale", type=float, default=1.0)
    p_s2s.add_argument("--strict-proprio", action="store_true", help="Refuse any legacy privileged obs fallback")
    p_s2s.set_defaults(func=_cmd_sim2sim)

    p_ev = sub.add_parser("eval", help="Evaluate any task + checkpoint/bundle on independent CPU MuJoCo 4.1.0")
    p_ev.add_argument("task", type=str)
    p_ev.add_argument("--ckpt", type=str, default=None, help="Checkpoint .pt file or exported bundle directory")
    p_ev.add_argument("--topologies", type=str, default=None, help="Comma-separated topology subset")
    p_ev.add_argument("--steps", type=int, default=250)
    p_ev.add_argument("--cmd-vx", type=float, default=0.65)
    p_ev.add_argument("--seed", type=int, default=999)
    p_ev.add_argument("--out-json", type=str, default=None)
    p_ev.add_argument("--json", action="store_true")
    p_ev.set_defaults(func=_cmd_eval)

    p_pl = sub.add_parser("play", help="Launch interactive browser 3D Viser viewer for any task, checkpoint, or Menagerie XML")
    p_pl.add_argument("task", type=str, nargs="?", default=None)
    p_pl.add_argument("--xml", type=str, default=None, help="Direct MuJoCo Menagerie / MJCF XML path to preview")
    p_pl.add_argument("--topology", type=str, default=None)
    p_pl.add_argument("--ckpt", type=str, default=None)
    p_pl.add_argument("--host", type=str, default="0.0.0.0")
    p_pl.add_argument("--port", type=int, default=8080)
    p_pl.add_argument("--seed", type=int, default=42)
    p_pl.add_argument("--no-follow", action="store_true", help="Disable smooth camera-follow mode")
    p_pl.add_argument("--no-arrows", action="store_true", help="Disable velocity & contact-force 3D arrows")
    p_pl.add_argument(
        "--camera",
        type=str,
        default=None,
        help="Optional onboard camera preset to preview in Viser sidebar (e.g., g1_chest_d435i, franka_wrist_rgbd, go1_front_depth)",
    )
    p_pl.set_defaults(func=_cmd_play)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
