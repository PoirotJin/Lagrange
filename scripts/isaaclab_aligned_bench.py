"""Aligned Workstation Benchmark Launcher for IsaacLab (PhysX) & IsaacLab (Newton).

Generates and optionally executes exact apples-to-apples CLI commands matching HumaLab's
Unitree G1 Rough/Flat velocity benchmark across BOTH official open-source RL frameworks
(rsl-rl-lib and skrl) and BOTH IsaacLab physics backends (PhysX and Newton).

Note: Full IsaacLab (PhysX) requires Isaac Sim (Omniverse/PhysX, >=32 GB host RAM & RTX GPU),
which exceeds Colab T4's 12.7 GB host RAM. Run this script on any IsaacLab workstation/server
to append IsaacLab (PhysX) and full IsaacLab (Newton) rows to the HumaLab comparison matrix.
"""

from __future__ import annotations

import argparse
import subprocess


def build_commands(num_envs: int = 512, max_iters: int = 800, seed: int = 42, rough: bool = True) -> dict[str, list[str]]:
    task = "Isaac-Velocity-Rough-G1-v0" if rough else "Isaac-Velocity-Flat-G1-v0"
    common_args = [
        f"--task={task}",
        f"--num_envs={num_envs}",
        f"--max_iterations={max_iters}",
        f"--seed={seed}",
        "--headless",
    ]
    return {
        "isaaclab_physx_rsl_rl": [
            "./isaaclab.sh", "-p", "scripts/reinforcement_learning/rsl_rl/train.py", *common_args,
        ],
        "isaaclab_physx_skrl": [
            "./isaaclab.sh", "-p", "scripts/reinforcement_learning/skrl/train.py",
            f"--task={task}", f"--num_envs={num_envs}", f"--seed={seed}", "--headless",
            f"agent.trainer.timesteps={max_iters * 24}",
        ],
        "isaaclab_newton_rsl_rl": [
            "./isaaclab.sh", "-p", "scripts/reinforcement_learning/rsl_rl/train.py",
            *common_args, "sim.physics_engine=newton",
        ],
        "isaaclab_newton_skrl": [
            "./isaaclab.sh", "-p", "scripts/reinforcement_learning/skrl/train.py",
            f"--task={task}", f"--num_envs={num_envs}", f"--seed={seed}", "--headless",
            f"agent.trainer.timesteps={max_iters * 24}", "sim.physics_engine=newton",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Aligned IsaacLab (PhysX & Newton) benchmark commands.")
    ap.add_argument("--num_envs", type=int, default=512)
    ap.add_argument("--max_iters", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--run", type=str, default="", help="Optional key to execute directly inside IsaacLab root.")
    args = ap.parse_args()

    cmds = build_commands(num_envs=args.num_envs, max_iters=args.max_iters, seed=args.seed, rough=not args.flat)
    for name, cmd in cmds.items():
        print(f"[{name}]\n  {' '.join(cmd)}\n")
    if args.run:
        subprocess.check_call(cmds[args.run])


if __name__ == "__main__":
    main()
