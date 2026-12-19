"""Colab H100/A100/G4 Runner — Blocks A (Scaling), B (5-Cell Multi-Bucket), and D (Stress/Parity/Adapters)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def run(cmd: str, env_extra: dict[str, str] | None = None) -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = "/content/humalab_v13"
    if env_extra:
        env.update(env_extra)
    print(f"\n>>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    for line in p.stdout:
        if "Module " in line and "(cached)" in line:
            continue
        print(line, end="", flush=True)
    return p.wait()


def main() -> None:
    py4 = "python3"
    py3 = "/content/venv_mjw3/bin/python"
    scr = "/content/humalab_v13/scripts/paper_block_abd.py"
    out = Path("/content/exp_paper")
    for sub in ("blockA", "blockB", "blockD"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # Record GPU metadata
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    (out / "gpu_info.txt").write_text(gpu_name + "\n")
    print("RUNNING ON GPU:", gpu_name, flush=True)

    # --- BLOCK A: 6-Stack Scaling & MJWarp 3.9.0.1 vs 4.1.0 ---
    print("\n================ BLOCK A ================", flush=True)
    for n in (1024, 4096, 8192):
        run(f"{py4} {scr} --mode blockA_humalab --robot g1_29dof --num-envs {n} --tag humalab_mjw41 --out {out}/blockA/hl41_g1_N{n}.json", {"WARP_CACHE_PATH": "/content/cache_mjw4"})
    run(f"{py4} {scr} --mode blockA_humalab --robot go1_12dof --num-envs 4096 --tag humalab_mjw41 --out {out}/blockA/hl41_go1_N4096.json", {"WARP_CACHE_PATH": "/content/cache_mjw4"})

    for n in (1024, 4096, 8192):
        run(f"{py3} {scr} --mode blockA_humalab --robot g1_29dof --num-envs {n} --tag humalab_mjw39 --out {out}/blockA/hl39_g1_N{n}.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})
    run(f"{py3} {scr} --mode blockA_humalab --robot go1_12dof --num-envs 4096 --tag humalab_mjw39 --out {out}/blockA/hl39_go1_N4096.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})

    # mjlab native on MJWarp 3.9.0.1 & 4.1.0
    for n in (1024, 4096, 8192):
        run(f"{py3} {scr} --mode blockA_mjlab --robot g1_29dof --num-envs {n} --tag mjlab_mjw39 --out {out}/blockA/mjlab39_g1_N{n}.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})
    run(f"{py3} {scr} --mode blockA_mjlab --robot go1_12dof --num-envs 4096 --tag mjlab_mjw39 --out {out}/blockA/mjlab39_go1_N4096.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})
    for n in (1024, 4096):
        run(f"{py4} {scr} --mode blockA_mjlab --robot g1_29dof --num-envs {n} --tag mjlab_mjw41 --out {out}/blockA/mjlab41_g1_N{n}.json", {"WARP_CACHE_PATH": "/content/cache_mjw4"})
    run(f"{py4} {scr} --mode blockA_mjlab --robot go1_12dof --num-envs 4096 --tag mjlab_mjw41 --out {out}/blockA/mjlab41_go1_N4096.json", {"WARP_CACHE_PATH": "/content/cache_mjw4"})

    # Genesis 1.4.5
    for n in (1024, 4096):
        run(f"{py4} {scr} --mode blockA_genesis --robot g1_29dof --num-envs {n} --tag genesis --out {out}/blockA/genesis_g1_N{n}.json")
    run(f"{py4} {scr} --mode blockA_genesis --robot go1_12dof --num-envs 4096 --tag genesis --out {out}/blockA/genesis_go1_N4096.json")

    # Newton 1.9.0 (SolverMuJoCo)
    for n in (512, 1024, 2048, 4096):
        run(f"{py4} {scr} --mode blockA_newton --robot g1_29dof --num-envs {n} --tag newton --out {out}/blockA/newton_g1_N{n}.json")
    run(f"{py4} {scr} --mode blockA_newton --robot go1_12dof --num-envs 1024 --tag newton --out {out}/blockA/newton_go1_N1024.json")

    # IsaacLab (PhysX 5) on the exact same H100/G4/A100 if /content/venv_isaac is ready
    py_is = Path("/content/venv_isaac/bin/python")
    if py_is.exists() and Path("/content/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py").exists():
        print("\n================ BLOCK A: IsaacLab (PhysX 5) ================", flush=True)
        for task, rtag, n in [
            ("Isaac-Velocity-Rough-G1-v0", "g1", 1024),
            ("Isaac-Velocity-Rough-G1-v0", "g1", 4096),
            ("Isaac-Velocity-Rough-Unitree-Go1-v0", "go1", 4096),
        ]:
            run(
                f"OMNI_KIT_ACCEPT_EULA=YES {py_is} /content/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py "
                f"--task {task} --num_envs {n} --max_iterations 15 --headless > {out}/blockA/isaaclab_{rtag}_N{n}.log 2>&1 || true"
            )

    # --- BLOCK B: 5-Cell Multi-Bucket & Micro-Ablations (4.1.0 & 3.9.0.1) ---
    print("\n================ BLOCK B ================", flush=True)
    run(f"{py4} {scr} --mode blockB_multibucket --tag humalab_mjw41 --out {out}/blockB/blockB_mjw41.json", {"WARP_CACHE_PATH": "/content/cache_mjw4"})
    run(f"{py3} {scr} --mode blockB_multibucket --tag humalab_mjw39 --out {out}/blockB/blockB_mjw39.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})

    # --- BLOCK D: Parity, Fall Stress, Determinism & 4-Adapter Overhead ---
    print("\n================ BLOCK D ================", flush=True)
    run(f"{py4} {scr} --mode blockD_stress --tag humalab_mjw41 --out {out}/blockD/blockD_mjw41.json", {"WARP_CACHE_PATH": "/content/cache_mjw4"})
    run(f"{py3} {scr} --mode blockD_stress --tag humalab_mjw39 --out {out}/blockD/blockD_mjw39.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})

    # Print concise summary of all JSONs
    print("\n=== SUMMARY BLOCK A ===", flush=True)
    for fp in sorted((out / "blockA").glob("*.json")):
        d = json.loads(fp.read_text())
        print(
            fp.name,
            "status=", d.get("status"),
            "env_fps=", d.get("env_ctrl_fps", d.get("bare_ctrl_equiv_fps")),
            "ppo_fps=", d.get("e2e_ppo_fps"),
            "vram_mb=", d.get("nvml_peak_vram_mb"),
            "rss_mb=", d.get("host_rss_peak_mb"),
            "drop=", d.get("drop_rate"),
            "err=", d.get("error", "")[:80],
            flush=True,
        )
    print("\n=== BLOCKS A+B+D COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
