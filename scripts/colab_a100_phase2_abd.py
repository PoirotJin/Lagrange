"""Phase 2 A100 Completion: Fix warp-lang in venv_mjw3 (for MJWarp 3.9.0.1 & mjlab),
fix IsaacLab deps (flatdict etc.), fix Newton CollisionPipeline, and run all remaining A+B+D points.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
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
    out = Path("/content/exp_paper")
    # Wait up to 4 min if Phase 1 (blockB_mjw41 / blockD_mjw41) is still finishing
    for _ in range(48):
        ps = subprocess.getoutput("ps aux | grep colab_paper_run_abd | grep -v grep")
        if not ps.strip():
            break
        print("Waiting for Phase 1 blockB/D mjw41 to finish...", flush=True)
        time.sleep(5)

    # 1. Fix /content/venv_mjw3 warp-lang version (probe 1.13.1 -> 1.14.0 -> 1.12.0 for warp.context & _frame_axis)
    print("\n=== FIX 1: Pinning compatible warp-lang in /content/venv_mjw3 ===", flush=True)
    py3 = "/content/venv_mjw3/bin/python"
    py4 = "python3"
    for wver in ("1.13.1", "1.14.0", "1.12.1", "1.15.0"):
        rc = run(f"uv pip install --python {py3} --quiet --reinstall --no-deps warp-lang=={wver}")
        if rc != 0:
            continue
        ok = run(
            f'{py3} -c "import warp as wp, mujoco, mujoco_warp as mjw; '
            f'print(\'TEST_W\', wp.__version__, hasattr(wp, \'context\')); '
            f'from humalab.core.sim_env import make_g1_29dof_locomotion_env; '
            f'e=make_g1_29dof_locomotion_env(num_envs=8, terrain_kind=\'flat\', device=\'cuda:0\'); e.reset(); print(\'MJW3_G1_OK\')"',
            {"WARP_CACHE_PATH": "/content/cache_mjw3"},
        )
        if ok == 0:
            print(f"LOCKED COMPATIBLE MJWarp 3.9.0.1 + warp-lang=={wver}!", flush=True)
            break

    # Save updated freeze diff
    run(f"uv pip freeze --python {py3} > {out}/freeze_mjw3_fixed.txt")

    # 2. Fix /content/venv_isaac lightweight deps (flatdict, onnx, pyyaml, etc.)
    print("\n=== FIX 2: Installing remaining IsaacLab Python deps in /content/venv_isaac ===", flush=True)
    py_is = "/content/venv_isaac/bin/python"
    run(
        f"uv pip install --python {py_is} --quiet "
        "flatdict onnx pyyaml psutil gitpython pillow imageio moviepy pygments colorama "
        "rich cycler matplotlib h5py tqdm tensorboardX protobuf"
    )

    scr = "/content/humalab_v13/scripts/paper_block_abd.py"

    # 3. Re-run HumaLab MJWarp 3.9.0.1 (Block A, B, D)
    print("\n=== RE-RUN: HumaLab MJWarp 3.9.0.1 (Block A, B, D) ===", flush=True)
    for n in (1024, 4096, 8192):
        run(f"{py3} {scr} --mode blockA_humalab --robot g1_29dof --num-envs {n} --tag humalab_mjw39 --out {out}/blockA/hl39_g1_N{n}.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})
    run(f"{py3} {scr} --mode blockA_humalab --robot go1_12dof --num-envs 4096 --tag humalab_mjw39 --out {out}/blockA/hl39_go1_N4096.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})
    run(f"{py3} {scr} --mode blockB_multibucket --tag humalab_mjw39 --out {out}/blockB/blockB_mjw39.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})
    run(f"{py3} {scr} --mode blockD_stress --tag humalab_mjw39 --out {out}/blockD/blockD_mjw39.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})

    # 4. Re-run mjlab native on MJWarp 3.9.0.1
    print("\n=== RE-RUN: mjlab native on MJWarp 3.9.0.1 ===", flush=True)
    for n in (1024, 4096, 8192):
        run(f"{py3} {scr} --mode blockA_mjlab --robot g1_29dof --num-envs {n} --tag mjlab_mjw39 --out {out}/blockA/mjlab39_g1_N{n}.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})
    run(f"{py3} {scr} --mode blockA_mjlab --robot go1_12dof --num-envs 4096 --tag mjlab_mjw39 --out {out}/blockA/mjlab39_go1_N4096.json", {"WARP_CACHE_PATH": "/content/cache_mjw3"})

    # 5. Re-run Newton 1.9.0 (SolverMuJoCo + CollisionPipeline)
    print("\n=== RE-RUN: Newton 1.9.0 (SolverMuJoCo + CollisionPipeline) ===", flush=True)
    for n in (512, 1024, 2048, 4096):
        run(f"{py4} {scr} --mode blockA_newton --robot g1_29dof --num-envs {n} --tag newton --out {out}/blockA/newton_g1_N{n}.json")
    run(f"{py4} {scr} --mode blockA_newton --robot go1_12dof --num-envs 1024 --tag newton --out {out}/blockA/newton_go1_N1024.json")

    # 6. Re-run IsaacLab (PhysX 5) on A100-40GB!
    print("\n=== RE-RUN: IsaacLab (PhysX 5) on A100-40GB ===", flush=True)
    for task, rtag, n in [
        ("Isaac-Velocity-Rough-G1-v0", "g1", 1024),
        ("Isaac-Velocity-Rough-G1-v0", "g1", 4096),
        ("Isaac-Velocity-Rough-Unitree-Go1-v0", "go1", 4096),
    ]:
        run(
            f"OMNI_KIT_ACCEPT_EULA=YES {py_is} /content/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py "
            f"--task {task} --num_envs {n} --max_iterations 15 --headless > {out}/blockA/isaaclab_{rtag}_N{n}.log 2>&1 || true"
        )
        lp = out / "blockA" / f"isaaclab_{rtag}_N{n}.log"
        if lp.exists():
            print(f"  [ISAACLAB {rtag} N={n}] tail:", lp.read_text(errors="replace").splitlines()[-8:], flush=True)

    print("\n=== PHASE 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
