"""Final A100-40GB Wave:
1. Fix nest-asyncio in venv_isaac & run IsaacLab (PhysX 5) G1 N=1024/4096 & Go1 N=4096
2. Run Block C1: Go1 12-DoF Rough Terrain x 3 seeds (Lagrange 4.1.0 & 3.9.0.1) + Dual-Judge Sim2Sim (CPU MJ4.1 + Genesis)
3. Run Block C3: 256-recipe Meta Anti-Forgetting Leave-One-Out vs Strong Terrain-Level Curriculum (2 seeds x 300 iters)
4. Generate all 4 Lagrange publication figures & archive /content/exp_paper_results.tar.gz
"""

from __future__ import annotations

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
    out = Path("/content/exp_paper")
    c_out = out / "blockC"
    c_out.mkdir(parents=True, exist_ok=True)
    py4 = "python3"
    py3 = "/content/venv_mjw3/bin/python"
    py_is = "/content/venv_isaac/bin/python"
    scr_c = "/content/humalab_v13/scripts/paper_block_c.py"
    plt_scr = "/content/humalab_v13/scripts/paper_plot.py"

    # 1. Fix nest_asyncio & run IsaacLab (PhysX 5) on A100-40GB
    print("\n================ ISAACLAB (PHYSX 5) ON A100-40GB ================", flush=True)
    run(f"uv pip install --python {py_is} --quiet nest-asyncio omni-client || uv pip install --python {py_is} --quiet nest-asyncio")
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
            lines = lp.read_text(errors="replace").splitlines()
            hits = [l for l in lines if any(k in l for k in ("Computation:", "Collection:", "Learning:", "Mean reward", "Error", "Exception"))]
            print(f"  [ISAACLAB {rtag} N={n}] ({len(lines)} lines) hits={hits[-6:]}", flush=True)

    # 2. Block C1: Go1 12-DoF Rough Terrain x 3 Paired Seeds (60s equal wall-clock per seed on A100)
    print("\n================ BLOCK C1: Go1 3-Seed Equal-Wall-Clock ================", flush=True)
    run(
        f"{py4} {scr_c} --mode c1_train --tag lagrange_mjw41 --seeds 42,1024,2026 --wall-budget-s 60 --out-dir {c_out}",
        {"WARP_CACHE_PATH": "/content/cache_mjw4"},
    )
    run(
        f"{py3} {scr_c} --mode c1_train --tag lagrange_mjw39 --seeds 42,1024,2026 --wall-budget-s 60 --out-dir {c_out}",
        {"WARP_CACHE_PATH": "/content/cache_mjw3"},
    )

    # Dual-Judge Cross-Simulator Blind Evaluation (Judge 1: CPU MuJoCo 4.1 500Hz; Judge 2: Genesis 1.4.5)
    print("\n================ BLOCK C1: Dual-Judge Blind Sim2Sim ================", flush=True)
    run(f"{py4} {scr_c} --mode c1_judge_cpu --out-dir {c_out}", {"WARP_CACHE_PATH": "/content/cache_mjw4"})
    run(f"{py4} {scr_c} --mode c1_judge_genesis --out-dir {c_out}")

    # 3. Block C3: L2 Meta Anti-Forgetting Leave-One-Out vs Strong Terrain-Level Curriculum (2 seeds x 300 iters)
    print("\n================ BLOCK C3: Meta vs Strong Curriculum ================", flush=True)
    run(
        f"{py4} {scr_c} --mode c3_meta_curriculum --seeds 42,2026 --num-iters 300 --out-dir {c_out}",
        {"WARP_CACHE_PATH": "/content/cache_mjw4"},
    )

    # 4. Generate 4 Lagrange Publication Figures & Package Everything
    print("\n================ GENERATING FIGURES & ARCHIVE ================", flush=True)
    run(f"{py4} {plt_scr} --exp-dir {out}")
    run("tar -czf /content/exp_paper_results.tar.gz -C /content exp_paper --exclude='*.pt'")
    run("ls -lh /content/exp_paper_results.tar.gz /content/exp_paper/figures/")
    print("\n=== FINAL A100 WAVE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
