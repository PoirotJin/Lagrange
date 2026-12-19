"""Colab H100/A100/G4 Runner — Block C1 (Go1 3-Seed + Dual-Judge Sim2Sim),
Block C3 (Meta vs Strong Terrain Curriculum), and Publication Plot Generation.
"""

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
    scr = "/content/humalab_v13/scripts/paper_block_c.py"
    plt_scr = "/content/humalab_v13/scripts/paper_plot.py"
    out = Path("/content/exp_paper")
    c_out = out / "blockC"
    c_out.mkdir(parents=True, exist_ok=True)

    # --- BLOCK C1: Go1 12-DoF Rough Terrain x 3 Paired Seeds (90s equal wall-clock on H100/A100/G4) ---
    print("\n================ BLOCK C1: Go1 3-Seed Training ================", flush=True)
    run(
        f"{py4} {scr} --mode c1_train --tag humalab_mjw41 --seeds 42,1024,2026 --wall-budget-s 75 --out-dir {c_out}",
        {"WARP_CACHE_PATH": "/content/cache_mjw4"},
    )
    run(
        f"{py3} {scr} --mode c1_train --tag humalab_mjw39 --seeds 42,1024,2026 --wall-budget-s 75 --out-dir {c_out}",
        {"WARP_CACHE_PATH": "/content/cache_mjw3"},
    )

    # Dual-Judge Blind Sim2Sim Evaluation: Judge 1 (CPU MuJoCo 4.1 500Hz) + Judge 2 (Genesis)
    print("\n================ BLOCK C1: Dual-Judge Blind Sim2Sim ================", flush=True)
    run(f"{py4} {scr} --mode c1_judge_cpu --out-dir {c_out}", {"WARP_CACHE_PATH": "/content/cache_mjw4"})
    run(f"{py4} {scr} --mode c1_judge_genesis --out-dir {c_out}")

    # --- BLOCK C3: L2 Meta Leave-One-Out vs Strong Terrain-Level Curriculum (2 seeds x 300 iters) ---
    print("\n================ BLOCK C3: Meta vs Strong Curriculum ================", flush=True)
    run(
        f"{py4} {scr} --mode c3_meta_curriculum --seeds 42,2026 --num-iters 300 --out-dir {c_out}",
        {"WARP_CACHE_PATH": "/content/cache_mjw4"},
    )

    # --- Generate Publication Figures & Package All Results ---
    print("\n================ GENERATING FIGURES & ARCHIVE ================", flush=True)
    run(f"{py4} {plt_scr} --exp-dir {out}")
    run("tar -czf /content/exp_paper_results.tar.gz -C /content exp_paper --exclude='*.pt'")
    run("ls -lh /content/exp_paper_results.tar.gz /content/exp_paper/figures/")
    print("\n=== ALL BLOCKS C + FIGURES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
