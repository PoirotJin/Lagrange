"""Kill hung IsaacLab Vulkan teardown and run Block C1 + Block C3 + Lagrange Plots on A100-40GB."""
import subprocess
from pathlib import Path

subprocess.run("pkill -9 -f 'IsaacLab/scripts' || true; pkill -9 -f colab_a100_final_wave || true", shell=True)
# Save first 40 lines of isaaclab log as clean deployment finding before moving on
lp = Path("/content/exp_paper/blockA/isaaclab_g1_N1024.log")
if lp.exists():
    print("=== ISAACLAB COLAB FAILURE CAUSE (first 30 lines) ===", flush=True)
    print("\n".join(lp.read_text(errors="replace").splitlines()[:30]), flush=True)

runner = Path("/content/humalab_v13/scripts/_run_c_only.py")
runner.write_text("""
import os, subprocess
from pathlib import Path

def run(cmd, env_extra=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = "/content/humalab_v13"
    if env_extra:
        env.update(env_extra)
    print(f"\\n>>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "Module " in line and "(cached)" in line:
            continue
        print(line, end="", flush=True)
    return p.wait()

out = Path("/content/exp_paper")
c_out = out / "blockC"
c_out.mkdir(parents=True, exist_ok=True)
py4 = "python3"
py3 = "/content/venv_mjw3/bin/python"
scr_c = "/content/humalab_v13/scripts/paper_block_c.py"
plt_scr = "/content/humalab_v13/scripts/paper_plot.py"

print("=== BLOCK C1: Go1 3-Seed Equal-Wall-Clock (Lagrange 4.1.0 & 3.9.0.1) ===", flush=True)
run(f"{py4} {scr_c} --mode c1_train --tag lagrange_mjw41 --seeds 42,1024,2026 --wall-budget-s 60 --out-dir {c_out}", {"WARP_CACHE_PATH": "/content/cache_mjw4"})
run(f"{py3} {scr_c} --mode c1_train --tag lagrange_mjw39 --seeds 42,1024,2026 --wall-budget-s 60 --out-dir {c_out}", {"WARP_CACHE_PATH": "/content/cache_mjw3"})

print("=== BLOCK C1: Dual-Judge Cross-Simulator Sim2Sim (CPU MJ4.1 + Genesis 1.4.5) ===", flush=True)
run(f"{py4} {scr_c} --mode c1_judge_cpu --out-dir {c_out}", {"WARP_CACHE_PATH": "/content/cache_mjw4"})
run(f"{py4} {scr_c} --mode c1_judge_genesis --out-dir {c_out}")

print("=== BLOCK C3: L2 Meta Anti-Forgetting LOO vs Strong Terrain Curriculum ===", flush=True)
run(f"{py4} {scr_c} --mode c3_meta_curriculum --seeds 42,2026 --num-iters 300 --out-dir {c_out}", {"WARP_CACHE_PATH": "/content/cache_mjw4"})

print("=== GENERATING LAGRANGE FIGURES & ARCHIVE ===", flush=True)
run(f"{py4} {plt_scr} --exp-dir {out}")
run("tar -czf /content/exp_paper_results.tar.gz -C /content exp_paper --exclude='*.pt'")
run("ls -lh /content/exp_paper_results.tar.gz /content/exp_paper/figures/")
print("=== BLOCK C + FIGURES COMPLETE ===", flush=True)
""")

log_p = "/content/exp_paper/run_blockc.log"
subprocess.Popen(
    ["nohup", "python3", "-u", str(runner)],
    stdout=open(log_p, "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print("LAUNCHED Block C1 + C3 + Lagrange Figures ->", log_p, flush=True)
