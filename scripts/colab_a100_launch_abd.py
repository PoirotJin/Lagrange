"""Ensure IsaacLab venv runtime deps and launch Blocks A+B+D detached on Colab A100."""
import subprocess

# Install lightweight IsaacLab Python deps in venv_isaac (does not touch isaacsim or torch!)
subprocess.run(
    "uv pip install --python /content/venv_isaac/bin/python --quiet "
    "gymnasium hydra-core toml prettytable tensordict einops trimesh hidapi==0.14.0.post2 "
    "tensorboard warp-lang scipy pynvml || true",
    shell=True,
)
# Also pin rsl-rl-lib==2.3.1 in venv_isaac (IsaacLab v2.1.0 official compatible rsl-rl version!)
subprocess.run(
    "uv pip install --python /content/venv_isaac/bin/python --quiet 'rsl-rl-lib==2.3.1' || true",
    shell=True,
)

log_p = "/content/exp_paper/run_abd.log"
subprocess.Popen(
    ["nohup", "python3", "-u", "/content/humalab_v13/scripts/colab_paper_run_abd.py"],
    stdout=open(log_p, "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print("LAUNCHED Blocks A+B+D (6 stacks incl. IsaacLab PhysX 5) on A100 ->", log_p, flush=True)
