"""Patch Colab L4 deps, verify XML + mjlab imports, and launch Blocks A+B+D cleanly via nohup."""
import os, subprocess, sys
from pathlib import Path

def run(cmd: str) -> None:
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(cmd)

# Stop any prior run & clear old failed blockA jsons
subprocess.run("pkill -f colab_paper_run_abd || true; pkill -f paper_block_abd || true; rm -f /content/exp_paper/blockA/*.json", shell=True)

# Install all mjlab deps cleanly then keep MJWarp 4.1.0 pinned in system Python
run("uv pip install --system --quiet mjlab mjviser mediapy viser tqdm tensorboard && uv pip install --system --quiet --reinstall --no-deps mujoco==4.1.0 mujoco-core==4.1.0 mujoco-warp==4.1.0")

# Verify BOTH XML resolution AND mjlab task loading BEFORE launching!
run(
    "python3 -c \""
    "import sys; sys.path.insert(0, '/content/humalab_v13'); "
    "from humalab.assets.robots import resolve_asset_xml; "
    "print('G1_XML:', resolve_asset_xml(['unitree_g1/xmls/g1.xml'])); "
    "print('GO1_XML:', resolve_asset_xml(['unitree_go1/xmls/go1.xml'])); "
    "import mjlab.tasks; from mjlab.tasks.registry import load_env_cfg; "
    "print('MJLAB_OK:', type(load_env_cfg('Mjlab-Velocity-Rough-Unitree-G1')).__name__)\""
)

# Launch Blocks A+B+D detached in background so MCP never times out
log_p = "/content/exp_paper/run_abd.log"
subprocess.Popen(
    ["nohup", "python3", "-u", "/content/humalab_v13/scripts/colab_paper_run_abd.py"],
    stdout=open(log_p, "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f"LAUNCHED Blocks A+B+D in background -> {log_p}", flush=True)
