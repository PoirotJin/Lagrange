import importlib.metadata, json
from pathlib import Path
p = Path("/content/exp_paper/blockA/hl39_g1_N1024.json")
print("HL39_ERR:", json.loads(p.read_text()).get("error"))
import subprocess
print("MJW3_REQS:", subprocess.getoutput("/content/venv_mjw3/bin/python -c 'import importlib.metadata as m; print(m.requires(\"mujoco-warp\"))'"))
print("WARP_VER_IN_V3:", subprocess.getoutput("/content/venv_mjw3/bin/python -c 'import warp; print(warp.__version__, warp.__file__)'"))
print("HL39_GO1:", Path("/content/exp_paper/blockA/hl39_go1_N4096.json").read_text() if Path("/content/exp_paper/blockA/hl39_go1_N4096.json").exists() else "RUNNING")
