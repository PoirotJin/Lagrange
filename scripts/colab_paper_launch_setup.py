"""Extract tarball and launch colab_paper_setup.py detached on Colab A100/H100/G4."""
import subprocess
from pathlib import Path

Path("/content/exp_paper").mkdir(parents=True, exist_ok=True)
Path("/content/humalab_v13").mkdir(parents=True, exist_ok=True)
subprocess.run("tar -xzf /content/humalab_v13.tar.gz -C /content/humalab_v13", shell=True, check=True)
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && free -h && df -h /content"), flush=True)

log_p = "/content/exp_paper/setup.log"
subprocess.Popen(
    ["nohup", "python3", "-u", "/content/humalab_v13/scripts/colab_paper_setup.py"],
    stdout=open(log_p, "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f"LAUNCHED setup in background -> {log_p}", flush=True)
