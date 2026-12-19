"""Check setup.log and launch Blocks A+B+D if setup is finished."""
import subprocess
from pathlib import Path

print("=== PROCS ===", flush=True)
print(subprocess.getoutput("ps aux | grep -E 'colab_paper|uv |pip|git' | grep -v grep || echo IDLE"), flush=True)
log = Path("/content/exp_paper/setup.log")
if log.exists():
    lines = log.read_text(errors="replace").splitlines()
    print(f"=== SETUP LOG (last 40 of {len(lines)} lines) ===", flush=True)
    print("\n".join(lines[-40:]), flush=True)
print("=== DISK ===", flush=True)
print(subprocess.getoutput("df -h /content"), flush=True)
