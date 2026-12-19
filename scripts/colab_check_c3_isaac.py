import subprocess
from pathlib import Path

print("=== PROCS ===", flush=True)
print(subprocess.getoutput("ps aux | grep -E '_run_c3_isaac|paper_block_c|IsaacLab|train.py' | grep -v grep || echo IDLE"), flush=True)
print("=== GPU ===", flush=True)
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"), flush=True)
lp = Path("/content/exp_paper/run_c3_isaac.log")
if lp.exists():
    lines = lp.read_text(errors="replace").splitlines()
    print(f"=== LOG ({len(lines)} lines, last 40) ===", flush=True)
    print("\n".join(lines[-40:]), flush=True)
tar = Path("/content/exp_paper_results.tar.gz")
print("=== ARCHIVE ===", tar.exists(), tar.stat().st_size if tar.exists() else 0, flush=True)
