import subprocess
from pathlib import Path

print("=== PROCS ===", flush=True)
print(subprocess.getoutput("ps aux | grep -E '_run_c_only|paper_block_c|paper_plot' | grep -v grep || echo IDLE"), flush=True)
print("=== GPU ===", flush=True)
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"), flush=True)
lp = Path("/content/exp_paper/run_blockc.log")
if lp.exists():
    lines = lp.read_text(errors="replace").splitlines()
    print(f"=== LOG ({len(lines)} lines, last 35) ===", flush=True)
    print("\n".join(lines[-35:]), flush=True)
c_dir = Path("/content/exp_paper/blockC")
if c_dir.exists():
    print("=== BLOCK C JSONS ===", sorted([p.name for p in c_dir.glob("*.json")]), flush=True)
