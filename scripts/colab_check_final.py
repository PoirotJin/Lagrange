"""Check A100 final wave progress and print concise summary."""
import json, subprocess
from pathlib import Path

print("=== PROCS ===", flush=True)
print(subprocess.getoutput("ps aux | grep -E 'colab_a100_final|paper_block_c|IsaacLab|train.py' | grep -v grep || echo IDLE"), flush=True)
print("=== GPU ===", flush=True)
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"), flush=True)
log = Path("/content/exp_paper/run_final_wave.log")
if log.exists():
    lines = log.read_text(errors="replace").splitlines()
    print(f"=== FINAL WAVE LOG (last 35 of {len(lines)}) ===", flush=True)
    print("\n".join(lines[-35:]), flush=True)
tar = Path("/content/exp_paper_results.tar.gz")
print("=== ARCHIVE ===", tar.exists(), tar.stat().st_size if tar.exists() else 0, flush=True)
