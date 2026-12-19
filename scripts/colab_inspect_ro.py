"""Read-only inspection of an existing Colab runtime (zero side effects)."""
import subprocess
for title, cmd in [
    ("UPTIME", "uptime"),
    ("GPU", "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"),
    ("GPU_PROCS", "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true"),
    ("ACTIVE_PY", "ps -eo pid,etime,pcpu,pmem,cmd --sort=-pcpu | grep -E 'python|train|bench|torch|mujoco' | grep -v grep | head -n 15"),
    ("CONTENT_FILES", "ls -lat /content | head -n 20"),
]:
    print(f"=== {title} ===", flush=True)
    print(subprocess.getoutput(cmd), flush=True)
