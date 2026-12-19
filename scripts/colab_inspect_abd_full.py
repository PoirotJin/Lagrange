"""Inspect A100 Phase 2 completion + print Block A (Newton/IsaacLab) & Block B & Block D summaries."""
import json, subprocess
from pathlib import Path

print("=== PROCESSES ===", flush=True)
print(subprocess.getoutput("ps aux | grep -E 'paper_block|colab_a100|IsaacLab|train.py' | grep -v grep || echo IDLE"), flush=True)
print("=== GPU ===", flush=True)
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"), flush=True)
out = Path("/content/exp_paper")
print("=== NEWTON & MJLAB & ISAACLAB ===", flush=True)
for fp in sorted((out / "blockA").glob("newton*.json")):
    d = json.loads(fp.read_text())
    print(f"  {fp.name}: status={d.get('status')} env={d.get('bare_ctrl_equiv_fps')} vram={d.get('nvml_peak_vram_mb')} rss={d.get('host_rss_peak_mb')} err={str(d.get('error',''))[:100]}")
for lp in sorted((out / "blockA").glob("isaaclab*.log")):
    lines = lp.read_text(errors="replace").splitlines()
    hits = [l for l in lines if "Computation:" in l or "Mean reward" in l or "Error" in l or "Exception" in l or "Total timesteps" in l or "Collection:" in l]
    print(f"  {lp.name} ({len(lines)} lines): hits={hits[-6:]}")
print("=== BLOCK B (4.1 vs 3.9) ===", flush=True)
for fn in ("blockB_mjw41.json", "blockB_mjw39.json"):
    p = out / "blockB" / fn
    if p.exists():
        d = json.loads(p.read_text())
        print(f"--- {fn} ---")
        for k, v in d.items():
            if isinstance(v, dict):
                print(" ", k, {kk: vv for kk, vv in v.items() if kk != "workers"})
print("=== BLOCK D (4.1 vs 3.9) ===", flush=True)
for fn in ("blockD_mjw41.json", "blockD_mjw39.json"):
    p = out / "blockD" / fn
    if p.exists():
        print(f"--- {fn} ---")
        print(p.read_text()[:1800])
print("=== TAIL run_phase2.log ===", flush=True)
print(subprocess.getoutput("tail -n 15 /content/exp_paper/run_phase2.log 2>/dev/null || true"), flush=True)
