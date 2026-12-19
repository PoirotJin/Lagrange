"""Quick (<5s) Colab L4 progress checker for /content/exp_paper."""
import json, subprocess
from pathlib import Path

print("=== PROCESSES ===", flush=True)
print(subprocess.getoutput("ps aux | grep -E 'paper_block|colab_paper' | grep -v grep || echo IDLE"), flush=True)
print("=== GPU ===", flush=True)
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader"), flush=True)
out = Path("/content/exp_paper")
for sub in ("blockA", "blockB", "blockD", "blockC"):
    d = out / sub
    if d.exists():
        files = sorted(d.glob("*.json"))
        print(f"=== {sub} ({len(files)} json) ===", flush=True)
        for fp in files:
            try:
                obj = json.loads(fp.read_text())
                if sub == "blockA":
                    print(
                        f"  {fp.name}: status={obj.get('status')} env={obj.get('env_ctrl_fps', obj.get('bare_ctrl_equiv_fps'))} "
                        f"ppo={obj.get('e2e_ppo_fps')} vram={obj.get('nvml_peak_vram_mb')} rss={obj.get('host_rss_peak_mb')} "
                        f"drop={obj.get('drop_rate')} err={str(obj.get('error',''))[:70]}",
                        flush=True,
                    )
                else:
                    print(f"  {fp.name}: keys={list(obj.keys())[:8]}", flush=True)
            except Exception as e:
                print(f"  {fp.name}: parse_err={e}", flush=True)
    for lp in sorted(d.glob("*.log")):
        print(f"  [LOG {lp.name}] size={lp.stat().st_size} tail={lp.read_text(errors='replace').splitlines()[-3:]}", flush=True)
print("=== TAIL run_phase2.log ===", flush=True)
print(subprocess.getoutput("tail -n 25 /content/exp_paper/run_phase2.log 2>/dev/null || true"), flush=True)
