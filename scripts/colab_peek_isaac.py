from pathlib import Path
p = Path("/content/exp_paper/blockA/isaaclab_g1_N1024.log")
lines = p.read_text(errors="replace").splitlines()
print(f"LINES={len(lines)}")
print("\n".join(lines[-35:]))
