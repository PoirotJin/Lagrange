import subprocess
subprocess.run("kill -9 65247 65248 2>/dev/null || true", shell=True)
print("Cleaned old zombie 65248; active IsaacLab:", subprocess.getoutput("ps aux | grep -E '_run_c3_isaac|6977' | grep -v grep"))
