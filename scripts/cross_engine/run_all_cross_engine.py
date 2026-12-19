#!/usr/bin/env python3
"""Master sequential runner for the 4-Engine Single-GPU Cross-Engine Benchmark
on NVIDIA RTX 5880 Ada (48 GB).

Runs EVERY (engine, mode, N) cell in its own fresh isolated subprocess with
per-process NVML peak VRAM tracking, zero GPU overlap, and automatic OOM cliff stop.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BASE = Path(os.environ.get("LAGRANGE_OUT_DIR", "./outputs"))
SCRIPTS = BASE / "scripts"
RESULTS = BASE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
MASTER_OUT = RESULTS / "master_rtx5880_results.json"

VENVS = {
    "lagrange": str(BASE / "venv_lagrange/bin/python"),
    "mjlab": str(BASE / "venv_mjlab/bin/python"),
    "genesis": str(BASE / "venv_genesis/bin/python"),
    "isaaclab": str(BASE / "venv_isaaclab/bin/python"),
}

SCRIPT_MAP = {
    "lagrange": str(SCRIPTS / "bench_lagrange.py"),
    "mjlab": str(SCRIPTS / "bench_mjlab.py"),
    "genesis": str(SCRIPTS / "bench_genesis.py"),
    "isaaclab": str(SCRIPTS / "bench_isaaclab.py"),
}


def run_single_cell(
    engine: str,
    mode: str,
    num_envs: int,
    warmup: int = 12,
    steps: int = 35,
    repeats: int = 3,
    timeout_s: int = 300,
) -> dict[str, Any]:
    cell_tag = f"{engine}__{mode}__N{num_envs}"
    out_json = RESULTS / f"cell_{cell_tag}.json"
    if out_json.exists():
        out_json.unlink()

    env = os.environ.copy()
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["ACCEPT_EULA"] = "Y"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        VENVS[engine],
        SCRIPT_MAP[engine],
        "--mode", mode,
        "--num-envs", str(num_envs),
        "--warmup", str(warmup),
        "--steps", str(steps),
        "--repeats", str(repeats),
        "--out", str(out_json),
    ]
    print(f"\n>>> RUN [{cell_tag}] ...", flush=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        elapsed = round(time.perf_counter() - t0, 1)
        if out_json.exists():
            data = json.loads(out_json.read_text(encoding="utf-8"))
            data["wall_s"] = elapsed
            data["returncode"] = proc.returncode
        else:
            combined = (proc.stdout + "\n" + proc.stderr)[-800:]
            is_oom = any(
                k in combined.lower()
                for k in ("out of memory", "oom", "memory allocation", "cudaerror", "killed", "bad_alloc", "gpu buffer")
            )
            data = {
                "ok": False,
                "oom": is_oom or (proc.returncode in (-9, 137)),
                "error": combined.strip()[-400:],
                "engine": f"{engine}_{mode}",
                "mode": mode,
                "num_envs": num_envs,
                "returncode": proc.returncode,
                "wall_s": elapsed,
            }
    except subprocess.TimeoutExpired:
        data = {
            "ok": False,
            "oom": False,
            "timeout": True,
            "error": f"Timeout after {timeout_s}s",
            "engine": f"{engine}_{mode}",
            "mode": mode,
            "num_envs": num_envs,
            "wall_s": timeout_s,
        }

    status = (
        f"OK | FPS={data.get('median_fps')} | VRAM={data.get('effective_peak_mb')} MB | {data.get('wall_s')}s"
        if data.get("ok")
        else f"FAIL (oom={data.get('oom')}) | {str(data.get('error', ''))[:140]}"
    )
    print(f"<<< DONE [{cell_tag}]: {status}", flush=True)
    return data


def main() -> None:
    engines_filter = set(sys.argv[1:]) if len(sys.argv) > 1 else {"lagrange", "mjlab", "genesis", "isaaclab"}

    # Load existing results if resuming
    if MASTER_OUT.exists():
        master = json.loads(MASTER_OUT.read_text(encoding="utf-8"))
    else:
        master = {"runs": {}}

    # Ordered sweep plan: (engine, mode, N_list, warmup, steps, timeout_s)
    plan = [
        # --- SUITE A: Single-Topology G1-29DoF (Flat & Rough) ---
        ("lagrange", "single_flat",  [1024, 4096, 8192, 16384, 32768, 65536], 12, 35, 240),
        ("lagrange", "single_rough", [1024, 4096, 8192, 16384, 32768, 65536], 12, 35, 240),
        ("mjlab",    "single_flat",  [1024, 4096, 8192, 16384, 32768],        12, 35, 240),
        ("mjlab",    "single_rough", [1024, 4096, 8192, 16384],               12, 35, 240),
        ("genesis",  "single_flat",  [1024, 4096, 8192, 16384, 32768],         8, 25, 300),
        ("genesis",  "single_rough", [1024, 4096, 8192, 16384],                8, 25, 300),
        ("isaaclab", "single_flat",  [1024, 4096, 8192, 16384, 32768],        12, 35, 300),
        ("isaaclab", "single_rough", [1024, 4096, 8192, 16384],               12, 35, 300),

        # --- SUITE B: 4-Topology Heterogeneous Mix & 48 GB OOM Cliff ---
        ("lagrange", "topo4_unified",     [1024, 4096, 8192, 16384, 32768, 65536, 98304, 131072],         12, 35, 300),
        ("lagrange", "topo4_lagrange_k3", [1024, 4096, 8192, 16384, 32768, 65536, 131072, 196608, 262144], 12, 35, 360),
        ("mjlab",    "topo4_unified",     [1024, 4096, 8192, 16384],                                       12, 35, 300),
        ("genesis",  "topo4_unified",     [1024, 4096, 8192, 16384],                                        8, 25, 300),
        ("isaaclab", "topo4_unified",     [1024, 4096, 8192, 16384],                                       12, 35, 300),
    ]

    for engine, mode, n_list, wu, st, tout in plan:
        if engine not in engines_filter:
            continue
        for n_envs in n_list:
            key = f"{engine}__{mode}__N{n_envs}"
            if key in master["runs"] and master["runs"][key].get("ok"):
                print(f"SKIP (already ok): {key}", flush=True)
                continue
            res = run_single_cell(engine, mode, n_envs, warmup=wu, steps=st, repeats=3, timeout_s=tout)
            master["runs"][key] = res
            MASTER_OUT.write_text(json.dumps(master, indent=2), encoding="utf-8")
            # Stop scaling up this (engine, mode) once it hits OOM or timeout
            if not res.get("ok"):
                print(f"STOPPING sweep for {engine}/{mode} after failure at N={n_envs}", flush=True)
                break
            time.sleep(1.5)

    print("\n=== ALL REQUESTED SWEEPS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
