#!/usr/bin/env python3
"""Shared NVML per-process VRAM monitor and benchmark helpers for the
4-engine single-GPU comparison on NVIDIA RTX 5880 Ada (48 GB).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


class ProcessVRAMMonitor:
    """Samples NVML per-process GPU memory for `os.getpid()` (and descendants)
    so resident background services on the host are NEVER charged to any engine."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.peak_mb: float = 0.0
        self.device_peak_mb: float = 0.0
        self.device_baseline_mb: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pid = os.getpid()

    def _get_tree_pids(self) -> set[int]:
        pids = {self._pid}
        try:
            out = subprocess.check_output(
                ["ps", "-eo", "pid,ppid"], text=True, stderr=subprocess.DEVNULL
            )
            children: dict[int, list[int]] = {}
            for line in out.splitlines()[1:]:
                parts = line.split()
                if len(parts) == 2:
                    p, pp = int(parts[0]), int(parts[1])
                    children.setdefault(pp, []).append(p)
            stack = [self._pid]
            while stack:
                cur = stack.pop()
                for ch in children.get(cur, []):
                    if ch not in pids:
                        pids.add(ch)
                        stack.append(ch)
        except Exception:
            pass
        return pids

    def start(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.device_baseline_mb = pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024**2)

            def _loop() -> None:
                while not self._stop.is_set():
                    try:
                        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        dev_mb = info.used / (1024**2)
                        if dev_mb > self.device_peak_mb:
                            self.device_peak_mb = dev_mb
                        pids = self._get_tree_pids()
                        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                        per_pid: dict[int, float] = {}
                        for pr in procs:
                            if pr.pid in pids and pr.usedGpuMemory:
                                mb = pr.usedGpuMemory / (1024**2)
                                if mb > per_pid.get(pr.pid, 0.0):
                                    per_pid[pr.pid] = mb
                        used_mb = sum(per_pid.values())
                        if used_mb > self.peak_mb:
                            self.peak_mb = used_mb
                    except Exception:
                        pass
                    self._stop.wait(self.interval_s)

            self._thread = threading.Thread(target=_loop, daemon=True)
            self._thread.start()
        except Exception:
            pass

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        delta_mb = max(0.0, self.device_peak_mb - self.device_baseline_mb)
        # Use physical device delta when running sequentially (immune to dual Vulkan+CUDA NVML double-count),
        # falling back to deduplicated per-process NVML if delta is tiny.
        effective_mb = delta_mb if delta_mb > 50.0 else self.peak_mb
        return {
            "proc_nvml_peak_mb": round(self.peak_mb, 1),
            "device_delta_peak_mb": round(delta_mb, 1),
            "device_peak_mb": round(self.device_peak_mb, 1),
            "effective_peak_mb": round(effective_mb, 1),
        }


def get_gpu_name() -> str:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        return "unknown"


def write_result(out_path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"RESULT_JSON::{json.dumps(payload)}", flush=True)
