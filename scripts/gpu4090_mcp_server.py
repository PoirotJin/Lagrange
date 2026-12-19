"""Lightweight Streamable HTTP MCP Server for remote 4090 workstation control behind Cloudflare Tunnel.

Binds ONLY to 127.0.0.1:8765 and enforces constant-time Bearer Token authentication on every request.
Compatible with Antigravity remote Streamable HTTP MCP (`mcp_config.json` -> `serverUrl`).
"""

from __future__ import annotations

import base64
import hmac
import inspect
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.responses import JSONResponse

TOKEN_FILE = Path(os.environ.get("GPU4090_MCP_TOKEN_FILE", str(Path.home() / ".gpu4090_mcp_token")))
TOKEN = os.environ.get("GPU4090_MCP_TOKEN") or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else "")
if not TOKEN or len(TOKEN) < 16:
    raise RuntimeError("Missing strong GPU4090_MCP_TOKEN (>=16 chars).")

# Disable localhost-only Host header rejection so requests arriving via *.trycloudflare.com succeed
_mcp_kwargs: dict[str, Any] = {"name": "gpu4090", "stateless_http": True, "json_response": True}
try:
    from mcp.server.transport_security import TransportSecuritySettings

    if "transport_security" in inspect.signature(FastMCP.__init__).parameters:
        _mcp_kwargs["transport_security"] = TransportSecuritySettings(enable_dns_rebinding_protection=False)
except Exception:
    pass

mcp = FastMCP(**_mcp_kwargs)


@mcp.tool()
def gpu_status() -> dict[str, Any]:
    """Return hostname, GPU status (nvidia-smi), free RAM, disk space, and active python/isaac processes."""
    def _sh(cmd: str) -> str:
        p = subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True, timeout=15)
        return (p.stdout or p.stderr).strip()

    return {
        "hostname": _sh("hostname"),
        "gpu": _sh("nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader"),
        "memory": _sh("free -h"),
        "disk": _sh("df -h ~ /tmp"),
        "envs": _sh("which conda mamba uv python3 agy 2>/dev/null; conda env list 2>/dev/null || true"),
    }


@mcp.tool()
def run_command(
    command: str,
    cwd: str = "",
    timeout_sec: int = 120,
    background: bool = False,
    log_path: str = "",
) -> dict[str, Any]:
    """Run a shell command on the 4090. Use background=True for long training jobs (>90s)."""
    work_dir = os.path.expanduser(cwd) if cwd else str(Path.home())
    os.makedirs(work_dir, exist_ok=True)
    if background:
        lp = os.path.expanduser(log_path) if log_path else f"/tmp/gpu4090_job_{int(time.time())}.log"
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        with open(lp, "w") as lf:
            proc = subprocess.Popen(
                ["nohup", "bash", "-lc", command],
                cwd=work_dir,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        return {"started": True, "pid": proc.pid, "log_path": lp, "cwd": work_dir}

    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            ["bash", "-lc", command],
            cwd=work_dir,
            text=True,
            capture_output=True,
            timeout=max(1, min(int(timeout_sec), 600)),
        )
        return {
            "returncode": p.returncode,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "stdout": p.stdout[-24000:],
            "stderr": p.stderr[-8000:],
        }
    except subprocess.TimeoutExpired as e:
        return {
            "returncode": -1,
            "timeout": True,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "stdout": (e.stdout or "")[-12000:] if isinstance(e.stdout, str) else "",
            "stderr": (e.stderr or "")[-4000:] if isinstance(e.stderr, str) else "",
        }


@mcp.tool()
def read_file(path: str, offset: int = 0, limit: int = 16000) -> dict[str, Any]:
    """Read a text file or log slice from the 4090."""
    p = Path(os.path.expanduser(path))
    if not p.exists():
        return {"error": f"File not found: {p}"}
    data = p.read_text(errors="replace")
    end = offset + max(1, min(limit, 64000))
    return {"path": str(p), "total_chars": len(data), "offset": offset, "content": data[offset:end]}


@mcp.tool()
def write_file(path: str, content: str, append: bool = False) -> dict[str, Any]:
    """Write or append text content to a file on the 4090."""
    p = Path(os.path.expanduser(path))
    p.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with p.open(mode) as f:
        f.write(content)
    return {"ok": True, "path": str(p), "bytes": p.stat().st_size}


@mcp.tool()
def upload_base64(path: str, data_b64: str) -> dict[str, Any]:
    """Upload binary/archive content (base64 encoded) to the 4090."""
    p = Path(os.path.expanduser(path))
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(data_b64)
    p.write_bytes(raw)
    return {"ok": True, "path": str(p), "bytes": len(raw)}


@mcp.tool()
def agy_prompt(prompt: str, cwd: str = "", mode: str = "auto", timeout_sec: int = 300) -> dict[str, Any]:
    """Invoke headless `agy -p` directly on the 4090."""
    work_dir = os.path.expanduser(cwd) if cwd else str(Path.home())
    t0 = time.perf_counter()
    p = subprocess.run(
        ["bash", "-lc", 'export PATH="$HOME/.local/bin:$HOME/.antigravity/bin:/usr/local/bin:$PATH"; agy -p "$1" --mode "$2"', "--", prompt, mode],
        cwd=work_dir,
        text=True,
        capture_output=True,
        timeout=max(10, min(int(timeout_sec), 600)),
    )
    return {
        "returncode": p.returncode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "stdout": p.stdout[-24000:],
        "stderr": p.stderr[-8000:],
    }


class BearerAuthASGI:
    """Enforce constant-time Authorization: Bearer <TOKEN> on all HTTP requests."""

    def __init__(self, inner_app: Any, expected_token: str) -> None:
        self.inner_app = inner_app
        self.expected = f"Bearer {expected_token}".encode("utf-8")

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            headers = dict(scope.get("headers", []))
            auth = headers.get(b"authorization", b"")
            if not hmac.compare_digest(auth, self.expected):
                resp = JSONResponse({"error": "Unauthorized"}, status_code=401)
                await resp(scope, receive, send)
                return
        await self.inner_app(scope, receive, send)


base_app = mcp.streamable_http_app()
app = BearerAuthASGI(base_app, TOKEN)

if __name__ == "__main__":
    port = int(os.environ.get("GPU4090_MCP_PORT", "8765"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
