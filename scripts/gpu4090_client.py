"""Thin Streamable HTTP MCP JSON-RPC client for the remote gpu4090 MCP server.

Reads serverUrl and Authorization header directly from ~/.gemini/config/mcp_config.json.
Usage:
    python3 gpu4090_client.py list_tools
    python3 gpu4090_client.py call gpu_status '{}'
    python3 gpu4090_client.py call run_command '{"command": "nvidia-smi"}'
    python3 gpu4090_client.py upload /local/path /remote/path
"""

from __future__ import annotations

import base64
import json
import sys
import urllib.request
from pathlib import Path

CFG_PATH = Path.home() / ".gemini" / "config" / "mcp_config.json"


def _load_cfg() -> tuple[str, dict[str, str]]:
    cfg = json.loads(CFG_PATH.read_text())["mcpServers"]["gpu4090"]
    url = cfg["serverUrl"]
    headers = dict(cfg.get("headers", {}))
    headers["Content-Type"] = "application/json"
    headers["Accept"] = "application/json, text/event-stream"
    return url, headers


def _post(url: str, headers: dict[str, str], payload: dict, timeout: int = 300) -> tuple[dict, str | None]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        sid = resp.headers.get("mcp-session-id") or resp.headers.get("Mcp-Session-Id")
        body = resp.read().decode("utf-8", errors="replace").strip()
    if not body:
        return {}, sid
    if body.startswith("data:") or "\ndata:" in body:
        # Parse SSE data lines
        last = {}
        for line in body.splitlines():
            if line.startswith("data:"):
                chunk = line[len("data:") :].strip()
                if chunk:
                    last = json.loads(chunk)
        return last, sid
    return json.loads(body), sid


def mcp_call(method: str, params: dict | None = None, timeout: int = 300) -> dict:
    url, headers = _load_cfg()
    init_resp, sid = _post(
        url,
        headers,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "humalab-mac", "version": "1.0"},
            },
        },
        timeout=30,
    )
    if sid:
        headers["mcp-session-id"] = sid
    res, _ = _post(
        url,
        headers,
        {"jsonrpc": "2.0", "id": 2, "method": method, "params": params or {}},
        timeout=timeout,
    )
    return res


def call_tool(name: str, arguments: dict, timeout: int = 300) -> str:
    res = mcp_call("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
    if "error" in res:
        raise RuntimeError(f"MCP error: {res['error']}")
    content = res.get("result", {}).get("content", [])
    texts = [c.get("text", "") for c in content if c.get("type") == "text"]
    return "\n".join(texts) if texts else json.dumps(res, indent=2)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: gpu4090_client.py [list_tools | call <tool> <json_args> | upload <local> <remote>]")
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "list_tools":
        res = mcp_call("tools/list")
        tools = [t["name"] for t in res.get("result", {}).get("tools", [])]
        print(json.dumps(tools, indent=2))
    elif cmd == "call":
        name = sys.argv[2]
        args = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        timeout = int(sys.argv[4]) if len(sys.argv) > 4 else 300
        print(call_tool(name, args, timeout=timeout))
    elif cmd == "upload":
        local_p = Path(sys.argv[2])
        remote_p = sys.argv[3]
        b64 = base64.b64encode(local_p.read_bytes()).decode("ascii")
        print(call_tool("upload_base64", {"path": remote_p, "data_b64": b64}, timeout=120))
    else:
        raise ValueError(cmd)


if __name__ == "__main__":
    main()
