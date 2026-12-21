#!/usr/bin/env python3
"""A tiny fake MCP server for Gondon's integration tests.

Newline-delimited JSON-RPC 2.0 over stdin/stdout (the stdio transport). Python 3 stdlib only.

Handles:
  initialize                  -> result {protocolVersion, serverInfo, capabilities:{tools:{}}}
  notifications/initialized   -> no reply
  ping                        -> result {}
  tools/list                  -> a handful of tools (echo, whoami, die, image, boom, nested)
  tools/call                  -> content parts: text, plus an image for the `image` tool
  unknown notifications       -> ignored
  unknown requests            -> JSON-RPC error -32601

Every tool that reports the server's own pid does so via ``os.getpid()`` in its text content.
On startup the pid is appended to the file named by ``$GONDON_MCP_PIDFILE`` (if set).

Flags:
  --fail-init   exit non-zero before answering ``initialize``
  --hang-init   never answer ``initialize`` (the handshake timeout must fire)
  --hang-call   never answer ``tools/call`` (the client's timeout must fire)
  --tools N     serve only the first N tools from ``tools/list`` (default: all)

The process exits cleanly when stdin closes.
"""

import base64
import json
import os
import sys
import time

PROTOCOL_VERSION = "2024-11-05"

# 1x1 transparent PNG.
TINY_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)

# The nested schema is deliberately non-trivial: tests assert it is passed through verbatim.
NESTED_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "search text"},
        "opts": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "tags": {"type": "array", "items": {"type": "string"}},
                "mode": {"type": "string", "enum": ["fast", "deep"], "default": "fast"},
            },
            "required": ["limit"],
            "additionalProperties": False,
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the `text` argument back, with the server pid.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "whoami",
        "description": "Report the pid of the process serving this session.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "die",
        "description": "Exit the server without answering (models a browser crash).",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "image",
        "description": "Return a text part and a tiny PNG image part.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "boom",
        "description": "Always fails with isError: true.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "nested",
        "description": "A tool with a nested inputSchema (verbatim passthrough check).",
        "inputSchema": NESTED_SCHEMA,
    },
]


def log(msg):
    """Diagnostics go to stderr so stdout stays pure JSON-RPC."""
    print(f"[mcp_fake {os.getpid()}] {msg}", file=sys.stderr, flush=True)


def send(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def reply(req_id, result):
    send({"jsonrpc": "2.0", "id": req_id, "result": result})


def fail(req_id, code, message):
    send({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


def text_part(text):
    return {"type": "text", "text": text}


def tool_result(parts, is_error=False):
    return {"content": parts, "isError": is_error}


def call_tool(name, args, all_tools):
    pid = os.getpid()
    if name not in all_tools:
        return tool_result([text_part(f"unknown tool `{name}`")], True)
    if name == "echo":
        text = args.get("text", "")
        return tool_result([text_part(f"echo: {text} (pid {pid})")])
    if name == "whoami":
        # `pid <n>` is the parseable form the Rust tests grep for.
        return tool_result([text_part(f"whoami: pid {pid}")])
    if name == "die":
        # Exits immediately, without answering: models a browser crash mid-session.
        log("die: exiting on request")
        sys.exit(0)
    if name == "image":
        return tool_result(
            [
                text_part(f"image tool: 1x1 png (pid {pid})"),
                {"type": "image", "mimeType": "image/png", "data": TINY_PNG},
            ]
        )
    if name == "boom":
        return tool_result([text_part(f"boom exploded (pid {pid})")], True)
    if name == "nested":
        return tool_result(
            [text_part(f"nested query={args.get('query')!r} pid={pid}")]
        )
    return tool_result([text_part(f"unhandled `{name}` (pid {pid})")], True)


def main(argv):
    fail_init = "--fail-init" in argv
    hang_init = "--hang-init" in argv
    hang_call = "--hang-call" in argv
    n_tools = len(TOOLS)
    if "--tools" in argv:
        i = argv.index("--tools")
        n_tools = max(0, int(argv[i + 1]))
    tools = TOOLS[:n_tools]
    tool_names = {t["name"] for t in tools}

    pidfile = os.environ.get("GONDON_MCP_PIDFILE")
    if pidfile:
        try:
            with open(pidfile, "a", encoding="utf-8") as f:
                f.write(f"{os.getpid()}\n")
        except OSError as e:  # a broken pidfile must not kill the server
            log(f"pidfile error: {e}")

    log(f"started; fail_init={fail_init} hang_call={hang_call} tools={sorted(tool_names)}")

    if fail_init:
        # Die (non-zero) before ever answering `initialize`, like a broken command.
        print("mcp_fake: simulated startup failure", file=sys.stderr, flush=True)
        return 7

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            log(f"bad json: {e}")
            fail(None, -32700, "parse error")
            continue
        if not isinstance(msg, dict):
            fail(None, -32600, "invalid request")
            continue

        method = msg.get("method")
        has_id = "id" in msg
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if not has_id:
            # Notification: never answered.
            log(f"notification {method}")
            continue

        if method == "initialize":
            if hang_init:
                log("hanging on initialize")
                while True:
                    time.sleep(0.05)
            reply(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": {"name": "mcp_fake", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            )
        elif method == "ping":
            reply(req_id, {})
        elif method == "tools/list":
            reply(req_id, {"tools": tools})
        elif method == "tools/call":
            name = params.get("name", "")
            if hang_call:
                log(f"hanging on tools/call {name}")
                # Answer nothing. Sleep in short slices so a closed stdin still ends us.
                while True:
                    time.sleep(0.05)
            reply(req_id, call_tool(name, params.get("arguments") or {}, tool_names))
        else:
            fail(req_id, -32601, f"method not found: {method}")

    log("stdin closed; exiting")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (BrokenPipeError, KeyboardInterrupt):
        # Parent went away mid-write.
        sys.exit(0)
