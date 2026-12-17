"""Local integration test: real ACP calls, temporary home, deterministic model."""

import json
import os
import tempfile
from pathlib import Path


def check(home):
    repo = home / "demo"
    repo.mkdir()
    os.chdir(repo)
    fh = home / ".freehand"
    fh.mkdir()
    os.environ.clear()
    os.environ.update(
        HOME=str(home),
        PATH="/usr/bin:/bin",
        FREEHAND_HOME=str(fh),
        OFFLINE_KEY="fixture",
        T3CODE_HOME=str(home / ".t3"),
        T3CODE_THREAD_ID="fixture",
    )
    model, other = "gpt-6.3-astra", "gpt-6.2-sol"
    gateway = {"api_base": "http://127.0.0.1:1/v1", "api_key_env": "OFFLINE_KEY"}
    settings = {
        "model": model,
        "gateway": gateway,
        "session_titles": "off",
        "acp_default_model": model,
        "acp_models": {m: {"name": m, "efforts": ["high"]} for m in (model, other)},
        "model_options": {
            model: {"reasoning_effort": "high", "context_window": 272000},
            other: {"reasoning_effort": "high"},
        },
    }
    (fh / "config.json").write_text(json.dumps(settings))
    from freehand.t3.server import ModelServer

    out = []
    server = ModelServer(out.append, dict(**gateway, model=model, reasoning_effort="high"))

    def rpc(i, method, **params):
        out.clear()
        server.receive(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}).encode())
        if method == "session/prompt":
            server.sessions[params["sessionId"]].finished.join(8)
        (reply,) = [m for m in out if m.get("id") == i]
        assert "result" in reply, reply
        return reply["result"]

    def readings():
        return [
            (p["sessionId"], p["update"]["used"], p["update"]["size"])
            for m in out
            if (p := m.get("params", {})).get("update", {}).get("sessionUpdate") == "usage_update"
        ]

    try:
        setup = {"cwd": str(repo), "mcpServers": []}
        rpc(1, "initialize", protocolVersion=1, clientCapabilities={})
        sid = rpc(2, "session/new", **setup)["sessionId"]
        assert not readings()
        agent = server.sessions[sid].ctl.agent
        calls = iter([11600, 16350])

        def answer():
            used = next(calls)
            if used == 11600:
                item = {
                    "type": "function_call",
                    "call_id": "offline",
                    "name": "bash",
                    "arguments": json.dumps({"command": "printf passed", "timeout_s": 5, "description": "check"}),
                }
            else:
                assert readings() == [(sid, 11600, 272000)], readings()
                item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}
            return {
                "status": "completed",
                "output": [item],
                "usage": {"input_tokens": used, "output_tokens": 25, "input_tokens_details": {"cached_tokens": 9000}},
            }

        agent.call_model = answer
        result = rpc(3, "session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "offline"}])
        assert result["stopReason"] == "end_turn"
        assert readings() == [(sid, 11600, 272000), (sid, 16350, 272000)], readings()
        assert out[-1].get("id") == 3
        assert agent.meta["input_tokens"] == 27950 and agent.meta["last_context_tokens"] == 16350
        print("PASS live tool, final usage, cache, cumulative accounting and ordering")
        rpc(4, "session/load", sessionId=sid, **setup)
        assert readings() == [(sid, 16350, 272000)], readings()
        child = rpc(5, "session/fork", sessionId=sid, **setup)["sessionId"]
        assert child != sid and readings() == [(child, 16350, 272000)], readings()
        rpc(6, "session/set_config_option", sessionId=child, configId="model", value=other)
        assert readings() == [(child, 16350, 1050000)], readings()
        rpc(7, "session/set_model", sessionId=child, modelId=model)
        assert readings() == [(child, 16350, 272000)], readings()
        print("PASS load, fork, model switch via both ACP APIs")
        conv = server.sessions[sid]
        ctl = conv.ctl
        conv.active = True
        out.clear()
        ctl.agent.context_est = 4800
        ctl.emit({"type": "compaction"})
        ctl.emit({"type": "model_call"})
        ctl.agent.context_est = None
        ctl.agent.meta["last_context_tokens"] = 4901
        ctl.emit({"type": "model_call"})
        ctl.agent.meta["last_context_tokens"] = 0
        ctl.emit({"type": "model_call"})
        conv.active = False
        assert readings() == [(sid, 4800, 272000), (sid, 4901, 272000)], readings()
        print("PASS compaction estimate, measured correction, dedup, no false zero, native handoff")
    finally:
        server.close()


with tempfile.TemporaryDirectory(prefix="fh-context-") as folder:
    check(Path(folder))
